import numpy as np
import os

# ── Config ────────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.expanduser("~/projects/birdcam/processed")
MODEL_DIR     = os.path.expanduser("~/projects/birdcam/models")
IMG_SIZE      = 64
NUM_CLASSES   = 6
EPOCHS        = 20
BATCH_SIZE    = 32
LEARNING_RATE = 0.001
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Activation functions ──────────────────────────────────────────────────────

def relu(x):
    return np.maximum(0, x)

def relu_backward(x):
    # gradient of ReLU: 1 where x > 0, else 0
    return (x > 0).astype(np.float32)

def softmax(x):
    # subtract max for numerical stability (prevents e^huge = inf)
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

# ── Loss ──────────────────────────────────────────────────────────────────────

def cross_entropy_loss(probs, y):
    n     = y.shape[0]
    # grab the probability the model assigned to the correct class
    correct_probs = probs[np.arange(n), y]
    # clip to avoid log(0)
    loss  = -np.mean(np.log(np.clip(correct_probs, 1e-10, 1.0)))
    return loss

def cross_entropy_backward(probs, y):
    # gradient of softmax + cross entropy combined is elegantly simple:
    # just subtract 1 from the correct class probability
    n      = y.shape[0]
    grad   = probs.copy()
    grad[np.arange(n), y] -= 1
    return grad / n

# ── Convolution ───────────────────────────────────────────────────────────────

def conv_forward(X, W, b):
    """
    X: input  (batch, height, width, in_channels)
    W: filters (filter_h, filter_w, in_channels, num_filters)
    b: biases  (num_filters,)
    returns: output (batch, out_h, out_w, num_filters)
    """
    batch, h, w, in_ch  = X.shape
    fh, fw, _, n_f      = W.shape
    out_h, out_w        = h - fh + 1, w - fw + 1
    out                 = np.zeros((batch, out_h, out_w, n_f), dtype=np.float32)

    for i in range(out_h):
        for j in range(out_w):
            patch       = X[:, i:i+fh, j:j+fw, :]        # (batch, fh, fw, in_ch)
            # reshape patch for matrix multiply
            patch_flat  = patch.reshape(batch, -1)         # (batch, fh*fw*in_ch)
            W_flat      = W.reshape(-1, n_f)               # (fh*fw*in_ch, n_f)
            out[:, i, j, :] = patch_flat @ W_flat + b     # (batch, n_f)
    return out

def conv_backward(dout, X, W):
    """
    dout: gradient from next layer (batch, out_h, out_w, n_f)
    returns: dX, dW, db
    """
    batch, h, w, in_ch  = X.shape
    fh, fw, _, n_f      = W.shape
    out_h, out_w        = h - fh + 1, w - fw + 1

    dX = np.zeros_like(X)
    dW = np.zeros_like(W)
    db = np.sum(dout, axis=(0, 1, 2))   # sum over batch, height, width

    W_flat = W.reshape(-1, n_f)

    for i in range(out_h):
        for j in range(out_w):
            patch      = X[:, i:i+fh, j:j+fw, :]
            patch_flat = patch.reshape(batch, -1)          # (batch, fh*fw*in_ch)
            d          = dout[:, i, j, :]                  # (batch, n_f)

            dW_flat    = patch_flat.T @ d                  # (fh*fw*in_ch, n_f)
            dW        += dW_flat.reshape(fh, fw, in_ch, n_f)

            dpatch_flat = d @ W_flat.T                     # (batch, fh*fw*in_ch)
            dX[:, i:i+fh, j:j+fw, :] += dpatch_flat.reshape(batch, fh, fw, in_ch)

    return dX, dW, db

# ── Pooling ───────────────────────────────────────────────────────────────────

def maxpool_forward(X, size=2):
    """
    X: (batch, h, w, channels)
    Divides h and w into non-overlapping size×size regions, takes max of each.
    """
    batch, h, w, ch = X.shape
    oh, ow          = h // size, w // size
    out             = np.zeros((batch, oh, ow, ch), dtype=np.float32)

    for i in range(oh):
        for j in range(ow):
            region      = X[:, i*size:(i+1)*size, j*size:(j+1)*size, :]
            out[:, i, j, :] = np.max(region, axis=(1, 2))
    return out

def maxpool_backward(dout, X, size=2):
    """
    Routes gradient back only through the positions that had the max value.
    """
    batch, h, w, ch = X.shape
    oh, ow          = h // size, w // size
    dX              = np.zeros_like(X)

    for i in range(oh):
        for j in range(ow):
            region  = X[:, i*size:(i+1)*size, j*size:(j+1)*size, :]  # (batch,size,size,ch)
            max_val = np.max(region, axis=(1, 2), keepdims=True)      # (batch,1,1,ch)
            mask    = (region == max_val)                              # 1 where max was
            # spread gradient only to the max position
            d       = dout[:, i, j, :][:, np.newaxis, np.newaxis, :]  # (batch,1,1,ch)
            dX[:, i*size:(i+1)*size, j*size:(j+1)*size, :] += d * mask
    return dX

# ── Fully connected layer ─────────────────────────────────────────────────────

def fc_forward(X, W, b):
    return X @ W + b

def fc_backward(dout, X, W):
    dX = dout @ W.T
    dW = X.T @ dout
    db = np.sum(dout, axis=0)
    return dX, dW, db

# ── Weight initialization (He) ────────────────────────────────────────────────

def he_init(shape):
    n_in = np.prod(shape[:-1])   # number of input connections
    return np.random.randn(*shape).astype(np.float32) * np.sqrt(2.0 / n_in)

# ── Network weights ───────────────────────────────────────────────────────────
# Conv1: 32 filters of 3×3, input has 3 channels (RGB)
# Conv2: 64 filters of 3×3, input has 32 channels (from conv1)
# FC1:   input is flattened conv2 output → 128 neurons
# FC2:   128 → NUM_CLASSES (final scores)

def init_weights():
    W = {
        "conv1": he_init((3, 3, 3,  32)),
        "conv2": he_init((3, 3, 32, 64)),
        "fc1":   he_init((14 * 14 * 64, 128)),
        "fc2":   he_init((128, NUM_CLASSES)),
    }
    b = {
        "conv1": np.zeros(32,          dtype=np.float32),
        "conv2": np.zeros(64,          dtype=np.float32),
        "fc1":   np.zeros(128,         dtype=np.float32),
        "fc2":   np.zeros(NUM_CLASSES, dtype=np.float32),
    }
    return W, b

# ── Forward pass ──────────────────────────────────────────────────────────────

def forward(X, W, b):
    cache = {}

    # Conv1 → ReLU → Pool
    cache["X"]     = X
    c1             = conv_forward(X,          W["conv1"], b["conv1"])
    cache["c1"]    = c1
    r1             = relu(c1)
    cache["r1"]    = r1
    p1             = maxpool_forward(r1)
    cache["p1"]    = p1

    # Conv2 → ReLU → Pool
    c2             = conv_forward(p1,         W["conv2"], b["conv2"])
    cache["c2"]    = c2
    r2             = relu(c2)
    cache["r2"]    = r2
    p2             = maxpool_forward(r2)
    cache["p2"]    = p2

    # Flatten
    flat           = p2.reshape(p2.shape[0], -1)
    cache["flat"]  = flat

    # FC1 → ReLU
    f1             = fc_forward(flat,         W["fc1"], b["fc1"])
    cache["f1"]    = f1
    rf1            = relu(f1)
    cache["rf1"]   = rf1

    # FC2 → Softmax
    f2             = fc_forward(rf1,          W["fc2"], b["fc2"])
    probs          = softmax(f2)
    cache["probs"] = probs

    return probs, cache

# ── Backward pass ─────────────────────────────────────────────────────────────

def backward(y, W, cache):
    grads = {}

    # gradient of loss w.r.t. softmax input
    d = cross_entropy_backward(cache["probs"], y)

    # FC2
    drf1, grads["fc2"], grads["b_fc2"] = fc_backward(d,   cache["rf1"], W["fc2"])

    # ReLU before FC1
    df1 = drf1 * relu_backward(cache["f1"])

    # FC1
    dflat, grads["fc1"], grads["b_fc1"] = fc_backward(df1, cache["flat"], W["fc1"])

    # Unflatten
    dp2 = dflat.reshape(cache["p2"].shape)

    # Pool2 backward
    dr2 = maxpool_backward(dp2, cache["r2"])

    # ReLU before Conv2
    dc2 = dr2 * relu_backward(cache["c2"])

    # Conv2
    dp1, grads["conv2"], grads["b_conv2"] = conv_backward(dc2, cache["p1"], W["conv2"])

    # Pool1 backward
    dr1 = maxpool_backward(dp1, cache["r1"])

    # ReLU before Conv1
    dc1 = dr1 * relu_backward(cache["c1"])

    # Conv1
    _, grads["conv1"], grads["b_conv1"] = conv_backward(dc1, cache["X"], W["conv1"])

    return grads

# ── Weight update (SGD) ───────────────────────────────────────────────────────

def update_weights(W, b, grads, lr):
    W["conv1"] -= lr * grads["conv1"]
    W["conv2"] -= lr * grads["conv2"]
    W["fc1"]   -= lr * grads["fc1"]
    W["fc2"]   -= lr * grads["fc2"]
    b["conv1"] -= lr * grads["b_conv1"]
    b["conv2"] -= lr * grads["b_conv2"]
    b["fc1"]   -= lr * grads["b_fc1"]
    b["fc2"]   -= lr * grads["b_fc2"]
    return W, b

# ── Accuracy ──────────────────────────────────────────────────────────────────

def accuracy(probs, y):
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y)

# ── Training loop ─────────────────────────────────────────────────────────────

def train():
    # load data
    X_train = np.load(os.path.join(PROCESSED_DIR, "train", "X.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "train", "y.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR, "val",   "X.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "val",   "y.npy"))

    print(f"Train: {X_train.shape}, Val: {X_val.shape}")
    print(f"Classes: {NUM_CLASSES}, Epochs: {EPOCHS}, Batch size: {BATCH_SIZE}\n")

    W, b = init_weights()
    n    = X_train.shape[0]

    for epoch in range(EPOCHS):
        # shuffle training data each epoch
        idx     = np.random.permutation(n)
        X_train = X_train[idx]
        y_train = y_train[idx]

        epoch_loss = 0
        epoch_acc  = 0
        n_batches  = 0

        for start in range(0, n, BATCH_SIZE):
            Xb = X_train[start:start+BATCH_SIZE]
            yb = y_train[start:start+BATCH_SIZE]

            probs, cache = forward(Xb, W, b)
            loss         = cross_entropy_loss(probs, yb)
            grads        = backward(yb, W, cache)
            W, b         = update_weights(W, b, grads, LEARNING_RATE)

            epoch_loss  += loss
            epoch_acc   += accuracy(probs, yb)
            n_batches   += 1

        # validation (no backprop, just forward pass)
        val_probs, _ = forward(X_val, W, b)
        val_loss     = cross_entropy_loss(val_probs, y_val)
        val_acc      = accuracy(val_probs, y_val)

        print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
              f"train loss: {epoch_loss/n_batches:.4f} | "
              f"train acc: {epoch_acc/n_batches:.4f} | "
              f"val loss: {val_loss:.4f} | "
              f"val acc: {val_acc:.4f}")

    # save model
    path = os.path.join(MODEL_DIR, "model.npz")
    np.savez(path, **{k: v for k, v in W.items()},
                   **{f"b_{k}": v for k, v in b.items()})
    print(f"\nModel saved → {path}")

if __name__ == "__main__":
    train()
