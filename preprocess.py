import os
import numpy as np
import cv2

# --- Config ---
DATASET_DIR  = os.path.expanduser("~/projects/birdcam/dataset")
OUTPUT_DIR   = os.path.expanduser("~/projects/birdcam/processed")
IMG_SIZE     = 64        # resize all images to 64x64 pixels
AUGMENT_TRAIN = True     # only augment training images, not validation

# --- Augmentation functions ---
# Each takes a (64,64,3) float32 image with values in [0,1]
# and returns a modified copy

def flip_horizontal(img):
    return img[:, ::-1, :]

def adjust_brightness(img, factor):
    # factor > 1 brightens, factor < 1 darkens
    return np.clip(img * factor, 0.0, 1.0)

def rotate(img, angle):
    h, w  = img.shape[:2]
    cx, cy = w // 2, h // 2
    M     = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))

def add_noise(img, strength=0.02):
    noise = np.random.normal(0, strength, img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0)

def augment(img):
    """Return a list of augmented versions of img, including the original."""
    variants = [img]                              # original
    variants.append(flip_horizontal(img))         # mirrored
    variants.append(adjust_brightness(img, 0.75)) # darker
    variants.append(adjust_brightness(img, 1.25)) # brighter
    variants.append(rotate(img, 15))              # rotated +15°
    variants.append(rotate(img, -15))             # rotated -15°
    variants.append(add_noise(img))               # with noise
    return variants

# --- Core processing ---

def load_and_resize(filepath):
    """Load an image, resize to IMG_SIZE x IMG_SIZE, return float32 array."""
    img = cv2.imread(filepath)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    # normalize from [0,255] uint8 to [0.0,1.0] float32
    img = img.astype(np.float32) / 255.0
    return img

def process_split(split):
    split_in  = os.path.join(DATASET_DIR, split)
    split_out = os.path.join(OUTPUT_DIR,  split)

    all_images = []   # will hold (img_array, label_index) tuples
    class_names = sorted(os.listdir(split_in))

    print(f"\n--- {split} ---")
    print(f"Classes: {class_names}")

    for label_idx, bird in enumerate(class_names):
        bird_dir   = os.path.join(split_in, bird)
        files      = [f for f in os.listdir(bird_dir)
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        count      = 0
        aug_count  = 0

        for fname in files:
            fpath = os.path.join(bird_dir, fname)
            img   = load_and_resize(fpath)
            if img is None:
                print(f"  Skipping unreadable file: {fname}")
                continue

            all_images.append((img, label_idx))
            count += 1

            # augment only training data
            if split == "train" and AUGMENT_TRAIN:
                for aug_img in augment(img)[1:]:  # skip [0], it's the original
                    all_images.append((aug_img, label_idx))
                    aug_count += 1

        print(f"  {bird}: {count} images"
              + (f" → {count + aug_count} after augmentation" if aug_count else ""))

    # shuffle so classes are mixed (important for training)
    np.random.shuffle(all_images)

    # split into X (images) and y (labels)
    X = np.array([item[0] for item in all_images], dtype=np.float32)
    y = np.array([item[1] for item in all_images], dtype=np.int32)

    # save to disk as numpy arrays
    os.makedirs(split_out, exist_ok=True)
    np.save(os.path.join(split_out, "X.npy"), X)
    np.save(os.path.join(split_out, "y.npy"), y)

    print(f"  Saved: X.shape={X.shape}, y.shape={y.shape}")
    print(f"  X.npy → pixel arrays,  y.npy → label indices")
    return class_names

# --- Main ---
print("Preprocessing dataset...")
print(f"Image size: {IMG_SIZE}x{IMG_SIZE}")
print(f"Augmentation: {AUGMENT_TRAIN}")

class_names = process_split("train")
process_split("val")

# save class names so we can map label index → bird name later
names_path = os.path.join(OUTPUT_DIR, "class_names.npy")
np.save(names_path, np.array(class_names))
print(f"\nClass names saved → {names_path}")
print(f"Label mapping: {dict(enumerate(class_names))}")
print("\nDone! Ready for training.")
