import cv2
import numpy as np
import os
import sys
import time
import threading
import datetime
from flask import Flask, render_template, jsonify, Response, send_from_directory

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.expanduser("~/projects/birdcam")
CAPTURES_DIR  = os.path.join(BASE_DIR, "captures")
MODEL_PATH    = os.path.join(BASE_DIR, "models", "model.npz")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(CAPTURES_DIR, exist_ok=True)
sys.path.append(BASE_DIR)

from logger import init_db, log_detection, get_recent, get_species_summary, get_hourly_activity, get_daily_history

# ── Config ────────────────────────────────────────────────────────────────────
CAMERA_INDEX    = 0
THRESHOLD       = 25      # pixel difference to count as changed
MIN_CHANGE_AREA = 500     # minimum changed pixels to trigger detection
IMG_SIZE        = 64      # must match training
CONFIDENCE_MIN  = 0.82    # ignore predictions below this confidence
COOLDOWN_SEC    = 10      # seconds to wait before logging another detection

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
data = np.load(MODEL_PATH)
W = {
    "conv1": data["conv1"],
    "conv2": data["conv2"],
    "fc1":   data["fc1"],
    "fc2":   data["fc2"],
}
b = {
    "conv1": data["b_conv1"],
    "conv2": data["b_conv2"],
    "fc1":   data["b_fc1"],
    "fc2":   data["b_fc2"],
}
class_names = np.load(os.path.join(PROCESSED_DIR, "class_names.npy"))
print(f"Model loaded. Classes: {list(class_names)}")

# ── Neural network (inference only) ───────────────────────────────────────────

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

def conv_forward(X, W, b):
    batch, h, w, in_ch = X.shape
    fh, fw, _, n_f     = W.shape
    out_h, out_w       = h - fh + 1, w - fw + 1
    out                = np.zeros((batch, out_h, out_w, n_f), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            patch = X[:, i:i+fh, j:j+fw, :].reshape(batch, -1)
            out[:, i, j, :] = patch @ W.reshape(-1, n_f) + b
    return out

def maxpool_forward(X, size=2):
    batch, h, w, ch = X.shape
    oh, ow          = h // size, w // size
    out             = np.zeros((batch, oh, ow, ch), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            out[:, i, j, :] = np.max(
                X[:, i*size:(i+1)*size, j*size:(j+1)*size, :], axis=(1, 2))
    return out

def predict(frame):
    """
    Takes a raw BGR crop from OpenCV.
    Returns (species_name, confidence) or (None, None) if below threshold.
    """
    if frame.size == 0:
        return None, None
    img   = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img   = img.astype(np.float32) / 255.0
    X     = img[np.newaxis, ...]

    c1    = relu(conv_forward(X,  W["conv1"], b["conv1"]))
    p1    = maxpool_forward(c1)
    c2    = relu(conv_forward(p1, W["conv2"], b["conv2"]))
    p2    = maxpool_forward(c2)
    flat  = p2.reshape(p2.shape[0], -1)
    f1    = relu(flat @ W["fc1"] + b["fc1"])
    f2    = f1 @ W["fc2"] + b["fc2"]
    probs = softmax(f2)

    idx        = np.argmax(probs[0])
    confidence = float(probs[0][idx])
    species    = class_names[idx]

    if confidence < CONFIDENCE_MIN:
        return None, None
    if species == "no_bird":
        return None, None
    return species, confidence

# ── Motion detection ──────────────────────────────────────────────────────────

def get_motion_bboxes(thresh):
    """
    Find individual bounding boxes for each separate motion region.
    Returns list of (x, y, w, h) tuples.
    """
    kernel  = np.ones((15, 15), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes = []
    pad    = 20
    fh, fw = thresh.shape

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_CHANGE_AREA:
            continue

        x, y, cw, ch = cv2.boundingRect(contour)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(fw, x + cw + pad)
        y2 = min(fh, y + ch + pad)
        bboxes.append((x1, y1, x2 - x1, y2 - y1))

    return bboxes

# ── Annotation ────────────────────────────────────────────────────────────────

def annotate_frame(frame, bbox, species, confidence):
    """Draw a bounding box and label on the frame."""
    out     = frame.copy()
    x, y, w, h = bbox

    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 100), 2)

    label        = f"{species.replace('_', ' ').title()} {confidence:.0%}"
    (tw, th), _  = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(out, (x, y - th - 10), (x + tw + 8, y), (0, 200, 100), -1)
    cv2.putText(out, label, (x + 4, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out

# ── Shared state ──────────────────────────────────────────────────────────────

frame_lock   = threading.Lock()
latest_frame = None

# ── Camera thread ─────────────────────────────────────────────────────────────

def camera_loop():
    global latest_frame

    cap      = cv2.VideoCapture(CAMERA_INDEX)
    last_log = 0

    ret, frame = cap.read()
    if not ret:
        print("ERROR: Could not open camera")
        return

    prev_gray = cv2.GaussianBlur(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)

    print("Camera running. Watching for motion...")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        # ── motion detection ──
        gray  = cv2.GaussianBlur(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        diff  = np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).astype(np.uint8)
        _, thresh = cv2.threshold(diff, THRESHOLD, 255, cv2.THRESH_BINARY)
        prev_gray = gray

        bboxes    = get_motion_bboxes(thresh)
        annotated = frame.copy()

        for bbox in bboxes:
            x, y, w, h      = bbox
            crop            = frame[y:y+h, x:x+w]
            species, confidence = predict(crop)

            if species:
                annotated = annotate_frame(annotated, bbox, species, confidence)

                now = time.time()
                if now - last_log > COOLDOWN_SEC:
                    ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    fname    = f"{species}_{ts}.jpg"
                    img_path = os.path.join(CAPTURES_DIR, fname)
                    cv2.imwrite(img_path, annotated)
                    log_detection(species, confidence, fname)
                    last_log = now

        with frame_lock:
            latest_frame = annotated

        time.sleep(0.05)

    cap.release()

# ── MJPEG stream ──────────────────────────────────────────────────────────────

def generate_frames():
    while True:
        with frame_lock:
            frame = latest_frame

        if frame is None:
            time.sleep(0.1)
            continue

        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ret:
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               buf.tobytes() + b"\r\n")
        time.sleep(0.05)

# ── Flask app ─────────────────────────────────────────────────────────────────

app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, "dashboard/templates"),
            static_folder=os.path.join(BASE_DIR, "dashboard/static"))

@app.route("/")
def index():
    return render_template("index.html",
                           recent=get_recent(20),
                           summary=get_species_summary())

@app.route("/archive")
def archive():
    return render_template("archive.html",
                           detections=get_recent(limit=200),
                           captures_prefix=CAPTURES_DIR + "/")

@app.route("/captures/<path:filename>")
def captures(filename):
    return send_from_directory(CAPTURES_DIR, filename)

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/recent")
def api_recent():
    return jsonify(get_recent(20))

@app.route("/api/summary")
def api_summary():
    return jsonify(get_species_summary())

@app.route("/api/hourly")
def api_hourly():
    return jsonify(get_hourly_activity())

@app.route("/api/daily")
def api_daily():
    return jsonify(get_daily_history())

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()

    cam_thread = threading.Thread(target=camera_loop, daemon=True)
    cam_thread.start()

    print("Waiting for first frame...")
    while latest_frame is None:
        time.sleep(0.1)
    print("First frame received. Starting web server...")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
