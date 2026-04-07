import cv2
import numpy as np
import datetime
import os

CAMERA_INDEX    = 0
THRESHOLD       = 25    # how different a pixel must be to count as "changed"
MIN_CHANGE_AREA = 500   # minimum number of changed pixels to trigger detection
SAVE_DIR        = "captures"

os.makedirs(SAVE_DIR, exist_ok=True)

def get_frame(cap):
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read from camera")
    return frame

def to_gray(frame):
    #convert to greyscale for speed
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

def blur(frame):
    # small blur smooths out pixel noise to minimize false triggers
    return cv2.GaussianBlur(frame, (21, 21), 0)

def detect_motion(prev, curr):
    # subtract the two frames
    diff = np.abs(curr.astype(np.int16) - prev.astype(np.int16)).astype(np.uint8)

    # anything below THRESHOLD becomes 0 (no change), above becomes 255 (change)
    _, thresh = cv2.threshold(diff, THRESHOLD, 255, cv2.THRESH_BINARY)

    # count number of changed pixels
    changed_pixels = np.sum(thresh == 255)

    return changed_pixels > MIN_CHANGE_AREA, changed_pixels

def save_capture(frame):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = os.path.join(SAVE_DIR, f"motion_{timestamp}.jpg")
    cv2.imwrite(filename, frame)
    return filename


cap = cv2.VideoCapture(CAMERA_INDEX)
print("Motion detector started. Press Ctrl+C to stop.")

prev_frame = blur(to_gray(get_frame(cap)))

try:
    while True:
        curr_frame  = get_frame(cap)
        curr_gray   = blur(to_gray(curr_frame))

        motion, changed_pixels = detect_motion(prev_frame, curr_gray)

        if motion:
            filename = save_capture(curr_frame)
            print(f"[{datetime.datetime.now()}] Motion detected! ({changed_pixels} px changed) → {filename}")

        prev_frame = curr_gray

except KeyboardInterrupt:
    print("Stopped.")
finally:
    cap.release()
