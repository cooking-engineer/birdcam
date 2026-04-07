import os
import random

DATASET_DIR  = os.path.expanduser("~/projects/birdcam/dataset")
TARGET       = 100   # target total images per bird (train + val)
VAL_COUNT    = 20    # how many go to val
TRAIN_COUNT  = TARGET - VAL_COUNT  # 80 train

for bird in sorted(os.listdir(os.path.join(DATASET_DIR, "train"))):
    train_dir = os.path.join(DATASET_DIR, "train", bird)
    val_dir   = os.path.join(DATASET_DIR, "val",   bird)

    if not os.path.isdir(train_dir):
        continue

    train_files = [os.path.join(train_dir, f) for f in os.listdir(train_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    val_files   = [os.path.join(val_dir,   f) for f in os.listdir(val_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    total = len(train_files) + len(val_files)

    if total < TARGET:
        print(f"{bird}: only {total} images, skipping trim (below target)")
        continue

    # trim train
    random.shuffle(train_files)
    for f in train_files[TRAIN_COUNT:]:
        os.remove(f)

    # trim val
    random.shuffle(val_files)
    for f in val_files[VAL_COUNT:]:
        os.remove(f)

    final_train = len(os.listdir(train_dir))
    final_val   = len(os.listdir(val_dir))
    print(f"{bird}: {final_train} train, {final_val} val = {final_train + final_val} total")

print("\nDone!")
