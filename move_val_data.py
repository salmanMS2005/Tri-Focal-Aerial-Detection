import os
import shutil
import random

# CONFIG
IMG_TRAIN = r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\images\train"
LBL_TRAIN = r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\labels\train"
IMG_VAL   = r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\images\val"
LBL_VAL   = r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\labels\val"

# Create val folders if missing
os.makedirs(IMG_VAL, exist_ok=True)
os.makedirs(LBL_VAL, exist_ok=True)

# Get all images
files = [f for f in os.listdir(IMG_TRAIN) if f.endswith('.jpg') or f.endswith('.png')]
random.shuffle(files)

# Move 500 files
count = 0
for f in files[:500]:
    # Check if label exists
    label_name = os.path.splitext(f)[0] + ".txt"
    src_lbl = os.path.join(LBL_TRAIN, label_name)
    
    if os.path.exists(src_lbl):
        # Move Image
        shutil.move(os.path.join(IMG_TRAIN, f), os.path.join(IMG_VAL, f))
        # Move Label
        shutil.move(src_lbl, os.path.join(LBL_VAL, label_name))
        count += 1

print(f"✅ Successfully moved {count} image/label pairs to Validation set.")