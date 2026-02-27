import os
import cv2
import numpy as np
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_ROOT = "datasets/DOTA"         # Reads from your active DOTA folder
OUTPUT_ROOT = "datasets/DOTA_Sliced" # Saves to new Sliced folder
SUBSETS = ['train', 'val', 'test']   # NOW INCLUDES 'test'

SLICE_SIZE = 1024
OVERLAP    = 0.2
# ---------------------

def verify_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def yolo_to_pixel(yolo_line, img_w, img_h):
    parts = list(map(float, yolo_line.split()))
    c = int(parts[0])
    x, y, w, h = parts[1], parts[2], parts[3], parts[4]
    x1 = int((x - w / 2) * img_w)
    y1 = int((y - h / 2) * img_h)
    x2 = int((x + w / 2) * img_w)
    y2 = int((y + h / 2) * img_h)
    return c, x1, y1, x2, y2

def pixel_to_yolo(box, crop_w, crop_h):
    c, x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    x_c = (x1 + w / 2) / crop_w
    y_c = (y1 + h / 2) / crop_h
    w_n = w / crop_w
    h_n = h / crop_h
    return f"{int(c)} {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}\n"

def slice_subset(subset_name):
    # Define paths
    img_dir = os.path.join(INPUT_ROOT, "images", subset_name)
    lbl_dir = os.path.join(INPUT_ROOT, "labels", subset_name)
    
    out_img_dir = os.path.join(OUTPUT_ROOT, "images", subset_name)
    out_lbl_dir = os.path.join(OUTPUT_ROOT, "labels", subset_name)
    
    # Safety Check: Does the folder exist?
    if not os.path.exists(img_dir):
        print(f"⚠️ Skipping '{subset_name}': Folder not found at {img_dir}")
        return

    verify_dir(out_img_dir)
    verify_dir(out_lbl_dir)

    image_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
    print(f"🔪 Slicing '{subset_name}': {len(image_files)} images...")

    stride = int(SLICE_SIZE * (1 - OVERLAP))

    for img_name in tqdm(image_files):
        img_path = os.path.join(img_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + ".txt"
        lbl_path = os.path.join(lbl_dir, label_name)
        
        img = cv2.imread(img_path)
        if img is None: continue
        h_img, w_img, _ = img.shape

        # Load Labels (If they exist)
        boxes = []
        has_labels = os.path.exists(lbl_path)
        if has_labels:
            with open(lbl_path, 'r') as f:
                boxes = [yolo_to_pixel(line, w_img, h_img) for line in f.readlines()]

        # Slice Loop
        for y in range(0, h_img, stride):
            for x in range(0, w_img, stride):
                xmin, ymin = x, y
                xmax = min(w_img, x + SLICE_SIZE)
                ymax = min(h_img, y + SLICE_SIZE)
                
                # Fix edge padding
                if xmax - xmin < SLICE_SIZE: xmin = max(0, w_img - SLICE_SIZE)
                if ymax - ymin < SLICE_SIZE: ymin = max(0, h_img - SLICE_SIZE)

                crop_img = img[ymin:ymax, xmin:xmax]
                
                # Filter Labels inside this Crop
                crop_boxes = []
                for b in boxes:
                    c, bx1, by1, bx2, by2 = b
                    bcx, bcy = (bx1+bx2)/2, (by1+by2)/2
                    
                    if xmin < bcx < xmax and ymin < bcy < ymax:
                        nx1 = max(0, bx1 - xmin)
                        ny1 = max(0, by1 - ymin)
                        nx2 = min(SLICE_SIZE, bx2 - xmin)
                        ny2 = min(SLICE_SIZE, by2 - ymin)
                        
                        if (nx2 - nx1) > 2 and (ny2 - ny1) > 2:
                            crop_boxes.append((c, nx1, ny1, nx2, ny2))

                # Save Logic:
                # 1. If we have labels: Save only crops with objects (clean data)
                # 2. If we have NO labels (Test set): Save ALL crops (we need to predict on them)
                if len(crop_boxes) > 0 or not has_labels:
                    base_name = os.path.splitext(img_name)[0]
                    save_name = f"{base_name}_{ymin}_{xmin}"
                    
                    cv2.imwrite(os.path.join(out_img_dir, save_name + ".jpg"), crop_img)
                    
                    # Only write label file if we actually have boxes
                    if len(crop_boxes) > 0:
                        with open(os.path.join(out_lbl_dir, save_name + ".txt"), 'w') as f:
                            for cb in crop_boxes:
                                f.write(pixel_to_yolo(cb, SLICE_SIZE, SLICE_SIZE))

if __name__ == "__main__":
    print(f"🚀 Starting Slicing Process for {SUBSETS}...")
    for subset in SUBSETS:
        slice_subset(subset)
    print("\n✅ All Done! Check 'datasets/DOTA_Sliced'")