from ultralytics import YOLO
import os
import cv2

# CONFIG
model_path = r"D:\YOLOv8_DOTA_Project\DOTA_Tiny_Project\EfficientCBAM_Tiny_Sliced_Run1\weights\best.pt"
source_images = r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\images\val"
output_dir = "runs/visualize_final_victory"

# LOAD
model = YOLO(model_path)

print(f"🚀 Visualizing 80% mAP Model...")

# PREDICT
results = model.predict(
    source=source_images,
    conf=0.25,       # Higher confidence now because your model is GOOD
    iou=0.45,
    augment=True,    # Keep the TTA boost
    save=True,
    project="runs",
    name="visualize_final_victory",
    max_det=100      # Clean output
)

print(f"✅ Images saved to {output_dir}")