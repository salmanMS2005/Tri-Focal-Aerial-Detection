import os
from ultralytics import RTDETR, YOLO

def train_specialists():
    data_path = r"D:\YOLOv8_DOTA_Project\datasets\data.yaml" 
    
    print(f"🔍 Checking for dataset file at: {data_path}")
    if not os.path.exists(data_path):
        print("❌ ERROR: The file STILL does not exist at this path.")
        return
    print("✅ data.yaml found successfully! Booting up models...\n")

    # --- 1. Train RT-DETR (The Context Specialist) ---
    print("🚀 Training RT-DETR (Aggressive 4GB VRAM Settings)...")
    # Reverted to the official 'rtdetr-l.pt'
    model_rtdetr = RTDETR('rtdetr-l.pt') 
    model_rtdetr.train(
        data=data_path, 
        epochs=50, 
        # --- EXTREME MEMORY SAVING MODE ---
        imgsz=512,  # Matches your custom model's safe resolution
        batch=1,    # Absolute minimum batch size
        workers=0,  
        amp=False,
        project='runs/detect', 
        name='train_rtdetr_512'
    )

    # --- 2. Train YOLOv9 (The Information Guardian) ---
    print("🚀 Training YOLOv9-T (Tiny version for 4GB VRAM)...")
    # Using the lightest YOLOv9 model to ensure it fits easily
    model_yolov9 = YOLO('yolov9t.pt')
    model_yolov9.train(
        data=data_path, 
        epochs=50, 
        imgsz=512, 
        batch=2,    # YOLO is lighter than RT-DETR, so batch 2 should be safe here
        workers=0,  
        amp=False,
        project='runs/detect', 
        name='train_yolov9t'
    )

if __name__ == '__main__':
    train_specialists()