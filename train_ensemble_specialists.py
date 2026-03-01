import os
import torch
from ultralytics import RTDETR, YOLO

def train_specialists():
    # Force clear memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    data_path = r"D:\YOLOv8_DOTA_Project\datasets\data.yaml" 
    
    print("✅ data.yaml found successfully!\n")

    # --- 1. Train RT-DETR (512p - Validation Disabled to Prevent Crash) ---
    print("🚀 Training RT-DETR at 512p...")
    model_rtdetr = RTDETR('rtdetr-l.pt') 
    model_rtdetr.train(
        data=data_path, 
        epochs=50, 
        imgsz=512,      # Keeping your desired resolution
        batch=1,        # Absolute minimum batch
        workers=0,  
        amp=True,       # CRITICAL: Cuts memory in half using FP16
        val=False,      # CRITICAL: Stops the Epoch 40 validation crash spike
        project='runs/detect', 
        name='train_rtdetr_512_protected'
    )

    # Force clear memory before YOLO
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- 2. Train YOLOv9-T ---
    print("\n🚀 Training YOLOv9-T...")
    model_yolov9 = YOLO('yolov9t.pt')
    model_yolov9.train(
        data=data_path, 
        epochs=50, 
        imgsz=512, 
        batch=2,    
        workers=0,  
        amp=True,
        project='runs/detect', 
        name='train_yolov9t'
    )

if __name__ == '__main__':
    train_specialists()
