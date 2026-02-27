import torch
import torch.nn as nn
from ultralytics import YOLO

# Import your custom modules
# Make sure your folder is named 'models' and has __init__.py
from models.backbone_efficient_cbam_tiny import EfficientCBAMTinyBackbone
from models.neck_bifpn_light_cbam import LightBiFPN
from models.head_tiny_multiscale import TinyMultiScaleHead

def train():
    print("🚀 Initializing YOLOv8-EfficientCBAM-Tiny (P2-P3-P4 Architecture)...")
    
    # 1. Load dummy model (wrapper)
    model = YOLO("yolov8n.yaml") 

    # 2. INSTANTIATE MODULES
    # Backbone Output: [x1, x2, x3, x4, x5] -> [16, 24, 40, 112, 160]
    backbone = EfficientCBAMTinyBackbone()
    
    # Neck: Accepts 5 inputs from backbone
    # Returns 3 outputs: [P2, P3, P4] (Channels: 64, 64, 64)
    # We updated this in models/neck_bifpn_light_cbam.py to return Stride 4, 8, 16
    neck = LightBiFPN(channels_list=[16, 24, 40, 112, 160])
    
    # Head: Now accepts 3 inputs corresponding to [P2, P3, P4]
    # num_classes must match your DOTA dataset (5 classes)
    head = TinyMultiScaleHead(num_classes=5, in_channels=[64, 64, 64])

    # 3. OVERWRITE MODEL PIPELINE
    model.model.model = nn.Sequential(backbone, neck, head)

    # 4. CONFIGURATION FIXES (THIS IS THE PART YOU ASKED ABOUT)
    # CRITICAL: We manually set Strides for P2 (4), P3 (8), P4 (16)
    # Standard YOLO is [8, 16, 32]. We are shifting to higher resolution.
    head.stride = torch.tensor([4., 8., 16.])
    
    # Model Metadata
    model.model.nc = 5  
    model.model.names = {0: 'plane', 1: 'ship', 2: 'harbor', 3: 'bridge', 4: 'helicopter'}
    
    # Link the head explicitly to the model wrapper so YOLO internals can find it
    model.model.head = head

    # 5. FREEZE BACKBONE (Memory Optimization for 4GB GPU)
    print("❄️ Freezing EfficientNet backbone layers...")
    for param in model.model.model[0].parameters():
        param.requires_grad = False

    # 6. START TRAINING
    print("🔥 Starting Training on SLICED Dataset...")
    model.train(
        # Ensure this points to the NEW sliced dataset
        data=r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\data.yaml",
        cfg="hyp_tiny_enhanced.yaml",   
        epochs=100,
        imgsz=512,                      # 512 is safe. (640 might crash on 4GB VRAM, but try it if you dare!)
        batch=1,                        # Keep low for VRAM safety
        workers=0,                      # Required for Windows
        amp=False,                      # Required for Batch=1 stability
        project="DOTA_Tiny_Project",
        name="EfficientCBAM_Tiny_Sliced_Run1" # New folder for this run
    )

if __name__ == "__main__":
    train()