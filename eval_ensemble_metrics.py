import os
import glob
import cv2
import torch
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO, RTDETR
from ensemble_boxes import weighted_boxes_fusion
from torchmetrics.detection.mean_ap import MeanAveragePrecision

# --- 1. ABSOLUTE PATH CONFIGURATION ---
MODEL_CBAM_PATH = r"D:\YOLOv8_DOTA_Project\DOTA_Tiny_Project\EfficientCBAM_Tiny_Sliced_Run1\weights\best.pt" 
MODEL_RTDETR_PATH = r"D:\YOLOv8_DOTA_Project\runs\detect\train_rtdetr_512_protected\weights\best.pt"
MODEL_YOLOV9_PATH = r"D:\YOLOv8_DOTA_Project\runs\detect\train_yolov9t\weights\best.pt"

VAL_IMG_DIR = r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\images\val"
VAL_LBL_DIR = r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\labels\val"

# Ensemble Weights & Thresholds
WEIGHTS = [2, 1, 1] 
IOU_THR = 0.5
SKIP_BOX_THR = 0.001  # Lowered for evaluation to calculate full Precision-Recall curve

# --- HELPER FUNCTIONS ---
def normalize_boxes(boxes, w, h):
    if len(boxes) == 0:
        return boxes
    boxes[:, [0, 2]] /= w
    boxes[:, [1, 3]] /= h
    boxes = np.clip(boxes, 0.0, 1.0) 
    return boxes

def get_predictions(model, img_path, force_cpu=False):
    inference_device = 'cpu' if force_cpu else 0
    results = model.predict(img_path, conf=0.001, verbose=False, device=inference_device)[0]
    
    if len(results.boxes) == 0:
        return np.array([]), np.array([]), np.array([])
        
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    labels = results.boxes.cls.cpu().numpy()
    return boxes, scores, labels

def load_ground_truth(label_path, img_w, img_h):
    # DOTA YOLO format: class_id cx cy w h (normalized)
    boxes, labels = [], []
    if not os.path.exists(label_path):
        return np.array([]), np.array([])
        
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) == 5:
                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                
                # Convert normalized cx,cy,w,h to absolute x1,y1,x2,y2
                x1 = (cx - w / 2) * img_w
                y1 = (cy - h / 2) * img_h
                x2 = (cx + w / 2) * img_w
                y2 = (cy + h / 2) * img_h
                
                boxes.append([x1, y1, x2, y2])
                labels.append(class_id)
                
    return np.array(boxes), np.array(labels)

def evaluate_ensemble():
    print("🧠 Loading Tri-Focal Models for Evaluation...")
    model_cbam = YOLO(MODEL_CBAM_PATH)
    model_rtdetr = RTDETR(MODEL_RTDETR_PATH)
    model_yolov9 = YOLO(MODEL_YOLOV9_PATH)

    # Initialize TorchMetrics mAP calculator
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox')

    val_images = glob.glob(os.path.join(VAL_IMG_DIR, "*.jpg")) + glob.glob(os.path.join(VAL_IMG_DIR, "*.png"))
    print(f"📊 Starting Evaluation on {len(val_images)} validation images...\n")

    # Loop through all validation images
    for img_path in tqdm(val_images, desc="Evaluating Ensemble"):
        img_name = os.path.basename(img_path)
        label_name = img_name.rsplit('.', 1)[0] + '.txt'
        label_path = os.path.join(VAL_LBL_DIR, label_name)
        
        img = cv2.imread(img_path)
        if img is None: continue
        img_h, img_w, _ = img.shape

        # 1. Get Ground Truth
        gt_boxes, gt_labels = load_ground_truth(label_path, img_w, img_h)
        target = [
            dict(
                boxes=torch.tensor(gt_boxes, dtype=torch.float32) if len(gt_boxes) > 0 else torch.empty((0, 4), dtype=torch.float32),
                labels=torch.tensor(gt_labels, dtype=torch.int64) if len(gt_labels) > 0 else torch.empty((0,), dtype=torch.int64),
            )
        ]

        # 2. Get Predictions
        b1, s1, l1 = get_predictions(model_cbam, img_path)
        b2, s2, l2 = get_predictions(model_rtdetr, img_path, force_cpu=True) # Protected from bug
        b3, s3, l3 = get_predictions(model_yolov9, img_path)

        # 3. Prepare for WBF
        boxes_list = [normalize_boxes(b1, img_w, img_h), normalize_boxes(b2, img_w, img_h), normalize_boxes(b3, img_w, img_h)]
        scores_list = [s1, s2, s3]
        labels_list = [l1, l2, l3]
        
        valid_indices = [i for i, b in enumerate(boxes_list) if len(b) > 0]
        boxes_list = [boxes_list[i] for i in valid_indices]
        scores_list = [scores_list[i] for i in valid_indices]
        labels_list = [labels_list[i] for i in valid_indices]
        filtered_weights = [WEIGHTS[i] for i in valid_indices]

        abs_fused_boxes = []
        fused_scores = []
        fused_labels = []

        if boxes_list:
            # 4. Fuse Boxes
            f_boxes, f_scores, f_labels = weighted_boxes_fusion(
                boxes_list, scores_list, labels_list, 
                weights=filtered_weights, iou_thr=IOU_THR, skip_box_thr=SKIP_BOX_THR
            )
            
            # Convert normalized WBF output back to absolute coords for TorchMetrics
            for box, score, label in zip(f_boxes, f_scores, f_labels):
                x1, y1, x2, y2 = box[0]*img_w, box[1]*img_h, box[2]*img_w, box[3]*img_h
                abs_fused_boxes.append([x1, y1, x2, y2])
                fused_scores.append(score)
                fused_labels.append(int(label))

        preds = [
            dict(
                boxes=torch.tensor(abs_fused_boxes, dtype=torch.float32) if len(abs_fused_boxes) > 0 else torch.empty((0, 4), dtype=torch.float32),
                scores=torch.tensor(fused_scores, dtype=torch.float32) if len(fused_scores) > 0 else torch.empty((0,), dtype=torch.float32),
                labels=torch.tensor(fused_labels, dtype=torch.int64) if len(fused_labels) > 0 else torch.empty((0,), dtype=torch.int64),
            )
        ]

        # 5. Update Metric Tracker
        metric.update(preds, target)

    # 6. Compute Final IEEE Metrics
    print("\n🧮 Computing Final mAP Scores (This may take a minute)...")
    results = metric.compute()
    
    print("\n" + "="*50)
    print("🏆 TRI-FOCAL ENSEMBLE FINAL RESULTS 🏆")
    print("="*50)
    print(f"mAP@50       : {results['map_50'].item():.4f}")
    print(f"mAP@50-95    : {results['map'].item():.4f}")
    print(f"mAP@75       : {results['map_75'].item():.4f}")
    print("="*50)
    print("Ready for IEEE Publication!")

if __name__ == "__main__":
    evaluate_ensemble()