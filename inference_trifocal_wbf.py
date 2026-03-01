import cv2
import numpy as np
from ultralytics import YOLO, RTDETR
from ensemble_boxes import weighted_boxes_fusion
import os
import glob

# --- 1. ABSOLUTE PATH CONFIGURATION ---
MODEL_CBAM_PATH = r"D:\YOLOv8_DOTA_Project\DOTA_Tiny_Project\EfficientCBAM_Tiny_Sliced_Run1\weights\best.pt" 
MODEL_RTDETR_PATH = r"D:\YOLOv8_DOTA_Project\runs\detect\train_rtdetr_512_protected\weights\best.pt"
MODEL_YOLOV9_PATH = r"D:\YOLOv8_DOTA_Project\runs\detect\train_yolov9t\weights\best.pt"

# Ensemble Weights
WEIGHTS = [2, 1, 1] 
IOU_THR = 0.5
SKIP_BOX_THR = 0.15 

def normalize_boxes(boxes, w, h):
    if len(boxes) == 0:
        return boxes
    boxes[:, [0, 2]] /= w
    boxes[:, [1, 3]] /= h
    boxes = np.clip(boxes, 0.0, 1.0) 
    return boxes

def get_predictions(model, img_path, force_cpu=False):
    # 🛡️ THE FIX: Force CPU inference if requested to bypass the Ultralytics tensor bug
    inference_device = 'cpu' if force_cpu else 0
    
    results = model.predict(img_path, conf=0.1, verbose=False, device=inference_device)[0]
    if len(results.boxes) == 0:
        return np.array([]), np.array([]), np.array([])
        
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    labels = results.boxes.cls.cpu().numpy()
    return boxes, scores, labels

def run_ensemble(img_path, output_dir="runs/ensemble_output"):
    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ ERROR: Could not read image at {img_path}")
        return
        
    h, w, _ = img.shape

    # 1. Load Models
    print("🧠 Loading Tri-Focal Models...")
    model_cbam = YOLO(MODEL_CBAM_PATH)
    model_rtdetr = RTDETR(MODEL_RTDETR_PATH)
    model_yolov9 = YOLO(MODEL_YOLOV9_PATH)

    # 2. Extract Predictions
    print(f"👁️ Running inference on {os.path.basename(img_path)}...")
    b1, s1, l1 = get_predictions(model_cbam, img_path)
    
    # 🛡️ Shielding RT-DETR by keeping its math strictly on the CPU
    b2, s2, l2 = get_predictions(model_rtdetr, img_path, force_cpu=True)
    
    b3, s3, l3 = get_predictions(model_yolov9, img_path)

    # 3. Format for WBF
    boxes_list = [normalize_boxes(b1, w, h), normalize_boxes(b2, w, h), normalize_boxes(b3, w, h)]
    scores_list = [s1, s2, s3]
    labels_list = [l1, l2, l3]
    
    # Filter empty predictions
    valid_indices = [i for i, b in enumerate(boxes_list) if len(b) > 0]
    boxes_list = [boxes_list[i] for i in valid_indices]
    scores_list = [scores_list[i] for i in valid_indices]
    labels_list = [labels_list[i] for i in valid_indices]
    filtered_weights = [WEIGHTS[i] for i in valid_indices]

    if not boxes_list:
        print("⚠️ No objects detected by any model.")
        return

    # 4. Apply Weighted Box Fusion
    print("🧬 Fusing boxes via WBF...")
    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list, scores_list, labels_list, 
        weights=filtered_weights, iou_thr=IOU_THR, skip_box_thr=SKIP_BOX_THR
    )

    class_names = {0: 'plane', 1: 'ship', 2: 'harbor', 3: 'bridge', 4: 'helicopter'}

    # 5. Denormalize & Draw Results
    for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
        x1, y1, x2, y2 = int(box[0]*w), int(box[1]*h), int(box[2]*w), int(box[3]*h)
        label_id = int(label)
        class_name = class_names.get(label_id, str(label_id))
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label_text = f"{class_name} {score:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - 20), (x1 + text_w, y1), (0, 255, 0), -1)
        cv2.putText(img, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    save_path = os.path.join(output_dir, "fused_" + os.path.basename(img_path))
    cv2.imwrite(save_path, img)
    print(f"✅ Saved fused image to {save_path}")

if __name__ == "__main__":
    import random 
    
    val_images_dir = r"D:\YOLOv8_DOTA_Project\datasets\DOTA_Sliced\images\val"
    test_images = glob.glob(os.path.join(val_images_dir, "*.jpg")) + glob.glob(os.path.join(val_images_dir, "*.png"))
    
    if test_images:
        # 🚀 Upgraded to 50 random images!
        num_images = min(50, len(test_images))
        selected_images = random.sample(test_images, num_images)
        
        print(f"\n📸 Selected {num_images} random images for MASSIVE batch inference...\n")
        
        # Added a counter (i) so you can track the progress in the terminal
        for i, img_path in enumerate(selected_images, 1):
            print(f"\n--- Processing Image [{i}/{num_images}] ---")
            run_ensemble(img_path)
            
        print("\n🎉 Batch inference complete! Open 'runs/ensemble_output' to view all 50 images.")
    else:
        print(f"❌ ERROR: No images found in {val_images_dir}")