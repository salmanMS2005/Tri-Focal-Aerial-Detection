import cv2
import numpy as np
from ultralytics import YOLO, RTDETR
from ensemble_boxes import weighted_boxes_fusion
import os

# --- PATH CONFIGURATION ---
# UPDATE THESE to point to your actual best.pt files in the runs/ folder
MODEL_CBAM_PATH = 'runs/detect/train_custom/weights/best.pt' # Your custom model
MODEL_RTDETR_PATH = 'runs/detect/train_rtdetr/weights/best.pt'
MODEL_YOLOV9_PATH = 'runs/detect/train_yolov9/weights/best.pt'

# Ensemble Weights: Giving slight priority to your custom CBAM model
WEIGHTS = [2, 1, 1] 
IOU_THR = 0.5
SKIP_BOX_THR = 0.05 # Minimum confidence to keep a box

def normalize_boxes(boxes, w, h):
    boxes[:, [0, 2]] /= w
    boxes[:, [1, 3]] /= h
    boxes = np.clip(boxes, 0.0, 1.0)
    return boxes

def get_predictions(model, img_path):
    results = model.predict(img_path, conf=0.1, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    labels = results.boxes.cls.cpu().numpy()
    return boxes, scores, labels

def run_ensemble(img_path, output_dir="runs/ensemble_output"):
    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(img_path)
    h, w, _ = img.shape

    # 1. Load Models
    print("Loading models...")
    model_cbam = YOLO(MODEL_CBAM_PATH)
    model_rtdetr = RTDETR(MODEL_RTDETR_PATH)
    model_yolov9 = YOLO(MODEL_YOLOV9_PATH)

    # 2. Extract Predictions
    print(f"Running inference on {os.path.basename(img_path)}...")
    b1, s1, l1 = get_predictions(model_cbam, img_path)
    b2, s2, l2 = get_predictions(model_rtdetr, img_path)
    b3, s3, l3 = get_predictions(model_yolov9, img_path)

    # 3. Format for WBF (Normalize)
    boxes_list = [normalize_boxes(b1, w, h), normalize_boxes(b2, w, h), normalize_boxes(b3, w, h)]
    scores_list = [s1, s2, s3]
    labels_list = [l1, l2, l3]

    # 4. Apply Weighted Box Fusion
    print("Fusing boxes via WBF...")
    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list, scores_list, labels_list, 
        weights=WEIGHTS, iou_thr=IOU_THR, skip_box_thr=SKIP_BOX_THR
    )

    final_detections = []
    
    # 5. Denormalize & Draw Results
    for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
        x1, y1, x2, y2 = int(box[0]*w), int(box[1]*h), int(box[2]*w), int(box[3]*h)
        final_detections.append({"box": [x1, y1, x2, y2], "score": score, "label": int(label)})
        
        # Draw on image
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"Conf: {score:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    save_path = os.path.join(output_dir, "fused_" + os.path.basename(img_path))
    cv2.imwrite(save_path, img)
    print(f"✅ Saved fused image to {save_path}")
    
    return img, final_detections

if __name__ == "__main__":
    # Test it on one of your sliced DOTA images
    test_image = "datasets/DOTA/DOTA_Sliced/images/val/P0001_0_0.png" # Adjust to a real image name
    run_ensemble(test_image)