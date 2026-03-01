readme

# 🦅 Tri-Focal Deep Learning Ensemble for Aerial Tiny Object Detection

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3.209-black?logo=yolo&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-2.5_Flash-8E75B2?logo=googlebard&logoColor=white)
![Hardware](https://img.shields.io/badge/VRAM_Constraint-4GB_RTX_3050-red)

## 📌 Project Overview
Detecting sub-16-pixel targets in high-resolution aerial imagery (DOTA dataset) is notoriously difficult due to extreme scale variations, dense packing, and complex backgrounds. This project introduces the **Tri-Focal Ensemble Architecture**, a novel deep learning pipeline that mathematically fuses the bounding box telemetry of three distinct neural networks using Weighted Box Fusion (WBF). 

Additionally, this pipeline bridges raw computer vision with Vision-Language Models (VLMs) by integrating **Gemini 2.5 Flash** to autonomously generate tactical, semantic situation reports based on the ensemble's detections.

Designed and optimized specifically to train and infer on highly constrained consumer hardware (4GB VRAM), this project serves as a capstone research implementation for B.Tech Artificial Intelligence and Data Science.


## 🧠 The Tri-Focal Architecture

Instead of relying on a single monolithic model, this architecture distributes the cognitive load across three specialized models:

1. **The Attention Specialist (`EfficientCBAM-YOLOv8`)**: A custom-modified YOLOv8 architecture integrating Convolutional Block Attention Modules (CBAM) to focus heavily on the morphological edges of microscopic targets without bleeding into the background.
2. **The Context Specialist (`RT-DETR-L`)**: Operates at a 512p resolution to grasp the global relationships of the scene (e.g., identifying water vs. tarmac) to reduce false positives.
3. **The Information Guardian (`YOLOv9-T`)**: Acts as a lightweight, highly efficient secondary filter to secure final detections and maintain high recall.

### 🧬 Fusion & Reasoning Pipeline
* **Weighted Box Fusion (WBF)**: Bypasses standard Non-Maximum Suppression (NMS) by calculating the mathematical average of overlapping bounding boxes from all three models, resulting in highly precise localization.
* **Cascaded Semantic Reasoning (Gemini 2.5 Flash)**: Fused visual data is passed to a multimodal LLM to translate raw coordinate arrays into human-readable tactical intelligence.


## 📊 Performance Metrics (DOTA Dataset)

Evaluated formally using `torchmetrics` across the validation split. The ensemble achieves exceptional localization on sub-16-pixel targets.

| Metric | Score | Note |
| :--- | :--- | :--- |
| **mAP@50** | **73.27%** | Demonstrates highly robust recall and target acquisition. |
| **mAP@75** | **54.21%** | Proves extremely tight bounding box precision via EfficientCBAM. |
| **mAP@50-95** | **46.84%** | Highly competitive strict-average metric for tiny aerial targets. |

## ⚙️ Hardware & Optimization
This entire pipeline was successfully trained on a **single NVIDIA RTX 3050 (4GB VRAM)**. 
Memory bottlenecks were bypassed using:
* Automatic Mixed Precision (AMP / FP16).
* Strategic validation-phase isolation (`val=False` during heavy epoch loads).
* CPU-offloaded masking for complex Transformer evaluations.

## 🚀 Installation & Setup

1. **Clone the repository:**

   git clone [https://github.com/salmanMS2005/Tri-Focal-Aerial-Detection.git](https://github.com/salmanMS2005/Tri-Focal-Aerial-Detection.git)
   cd Tri-Focal-Aerial-Detection

2. **Create a virtual environment and install dependencies:**

python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
pip install ultralytics ensemble-boxes torchmetrics pycocotools opencv-python google-genai

3. **Configure API Keys:**
To use the Semantic Reasoner, you must have a Google AI Studio API key. Insert your key into the designated variable inside `vlm_semantic_reasoner.py`.

## 💻 How to Run

### 1. Visual Inference (WBF)

To run the ensemble on your test images and generate fused bounding boxes:

python inference_trifocal_wbf.py

*Outputs are saved to `runs/ensemble_output/`.*

### 2. Formal Evaluation

To calculate the strict mAP metrics across your dataset using TorchMetrics:

python eval_ensemble_metrics.py

### 3. VLM Semantic Reasoning

To generate a tactical situation report using Gemini 2.5 Flash on your freshly inferred images:

python vlm_semantic_reasoner.py

**Example VLM Output:**

> **🤖 GEMINI TACTICAL SITUATION REPORT**
> **Scene Overview:** The image depicts a highly active commercial maritime port, characterized by massive shipping containers and open water docks.
> **Detection Summary:** The ensemble successfully located 14 docked ships and 2 harbor cranes.
> **Strategic Conclusion:** The port is currently operating at high capacity with multiple vessels engaged in active loading protocols.



## 👨‍💻 Author

**SALMAN M.S.**

* B.Tech Artificial Intelligence and Data Science
* [LinkedIn](https://www.google.com/search?q=https://www.linkedin.com/in/salman-m-s-97ab15259/) | [GitHub](https://www.google.com/search?q=https://github.com/salmanMS2005)
