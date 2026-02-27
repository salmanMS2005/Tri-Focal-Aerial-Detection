import google.generativeai as genai
import cv2
import PIL.Image
from inference_trifocal_wbf import run_ensemble

# --- API SETUP ---
# You need to get an API key from Google AI Studio
genai.configure(api_key="YOUR_GEMINI_API_KEY")
model = genai.GenerativeModel('gemini-1.5-flash') 

def analyze_crop(img_array, box):
    x1, y1, x2, y2 = box
    
    # Add a small padding to the crop so the VLM has a tiny bit of context
    pad = 10
    h, w, _ = img_array.shape
    c_y1, c_y2 = max(0, y1-pad), min(h, y2+pad)
    c_x1, c_x2 = max(0, x1-pad), min(w, x2+pad)
    
    crop = img_array[c_y1:c_y2, c_x1:c_x2]
    
    if crop.size == 0:
        return "Crop too small."

    # Convert BGR (OpenCV) to RGB (PIL) for Gemini
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_img = PIL.Image.fromarray(crop_rgb)
    
    prompt = """
    You are an AI analyzing a cropped region from an aerial surveillance image.
    1. Identify the primary object.
    2. Describe its state (e.g., parked, moving, clustered).
    3. State if anything appears unusual or highly noteworthy.
    Keep the response strictly to one concise sentence.
    """
    
    response = model.generate_content([prompt, pil_img])
    return response.text

if __name__ == "__main__":
    test_image = "datasets/DOTA_Sliced/images/val/P0001_0_0.png" # Adjust
    
    # Run the Tri-Focal detector first
    img, detections = run_ensemble(test_image)
    
    print("\n🧠 --- Cascaded Semantic Reasoning ---")
    for idx, det in enumerate(detections):
        # Only query the VLM for high-confidence targets to save time/API calls
        if det['score'] > 0.4:
            print(f"Target {idx+1} [Conf: {det['score']:.2f}]: Analyzing...")
            report = analyze_crop(img, det['box'])
            print(f"   -> Report: {report.strip()}")