import os
import google.generativeai as genai
from PIL import Image

def run_vlm_analysis():
    # --- 1. API CONFIGURATION ---
    GEMINI_API_KEY = "AIzaSyAktJNqJ62mKCgJgC1tZ0AH7rXMr1dko94"  
    
    # --- 2. TARGET IMAGE SELECTION ---
    # Type the exact name of the image you want to analyze here:
    TARGET_IMAGE = "fused_P2756_0_3276.jpg" 
    
    # Configure the SDK
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-2.5-flash')

    # Construct the full path
    output_dir = r"D:\YOLOv8_DOTA_Project\runs\ensemble_output"
    image_path = os.path.join(output_dir, TARGET_IMAGE)
    
    # Safety check to make sure you spelled the file name correctly
    if not os.path.exists(image_path):
        print(f"❌ ERROR: Could not find '{TARGET_IMAGE}' inside the {output_dir} folder.")
        print("Double-check the spelling!")
        return
        
    print(f"📸 Loading your selected annotated image: {TARGET_IMAGE}")
    img = Image.open(image_path)

    # --- 3. THE REASONING PROMPT ---
    prompt = """
    You are an expert aerial intelligence analyst. 
    I am feeding you an image that has just been processed by my custom 'Tri-Focal Deep Learning Ensemble'. 
    The green bounding boxes and labels indicate the precise locations of tiny targets (such as planes, ships, harbors, bridges, or helicopters) alongside their neural network confidence scores.

    Analyze this annotated image and provide a professional, tactical situation report. 
    Structure your report exactly with these headings:
    1. **Scene Overview**: What is the general geographical or infrastructural context (e.g., commercial port, civilian airport, open water, highway)?
    2. **Detection Summary**: What specific objects did the ensemble successfully locate?
    3. **Spatial Intelligence**: Describe the physical arrangement of these objects. Are the planes parked in a line? Are the ships docked or moving in open water?
    4. **Strategic Conclusion**: A one-sentence summary of the scene's current operational state.

    Keep the tone objective, highly analytical, and tailored for a formal academic research paper demonstration.
    """

    # --- 4. GENERATE REPORT ---
    print("🧠 Transmitting visual telemetry to Gemini 1.5 Flash for semantic reasoning...")
    try:
        response = model.generate_content([prompt, img])
        print("\n" + "="*60)
        print("🤖 GEMINI TACTICAL SITUATION REPORT 🤖")
        print("="*60)
        print(response.text)
        print("="*60 + "\n")
    except Exception as e:
        print(f"❌ ERROR connecting to Gemini: {e}")

if __name__ == "__main__":
    run_vlm_analysis()