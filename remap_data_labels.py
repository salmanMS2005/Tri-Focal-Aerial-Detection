import os

# ---------------- CONFIGURATION ----------------
# Paths relative to your ROOT folder (D:/YOLOv8_DOTA_Project/)
TRAIN_LABELS_PATH = "datasets/DOTA/labels/train"
VAL_LABELS_PATH   = "datasets/DOTA/labels/val"

# Mapping: {Old_ID: New_ID}
ID_MAPPING = {
    0: 0,   # plane -> plane
    1: 1,   # ship -> ship
    7: 2,   # harbor -> harbor
    8: 3,   # bridge -> bridge
    10: 4   # helicopter -> helicopter
}
# -----------------------------------------------

def process_folder(folder_path):
    if not os.path.exists(folder_path):
        print(f"❌ Error: Folder not found at: {folder_path}")
        return

    print(f"🔄 Processing: {folder_path}...")
    files = [f for f in os.listdir(folder_path) if f.endswith(".txt")]
    
    if not files:
        print(f"⚠️ Warning: No .txt files found in {folder_path}")
        return

    modified_count = 0
    for filename in files:
        file_path = os.path.join(folder_path, filename)
        with open(file_path, "r") as f:
            lines = f.readlines()
            
        new_lines = []
        has_changes = False
        for line in lines:
            parts = line.strip().split()
            if not parts: continue
            try:
                old_id = int(parts[0])
                if old_id in ID_MAPPING:
                    new_id = ID_MAPPING[old_id]
                    new_line = f"{new_id} " + " ".join(parts[1:]) + "\n"
                    new_lines.append(new_line)
                    if new_id != old_id: has_changes = True
                else:
                    has_changes = True 
            except ValueError: continue

        if has_changes or len(new_lines) != len(lines):
            with open(file_path, "w") as f:
                f.writelines(new_lines)
            modified_count += 1

    print(f"✅ Finished {folder_path}. Modified {modified_count} files.")

if __name__ == "__main__":
    print("🚀 Starting Label Remapping...")
    confirm = input("⚠️ This will overwrite label files. Proceed? (y/n): ")
    if confirm.lower() == 'y':
        process_folder(TRAIN_LABELS_PATH)
        process_folder(VAL_LABELS_PATH)
        print("\n🎉 Done! Now run 'train_custom_yolo.py'")
    else:
        print("❌ Aborted.")
