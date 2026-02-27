import os
import shutil
import random
from pathlib import Path

# Set paths
dataset_root = Path('datasets/DOTA')
images_dir = dataset_root / 'images'
labels_dir = dataset_root / 'labels'

# Define split ratios
train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15

print("Step 1: Scanning for images with labels...")

# Get all labeled images from current train and val
train_images = list((images_dir / 'train').glob('*.jpg')) + list((images_dir / 'train').glob('*.png'))
val_images = list((images_dir / 'val').glob('*.jpg')) + list((images_dir / 'val').glob('*.png'))

# Combine all images
all_images = train_images + val_images
print(f"Total images found: {len(all_images)}")

# Filter images that have corresponding label files
labeled_data = []  # Store tuples of (image_path, label_path)
for img in all_images:
    label_path = labels_dir / img.parent.name / (img.stem + '.txt')
    
    if label_path.exists() and label_path.stat().st_size > 0:
        labeled_data.append((img, label_path))

print(f"Images with valid labels: {len(labeled_data)}")

if len(labeled_data) == 0:
    print("ERROR: No labeled data found. Check your dataset structure.")
    exit(1)

# Shuffle for random split
random.seed(42)
random.shuffle(labeled_data)

# Calculate split indices
total = len(labeled_data)
train_end = int(total * train_ratio)
val_end = train_end + int(total * val_ratio)

# Split data
train_split = labeled_data[:train_end]
val_split = labeled_data[train_end:val_end]
test_split = labeled_data[val_end:]

print(f"\nStep 2: New split sizes:")
print(f"Train: {len(train_split)}")
print(f"Val: {len(val_split)}")
print(f"Test: {len(test_split)}")

# Create temporary directory for new split
print("\nStep 3: Creating temporary directory for new split...")
temp_dir = dataset_root / 'temp_split'
if temp_dir.exists():
    shutil.rmtree(temp_dir)

for split in ['train', 'val', 'test']:
    (temp_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
    (temp_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

# Copy files to temporary location
def copy_to_temp(data_list, split_name):
    count = 0
    for img_path, label_path in data_list:
        # Copy image
        dest_img = temp_dir / 'images' / split_name / img_path.name
        shutil.copy2(img_path, dest_img)
        
        # Copy label
        dest_label = temp_dir / 'labels' / split_name / label_path.name
        shutil.copy2(label_path, dest_label)
        count += 1
    return count

print("\nStep 4: Copying files to temporary location...")
train_copied = copy_to_temp(train_split, 'train')
val_copied = copy_to_temp(val_split, 'val')
test_copied = copy_to_temp(test_split, 'test')

print(f"Copied - Train: {train_copied}, Val: {val_copied}, Test: {test_copied}")

# Create backup of original structure
print("\nStep 5: Creating backup of original data...")
backup_dir = dataset_root / 'backup_original'
if backup_dir.exists():
    print("Backup already exists, skipping...")
else:
    shutil.copytree(images_dir, backup_dir / 'images')
    shutil.copytree(labels_dir, backup_dir / 'labels')
    print("Backup created at datasets/DOTA/backup_original")

# Remove old splits
print("\nStep 6: Removing old splits...")
for split in ['train', 'val', 'test']:
    for folder in [images_dir / split, labels_dir / split]:
        if folder.exists():
            shutil.rmtree(folder)

# Move from temp to final location
print("\nStep 7: Moving new splits to final location...")
shutil.move(str(temp_dir / 'images' / 'train'), str(images_dir / 'train'))
shutil.move(str(temp_dir / 'images' / 'val'), str(images_dir / 'val'))
shutil.move(str(temp_dir / 'images' / 'test'), str(images_dir / 'test'))

shutil.move(str(temp_dir / 'labels' / 'train'), str(labels_dir / 'train'))
shutil.move(str(temp_dir / 'labels' / 'val'), str(labels_dir / 'val'))
shutil.move(str(temp_dir / 'labels' / 'test'), str(labels_dir / 'test'))

# Clean up temp directory
shutil.rmtree(temp_dir)

print("\n✓ Dataset split complete!")
print(f"Train: {len(list((images_dir / 'train').iterdir()))} images")
print(f"Val: {len(list((images_dir / 'val').iterdir()))} images")
print(f"Test: {len(list((images_dir / 'test').iterdir()))} images")

print("\nYou can now run:")
print("model.val(data='data.yaml', split='test', device='0')")
