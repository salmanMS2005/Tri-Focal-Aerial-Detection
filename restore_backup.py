import shutil
from pathlib import Path

dataset_root = Path('datasets/DOTA')
backup = dataset_root / 'backup_original'

if backup.exists():
    # Remove current folders
    if (dataset_root / 'images').exists():
        shutil.rmtree(dataset_root / 'images')
    if (dataset_root / 'labels').exists():
        shutil.rmtree(dataset_root / 'labels')
    
    # Restore from backup
    shutil.copytree(backup / 'images', dataset_root / 'images')
    shutil.copytree(backup / 'labels', dataset_root / 'labels')
    print("✓ Restored from backup successfully")
else:
    print("ERROR: No backup found")
