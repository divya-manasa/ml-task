#!/usr/bin/env python
"""
download_dataset.py
Download and organize poultry dataset for YOLO training
"""

import os
import shutil
from pathlib import Path
import random
import argparse

def setup_dataset_structure(root_dir="poultry_dataset"):
    """Create directory structure for YOLO training"""
    
    dirs = [
        f"{root_dir}/images/train",
        f"{root_dir}/images/val",
        f"{root_dir}/images/test",
        f"{root_dir}/labels/train",
        f"{root_dir}/labels/val",
        f"{root_dir}/labels/test",
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {dir_path}")

def create_data_yaml(root_dir="poultry_dataset"):
    """Create data.yaml for YOLO training"""
    
    abs_path = os.path.abspath(root_dir)
    yaml_content = f"""path: {abs_path}
train: images/train
val: images/val
test: images/test
nc: 1
names: ['chicken']
"""
    
    yaml_path = f"{root_dir}/data.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    
    print(f"✓ Created: {yaml_path}")
    print(f"  Contents:\n{yaml_content}")

def split_dataset(source_dir, target_dir="poultry_dataset", 
                 train_ratio=0.8, val_ratio=0.1):
    """
    Split dataset into train/val/test with images and labels
    
    Args:
        source_dir: Directory containing images and labels
        target_dir: Target YOLO dataset directory
        train_ratio: Fraction for training (default 0.8 = 80%)
        val_ratio: Fraction for validation (default 0.1 = 10%)
                   Test = remaining (1 - train - val)
    """
    
    source_path = Path(source_dir)
    
    # Find all image files
    image_files = (
        list(source_path.glob("**/*.jpg")) +
        list(source_path.glob("**/*.jpeg")) +
        list(source_path.glob("**/*.png"))
    )
    
    if not image_files:
        print(f"⚠ No images found in {source_dir}")
        return
    
    random.shuffle(image_files)
    
    total = len(image_files)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_files = image_files[:train_size]
    val_files = image_files[train_size:train_size + val_size]
    test_files = image_files[train_size + val_size:]
    
    print(f"\nSplitting {total} images:")
    print(f"  Train: {len(train_files)} ({train_ratio*100:.0f}%)")
    print(f"  Val:   {len(val_files)} ({val_ratio*100:.0f}%)")
    print(f"  Test:  {len(test_files)} ({(1-train_ratio-val_ratio)*100:.0f}%)")
    
    # Copy images and labels
    for split, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
        for img_file in files:
            # Copy image
            dest_img = f"{target_dir}/images/{split}/{img_file.name}"
            shutil.copy(img_file, dest_img)
            
            # Copy label if exists (same name, .txt extension)
            label_file = img_file.with_suffix('.txt')
            if label_file.exists():
                dest_label = f"{target_dir}/labels/{split}/{label_file.name}"
                shutil.copy(label_file, dest_label)
        
        print(f"✓ {split}: {len(files)} images copied")

def verify_dataset(dataset_dir="poultry_dataset"):
    """Verify dataset structure and alignment"""
    
    print("\n=== Dataset Verification ===\n")
    
    for split in ["train", "val", "test"]:
        img_dir = f"{dataset_dir}/images/{split}"
        lbl_dir = f"{dataset_dir}/labels/{split}"
        
        img_path = Path(img_dir)
        lbl_path = Path(lbl_dir)
        
        if not img_path.exists():
            print(f"⚠ Missing: {img_dir}")
            continue
        
        images = list(img_path.glob("*.jpg")) + list(img_path.glob("*.png"))
        labels = list(lbl_path.glob("*.txt"))
        
        print(f"{split.upper()}:")
        print(f"  Images: {len(images)}")
        print(f"  Labels: {len(labels)}")
        
        if len(images) == 0:
            print(f"  ⚠ No images found!")
        elif len(labels) == 0:
            print(f"  ⚠ No labels found!")
        else:
            # Check alignment
            unmatched = 0
            for img in images:
                if not lbl_path / img.with_suffix('.txt').name:
                    unmatched += 1
            
            if unmatched == 0:
                print(f"  ✓ All images have matching labels")
            else:
                print(f"  ⚠ {unmatched} images missing labels")
        print()

def print_label_samples(dataset_dir="poultry_dataset", num_samples=3):
    """Print sample label contents"""
    
    print("=== Sample Labels ===\n")
    
    lbl_dir = Path(f"{dataset_dir}/labels/train")
    label_files = list(lbl_dir.glob("*.txt"))[:num_samples]
    
    for lbl_file in label_files:
        print(f"File: {lbl_file.name}")
        with open(lbl_file, 'r') as f:
            content = f.read().strip()
            if content:
                print(f"  {content}")
            else:
                print(f"  (empty)")
        print()

# Main execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Setup poultry dataset for YOLO training"
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Create directory structure"
    )
    parser.add_argument(
        "--split",
        type=str,
        help="Split dataset from source directory"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify dataset structure and alignment"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="poultry_dataset",
        help="Target dataset directory (default: poultry_dataset)"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Training ratio (default: 0.8)"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation ratio (default: 0.1)"
    )
    
    args = parser.parse_args()
    
    # Default: setup + verify
    if not (args.setup or args.split or args.verify):
        args.setup = True
        args.verify = True
    
    if args.setup:
        print("=== Setting up dataset structure ===\n")
        setup_dataset_structure(args.dataset)
        create_data_yaml(args.dataset)
    
    if args.split:
        print(f"\n=== Splitting dataset from {args.split} ===\n")
        split_dataset(
            args.split,
            args.dataset,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio
        )
    
    if args.verify:
        print(f"\n=== Verifying dataset ===")
        verify_dataset(args.dataset)
        print_label_samples(args.dataset)
    
    print("\n✓ Dataset setup complete!")
    print(f"\nUsage:")
    print(f"  Training: python fine_tune.py --train --dataset {args.dataset}/data.yaml")
