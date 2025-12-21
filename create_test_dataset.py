#!/usr/bin/env python
"""
create_test_dataset.py
Create a small test dataset for training
"""

import os
import numpy as np
from PIL import Image
import random
from pathlib import Path

def create_test_dataset(num_images=50, dataset_dir="poultry_dataset"):
    """
    Create a test dataset with synthetic images and labels
    
    Args:
        num_images: Number of test images to create
        dataset_dir: Root dataset directory
    """
    
    print(f"Creating test dataset with {num_images} images...")
    
    # Create directories
    train_img_dir = Path(f"{dataset_dir}/images/train")
    train_lbl_dir = Path(f"{dataset_dir}/labels/train")
    val_img_dir = Path(f"{dataset_dir}/images/val")
    val_lbl_dir = Path(f"{dataset_dir}/labels/val")
    
    for dir_path in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Create training images
    print(f"Creating {int(num_images * 0.8)} training images...")
    for i in range(int(num_images * 0.8)):
        # Create random image
        img_array = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        # Add some random rectangles (simulating birds)
        num_birds = random.randint(1, 4)
        for _ in range(num_birds):
            # Random bird position and size
            x_center = random.uniform(0.1, 0.9)
            y_center = random.uniform(0.1, 0.9)
            width = random.uniform(0.05, 0.3)
            height = random.uniform(0.05, 0.3)
            
            # Draw rectangle on image
            x1 = int((x_center - width/2) * 640)
            y1 = int((y_center - height/2) * 480)
            x2 = int((x_center + width/2) * 640)
            y2 = int((y_center + height/2) * 480)
            
            img_array[max(0,y1):min(480,y2), max(0,x1):min(640,x2)] = [255, 0, 0]
        
        # Save image
        img_path = train_img_dir / f"train_{i:04d}.jpg"
        Image.fromarray(img_array).save(img_path)
        
        # Create label file (YOLO format)
        lbl_path = train_lbl_dir / f"train_{i:04d}.txt"
        with open(lbl_path, 'w') as f:
            for _ in range(num_birds):
                x_center = random.uniform(0.1, 0.9)
                y_center = random.uniform(0.1, 0.9)
                width = random.uniform(0.05, 0.3)
                height = random.uniform(0.05, 0.3)
                f.write(f"0 {x_center:.4f} {y_center:.4f} {width:.4f} {height:.4f}\n")
        
        if (i + 1) % 10 == 0:
            print(f"  Created {i + 1} training images...")
    
    # Create validation images
    print(f"Creating {int(num_images * 0.2)} validation images...")
    for i in range(int(num_images * 0.2)):
        # Create random image
        img_array = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        # Add some random rectangles (simulating birds)
        num_birds = random.randint(1, 4)
        for _ in range(num_birds):
            x_center = random.uniform(0.1, 0.9)
            y_center = random.uniform(0.1, 0.9)
            width = random.uniform(0.05, 0.3)
            height = random.uniform(0.05, 0.3)
            
            x1 = int((x_center - width/2) * 640)
            y1 = int((y_center - height/2) * 480)
            x2 = int((x_center + width/2) * 640)
            y2 = int((y_center + height/2) * 480)
            
            img_array[max(0,y1):min(480,y2), max(0,x1):min(640,x2)] = [255, 0, 0]
        
        # Save image
        img_path = val_img_dir / f"val_{i:04d}.jpg"
        Image.fromarray(img_array).save(img_path)
        
        # Create label file
        lbl_path = val_lbl_dir / f"val_{i:04d}.txt"
        with open(lbl_path, 'w') as f:
            for _ in range(num_birds):
                x_center = random.uniform(0.1, 0.9)
                y_center = random.uniform(0.1, 0.9)
                width = random.uniform(0.05, 0.3)
                height = random.uniform(0.05, 0.3)
                f.write(f"0 {x_center:.4f} {y_center:.4f} {width:.4f} {height:.4f}\n")
        
        if (i + 1) % 5 == 0:
            print(f"  Created {i + 1} validation images...")
    
    print(f"\n✓ Test dataset created successfully!")
    print(f"  Training images: {len(list(train_img_dir.glob('*.jpg')))}")
    print(f"  Training labels: {len(list(train_lbl_dir.glob('*.txt')))}")
    print(f"  Validation images: {len(list(val_img_dir.glob('*.jpg')))}")
    print(f"  Validation labels: {len(list(val_lbl_dir.glob('*.txt')))}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create test dataset")
    parser.add_argument("--num-images", type=int, default=50, help="Number of test images")
    parser.add_argument("--dataset", type=str, default="poultry_dataset", help="Dataset directory")
    
    args = parser.parse_args()
    
    create_test_dataset(num_images=args.num_images, dataset_dir=args.dataset)
    
    print("\nNow you can train with:")
    print(f"  python fine_tune.py --train --model s --epochs 10")
