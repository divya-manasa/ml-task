#!/usr/bin/env python
"""
fine_tune.py - CORRECTED FOR CPU/GPU COMPATIBILITY
Fine-tune YOLOv8 on custom poultry dataset
Default settings optimized for CPU training
"""

from ultralytics import YOLO
from pathlib import Path
import argparse
import os

def fine_tune_model(dataset_yaml_path, model_size="m", epochs=30, batch_size=8, 
                   imgsz=416, device="cpu", patience=20):
    """
    Fine-tune YOLOv8 on custom poultry dataset
    
    Args:
        dataset_yaml_path: Path to data.yaml
        model_size: yolov8n/s/m/l/x (nano to xlarge)
        epochs: Training epochs
        batch_size: Batch size (smaller for CPU)
        imgsz: Image size (smaller for CPU)
        device: GPU device ('cpu' default, or '0' for GPU)
        patience: Early stopping patience
    """
    
    print("=" * 70)
    print("YOLOV8 FINE-TUNING ON POULTRY DATASET")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Dataset: {dataset_yaml_path}")
    print(f"  Model: yolov8{model_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {imgsz}")
    print(f"  Device: {device}")
    print(f"  Patience: {patience}\n")
    
    # Load pretrained model
    model = YOLO(f'yolov8{model_size}.pt')
    print(f"✓ Loaded YOLOv8{model_size} pretrained model\n")
    
    # Train on custom dataset
    print("Starting training...")
    results = model.train(
        data=dataset_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        patience=patience,
        device=device,
        save=True,
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        flipud=0.5,
        fliplr=0.5,
        degrees=10,
        translate=0.1,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        verbose=True,
        project="runs/detect",
        name="poultry_finetune",
    )
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    
    best_model_path = f"{results.save_dir}/weights/best.pt"
    print(f"\n✓ Best model saved to: {best_model_path}")
    print(f"✓ Results directory: {results.save_dir}")
    
    return results

def validate_model(model_path, dataset_yaml_path):
    """
    Validate fine-tuned model
    
    Args:
        model_path: Path to trained model
        dataset_yaml_path: Path to data.yaml
    """
    
    print("\n" + "=" * 70)
    print("MODEL VALIDATION")
    print("=" * 70)
    print(f"\nModel: {model_path}")
    print(f"Dataset: {dataset_yaml_path}\n")
    
    model = YOLO(model_path)
    metrics = model.val(data=dataset_yaml_path)
    
    print("\n" + "=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)
    print(f"\nmAP50:    {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    
    return metrics

def test_model_on_images(model_path, image_dir, conf_thresh=0.3):
    """
    Test fine-tuned model on image directory
    
    Args:
        model_path: Path to trained model
        image_dir: Directory containing test images
        conf_thresh: Confidence threshold
    """
    
    print("\n" + "=" * 70)
    print("TESTING ON IMAGES")
    print("=" * 70)
    print(f"\nModel: {model_path}")
    print(f"Image directory: {image_dir}")
    print(f"Confidence threshold: {conf_thresh}\n")
    
    model = YOLO(model_path)
    
    results = model.predict(
        source=image_dir,
        conf=conf_thresh,
        iou=0.45,
        save=True,
        save_txt=True,
        project="runs/detect",
        name="test_results",
    )
    
    print(f"\n✓ Predictions saved to: runs/detect/test_results")
    
    return results

def test_model_on_video(model_path, video_path, conf_thresh=0.3):
    """
    Test fine-tuned model on video
    
    Args:
        model_path: Path to trained model
        video_path: Path to video file
        conf_thresh: Confidence threshold
    """
    
    print("\n" + "=" * 70)
    print("TESTING ON VIDEO")
    print("=" * 70)
    print(f"\nModel: {model_path}")
    print(f"Video: {video_path}")
    print(f"Confidence threshold: {conf_thresh}\n")
    
    model = YOLO(model_path)
    
    results = model.predict(
        source=video_path,
        conf=conf_thresh,
        iou=0.45,
        save=True,
        save_txt=True,
        project="runs/detect",
        name="video_results",
    )
    
    print(f"\n✓ Results saved to: runs/detect/video_results")
    
    return results

def export_model(model_path, export_format="onnx"):
    """
    Export fine-tuned model to different formats
    
    Args:
        model_path: Path to trained model
        export_format: Format to export (pt, onnx, torchscript, pb, etc.)
    """
    
    print(f"\nExporting model to {export_format}...")
    
    model = YOLO(model_path)
    model.export(format=export_format)
    
    print(f"✓ Model exported")

# Main execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 on poultry dataset"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train new model"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate model"
    )
    parser.add_argument(
        "--test-images",
        type=str,
        help="Test on image directory"
    )
    parser.add_argument(
        "--test-video",
        type=str,
        help="Test on video file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="m",
        help="Model size (n/s/m/l/x, default: m)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="poultry_dataset/data.yaml",
        help="Path to data.yaml"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of epochs (default: 30 for CPU)"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size (default: 8 for CPU)"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Image size (default: 416 for CPU)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device: 'cpu' or GPU device number '0' (default: cpu)"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/detect/poultry_finetune/weights/best.pt",
        help="Path to trained weights"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.3,
        help="Confidence threshold for predictions"
    )
    parser.add_argument(
        "--export",
        type=str,
        help="Export model format (onnx, torchscript, pb, etc.)"
    )
    
    args = parser.parse_args()
    
    # Default: train + validate
    if not any([args.train, args.validate, args.test_images, args.test_video, args.export]):
        args.train = True
        args.validate = True
    
    if args.train:
        print("\n[1/3] Training model...")
        results = fine_tune_model(
            args.dataset,
            model_size=args.model,
            epochs=args.epochs,
            batch_size=args.batch,
            imgsz=args.imgsz,
            device=args.device
        )
    
    if args.validate:
        print("\n[2/3] Validating model...")
        if not os.path.exists(args.weights):
            print(f"⚠ Model not found: {args.weights}")
        else:
            validate_model(args.weights, args.dataset)
    
    if args.test_images:
        print("\n[3/3] Testing on images...")
        test_model_on_images(args.weights, args.test_images, conf_thresh=args.conf)
    
    if args.test_video:
        print("\n[3/3] Testing on video...")
        test_model_on_video(args.weights, args.test_video, conf_thresh=args.conf)
    
    if args.export:
        print(f"\n[4/4] Exporting model to {args.export}...")
        export_model(args.weights, export_format=args.export)
    
    print("\n✓ Done!")