"""
Bird Detection Module using YOLOv8
Handles frame-by-frame bird detection with configurable confidence thresholds
"""

import logging
from typing import List, Tuple, Dict, Any
import numpy as np
import cv2
from ultralytics import YOLO
import torch

logger = logging.getLogger(__name__)


class BirdDetector:
    """
    YOLOv8-based bird detector for poultry farm CCTV videos.
    
    Attributes:
        model: Loaded YOLOv8 model
        conf_thresh: Confidence threshold for detections
        iou_thresh: IoU threshold for NMS (Non-Maximum Suppression)
        device: PyTorch device (cuda or cpu)
    """
    
    def __init__(self, model_name: str = "yolov8m.pt", 
                 conf_thresh: float = 0.5, 
                 iou_thresh: float = 0.45):
        """
        Initialize the bird detector.
        
        Args:
            model_name: YOLOv8 model identifier (yolov8n, yolov8s, yolov8m, etc.)
            conf_thresh: Confidence threshold for object detection
            iou_thresh: IoU threshold for NMS
        """
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        
        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        # Load YOLOv8 model
        try:
            self.model = YOLO(model_name)
            self.model.to(self.device)
            logger.info(f"Loaded YOLOv8 model: {model_name} on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load YOLOv8 model: {e}")
            raise
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect birds in a single frame.
        
        Args:
            frame: Input frame as numpy array (H, W, 3) in BGR format
        
        Returns:
            List of detections, each containing:
            {
                'bbox': [x1, y1, x2, y2] (absolute pixel coordinates),
                'confidence': float,
                'class': int,
                'class_name': str
            }
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame received for detection")
            return []
        
        try:
            # Run inference with YOLOv8
            # conf parameter filters detections below threshold
            # iou parameter controls NMS threshold
            results = self.model(
                frame,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                verbose=False
            )
            
            detections = []
            
            # Extract detections from results
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None:
                    boxes = result.boxes
                    
                    for i in range(len(boxes)):
                        # Get bounding box in xyxy format (x1, y1, x2, y2)
                        bbox = boxes.xyxy[i].cpu().numpy().astype(int)
                        confidence = float(boxes.conf[i])
                        class_id = int(boxes.cls[i])
                        
                        # Get class name (for general COCO model, class 16 is 'bird')
                        # For custom models, adjust accordingly
                        class_name = result.names.get(class_id, f"class_{class_id}")
                        
                        detection = {
                            'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                            'confidence': confidence,
                            'class': class_id,
                            'class_name': class_name
                        }
                        
                        detections.append(detection)
            
            return detections
        
        except Exception as e:
            logger.error(f"Error during detection: {e}")
            return []
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict[str, Any]]]:
        """
        Detect birds in multiple frames (batch processing).
        More efficient than processing frames individually.
        
        Args:
            frames: List of input frames
        
        Returns:
            List of detection lists, one per frame
        """
        if not frames:
            return []
        
        all_detections = []
        
        try:
            results = self.model(
                frames,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                verbose=False
            )
            
            for result in results:
                frame_detections = []
                
                if result.boxes is not None:
                    boxes = result.boxes
                    
                    for i in range(len(boxes)):
                        bbox = boxes.xyxy[i].cpu().numpy().astype(int)
                        confidence = float(boxes.conf[i])
                        class_id = int(boxes.cls[i])
                        class_name = result.names.get(class_id, f"class_{class_id}")
                        
                        detection = {
                            'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                            'confidence': confidence,
                            'class': class_id,
                            'class_name': class_name
                        }
                        
                        frame_detections.append(detection)
                
                all_detections.append(frame_detections)
        
        except Exception as e:
            logger.error(f"Error during batch detection: {e}")
            return [[] for _ in frames]
        
        return all_detections
    
    def set_confidence_threshold(self, conf_thresh: float):
        """Update confidence threshold dynamically."""
        if not 0 <= conf_thresh <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1")
        self.conf_thresh = conf_thresh
        logger.info(f"Updated confidence threshold to {conf_thresh}")
    
    def set_iou_threshold(self, iou_thresh: float):
        """Update IoU threshold dynamically."""
        if not 0 <= iou_thresh <= 1:
            raise ValueError("IoU threshold must be between 0 and 1")
        self.iou_thresh = iou_thresh
        logger.info(f"Updated IoU threshold to {iou_thresh}")


def bbox_area(bbox: List[int]) -> float:
    """Calculate bounding box area."""
    x1, y1, x2, y2 = bbox
    return max(0, (x2 - x1) * (y2 - y1))


def bbox_center(bbox: List[int]) -> Tuple[float, float]:
    """Calculate bounding box center."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def bbox_aspect_ratio(bbox: List[int]) -> float:
    """Calculate bounding box aspect ratio (width / height)."""
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    if height == 0:
        return 0
    return width / height


def iou(bbox1: List[int], bbox2: List[int]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
    
    Returns:
        IoU value between 0 and 1
    """
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2
    
    # Calculate intersection area
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    inter_width = max(0, inter_x_max - inter_x_min)
    inter_height = max(0, inter_y_max - inter_y_min)
    inter_area = inter_width * inter_height
    
    # Calculate union area
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = area1 + area2 - inter_area
    
    if union_area == 0:
        return 0
    
    return inter_area / union_area
