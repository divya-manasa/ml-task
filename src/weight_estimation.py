"""
Bird Weight Estimation Module
Uses visual features to estimate relative bird weight
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from dataclasses import dataclass, asdict
import json

logger = logging.getLogger(__name__)


@dataclass
class WeightEstimate:
    """Weight estimate for a single bird."""
    track_id: int
    bbox_area: float  # Pixel area
    aspect_ratio: float  # Width / height
    movement_speed: float  # Pixels per frame
    activity_level: float  # 0-1 scale
    weight_index: float  # Proxy weight (0-1 scale)
    estimated_weight_grams: Optional[float] = None  # If calibrated
    confidence: float = 0.0


class WeightEstimator:
    """
    Estimates relative bird weight from visual features.
    
    Approach: Feature-Based Weight Proxy
    Uses multiple visual cues to compute a weight index:
    1. Bounding box area - Larger birds occupy more pixels
    2. Aspect ratio - Different postures indicate different body sizes
    3. Movement speed - Heavier birds may move slower (empirical observation)
    4. Activity level - Movement intensity correlates with energy/metabolism
    
    IMPORTANT: This is a PROXY, not true weight in grams.
    Requires farm calibration data to convert to actual weight.
    """
    
    def __init__(self, 
                 bbox_area_min: float = 500,
                 bbox_area_max: float = 5000,
                 weight_min_grams: Optional[float] = None,
                 weight_max_grams: Optional[float] = None,
                 calibration_data: Optional[Dict] = None):
        """
        Initialize weight estimator.
        
        Args:
            bbox_area_min: Minimum expected bbox area (pixels)
            bbox_area_max: Maximum expected bbox area (pixels)
            weight_min_grams: Minimum expected weight (grams, for calibration)
            weight_max_grams: Maximum expected weight (grams, for calibration)
            calibration_data: Optional pre-computed calibration parameters
        """
        self.bbox_area_min = bbox_area_min
        self.bbox_area_max = bbox_area_max
        self.weight_min_grams = weight_min_grams
        self.weight_max_grams = weight_max_grams
        
        # Calibration parameters (to be learned from data)
        self.calibration_data = calibration_data or {}
        self.is_calibrated = bool(calibration_data)
        
        # Feature weights (importance of each feature)
        # These can be tuned based on empirical validation
        self.feature_weights = {
            'bbox_area': 0.50,      # Strongest predictor
            'aspect_ratio': 0.20,   # Secondary indicator
            'movement_speed': 0.15, # Weak predictor (farm-specific)
            'activity_level': 0.15  # Weak predictor (farm-specific)
        }
    
    def estimate(self, track: Any, frame_idx: int) -> WeightEstimate:
        """
        Estimate weight for a single tracked bird.
        
        Args:
            track: Track object with detection history
            frame_idx: Current frame index
        
        Returns:
            WeightEstimate object
        """
        # Extract features from track
        bbox_area = self._compute_bbox_area(track.bbox)
        aspect_ratio = self._compute_aspect_ratio(track.bbox)
        movement_speed = self._compute_movement_speed(track)
        activity_level = self._compute_activity_level(track)
        
        # Normalize features to 0-1 range
        norm_area = self._normalize_feature(bbox_area, self.bbox_area_min, self.bbox_area_max)
        norm_aspect = self._normalize_feature(aspect_ratio, 0.5, 2.0)
        norm_speed = min(1.0, movement_speed / 50.0)  # Normalize to 50 pixels/frame max
        norm_activity = activity_level  # Already 0-1
        
        # Compute weighted index
        weight_index = (
            self.feature_weights['bbox_area'] * norm_area +
            self.feature_weights['aspect_ratio'] * norm_aspect +
            self.feature_weights['movement_speed'] * norm_speed +
            self.feature_weights['activity_level'] * norm_activity
        )
        
        # Confidence based on number of detections and consistency
        confidence = self._compute_confidence(track)
        
        # Convert to grams if calibrated
        estimated_grams = None
        if self.is_calibrated and self.weight_min_grams and self.weight_max_grams:
            estimated_grams = self.weight_min_grams + weight_index * (self.weight_max_grams - self.weight_min_grams)
        
        estimate = WeightEstimate(
            track_id=track.track_id,
            bbox_area=bbox_area,
            aspect_ratio=aspect_ratio,
            movement_speed=movement_speed,
            activity_level=activity_level,
            weight_index=weight_index,
            estimated_weight_grams=estimated_grams,
            confidence=confidence
        )
        
        return estimate
    
    def estimate_batch(self, tracks: List[Any], frame_idx: int) -> List[WeightEstimate]:
        """Estimate weight for multiple tracks."""
        return [self.estimate(track, frame_idx) for track in tracks]
    
    @staticmethod
    def _compute_bbox_area(bbox: List[int]) -> float:
        """Compute bounding box area in pixels."""
        x1, y1, x2, y2 = bbox
        return max(0, (x2 - x1) * (y2 - y1))
    
    @staticmethod
    def _compute_aspect_ratio(bbox: List[int]) -> float:
        """Compute aspect ratio (width / height)."""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        if height == 0:
            return 1.0
        return width / height
    
    @staticmethod
    def _compute_movement_speed(track: Any) -> float:
        """
        Compute movement speed based on recent detections.
        
        Uses last 5 detections to estimate velocity.
        """
        if len(track.detections) < 2:
            return 0.0
        
        # Get last detection and previous detection
        curr_bbox = track.detections[-1]
        prev_bbox = track.detections[-2]
        
        # Calculate center positions
        curr_cx = (curr_bbox[0] + curr_bbox[2]) / 2
        curr_cy = (curr_bbox[1] + curr_bbox[3]) / 2
        prev_cx = (prev_bbox[0] + prev_bbox[2]) / 2
        prev_cy = (prev_bbox[1] + prev_bbox[3]) / 2
        
        # Euclidean distance
        speed = np.sqrt((curr_cx - prev_cx)**2 + (curr_cy - prev_cy)**2)
        return float(speed)
    
    @staticmethod
    def _compute_activity_level(track: Any) -> float:
        """
        Compute activity level from recent movement.
        
        Returns 0-1 scale where 1 = very active.
        """
        if len(track.detections) < 5:
            return 0.0
        
        # Calculate average movement in last 5 frames
        speeds = []
        for i in range(max(0, len(track.detections) - 5), len(track.detections) - 1):
            bbox1 = track.detections[i]
            bbox2 = track.detections[i + 1]
            
            cx1 = (bbox1[0] + bbox1[2]) / 2
            cy1 = (bbox1[1] + bbox1[3]) / 2
            cx2 = (bbox2[0] + bbox2[2]) / 2
            cy2 = (bbox2[1] + bbox2[3]) / 2
            
            speed = np.sqrt((cx2 - cx1)**2 + (cy2 - cy1)**2)
            speeds.append(speed)
        
        if not speeds:
            return 0.0
        
        avg_speed = np.mean(speeds)
        # Normalize: 0-10 pixels/frame -> 0-1 activity
        activity = min(1.0, avg_speed / 10.0)
        return float(activity)
    
    @staticmethod
    def _normalize_feature(value: float, min_val: float, max_val: float) -> float:
        """Normalize feature to 0-1 range."""
        if min_val == max_val:
            return 0.5
        normalized = (value - min_val) / (max_val - min_val)
        return float(np.clip(normalized, 0, 1))
    
    @staticmethod
    def _compute_confidence(track: Any) -> float:
        """
        Compute confidence in weight estimate.
        
        Based on:
        - Number of detections (more = higher confidence)
        - Detection confidence (higher scores = more reliable)
        - Track stability (consistent detections)
        """
        num_dets = len(track.detections)
        conf_score = np.mean(track.confidence_scores) if track.confidence_scores else 0.5
        
        # More detections = higher confidence
        det_confidence = min(1.0, num_dets / 30)  # Saturate at 30 detections
        
        # Average detection confidence
        overall_confidence = (det_confidence + conf_score) / 2
        return float(overall_confidence)
    
    def calibrate(self, sample_data: List[Dict[str, Any]]):
        """
        Calibrate weight estimator with real farm data.
        
        Args:
            sample_data: List of {track_id, weight_grams, bbox_area, ...} measurements
        
        This should be called after collecting real bird weights and corresponding
        visual features from the farm camera.
        """
        if not sample_data:
            logger.warning("No calibration data provided")
            return
        
        # Extract features and weights
        areas = []
        weights = []
        
        for sample in sample_data:
            if 'bbox_area' in sample and 'weight_grams' in sample:
                areas.append(sample['bbox_area'])
                weights.append(sample['weight_grams'])
        
        if not areas:
            logger.warning("Could not extract calibration data")
            return
        
        # Fit linear regression: weight = a * area + b
        areas = np.array(areas)
        weights = np.array(weights)
        
        # Polynomial fit
        coeffs = np.polyfit(areas, weights, 1)
        
        self.calibration_data = {
            'coefficients': coeffs.tolist(),
            'samples': len(sample_data),
            'mean_area': float(np.mean(areas)),
            'mean_weight': float(np.mean(weights))
        }
        
        self.is_calibrated = True
        logger.info(f"Calibrated weight estimator with {len(sample_data)} samples")
    
    def set_feature_weights(self, weights: Dict[str, float]):
        """
        Update feature weights dynamically and ensure they sum to 1.0.
        
        Args:
            weights: Dict with keys to update. If partial keys are provided,
                    the entire feature_weights set is re-normalized.
        """
        # Create a copy and update
        new_weights = self.feature_weights.copy()
        new_weights.update(weights)

        # Normalize all weights to sum to 1.0
        total = sum(new_weights.values())
        if total > 0:
            self.feature_weights = {k: v/total for k, v in new_weights.items()}
            logger.info(f"Updated and normalized feature weights: {self.feature_weights}")


def save_weight_estimates(estimates: List[WeightEstimate], output_path: str):
    """Save weight estimates to JSON."""
    try:
        data = [asdict(e) for e in estimates]
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved weight estimates to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save weight estimates: {e}")
