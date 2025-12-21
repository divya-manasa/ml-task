"""
Camera Calibration and Weight Conversion Utilities
For converting pixel measurements to real-world weight in grams
"""

import logging
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class CameraCalibration:
    """
    Camera calibration for converting pixel measurements to real-world units.
    
    The idea: With known reference objects or dimensions visible in the frame,
    we can establish a pixel-to-meter conversion. From there, we can compute
    2D area or 3D volume for birds, then map to weight.
    """
    
    def __init__(self, 
                 camera_height_cm: float,
                 camera_angle_degrees: float,
                 focal_length_pixels: float,
                 reference_object_size_cm: float):
        """
        Initialize camera calibration.
        
        Args:
            camera_height_cm: Height of camera above ground (cm)
            camera_angle_degrees: Tilt angle from horizontal (degrees)
            focal_length_pixels: Focal length in pixels
            reference_object_size_cm: Size of a known reference object (cm)
        """
        self.camera_height_cm = camera_height_cm
        self.camera_angle_rad = np.radians(camera_angle_degrees)
        self.focal_length_pixels = focal_length_pixels
        self.reference_object_size_cm = reference_object_size_cm
        
        logger.info(f"Calibration: height={camera_height_cm}cm, "
                   f"angle={camera_angle_degrees}°, focal={focal_length_pixels}px, "
                   f"ref={reference_object_size_cm}cm")
    
    def pixel_to_cm_at_distance(self, pixel_distance: float, 
                               distance_cm: float) -> float:
        """
        Convert pixel distance to real-world distance at a given distance from camera.
        
        Uses pinhole camera model: real_distance = pixel_distance * distance_cm / focal_length
        
        Args:
            pixel_distance: Distance in pixels
            distance_cm: Distance from camera to object (cm)
        
        Returns:
            Real-world distance in cm
        """
        return pixel_distance * distance_cm / self.focal_length_pixels
    
    def estimate_bird_world_area(self, bird_bbox: List[int], 
                                bird_depth_estimate: Optional[float] = None) -> float:
        """
        Estimate real-world 2D area of a bird.
        
        Args:
            bird_bbox: [x1, y1, x2, y2] bounding box
            bird_depth_estimate: Estimated distance from camera (cm). 
                               If None, uses average scene depth.
        
        Returns:
            Estimated bird area in cm²
        """
        x1, y1, x2, y2 = bird_bbox
        pixel_width = x2 - x1
        pixel_height = y2 - y1
        
        # Use average depth if not provided
        if bird_depth_estimate is None:
            # Simple heuristic: assume bird is at average distance
            bird_depth_estimate = self.camera_height_cm / np.sin(self.camera_angle_rad)
        
        # Convert pixel dimensions to real-world dimensions
        real_width_cm = self.pixel_to_cm_at_distance(pixel_width, bird_depth_estimate)
        real_height_cm = self.pixel_to_cm_at_distance(pixel_height, bird_depth_estimate)
        
        # Compute area
        area_cm2 = real_width_cm * real_height_cm
        
        return float(area_cm2)
    
    def estimate_bird_volume(self, bird_bbox: List[int],
                           bird_depth_estimate: Optional[float] = None,
                           depth_estimate_method: str = "ellipsoid") -> float:
        """
        Estimate 3D volume of a bird.
        
        Uses different models:
        - "ellipsoid": Approximate bird as 3D ellipsoid with pixel bbox as 2D projection
        - "simple_depth_ratio": Use bbox area and assume fixed depth/width ratio
        
        Args:
            bird_bbox: [x1, y1, x2, y2] bounding box
            bird_depth_estimate: Distance from camera (cm)
            depth_estimate_method: Method for depth estimation
        
        Returns:
            Estimated volume in cm³
        """
        x1, y1, x2, y2 = bird_bbox
        pixel_width = x2 - x1
        pixel_height = y2 - y1
        
        if bird_depth_estimate is None:
            bird_depth_estimate = self.camera_height_cm / np.sin(self.camera_angle_rad)
        
        # Convert to real-world dimensions
        real_width_cm = self.pixel_to_cm_at_distance(pixel_width, bird_depth_estimate)
        real_height_cm = self.pixel_to_cm_at_distance(pixel_height, bird_depth_estimate)
        
        # Estimate depth (front-to-back dimension)
        # Heuristic: typical chicken is roughly cubic in depth
        if depth_estimate_method == "ellipsoid":
            # Assume bird is roughly spherical
            # Volume = (4/3) * pi * (a/2) * (b/2) * (c/2)
            # Where a, b are width/height, c is estimated depth
            estimated_depth_cm = (real_width_cm + real_height_cm) / 2  # Average
            volume = (np.pi / 6) * real_width_cm * real_height_cm * estimated_depth_cm
        else:  # simple_depth_ratio
            # Use fixed ratio (e.g., birds typically 0.6-0.8 times as deep as tall)
            depth_ratio = 0.7
            estimated_depth_cm = real_height_cm * depth_ratio
            volume = real_width_cm * real_height_cm * estimated_depth_cm
        
        return float(volume)
    
    @staticmethod
    def volume_to_weight_grams(volume_cm3: float, 
                              feather_density: float = 0.5,
                              body_density: float = 1.05) -> float:
        """
        Convert estimated bird volume to weight.
        
        Birds have average density close to 1 g/cm³ (slightly less due to air sacs).
        
        Args:
            volume_cm3: Estimated volume in cm³
            feather_density: Density adjustment for feathers (< 1)
            body_density: Density of bird body (water ~ 1.0, muscle ~ 1.05)
        
        Returns:
            Estimated weight in grams
        """
        # Weighted average: feathers are ~8% of body, rest is body
        feather_fraction = 0.08
        effective_density = (feather_fraction * feather_density + 
                           (1 - feather_fraction) * body_density)
        
        weight_grams = volume_cm3 * effective_density
        return float(weight_grams)


class WeightCalibrator:
    """
    Calibrates weight estimation using real farm measurements.
    
    Workflow:
    1. Collect real bird weights (scale)
    2. Capture photos/video with camera at same angle/height
    3. Measure bounding boxes manually or with detection
    4. Run calibration to learn weight-to-bbox mapping
    """
    
    def __init__(self):
        """Initialize calibrator."""
        self.samples: List[Dict[str, Any]] = []
        self.calibration_params: Optional[Dict[str, float]] = None
    
    def add_sample(self, bird_id: str, weight_grams: float,
                  bbox_area_pixels: float, 
                  real_area_cm2: Optional[float] = None,
                  volume_cm3: Optional[float] = None,
                  metadata: Optional[Dict] = None):
        """
        Add a calibration sample.
        
        Args:
            bird_id: Unique identifier
            weight_grams: Actual weight (from scale)
            bbox_area_pixels: Bounding box area in pixels
            real_area_cm2: Real-world area in cm² (from calibration)
            volume_cm3: Real-world volume in cm³ (from calibration)
            metadata: Additional metadata
        """
        sample = {
            'bird_id': bird_id,
            'weight_grams': weight_grams,
            'bbox_area_pixels': bbox_area_pixels,
            'real_area_cm2': real_area_cm2,
            'volume_cm3': volume_cm3,
            'metadata': metadata or {}
        }
        
        self.samples.append(sample)
        logger.info(f"Added calibration sample: {bird_id} = {weight_grams}g")
    
    def load_samples_from_json(self, json_path: str):
        """Load calibration samples from JSON file."""
        with open(json_path, 'r') as f:
            self.samples = json.load(f)
        logger.info(f"Loaded {len(self.samples)} calibration samples from {json_path}")
    
    def calibrate_linear_bbox_area(self) -> Dict[str, float]:
        """
        Calibrate linear relationship: weight = a * bbox_area + b
        
        Uses least-squares fitting.
        
        Returns:
            Calibration parameters: {'a': slope, 'b': intercept, 'r2': r_squared}
        """
        if len(self.samples) < 3:
            logger.warning("Need at least 3 samples for calibration")
            return {}
        
        areas = np.array([s['bbox_area_pixels'] for s in self.samples])
        weights = np.array([s['weight_grams'] for s in self.samples])
        
        # Linear regression
        coeffs = np.polyfit(areas, weights, 1)
        a, b = coeffs[0], coeffs[1]
        
        # Compute R²
        y_pred = a * areas + b
        ss_res = np.sum((weights - y_pred) ** 2)
        ss_tot = np.sum((weights - np.mean(weights)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        self.calibration_params = {
            'method': 'linear_bbox_area',
            'a': float(a),
            'b': float(b),
            'r2': float(r2),
            'num_samples': len(self.samples)
        }
        
        logger.info(f"Linear calibration (bbox area): weight = {a:.6f}*area + {b:.2f} (R²={r2:.3f})")
        return self.calibration_params
    
    def calibrate_volume_based(self) -> Dict[str, float]:
        """
        Calibrate volume-based relationship: weight = density * volume
        
        Returns:
            Calibration parameters: {'density': g/cm³, 'num_samples': int}
        """
        if len(self.samples) < 3:
            logger.warning("Need at least 3 samples for calibration")
            return {}
        
        # Filter samples with volume measurements
        volume_samples = [s for s in self.samples if s.get('volume_cm3')]
        
        if not volume_samples:
            logger.error("No volume measurements available")
            return {}
        
        volumes = np.array([s['volume_cm3'] for s in volume_samples])
        weights = np.array([s['weight_grams'] for s in volume_samples])
        
        # Fit: weight = density * volume
        densities = weights / volumes
        mean_density = np.mean(densities)
        std_density = np.std(densities)
        
        self.calibration_params = {
            'method': 'volume_based',
            'density': float(mean_density),
            'density_std': float(std_density),
            'num_samples': len(volume_samples)
        }
        
        logger.info(f"Volume-based calibration: density = {mean_density:.3f} ± {std_density:.3f} g/cm³")
        return self.calibration_params
    
    def predict_weight_bbox_area(self, bbox_area_pixels: float) -> float:
        """Predict weight from bbox area using calibration."""
        if not self.calibration_params or self.calibration_params.get('method') != 'linear_bbox_area':
            raise ValueError("Must run calibrate_linear_bbox_area first")
        
        a = self.calibration_params['a']
        b = self.calibration_params['b']
        
        return a * bbox_area_pixels + b
    
    def predict_weight_volume(self, volume_cm3: float) -> float:
        """Predict weight from volume using calibration."""
        if not self.calibration_params or self.calibration_params.get('method') != 'volume_based':
            raise ValueError("Must run calibrate_volume_based first")
        
        density = self.calibration_params['density']
        return density * volume_cm3
    
    def save_calibration(self, json_path: str):
        """Save calibration parameters to JSON."""
        if not self.calibration_params:
            logger.warning("No calibration performed yet")
            return
        
        output = {
            'calibration_params': self.calibration_params,
            'samples_used': len(self.samples),
            'timestamp': str(np.datetime64('now'))
        }
        
        with open(json_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        logger.info(f"Saved calibration to {json_path}")
    
    def load_calibration(self, json_path: str):
        """Load calibration parameters from JSON."""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        self.calibration_params = data['calibration_params']
        logger.info(f"Loaded calibration from {json_path}")


# Example usage
if __name__ == "__main__":
    # Initialize calibrator
    calibrator = WeightCalibrator()
    
    # Add sample measurements (from farm)
    # In practice, these come from real birds weighed on a scale
    calibrator.add_sample("bird_1", weight_grams=1200, bbox_area_pixels=800)
    calibrator.add_sample("bird_2", weight_grams=1500, bbox_area_pixels=1100)
    calibrator.add_sample("bird_3", weight_grams=1800, bbox_area_pixels=1400)
    calibrator.add_sample("bird_4", weight_grams=2200, bbox_area_pixels=1800)
    
    # Calibrate
    params = calibrator.calibrate_linear_bbox_area()
    print(f"Calibration params: {params}")
    
    # Predict for new bird
    new_bbox_area = 1200
    predicted_weight = calibrator.predict_weight_bbox_area(new_bbox_area)
    print(f"Predicted weight for bbox_area={new_bbox_area}: {predicted_weight:.1f}g")
