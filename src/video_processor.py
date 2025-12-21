"""
Main Video Processing Pipeline
Orchestrates detection, tracking, counting, weight estimation
"""

import logging
from typing import Dict, List, Any, Tuple, Optional
import cv2
import numpy as np
from pathlib import Path
import time
import json

logger = logging.getLogger(__name__)


class VideoProcessor:
    """
    Main pipeline for processing poultry farm CCTV videos.
    
    Pipeline:
    1. Load video
    2. For each frame (with optional sampling):
       a. Run bird detection (YOLO)
       b. Update tracker (ByteTrack)
       c. Update bird count
       d. Estimate weights
       e. Annotate frame
    3. Generate outputs: counts, weights, annotated video
    """
    
    def __init__(self, detector, tracker, counter, weight_estimator, annotator):
        """
        Initialize video processor with components.
        
        Args:
            detector: BirdDetector instance
            tracker: ByteTracker instance
            counter: BirdCounter instance
            weight_estimator: WeightEstimator instance
            annotator: VideoAnnotator instance
        """
        self.detector = detector
        self.tracker = tracker
        self.counter = counter
        self.weight_estimator = weight_estimator
        self.annotator = annotator
        
        # Results storage
        self.detection_results = []  # Frame-wise detections
        self.tracking_results = []   # Frame-wise tracks
        self.weight_results = {}     # Track ID -> weight estimates
        self.count_history = {}      # Timestamp -> count
    
    def process_video(self, video_path: str,
                     fps_sample: int = 1,
                     output_video_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Process entire video.
        
        Args:
            video_path: Path to input video
            fps_sample: Process every Nth frame (1=all frames)
            output_video_path: Optional path to save annotated video
        
        Returns:
            Dictionary with results:
            {
                'counts': {timestamp: count, ...},
                'weights': [...],
                'tracks_sample': [...],
                'duration': float,
                'frames_processed': int
            }
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Processing video: {frame_width}x{frame_height}, {total_frames} frames @ {fps}fps")
        
        # Initialize video writer if output path specified
        writer = None
        if output_video_path:
            from annotation import VideoWriter
            writer = VideoWriter(output_video_path, frame_width, frame_height, 
                               fps=15, codec="mp4v")
        
        # Reset trackers
        self.tracker.reset()
        self.counter.frame_count = 0
        self.detection_results = []
        self.tracking_results = []
        self.weight_results = {}
        self.count_history = {}
        
        frame_idx = 0
        processed_frames = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Sample frames
                if frame_idx % fps_sample != 0:
                    frame_idx += 1
                    continue
                
                # Process frame
                results = self._process_frame(frame, frame_idx, fps)
                
                # Store results
                self.detection_results.append(results['detections'])
                self.tracking_results.append(results['tracks'])
                self.count_history.update(results['counts'])
                
                # Update weight results
                for track in results['tracks']:
                    if track.track_id not in self.weight_results:
                        self.weight_results[track.track_id] = []
                    self.weight_results[track.track_id].extend(results['weights'])
                
                # Annotate and write
                if writer:
                    annotated = self.annotator.annotate_frame(
                        frame,
                        results['tracks'],
                        self.counter.get_current_count(),
                        frame_idx
                    )
                    writer.write(annotated)
                
                processed_frames += 1
                
                if processed_frames % 100 == 0:
                    logger.info(f"Processed {processed_frames} frames...")
                
                frame_idx += 1
        
        finally:
            cap.release()
            if writer:
                writer.release()
        
        elapsed_time = time.time() - start_time
        
        logger.info(f"Completed processing: {processed_frames} frames in {elapsed_time:.2f}s")
        
        # Prepare output
        return {
            'counts': self.count_history,
            'weights': self._aggregate_weight_results(),
            'tracks_sample': self._get_tracks_sample(),
            'total_unique_birds': self.counter.get_total_unique_birds_seen(),
            'duration': elapsed_time,
            'frames_processed': processed_frames,
            'statistics': self.counter.get_stats()
        }
    
    def _process_frame(self, frame: np.ndarray, frame_idx: int, fps: float) -> Dict[str, Any]:
        """
        Process a single frame through the entire pipeline.
        
        Returns:
            Dictionary with frame results
        """
        # Detection
        detections = self.detector.detect(frame)
        
        # Tracking
        tracks = self.tracker.update(detections)
        
        # Counting
        timestamp = self._frame_to_timestamp(frame_idx, fps)
        bird_count = self.counter.update(tracks, timestamp)
        
        # Weight estimation
        weight_estimates = []
        for track in tracks:
            if track.is_confirmed:
                estimate = self.weight_estimator.estimate(track, frame_idx)
                weight_estimates.append({
                    'id': estimate.track_id,
                    'value': estimate.weight_index,
                    'confidence': estimate.confidence
                })
        
        # Return frame results
        counts = {timestamp: bird_count}
        
        return {
            'detections': detections,
            'tracks': tracks,
            'counts': counts,
            'weights': weight_estimates
        }
    
    @staticmethod
    def _frame_to_timestamp(frame_idx: int, fps: float = 30) -> str:
        """Convert frame index to HH:MM:SS timestamp."""
        total_seconds = frame_idx / fps
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = int(total_seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    
    def _aggregate_weight_results(self) -> List[Dict[str, Any]]:
        """Aggregate weight estimates across all frames."""
        aggregated = {}
        
        for track_id, estimates in self.weight_results.items():
            if not estimates:
                continue
            
            # Average estimates for this track
            avg_value = np.mean([e['value'] for e in estimates])
            avg_confidence = np.mean([e['confidence'] for e in estimates])
            
            aggregated[track_id] = {
                'id': track_id,
                'value': float(avg_value),
                'confidence': float(avg_confidence),
                'num_estimates': len(estimates)
            }
        
        return list(aggregated.values())
    
    def _get_tracks_sample(self, sample_size: int = 20) -> List[Dict[str, Any]]:
        """Get sample of tracked birds with their properties."""
        tracks_by_id = {}
        
        # Collect all tracks
        for frame_tracks in self.tracking_results:
            for track in frame_tracks:
                if track.track_id not in tracks_by_id:
                    tracks_by_id[track.track_id] = track
        
        # Return sample
        sample = []
        for i, (track_id, track) in enumerate(sorted(tracks_by_id.items())[:sample_size]):
            sample.append({
                'id': track_id,
                'bbox': track.bbox,
                'confidence': track.get_confidence(),
                'num_detections': track.ages
            })
        
        return sample


class ProcessingConfig:
    """Configuration for video processing."""
    
    def __init__(self,
                 detector_model: str = "yolov8m.pt",
                 conf_thresh: float = 0.5,
                 iou_thresh: float = 0.45,
                 fps_sample: int = 1,
                 max_lost_frames: int = 30):
        """Initialize processing configuration."""
        self.detector_model = detector_model
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.fps_sample = fps_sample
        self.max_lost_frames = max_lost_frames
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'detector_model': self.detector_model,
            'conf_thresh': self.conf_thresh,
            'iou_thresh': self.iou_thresh,
            'fps_sample': self.fps_sample,
            'max_lost_frames': self.max_lost_frames
        }
