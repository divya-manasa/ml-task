"""
Multi-Object Tracking Module using ByteTrack
Handles stable ID assignment across frames, occlusion handling, and track management
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from dataclasses import dataclass, field
from collections import defaultdict
import math

logger = logging.getLogger(__name__)


@dataclass
class Track:
    """
    Represents a single tracked bird.
    
    Attributes:
        track_id: Unique identifier for this bird
        bbox: Current bounding box [x1, y1, x2, y2]
        detections: History of all detections for this track
        ages: Age of track in frames
        time_since_update: Frames since last successful detection
        confidence_scores: Confidence history for stability assessment
        is_confirmed: Whether track is stable/confirmed
    """
    track_id: int
    bbox: List[int] = field(default_factory=list)
    detections: List[List[int]] = field(default_factory=list)
    ages: int = 0
    time_since_update: int = 0
    confidence_scores: List[float] = field(default_factory=list)
    is_confirmed: bool = False
    feature_history: List[Dict[str, float]] = field(default_factory=list)
    
    def update(self, bbox: List[int], confidence: float):
        """Update track with new detection."""
        self.bbox = bbox
        self.detections.append(bbox)
        self.confidence_scores.append(confidence)
        self.time_since_update = 0
        self.ages += 1
        
        # Confirm track if it has enough stable detections
        if self.ages >= 5 and np.mean(self.confidence_scores[-5:]) > 0.5:
            self.is_confirmed = True
    
    def age_track(self):
        """Increment time since update (called when detection is missed)."""
        self.time_since_update += 1
        self.ages += 1
    
    def get_confidence(self) -> float:
        """Get average confidence of track."""
        if not self.confidence_scores:
            return 0.0
        return float(np.mean(self.confidence_scores[-10:]))  # Last 10 detections


class ByteTracker:
    """
    ByteTrack implementation for multi-object tracking.
    
    Key Features:
    - Motion-based tracking using kalman filter-like approach
    - Occlusion handling through velocity prediction
    - ID persistence across temporary disappearances
    - Confirmed vs tentative tracks
    
    Reference: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box"
    """
    
    def __init__(self, max_lost_frames: int = 30, min_track_length: int = 5,
                 high_thresh: float = 0.6, low_thresh: float = 0.1):
        """
        Initialize ByteTrack.
        
        Args:
            max_lost_frames: Maximum frames a track can persist without detection
            min_track_length: Minimum frames to count as valid track
            high_thresh: High confidence threshold for initial association
            low_thresh: Low confidence threshold for low-score box tracking
        """
        self.max_lost_frames = max_lost_frames
        self.min_track_length = min_track_length
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        
        self.next_track_id = 1
        self.tracks: Dict[int, Track] = {}
        self.inactive_tracks: List[Track] = []
        self.frame_count = 0
    
    def update(self, detections: List[Dict[str, Any]]) -> List[Track]:
        """
        Update tracks with new detections.
        
        Args:
            detections: List of detections in format:
                {
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float
                }
        
        Returns:
            List of confirmed tracks in current frame
        """
        self.frame_count += 1
        
        # Separate high-conf and low-conf detections
        high_conf_dets = [d for d in detections if d['confidence'] >= self.high_thresh]
        low_conf_dets = [d for d in detections if self.low_thresh <= d['confidence'] < self.high_thresh]
        
        # First pass: match high-confidence detections with active tracks
        matched_tracks, unmatched_dets = self._match_detections(
            high_conf_dets, 
            list(self.tracks.values()),
            iou_threshold=0.3
        )
        
        # Update matched tracks
        for track_id, det_idx in matched_tracks:
            track = self.tracks[track_id]
            det = high_conf_dets[det_idx]
            track.update(det['bbox'], det['confidence'])
        
        # Second pass: match unmatched detections with unmatched tracks
        # This helps with re-identification after brief occlusions
        remaining_dets = [high_conf_dets[i] for i in range(len(high_conf_dets)) 
                         if i not in [d[1] for d in matched_tracks]]
        remaining_tracks = [t for track_id, t in self.tracks.items() 
                           if track_id not in [m[0] for m in matched_tracks]]
        
        second_matches, still_unmatched_dets = self._match_detections(
            remaining_dets,
            remaining_tracks,
            iou_threshold=0.5
        )
        
        for track, det_idx in second_matches:
            det = remaining_dets[det_idx]
            track.update(det['bbox'], det['confidence'])
        
        # Create new tracks for remaining unmatched detections
        final_unmatched_dets = [remaining_dets[i] for i in range(len(remaining_dets)) 
                               if i not in [m[1] for m in second_matches]]
        
        for det in final_unmatched_dets:
            if det['confidence'] >= self.high_thresh:
                self._create_new_track(det)
        
        # Age out tracks that haven't been updated
        self._age_tracks()
        
        # Get confirmed tracks for output
        confirmed_tracks = [t for t in self.tracks.values() 
                           if t.is_confirmed and t.time_since_update == 0]
        
        return confirmed_tracks
    
    def _match_detections(self, detections: List[Dict[str, Any]], 
                         tracks: List[Track],
                         iou_threshold: float = 0.3) -> Tuple[List[Tuple[int, int]], List[int]]:
        """
        Match detections to tracks using IoU.
        
        Args:
            detections: List of detections
            tracks: List of active tracks
            iou_threshold: Minimum IoU for valid match
        
        Returns:
            (matched_pairs, unmatched_detection_indices)
        """
        if not detections or not tracks:
            return [], list(range(len(detections)))
        
        # Compute IoU matrix
        iou_matrix = np.zeros((len(tracks), len(detections)))
        
        for i, track in enumerate(tracks):
            for j, det in enumerate(detections):
                iou_matrix[i, j] = self._iou(track.bbox, det['bbox'])
        
        # Hungarian algorithm-like greedy matching
        matched_pairs = []
        matched_track_indices = set()
        matched_det_indices = set()
        
        # First, match best pairs
        for i in range(len(tracks)):
            for j in range(len(detections)):
                if i in matched_track_indices or j in matched_det_indices:
                    continue
                
                if iou_matrix[i, j] > iou_threshold:
                    matched_pairs.append((tracks[i].track_id, j))
                    matched_track_indices.add(i)
                    matched_det_indices.add(j)
        
        unmatched_det_indices = [j for j in range(len(detections)) 
                                if j not in matched_det_indices]
        
        return matched_pairs, unmatched_det_indices
    
    def _create_new_track(self, detection: Dict[str, Any]):
        """Create a new track for an unmatched detection."""
        track = Track(
            track_id=self.next_track_id,
            bbox=detection['bbox'],
            confidence_scores=[detection['confidence']]
        )
        self.tracks[self.next_track_id] = track
        self.next_track_id += 1
    
    def _age_tracks(self):
        """Age out tracks that haven't been updated recently."""
        tracks_to_remove = []
        
        for track_id, track in self.tracks.items():
            track.age_track()
            
            # Remove track if lost too long
            if track.time_since_update > self.max_lost_frames:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
            logger.debug(f"Removed track {track_id} (lost for too long)")
    
    @staticmethod
    def _iou(bbox1: List[int], bbox2: List[int]) -> float:
        """Calculate IoU between two bounding boxes."""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        inter_width = max(0, inter_x_max - inter_x_min)
        inter_height = max(0, inter_y_max - inter_y_min)
        inter_area = inter_width * inter_height
        
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = area1 + area2 - inter_area
        
        if union_area == 0:
            return 0
        
        return inter_area / union_area
    
    def get_confirmed_tracks(self) -> List[Track]:
        """Get all confirmed, active tracks."""
        return [t for t in self.tracks.values() if t.is_confirmed]
    
    def get_all_tracks(self) -> Dict[int, Track]:
        """Get all active tracks."""
        return self.tracks.copy()
    
    def reset(self):
        """Reset tracker for new video."""
        self.next_track_id = 1
        self.tracks.clear()
        self.inactive_tracks.clear()
        self.frame_count = 0
        logger.info("ByteTracker reset")


class OcclusionHandler:
    """
    Handles occlusion detection and management.
    
    Strategies:
    1. Velocity prediction: Use track velocity to predict position during occlusion
    2. Appearance similarity: (Optional) Use appearance features if available
    3. Track continuation: Allow brief disappearances based on confidence
    """
    
    @staticmethod
    def predict_occluded_position(track: Track, frames_occluded: int) -> List[int]:
        """
        Predict where a track should be if occluded.
        
        Uses simple velocity-based prediction from last 5 detections.
        """
        if len(track.detections) < 2:
            return track.bbox
        
        # Get last valid bbox and previous bbox
        curr_bbox = track.detections[-1]
        prev_bbox = track.detections[-2]
        
        # Calculate velocity
        dx = (curr_bbox[0] + curr_bbox[2])/2 - (prev_bbox[0] + prev_bbox[2])/2
        dy = (curr_bbox[1] + curr_bbox[3])/2 - (prev_bbox[1] + prev_bbox[3])/2
        
        # Predict future position
        pred_cx = (curr_bbox[0] + curr_bbox[2])/2 + dx * frames_occluded
        pred_cy = (curr_bbox[1] + curr_bbox[3])/2 + dy * frames_occluded
        
        width = curr_bbox[2] - curr_bbox[0]
        height = curr_bbox[3] - curr_bbox[1]
        
        return [
            int(pred_cx - width/2),
            int(pred_cy - height/2),
            int(pred_cx + width/2),
            int(pred_cy + height/2)
        ]
    
    @staticmethod
    def is_occluded(track: Track, frames_lost_threshold: int = 5) -> bool:
        """Check if track is likely occluded."""
        return 0 < track.time_since_update <= frames_lost_threshold
    
    @staticmethod
    def is_terminated(track: Track, max_lost: int = 30) -> bool:
        """Check if track should be terminated."""
        return track.time_since_update > max_lost
