"""
Bird Counting Logic Module
Produces bird counts over time using tracked IDs
"""

import logging
from typing import Dict, List, Tuple
from collections import defaultdict
import json

logger = logging.getLogger(__name__)


class BirdCounter:
    """
    Counts unique birds over time using tracking IDs.
    
    Maintains:
    - Active tracks in current frame
    - Historical count per timestamp
    - Track lifecycle management (creation, confirmation, termination)
    """
    
    def __init__(self, min_track_length: int = 5):
        """
        Initialize bird counter.
        
        Args:
            min_track_length: Minimum frames a track must exist to be counted
        """
        self.min_track_length = min_track_length
        
        # Current state
        self.current_bird_count = 0
        self.active_track_ids = set()
        self.confirmed_track_ids = set()
        
        # Historical data
        self.count_by_timestamp = {}  # timestamp -> count
        self.all_tracked_birds = set()  # All unique bird IDs ever seen
        
        self.frame_count = 0
    
    def update(self, tracks: List, frame_timestamp: str = None) -> int:
        """
        Update count based on current tracks.
        
        Args:
            tracks: List of Track objects from tracker
            frame_timestamp: Optional timestamp for this frame (HH:MM:SS format)
        
        Returns:
            Current bird count
        """
        self.frame_count += 1
        
        # Get active confirmed track IDs
        active_ids = {t.track_id for t in tracks if t.is_confirmed and t.time_since_update == 0}
        
        # Update active and confirmed sets
        self.active_track_ids = active_ids
        
        for track in tracks:
            if track.is_confirmed:
                self.confirmed_track_ids.add(track.track_id)
                self.all_tracked_birds.add(track.track_id)
        
        # Current count is number of active confirmed tracks
        self.current_bird_count = len(self.active_track_ids)
        
        # Record count by timestamp
        if frame_timestamp:
            self.count_by_timestamp[frame_timestamp] = self.current_bird_count
        
        logger.debug(f"Frame {self.frame_count}: {self.current_bird_count} birds counted")
        
        return self.current_bird_count
    
    def get_current_count(self) -> int:
        """Get current bird count."""
        return self.current_bird_count
    
    def get_count_history(self) -> Dict[str, int]:
        """Get count over time."""
        return self.count_by_timestamp.copy()
    
    def get_total_unique_birds_seen(self) -> int:
        """Get total number of unique birds tracked in entire video."""
        return len(self.all_tracked_birds)
    
    def get_stats(self) -> Dict:
        """Get summary statistics."""
        counts = list(self.count_by_timestamp.values())
        
        return {
            'total_frames_processed': self.frame_count,
            'total_unique_birds_detected': self.get_total_unique_birds_seen(),
            'current_count': self.current_bird_count,
            'average_count': float(sum(counts) / len(counts)) if counts else 0,
            'max_count': max(counts) if counts else 0,
            'min_count': min(counts) if counts else 0,
        }


def generate_timestamp(frame_idx: int, fps: int = 30) -> str:
    """
    Convert frame index to timestamp string.
    
    Args:
        frame_idx: Frame index (0-based)
        fps: Frames per second
    
    Returns:
        Timestamp string in HH:MM:SS format
    """
    total_seconds = frame_idx / fps
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def save_counts_to_csv(count_history: Dict[str, int], output_path: str):
    """Save count history to CSV file."""
    try:
        with open(output_path, 'w') as f:
            f.write("timestamp,bird_count\n")
            for timestamp in sorted(count_history.keys()):
                count = count_history[timestamp]
                f.write(f"{timestamp},{count}\n")
        logger.info(f"Saved count history to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save counts to CSV: {e}")


def save_counts_to_json(count_history: Dict[str, int], output_path: str):
    """Save count history to JSON file."""
    try:
        with open(output_path, 'w') as f:
            json.dump(count_history, f, indent=2)
        logger.info(f"Saved count history to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save counts to JSON: {e}")
