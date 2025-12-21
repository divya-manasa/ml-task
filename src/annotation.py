"""
Video Annotation Module
Draws bounding boxes, tracking IDs, and counts on video frames
"""

import logging
from typing import List, Dict, Any, Tuple
import numpy as np
import cv2
from pathlib import Path

logger = logging.getLogger(__name__)


class VideoAnnotator:
    """
    Annotates video frames with detection results, tracking IDs, and bird counts.
    
    Output annotations:
    - Bounding boxes around birds (colored by track ID)
    - Tracking ID labels
    - Confidence scores
    - Frame-level bird count overlay
    """
    
    def __init__(self, 
                 thickness: int = 2,
                 font_scale: float = 0.6,
                 font_thickness: int = 1,
                 show_confidence: bool = True):
        """
        Initialize annotator.
        
        Args:
            thickness: Box line thickness
            font_scale: Font size scale
            font_thickness: Font thickness
            show_confidence: Whether to show confidence scores
        """
        self.thickness = thickness
        self.font_scale = font_scale
        self.font_thickness = font_thickness
        self.show_confidence = show_confidence
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Color palette (BGR format) for different track IDs
        self.colors = [
            (255, 0, 0),    # Blue
            (0, 255, 0),    # Green
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 0),    # Dark Blue
            (0, 128, 0),    # Dark Green
            (0, 0, 128),    # Dark Red
        ]
    
    def annotate_frame(self, frame: np.ndarray,
                      tracks: List[Any],
                      bird_count: int,
                      frame_idx: int = 0) -> np.ndarray:
        """
        Annotate a single frame with tracking results.
        
        Args:
            frame: Input frame (BGR)
            tracks: List of Track objects
            bird_count: Current bird count
            frame_idx: Frame index for metadata
        
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Draw bounding boxes and IDs for each track
        for track in tracks:
            if track.is_confirmed and track.time_since_update == 0:
                self._draw_track(annotated, track)
        
        # Draw count overlay
        self._draw_count_overlay(annotated, bird_count, frame_idx)
        
        return annotated
    
    def _draw_track(self, frame: np.ndarray, track: Any):
        """Draw a single track's bounding box and ID."""
        bbox = track.bbox
        track_id = track.track_id
        confidence = track.get_confidence()
        
        x1, y1, x2, y2 = bbox
        
        # Select color based on track ID
        color = self.colors[track_id % len(self.colors)]
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)
        
        # Draw track ID
        label = f"ID:{track_id}"
        if self.show_confidence:
            label += f" ({confidence:.2f})"
        
        # Get text size for background
        text_size = cv2.getTextSize(label, self.font, self.font_scale, self.font_thickness)[0]
        
        # Draw label background
        cv2.rectangle(
            frame,
            (x1, y1 - text_size[1] - 5),
            (x1 + text_size[0], y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            self.font,
            self.font_scale,
            (255, 255, 255),  # White text
            self.font_thickness
        )
    
    def _draw_count_overlay(self, frame: np.ndarray, count: int, frame_idx: int = 0):
        """Draw bird count overlay on frame."""
        # Large text for count in top-left corner
        count_text = f"Bird Count: {count}"
        
        # Get text size
        text_size = cv2.getTextSize(count_text, self.font, 1.2, 2)[0]
        
        # Draw background rectangle
        cv2.rectangle(
            frame,
            (10, 10),
            (20 + text_size[0], 30 + text_size[1]),
            (0, 0, 0),  # Black background
            -1
        )
        
        # Draw count text
        cv2.putText(
            frame,
            count_text,
            (15, 35),
            self.font,
            1.2,
            (0, 255, 0),  # Green text
            2
        )
    
    def get_color(self, track_id: int) -> Tuple[int, int, int]:
        """Get color for a track ID."""
        return self.colors[track_id % len(self.colors)]


class VideoWriter:
    """
    Writes annotated frames to output video file.
    
    Supports MP4 and AVI formats.
    """
    
    def __init__(self, output_path: str, frame_width: int, frame_height: int,
                 fps: int = 15, codec: str = "mp4v"):
        """
        Initialize video writer.
        
        Args:
            output_path: Path to output video file
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            fps: Frames per second
            codec: Video codec (mp4v, MJPG, etc.)
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Select codec
        if codec.lower() == "mp4v":
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        elif codec.lower() == "mjpg":
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        elif codec.lower() == "xvid":
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
        else:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        self.writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            fps,
            (frame_width, frame_height)
        )
        
        if not self.writer.isOpened():
            logger.error(f"Failed to open video writer for {output_path}")
            raise RuntimeError(f"Could not initialize VideoWriter")
        
        logger.info(f"Initialized video writer: {output_path} ({frame_width}x{frame_height} @ {fps}fps)")
    
    def write(self, frame: np.ndarray) -> bool:
        """
        Write a frame to the video.
        
        Args:
            frame: Frame to write (BGR format)
        
        Returns:
            True if successful, False otherwise
        """
        if not self.writer.isOpened():
            logger.error("VideoWriter is not open")
            return False
        
        try:
            self.writer.write(frame)
            return True
        except Exception as e:
            logger.error(f"Error writing frame: {e}")
            return False
    
    def release(self):
        """Close the video writer."""
        if self.writer.isOpened():
            self.writer.release()
            logger.info(f"Released video writer: {self.output_path}")


def create_annotated_video(input_video_path: str,
                          output_video_path: str,
                          detection_results: List[List[Dict]],
                          tracking_results: List[List[Any]],
                          count_results: Dict[str, int],
                          output_fps: int = 15) -> str:
    """
    Create annotated video from detection and tracking results.
    
    Args:
        input_video_path: Path to input video
        output_video_path: Path to output annotated video
        detection_results: Frame-wise detections
        tracking_results: Frame-wise tracks
        count_results: Count results (timestamp -> count)
        output_fps: FPS for output video
    
    Returns:
        Path to output video
    """
    # Open input video
    cap = cv2.VideoCapture(input_video_path)
    
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video_path}")
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Input video: {frame_width}x{frame_height}, {total_frames} frames")
    
    # Initialize video writer
    writer = VideoWriter(output_video_path, frame_width, frame_height, output_fps)
    annotator = VideoAnnotator()
    
    frame_idx = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Get results for this frame
            tracks = tracking_results[frame_idx] if frame_idx < len(tracking_results) else []
            
            # Calculate bird count for this frame
            bird_count = len([t for t in tracks if t.is_confirmed and t.time_since_update == 0])
            
            # Annotate frame
            annotated_frame = annotator.annotate_frame(frame, tracks, bird_count, frame_idx)
            
            # Write to output
            writer.write(annotated_frame)
            
            frame_idx += 1
            
            if frame_idx % 100 == 0:
                logger.info(f"Processed {frame_idx}/{total_frames} frames")
    
    finally:
        cap.release()
        writer.release()
    
    logger.info(f"Annotated video saved: {output_video_path}")
    return output_video_path
