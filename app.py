"""
FastAPI application for poultry farm CCTV analysis
Provides REST API endpoints for video processing
"""

import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any
import json
import traceback

from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from fastapi.responses import JSONResponse, FileResponse
import uvicorn

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.detection import BirdDetector
from src.tracking import ByteTracker
from src.counting import BirdCounter, generate_timestamp, save_counts_to_json
from src.weight_estimation import WeightEstimator, save_weight_estimates
from src.video_processor import VideoProcessor
from src.annotation import VideoAnnotator
import config

# ============================================================================
# LOGGING SETUP
# ============================================================================
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# APP INITIALIZATION
# ============================================================================
app = FastAPI(
    title="Poultry Farm CCTV Analysis",
    description="Automatic bird counting and weight estimation from farm CCTV videos",
    version="1.0.0"
)

# Create output directory
Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# Global components (lazy-loaded)
detector = None
tracker = None
counter = None
weight_estimator = None
annotator = None


def initialize_components():
    """Initialize all processing components."""
    global detector, tracker, counter, weight_estimator, annotator
    
    if detector is not None:
        return  # Already initialized
    
    logger.info("Initializing processing components...")
    
    try:
        # Initialize detector
        detector = BirdDetector(
            model_name=config.YOLO_MODEL,
            conf_thresh=config.DEFAULT_CONF_THRESH,
            iou_thresh=config.DEFAULT_IOU_THRESH
        )
        logger.info("✓ Bird detector initialized")
        
        # Initialize tracker
        tracker = ByteTracker(
            max_lost_frames=config.MAX_LOST_FRAMES,
            min_track_length=config.MIN_TRACK_LENGTH,
            high_thresh=config.BYTETRACK_HIGH_THRESH,
            low_thresh=config.BYTETRACK_LOW_THRESH
        )
        logger.info("✓ Tracker initialized")
        
        # Initialize counter
        counter = BirdCounter(min_track_length=config.MIN_TRACK_LENGTH)
        logger.info("✓ Bird counter initialized")
        
        # Initialize weight estimator
        weight_estimator = WeightEstimator(
            bbox_area_min=config.BBOX_AREA_MIN,
            bbox_area_max=config.BBOX_AREA_MAX,
            weight_min_grams=config.WEIGHT_MIN_GRAMS,
            weight_max_grams=config.WEIGHT_MAX_GRAMS
        )
        
        logger.info("✓ Weight estimator initialized")
        
        # Initialize annotator
        annotator = VideoAnnotator()
        logger.info("✓ Video annotator initialized")
        
        logger.info("All components initialized successfully")
    
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        traceback.print_exc()
        raise


# ============================================================================
# HEALTH CHECK ENDPOINT
# ============================================================================
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "OK",
        "service": "Poultry Farm CCTV Analysis API",
        "version": "1.0.0"
    }


# ============================================================================
# VIDEO ANALYSIS ENDPOINT
# ============================================================================
@app.post("/analyze_video")
async def analyze_video(
    file: UploadFile = File(...),
    fps_sample: int = Query(config.DEFAULT_FPS_SAMPLE, ge=1),
    conf_thresh: float = Query(config.DEFAULT_CONF_THRESH, ge=0, le=1),
    iou_thresh: float = Query(config.DEFAULT_IOU_THRESH, ge=0, le=1),
    max_lost_frames: int = Query(config.MAX_LOST_FRAMES, ge=1),
    save_video: bool = Query(True)
):
    """
    Analyze a poultry farm CCTV video.
    
    Args:
        file: Video file (mp4, avi, mov, etc.)
        fps_sample: Process every Nth frame (1=all frames)
        conf_thresh: Detection confidence threshold (0-1)
        iou_thresh: NMS IoU threshold (0-1)
        max_lost_frames: Max frames a track can persist without detection
        save_video: Whether to save annotated video
    
    Returns:
        JSON with counts, weight estimates, and artifacts
    """
    
    try:
        # Initialize components on first request
        initialize_components()
        
        # Validate input
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        # Save uploaded file to temporary location
        temp_dir = tempfile.gettempdir()  # Gets Windows temp directory
        temp_video_path = os.path.join(temp_dir, file.filename)
        output_video_path = os.path.join(config.OUTPUT_DIR, config.ANNOTATED_VIDEO_FILENAME)
        
        logger.info(f"Saving uploaded file: {file.filename}")
        with open(temp_video_path, 'wb') as temp_file:
            while True:
                chunk = await file.read(1024 * 1024)  # 1MB chunks
                if not chunk:
                    break
                temp_file.write(chunk)
        
        logger.info(f"Processing video: {file.filename}")
        
        # Update detector parameters
        detector.set_confidence_threshold(conf_thresh)
        detector.set_iou_threshold(iou_thresh)
        
        # Reset tracker with new parameters
        tracker.max_lost_frames = max_lost_frames
        tracker.reset()
        
        # Create video processor
        processor = VideoProcessor(detector, tracker, counter, weight_estimator, annotator)
        
        # Process video
        logger.info("Starting video processing...")
        results = processor.process_video(
            temp_video_path,
            fps_sample=fps_sample,
            output_video_path=output_video_path if save_video else None
        )
        
        # Save results
        counts_json_path = os.path.join(config.OUTPUT_DIR, config.COUNTS_CSV_FILENAME)
        weights_json_path = os.path.join(config.OUTPUT_DIR, config.WEIGHT_ESTIMATES_FILENAME)
        
        save_counts_to_json(results['counts'], counts_json_path)
        
        if results['weights']:
            save_weight_estimates(results['weights'], weights_json_path)
        
        # Clean up temp file
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
        
        # Format response
        response = {
            "status": "success",
            "counts": results['counts'],
            "tracks_sample": results['tracks_sample'],
            "weight_estimates": {
                "unit": "index (0-1 scale)",
                "note": "This is a proxy index. For grams, provide calibration data on the farm.",
                "values": [
                    {
                        "id": w['id'],
                        "value": w['value'],
                        "confidence": w['confidence']
                    }
                    for w in results['weights'][:50]  # Limit to first 50
                ]
            },
            "statistics": {
                "total_unique_birds": results['total_unique_birds'],
                "frames_processed": results['frames_processed'],
                "duration_seconds": results['duration'],
                **results['statistics']
            },
            "artifacts": {
                "annotated_video": output_video_path if save_video else None,
                "counts_data": counts_json_path,
                "weights_data": weights_json_path if os.path.exists(weights_json_path) else None
            }
        }
        
        logger.info(f"Analysis complete. Detected {results['total_unique_birds']} unique birds")
        return JSONResponse(content=response)
    
    except Exception as e:
        logger.error(f"Error during video analysis: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


# ============================================================================
# DOWNLOAD ENDPOINT
# ============================================================================
@app.get("/download/{filename}")
async def download_artifact(filename: str):
    """Download output artifact (video, JSON, etc.)."""
    file_path = os.path.join(config.OUTPUT_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(file_path, media_type="application/octet-stream")


# ============================================================================
# CONFIGURATION ENDPOINT
# ============================================================================
@app.get("/config")
async def get_config():
    """Get current configuration."""
    return {
        "detector": {
            "model": config.YOLO_MODEL,
            "default_conf_thresh": config.DEFAULT_CONF_THRESH,
            "default_iou_thresh": config.DEFAULT_IOU_THRESH
        },
        "tracking": {
            "algorithm": config.TRACKING_ALGORITHM,
            "max_lost_frames": config.MAX_LOST_FRAMES,
            "frame_rate": config.FRAME_RATE
        },
        "weight_estimation": {
            "bbox_area_min": config.BBOX_AREA_MIN,
            "bbox_area_max": config.BBOX_AREA_MAX,
            "weight_min_grams": config.WEIGHT_MIN_GRAMS,
            "weight_max_grams": config.WEIGHT_MAX_GRAMS
        }
    }


# ============================================================================
# ERROR HANDLING
# ============================================================================
@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle unexpected errors."""
    logger.error(f"Unhandled exception: {exc}")
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


# ============================================================================
# STARTUP/SHUTDOWN
# ============================================================================
@app.on_event("startup")
async def startup_event():
    """Application startup."""
    logger.info("Poultry Farm CCTV Analysis API starting...")
    try:
        initialize_components()
        logger.info("Startup complete")
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown."""
    logger.info("Poultry Farm CCTV Analysis API shutting down...")


# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    # Run with: python app.py
    # Or: uvicorn app:app --reload --port 8000
    
    logger.info("Starting FastAPI server...")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
