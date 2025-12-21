"""
Example usage script for poultry farm CCTV analysis
Shows how to use the system programmatically without FastAPI
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.detection import BirdDetector
from src.tracking import ByteTracker
from src.counting import BirdCounter, generate_timestamp, save_counts_to_json
from src.weight_estimation import WeightEstimator, save_weight_estimates
from src.video_processor import VideoProcessor
from src.annotation import VideoAnnotator
from src.calibration import WeightCalibrator
import config
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """
    Example: Process a video file without FastAPI
    """
    
    # Video path
    video_path = "data/sample_video.mp4"
    output_video_path = "outputs/example_annotated.mp4"
    
    logger.info("="*70)
    logger.info("Poultry Farm CCTV Analysis - Example Script")
    logger.info("="*70)
    
    # ========================================================================
    # 1. INITIALIZE COMPONENTS
    # ========================================================================
    logger.info("\n[1/4] Initializing components...")
    
    detector = BirdDetector(
        model_name=config.YOLO_MODEL,
        conf_thresh=config.DEFAULT_CONF_THRESH,
        iou_thresh=config.DEFAULT_IOU_THRESH
    )
    logger.info("✓ Detector initialized")
    
    tracker = ByteTracker(
        max_lost_frames=config.MAX_LOST_FRAMES,
        min_track_length=config.MIN_TRACK_LENGTH
    )
    logger.info("✓ Tracker initialized")
    
    counter = BirdCounter(min_track_length=config.MIN_TRACK_LENGTH)
    logger.info("✓ Counter initialized")
    
    weight_estimator = WeightEstimator(
        bbox_area_min=config.BBOX_AREA_MIN,
        bbox_area_max=config.BBOX_AREA_MAX
    )
    logger.info("✓ Weight estimator initialized")
    
    annotator = VideoAnnotator()
    logger.info("✓ Annotator initialized")
    
    # ========================================================================
    # 2. PROCESS VIDEO
    # ========================================================================
    logger.info("\n[2/4] Processing video...")
    
    processor = VideoProcessor(detector, tracker, counter, weight_estimator, annotator)
    
    try:
        results = processor.process_video(
            video_path=video_path,
            fps_sample=config.DEFAULT_FPS_SAMPLE,
            output_video_path=output_video_path
        )
    except FileNotFoundError:
        logger.error(f"Video file not found: {video_path}")
        logger.info("To test, provide a valid video file in 'data/' directory")
        return
    
    # ========================================================================
    # 3. SAVE RESULTS
    # ========================================================================
    logger.info("\n[3/4] Saving results...")
    
    # Save counts
    counts_path = "outputs/example_counts.json"
    save_counts_to_json(results['counts'], counts_path)
    logger.info(f"✓ Counts saved to {counts_path}")
    
    # Save weight estimates
    if results['weights']:
        weights_path = "outputs/example_weights.json"
        save_weight_estimates(results['weights'], weights_path)
        logger.info(f"✓ Weights saved to {weights_path}")
    
    # ========================================================================
    # 4. DISPLAY RESULTS
    # ========================================================================
    logger.info("\n[4/4] Summary Statistics")
    logger.info("-" * 70)
    
    stats = results['statistics']
    logger.info(f"Total unique birds detected: {results['total_unique_birds']}")
    logger.info(f"Frames processed: {results['frames_processed']}")
    logger.info(f"Processing duration: {results['duration']:.2f}s")
    logger.info(f"Average bird count: {stats['average_count']:.1f}")
    logger.info(f"Max bird count: {stats['max_count']}")
    logger.info(f"Min bird count: {stats['min_count']}")
    
    logger.info("\nBird count over time:")
    for timestamp, count in sorted(results['counts'].items())[:10]:
        logger.info(f"  {timestamp}: {count} birds")
    if len(results['counts']) > 10:
        logger.info(f"  ... ({len(results['counts']) - 10} more timestamps)")
    
    logger.info("\nSample tracked birds:")
    for track_info in results['tracks_sample'][:5]:
        logger.info(f"  Track {track_info['id']}: bbox={track_info['bbox']}, "
                   f"confidence={track_info['confidence']:.2f}")
    
    logger.info("\nWeight estimates (index 0-1 scale):")
    for weight_info in results['weights'][:5]:
        logger.info(f"  Bird {weight_info['id']}: {weight_info['value']:.3f} "
                   f"(confidence {weight_info['confidence']:.2f})")
    
    logger.info("\n" + "="*70)
    logger.info("Processing complete!")
    logger.info(f"Annotated video: {output_video_path}")
    logger.info("="*70)


def example_calibration():
    """
    Example: Weight calibration with farm data
    """
    logger.info("\n" + "="*70)
    logger.info("Weight Calibration Example")
    logger.info("="*70)
    
    # Create calibrator
    calibrator = WeightCalibrator()
    
    # Add sample measurements from farm
    # (In practice, these come from weighing real birds and measuring their bboxes)
    logger.info("\nAdding calibration samples:")
    
    samples = [
        ("bird_1", 1200, 800),
        ("bird_2", 1500, 1100),
        ("bird_3", 1800, 1400),
        ("bird_4", 2200, 1800),
        ("bird_5", 2500, 2100),
    ]
    
    for bird_id, weight_g, bbox_area in samples:
        calibrator.add_sample(bird_id, weight_grams=weight_g, bbox_area_pixels=bbox_area)
        logger.info(f"  {bird_id}: {weight_g}g, bbox_area={bbox_area}px")
    
    # Perform calibration
    logger.info("\nCalibrating...")
    params = calibrator.calibrate_linear_bbox_area()
    
    logger.info(f"Calibration parameters:")
    logger.info(f"  weight = {params['a']:.6f} * bbox_area + {params['b']:.2f}")
    logger.info(f"  R² = {params['r2']:.3f}")
    
    # Test predictions
    logger.info("\nPredictions for new birds:")
    test_areas = [1000, 1250, 1500, 1750, 2000]
    for area in test_areas:
        pred_weight = calibrator.predict_weight_bbox_area(area)
        logger.info(f"  bbox_area={area}px → {pred_weight:.1f}g")
    
    # Save calibration
    calib_path = "outputs/example_calibration.json"
    calibrator.save_calibration(calib_path)
    logger.info(f"\nCalibration saved to {calib_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Poultry CCTV analysis examples")
    parser.add_argument("--example", choices=["video", "calibration", "all"],
                       default="all", help="Which example to run")
    
    args = parser.parse_args()
    
    if args.example in ["video", "all"]:
        try:
            main()
        except Exception as e:
            logger.error(f"Error during video processing: {e}")
            import traceback
            traceback.print_exc()
    
    if args.example in ["calibration", "all"]:
        try:
            example_calibration()
        except Exception as e:
            logger.error(f"Error during calibration: {e}")
            import traceback
            traceback.print_exc()
