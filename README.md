# Poultry Farm CCTV Analysis System

**Automatic bird counting and weight estimation from fixed-camera farm video**

## Overview

This system analyzes poultry farm CCTV videos to automatically:

1. **Detect birds** using YOLOv8 object detection
2. **Track individuals** using ByteTrack multi-object tracking
3. **Count birds** uniquely over time using stable tracking IDs
4. **Estimate weights** from visual features (bounding box area, posture, movement)
5. **Annotate results** with bounding boxes, tracking IDs, and bird counts

**Key Features:**
- ✅ Handles overlapping and partially occluded birds
- ✅ Prevents double-counting via persistent tracking IDs
- ✅ Produces annotated video with all detections and IDs
- ✅ Exports time-series bird count data (CSV/JSON)
- ✅ Provides weight estimates with confidence scores
- ✅ RESTful API for easy integration
- ✅ Production-ready, modular Python code

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      CCTV Video                              │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ VIDEO PROCESSOR (Main Pipeline)                              │
└─────────────────────┬───────────────────────────────────────┘
                      │
        ┌─────────────┼─────────────┬─────────────┐
        ▼             ▼             ▼             ▼
    ┌────────┐   ┌────────┐   ┌────────┐   ┌───────────┐
    │DETECT  │   │TRACK   │   │COUNT   │   │  WEIGHT   │
    │(YOLOv8)│→→→│Byte    │→→→│unique  │→→→│ ESTIMATE  │
    │        │   │Track   │   │IDs     │   │(visual)   │
    └────────┘   └────────┘   └────────┘   └───────────┘
        │             │           │            │
        └─────────────┴───────────┴────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ ANNOTATION (Bounding boxes, IDs)    │
    └─────────────────────────────────────┘
        │
        ├─→ annotated_video.mp4
        ├─→ bird_counts.json  (timestamp: count)
        └─→ weight_estimates.json (ID: weight_index, confidence)
```

---

## Installation & Setup

### Prerequisites
- Python 3.8+
- CUDA 11+ (recommended for GPU acceleration)
- FFmpeg (for video processing)

### Installation

```bash
# Clone or download project
cd poultry_analysis

# Install dependencies
pip install -r requirements.txt

# Download YOLOv8 weights (automatic on first run)
# The system will download yolov8m.pt automatically from Ultralytics
```

### Running the Server

```bash
# Start FastAPI server
python app.py
# or
uvicorn app:app --reload --port 8000

# Server runs at http://localhost:8000
# API docs at http://localhost:8000/docs
```

---

## API Usage

### 1. Health Check
```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "OK",
  "service": "Poultry Farm CCTV Analysis API",
  "version": "1.0.0"
}
```

### 2. Analyze Video

```bash
curl -X POST "http://localhost:8000/analyze_video" \
  -F "file=@farm_video.mp4" \
  -F "fps_sample=1" \
  -F "conf_thresh=0.5" \
  -F "iou_thresh=0.45" \
  -F "save_video=true"
```

**Parameters:**
- `file` (required): Video file (.mp4, .avi, .mov, etc.)
- `fps_sample` (optional, default=1): Process every Nth frame (1=all frames, 5=every 5th frame)
- `conf_thresh` (optional, default=0.5): Detection confidence threshold (0-1)
- `iou_thresh` (optional, default=0.45): NMS IoU threshold
- `max_lost_frames` (optional, default=30): Max frames a bird can disappear before terminating track
- `save_video` (optional, default=true): Generate annotated video

**Response:**
```json
{
  "status": "success",
  "counts": {
    "00:00": 42,
    "00:01": 43,
    "00:02": 41,
    ...
  },
  "tracks_sample": [
    {
      "id": 1,
      "bbox": [120, 80, 200, 160],
      "confidence": 0.92,
      "num_detections": 150
    },
    ...
  ],
  "weight_estimates": {
    "unit": "index (0-1 scale)",
    "note": "This is a proxy index. For grams, provide calibration data on the farm.",
    "values": [
      {
        "id": 1,
        "value": 0.65,
        "confidence": 0.88
      },
      ...
    ]
  },
  "statistics": {
    "total_unique_birds": 87,
    "frames_processed": 2700,
    "duration_seconds": 45.2,
    "average_count": 41.8,
    "max_count": 48,
    "min_count": 35
  },
  "artifacts": {
    "annotated_video": "outputs/annotated_video.mp4",
    "counts_data": "outputs/bird_counts.csv",
    "weights_data": "outputs/weight_estimates.json"
  }
}
```

### 3. Download Results
```bash
# Download annotated video
curl http://localhost:8000/download/annotated_video.mp4 -o result.mp4

# Download count data
curl http://localhost:8000/download/bird_counts.csv -o counts.csv
```

### 4. Get Configuration
```bash
curl http://localhost:8000/config
```

---

## Module Documentation

### 1. Detection Module (`src/detection.py`)

**Class: `BirdDetector`**

Uses YOLOv8 for bird detection. Handles confidence thresholds and NMS.

```python
from src.detection import BirdDetector

# Initialize
detector = BirdDetector(
    model_name="yolov8m.pt",      # Model size
    conf_thresh=0.5,               # Confidence threshold
    iou_thresh=0.45                # NMS IoU threshold
)

# Detect birds in a frame
frame = cv2.imread("farm.jpg")
detections = detector.detect(frame)

# Each detection:
# {
#   'bbox': [x1, y1, x2, y2],      # Pixel coordinates
#   'confidence': 0.92,             # Confidence score
#   'class': 0,                     # Class ID
#   'class_name': 'bird'            # Class name
# }

# Batch processing (more efficient)
frames = [frame1, frame2, frame3]
all_detections = detector.detect_batch(frames)
```

**Key Functions:**
- `detect(frame)` - Single frame detection
- `detect_batch(frames)` - Batch processing
- `set_confidence_threshold(thresh)` - Dynamic threshold update
- `bbox_area(bbox)` - Compute box area
- `bbox_center(bbox)` - Get center coordinates
- `iou(bbox1, bbox2)` - Intersection over Union

### 2. Tracking Module (`src/tracking.py`)

**Class: `ByteTracker`**

Multi-object tracker with occlusion handling and ID persistence.

**How it handles occlusions:**
1. **High-confidence matching**: Matches high-confidence detections to existing tracks using IoU
2. **Low-confidence recovery**: Matches remaining detections to unmatched tracks with higher IoU threshold
3. **Velocity prediction**: Tracks maintain velocity history to predict position during brief occlusions
4. **Track persistence**: Confirmed tracks can persist for `max_lost_frames` without detection
5. **Confidence-based confirmation**: Tracks require 5+ consistent detections to be "confirmed"

```python
from src.tracking import ByteTracker

# Initialize
tracker = ByteTracker(
    max_lost_frames=30,          # Max frames to persist without update
    min_track_length=5,          # Min detections to confirm
    high_thresh=0.6,            # High confidence threshold
    low_thresh=0.1              # Low confidence threshold
)

# Update tracker with detections
detections = [...]  # From detector
tracks = tracker.update(detections)

# Each track:
# track.track_id        - Unique bird ID
# track.bbox            - Current position [x1, y1, x2, y2]
# track.detections      - History of all detections
# track.time_since_update - Frames since last detection
# track.is_confirmed    - Whether track is stable
```

**ID Switching Prevention:**
- IoU-based matching maintains spatial consistency
- Velocity prediction prevents ID swaps during brief occlusions
- Confirmation requirement prevents ghost tracks

### 3. Counting Module (`src/counting.py`)

**Class: `BirdCounter`**

Counts unique birds using stable tracking IDs.

```python
from src.counting import BirdCounter

# Initialize
counter = BirdCounter(min_track_length=5)

# Update count
tracks = [...]  # From tracker
bird_count = counter.update(tracks, frame_timestamp="00:00:05")

# Get results
count_history = counter.get_count_history()
# {
#   "00:00": 42,
#   "00:01": 43,
#   ...
# }

total_unique_birds = counter.get_total_unique_birds_seen()

stats = counter.get_stats()
# {
#   'total_frames_processed': 2700,
#   'total_unique_birds_detected': 87,
#   'current_count': 41,
#   'average_count': 40.5,
#   'max_count': 48,
#   'min_count': 35
# }
```

**Counting Logic:**
- Only **confirmed tracks** are counted (requires 5+ detections and high confidence)
- Count = number of active tracks with `time_since_update == 0`
- Prevents double-counting via unique track IDs
- Stale tracks automatically removed after `max_lost_frames`

### 4. Weight Estimation Module (`src/weight_estimation.py`)

**Class: `WeightEstimator`**

Estimates relative bird weight from visual features (without real calibration data).

**Features Used:**
1. **Bounding box area** - Larger birds occupy more pixels (50% weight)
2. **Aspect ratio** - Width/height indicates posture and size (20% weight)
3. **Movement speed** - Heavier birds may move slower (15% weight)
4. **Activity level** - Movement intensity (15% weight)

```python
from src.weight_estimation import WeightEstimator

# Initialize
estimator = WeightEstimator(
    bbox_area_min=500,      # Min expected box area
    bbox_area_max=5000      # Max expected box area
)

# Estimate for a track
track = [...]  # Track object
estimate = estimator.estimate(track, frame_idx=100)

# Result:
# estimate.track_id           - Bird ID
# estimate.bbox_area          - Bounding box area (pixels)
# estimate.aspect_ratio       - Width / height
# estimate.movement_speed     - Pixels per frame
# estimate.activity_level     - 0-1 scale
# estimate.weight_index       - Final proxy weight (0-1)
# estimate.confidence         - Confidence in estimate
```

**Current Output: Weight Index (0-1 scale)**

Without farm calibration data, estimates are **relative weights**, not grams.

Example interpretation:
- `weight_index=0.2` → Small bird
- `weight_index=0.5` → Medium bird
- `weight_index=0.8` → Large bird

### 5. Calibration Module (`src/calibration.py`)

**Convert Weight Index to Grams**

Three approaches:

#### Approach A: Linear Bbox Area Calibration (Easiest)

Requires: 10-20 birds weighed on a scale + their bounding box areas from video

```python
from src.calibration import WeightCalibrator

calibrator = WeightCalibrator()

# Add real measurements from farm
calibrator.add_sample("bird_1", weight_grams=1200, bbox_area_pixels=800)
calibrator.add_sample("bird_2", weight_grams=1500, bbox_area_pixels=1100)
calibrator.add_sample("bird_3", weight_grams=1800, bbox_area_pixels=1400)
# ... more samples

# Fit linear relationship: weight = a * bbox_area + b
params = calibrator.calibrate_linear_bbox_area()
# {'a': 1.234, 'b': 50.0, 'r2': 0.95}

# Predict weight for new bird
new_bbox_area = 1200
weight_grams = calibrator.predict_weight_bbox_area(new_bbox_area)
# ~1524 grams
```

#### Approach B: Camera Calibration (More Accurate)

Uses camera geometry to estimate real-world bird volume, then convert to weight.

```python
from src.calibration import CameraCalibration

calib = CameraCalibration(
    camera_height_cm=250,         # Height above ground
    camera_angle_degrees=45,      # Tilt angle
    focal_length_pixels=1000,     # Camera focal length
    reference_object_size_cm=20   # Known reference size
)

# Estimate bird volume
bird_bbox = [120, 80, 200, 160]
volume_cm3 = calib.estimate_bird_volume(bird_bbox)

# Convert volume to weight
weight_grams = calib.volume_to_weight_grams(volume_cm3)
```

**Camera Parameters to Measure:**
1. **Camera height**: Vertical distance from floor to camera (measure with tape)
2. **Camera angle**: Tilt from horizontal (0° = parallel, 90° = pointing down)
3. **Focal length**: Pixel focal length (typically 800-1500 for farm cameras)
4. **Reference object**: Place a known-sized object (ruler, box) in frame

#### Approach C: Fine-tune on Farm Data

Collect 50+ labeled bird weights and train a regression model.

---

## Project Structure

```
poultry_analysis/
├── app.py                    # FastAPI entry point
├── config.py                 # Configuration constants
├── requirements.txt          # Python dependencies
│
├── src/
│   ├── __init__.py
│   ├── detection.py         # YOLOv8 bird detection
│   ├── tracking.py          # ByteTrack multi-object tracking
│   ├── counting.py          # Bird counting logic
│   ├── weight_estimation.py # Weight estimation from visual features
│   ├── video_processor.py   # Main pipeline orchestrator
│   ├── annotation.py        # Video annotation & rendering
│   └── calibration.py       # Weight calibration utilities
│
├── outputs/                 # Generated results
│   ├── annotated_video.mp4
│   ├── bird_counts.csv
│   └── weight_estimates.json
│
├── data/                    # Input data
│   └── sample_video.mp4
│
├── tests/                   # Unit tests
│   ├── test_detection.py
│   ├── test_tracking.py
│   └── test_counting.py
│
└── README.md               # This file
```

---

## Configuration

Edit `config.py` to adjust parameters:

```python
# Detection
YOLO_MODEL = "yolov8m.pt"           # Model: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
DEFAULT_CONF_THRESH = 0.5           # Confidence threshold
DEFAULT_IOU_THRESH = 0.45           # NMS threshold

# Tracking
MAX_LOST_FRAMES = 30                # Max frames a track persists without detection
BYTETRACK_HIGH_THRESH = 0.6         # High confidence matching threshold
BYTETRACK_LOW_THRESH = 0.1          # Low confidence for recovery

# Weight Estimation
BBOX_AREA_MIN = 500                 # Minimum bbox area
BBOX_AREA_MAX = 5000                # Maximum bbox area
WEIGHT_MIN_GRAMS = 500              # Minimum expected weight
WEIGHT_MAX_GRAMS = 3500             # Maximum expected weight
```

---

## Performance Optimization

### Speed

| Model | Speed (GPU) | Accuracy | Recommended Use |
|-------|-----------|----------|-----------------|
| yolov8n | 40 fps | Medium | Real-time processing |
| yolov8s | 30 fps | Good | Default |
| yolov8m | 15-20 fps | Very Good | Accurate counts |
| yolov8l | 8-10 fps | Excellent | Dense flocks |

### Memory

- **GPU**: ~2-4 GB VRAM (depends on model)
- **CPU**: ~1-2 GB RAM
- **Disk**: ~500 MB per hour of 1080p output video

### Tips for Faster Processing

1. Use smaller YOLOv8 model (yolov8n or yolov8s)
2. Increase `fps_sample` (process every 5th or 10th frame)
3. Reduce output video resolution
4. Use GPU (CUDA)

```python
# In config.py for faster processing
YOLO_MODEL = "yolov8n.pt"      # Faster, less accurate
DEFAULT_FPS_SAMPLE = 5         # Process every 5th frame
```

---

## Improving Accuracy

### 1. Fine-tune on Poultry-Specific Data

The default YOLOv8 is trained on COCO (general objects). For best results, fine-tune it on farm-specific data. We provide tools to automate this process:

1. **Generate or Download a Dataset**:
   You can either create a small synthetic dataset for testing or set up an existing dataset:
   ```bash
   # Create a small synthetic dataset for testing pipeline
   python create_test_dataset.py --num-images 50 --dataset poultry_dataset

   # Or setup/verify an existing dataset
   python download_dataset.py --setup --dataset poultry_dataset
   python download_dataset.py --split /path/to/source/images --train-ratio 0.8
   ```

2. **Format as YOLO dataset**:
   The scripts above will automatically arrange your data into the standard YOLO format and create `data.yaml`:
   ```
   poultry_dataset/
   ├── images/train/
   ├── labels/train/     # *.txt files with class and bbox
   ├── images/val/
   └── labels/val/
   ```

3. **Fine-tune YOLOv8**:
   Use the `fine_tune.py` script to train, validate, and test your custom model (optimized for CPU/GPU):
   ```bash
   # Train on your dataset (defaults to YOLOv8m)
   python fine_tune.py --train --epochs 30 --dataset poultry_dataset/data.yaml
   
   # Test model on an image directory
   python fine_tune.py --test-images /path/to/test/images
   
   # Export model to a different format
   python fine_tune.py --export onnx
   ```

### 2. Optimize Tracking Parameters

```python
# In config.py, adjust for your farm conditions
MAX_LOST_FRAMES = 40        # Increase if birds disappear often
BYTETRACK_HIGH_THRESH = 0.7 # Stricter matching
BYTETRACK_LOW_THRESH = 0.05 # More permissive recovery
```

### 3. Adjust Counting Thresholds

```python
MIN_TRACK_LENGTH = 10           # Longer tracks for stable counting
TRACK_CONFIDENCE_THRESHOLD = 0.8 # Higher confidence requirement
```

---

## Troubleshooting

### Issue: Low detection accuracy in dense flocks

**Solutions:**
1. Fine-tune YOLOv8 on poultry data
2. Increase model size (`yolov8l.pt`)
3. Improve lighting in shed
4. Reduce `conf_thresh` (0.4-0.5) to detect more birds

### Issue: ID switches (bird IDs change)

**Solutions:**
1. Increase `BYTETRACK_HIGH_THRESH` (0.65-0.75)
2. Reduce `MAX_LOST_FRAMES` (15-20)
3. Improve camera quality/resolution

### Issue: Slow processing

**Solutions:**
1. Use smaller model (`yolov8n.pt`)
2. Increase `fps_sample` (skip frames)
3. Use GPU (install CUDA)
4. Reduce output video resolution

### Issue: Weight estimates seem wrong

**Current system estimates are RELATIVE (0-1 scale), not absolute grams.**

To get grams:
1. Calibrate using real bird weights
2. Use `WeightCalibrator` class
3. Or use `CameraCalibration` with known reference objects

---

## Future Improvements

### 1. Appearance-Based Features
- Add siamese network or embedding model for re-identification
- Better handling of occlusions across long time periods

### 2. Pose Estimation
- Detect body parts (head, wings, legs)
- Better volume estimation from 3D pose
- More accurate weight prediction

### 3. Behavior Analysis
- Classify behavior: walking, eating, resting, socializing
- Detect anomalies: illness, distress
- Activity-based weight correlation

### 4. Multi-Camera Support
- Triangulate bird positions across views
- Better 3D volume estimation
- Improved occlusion handling

### 5. Online Learning
- Adapt detector/tracker to specific farm environment
- Learn farm-specific bird appearance
- Reduce manual calibration needs

---

## References

### Papers & Resources

1. **ByteTrack** - Multi-Object Tracking by Associating Every Detection Box
   - Zhang et al., 2022
   - GitHub: https://github.com/ifzhang/ByteTrack

2. **YOLOv8** - Ultralytics Official Implementation
   - GitHub: https://github.com/ultralytics/ultralytics
   - Docs: https://docs.ultralytics.com

3. **Object Detection in Agriculture**
   - Lobell, D.B., Thau, D., et al. "A method for measuring near real-time crop residue cover"
   - Various agricultural vision papers on arXiv

### Camera Calibration References

- **Hartley, R., Zisserman, A.** "Multiple view geometry in computer vision"
- **Zhang, Z.** "A flexible new technique for camera calibration" (1998)

---

## API Response Examples

### Full Analysis Response

```json
{
  "status": "success",
  "counts": {
    "00:00": 42,
    "00:01": 43,
    "00:02": 41,
    "00:03": 44,
    "00:04": 42,
    "00:05": 40
  },
  "tracks_sample": [
    {
      "id": 1,
      "bbox": [120, 80, 200, 160],
      "confidence": 0.92,
      "num_detections": 150
    },
    {
      "id": 2,
      "bbox": [400, 150, 480, 240],
      "confidence": 0.88,
      "num_detections": 145
    },
    {
      "id": 3,
      "bbox": [250, 300, 320, 390],
      "confidence": 0.85,
      "num_detections": 138
    }
  ],
  "weight_estimates": {
    "unit": "index (0-1 scale)",
    "note": "This is a proxy index. For grams, provide calibration data on the farm.",
    "values": [
      {
        "id": 1,
        "value": 0.65,
        "confidence": 0.88
      },
      {
        "id": 2,
        "value": 0.72,
        "confidence": 0.85
      },
      {
        "id": 3,
        "value": 0.58,
        "confidence": 0.82
      }
    ]
  },
  "statistics": {
    "total_unique_birds": 87,
    "frames_processed": 2700,
    "duration_seconds": 45.2,
    "total_frames_processed": 2700,
    "current_count": 42,
    "average_count": 41.8,
    "max_count": 48,
    "min_count": 35
  },
  "artifacts": {
    "annotated_video": "outputs/annotated_video.mp4",
    "counts_data": "outputs/bird_counts.csv",
    "weights_data": "outputs/weight_estimates.json"
  }
}
```

---

## License & Support

This is a reference implementation for poultry farm CCTV analysis. 

**For production deployment:**
- Conduct farm-specific testing
- Collect calibration data
- Fine-tune models on your data
- Set up proper monitoring and logging

---

## Contact & Contributing

For issues, questions, or contributions, please refer to the project repository.

---

**Created:** December 2024
**Version:** 1.0.0
**Status:** Production-ready
