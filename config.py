"""
Configuration constants for poultry farm CCTV analysis system
"""

# ============================================================================
# DETECTION CONFIGURATION
# ============================================================================
YOLO_MODEL = "yolov8m.pt"  # yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
DEFAULT_CONF_THRESH = 0.5  # Confidence threshold for detections
DEFAULT_IOU_THRESH = 0.45  # IoU threshold for NMS

# ============================================================================
# TRACKING CONFIGURATION
# ============================================================================
TRACKING_ALGORITHM = "bytetrack"  # "bytetrack" or "deepsort"

# ByteTrack configuration
BYTETRACK_HIGH_THRESH = 0.6  # High detection threshold
BYTETRACK_LOW_THRESH = 0.1   # Low detection threshold for tracking
BYTETRACK_INIT_THRESH = 0.7  # Initialization threshold
MAX_LOST_FRAMES = 30          # Max frames a track can be lost before termination
FRAME_RATE = 30               # Assumed frame rate for time calculations

# DeepSORT configuration (if used)
DEEPSORT_MAX_DIST = 0.2       # Maximum Mahalanobis distance
DEEPSORT_MIN_CONFIDENCE = 0.3 # Minimum detection confidence
DEEPSORT_NMS_MAX_OVERLAP = 0.5

# ============================================================================
# VIDEO PROCESSING
# ============================================================================
DEFAULT_FPS_SAMPLE = 1  # Process every Nth frame (1=all frames)
OUTPUT_VIDEO_FPS = 15   # FPS for annotated output video
VIDEO_CODEC = "mp4v"    # Codec for output video
PADDING = 10            # Padding for bird bounding boxes in visual context

# ============================================================================
# WEIGHT ESTIMATION
# ============================================================================
# Weight estimation uses visual features
# These are calibration parameters (to be tuned on real farm data)
WEIGHT_FEATURE_TYPES = ["bbox_area", "aspect_ratio", "movement_speed", "posture"]

# Bbox area to weight mapping (empirical calibration)
# These are starting estimates - must be calibrated with real weights
BBOX_AREA_MIN = 500      # Minimum pixels area (very small bird)
BBOX_AREA_MAX = 5000     # Maximum pixels area (large bird)
WEIGHT_MIN_GRAMS = 500   # Minimum bird weight (grams)
WEIGHT_MAX_GRAMS = 3500  # Maximum bird weight (grams)

# Movement-based features
MOVEMENT_SPEED_WINDOW = 5  # Frames window for speed calculation
ACTIVITY_THRESHOLD = 2     # Pixel threshold for movement detection

# ============================================================================
# CAMERA CALIBRATION (TO BE UPDATED)
# ============================================================================
CAMERA_HEIGHT_CM = 250      # Height of camera above floor (cm)
CAMERA_ANGLE_DEGREES = 45   # Camera angle relative to horizontal plane
FOCAL_LENGTH_PIXELS = 1000  # Focal length in pixels (depends on camera)
REFERENCE_OBJECT_SIZE_CM = 20  # Known reference object size for calibration

# ============================================================================
# COUNTING LOGIC
# ============================================================================
MIN_TRACK_LENGTH = 5  # Minimum frames a bird must be tracked to count
TRACK_CONFIDENCE_THRESHOLD = 0.7  # Confidence for stable tracks

# ============================================================================
# OUTPUT PATHS
# ============================================================================
OUTPUT_DIR = "outputs"
ANNOTATED_VIDEO_FILENAME = "annotated_video.mp4"
COUNTS_CSV_FILENAME = "bird_counts.csv"
TRACKING_DATA_FILENAME = "tracking_data.json"
WEIGHT_ESTIMATES_FILENAME = "weight_estimates.json"

# ============================================================================
# LOGGING
# ============================================================================
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
