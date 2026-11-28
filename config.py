"""Central configuration for the Humanoid Robot vision project."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# ---------------- Camera ----------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30
MIRROR_VIEW = True          # selfie-style view (also makes MediaPipe Left/Right correct)

# ---------------- Features (initial on/off state) ----------------
FEATURES = {
    "faces": True,
    "colors": True,
    "hands": True,
    "objects": False,       # YOLO is expensive -> off by default
    "motion": False,
    "tracking": True,       # tracking overlay (ids, direction, status)
}

# ---------------- Face detection (Haar) ----------------
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (60, 60)
FACE_PROCESS_SCALE = 0.5    # detect on a downscaled image for speed

# ---------------- Color detection (HSV, OpenCV hue range 0-180) ----------------
COLOR_MIN_AREA = 800
COLOR_MAX_PER_COLOR = 3
COLOR_RANGES = {
    "Red":    [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
    "Orange": [((11, 120, 100), (22, 255, 255))],
    "Yellow": [((23, 100, 100), (35, 255, 255))],
    "Green":  [((40, 70, 50), (85, 255, 255))],
    "Blue":   [((95, 120, 50), (130, 255, 255))],
}
COLOR_BGR = {  # drawing colours
    "Red": (0, 0, 255), "Orange": (0, 140, 255), "Yellow": (0, 255, 255),
    "Green": (0, 200, 0), "Blue": (255, 80, 0),
}

# ---------------- Hands (MediaPipe) ----------------
HAND_MAX = 2
HAND_MODEL_COMPLEXITY = 0   # 0 = lightest
HAND_DETECT_CONF = 0.6
HAND_TRACK_CONF = 0.5

# ---------------- Objects (YOLO, optional) ----------------
OBJECT_MODEL = "yolov8n.pt"         # put it in models/ or let ultralytics download it
OBJECT_CONF = 0.4
OBJECT_IMGSZ = 320
OBJECT_EVERY_N = 3                  # run YOLO every N frames, reuse results between
OBJECT_CLASSES = {0: "person", 39: "bottle", 56: "chair", 63: "laptop", 67: "phone", 73: "book"}

# ---------------- Motion ----------------
MOTION_HISTORY = 200
MOTION_VAR_THRESHOLD = 32
MOTION_MIN_AREA = 1500
MOTION_WARMUP_FRAMES = 20

# ---------------- Tracking ----------------
TRACK_MAX_DISTANCE = 100
TRACK_MAX_MISSED = 8
TRACK_MOVE_THRESHOLD = 6            # pixels over history window before direction != "still"

# ---------------- Simulation ----------------
SIM_MODE = "gui"                    # "gui" (PyBullet window) | "direct" (TinyRenderer shown in OpenCV) | "off"
SIM_TIME_STEP = 1.0 / 240.0
SIM_STEPS_PER_FRAME = 4
ROBOT_CAMERA_SIZE = (320, 240)
ROBOT_CAMERA_FOV = 70
ROBOT_CAMERA_EVERY_N = 2            # render robot camera every N loop iterations

# ---------------- Robot response ----------------
ROBOT_RESPONSE_ENABLED = True
HEAD_YAW_SIGN = -1.0                # flip to +1.0 if the head turns the wrong way
HEAD_PITCH_SIGN = 1.0
HEAD_YAW_RANGE = 0.9                # radians at screen edge
HEAD_PITCH_RANGE = 0.4
BODY_YAW_SIGN = -1.0
BODY_YAW_RANGE = 0.9
ROBOT_IDLE_RETURN_S = 2.0           # return to neutral after this long with no look command
EVENT_COOLDOWN_S = 3.0
EVENT_STABLE_FRAMES = 5