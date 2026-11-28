"""MediaPipe Pose: 33 body landmarks (image + metric world coordinates)."""
import cv2
import config

try:
    import mediapipe as mp
    _ERR = ""
except Exception as exc:
    mp = None
    _ERR = f"MediaPipe unavailable: {exc}"


class PoseDetector:
    def __init__(self):
        self.available = mp is not None
        self.error = _ERR
        self.pose = None
        if self.available:
            try:
                self.pose = mp.solutions.pose.Pose(
                    static_image_mode=False, model_complexity=config.POSE_MODEL_COMPLEXITY,
                    smooth_landmarks=True, enable_segmentation=False,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            except Exception as exc:
                self.available, self.error = False, f"MediaPipe Pose failed to start: {exc}"

    def detect(self, frame):
        """Returns None or {"img": [(x,y,vis)], "world": [(x,y,z,vis)], "landmarks": mp obj}."""
        if not self.available:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.pose.process(rgb)
        if not res.pose_landmarks or not res.pose_world_landmarks:
            return None
        return {
            "img": [(l.x, l.y, l.visibility) for l in res.pose_landmarks.landmark],
            "world": [(l.x, l.y, l.z, l.visibility) for l in res.pose_world_landmarks.landmark],
            "landmarks": res.pose_landmarks,
        }

    def draw(self, frame, pose):
        if pose is None:
            return
        mp.solutions.drawing_utils.draw_landmarks(
            frame, pose["landmarks"], mp.solutions.pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style())