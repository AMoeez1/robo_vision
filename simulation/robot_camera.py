"""SIMULATED camera mounted on the humanoid's head (TinyRenderer). Not the real webcam."""
import cv2
import numpy as np
import pybullet as p
import config


class RobotCamera:
    def __init__(self, humanoid, size=None, fov=None):
        self.h = humanoid
        self.w, self.ht = size or config.ROBOT_CAMERA_SIZE
        self.proj = p.computeProjectionMatrixFOV(fov or config.ROBOT_CAMERA_FOV, self.w / self.ht, 0.05, 10.0)

    def render(self):
        state = p.getLinkState(self.h.id, self.h.head_link, computeForwardKinematics=True)
        pos, orn = np.array(state[4]), state[5]
        rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        eye = pos + rot @ np.array([0.14, 0.0, 0.15])
        view = p.computeViewMatrix(eye.tolist(), (eye + rot @ np.array([1.0, 0, 0])).tolist(),
                                   (rot @ np.array([0, 0, 1.0])).tolist())
        _, _, rgba, _, _ = p.getCameraImage(self.w, self.ht, view, self.proj, renderer=p.ER_TINY_RENDERER)
        img = np.asarray(rgba, dtype=np.uint8).reshape(self.ht, self.w, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)