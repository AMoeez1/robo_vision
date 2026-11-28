"""PyBullet world: gravity, ground plane, TinyRenderer-based rendering."""
import numpy as np
import pybullet as p
import pybullet_data

import config


class World:
    def __init__(self, mode="gui"):
        self.mode = mode
        self.client = p.connect(p.GUI if mode == "gui" else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Could not connect to PyBullet")
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(config.SIM_TIME_STEP)
        self.plane = p.loadURDF("plane.urdf")
        if mode == "gui":
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.resetDebugVisualizerCamera(cameraDistance=2.6, cameraYaw=70, cameraPitch=-15,
                                         cameraTargetPosition=[0, 0, 0.9])

    def is_connected(self):
        return bool(p.isConnected())

    def step(self, n=1):
        for _ in range(n):
            p.stepSimulation()

    def render_overview(self, width=480, height=360):
        """Third-person view rendered with TinyRenderer (used in 'direct' mode)."""
        view = p.computeViewMatrix([2.4, 1.3, 1.4], [0, 0, 0.85], [0, 0, 1])
        proj = p.computeProjectionMatrixFOV(50, width / height, 0.1, 20)
        _, _, rgba, _, _ = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER)
        import cv2
        img = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

    def close(self):
        if p.isConnected():
            p.disconnect()