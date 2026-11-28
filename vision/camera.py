"""Real webcam input (never simulated)."""
import sys
import cv2


class Camera:
    def __init__(self, index=0, width=640, height=480, fps=30):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self.cap = None
        self.last_error = ""

    def open(self, index=None):
        self.release()
        if index is not None:
            self.index = index
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, _ = cap.read()
                if ok:
                    self.cap = cap
                    self.last_error = ""
                    return True
            cap.release()
        self.last_error = (f"Could not open camera index {self.index}. Check that it is connected, "
                           "not used by another app, and that Windows camera privacy settings allow desktop apps.")
        return False

    def read(self):
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok:
            self.last_error = "Camera returned no frame."
            return None
        return frame

    def cycle(self, max_index=4):
        """Try the next camera index (wraps around). Returns True if a camera opened."""
        for step in range(1, max_index + 1):
            if self.open((self.index + step) % (max_index + 1)):
                return True
        return self.open(0)

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None