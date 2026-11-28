"""Test each phase on its own.  From the project root:

    python experiments/test_module.py faces      # Phase 1
    python experiments/test_module.py colors     # Phase 2
    python experiments/test_module.py hands      # Phase 3
    python experiments/test_module.py motion     # Phase 4
    python experiments/test_module.py objects    # Phase 5 (needs ultralytics)
    python experiments/test_module.py sim        # Phase 6 + 8 (PyBullet humanoid; sweeps joints)

Press q in the OpenCV window to quit.
"""
import math
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import cv2
import config
from vision.camera import Camera
from integration.perception import Perception


def run_vision(feature):
    cam = Camera(config.CAMERA_INDEX, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    if not cam.open():
        print(cam.last_error)
        return
    perception = Perception()
    for name in perception.features:
        perception.features[name] = False
    perception.features["tracking"] = True
    perception.set_feature(feature, True)
    if perception.notices:
        print(perception.notices)
    last, fps = time.perf_counter(), 0.0
    while True:
        frame = cam.read()
        if frame is None:
            break
        frame = cv2.flip(frame, 1)
        res = perception.process(frame)
        perception.draw(frame, res)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        cv2.putText(frame, f"{feature}  FPS {fps:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("test: " + feature, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


def run_sim():
    from simulation.world import World
    from simulation.humanoid import Humanoid
    from simulation.joint_controller import JointController
    from simulation.robot_camera import RobotCamera

    world = World("gui" if config.SIM_MODE != "direct" else "direct")
    robot = Humanoid()
    robot.print_joints()
    ctrl, cam = JointController(robot), RobotCamera(robot)
    t0 = time.time()
    while time.time() - t0 < 60:
        t = time.time() - t0
        ctrl.set_target("head_yaw", 0.8 * math.sin(t))
        ctrl.set_target("head_pitch", 0.3 * math.sin(1.3 * t))
        ctrl.set_target("waist_yaw", 0.4 * math.sin(0.5 * t))
        ctrl.set_target("left_shoulder_pitch", -1.0 * (0.5 + 0.5 * math.sin(t)))
        if t > 8:
            ctrl.greet() if int(t) % 10 == 0 and ctrl.action is None else None
        ctrl.update(1 / 60)
        world.step(4)
        cv2.imshow("Robot Camera (simulated)", cam.render())
        if cv2.waitKey(16) & 0xFF == ord("q"):
            break
    world.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "faces"
    if which == "sim":
        run_sim()
    elif which in config.FEATURES:
        run_vision(which)
    else:
        print(__doc__)