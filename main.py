"""Humanoid Robot + real-time computer vision.  Run:  python main.py  (see README.md)"""
import argparse
import time
from collections import deque

import cv2

import config
from vision.camera import Camera
from integration.perception import Perception
from integration.pose_mimic import PoseMimic, STAND_Z
from integration.robot_events import EventGenerator, RobotEventHandler, CONTINUOUS
from integration.speech import Speaker
from dashboard import Dashboard


class Simulation:
    """Bundle of PyBullet objects. Created only if PyBullet is available."""

    def __init__(self, mode):
        from simulation.world import World
        from simulation.humanoid import Humanoid
        from simulation.robot_camera import RobotCamera
        from simulation.joint_controller import JointController
        try:
            self.world = World(mode)
        except Exception as exc:
            if mode != "gui":
                raise
            print(f"[sim] PyBullet GUI failed ({exc}); falling back to 'direct' mode.")
            mode = "direct"
            self.world = World(mode)
        self.mode = mode
        self.humanoid = Humanoid()
        self.humanoid.print_joints()
        self.controller = JointController(self.humanoid)
        self.camera = RobotCamera(self.humanoid)
        self.handler = RobotEventHandler(self.controller)

    def update(self, dt):
        self.controller.update(dt)
        self.world.step(config.SIM_STEPS_PER_FRAME)

    def close(self):
        self.world.close()


def make_simulation(mode):
    if mode == "off":
        return None
    try:
        return Simulation(mode)
    except Exception as exc:
        print(f"[sim] Simulation disabled: {exc}\n      (Vision still works. Install PyBullet or run with --sim-mode off.)")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--sim-mode", choices=["gui", "direct", "off"], default=config.SIM_MODE)
    ap.add_argument("--no-sim", action="store_true", help="same as --sim-mode off")
    args = ap.parse_args()

    cam = Camera(args.camera, config.FRAME_WIDTH, config.FRAME_HEIGHT, config.TARGET_FPS)
    if not cam.open():
        print("[camera] " + cam.last_error)
        return 1

    perception = Perception()
    events, mimic, speaker = EventGenerator(), PoseMimic(), Speaker()
    dash = Dashboard(perception)
    sim = make_simulation("off" if args.no_sim else args.sim_mode)
    sim_alive = sim is not None
    robot_on = config.ROBOT_RESPONSE_ENABLED
    mirror = config.MIRROR_VIEW
    prev_features = dict(perception.features)
    recent = deque(maxlen=6)
    last_level = "clear"

    fps, last, n, failures = 0.0, time.perf_counter(), 0, 0
    robot_img = None
    try:
        while True:
            t0 = time.perf_counter()
            f = perception.features
            # selfie view for body/hands; normal view when the camera is pointed ahead for obstacles
            if f["obstacles"] and not prev_features["obstacles"] and not f["pose"]:
                mirror = False
            if f["pose"] and not prev_features["pose"]:
                mirror = True
            prev_features = dict(f)

            frame = cam.read()
            if frame is None:
                failures += 1
                if failures > 30:
                    print("[camera] lost: " + cam.last_error)
                    if not cam.open():
                        break
                    failures = 0
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                continue
            failures = 0
            if mirror:
                frame = cv2.flip(frame, 1)

            result = perception.process(frame)          # uses the clean frame
            perception.draw(frame, result)              # then draws overlays on it

            cmd = mimic.update(result.pose, result.frame_size, t0) if f["pose"] else None
            if not f["pose"]:
                mimic.reset()
            evs = events.generate(result)
            for ev in evs:
                if ev.type not in CONTINUOUS:
                    recent.append(ev.type)
                    print(f"[event] {ev.type}")

            obs = result.obstacle
            if obs:
                if obs["level"] != "clear":
                    speaker.say(obs["instruction"])
                elif last_level != "clear":
                    speaker.say("Path clear.")
                last_level = obs["level"]

            if sim_alive:
                try:
                    if cmd is not None and robot_on:
                        sim.controller.apply_mimic(cmd.joints)
                        sim.humanoid.move_base(cmd.base_z, cmd.base_euler, 0.3)
                    else:
                        if robot_on:
                            for ev in evs:
                                sim.handler.handle(ev)
                        if not sim.controller.mimic:
                            sim.humanoid.move_base(STAND_Z, (0, 0, 0), 0.15)
                    sim.update(min(t0 - last if n else 1 / 30, 0.1))
                    if n % config.ROBOT_CAMERA_EVERY_N == 0:
                        robot_img = sim.camera.render()
                    if robot_img is not None:
                        cv2.imshow("Robot Camera (simulated)", robot_img)
                    if sim.mode == "direct" and n % 3 == 0:
                        cv2.imshow("Humanoid Simulation (TinyRenderer)", sim.world.render_overview())
                except Exception as exc:                 # e.g. user closed the PyBullet window
                    print(f"[sim] stopped: {exc}")
                    sim_alive = False

            now = time.perf_counter()
            if n:
                inst = 1 / max(now - last, 1e-6)
                fps = 0.9 * fps + 0.1 * inst if fps else inst
            last, n = now, n + 1

            if f["pose"]:
                if result.pose is None or cmd is None:
                    posture = "searching..."
                else:
                    posture = cmd.posture.upper() + (f"  ({cmd.steps_per_s:.1f} steps/s)" if cmd.steps_per_s else "")
            else:
                posture = ""
            status = ("no simulation" if sim is None else "simulation closed" if not sim_alive else
                      f"{sim.mode} sim, response {'ON' if robot_on else 'OFF'}")
            dash.show(dash.render(frame, result, {
                "fps": fps, "camera": cam.index, "sim_status": status, "events": list(recent),
                "mirror": mirror, "voice": speaker.enabled, "posture": posture, "pose_note": mimic.note}))

            dash.handle_key(cv2.waitKey(max(1, int((1 / config.TARGET_FPS - (time.perf_counter() - t0)) * 1000))))
            quit_now = False
            for act in dash.pop_actions():
                if act == "quit":
                    quit_now = True
                elif act == "robot":
                    robot_on = not robot_on
                elif act == "voice":
                    speaker.enabled = not speaker.enabled
                elif act == "mirror":
                    mirror = not mirror
                elif act == "calib":
                    perception.obstacle.request_calibration()
                elif act == "camera":
                    if not cam.cycle():
                        print("[camera] " + cam.last_error)
            if quit_now:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        if sim is not None:
            try:
                sim.close()
            except Exception:
                pass
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())