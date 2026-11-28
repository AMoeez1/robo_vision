# Humanoid Robot + Real-Time Computer Vision

Real webcam vision (OpenCV, MediaPipe) driving a virtual humanoid in PyBullet. CPU only, no GPU or hardware needed.

## Install (Windows 11, Python 3.11)

```powershell
cd HumanoidRobot
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional YOLO (Phase 5, large download because of PyTorch):

```powershell
pip install ultralytics
```

## Run

```powershell
python main.py                    # vision + PyBullet window + robot camera window
python main.py --camera 1         # other webcam
python main.py --sim-mode direct  # no PyBullet window; TinyRenderer view shown in an OpenCV window
python main.py --no-sim           # vision only
```

Windows opened: **Computer Vision (real webcam)** dashboard, **PyBullet** window (humanoid), **Robot Camera (simulated)**.

Controls (click the panel or press the key): `1` faces, `2` colors, `3` hands, `4` objects (YOLO), `5` motion,
`6` tracking overlay, `7` body mimic, `8` obstacle warning, `C` switch camera, `R` robot response on/off,
`V` spoken instructions, `F` re-calibrate floor, `M` mirror view, `Q`/`Esc` quit.

## Test each phase separately

```powershell
python experiments/test_module.py faces     # Phase 1
python experiments/test_module.py colors    # Phase 2
python experiments/test_module.py hands     # Phase 3
python experiments/test_module.py motion    # Phase 4
python experiments/test_module.py objects   # Phase 5
python experiments/test_module.py sim       # Phase 6 + 8: prints joints, moves head/arms
```

## Robot reactions

| Event | Humanoid response |
|---|---|
| Face detected | head turns/tilts toward the largest face |
| Red object | body (waist) turns toward it |
| Open palm | waves hello |
| Closed fist | both arms forward, stop pose |
| Thumbs up | nods |

Events are generated in `integration/robot_events.py` (no PyBullet there). Mapping to joints is in `RobotEventHandler` and
`simulation/joint_controller.py`. If the head turns the wrong way, flip `HEAD_YAW_SIGN` / `BODY_YAW_SIGN` in `config.py`.

## Notes and troubleshooting

- Face detection only finds faces; it never identifies people.
- Colors need good light. Tune HSV ranges in `config.COLOR_RANGES`.
- If the webcam does not open: close other apps using it, and check Settings > Privacy & security > Camera > "Let desktop apps access your camera".
- If `pip install pybullet` tries to compile and fails, install "Microsoft C++ Build Tools" or run with `--no-sim` (vision still works).
- If the PyBullet window fails on your graphics driver, the app falls back to `direct` mode automatically.
- Turning on Objects the first time loads YOLO (and may download `yolov8n.pt`), so the window pauses a few seconds. Put the file in `models/` to avoid the download.
- `models/humanoid.urdf` is regenerated on every run from `simulation/humanoid.py`.
- Simulated camera input (robot camera) and real webcam input are separate windows and separate code paths.

## Body mimic (feature 7)

The robot copies your posture with MediaPipe Pose: **standing** (arms, legs, head and torso lean are copied joint by joint),
**walking / running** (animated gait at your measured step rate, in place), **lying down** (robot lies down, head on the
same side as yours). Needs your shoulders and hips visible; for walk/run detection your knees or ankles must be visible too,
so put the laptop ~2 m away. By default the robot acts like your mirror image; set `POSE_SWAP_SIDES = True` in `config.py`
for same-side copying. Tune `RUN_MIN_RATE`, `WALK_MIN_RATE`, `LYING_ANGLE_DEG` if postures switch too early or late.

## Obstacle warning (feature 8)

Point the camera ahead of you (turning it on switches to a normal, non-mirrored view). It learns the floor colour just in
front of the camera (press `F` to re-learn while the floor is clear) and splits the floor area into left / center / right
lanes. It shows the path state (clear, caution, stop), a rough distance, and an instruction such as "Obstacle ahead, about
1.5 meters. Move left." Press `V` for spoken instructions (Windows speech, no extra install).
Distance depends on `OBSTACLE_CAMERA_HEIGHT_M`, `OBSTACLE_CAMERA_TILT_DEG` and `OBSTACLE_HFOV_DEG` in `config.py`.

Limits: one normal camera has no depth sensor, so this is a heuristic. Patterned or shiny floors, glass, thin objects,
steps and holes may be missed or falsely flagged. Treat it as a demo, not a safety device.
One camera cannot face you and the path at once: use body mimic OR obstacle warning at a time (or run a second camera with `--camera`).