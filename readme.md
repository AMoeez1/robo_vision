# Humanoid Robot + Real-Time Computer Vision

Real webcam vision (OpenCV, MediaPipe) driving a virtual humanoid in PyBullet. CPU only, no GPU or hardware needed.

## Install (Windows 11, Python 3.11)

```powershell
cd HumanoidRobot
py -3.11 -m venv .venv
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
`6` tracking overlay, `C` switch camera, `R` robot response on/off, `Q`/`Esc` quit.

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