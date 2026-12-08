# CubeMotion

CubeMotion is a local Windows desktop app for manipulating a 3×3 Rubik's Cube with a webcam. It supports free play, an animated two-phase solver, guided learning, and timed challenges. Mouse and keyboard controls are available for every puzzle operation.

## Install and launch on Windows

Use 64-bit Windows and Python 3.12. With [uv](https://docs.astral.sh/uv/) installed, open PowerShell in this folder and run:

```powershell
.\setup.ps1
.\run.ps1
```

Setup downloads a Python runtime into `.python`, creates `.venv`, installs the dependencies, and fetches the official Hand Landmarker model. Use `.\setup.ps1 -Python 'C:\path\to\python.exe'` to use an existing Python 3.12 installation. On hosts where the virtual environment launcher is unavailable, the scripts use the working base interpreter and this project's isolated site-packages directory.

If PowerShell blocks local scripts under its default execution policy, use `Set-ExecutionPolicy -Scope Process RemoteSigned` for the current PowerShell window, if allowed by your organization. The direct Python commands below also work with a usable virtual environment.

To use an existing Python 3.12 installation and pip directly:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

After activating a working virtual environment, `python main.py` launches normally. Run `.\run.ps1 --no-camera` for mouse and keyboard operation without webcam capture. The Hand Landmarker model also downloads automatically on first webcam launch if missing. Frames and landmarks are processed locally. [Google MediaPipe Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python)

## Gesture controls

| Gesture | Action |
| --- | --- |
| Point with the index finger | Move the cursor and highlight the cubie under it. |
| Pinch the thumb and index finger | Grab the cubie under the fingertip. |
| Pinch and drag | Select the layer whose projected movement aligns with the drag. The layer previews continuously. |
| Release | Snap to a quarter turn once the preview passes the threshold. Shorter drags animate back to the original position. |
| Move one open palm | Orbit the cube without changing the puzzle. |
| Open both hands and change their separation | Zoom in or out. |
| Pinch with the left hand while the right hand is visible | Anchor the view while the right hand manipulates layers. Either hand can turn layers by itself. |
| Hold a fist | Lock the view while the gesture is held. |
| Hold a peace sign | Scramble once. |
| Hold thumbs-up with the tip angled upward | Start an automatic solve once. |
| Point at a toolbar control and hold | Activate it when the dwell indicator fills. |

Make sure your palm and fingertips fit in the webcam image. Start with **Balanced** in Settings. Precision dampens small movement and Fast responds to shorter motion. Sliders take effect immediately, and changing a gesture slider switches the preset to Custom. Use the mouse or Tab and arrow keys. Keys 1–4 select presets, M toggles mirroring, D restores defaults, and Enter saves settings locally.

In **Calibration**, choose Sample or press Enter for each of the nine prompts. After the countdown, hold the requested pose or move through a comfortable horizontal or vertical range. The panel displays recognized gestures and retries samples with too few landmarks. Apply uses separated samples to personalize extension, curl, pinch, and reachable movement, then saves. Pointing, peace, and thumbs-up samples also let you check those gesture definitions during the workflow.

## Mouse and keyboard

Left-click a cubie and drag to turn a layer. Right-drag to orbit. Scroll to zoom. Click the toolbar controls, or use these shortcuts.

| Key | Action |
| --- | --- |
| U, D, L, R, F, B | Turn an outer face clockwise. Hold Shift for inverse or Ctrl for a half turn. |
| M, E, K | Turn the middle, equator, or standing slice. K enters the standard S move. |
| Space / S | Scramble / solve |
| Backspace | Reset to Free Play |
| Z / Y | Undo / redo |
| P / Period | Pause or resume / advance one solution move |
| H / C | Learning Mode / Challenge Mode |
| F1 / F2 / F3 | Tutorial / Calibration / Settings |
| F4 / F5 | Developer overlay / toggle local JSONL logging |
| Esc | Close an open panel or exit |

## Modes

- **Free Play** starts on launch. Scramble mixes the cube and leaves it ready for manual play. The session records committed turns, including undo and redo, and can replay the active history.
- **Automatic Solver** verifies the solution on a copy, then animates each move. The current move and remaining count appear in the solution panel. Use Pause, Step, and the solver speed control in Settings.
- **Learning Mode** starts with Hint. Follow the highlighted layer and notation. A guided half turn also accepts two matching quarter turns.
- **Challenge Mode** starts its timer after the scramble finishes. It records elapsed time, move count, moves per second, and a local personal best in `personal_best.json`.

## Architecture

| Module | Responsibility |
| --- | --- |
| `config.py` | Local settings and official model acquisition |
| `vision.py` | Latest-frame camera capture, CPU inference, hand assignment, smoothing, and landmark measurements |
| `gestures.py` | Palm-relative joint angles, extension and curl evidence, pinch geometry |
| `interaction.py` | Screen mapping, perspective picking, gesture debounce, and layer previews |
| `controls.py` / `calibration.py` | Live sliders, presets, calibration samples, and diagnostic overlay |
| `diagnostics.py` | Opt-in local JSONL for replay analysis |
| `cube.py` | Integer cubie positions, sticker orientation, legal scrambles, history, and verified solver conversion |
| `session.py` | One active turn at a time, mode transitions, undo/redo transactions, and background solver work |
| `rendering.py` / `dashboard.py` | OpenGL cube and Pygame controls, camera panel, status, and solution display |
| `main.py` | Window event loop and application integration |

Picking transforms a fingertip ray into the cube's local coordinates. The initial drag is compared with projected turn directions at the hit point. During a preview the renderer rotates only the selected layer. On completion, the session commits the turn once using integer coordinates. Middle-slice turns move the centers, so solver facelets use the current center colors as their reference. The camera and tracker each process only the latest available frame. OpenGL stays on the main thread. [Two-phase solver API](https://pypi.org/project/rubik-solver-py/)

## Tests and troubleshooting

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\run.ps1 --no-camera --smoke-frames 100
```

If the virtual environment launcher is unavailable, use `.\run.ps1 --no-camera` to check graphics. For tests with the setup fallback, set `$env:PYTHONPATH = "$PWD\.venv\Lib\site-packages"` and invoke the `python.exe` under `.python` with `-m pytest -q`.

- **Camera unavailable.** Check camera access for desktop apps, close other apps using it, and try a different camera index in Settings. Mouse and keyboard remain available.
- **Orbit or layer turns need too much travel.** Record comfortable horizontal and vertical reach in Calibration or adjust the respective sensitivity sliders. Check mirroring and lower the dead zone if fine movements are ignored.
- **Pinch or release is hard to trigger.** Adjust the pinch threshold and try a larger drag. Keep the index fingertip and thumb visible. A brief tracking gap preserves the grab and a longer gap cancels it.
- **Missing model.** The app downloads the model from Google's official storage endpoint. Run setup on a network that permits the download or place the official bundle at `models/hand_landmarker.task`.
- **OpenGL window unavailable.** Use a local Windows desktop with an OpenGL 2.1-capable display driver. SDL's dummy video backend cannot create this window.
- **Solver initialization.** The first solution may take longer while the backend constructs its tables. The window remains interactive during calculation. A solver error appears in the session message.

See [DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) and [PERFORMANCE.md](docs/PERFORMANCE.md) for verification results and the manual webcam acceptance procedure.

## Gesture diagnostics

F4 shows raw and stabilized labels, joint angles and finger states, handedness confidence, pinch thresholds, palm coordinates, active rotation, and estimated latency. The geometric classifier has no calibrated gesture-probability score. F5 starts or stops appending JSONL under `diagnostics/gestures.jsonl`. To choose a file, use `.\run.ps1 --gesture-log diagnostics\trial.jsonl`. The log contains local landmark coordinates, gesture evidence, timestamps, interaction states, and cube/view transformations. It excludes camera images and stays off by default.

See [GESTURE_V2_REPORT.md](docs/GESTURE_V2_REPORT.md) for the source diagnosis, benchmark results, and remaining physical checks. To reproduce the public-image comparison in an activated environment, run `python compare_gestures.py --examples`. Use `--camera 0 --frames 75` for a local in-memory camera comparison. The benchmark executes the two MediaPipe tasks sequentially.

