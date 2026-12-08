# Development log

| Phase | Implementation and verification |
| --- | --- |
| Environment and structure | Created CubeMotion in the confirmed empty workspace. Reviewed Windows wheels and MediaPipe Tasks documentation. Downloaded project-local CPython 3.12.16, created .venv, and installed the pinned requirements. Windows Application Control blocked the virtual environment launcher during setup, so the setup and launch scripts support the local base interpreter with isolated project site packages. |
| Camera and tracking | Implemented separate latest-frame capture and CPU inference workers. Downloaded Google's versioned model and processed a synthetic frame. Camera access failed in the restricted session and worked with normal desktop device access. The live smoke test detected two hands simultaneously. |
| Gesture recognition | Added normalized pinch, finger angles, smoothing, handedness, identity retention, and per-hand gesture latches. Exercised normalized pinch, hysteresis, dwell, cooldown, and loss with synthetic landmarks. |
| Cube mechanics | Added integer cubies, oriented stickers, outer turns and middle slices, history, and legal scrambles. Compared standard turn sequences with a reference model. |
| 3D rendering | Built beveled cubies, lit stickers, perspective highlighting, and an OpenGL dashboard. Verified context creation and repeated frame rendering through the Windows launch script. |
| Spatial interaction | Added ray picking, projected layer tangents, continuous previews, and release/cancel transactions. Tested both turn directions, snap thresholds, and duplicate suppression. Tested a synthetic pinch from landmark mapping through a single logical commit. |
| Solver | Retained the Python Kociemba backend after a Windows wheel trial had slower cold initialization. Fixed the reference test by initializing its move tables before applying expected sequences. Validated facelet legality, center-relative slice conversion, and solutions on independent cube copies. Verified the background solver through session playback. |
| Dashboard and modes | Added controls, solution playback, pause and step, learning checks, challenge scoring, and local personal-best storage. Exercised pause, step, undo, and redo in the session tests. |
| Calibration and performance | Added configurable pinch, reach, rotation sensitivity, camera selection, mirroring, and live timings. Fixed a burst-sensitive camera FPS counter by counting delivery over one-second windows. |
| Integration and documentation | Verified the Windows setup and launch scripts, ran the complete test suite, and documented installation, controls, architecture, measurements, and manual gesture acceptance. |

