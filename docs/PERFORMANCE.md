# Performance and acceptance report

Measured on Windows with an AMD Ryzen 9 8940HX, NVIDIA GeForce RTX 5060 Laptop GPU, and ASUS FHD webcam and IR camera enumerated by Windows. CubeMotion used Python 3.12.16, Pygame 2.6.1, CPU MediaPipe inference, a 1180×720 OpenGL window, and a 60 FPS loop cap.

| Check | Observed result |
| --- | --- |
| 100-frame OpenGL smoke test through `run.ps1 --no-camera` | 59.2 FPS at the final rolling sample |
| 360-frame webcam smoke test with desktop device access | 59.9 render FPS, 29.5 camera delivery FPS, 31.0 ms median tracking time across 101 samples, and a maximum of two hands in one result |
| MediaPipe CPU inference on a synthetic frame | The official model processed a 640×480 blank frame and returned zero hands as expected |
| Three seeded, 24-move scrambles | Verified solutions calculated in about 0.09 to 0.81 seconds after solver initialization |
| Solver cache | 17.89 seconds to build the project-local cache, and about 0.02 seconds to load it on the next test run |
| Camera unavailable smoke test in the restricted session | The window continued rendering while OpenCV retried the camera |

Capture FPS is measured by counting delivered frames in one-second windows. The dashboard also reports gesture-processing time and estimated capture-to-draw delay. That estimate excludes sensor exposure, display scanout, and gesture dwell time. The webcam run verified live simultaneous two-hand detection. Gesture-to-turn behavior was exercised with synthetic landmarks, and the physical gesture mappings and their comfort remain to be checked through a full manual turn sequence.

## Manual webcam acceptance

1. Launch normally with a working webcam selected in Settings. Check that the left/right labels correspond to your physical hands with mirroring on and off.
2. Hold one open palm and move it. Confirm the cube orbits. Spread two open hands and confirm the cube zooms.
3. Point at an outer cubie. Pinch, drag past the snap angle, and release. Confirm one committed move and one history entry. Repeat on a middle row or column.
4. Repeat with a short drag and after leaving the frame for more than the tracking grace period. Both previews should return without a committed move.
5. Hold a peace sign to scramble. Hold thumbs-up to solve. Compare the animated moves with the solution panel and check the final solved state.
6. Start Challenge and complete a scramble manually. Confirm the final time, moves per second, and personal best. Observe live performance counters with both hands visible.

