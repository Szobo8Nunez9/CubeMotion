# CubeMotion V2 gesture report

## Source diagnosis

| V1 behavior | Consequence |
| --- | --- |
| Each digit used the minimum of two joint angles and one 155° cutoff for the four fingers. The index order for the measured PIP and DIP angles was correct. MCP bend was absent. | One imperfect joint estimate could make an extended finger fail. Four failures were treated as a fist, even without evidence that the fingers curled. Open palm required all four to pass. |
| Pointing and peace sign used exact binary masks. Every below-threshold finger was counted as curled. | Mildly bent or uncertain fingers could turn a correct pose into Unknown or Fist. |
| Pinch already used aspect-adjusted, palm-size-normalized distance with two thresholds. | The V2 implementation retains this measurement and separates release hysteresis from pose transitions. |
| Thumbs-up required a stiff thumb and a large vertical gap in the camera image. | It was sensitive to how the user rolled their hand. |
| The percentage in the dashboard and classifier gate came from MediaPipe's handedness category. | A high left/right score could appear beside a wrong pose. It did not indicate the gesture classifier's certainty. |
| A fixed EMA filtered joints and pointer motion together. Orbit used deltas in viewport pixels, and references were tracked without a hand-set key. | Pose changes could lag. Motion response varied with viewport size, and one-hand/two-hand transitions could inherit a previous position. |

The reported timestamps are observations from the supplied brief. This diagnosis comes from inspecting the V1 code and rerunning comparison cases. Raw measurements from the original video were unavailable.

## Architecture and behavior

The application uses one MediaPipe Hand Landmarker for two hands. V2 classifies static poses using a wrist-relative frame, MCP/PIP/DIP dot products, normalized digit reach, and separate extended, curled, and relaxed states. World landmarks supply pose measurements when available. A size-normalized geometric pinch uses separate activation and release thresholds. The dashboard labels handedness confidence explicitly in diagnostics. The geometry has no calibrated gesture-probability output.

Open-palm motion uses a dead zone, separate horizontal and vertical gains, and a palm-position anchor. Zoom uses the separation of two stabilized open palms. The reference is reset when the active set of hands changes. Adaptive pointer smoothing filters small jitter and reduces filtering during faster movement. Fist requires sustained curl evidence. A pinched layer locks its axis, preserves the preview through brief loss, and cancels after prolonged loss. Scramble and solve require uninterrupted, stabilized evidence and a command cooldown. A recognized sideways thumb pose is displayed without starting a solve because rotating a thumbs-down photo can produce the same anatomical pose.

The live calibration samples nine poses and movements. It estimates thresholds only when the samples offer enough separation to support an adjustment. It applies those values to the same controls used during interaction. The cube engine, solver, renderer, and move-commit transaction use their existing code.

## Official model comparison

The optional comparison runs Hand Landmarker and the official Gesture Recognizer sequentially. The canned model can supply separate confidence scores and its own landmarks, so a hybrid could replace the Hand Landmarker and still use a geometric pinch. V2 keeps the geometric path because it exposes per-finger measurements for calibration for the live controls and handled the rotated pointing and peace examples in this check. The small example set does not establish general accuracy. [MediaPipe Gesture Recognizer documentation](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer?tab=Python)

| Public MediaPipe photograph | Legacy original / rotated 90° | V2 original / rotated 90° | Official canned original / rotated 90° |
| --- | --- | --- | --- |
| Victory | Unknown / Unknown | Peace / Peace | Victory / None |
| Pointing up | Fist / Fist | Point / Point | Pointing Up / None |
| Thumbs up | Thumbs up / Fist | Thumbs up / Thumb sideways | Thumb Up / None |
| Thumbs down | Fist / Thumbs up | Unknown / Thumb sideways | Thumb Down / None |

Photo comparison medians were 0.389 ms per hand for the legacy geometry and 0.526 ms for V2. Independent image-mode task medians were 40.86 ms for Hand Landmarker and 36.10 ms for Gesture Recognizer. This set contains eight frames, including rotated copies. In a separate 75-frame camera clip with no detected hands, the video-mode medians were 21.11 ms and 20.78 ms respectively. [Public MediaPipe photo filenames and model references](https://github.com/google-ai-edge/mediapipe/issues/6413)

On a separate open-palm check, V2 labeled all four detections as Open palm across the published left and right palm photos and their rotated, mirrored versions. Legacy labeled all four Unknown. The canned model returned Open Palm for one and None for three. Both pipelines produced no detection on a third photo and its transformed copy. These are still images, so this check does not measure orbit behavior. [Left palm photo by Eyefive45](https://commons.wikimedia.org/wiki/File:Open_Palm_of_the_Left_Hand,_Fingers.jpg) [Right palm photo by Eyefive45](https://commons.wikimedia.org/wiki/File:Right_Hand_Palm.png) [Third palm photo by ESEMES](https://commons.wikimedia.org/wiki/File:Human_Palm.jpg)

## Windows smoke tests

| 600-frame run | Final rolling render FPS | Final rolling camera FPS | Median tracker time | Maximum hands |
| --- | ---: | ---: | ---: | ---: |
| V1 | 61.3 | 29.5 | 31.0 ms (181 samples) | 1 |
| V2 | 59.9 | 31.0 | 16.0 ms (232 samples) | 0 |

V2's median capture-to-gesture measurement in that clip was 32.0 ms. It measures the time from camera acquisition to the completed controller update. It excludes display scanout and the intentional time for command dwell. The two clips had different hand content, so the tracking medians do not establish a tracking speedup. A separate V2 camera-off run rendered 120 frames at 60.6 FPS and wrote a structurally valid diagnostic JSONL record.

## Validation and manual acceptance

All 85 automated tests passed on Windows, including all 29 V1 tests. Added coverage includes rotation, mirroring, handedness, translation, and scale of synthetic landmarks, false locking, command interruption, movement gain and dead zones, two-hand transition, smoothing response, diagnostic export, calibration persistence, and rendering the settings and calibration panels to a surface.

With the user's webcam and lighting, complete the nine calibration steps and repeat the original video sequence. Check open-palm orbit with left and right hands at several angles, switch between orbit and two-hand zoom, verify a fist unlocks when released, test both outer and middle-layer grabs through brief occlusion, and confirm peace and thumbs-up each fire only once. Use F4 to inspect raw and stabilized labels and F5 to collect time-aligned local diagnostics. The V2 benchmark and photo checks do not verify a full physical gesture session.

