"""Compare static classifiers on identical frames held in RAM, sequentially."""
import argparse
from collections import Counter
from statistics import median
from time import perf_counter
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np

from config import ROOT, Settings, ensure_model
from gestures import evaluate
from vision import FINGERS, Hand, angle

RECOGNIZER_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
                  "gesture_recognizer/float16/1/gesture_recognizer.task")


def legacy(hand: Hand, aspect: float, settings: Settings) -> str:
    if hand.score < .65:
        return "Unknown"
    points = hand.points * (aspect, 1, aspect)
    if np.linalg.norm(points[4] - points[8]) / max(np.linalg.norm(points[9] - points[0]), .001) < settings.pinch_on:
        return "Pinch"
    geometry = hand.world if len(hand.world) else points
    angles = [min(angle(*(geometry[i] for i in chain[1:4])),
                  angle(*(geometry[i] for i in chain[2:5]))) for chain in FINGERS]
    masks = {15: "Open palm", 3: "Peace", 1: "Point"}
    mask = sum((1 << i) for i, value in enumerate(angles[1:]) if value >= 155)
    if mask == 0:
        size = np.linalg.norm(hand.points[0, :2] - hand.points[9, :2])
        if angles[0] >= 150 and hand.points[4, 1] < hand.points[5, 1] - size * .45:
            return "Thumbs up"
        return "Fist"
    return masks.get(mask, "Unknown")


def inputs(count: int, camera: int | None) -> list[np.ndarray]:
    if camera is None:
        return [np.zeros((480, 640, 3), dtype=np.uint8)] * count
    cap = cv2.VideoCapture(camera)
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        frames = []
        for _ in range(count):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Camera {camera} stopped delivering frames")
            frames.append(cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()


def examples() -> tuple[list[np.ndarray], list[str]]:
    frames, names = [], []
    for name in ("thumbs_down", "victory", "thumbs_up", "pointing_up"):
        url = f"https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/{name}.jpg"
        with urlopen(url, timeout=15) as response:
            pixels = np.frombuffer(response.read(), dtype=np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(pixels, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        frames.extend((rgb, cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)))
        names.extend((name, name + " rotated 90 deg"))
    return frames, names


def compare(frames: list[np.ndarray], names: list[str] | None = None) -> None:
    task = mp.tasks.vision
    opts = {"running_mode": task.RunningMode.IMAGE if names else task.RunningMode.VIDEO, "num_hands": 2}
    base = mp.tasks.BaseOptions
    images = [mp.Image(image_format=mp.ImageFormat.SRGB, data=frame) for frame in frames]
    before, after, canned = Counter(), Counter(), Counter()
    land_times, rec_times, before_times, after_times = [], [], [], []
    s = Settings()
    with task.HandLandmarker.create_from_options(task.HandLandmarkerOptions(
            base_options=base(model_asset_path=str(ensure_model())), **opts)) as detector:
        for i, image in enumerate(images):
            start = perf_counter()
            result = detector.detect(image) if names else detector.detect_for_video(image, i * 33)
            land_times.append((perf_counter() - start) * 1000)
            for side, pixels, world in zip(result.handedness, result.hand_landmarks, result.hand_world_landmarks):
                def as_array(points):
                    return np.asarray([(p.x, p.y, p.z) for p in points])

                hand = Hand(-1, side[0].category_name, side[0].score, as_array(pixels),
                            as_array(world), np.zeros(2))
                aspect = image.width / image.height
                start = perf_counter()
                old = legacy(hand, aspect, s)
                before[old] += 1
                before_times.append((perf_counter() - start) * 1000)
                start = perf_counter()
                pose = evaluate(hand, aspect, s, False)
                after[pose.gesture] += 1
                after_times.append((perf_counter() - start) * 1000)
                if names:
                    print(f"{names[i]}: legacy {old}, V2 {pose.gesture}")
    model = ensure_model(ROOT / "models" / "gesture_recognizer.task", RECOGNIZER_URL)
    with task.GestureRecognizer.create_from_options(task.GestureRecognizerOptions(
            base_options=base(model_asset_path=str(model)), **opts)) as recognizer:
        for i, image in enumerate(images):
            start = perf_counter()
            result = recognizer.recognize(image) if names else recognizer.recognize_for_video(image, i * 33)
            rec_times.append((perf_counter() - start) * 1000)
            for categories in result.gestures:
                if categories:
                    canned[categories[0].category_name] += 1
                    if names:
                        print(f"{names[i]}: canned {categories[0].category_name} ({categories[0].score:.2f})")
    print(f"Frames: {len(images)}." if names else
          f"Frames: {len(images)}. Unlabeled input; counts are not accuracy.")
    print(f"Hand Landmarker median: {median(land_times):.2f} ms")
    print(f"Gesture Recognizer median: {median(rec_times):.2f} ms")
    print(f"Legacy decisions: {dict(before)}")
    print(f"V2 decisions: {dict(after)}")
    print(f"MediaPipe canned decisions (no pinch override): {dict(canned)}")
    if before_times:
        print(f"Per-hand geometry median: legacy {median(before_times):.3f} ms, V2 {median(after_times):.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="Capture this local camera instead of using blank frames")
    parser.add_argument("--examples", action="store_true", help="Fetch four public MediaPipe photo examples")
    parser.add_argument("--frames", type=int, default=45, choices=range(1, 151), metavar="1-150")
    args = parser.parse_args()
    if args.examples:
        compare(*examples())
    else:
        compare(inputs(args.frames, args.camera))

