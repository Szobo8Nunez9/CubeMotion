"""Latest-frame camera capture and CPU MediaPipe Tasks inference."""
from dataclasses import dataclass
from itertools import permutations
import logging
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np

from config import Settings, ensure_model

FINGERS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
           (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
CONNECTIONS = tuple(edge for chain in FINGERS for edge in zip(chain, chain[1:]))


def angle(a: np.ndarray, joint: np.ndarray, b: np.ndarray) -> float:
    u, v = a - joint, b - joint
    size = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(u @ v / size, -1, 1)))) if size > 1e-9 else 0.0


@dataclass
class Hand:
    identity: int
    side: str
    score: float
    points: np.ndarray
    world: np.ndarray
    velocity: np.ndarray
    raw_points: np.ndarray | None = None


class Identities:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.tracks: dict[int, tuple[Hand, float]] = {}
        self.next_id = 0

    def update(self, observations: list[Hand], now: float) -> list[Hand]:
        self.tracks = {key: value for key, value in self.tracks.items()
                       if now - value[1] <= self.settings.lost_grace}
        keys = list(self.tracks)
        # Evaluate all assignments for at most two hands, including new arrivals.
        def cost(assignment: tuple[int, ...]) -> float:
            total = 0.0
            for hand, key in zip(observations, assignment):
                if key >= 0:
                    old, ts = self.tracks[key]
                    predicted = old.points[0, :2] + old.velocity * min(now - ts, 0.08)
                    total += np.linalg.norm(hand.points[0, :2] - predicted)
                    total += 0.08 * (hand.side != old.side)
                else:
                    total += 0.27
            return total

        assignment = min(permutations(keys + [-1, -2], len(observations)), key=cost)
        for hand, key in zip(observations, assignment):
            hand.raw_points = hand.points.copy()
            if key < 0:
                key = self.next_id
                self.next_id += 1
            else:
                old, ts = self.tracks[key]
                dt = max(now - ts, 0.001)
                speed = np.linalg.norm(hand.raw_points[:, :2] - old.raw_points[:, :2], axis=1) / dt
                tau = self.settings.smoothing / (1 + self.settings.smoothing_boost * speed)
                alpha = (1 - np.exp(-dt / np.maximum(tau, .001)))[:, None]
                hand.points = old.points + alpha * (hand.points - old.points)
                hand.velocity = (hand.points[0, :2] - old.points[0, :2]) / dt
                hand.side = old.side
            hand.identity = key
            self.tracks[key] = hand, now
        return observations


@dataclass
class Snapshot:
    rgb: np.ndarray
    hands: list[Hand]
    captured: float
    tracking_ms: float
    camera_fps: float


class Vision:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.frame = None
        self.snapshot: Snapshot | None = None
        self.status = "Starting camera"
        self.stop = Event()
        self.ready = Event()
        self.threads = [Thread(target=self.capture, daemon=True),
                        Thread(target=self.track, daemon=True)]
        for thread in self.threads:
            thread.start()

    def close(self) -> None:
        self.stop.set()
        self.ready.set()
        for thread in self.threads:
            thread.join(timeout=0.4)

    def capture(self) -> None:
        while not self.stop.is_set():
            camera = self.settings.camera
            cap = cv2.VideoCapture(camera)
            sample_started = None
            frame_count, fps = 0, 0.0
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                while not self.stop.is_set() and cap.isOpened() and camera == self.settings.camera:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    now = monotonic()
                    if sample_started is None:
                        sample_started = now
                    else:
                        frame_count += 1
                        interval = now - sample_started
                        if interval >= 1:
                            fps = frame_count / interval
                            sample_started, frame_count = now, 0
                    mirror = self.settings.mirror
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), now, fps, (camera, mirror)
                    self.ready.set()
            finally:
                cap.release()
            if not self.stop.is_set() and camera == self.settings.camera:
                self.status = f"Camera {self.settings.camera} unavailable. Retrying."
                self.stop.wait(1.5)

    def track(self) -> None:
        try:
            import mediapipe as mp

            vision = mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure_model()),
                                                  delegate=mp.tasks.BaseOptions.Delegate.CPU),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=self.settings.confidence,
                min_hand_presence_confidence=self.settings.confidence,
                min_tracking_confidence=self.settings.tracking_confidence)
            identities = Identities(self.settings)
            last_ms = -1
            last_frame = None
            input_mapping = None
            with vision.HandLandmarker.create_from_options(options) as landmarker:
                while not self.stop.is_set():
                    self.ready.wait(0.1)
                    self.ready.clear()
                    frame = self.frame
                    if frame is None or frame is last_frame or self.stop.is_set():
                        continue
                    last_frame = frame
                    rgb, timestamp, fps, mapping = frame
                    if mapping != input_mapping:
                        identities.tracks.clear()
                        input_mapping = mapping
                    _, mirror = mapping
                    start = monotonic()
                    last_ms = max(last_ms + 1, int(timestamp * 1000))
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
                    hands = []
                    for i, (points, categories) in enumerate(zip(result.hand_landmarks, result.handedness)):
                        world = result.hand_world_landmarks[i] if i < len(result.hand_world_landmarks) else []
                        side = categories[0].category_name
                        if not mirror:
                            side = "Right" if side == "Left" else "Left"
                        hands.append(Hand(-1, side, categories[0].score,
                                          np.array([(p.x, p.y, p.z) for p in points]),
                                          np.array([(p.x, p.y, p.z) for p in world]),
                                          np.zeros(2)))
                    hands = identities.update(hands, timestamp)
                    self.snapshot = Snapshot(rgb, hands, timestamp, (monotonic() - start) * 1000, fps)
                    self.status = "Tracking" if hands else "Show your hands to the camera"
        except Exception as exc:
            logging.exception("event=hand_tracking_failed")
            self.status = f"Hand tracker unavailable: {exc}"

