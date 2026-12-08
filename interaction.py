"""Perspective picking and stateful hand manipulation."""
from dataclasses import dataclass
from enum import StrEnum
from math import radians, tan

import numpy as np

from config import Settings
from cube import LAYERS, TURN_SIGNS, Move
from gestures import Pose, evaluate
from vision import Hand


def rotation(axis: int, degrees: float) -> np.ndarray:
    result = np.eye(3)
    a, b = (axis + 1) % 3, (axis + 2) % 3
    angle = radians(degrees)
    result[a, a] = result[b, b] = np.cos(angle)
    result[b, a] = np.sin(angle)
    result[a, b] = -result[b, a]
    return result


class View:
    def __init__(self) -> None:
        self.yaw, self.pitch = -32.0, 24.0
        self.distance = self.goal = 8.3
        self.width, self.height = 800, 680
        self.orientation = np.eye(3)
        self.update()

    def update(self) -> None:
        self.orientation = rotation(0, self.pitch) @ rotation(1, self.yaw)

    @property
    def focal(self) -> float:
        return self.height / (2 * tan(radians(19)))

    def project(self, point: np.ndarray) -> np.ndarray:
        x, y, z = self.orientation @ point
        return np.array((self.width / 2 + x * self.focal / (self.distance - z),
                         self.height / 2 - y * self.focal / (self.distance - z)))

    def ray(self, screen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = screen - (self.width / 2, self.height / 2)
        inverse = self.orientation.T
        return inverse @ (0, 0, self.distance), inverse @ (x / self.focal, -y / self.focal, -1)

    def orbit(self, delta: np.ndarray) -> None:
        self.orbit_degrees(delta * 0.45)

    def orbit_degrees(self, delta: np.ndarray) -> None:
        self.yaw = (self.yaw + delta[0]) % 360
        self.pitch = float(np.clip(self.pitch + delta[1], -85, 85))
        self.update()

    def zoom(self, factor: float) -> None:
        self.goal = float(np.clip(self.goal * factor, 6.2, 14))


@dataclass
class Hit:
    point: np.ndarray
    normal: np.ndarray
    cell: tuple[int, int, int]


def intersect(origin: np.ndarray, ray: np.ndarray, edge: float = 1.47) -> Hit | None:
    nearest = float("inf")
    result = None
    for axis in range(3):
        if abs(ray[axis]) < 1e-8:
            continue
        sign = -1 if ray[axis] > 0 else 1
        distance = (sign * edge - origin[axis]) / ray[axis]
        p = origin + distance * ray
        if 0 <= distance < nearest and np.all(np.abs(p) <= edge + 1e-7):
            normal = np.eye(3)[axis] * sign
            cell = tuple(np.clip(np.rint(p), -1, 1).astype(int))
            result, nearest = Hit(p, normal, cell), distance
    return result


@dataclass
class Drag:
    hit: Hit
    start: np.ndarray
    layer: tuple[int, int] | None = None
    tangent: np.ndarray | None = None
    angle: float = 0.0
    reach: tuple[float, float] | None = None

    def gain(self, view: View, settings: Settings) -> float:
        scale = 300 / view.height * settings.rotation
        if self.reach is not None and self.tangent is not None:
            scale *= .65 / np.linalg.norm(self.tangent * self.reach)
        return scale

    def update(self, view: View, point: np.ndarray, settings: Settings) -> None:
        delta = point - self.start
        if self.layer is None and np.linalg.norm(delta) >= settings.drag_deadzone * view.height / 720:
            candidates = []
            for axis, side in LAYERS.values():
                if self.hit.cell[axis] != side:
                    continue
                # Project the initial velocity of this point around the candidate axis.
                p = self.hit.point
                velocity = np.cross(np.eye(3)[axis], p)
                tangent = (view.project(p + 0.01 * velocity) - view.project(p)) / 0.01
                length = np.linalg.norm(tangent)
                if length > 4:
                    alignment = abs(delta @ tangent) / (length * np.linalg.norm(delta))
                    on_face = abs(self.hit.normal[axis])
                    candidates.append((alignment - 0.10 * on_face, axis, side, tangent))
            if candidates:
                score, axis, side, tangent = max(candidates, key=lambda c: c[0])
                if score >= 0.53:
                    self.layer = axis, side
                    self.tangent = tangent / np.linalg.norm(tangent)
        if self.tangent is not None:
            self.angle = float(np.clip(delta @ self.tangent * self.gain(view, settings), -112, 112))

    def release(self, snap: float) -> Move | None:
        if self.layer is None or abs(self.angle) < snap:
            return None
        face = next(f for f, layer in LAYERS.items() if layer == self.layer)
        return Move(face, TURN_SIGNS[face] if self.angle > 0 else -TURN_SIGNS[face])


class State(StrEnum):
    IDLE = "Idle"
    HOVERING = "Hovering"
    SELECTING = "Selecting"
    GRABBING = "Grabbing"
    DRAGGING = "Dragging"
    ROTATING = "Orbit / zoom"
    RELEASING = "Releasing"
    LOCKED = "Locked / anchored"


def classify(hand: Hand, aspect: float, settings: Settings, pinched: bool) -> str:
    return evaluate(hand, aspect, settings, pinched).gesture


class Debounce:
    def __init__(self) -> None:
        self.raw = self.stable = "Unknown"
        self.since = self.stable_since = 0.0
        self.fired = False
        self.last_seen = float("-inf")

    def update(self, gesture: str, now: float, delay: float) -> str:
        if gesture != self.raw:
            self.raw, self.since = gesture, now
        if self.raw != self.stable and now - self.since >= delay:
            self.stable, self.stable_since, self.fired = self.raw, now, False
        return self.stable


class Controller:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = State.IDLE
        self.cursor = None
        self.cursor_gesture = "Unknown"
        self.hover = None
        self.drag: Drag | None = None
        self.owner: int | None = None
        self.last_seen = 0.0
        self.cooldown_end = 0.0
        self.filters: dict[int, Debounce] = {}
        self.labels: dict[int, str] = {}
        self.poses: dict[int, Pose] = {}
        self.orbit_sample = None
        self.zoom_sample = None
        self.motion_ids: tuple[int, ...] = ()
        self.rebase_drag = False

    def map_point(self, p: np.ndarray, view: View) -> np.ndarray:
        margin = np.array((self.settings.horizontal_margin, self.settings.vertical_margin))
        return (p[:2] - margin) / (1 - 2 * margin) * (view.width, view.height)

    def cancel(self) -> None:
        self.drag = None
        self.owner = None
        self.hover = None
        self.orbit_sample = self.zoom_sample = None
        self.motion_ids = ()
        self.rebase_drag = False
        self.state = State.IDLE

    def update(self, hands: list[Hand], aspect: float, now: float, view: View,
               blocked: bool, orbit_only: bool = False) -> tuple[str | None, Move | None, float]:
        s = self.settings
        self.labels = {}
        self.poses = {}
        current = {hand.identity: hand for hand in hands}
        for key in set(self.filters) - set(current):
            latch = self.filters[key]
            if now - latch.last_seen > s.lost_grace and key != self.owner:
                del self.filters[key]
            elif latch.raw != "Unknown":
                latch.raw, latch.since = "Unknown", now
        for hand in hands:
            latch = self.filters.setdefault(hand.identity, Debounce())
            latch.last_seen = now
            pose = self.poses[hand.identity] = evaluate(
                hand, aspect, s, "Pinch" in (latch.raw, latch.stable) or hand.identity == self.owner)
            raw = pose.gesture
            if not pose.usable:
                current.pop(hand.identity)
                if latch.raw != "Unknown":
                    latch.raw, latch.since = "Unknown", now
                self.labels[hand.identity] = "Unknown"
                continue
            delay = s.debounce * (2.6 if raw == "Fist" else 1.3 if latch.stable == "Pinch" else 1)
            self.labels[hand.identity] = latch.update(raw, now, delay)

        reliable = list(current.values())
        primary = current.get(self.owner) if self.drag is not None else next(
            (h for h in reliable if h.side == "Right"), reliable[0] if reliable else None)
        if primary is None:
            self.cursor = self.hover = None
            self.cursor_gesture = "Unknown"
            self.orbit_sample = self.zoom_sample = None
            self.motion_ids = ()
            self.rebase_drag = self.drag is not None
            if now - self.last_seen > s.lost_grace:
                angle = self.drag.angle if self.drag else 0.0
                self.cancel()
                self.filters = {key: value for key, value in self.filters.items() if key in current}
                return None, None, angle
            return None, None, 0.0

        self.last_seen = now
        point = self.map_point(primary.points[8], view)
        self.cursor = point
        gesture = self.labels[primary.identity]
        self.cursor_gesture = gesture
        latch = self.filters[primary.identity]
        secondary = next((h for h in reliable if h.identity != primary.identity), None)
        other = self.labels.get(secondary.identity) if secondary else None
        if blocked:
            self.cancel()
            for active in self.filters.values():
                if active.stable in ("Peace", "Thumbs up", "Pinch"):
                    active.fired = True
            return None, None, 0.0
        if orbit_only:
            if gesture == latch.raw == "Open palm":
                self.move_view(primary, secondary if other == "Open palm" and
                               self.filters[secondary.identity].raw == "Open palm" else None, view)
                self.state = State.ROTATING
            else:
                self.cancel()
            if gesture in ("Peace", "Thumbs up", "Pinch"):
                latch.fired = True
            return None, None, 0.0
        if self.drag is not None:
            drag = self.drag
            if gesture != "Pinch":
                self.cancel()
                self.state = State.RELEASING
                return None, drag.release(s.snap_angle), drag.angle
            if latch.raw == "Pinch":
                if self.rebase_drag and drag.tangent is not None:
                    # Retain the last preview angle if the pointer returns elsewhere.
                    scale = drag.gain(view, s)
                    drag.start = point - drag.tangent * drag.angle / scale
                elif self.rebase_drag:
                    drag.start = point
                self.rebase_drag = False
                drag.update(view, point, s)
            self.state = State.DRAGGING if drag.layer else State.GRABBING
            return None, None, 0.0

        self.hover = intersect(*view.ray(point)) if gesture in ("Point", "Pinch") else None
        self.state = State.HOVERING if self.hover else State.IDLE
        if gesture != "Open palm" or latch.raw != "Open palm":
            self.orbit_sample = self.zoom_sample = None
            self.motion_ids = ()
        if gesture in ("Peace", "Thumbs up") and latch.raw == gesture and not latch.fired:
            if now >= self.cooldown_end and now - max(latch.stable_since, latch.since) >= s.dwell:
                latch.fired = True
                self.cooldown_end = now + s.cooldown
                return ("Scramble" if gesture == "Peace" else "Solve"), None, 0.0
        if gesture == "Pinch" and latch.raw == "Pinch" and not latch.fired:
            self.state = State.SELECTING
            if self.hover:
                latch.fired = True
                self.drag = Drag(self.hover, point, reach=(s.reach_x, s.reach_y))
                self.owner = primary.identity
                self.state = State.GRABBING
        elif gesture == "Fist" or other == "Pinch":
            self.state = State.LOCKED
            self.orbit_sample = self.zoom_sample = None
            self.motion_ids = ()
        elif gesture == "Open palm" and latch.raw == "Open palm":
            self.move_view(primary, secondary if other == "Open palm" and
                           self.filters[secondary.identity].raw == "Open palm" else None, view)
            self.state = State.ROTATING
        return None, None, 0.0

    def move_view(self, primary: Hand, secondary: Hand | None, view: View) -> None:
        settings = self.settings
        span = np.array((settings.reach_x, settings.reach_y))
        center = primary.points[[0, 5, 9, 13, 17], :2].mean(axis=0) / span
        identities = (primary.identity,) if secondary is None else (primary.identity, secondary.identity)
        if identities != self.motion_ids:
            self.orbit_sample = self.zoom_sample = None
            self.motion_ids = identities
        if secondary is not None:
            other = secondary.points[[0, 5, 9, 13, 17], :2].mean(axis=0) / span
            distance = np.linalg.norm(center - other)
            if self.zoom_sample is None:
                self.zoom_sample = distance
            else:
                delta = distance - self.zoom_sample
                if abs(delta) >= settings.zoom_deadzone:
                    view.zoom(np.exp(-np.clip(delta * settings.zoom_sensitivity, -.25, .25)))
                    self.zoom_sample = distance
            return
        if self.orbit_sample is None:
            self.orbit_sample = center
        delta = center - self.orbit_sample
        if np.linalg.norm(delta) >= settings.orbit_deadzone:
            view.orbit_degrees(np.clip(delta, -.24, .24) *
                               (settings.orbit_horizontal, settings.orbit_vertical))
            self.orbit_sample = center

