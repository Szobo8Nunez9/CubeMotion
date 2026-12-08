"""Anatomical pose evidence in a wrist-relative frame."""
from dataclasses import dataclass

import numpy as np

from config import Settings

# CMC/MCP/IP/tip for the thumb, MCP/PIP/DIP/tip for the other fingers.
JOINTS = np.arange(1, 21).reshape(5, 4)
UNKNOWN = "Unknown"


@dataclass
class Pose:
    gesture: str
    pinch: float
    angles: np.ndarray
    extension: np.ndarray
    fingers: tuple[str, ...]
    palm: np.ndarray
    usable: bool


def evaluate(hand, aspect: float, settings: Settings, pinched: bool) -> Pose:
    raw = hand.raw_points if hand.raw_points is not None else hand.points
    screen = raw * (aspect, 1, aspect)
    points = hand.world if hand.world.shape == (21, 3) and np.isfinite(hand.world).all() else screen
    pinch = float(np.linalg.norm(screen[4] - screen[8]) /
                  max(np.linalg.norm(screen[9] - screen[0]), .001))
    wrist = points[0]
    center = points[JOINTS[1:, 0]].mean(axis=0)
    forward = center - wrist
    size = np.linalg.norm(forward)
    forward /= max(size, 1e-8)
    lateral = points[5] - points[17]
    lateral -= (lateral @ forward) * forward
    lateral /= max(np.linalg.norm(lateral), 1e-8)
    normal = np.cross(lateral, forward)
    palm = np.stack((lateral, forward, normal))

    digits = (points[JOINTS] - wrist) @ palm.T / max(size, 1e-8)
    bones = np.diff(digits, axis=1)
    lengths = np.linalg.norm(bones, axis=2)
    unit = bones / np.maximum(lengths[:, :, None], 1e-8)
    incoming = digits[:, 0]
    incoming = incoming / np.maximum(np.linalg.norm(incoming, axis=1)[:, None], 1e-8)
    adjacent = (unit[:, 1:] * unit[:, :-1]).sum(axis=2)
    dots = np.column_stack(((incoming * unit[:, 0]).sum(axis=1), adjacent))
    angles = np.degrees(np.arccos(np.clip(-dots, -1, 1)))

    # A finger can be straight at the DIP and still fold sharply at the PIP.
    reach = np.linalg.norm(bones.sum(axis=1), axis=1) / np.maximum(lengths.sum(axis=1), 1e-8)
    straight = np.clip((angles[:, 1:].min(axis=1) - 90) / 90, 0, 1)
    proximal = np.clip((angles[:, 0] - 65) / 75, 0, 1)
    extension = .50 * reach + .44 * straight + .06 * proximal
    fingers = tuple("extended" if x >= settings.extend_score else
                    "curled" if x <= settings.curl_score else "relaxed" for x in extension)
    thumb_out = (points[4] - points[2]) @ lateral / max(size, 1e-8)
    thumb_clear = np.linalg.norm(points[4] - points[5]) / max(size, 1e-8)
    thumb_pose = extension[0] >= .68 and thumb_clear >= .72 and thumb_out >= .26
    thumb_direction = screen[4, :2] - screen[2, :2]
    # A rotated thumbs-down can have the same anatomy as a thumbs-up.
    # Recognize sideways poses for diagnostics without assigning a command.
    thumb_vertical = thumb_direction[1] / max(np.linalg.norm(thumb_direction), 1e-8)

    gesture = UNKNOWN
    usable = bool(size > 1e-8 and np.isfinite(points).all() and
                  np.isfinite(screen).all() and (lengths[1:] > 1e-5).all())
    if usable:
        shape = fingers[1:]
        if pinch < (settings.pinch_off if pinched else settings.pinch_on):
            gesture = "Pinch"
        elif shape == ("extended",) * 4:
            gesture = "Open palm"
        elif shape == ("extended", "extended", "curled", "curled"):
            gesture = "Peace"
        elif shape == ("extended", "curled", "curled", "curled"):
            gesture = "Point"
        elif thumb_pose and shape.count("curled") >= 2 and max(extension[1:]) < .79:
            if thumb_vertical < -.04:
                gesture = "Thumbs up"
            elif thumb_vertical <= .32:
                gesture = "Thumb sideways"
        elif shape == ("curled",) * 4:
            gesture = "Fist"
    return Pose(gesture, pinch, angles, extension, fingers, palm, usable)

