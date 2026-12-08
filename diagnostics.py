"""Opt-in local JSONL export. No camera images are written."""
import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic


class GestureLog:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        self.previous_state: str | None = None

    def close(self) -> None:
        self.file.close()

    def record(self, snapshot, controller, session, view, animation, command) -> None:
        now = monotonic()
        hands = []
        for hand in snapshot.hands if snapshot else ():
            pose = controller.poses.get(hand.identity)
            if pose is None or not pose.usable:
                continue
            latch = controller.filters[hand.identity]
            hands.append({
                "id": hand.identity, "side": hand.side, "handedness_score": hand.score,
                "raw": pose.gesture, "stable": latch.stable, "activated": latch.stable_since,
                "pinch": pose.pinch, "angles_deg": pose.angles.tolist(), "fingers": pose.fingers,
                "raw_landmarks": (hand.raw_points if hand.raw_points is not None else hand.points).tolist(),
                "smoothed_landmarks": hand.points.tolist(), "world_landmarks": hand.world.tolist(),
            })
        state = str(controller.state)
        transition = [self.previous_state, state] if state != self.previous_state else None
        self.previous_state = state
        data = {
            "utc": datetime.now(timezone.utc).isoformat(), "time": now, "hands": hands,
            "capture_time": snapshot.captured if snapshot else None,
            "capture_to_draw_ms": (now - snapshot.captured) * 1000 if snapshot else None,
            "state": state, "transition": transition, "command": command, "mode": str(session.mode),
            "pinch_thresholds": [controller.settings.pinch_on, controller.settings.pinch_off],
            "layer": animation[0] if animation else None, "angle": animation[1] if animation else 0,
            "view": [view.yaw, view.pitch, view.distance], "facelets": session.cube.facelets(),
            "moves": session.move_count,
        }
        self.file.write(json.dumps(data, separators=(",", ":")) + "\n")

