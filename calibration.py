"""Timed pose samples and conservative, personalized thresholds."""
from dataclasses import dataclass, field

import numpy as np

from config import Settings

STEPS = ("Left open palm", "Right open palm", "Closed fist", "Pinch",
         "Pointing", "Peace sign", "Thumbs up", "Horizontal reach", "Vertical reach")


@dataclass
class Calibration:
    step: int = 0
    armed: float | None = None
    samples: list = field(default_factory=list)
    results: dict = field(default_factory=dict)
    status: str = "Start each sample, then show the requested pose."

    @property
    def complete(self) -> bool:
        return self.step == len(STEPS)

    def start(self, now: float) -> None:
        if not self.complete and self.armed is None:
            self.armed = now
            self.samples.clear()
            self.status = "Get ready"

    def update(self, hands, poses, now: float) -> None:
        if self.armed is None:
            return
        elapsed = now - self.armed
        if elapsed < 1.4:
            self.status = f"Get ready  {1.4 - elapsed:.1f}s"
            return
        duration = 3.0 if self.step >= 7 else 1.15
        self.status = f"Sampling  {max(0, duration + 1.4 - elapsed):.1f}s"
        preferred = "Left" if self.step == 0 else "Right"
        sample = next((h for h in hands if h.side == preferred), None)
        if sample is None and self.step >= 2 and hands:
            sample = hands[0]
        if sample is not None and sample.identity in poses and poses[sample.identity].usable:
            pose = poses[sample.identity]
            self.samples.append((pose.pinch, pose.extension.copy(), sample.points[9, :2].copy()))
        if elapsed < duration + 1.4:
            return
        self.armed = None
        if len(self.samples) < 5:
            self.status = "Too few hand samples. Try this step again."
            return
        self.results[self.step] = list(self.samples)
        self.step += 1
        self.status = "Apply calibration to save." if self.complete else "Sample saved. Start the next step."

    def apply(self, settings: Settings) -> None:
        if not self.complete:
            return
        open_fingers = np.concatenate([item[1][1:] for slot in (0, 1) for item in self.results[slot]])
        curled_fingers = np.concatenate([item[1][1:] for item in self.results[2]])
        open_low, curl_high = np.quantile(open_fingers, .15), np.quantile(curled_fingers, .85)
        if open_low - curl_high > .12:
            settings.extend_score = float(np.clip(open_low - .08, .65, .84))
            settings.curl_score = float(np.clip(curl_high + .06, .42, settings.extend_score - .09))
        closed = np.quantile([row[0] for row in self.results[3]], .8)
        separated = np.quantile([row[0] for slot in (0, 1) for row in self.results[slot]], .2)
        if separated - closed > .16:
            settings.pinch_on = float(np.clip(closed + .07, .13, .48))
            settings.pinch_off = float(np.clip(settings.pinch_on + .10, .23, .62))
        for i, key in enumerate(("reach_x", "reach_y")):
            p = [row[2][i] for row in self.results[7 + i]]
            low, high = np.quantile(p, (.05, .95))
            if high - low > .12:
                setattr(settings, key, float(np.clip(high - low, .22, .95)))
        settings.preset = "Custom"

