"""Live mouse and keyboard settings, calibration and diagnostics panels."""
from time import monotonic

import numpy as np
import pygame

from calibration import Calibration, STEPS
from config import Settings

SLIDERS = (
    ("orbit_horizontal", "Horizontal orbit", 100, 650, 10),
    ("orbit_vertical", "Vertical orbit", 80, 500, 10),
    ("rotation", "Layer rotation", .3, 3, .05),
    ("pinch_on", "Pinch activation", .1, .6, .01),
    ("pinch_off", "Pinch release", .14, .76, .01),
    ("zoom_sensitivity", "Zoom sensitivity", .4, 4, .05),
    ("smoothing", "Smoothing (seconds)", .01, .15, .005),
    ("smoothing_boost", "Fast motion response", 0, 8, .25),
    ("orbit_deadzone", "Orbit dead zone", .002, .04, .002),
    ("zoom_deadzone", "Zoom dead zone", .002, .04, .002),
    ("drag_deadzone", "Layer dead zone (px at 720p)", 3, 22, 1),
    ("snap_angle", "Layer commit angle", 20, 75, 1),
    ("reach_x", "Horizontal reach", .22, .95, .01),
    ("reach_y", "Vertical reach", .22, .95, .01),
    ("camera", "Camera index", 0, 6, 1),
    ("speed", "Solver speed", .25, 4, .25),
)
PRESETS = ("Precision", "Balanced", "Fast", "Custom")
PANEL = (17, 25, 41)
ACCENT = (99, 239, 211)
MUTED = (165, 184, 207)
BORDER = (52, 74, 98)


class Panels:
    def __init__(self) -> None:
        self.calibration = Calibration()
        self.focus = 0
        self.dragging = None
        self.rows = {}
        self.buttons = {}
        self.debug = False
        self.notice = ""
        self.logging = False

    def layout(self, view, kind) -> pygame.Rect:
        rect = pygame.Rect(18, 112, max(100, view.width - 36), max(130, view.height - 216))
        self.rows.clear()
        self.buttons.clear()
        if kind == "Settings":
            cols = 2 if rect.width >= 470 else 1
            rows = max(1, (rect.height - 126) // 31)
            capacity = rows * cols
            first = self.focus // capacity * capacity
            width = (rect.width - 26) // cols
            for i in range(first, min(first + capacity, len(SLIDERS))):
                j = i - first
                self.rows[i] = pygame.Rect(rect.x + 12 + j % cols * width,
                                           rect.y + 64 + j // cols * 31, width - 10, 28)
            for i, label in enumerate(PRESETS):
                cell = max(20, (rect.width - 24) // len(PRESETS))
                self.buttons[label] = pygame.Rect(rect.x + 12 + cell * i, rect.y + 35, cell - 3, 23)
            names = ("Mirror", "Defaults", "Save")
        elif kind == "Calibration":
            names = ("Apply" if self.calibration.complete else "Sample", "Restart", "Close")
        else:
            names = ("Close",)
        for i, name in enumerate(names):
            cell = min(112, max(28, (rect.width - 24) // len(names)))
            self.buttons[name] = pygame.Rect(rect.x + 12 + i * cell, rect.bottom - 32, cell - 4, 24)
        return rect

    def set_value(self, index, value, settings, session) -> None:
        name, _, low, high, step = SLIDERS[index]
        value = float(np.clip(round((value - low) / step) * step + low, low, high))
        if name == "speed":
            session.speed = value
            return
        if name == "camera":
            value = int(value)
        elif name == "pinch_on":
            value = min(value, settings.pinch_off - .035)
        elif name == "pinch_off":
            value = max(value, settings.pinch_on + .035)
        setattr(settings, name, value)
        if name != "camera":
            settings.preset = "Custom"

    def slide(self, index, x, settings, session) -> None:
        row = self.rows.get(index)
        if row:
            _, _, low, high, _ = SLIDERS[index]
            self.set_value(index, low + (high - low) * np.clip((x - row.x) / row.width, 0, 1),
                           settings, session)

    def click(self, point, settings, session) -> str | None:
        for name, rect in self.buttons.items():
            if rect.collidepoint(point):
                return name
        for index, row in self.rows.items():
            if row.collidepoint(point):
                self.focus = self.dragging = index
                self.slide(index, point[0], settings, session)
                return "Slider"
        return None

    def key(self, event, settings, session) -> None:
        if event.key in (pygame.K_TAB, pygame.K_UP, pygame.K_DOWN):
            backward = event.key == pygame.K_UP or event.key == pygame.K_TAB and event.mod & pygame.KMOD_SHIFT
            self.focus = (self.focus + (-1 if backward else 1)) % len(SLIDERS)
        elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
            name, _, _, _, step = SLIDERS[self.focus]
            value = session.speed if name == "speed" else getattr(settings, name)
            self.set_value(self.focus, value + step * (1 if event.key == pygame.K_RIGHT else -1),
                           settings, session)

    def draw(self, ui, view, kind, settings, session, controller) -> None:
        rect = self.layout(view, kind)
        pygame.draw.rect(ui.surface, PANEL, rect, border_radius=8)
        pygame.draw.rect(ui.surface, BORDER, rect, width=1, border_radius=8)
        x, y, span = rect.x + 12, rect.y, rect.width - 24
        ui.text(kind, x, y + 6, 18, ACCENT)
        if kind == "Settings":
            for index, row in self.rows.items():
                name, title, low, high, _ = SLIDERS[index]
                value = session.speed if name == "speed" else getattr(settings, name)
                ui.text(f"{title}  {value:.3g}", row.x, row.y, 12,
                        ACCENT if index == self.focus else MUTED, row.width)
                track = pygame.Rect(row.x, row.bottom - 7, row.width, 4)
                pygame.draw.rect(ui.surface, BORDER, track, border_radius=2)
                pos = int(track.x + np.clip((value - low) / (high - low), 0, 1) * track.width)
                pygame.draw.circle(ui.surface, ACCENT, (pos, track.centery), 4)
            if rect.height >= 145:
                ui.text(self.notice or "Tab/arrows adjust. 1-4 presets. M mirror. D defaults. Enter saves.",
                        x, rect.bottom - 53, 12, MUTED, span)
        elif kind == "Calibration":
            cal = self.calibration
            title = "Calibration complete" if cal.complete else f"{cal.step + 1}/{len(STEPS)}  {STEPS[cal.step]}"
            ui.text(title, x, y + 37, 18, width=span)
            ui.text(cal.status, x, y + 64, 14, MUTED, span)
            if rect.height >= 205:
                ui.text("Detected  " + (", ".join(controller.labels.values()) or "No hand"),
                        x, y + 87, 14, ACCENT, span)
                guidance = ("Move through a comfortable range during the timed sample."
                            if cal.step >= 7 else "Hold the requested pose until the sample ends.")
                ui.text(guidance, x, y + 112, 14, MUTED, span)
                ui.text("Enter samples or applies. Escape closes.", x, y + 136, 12, MUTED, span)
        for name, button in self.buttons.items():
            active = name == settings.preset or name == "Mirror" and settings.mirror
            pygame.draw.rect(ui.surface, (34, 65, 76) if active else PANEL, button, border_radius=4)
            pygame.draw.rect(ui.surface, BORDER, button, width=1, border_radius=4)
            ui.text(name, button.x + 5, button.y + 3, 12, ACCENT if active else MUTED, button.width - 8)

    def diagnostic(self, ui, view, controller, snapshot, animation) -> None:
        x, y = 18, 110
        w = min(560, view.width - 36)
        n = len(controller.poses)
        rect = pygame.Rect(x, y, w, min(view.height - y - 100, 78 + 112 * n))
        if rect.height <= 20:
            return
        pygame.draw.rect(ui.surface, PANEL, rect, border_radius=6)
        prior_clip = ui.surface.get_clip()
        ui.surface.set_clip(rect)
        x += 9
        rows = ["Diagnostics  F4 to hide  F5 to toggle local logging"]
        delay = f"{(monotonic() - snapshot.captured) * 1000:.1f} ms" if snapshot else "--"
        active = animation[0] if animation else None
        axis = "XYZ"[active[0]] + f"/{active[1]:+}" if active else "--"
        angle = animation[1] if animation else 0
        rows.append(f"{controller.state} | axis {axis} | angle {angle:.1f} | capture-to-draw {delay}")
        s = controller.settings
        rows.append(f"Pinch on/off {s.pinch_on:.2f}/{s.pinch_off:.2f} | logging {'on' if self.logging else 'off'}")
        for hand in snapshot.hands if snapshot else ():
            pose = controller.poses.get(hand.identity)
            if pose is None:
                continue
            latch = controller.filters[hand.identity]
            rows.append(f"{hand.side} {hand.score:.0%} handedness | {pose.gesture} -> {latch.stable} | gesture score N/A")
            age = monotonic() - latch.stable_since if latch.stable_since else 0
            rows.append(f"Pinch {pose.pinch:.2f} | active for {age:.2f}s")
            raw = hand.raw_points[9] if hand.raw_points is not None else hand.points[9]
            rows.append(f"Palm raw ({raw[0]:.3f}, {raw[1]:.3f}) / smoothed ({hand.points[9, 0]:.3f}, {hand.points[9, 1]:.3f})")
            for title, angles, status in zip(("Thumb", "Index", "Middle", "Ring", "Little"),
                                              pose.angles, pose.fingers):
                rows.append(f"{title}: " + "/".join(f"{a:.0f}" for a in angles) + f" deg   {status}")
        for i, line in enumerate(rows):
            ui.text(line, x, y + 6 + i * 14, 12, ACCENT if i == 0 else MUTED, w - 18)
        ui.surface.set_clip(prior_clip)

