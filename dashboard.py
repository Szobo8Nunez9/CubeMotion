"""Pygame dashboard composed over the OpenGL scene."""
from time import monotonic

import numpy as np
import pygame

from config import Settings
from controls import Panels
from interaction import Controller, View
from session import Mode, Session
from vision import CONNECTIONS, Snapshot

INK = (231, 240, 250)
MUTED = (165, 184, 207)
ACCENT = (99, 239, 211)
PANEL = (17, 25, 41)
BORDER = (52, 74, 98)

CONTROLS = ("Scramble", "Solve", "Reset", "Undo", "Redo", "Pause", "Step",
            "Hint", "Challenge", "Calibration", "Settings", "Tutorial")


class Dashboard:
    def __init__(self) -> None:
        self.fonts = {size: pygame.font.SysFont("segoeui", size, bold=size >= 24)
                      for size in (12, 14, 16, 18, 24, 32)}
        self.buttons: dict[str, pygame.Rect] = {}
        self.panel: str | None = None
        self.surface: pygame.Surface | None = None
        self.video = None
        self.last_frame = None
        self.panels = Panels()

    def layout(self, width: int, height: int, view: View) -> None:
        view.width = width - min(330, max(246, width // 3))
        view.height = height
        self.buttons.clear()
        cell = (view.width - 36) // 6
        for index, name in enumerate(CONTROLS):
            self.buttons[name] = pygame.Rect(18 + cell * (index % 6),
                                              height - 94 + 36 * (index // 6), cell - 5, 29)

    def target(self, point) -> str | None:
        return next((name for name, rect in self.buttons.items() if rect.collidepoint(*point)), None)

    def text(self, text: str, x: int, y: int, size: int = 16, color=INK,
             width: int | None = None) -> None:
        font = self.fonts[size]
        if width is not None and font.size(text)[0] > width:
            while text and font.size(text + "...")[0] > width:
                text = text[:-1]
            text += "..."
        self.surface.blit(font.render(text, True, color), (x, y))

    def camera(self, snap: Snapshot | None, c: Controller, rect: pygame.Rect, status: str) -> None:
        pygame.draw.rect(self.surface, (7, 12, 22), rect, border_radius=8)
        if snap is None or monotonic() - snap.captured > 0.65:
            self.text(status, rect.x + 10, rect.centery - 10, 14, MUTED, rect.width - 20)
            return
        rgb = snap.rgb
        scale = min(rect.width / rgb.shape[1], rect.height / rgb.shape[0])
        size = (int(rgb.shape[1] * scale), int(rgb.shape[0] * scale))
        if self.last_frame is not snap or self.video.get_size() != size:
            frame = pygame.image.frombuffer(rgb, (rgb.shape[1], rgb.shape[0]), "RGB")
            self.video = pygame.transform.smoothscale(frame, size)
            self.last_frame = snap
        x, y = rect.centerx - size[0] // 2, rect.centery - size[1] // 2
        self.surface.blit(self.video, (x, y))
        prior_clip = self.surface.get_clip()
        self.surface.set_clip(rect)
        for hand in snap.hands:
            points = hand.points[:, :2] * size + (x, y)
            color = ACCENT if hand.side == "Right" else (255, 186, 104)
            for a, b in CONNECTIONS:
                pygame.draw.line(self.surface, color, points[a], points[b], 2)
            for point in points:
                pygame.draw.circle(self.surface, INK, point, 2)
        self.surface.set_clip(prior_clip)

    def draw(self, width: int, height: int, view: View, session: Session, controller: Controller,
             snap: Snapshot | None, status: str, fps: float, gesture_ms: float,
             target: str | None, dwell: float, settings: Settings, animation=None) -> pygame.Surface:
        if self.surface is None or self.surface.get_size() != (width, height):
            self.surface = pygame.Surface((width, height), pygame.SRCALPHA)
        self.surface.fill((0, 0, 0, 0))
        left = view.width
        pygame.draw.rect(self.surface, PANEL, (left, 0, width - left, height))
        pygame.draw.line(self.surface, BORDER, (left, 0), (left, height))
        self.text("CubeMotion", 20, 16, 32)
        self.text(session.mode, 22, 58, 16, ACCENT)
        self.text(session.message, 22, 86, 16, MUTED, left - 44)
        x, span = left + 15, width - left - 30
        self.text("HAND TRACKING", x, 19, 16, ACCENT)
        video_height = min(190, int(height * 0.29))
        self.camera(snap, controller, pygame.Rect(x, 48, span, video_height), status)
        y = 54 + video_height
        for side in ("Left", "Right"):
            hand = next((h for h in snap.hands if h.side == side), None) if snap and monotonic() - snap.captured < .65 else None
            label = controller.labels.get(hand.identity, "Unknown") if hand else "Out of view"
            self.text(f"{side}   {label}", x, y, 14)
            y += 21
        if session.queue or session.scrambling:
            state = "Scrambling"
        elif session.future or session.automatic:
            state = "Paused" if session.paused else "Solving"
        else:
            state = str(controller.state)
        y += 7
        self.text("SESSION", x, y, 16, ACCENT)
        y += 23
        self.text(f"{state}  /  {'Solved' if session.cube.solved else 'Mixed'}", x, y, 16)
        y += 23
        moves, elapsed = session.move_count, session.seconds
        self.text(f"{moves} moves    {elapsed:06.2f} s", x, y, 18)
        y += 25
        if session.mode == Mode.CHALLENGE:
            best = session.best.get("seconds")
            pb = f"{best:.2f}s" if best is not None else "--"
            self.text(f"{moves / max(elapsed, .01):.2f} moves/s    Best {pb}", x, y, 14)
            y += 20
        age = monotonic() - snap.captured if snap else float("inf")
        camera_fps = snap.camera_fps if age < .65 else 0
        delay = age * 1000 if age < .65 else 0
        tracking = snap.tracking_ms if age < .65 else 0
        self.text(f"{fps:.0f} render FPS   {camera_fps:.0f} camera FPS", x, y, 14, MUTED)
        self.text(f"{tracking:.0f} ms track   {gesture_ms:.1f} ms gesture", x, y + 19, 14, MUTED)
        self.text(f"{delay:.0f} ms capture to draw (est.)", x, y + 38, 14, MUTED)
        y += 66
        remaining = len(session.solution) - session.progress
        self.text(f"SOLUTION  {session.progress}/{len(session.solution)}", x, y, 16, ACCENT)
        self.text(f"{remaining} remaining   {session.speed:.2g}x speed", x, y + 21, 14, MUTED)
        y += 48
        start = max(0, session.progress - 4)
        cols = max(4, span // 39)
        for i, move in enumerate(session.solution[start:start + cols * 3]):
            index = start + i
            xx, yy = x + (i % cols) * 39, y + (i // cols) * 27
            if yy + 23 > height:
                break
            active = index == session.progress
            if active:
                pygame.draw.rect(self.surface, (38, 76, 80), (xx, yy, 34, 23), border_radius=4)
            self.text(str(move), xx + 5, yy + 2, 14,
                      ACCENT if active else MUTED if index < session.progress else INK)
        if height - y >= 126:
            recent = session.history.moves[max(0, session.history.index - 8):session.history.index]
            self.text("RECENT MOVES", x, height - 60, 14, ACCENT)
            self.text("  ".join(map(str, recent)) or "No moves yet",
                      x, height - 38, 14, MUTED, span)
        for name, rect in self.buttons.items():
            pygame.draw.rect(self.surface, (34, 65, 76) if name == target else PANEL,
                             rect, border_radius=5)
            pygame.draw.rect(self.surface, BORDER, rect, width=1, border_radius=5)
            shown = "Resume" if name == "Pause" and session.paused else name
            self.text(shown, rect.x + 5, rect.y + 6, 12, width=rect.width - 9)
            if name == target and dwell:
                pygame.draw.line(self.surface, ACCENT, (rect.x + 4, rect.bottom - 3),
                                 (rect.x + 4 + int((rect.width - 8) * dwell), rect.bottom - 3), 2)

        if self.panel in ("Calibration", "Settings"):
            self.panels.draw(self, view, self.panel, settings, session, controller)
        elif self.panel:
            self.dialog(view)
        elif self.panels.debug:
            self.panels.diagnostic(self, view, controller, snap, animation)
        if controller.cursor is not None:
            px, py = (int(v) for v in controller.cursor)
            if 0 <= px < left and 0 <= py < height:
                pygame.draw.circle(self.surface, ACCENT, (px, py), 9, 2)
                pygame.draw.circle(self.surface, INK, (px, py), 2)
        return self.surface

    def dialog(self, view: View) -> None:
        rect = pygame.Rect(18, 116, view.width - 36, 208)
        pygame.draw.rect(self.surface, PANEL, rect, border_radius=8)
        pygame.draw.rect(self.surface, BORDER, rect, width=1, border_radius=8)
        self.text(self.panel, 33, 128, 24, ACCENT)
        lines = ["Point to highlight a cubie. Pinch to grab it.",
                 "Drag along a row or column. Release past the snap point.",
                 "Open palm to orbit. Open both hands and spread to zoom.",
                 "Left pinch anchors while the right hand turns. Fist locks.",
                 "Hold peace to scramble or thumbs-up to solve.",
                 "F4 shows diagnostics. F5 toggles local landmark logging."]
        for i, line in enumerate(lines):
            self.text(line, 33, 169 + 23 * i, 14, width=rect.width - 30)

