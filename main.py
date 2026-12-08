"""Run CubeMotion with webcam input or mouse and keyboard."""
import argparse
import logging
from time import monotonic
from statistics import median
from pathlib import Path

import numpy as np
import pygame

from config import ROOT, Settings
from calibration import Calibration
from controls import PRESETS
from cube import Move
from dashboard import Dashboard
from diagnostics import GestureLog
from interaction import Controller, Drag, View, intersect
from rendering import Renderer
from session import Mode, Session
from vision import Vision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-camera", action="store_true", help="Start with keyboard and mouse only")
    parser.add_argument("--smoke-frames", type=int, default=0, help="Exit after rendering this many frames")
    parser.add_argument("--gesture-log", type=Path, help="Append local diagnostic JSONL to this path")
    args = parser.parse_args()
    try:
        settings = Settings.load()
    except (OSError, ValueError, TypeError):
        logging.exception("event=settings_load_failed")
        settings = Settings()

    pygame.display.init()
    pygame.font.init()
    try:
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 2)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 1)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.set_mode((1180, 720), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
        pygame.display.set_caption("CubeMotion")
        renderer = Renderer()
    except Exception:
        logging.exception("event=graphics_initialization_failed")
        print("CubeMotion could not create an OpenGL 2.1 window. Try a local Windows desktop session.")
        pygame.quit()
        return 1

    session, view, ui = Session(), View(), Dashboard()
    controller = Controller(settings)
    vision = None if args.no_camera else Vision(settings)
    clock = pygame.time.Clock()
    mouse_drag: Drag | None = None
    orbiting = False
    running = True
    last_snapshot = None
    dwell_target = None
    dwell_started = 0.0
    dwell_fired = False
    gesture_ms = 0.0
    frames = 0
    smoke_samples: list[float] = []
    smoke_max_hands = 0
    smoke_gestures: list[float] = []
    smoke_latency: list[float] = []
    gesture_log = None
    prior_log_state = None
    def toggle_log(path: Path | None = None) -> None:
        nonlocal gesture_log
        try:
            if gesture_log:
                gesture_log.close()
                gesture_log = None
                session.message = "Gesture logging stopped"
            else:
                supplied = path or ROOT / "diagnostics" / "gestures.jsonl"
                gesture_log = GestureLog(supplied)
                session.message = f"Logging locally to {supplied.name}"
        except OSError as exc:
            session.message = f"Gesture log unavailable: {exc}"
        ui.panels.logging = gesture_log is not None

    if args.gesture_log:
        toggle_log(args.gesture_log)

    def panel_action(name: str) -> None:
        if name in PRESETS:
            settings.apply_preset(name)
        elif name == "Mirror":
            settings.mirror = not settings.mirror
            controller.cancel()
        elif name == "Defaults":
            vars(settings).update(vars(Settings()))
            session.speed = 1.0
        elif name == "Sample":
            ui.panels.calibration.start(monotonic())
        elif name == "Restart":
            ui.panels.calibration = Calibration()
        elif name in ("Save", "Apply"):
            if name == "Apply":
                ui.panels.calibration.apply(settings)
            try:
                settings.save()
                ui.panel = None
            except OSError as exc:
                ui.panels.notice = f"Save failed: {exc}"
                session.message = ui.panels.notice
        elif name == "Close":
            ui.panel = None

    def action(name: str) -> None:
        nonlocal mouse_drag
        if name in ("Scramble", "Challenge") and not session.busy:
            controller.cancel()
            mouse_drag = None
            session.start_scramble(name == "Challenge")
        elif name == "Reset":
            controller.cancel()
            mouse_drag = None
            session.reset()
        elif name in ("Solve", "Hint") and not session.busy:
            controller.cancel()
            mouse_drag = None
            session.request(Mode.AUTO if name == "Solve" else Mode.LEARN)
        elif name in ("Undo", "Redo") and not (mouse_drag or controller.drag):
            session.navigate(-1 if name == "Undo" else 1)
        elif name == "Pause" and session.mode == Mode.AUTO:
            session.paused = not session.paused
            session.single_step = False
        elif name == "Step" and session.automatic:
            session.paused = session.single_step = True
        elif name in ("Calibration", "Settings", "Tutorial"):
            controller.cancel()
            mouse_drag = None
            ui.panel = None if ui.panel == name else name
            ui.panels.dragging = None

    keys = {pygame.K_SPACE: "Scramble", pygame.K_s: "Solve", pygame.K_BACKSPACE: "Reset",
            pygame.K_z: "Undo", pygame.K_y: "Redo", pygame.K_p: "Pause",
            pygame.K_PERIOD: "Step", pygame.K_h: "Hint", pygame.K_c: "Challenge",
            pygame.K_F1: "Tutorial", pygame.K_F2: "Calibration", pygame.K_F3: "Settings"}
    try:
        while running:
            delta = min(0.08, clock.tick(60) / 1000)
            now = monotonic()
            width, height = pygame.display.get_window_size()
            if width < 360 or height < 270:
                # The window remains responsive when minimized or shrunk.
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                continue
            ui.layout(width, height, view)
            if ui.panel in ("Settings", "Calibration"):
                ui.panels.layout(view, ui.panel)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key == pygame.K_ESCAPE:
                        if ui.panel:
                            ui.panel = None
                        else:
                            running = False
                    elif key == pygame.K_F4:
                        ui.panels.debug = not ui.panels.debug
                    elif key == pygame.K_F5:
                        toggle_log()
                    elif key == pygame.K_RETURN and ui.panel:
                        if ui.panel == "Settings":
                            panel_action("Save")
                        elif ui.panel == "Calibration":
                            panel_action("Apply" if ui.panels.calibration.complete else "Sample")
                        else:
                            panel_action("Close")
                    elif key in keys:
                        action(keys[key])
                    elif ui.panel == "Settings":
                        if pygame.K_1 <= key <= pygame.K_4:
                            panel_action(PRESETS[key - pygame.K_1])
                        elif key in (pygame.K_m, pygame.K_d):
                            panel_action("Mirror" if key == pygame.K_m else "Defaults")
                        else:
                            ui.panels.key(event, settings, session)
                    elif (event.unicode.upper() in ("U", "R", "F", "D", "L", "B", "M", "E", "K") and
                          not (controller.drag or mouse_drag or ui.panel)):
                        amount = 2 if event.mod & pygame.KMOD_CTRL else -1 if event.mod & pygame.KMOD_SHIFT else 1
                        session.manual(Move("S" if key == pygame.K_k else event.unicode.upper(), amount))
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        target = ui.panels.click(event.pos, settings, session) if ui.panel in (
                            "Settings", "Calibration") else None
                        if target:
                            panel_action(target)
                        elif ui.target(event.pos):
                            action(ui.target(event.pos))
                        elif not (session.busy or controller.drag or ui.panel) and event.pos[0] < view.width:
                            point = np.array(event.pos)
                            hit = intersect(*view.ray(point))
                            if hit:
                                mouse_drag = Drag(hit, point)
                    elif event.button == 3 and not (mouse_drag or controller.drag or ui.panel):
                        orbiting = True
                elif event.type == pygame.MOUSEMOTION:
                    if ui.panel == "Settings" and ui.panels.dragging is not None:
                        ui.panels.slide(ui.panels.dragging, event.pos[0], settings, session)
                    elif mouse_drag:
                        mouse_drag.update(view, np.array(event.pos), settings)
                    elif orbiting and not controller.drag:
                        view.orbit(np.array(event.rel))
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        ui.panels.dragging = None
                    if event.button == 1 and mouse_drag:
                        session.manual(mouse_drag.release(settings.snap_angle), mouse_drag.layer, mouse_drag.angle)
                        mouse_drag = None
                    elif event.button == 3:
                        orbiting = False
                elif event.type == pygame.MOUSEWHEEL and not (mouse_drag or controller.drag):
                    view.zoom(0.89 ** event.y)

            snapshot = vision.snapshot if vision else None
            new_sample = snapshot is not last_snapshot
            command = None
            if vision and (snapshot is not last_snapshot or snapshot is None or
                           now - snapshot.captured > settings.lost_grace):
                started = monotonic()
                previous_layer = controller.drag.layer if controller.drag else None
                fresh = snapshot is not None and now - snapshot.captured <= settings.lost_grace
                hands = snapshot.hands if fresh else []
                if args.smoke_frames and fresh and snapshot is not last_snapshot:
                    smoke_samples.append(snapshot.tracking_ms)
                    smoke_max_hands = max(smoke_max_hands, len(hands))
                aspect = snapshot.rgb.shape[1] / snapshot.rgb.shape[0] if fresh else 1.0
                command, move, angle = controller.update(
                    hands, aspect, now, view, session.busy or mouse_drag is not None or
                    ui.panel not in (None, "Settings"), orbit_only=ui.panel == "Settings")
                measured = (monotonic() - started) * 1000
                gesture_ms += .2 * (measured - gesture_ms)
                if args.smoke_frames and fresh and new_sample:
                    smoke_gestures.append(measured)
                    smoke_latency.append((monotonic() - snapshot.captured) * 1000)
                if ui.panel == "Calibration" and new_sample:
                    ui.panels.calibration.update(hands, controller.poses, now)
                if command:
                    action(command)
                if move or angle:
                    session.manual(move, previous_layer, angle)
                last_snapshot = snapshot
            if ui.panel == "Calibration" and (snapshot is None or now - snapshot.captured > settings.lost_grace):
                ui.panels.calibration.update([], {}, now)

            hovering_button = None
            if (controller.cursor is not None and controller.cursor_gesture == "Point" and
                    not controller.drag and not ui.panel):
                hovering_button = ui.target(controller.cursor)
            if hovering_button != dwell_target:
                dwell_target, dwell_started, dwell_fired = hovering_button, now, False
            dwell = min(1.0, (now - dwell_started) / settings.dwell) if dwell_target else 0.0
            if dwell_target and dwell >= 1 and not dwell_fired:
                action(dwell_target)
                dwell_fired = True

            session.advance(delta)
            drag = mouse_drag or controller.drag
            if not drag:
                view.distance += (view.goal - view.distance) * min(1, delta * 12)
            active = session.turn
            animation = (active.layer, active.angle) if active else (
                (drag.layer, drag.angle) if drag and drag.layer else None)
            if gesture_log:
                log_state = (controller.state, session.move_count, session.mode, animation,
                             view.yaw, view.pitch, view.distance)
                if new_sample or command or log_state != prior_log_state:
                    try:
                        gesture_log.record(snapshot, controller, session, view, animation, command)
                        prior_log_state = log_state
                    except OSError:
                        logging.exception("event=gesture_log_write_failed")
                        toggle_log()
            expected = session.expected
            highlight = animation[0] if animation else expected.layer if expected else None
            renderer.draw(session.cube, view, height, animation, highlight, controller.hover)
            status = vision.status if vision else "Camera disabled"
            renderer.overlay(ui.draw(width, height, view, session, controller, snapshot,
                                     status, clock.get_fps(), gesture_ms, dwell_target, dwell, settings, animation))
            pygame.display.flip()
            frames += 1
            if args.smoke_frames and frames >= args.smoke_frames:
                print(f"Rendered {frames} frames. Last measured render FPS: {clock.get_fps():.1f}")
                if vision:
                    print(f"Camera status: {vision.status}")
                    if snapshot and smoke_samples:
                        print(f"Camera delivery FPS: {snapshot.camera_fps:.1f}, "
                              f"median tracking: {median(smoke_samples):.1f} ms "
                              f"({len(smoke_samples)} samples), maximum hands: {smoke_max_hands}")
                        print(f"Median gesture update: {median(smoke_gestures):.3f} ms, "
                              f"capture to gesture: {median(smoke_latency):.1f} ms")
                running = False
    finally:
        if gesture_log:
            gesture_log.close()
        if vision:
            vision.close()
        session.pool.shutdown(wait=False, cancel_futures=True)
        pygame.quit()
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())

