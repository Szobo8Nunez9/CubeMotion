"""Pose invariance and controller safety regressions."""
import json

import numpy as np
import pytest

from calibration import Calibration, STEPS
from config import Settings
from diagnostics import GestureLog
from gestures import evaluate
from interaction import Controller, State, View, rotation
from session import Session
from vision import Hand, Identities


def sample(label="Open palm", side="Right", offset=(0, 0, 0), matrix=None,
           scale=1., identity=1, score=.98, use_world=True):
    p = np.zeros((21, 3))
    thumb = [(-.07, -.07, 0), (-.12, -.11, 0), (-.17, -.145, 0), (-.215, -.17, 0)]
    if label == "Fist":
        thumb = [(-.07, -.07, 0), (-.12, -.12, .01), (-.10, -.17, .05), (-.05, -.18, .06)]
    if label == "Thumbs up":
        thumb = [(-.07, -.07, 0), (-.13, -.075, 0), (-.21, -.075, 0), (-.28, -.075, 0)]
    p[1:5] = thumb
    extended = {"Open palm": 4, "Peace": 2, "Point": 1, "Pinch": 4}.get(label, 0)
    for i, x in enumerate((-.095, -.025, .045, .11)):
        mcp = np.array((x, -.20 + .012 * i, 0))
        bones = np.array(((x * .13, -.064, 0), (x * .09, -.047, 0), (x * .07, -.032, .004)))
        if i >= extended:
            bones = np.array(((0, -.048, .026), (0, -.002, .045), (0, .03, .002)))
        p[5 + i * 4:9 + i * 4] = np.vstack((mcp, mcp + bones.cumsum(axis=0)))
    if label == "Pinch":
        p[4] = p[8] + (.013, 0, 0)
    if side == "Left":
        p[:, 0] *= -1
    if label == "Thumbs up":
        p = p @ rotation(2, 90 if side == "Right" else -90).T
    if matrix is not None:
        p = p @ matrix.T
    p = p * scale + offset + (.5, .5, 0)
    return Hand(identity, side, score, p, p.copy() if use_world else np.empty((0, 3)), np.zeros(2))


@pytest.mark.parametrize("gesture", ["Open palm", "Fist", "Peace", "Point", "Pinch"])
@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("angle", [0, 48, 112, 178])
def test_wrist_relative_pose_is_invariant(gesture, side, angle):
    matrix = rotation(2, angle) @ rotation(0, angle * .38)
    hand = sample(gesture, side, (.09, -.08, .12), matrix, .68, score=.44)
    evidence = evaluate(hand, 1, Settings(), False)
    assert evidence.gesture == gesture
    assert evidence.angles.shape == (5, 3)
    assert evaluate(sample(gesture, side, matrix=matrix, use_world=False), 1, Settings(), False).gesture == gesture


@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("angle", [0, -52, 52, 85])
def test_thumb_tolerates_tilt_without_accepting_downward_sign(side, angle):
    tilted = sample("Thumbs up", side, matrix=rotation(2, angle) @ rotation(0, 28), scale=.62)
    assert evaluate(tilted, 1, Settings(), False).gesture == "Thumbs up"
    downward = sample("Thumbs up", side, matrix=rotation(2, angle + 180))
    if abs(angle) <= 52:
        assert evaluate(downward, 1, Settings(), False).gesture == "Unknown"


def test_one_extended_finger_never_locks_as_a_fist():
    controller, view = Controller(Settings()), View()
    for now in (1., 1.10, 1.25, 1.40):
        controller.update([sample("Point")], 1, now, view, False)
        assert controller.state != State.LOCKED


def test_fist_spike_and_command_interruption_do_not_activate():
    controller, view = Controller(Settings(debounce=.04, dwell=.3)), View()
    def update(name, time):
        return controller.update([sample(name)], 1, time, view, False)[0]

    update("Open palm", 1)
    update("Open palm", 1.05)
    update("Fist", 1.08)
    assert controller.state != State.LOCKED
    update("Open palm", 1.16)
    update("Fist", 1.19)
    update("Fist", 1.31)
    assert controller.state == State.LOCKED
    assert update("Peace", 2) is None
    assert update("Peace", 2.05) is None
    assert update("Open palm", 2.28) is None
    assert update("Peace", 2.40) is None
    assert update("Peace", 2.64) is None
    assert update("Peace", 2.75) == "Scramble"
    assert update("Peace", 3.2) is None


def test_thumb_only_solves_when_tip_is_pointing_upward():
    controller, view = Controller(Settings(debounce=0, dwell=.25)), View()
    sideways = sample("Thumbs up", matrix=rotation(2, 90))
    assert controller.update([sideways], 1, 1, view, False)[0] is None
    assert controller.update([sideways], 1, 1.5, view, False)[0] is None
    assert controller.update([sample("Thumbs up")], 1, 1.6, view, False)[0] is None
    assert controller.update([sample("Thumbs up")], 1, 1.9, view, False)[0] == "Solve"


def test_orbit_deadzone_gain_and_two_hand_transition():
    def track(gain):
        view = View()
        ctrl = Controller(Settings(debounce=0, orbit_horizontal=gain))
        initial = view.yaw
        ctrl.update([sample()], 1, 1, view, False)
        ctrl.update([sample(offset=(.002, 0, 0))], 1, 1.1, view, False)
        assert view.yaw == initial
        ctrl.update([sample(offset=(.05, 0, 0))], 1, 1.2, view, False)
        moved = view.yaw
        ctrl.update([sample(offset=(.05, 0, 0))], 1, 1.3, view, False)
        assert moved == view.yaw
        left = sample(side="Left", identity=2, offset=(-.1, 0, 0))
        ctrl.update([sample(offset=(.05, 0, 0)), left], 1, 1.4, view, False)
        assert moved == view.yaw and view.goal == 8.3
        ctrl.update([sample(offset=(.1, 0, 0)), left], 1, 1.5, view, False)
        assert view.goal < 8.3
        ctrl.update([sample(offset=(.15, 0, 0))], 1, 1.6, view, False)
        assert moved == view.yaw
        return (moved - initial) % 360

    assert track(300) == pytest.approx(2 * track(150))


def test_adaptive_filter_moves_faster_for_large_motion():
    def response(dx):
        tracking = Identities(Settings())
        old = tracking.update([sample(offset=(0, 0, 0))], 1)[0]
        new = tracking.update([sample(offset=(dx, 0, 0))], 1.033)[0]
        assert old.identity == new.identity
        return (new.points[9, 0] - old.points[9, 0]) / dx
    assert response(.08) > response(.003)


def test_calibration_persists_reach_and_keeps_pinch_hysteresis(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "ROOT", tmp_path)
    settings = Settings()
    cal = Calibration(step=len(STEPS))
    for i, label in enumerate(("Open palm", "Open palm", "Fist", "Pinch", "Point", "Peace", "Thumbs up")):
        hand = sample(label)
        pose = evaluate(hand, 1, settings, False)
        cal.results[i] = [(pose.pinch, pose.extension, hand.points[9, :2])] * 10
    for i in (7, 8):
        cal.results[i] = [(0., np.ones(5), np.array((value, value))) for value in np.linspace(.24, .66, 15)]
    cal.apply(settings)
    settings.save()
    loaded = Settings.load()
    assert loaded.pinch_off > loaded.pinch_on and loaded.reach_x < .65 and loaded.reach_y < .65
    assert loaded.preset == "Custom"


def test_diagnostic_export_contains_landmarks_and_cube_state(tmp_path):
    from vision import Snapshot
    tracker, session, view = Controller(Settings(debounce=0)), Session(), View()
    hand = sample()
    tracker.update([hand], 1, 1, view, False)
    snap = Snapshot(np.zeros((2, 2, 3), dtype=np.uint8), [hand], 1, 30, 30)
    path = tmp_path / "gestures.jsonl"
    log = GestureLog(path)
    try:
        log.record(snap, tracker, session, view, ((0, 1), 20), None)
    finally:
        log.close()
        session.pool.shutdown()
    data = json.loads(path.read_text())
    assert data["hands"][0]["raw"] == "Open palm"
    assert len(data["hands"][0]["raw_landmarks"]) == 21
    assert len(data["facelets"]) == 54 and data["layer"] == [0, 1] and data["angle"] == 20



def test_live_settings_sliders_and_overlay_draw():
    import pygame

    from dashboard import Dashboard

    pygame.font.init()
    settings, ui, view, session = Settings(), Dashboard(), View(), Session()
    tracker = Controller(settings)
    try:
        ui.layout(1180, 720, view)
        ui.panel = "Settings"
        ui.draw(1180, 720, view, session, tracker, None, "Camera disabled", 60, 0, None, 0, settings)
        row = ui.panels.rows[0]
        assert ui.panels.click((row.right - 2, row.centery), settings, session) == "Slider"
        assert settings.orbit_horizontal > 500 and settings.preset == "Custom"
        settings.apply_preset("Precision")
        assert settings.orbit_horizontal == 220
        ui.panel = "Calibration"
        ui.draw(1180, 720, view, session, tracker, None, "Camera disabled", 60, 0, None, 0, settings)
        assert "Sample" in ui.panels.buttons
        ui.panel = None
        ui.panels.debug = True
        ui.draw(1180, 720, view, session, tracker, None, "Camera disabled", 60, 0, None, 0, settings)
    finally:
        session.pool.shutdown()
        pygame.font.quit()
