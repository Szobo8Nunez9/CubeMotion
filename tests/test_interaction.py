"""Synthetic hand landmarks and input tests without a webcam or window."""
import numpy as np
import pytest

from config import Settings
from cube import Cube, Move
from interaction import Controller, Debounce, Drag, State, View, classify, intersect
from session import Session
from vision import Hand, Identities


def hand(gesture: str, multiplier: float = 1.0, identity: int = 1, side: str = "Right") -> Hand:
    p = np.zeros((21, 3))
    for finger, x in enumerate((-0.14, -0.08, 0, 0.07, 0.14)):
        first = 1 + 4 * finger
        p[first:first + 4] = [(x, -0.16 - 0.045 * i, 0) for i in range(4)]
        if finger > 0 and gesture in ("Fist", "Peace") and (gesture == "Fist" or finger >= 3):
            p[first + 2] = (x + 0.04, -0.20, 0)
            p[first + 3] = (x + 0.04, -0.16, 0)
    if gesture == "Pinch":
        p[4] = p[8] + (0.01, 0, 0)
    else:
        p[4, 0] -= 0.1
    points = multiplier * (p - p[8]) + (0.5, 0.5, 0)
    return Hand(identity, side, 0.99, points, np.empty((0, 3)), np.zeros(2))


def test_pinch_normalized_and_debounce():
    settings = Settings()
    assert classify(hand("Pinch"), 1, settings, False) == "Pinch"
    assert classify(hand("Pinch", 0.4), 1, settings, False) == "Pinch"
    latch = Debounce()
    assert latch.update("Pinch", 10, .06) == "Unknown"
    assert latch.update("Unknown", 10.02, .06) == "Unknown"
    assert latch.update("Pinch", 10.04, .06) == "Unknown"
    assert latch.update("Pinch", 10.12, .06) == "Pinch"


def test_hysteresis():
    settings = Settings()
    sample = hand("Pinch")
    size = np.linalg.norm(sample.points[9] - sample.points[0])
    sample.points[4] = sample.points[8] + (size * 0.33, 0, 0)
    assert classify(sample, 1, settings, True) == "Pinch"
    assert classify(sample, 1, settings, False) != "Pinch"


def test_dwell_is_one_shot_and_cooldown_applies():
    settings = Settings(debounce=0, dwell=.25, cooldown=1)
    controller, view = Controller(settings), View()
    def update(gesture, now):
        return controller.update([hand(gesture)], 1, now, view, False)[0]

    assert update("Peace", 1) is None
    assert update("Peace", 1.3) == "Scramble"
    assert update("Peace", 1.6) is None
    update("Open", 1.7)
    update("Peace", 1.8)
    assert update("Peace", 2.1) is None
    assert update("Peace", 2.4) == "Scramble"
    assert update("Peace", 3.5) is None


def test_identity_crossing_and_grace():
    tracks = Identities(Settings())
    left, right = hand("Open", side="Left"), hand("Open")
    left.points[:, 0] -= .25
    right.points[:, 0] += .15
    one, two = tracks.update([left, right], 1)
    assert one.identity != two.identity
    left2, right2 = hand("Open", side="Left"), hand("Open")
    left2.points[:, 0] -= .25
    right2.points[:, 0] += .15
    observed = tracks.update([right2, left2], 1.1)
    assert [h.identity for h in observed] == [two.identity, one.identity]
    assert tracks.update([], 1.2) == []
    assert len(tracks.tracks) == 2


def test_ray_turn_axis_sign_and_snap():
    view = View()
    view.pitch = view.yaw = 0
    view.update()
    point = view.project(np.array((.85, .92, 1.47)))
    hit = intersect(*view.ray(point))
    assert hit.cell == (1, 1, 1)
    assert intersect(*view.ray(np.array((-100, -100)))) is None
    drag = Drag(hit, point)
    drag.update(view, point + (12, 0), Settings())
    assert drag.layer == (1, 1)
    assert drag.release(43) is None
    drag.update(view, point + (250, 0), Settings())
    assert drag.release(43) == Move("U", -1)
    drag.update(view, point - (250, 0), Settings())
    assert drag.release(43) == Move("U")


def test_tracking_loss_cancels_and_release_only_submits_once():
    settings = Settings(debounce=0)
    controller, view = Controller(settings), View()
    assert controller.update([hand("Pinch")], 1, 1, view, False)[1] is None
    assert controller.state == State.GRABBING
    drag = controller.drag
    drag.layer, drag.angle = (1, 1), 72
    assert controller.update([], 1, 1.1, view, False)[1] is None
    assert controller.drag is drag
    assert controller.update([hand("Open")], 1, 1.15, view, False)[1] == Move("U", -1)
    assert controller.update([hand("Open")], 1, 1.16, view, False)[1] is None
    controller.update([hand("Pinch")], 1, 2, view, False)
    assert controller.drag is not None
    controller.drag.layer, controller.drag.angle = (1, 1), 72
    assert controller.update([], 1, 2.3, view, False)[1:] == (None, 72)
    assert controller.drag is None


def test_orbit_leaves_cube_unchanged_and_turn_commits_once():
    view, cube = View(), Cube()
    before = cube.facelets()
    view.orbit(np.array((130, 57)))
    assert cube.facelets() == before
    session = Session()
    try:
        session.manual(Move("R"))
        session.manual(Move("U"))
        assert session.cube.solved
        session.advance(1)
        session.advance(1)
        assert session.history.index == 1
        session.navigate(-1)
        session.advance(1)
        assert session.cube.solved
        session.navigate(1)
        session.advance(1)
        assert session.history.index == 1
        assert not session.cube.solved
    finally:
        session.pool.shutdown()


def test_automatic_pause_and_single_step():
    from session import Mode

    session = Session()
    try:
        for move in (Move("R"), Move("U")):
            session.manual(move)
            session.advance(1)
        session.mode = Mode.AUTO
        session.solution = [Move("U", -1), Move("R", -1)]
        session.paused = True
        session.advance(1)
        assert session.turn is None
        session.single_step = True
        session.advance(1)
        session.advance(1)
        assert session.progress == 1 and session.paused
        session.advance(1)
        assert session.turn is None
        session.paused = False
        session.advance(1)
        session.advance(1)
        assert session.cube.solved
    finally:
        session.pool.shutdown()


def test_spatial_pinch_reaches_single_logical_commit():
    view = View()
    view.pitch = view.yaw = 0
    view.update()
    settings = Settings(debounce=0)
    controller, session = Controller(settings), Session()
    try:
        start = view.project(np.array((.82, .92, 1.47)))
        margins = np.array((settings.horizontal_margin, settings.vertical_margin))

        def sample(gesture, point):
            observed = hand(gesture)
            normalized = margins + point / (view.width, view.height) * (1 - 2 * margins)
            observed.points[:, :2] += normalized - observed.points[8, :2]
            return observed

        end = start + (160, 0)
        controller.update([sample("Pinch", start)], 1, 1, view, False)
        controller.update([sample("Pinch", end)], 1, 1.1, view, False)
        assert controller.drag.layer == (1, 1)
        _, move, angle = controller.update([sample("Open", end)], 1, 1.2, view, False)
        assert move == Move("U", -1)
        session.manual(move, move.layer, angle)
        session.advance(0.12)
        assert session.cube.solved
        session.advance(0.12)
        assert not session.cube.solved
        assert session.history.moves == [move]
        assert controller.update([sample("Open", end)], 1, 1.3, view, False)[1] is None
    finally:
        session.pool.shutdown()


def test_verified_solver_worker_through_session():
    from session import Mode

    session = Session()
    try:
        for move in (Move("F"), Move("U"), Move("R", -1)):
            session.manual(move)
            session.advance(1)
        session.request(Mode.AUTO)
        verified = session.future.result(timeout=60)
        assert verified and not session.cube.solved
        session.advance(1)
        for _ in range(2 * len(verified)):
            session.advance(1)
        assert session.cube.solved and session.progress == len(verified)
        assert session.history.moves[-len(verified):] == verified
    finally:
        session.pool.shutdown()

