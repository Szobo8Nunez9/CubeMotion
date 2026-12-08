"""Application modes and transactional turn animation."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
import json
import logging
from time import monotonic

from config import ROOT
from cube import Cube, History, Move, scramble, solve


class Mode(StrEnum):
    FREE = "Free Play"
    AUTO = "Automatic Solver"
    LEARN = "Learning Mode"
    CHALLENGE = "Challenge Mode"


@dataclass
class Turn:
    move: Move | None
    layer: tuple[int, int]
    source: str
    start: float
    end: float
    duration: float
    elapsed: float = 0

    @property
    def angle(self) -> float:
        t = min(1.0, self.elapsed / self.duration)
        return self.start + (self.end - self.start) * t * t * (3 - 2 * t)


class Session:
    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.best_path = ROOT / "personal_best.json"
        try:
            self.best = json.loads(self.best_path.read_text())
            if not isinstance(self.best, dict):
                self.best = {}
        except (OSError, ValueError):
            self.best = {}
        self.future: Future | None = None
        self.speed = 1.0
        self.reset()

    def reset(self) -> None:
        if self.future:
            self.future.cancel()
        self.future = None
        self.cube = Cube()
        self.history = History()
        self.turn: Turn | None = None
        self.queue: deque[Move] = deque()
        self.solution: list[Move] = []
        self.progress = 0
        self.mode = Mode.FREE
        self.paused = self.single_step = False
        self.started = self.finished = None
        self.move_count = 0
        self.scrambling = False
        self.message = "Point at the cube to choose a cubie."

    @property
    def automatic(self) -> bool:
        return self.mode == Mode.AUTO and self.progress < len(self.solution)

    @property
    def busy(self) -> bool:
        return bool(self.turn or self.queue or self.future or self.automatic)

    @property
    def expected(self) -> Move | None:
        return self.solution[self.progress] if self.progress < len(self.solution) else None

    @property
    def seconds(self) -> float:
        if self.started is None:
            return 0.0
        return (self.finished if self.finished is not None else monotonic()) - self.started

    def start_scramble(self, challenge: bool = False) -> None:
        self.reset()
        self.mode = Mode.CHALLENGE if challenge else Mode.FREE
        self.queue.extend(scramble())
        self.scrambling = True
        self.message = "Scrambling the cube"

    def request(self, mode: Mode) -> None:
        if self.busy:
            return
        self.mode = mode
        self.solution = []
        self.progress = 0
        self.paused = self.single_step = False
        self.future = self.pool.submit(solve, self.cube.copy())
        self.message = "Calculating and verifying solution"

    def start_turn(self, move: Move, source: str = "manual", angle: float = 0) -> bool:
        if self.turn:
            return False
        quarters = move.quarters
        # A half turn may finish from either preview direction.
        if move.amount == 2 and angle:
            quarters = 2 if angle > 0 else -2
        duration = {"scramble": 0.075, "auto": 0.36 / self.speed}.get(source, 0.21)
        self.turn = Turn(move, move.layer, source, angle, quarters * 90, duration)
        return True

    def manual(self, move: Move | None, layer: tuple[int, int] | None = None,
               angle: float = 0) -> None:
        if self.busy or (self.mode == Mode.CHALLENGE and self.finished is not None):
            return
        if move is not None:
            expected = self.expected
            if self.mode == Mode.LEARN and expected and move != expected:
                # Two matching quarter turns can perform a guided half turn.
                if expected.amount == 2 and move.face == expected.face and move.amount != 2:
                    self.solution[self.progress:self.progress + 1] = [move, move]
                else:
                    self.message = f"Try {expected} on the highlighted layer"
                    move = None
            if move:
                self.start_turn(move, angle=angle)
                return
        if layer is not None and angle:
            self.turn = Turn(None, layer, "cancel", angle, 0, 0.15)

    def navigate(self, direction: int) -> None:
        if self.busy or self.mode == Mode.LEARN or (self.mode == Mode.CHALLENGE and self.finished is not None):
            return
        move = self.history.pending(direction)
        if move:
            self.start_turn(move, "undo" if direction < 0 else "redo")

    def advance(self, delta: float) -> None:
        if self.future and self.future.done():
            future, self.future = self.future, None
            try:
                self.solution = future.result()
                self.message = ("Cube is already solved" if not self.solution else
                                "Follow the highlighted move" if self.mode == Mode.LEARN else
                                "Animating verified solution")
            except Exception as exc:
                logging.exception("event=solver_failed")
                self.mode = Mode.FREE
                self.message = f"Solver error: {exc}"
        if self.turn:
            if self.turn.source == "auto" and self.paused and not self.single_step:
                return
            self.turn.elapsed += delta
            if self.turn.elapsed >= self.turn.duration:
                turn, self.turn = self.turn, None
                self.commit(turn)
            return
        if self.queue:
            self.start_turn(self.queue.popleft(), "scramble")
        elif self.scrambling:
            self.scrambling = False
            self.message = "Challenge started" if self.mode == Mode.CHALLENGE else "Cube scrambled"
            if self.mode == Mode.CHALLENGE:
                self.started = monotonic()
        elif self.automatic and (not self.paused or self.single_step):
            self.start_turn(self.solution[self.progress], "auto")

    def commit(self, turn: Turn) -> None:
        if turn.move is None:
            return
        self.cube.apply(turn.move)
        if turn.source == "scramble":
            return
        self.move_count += 1
        if turn.source == "undo":
            self.history.index -= 1
        elif turn.source == "redo":
            self.history.index += 1
        else:
            self.history.record(turn.move)
        if self.started is None or self.finished is not None:
            self.started = monotonic()
        self.finished = monotonic() if self.cube.solved else None

        if turn.source == "auto" or self.mode == Mode.LEARN:
            if self.expected == turn.move:
                self.progress += 1
            self.single_step = False

        if self.finished is not None:
            self.message = "Cube solved"
            if self.mode == Mode.CHALLENGE:
                self.record_best()

    def record_best(self) -> None:
        seconds = self.seconds
        moves = self.move_count
        if seconds < self.best.get("seconds", float("inf")):
            self.best = {"seconds": seconds, "moves": moves, "mps": moves / max(seconds, 0.001)}
            temp = self.best_path.with_suffix(".tmp")
            try:
                temp.write_text(json.dumps(self.best, indent=2))
                temp.replace(self.best_path)
                self.message = "New personal best"
            except OSError:
                logging.exception("event=personal_best_save_failed")
                self.message = "Solved. Personal best could not be saved."

