"""Discrete cubie positions and outward sticker normals in right/up/front axes."""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from random import Random

Vector = tuple[int, int, int]
FACES = {
    "U": (1, 1), "R": (0, 1), "F": (2, 1),
    "D": (1, -1), "L": (0, -1), "B": (2, -1),
}
SLICES = {"M": (0, 1), "E": (1, 1), "S": (2, -1)}
LAYERS = FACES | {face: (axis, 0) for face, (axis, _) in SLICES.items()}
TURN_SIGNS = {face: -side for face, (_, side) in FACES.items()} | {
    face: direction for face, (_, direction) in SLICES.items()
}
NORMALS = {face: tuple(sign if i == axis else 0 for i in range(3))
           for face, (axis, sign) in FACES.items()}
# Local screen right and down when looking directly at each face.
FACE_FRAMES = {
    "U": ((1, 0, 0), (0, 0, 1)), "R": ((0, 0, -1), (0, -1, 0)),
    "F": ((1, 0, 0), (0, -1, 0)), "D": ((1, 0, 0), (0, 0, -1)),
    "L": ((0, 0, 1), (0, -1, 0)), "B": ((-1, 0, 0), (0, -1, 0)),
}
SOLVED = "".join(face * 9 for face in FACES)
GRID = tuple(product(range(-1, 2), repeat=3))


@dataclass(frozen=True)
class Move:
    face: str
    amount: int = 1

    def __post_init__(self) -> None:
        if self.face not in LAYERS or self.amount not in (-1, 1, 2):
            raise ValueError("Invalid cube move")

    @classmethod
    def parse(cls, token: str) -> "Move":
        if not token or token[1:] not in ("", "'", "2"):
            raise ValueError(f"Invalid notation {token!r}")
        return cls(token[0], {"": 1, "'": -1, "2": 2}[token[1:]])

    def __str__(self) -> str:
        return self.face + {1: "", -1: "'", 2: "2"}[self.amount]

    @property
    def layer(self) -> tuple[int, int]:
        return LAYERS[self.face]

    @property
    def quarters(self) -> int:
        return TURN_SIGNS[self.face] * self.amount

    def inverse(self) -> "Move":
        return Move(self.face, 2 if self.amount == 2 else -self.amount)


def rotate(v: Vector, axis: int, quarters: int) -> Vector:
    p = list(v)
    a, b = (axis + 1) % 3, (axis + 2) % 3
    for _ in range(quarters % 4):
        p[a], p[b] = -p[b], p[a]
    return tuple(p)


class Cube:
    def __init__(self) -> None:
        self.cubies = {p: {NORMALS[f]: f for f, (a, s) in FACES.items() if p[a] == s}
                       for p in GRID}

    def copy(self) -> "Cube":
        other = Cube()
        other.cubies = {p: stickers.copy() for p, stickers in self.cubies.items()}
        return other

    def apply(self, move: Move) -> None:
        axis, layer = move.layer
        q = move.quarters
        self.cubies = {
            rotate(p, axis, q): {rotate(n, axis, q): f for n, f in stickers.items()}
            for p, stickers in self.cubies.items() if p[axis] == layer
        } | {p: stickers for p, stickers in self.cubies.items() if p[axis] != layer}

    def facelets(self) -> str:
        if set(self.cubies) != set(GRID):
            raise ValueError("Invalid cubie positions")
        result = []
        for face, normal in NORMALS.items():
            right, down = FACE_FRAMES[face]
            for row, col in product(range(-1, 2), repeat=2):
                p = tuple(n + col * r + row * d for n, r, d in zip(normal, right, down))
                try:
                    result.append(self.cubies[p][normal])
                except KeyError as exc:
                    raise ValueError("Missing outward sticker") from exc
        return "".join(result)

    @property
    def solved(self) -> bool:
        facelets = self.facelets()
        return all(facelets[i:i + 9] == facelets[i + 4] * 9 for i in range(0, 54, 9))


class History:
    def __init__(self) -> None:
        self.moves: list[Move] = []
        self.index = 0

    def record(self, move: Move) -> None:
        self.moves[self.index:] = [move]
        self.index += 1

    def pending(self, direction: int) -> Move | None:
        index = self.index - 1 if direction < 0 else self.index
        if 0 <= index < len(self.moves):
            move = self.moves[index]
            return move.inverse() if direction < 0 else move
        return None


def scramble(length: int = 24, rng: Random | None = None) -> list[Move]:
    rng = rng or Random()
    moves = []
    previous_axis = -1
    for _ in range(length):
        face = rng.choice([f for f, (a, _) in FACES.items() if a != previous_axis])
        moves.append(Move(face, rng.choice((-1, 1, 2))))
        previous_axis = FACES[face][0]
    return moves


def solver_facelets(facelets: str) -> str:
    """Relabel sticker colors using the centers as the current solver frame."""
    if Counter(facelets) != Counter(SOLVED):
        raise ValueError("Invalid sticker counts")
    centers = dict(zip(FACES, facelets[4::9]))
    if set(centers.values()) != set(FACES):
        raise ValueError("Invalid cube centers")
    right, up, front = (NORMALS[centers[face]] for face in "RUF")
    cross = tuple(right[(i + 1) % 3] * up[(i + 2) % 3] -
                  right[(i + 2) % 3] * up[(i + 1) % 3] for i in range(3))
    opposites = all(tuple(-n for n in NORMALS[centers[a]]) == NORMALS[centers[b]]
                    for a, b in ("UD", "RL", "FB"))
    if cross != front or not opposites:
        raise ValueError("Invalid cube center orientation")
    return facelets.translate(str.maketrans("".join(centers.values()), "".join(FACES)))


def solve(cube: Cube) -> list[Move]:
    import os
    from config import ROOT

    os.environ.setdefault("RUBIK_SOLVER_CACHE_DIR", str(ROOT / ".solver-cache"))
    from rubik_solver import Cube as SolverCube, init_solver, solve as search

    parsed = SolverCube.from_string(solver_facelets(cube.facelets()))
    validity = parsed.verify()
    if validity is not True:
        raise ValueError(f"Invalid cube: {validity}")
    if cube.solved:
        return []
    init_solver()
    solution = search(parsed, max_depth=25)
    if not solution:
        raise RuntimeError("No solution found within the move limit")
    moves = [Move.parse(token) for token in str(solution).split()]
    check = cube.copy()
    for move in moves:
        check.apply(move)
    if not check.solved:
        raise RuntimeError("The proposed solution failed verification")
    return moves

