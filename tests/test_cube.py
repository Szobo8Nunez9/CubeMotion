"""Discrete permutations, notation, validation, and two-phase verification."""
from random import Random

import pytest

from cube import Cube, LAYERS, History, Move, NORMALS, SOLVED, scramble, solve, solver_facelets


@pytest.fixture(scope="module")
def reference():
    solve(Cube())  # Configure the solver's project-local cache before importing it.
    from rubik_solver import Cube as Reference, init_solver

    init_solver()
    return Reference


@pytest.mark.parametrize("face", LAYERS)
def test_turn_periods(face):
    cube = Cube()
    for move, repeats in [
        (Move(face), 4), (Move(face, -1), 4), (Move(face, 2), 2),
    ]:
        for _ in range(repeats):
            cube.apply(move)
        assert cube.solved
    move = Move(face)
    cube.apply(move)
    assert not cube.solved
    cube.apply(move.inverse())
    assert cube.solved


@pytest.mark.parametrize("sequence", ["R", "U F L D B2", "R U R' U'", "L2 B' D F2 U R'"])
def test_permutation_matches_reference(sequence, reference):
    cube = Cube()
    assert cube.facelets() == SOLVED
    for token in sequence.split():
        cube.apply(Move.parse(token))
    assert cube.facelets() == reference().move(sequence).as_string()


def test_history():
    history, cube = History(), Cube()
    move = Move("F")
    cube.apply(move)
    history.record(move)
    cube.apply(history.pending(-1))
    history.index -= 1
    assert cube.solved
    cube.apply(history.pending(1))
    history.index += 1
    assert not cube.solved


@pytest.mark.parametrize("seed", [14, 270, 1924])
def test_scramble_and_verified_solution(seed, reference):
    cube = Cube()
    for move in scramble(rng=Random(seed)):
        cube.apply(move)
    assert reference.from_string(solver_facelets(cube.facelets())).verify() is True
    moves = solve(cube)
    assert moves and not cube.solved
    for move in moves:
        cube.apply(move)
    assert cube.solved


def test_solved_and_invalid():
    assert solve(Cube()) == []
    cube = Cube()
    edge = cube.cubies[(0, 1, 1)]
    up, front = NORMALS["U"], NORMALS["F"]
    edge[up], edge[front] = edge[front], edge[up]
    with pytest.raises(ValueError, match="Invalid cube"):
        solve(cube)


def test_slice_turns_keep_solver_compatible(reference):
    cube = Cube()
    for token in ("R", "M", "E'", "S2", "F"):
        cube.apply(Move.parse(token))
    assert reference.from_string(solver_facelets(cube.facelets())).verify() is True
    for move in solve(cube):
        cube.apply(move)
    assert cube.solved

