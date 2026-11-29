"""Evaluation bar — the Critic advantage and its win probability (ADR-0008)."""

from __future__ import annotations

import math

import pytest

from cr_rl.coach.eval_bar import EVAL_BAR_SLOPE, advantage, win_probability
from cr_rl.coach.inference import PolicyInspector
from scenario import new_board, place_unit


@pytest.fixture(scope="module")
def inspector(untrained_model_path) -> PolicyInspector:
    return PolicyInspector(untrained_model_path)


def test_slope_is_the_fitted_value():
    assert EVAL_BAR_SLOPE == 1.676


def test_zero_advantage_is_an_even_match():
    assert win_probability(0.0) == 0.5


def test_win_probability_rises_with_the_advantage():
    probabilities = [win_probability(a) for a in (-3.0, -1.0, -0.2, 0.0, 0.2, 1.0, 3.0)]
    assert probabilities == sorted(probabilities)
    assert len(set(probabilities)) == len(probabilities)
    assert 0.0 < probabilities[0] and probabilities[-1] < 1.0


def test_win_probability_is_symmetric_around_one_half():
    for a in (0.1, 0.8, 2.5):
        assert win_probability(-a) == pytest.approx(1.0 - win_probability(a))


def test_win_probability_uses_the_slope():
    assert win_probability(1.0, slope=2.0) == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))


def test_advantage_is_antisymmetric_on_a_board(inspector):
    board = new_board()
    place_unit(board, "Giant", 0, 4.0, 14.0)
    place_unit(board, "Knight", 1, 14.0, 20.0)

    for_player = advantage(inspector, board, 0)
    assert for_player == -advantage(inspector, board, 1)
    assert for_player == pytest.approx(inspector.value(board, 0) - inspector.value(board, 1))


def test_advantage_is_none_without_a_model():
    assert advantage(PolicyInspector(model_path=None), new_board(), 0) is None
