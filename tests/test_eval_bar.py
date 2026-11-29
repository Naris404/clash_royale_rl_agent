"""Evaluation bar — the Critic advantage, its win probability and Key moments (ADR-0008)."""

from __future__ import annotations

import math

import pytest

from cr_rl.coach.eval_bar import EVAL_BAR_SLOPE, KEY_MOMENT_SWING, KeyMomentTracker, advantage, win_probability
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


class TestKeyMoments:
    def test_a_swing_of_the_threshold_is_a_key_moment(self):
        assert KEY_MOMENT_SWING == 0.115
        tracker = KeyMomentTracker()
        assert tracker.update(1.0, 0.50) is None  # the first sample has nothing to compare with
        moment = tracker.update(1.5, 0.62)

        assert moment is not None
        assert (moment.time, moment.win_prob) == (1.5, 0.62)
        assert moment.swing == pytest.approx(0.12)
        assert tracker.moments == [moment]

    def test_the_threshold_is_inclusive(self):
        tracker = KeyMomentTracker(threshold=0.25)
        tracker.update(1.0, 0.5)
        assert tracker.update(1.5, 0.25) is not None  # a swing of exactly the threshold

    def test_a_swing_below_the_threshold_is_not(self):
        tracker = KeyMomentTracker()
        for time_s, win_prob in ((1.0, 0.50), (1.5, 0.61), (2.0, 0.50), (2.5, 0.40)):
            assert tracker.update(time_s, win_prob) is None
        assert tracker.moments == []

    @pytest.mark.parametrize(
        ("lang", "after", "note"),
        [
            ("en", 0.68, "Position improved (+18 pts)"),
            ("en", 0.32, "Position worsened (−18 pts)"),
            ("pl", 0.68, "Pozycja się poprawiła (+18 pkt)"),
            ("pl", 0.32, "Pozycja się pogorszyła (−18 pkt)"),
        ],
    )
    def test_the_note_states_the_swing_in_points_of_win_chance(self, lang, after, note):
        tracker = KeyMomentTracker(lang=lang)
        tracker.update(1.0, 0.50)
        assert tracker.update(1.5, after).note == note

    def test_samples_without_a_win_chance_are_skipped(self):
        tracker = KeyMomentTracker()
        assert tracker.update(1.0, None) is None
        assert tracker.update(1.5, 0.9) is None  # the first real sample

    def test_reset_forgets_the_match(self):
        tracker = KeyMomentTracker()
        tracker.update(1.0, 0.2)
        tracker.update(1.5, 0.8)
        tracker.reset()
        assert tracker.moments == []
        assert tracker.update(2.0, 0.2) is None
