"""CoachEngine tests — suggestions, play grading, key moments, fallback."""

from __future__ import annotations

import numpy as np
import pytest

from cr_rl.game.board import DEPLOY_ZONES, NUM_ACTIONS, NUM_ZONES
from cr_rl.coach.evaluator import (
    BLUNDER_DELTA_V,
    GRADE_BEST,
    GRADE_BLUNDER,
    GRADE_GOOD,
    GRADE_INACCURACY,
    INACCURACY_DELTA_V,
    CoachEngine,
    GradeThresholds,
    KeyMomentTracker,
    classify_grade,
    decode_action,
    encode_action,
    nearest_zone,
)
from cr_rl.coach.inference import PolicyEstimate, PolicyInspector
from scenario import new_board, set_hand


def _zone_name(zone_idx: int, player: int = 0) -> str:
    return DEPLOY_ZONES[player][zone_idx].name


def _zone_xy(zone_idx: int, player: int = 0) -> tuple[float, float]:
    zone = DEPLOY_ZONES[player][zone_idx]
    return zone.x, zone.y


class TestActionMapping:
    def test_nearest_zone_for_troops_by_distance(self):
        assert _zone_name(nearest_zone(new_board(), 0, "Knight", 7.0, 1.0)) == "back-L"  # behind the king
        assert _zone_name(nearest_zone(new_board(), 0, "Knight", 11.0, 0.6)) == "back-R"
        assert _zone_name(nearest_zone(new_board(), 0, "Knight", 14.5, 9.0)) == "mid-R"
        assert _zone_name(nearest_zone(new_board(), 0, "Knight", 3.0, 13.0)) == "bridge-L"
        assert _zone_name(nearest_zone(new_board(), 0, "Cannon", 7.5, 10.0)) == "pull-L"
        assert _zone_name(nearest_zone(new_board(), 0, "Cannon", 10.5, 10.0)) == "pull-R"

    def test_a_building_behind_the_king_maps_to_the_nearest_zone_that_takes_buildings(self):
        assert _zone_name(nearest_zone(new_board(), 0, "Cannon", 7.5, 1.0)) == "pull-L"
        assert _zone_name(nearest_zone(new_board(), 1, "Cannon", 10.5, 31.0)) == "pull-R"

    def test_nearest_zone_for_spell_only_considers_spell_zones(self):
        assert _zone_name(nearest_zone(new_board(), 0, "Fireball", 3.2, 25.0)) == "spell-tower-L"
        assert _zone_name(nearest_zone(new_board(), 0, "Fireball", 13.8, 25.0)) == "spell-tower-R"
        assert _zone_name(nearest_zone(new_board(), 0, "Fireball", 9.0, 28.0)) == "spell-king"
        assert _zone_name(nearest_zone(new_board(), 0, "Fireball", 3.0, 9.0)) == "spell-tower-L"  # not "mid-L"

    def test_nearest_zone_for_player1_mirrors(self):
        assert _zone_name(nearest_zone(new_board(), 1, "Knight", 3.0, 23.0)) == "mid-L"
        assert _zone_name(nearest_zone(new_board(), 1, "Fireball", 3.5, 8.0)) == "spell-tower-L"

    def test_encode_decode_roundtrip(self):
        board = new_board()
        set_hand(board, 0, ["Knight", "Giant", "Cannon", "Musketeer"])
        action = encode_action(board, 0, "Giant", 7)
        assert action == 1 + 1 * 13 + 7
        card, slot, zone = decode_action(board, 0, action)
        assert (card, slot, zone) == ("Giant", 1, 7)

    def test_every_zone_has_hint_name_in_both_languages(self):
        from cr_rl.coach.explainer import zone_name

        for lang in ("pl", "en"):
            names = {zone_name(i, lang) for i in range(NUM_ZONES)}
            assert len(names) == NUM_ZONES
            assert not any(name.isdigit() for name in names)

    def test_hint_references_pull_zone(self):
        from cr_rl.coach.explainer import format_hint

        zone = next(i for i, z in enumerate(DEPLOY_ZONES[0]) if z.name == "pull-L")
        assert "pull" in format_hint("Cannon", zone, 0.5, lang="en")

    def test_hints_place_the_back_zones_behind_the_king_in_both_languages(self):
        from cr_rl.coach.explainer import format_hint

        zone = next(i for i, z in enumerate(DEPLOY_ZONES[0]) if z.name == "back-L")
        assert "behind the king" in format_hint("Giant", zone, 0.5, lang="en")
        assert "za królem" in format_hint("Giant", zone, 0.5, lang="pl")

    def test_encode_returns_none_for_card_not_in_hand(self):
        board = new_board()
        set_hand(board, 0, ["Knight", "Giant", "Cannon", "Musketeer"])
        assert encode_action(board, 0, "Fireball", 0) is None

    def test_decode_noop(self):
        board = new_board()
        assert decode_action(board, 0, 0) == (None, None, None)


class TestOutdatedCheckpoint:
    def test_v1_layout_checkpoint_is_ignored(self, tmp_path):
        import gymnasium as gym
        from gymnasium import spaces
        from sb3_contrib import MaskablePPO

        class V1Env(gym.Env):
            observation_space = spaces.Box(-1.0, 1.0, shape=(153,), dtype=np.float32)
            action_space = spaces.Discrete(13)

            def reset(self, *, seed=None, options=None):
                return np.zeros(153, dtype=np.float32), {}

            def step(self, action):
                return np.zeros(153, dtype=np.float32), 0.0, True, False, {}

        path = tmp_path / "v1.zip"
        MaskablePPO("MlpPolicy", V1Env(), n_steps=8, batch_size=8, verbose=0).save(str(path))
        inspector = PolicyInspector(path)
        assert not inspector.available
        assert CoachEngine(inspector).suggest(new_board()).source == "heuristic"


class TestHeuristicFallback:
    def test_suggestion_without_model_is_legal(self):
        coach = CoachEngine(PolicyInspector(model_path=None))
        assert not coach.uses_neural_net
        board = new_board()
        board.elixir[0] = 10.0
        for _ in range(30):
            suggestion = coach.suggest(board)
            if suggestion.card is not None:
                assert board.card_in_hand(0, suggestion.card)
                assert board.zone_allows(0, suggestion.card, suggestion.zone)
                assert suggestion.source == "heuristic"
            board.step(0, action_p1=0)
            if board.done:
                break

    def test_grade_matches_heuristic_choice(self):
        coach = CoachEngine(PolicyInspector(model_path=None))
        board = new_board()
        board.elixir[0] = 10.0
        suggestion = coach.suggest(board)
        assert suggestion.card is not None
        grade = coach.grade_move(board, suggestion.card, *_zone_xy(suggestion.zone), player=0)
        assert grade.grade in (GRADE_BEST, GRADE_GOOD)


class TestNeuralPath:
    def test_estimate_probs_and_value(self, untrained_model_path):
        inspector = PolicyInspector(untrained_model_path)
        assert inspector.available
        board = new_board()
        estimate = inspector.estimate(board, player=0)
        assert estimate is not None
        assert estimate.probs.shape == (NUM_ACTIONS,)
        assert estimate.probs.sum() == pytest.approx(1.0, abs=1e-5)
        mask = board.valid_action_mask(0)
        assert (estimate.probs[~mask] == 0.0).all()
        assert np.isfinite(estimate.value)
        assert len(estimate.top_k) >= 1
        assert estimate.top_k[0][0] == estimate.action

    def test_estimate_mirrored_player1(self, untrained_model_path):
        inspector = PolicyInspector(untrained_model_path)
        board = new_board()
        estimate = inspector.estimate(board, player=1)
        assert estimate is not None and np.isfinite(estimate.value)

    def test_suggestion_and_grade_with_model(self, untrained_model_path):
        coach = CoachEngine(PolicyInspector(untrained_model_path))
        assert coach.uses_neural_net
        board = new_board()
        board.elixir[0] = 10.0

        suggestion = coach.suggest(board)
        assert suggestion.source == "rl"
        assert suggestion.value is not None
        if suggestion.card is not None:
            assert suggestion.slot is not None and suggestion.zone is not None
            assert suggestion.top

        set_hand(board, 0, ["Knight", "Giant", "Cannon", "Musketeer"])
        grade = coach.grade_move(board, "Knight", 3.0, 6.0, player=0)
        assert grade.grade in (GRADE_BEST, GRADE_GOOD, GRADE_INACCURACY, GRADE_BLUNDER)
        assert grade.human_prob is not None and 0.0 <= grade.human_prob <= 1.0
        assert grade.value_before is not None
        assert grade.value_after is not None
        assert grade.delta_value == pytest.approx(grade.value_after - grade.value_before)

    def test_best_move_graded_best(self, untrained_model_path):
        coach = CoachEngine(PolicyInspector(untrained_model_path))
        board = new_board()
        board.elixir[0] = 10.0
        suggestion = coach.suggest(board)
        if suggestion.card is None:
            pytest.skip("policy suggests noop — force a card")
        grade = coach.grade_move(board, suggestion.card, *_zone_xy(suggestion.zone), player=0)
        assert grade.grade == GRADE_BEST


class _FixedValueInspector:
    """Stands in for the network: a policy that prefers noop, V = 0.5 before a move and `after` after it."""

    available = True

    def __init__(self, after: float):
        self.after = after

    def estimate(self, board, player=0):
        probs = np.zeros(NUM_ACTIONS)
        probs[0] = 1.0
        return PolicyEstimate(action=0, probs=probs, value=0.5)

    def value(self, board, player=0):
        return self.after


class TestOutcomeScaleGrading:
    """A non-best move is graded by its value change alone, on the v2 outcome scale."""

    @pytest.mark.parametrize(
        ("delta_v", "expected"),
        [(-0.05, GRADE_GOOD), (-0.15, GRADE_INACCURACY), (-0.25, GRADE_BLUNDER)],
    )
    def test_value_drop_sets_the_grade(self, delta_v, expected):
        coach = CoachEngine(_FixedValueInspector(after=0.5 + delta_v))  # type: ignore[arg-type]
        board = new_board()
        board.elixir[0] = 10.0
        set_hand(board, 0, ["Knight", "Giant", "Cannon", "Musketeer"])
        grade = coach.grade_move(board, "Knight", *_zone_xy(0), player=0)
        assert grade.human_prob == 0.0  # the policy would never play it
        assert grade.grade == expected

    def test_custom_thresholds_change_the_grade(self):
        coach = CoachEngine(
            _FixedValueInspector(after=0.45),  # type: ignore[arg-type]
            thresholds=GradeThresholds(blunder=-0.04, inaccuracy=-0.02),
        )
        board = new_board()
        board.elixir[0] = 10.0
        set_hand(board, 0, ["Knight", "Giant", "Cannon", "Musketeer"])
        assert coach.grade_move(board, "Knight", *_zone_xy(0), player=0).grade == GRADE_BLUNDER

    def test_key_moments_need_a_swing_of_a_fifth_of_the_outcome_scale(self):
        tracker = KeyMomentTracker()
        tracker.update(1.0, 0.0)
        assert tracker.update(1.5, 0.15) is None
        assert tracker.update(2.0, 0.40) is not None


class TestClassifyGrade:
    @pytest.mark.parametrize(
        ("is_best", "delta_v", "expected"),
        [
            (True, -0.5, GRADE_BEST),  # the policy's own move is best whatever its ΔV
            (False, None, GRADE_GOOD),
            (False, -0.05, GRADE_GOOD),
            (False, -0.10, GRADE_INACCURACY),  # a threshold is inclusive
            (False, -0.20, GRADE_BLUNDER),
            (False, 0.3, GRADE_GOOD),
        ],
    )
    def test_default_thresholds(self, is_best, delta_v, expected):
        assert classify_grade(is_best, delta_v, GradeThresholds()) == expected

    def test_thresholds_default_to_the_v2_constants(self):
        assert GradeThresholds() == GradeThresholds(BLUNDER_DELTA_V, INACCURACY_DELTA_V)

    @pytest.mark.parametrize(("blunder", "inaccuracy"), [(-0.1, -0.2), (-0.1, -0.1)])
    def test_blunder_must_be_below_inaccuracy(self, blunder, inaccuracy):
        with pytest.raises(ValueError, match="below"):
            GradeThresholds(blunder=blunder, inaccuracy=inaccuracy)


class TestKeyMoments:
    def test_flags_large_swings_only(self):
        tracker = KeyMomentTracker(threshold=0.01)
        assert tracker.update(1.0, 0.10) is None  # first value
        assert tracker.update(2.0, 0.105) is None  # small change
        moment = tracker.update(3.0, 0.20)  # large jump
        assert moment is not None
        assert moment.delta_value == pytest.approx(0.095)
        assert len(tracker.moments) == 1

    def test_ignores_none_values(self):
        tracker = KeyMomentTracker()
        assert tracker.update(1.0, None) is None
        assert tracker.update(2.0, 0.5) is None

    def test_reset(self):
        tracker = KeyMomentTracker()
        tracker.update(1.0, 0.1)
        tracker.update(2.0, 0.5)
        tracker.reset()
        assert not tracker.moments
