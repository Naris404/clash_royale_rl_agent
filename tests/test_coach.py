"""CoachEngine tests — suggestions, play grading, fallback."""

from __future__ import annotations

import numpy as np
import pytest

from cr_rl.agents.logic import LogicAgent
from cr_rl.agents.rl import RandomAgent
from cr_rl.game.board import DEPLOY_ZONES, NUM_ACTIONS, NUM_ZONES, Board
from cr_rl.game.decisions import NOOP_HOLD_TICKS, ScheduledAgent
from cr_rl.coach.evaluator import (
    DEFAULT_THRESHOLDS,
    GRADE_BEST,
    GRADE_BLUNDER,
    GRADE_GOOD,
    GRADE_INACCURACY,
    PLACEMENT_THRESHOLDS,
    CoachEngine,
    GradeThresholds,
    classify_grade,
    clone_agent,
    decode_action,
    encode_action,
    nearest_zone,
)
from cr_rl.coach.inference import PolicyEstimate, PolicyInspector
from cr_rl.coach.validate import LOGIC, RANDOM, opponent_agent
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
        assert grade.placement_advantage is not None and np.isfinite(grade.placement_advantage)
        assert grade.better_zone is None or board.zone_allows(0, "Knight", grade.better_zone)

    def test_best_move_graded_best(self, untrained_model_path):
        coach = CoachEngine(PolicyInspector(untrained_model_path))
        board = new_board()
        board.elixir[0] = 10.0
        suggestion = coach.suggest(board)
        if suggestion.card is None:
            pytest.skip("policy suggests noop — force a card")
        grade = coach.grade_move(board, suggestion.card, *_zone_xy(suggestion.zone), player=0)
        assert grade.grade == GRADE_BEST


class _LeftLaneInspector:
    """Stands in for the network: a policy that prefers noop, and V = 1 while the player has a troop in the left lane."""

    available = True

    def estimate(self, board, player=0):
        probs = np.zeros(NUM_ACTIONS)
        probs[0] = 1.0
        return PolicyEstimate(action=0, probs=probs, value=0.0)

    def values(self, boards, player=0):
        return np.array([float(any(t.owner == player and t.x < LEFT_LANE_X for t in b.troops)) for b in boards])


LEFT_LANE_X = 6.0
KNIGHT_ZONES = 8  # back, mid, bridge and pull, each left and right
LEFT_LANE_ZONES = 2  # mid-L and bridge-L stay left of LEFT_LANE_X for 3 s


class _Waiting:
    def choose_action(self, board, player):
        return 0


def _knight_board() -> Board:
    board = new_board()
    board.elixir[0] = 10.0
    set_hand(board, 0, ["Knight", "Giant", "Cannon", "Musketeer"])
    return board


def _zone_index(name: str) -> int:
    return next(i for i, zone in enumerate(DEPLOY_ZONES[0]) if zone.name == name)


class TestPlacementAdvantage:
    """A non-best move is graded by its V 3 s later against the mean over the card's legal zones."""

    def _grade(self, x: float, y: float, thresholds: GradeThresholds = DEFAULT_THRESHOLDS):
        coach = CoachEngine(_LeftLaneInspector(), thresholds=thresholds)  # type: ignore[arg-type]
        return coach.grade_move(_knight_board(), "Knight", x, y, player=0, opponent=_Waiting())

    def test_a_worse_than_average_zone_is_a_blunder_with_a_better_placement(self):
        grade = self._grade(*_zone_xy(_zone_index("mid-R")))
        assert grade.human_prob == 0.0  # the policy would never play it
        assert grade.placement_advantage == pytest.approx(0.0 - LEFT_LANE_ZONES / KNIGHT_ZONES)
        assert grade.grade == GRADE_BLUNDER
        assert grade.better_zone == _zone_index("mid-L")  # the first of the best zones

    def test_the_best_zone_has_no_better_placement(self):
        grade = self._grade(*_zone_xy(_zone_index("bridge-L")))
        assert grade.placement_advantage == pytest.approx(1.0 - LEFT_LANE_ZONES / KNIGHT_ZONES)
        assert grade.grade == GRADE_GOOD
        assert grade.better_zone is None

    def test_the_move_is_simulated_at_its_exact_position(self):
        grade = self._grade(5.5, 12.0)  # nearest zone mid-L, but closer to the lane edge
        assert grade.zone == _zone_index("mid-L")
        assert grade.placement_advantage == pytest.approx(1.0 - LEFT_LANE_ZONES / KNIGHT_ZONES)

    def test_thresholds_set_the_grade(self):
        lenient = GradeThresholds(blunder=-0.5, inaccuracy=-0.2)
        assert self._grade(*_zone_xy(_zone_index("mid-R")), lenient).grade == GRADE_INACCURACY

    def test_without_a_model_there_is_no_placement_advantage(self):
        coach = CoachEngine(PolicyInspector(model_path=None))
        grade = coach.grade_move(_knight_board(), "Knight", *_zone_xy(_zone_index("mid-R")), player=0)
        assert grade.placement_advantage is None and grade.better_zone is None


def _final_state(model, opponent_name: str, grade: bool, ticks: int = 250) -> tuple:
    """A LogicAgent player's match; with `grade`, each of its moves is graded first."""
    board = Board(seed=3)
    board.reset(seed=3)
    coach = CoachEngine(PolicyInspector(model=model))
    opponent = opponent_agent(model if opponent_name == "rl" else opponent_name, seed=3)
    player = LogicAgent()
    graded = 0
    for _ in range(ticks):
        move = player._decide_play(board, 0)
        if move is not None:
            if grade:
                coach.grade_move(board, *move, player=0, opponent=opponent)
                graded += 1
            board.set_pending_play(0, move)
        board.step(0, opponent.choose_action(board, player=1))
    assert graded or not grade
    return board.get_observation(0).tolist(), board.get_observation(1).tolist(), board.time, board.winner


@pytest.mark.parametrize("opponent", [LOGIC, RANDOM, "rl"])
def test_grading_changes_neither_the_board_nor_the_opponent(opponent, untrained_model_path):
    model = PolicyInspector(untrained_model_path).model
    assert _final_state(model, opponent, grade=True) == _final_state(model, opponent, grade=False)


def test_a_scheduled_agents_clone_shares_the_model_and_copies_the_hold():
    agent = ScheduledAgent(RandomAgent(seed=1))
    agent.schedule.record(0)  # a noop starts a hold
    twin = clone_agent(agent)
    assert twin.agent is agent.agent
    assert twin.schedule._hold_left == agent.schedule._hold_left == NOOP_HOLD_TICKS
    twin.schedule.advance()
    assert agent.schedule._hold_left == NOOP_HOLD_TICKS


def test_a_bots_clone_has_its_own_rng_state():
    bot = RandomAgent(seed=1)
    twin = clone_agent(bot)
    board = new_board()
    assert [twin.choose_action(board, 1) for _ in range(20)] == [bot.choose_action(board, 1) for _ in range(20)]


class TestClassifyGrade:
    THRESHOLDS = GradeThresholds(blunder=-0.06, inaccuracy=-0.01)

    @pytest.mark.parametrize(
        ("is_best", "advantage", "expected"),
        [
            (True, -0.5, GRADE_BEST),  # the policy's own move is best whatever its advantage
            (False, None, GRADE_GOOD),
            (False, 0.0, GRADE_GOOD),
            (False, -0.01, GRADE_INACCURACY),  # a threshold is inclusive
            (False, -0.06, GRADE_BLUNDER),
            (False, 0.3, GRADE_GOOD),
        ],
    )
    def test_thresholds(self, is_best, advantage, expected):
        assert classify_grade(is_best, advantage, self.THRESHOLDS) == expected

    def test_each_coach_model_has_thresholds_and_v3_is_the_default(self):
        assert set(PLACEMENT_THRESHOLDS) == {"v3", "shipped"}
        assert DEFAULT_THRESHOLDS == PLACEMENT_THRESHOLDS["v3"]
        assert CoachEngine(PolicyInspector(model_path=None)).thresholds == DEFAULT_THRESHOLDS

    @pytest.mark.parametrize(("blunder", "inaccuracy"), [(-0.1, -0.2), (-0.1, -0.1)])
    def test_blunder_must_be_below_inaccuracy(self, blunder, inaccuracy):
        with pytest.raises(ValueError, match="below"):
            GradeThresholds(blunder=blunder, inaccuracy=inaccuracy)
