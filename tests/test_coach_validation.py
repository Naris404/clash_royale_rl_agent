"""Coach validation: the noisy proxy, the statistics and a tiny end-to-end run."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cr_rl.agents.logic import LogicAgent
from cr_rl.coach.evaluator import CoachEngine, GradeThresholds
from cr_rl.coach.inference import PolicyInspector
from cr_rl.coach.validate import (
    LOGIC,
    MOVES_FILENAME,
    RANDOM,
    REPORT,
    MatchSpec,
    NoisyProxy,
    ValidationConfig,
    calibrate,
    noise_rng,
    play_match,
    run_validation,
    save_results,
)
from cr_rl.game.board import Board
from cr_rl.game.cards import cards_dic
from cr_rl.paths import COACH_VALIDATION_RESULTS_FILENAME
from cr_rl.stats.metrics import (
    auc,
    bootstrap_intervals,
    fisher_interval,
    pearson,
    permutation_p_value,
    rankdata,
    spearman,
    stratified_pair_accuracy,
)
from cr_rl.training.seeds import REPORT_SEEDS, SELECTION_SEEDS

TICKS = 400


def _proxy_plays(epsilon: float, seed: int = 5) -> list[tuple[tuple[str, float, float], bool, bool]]:
    """(play, is_random, was legal) of the proxy against LogicAgent for TICKS ticks."""
    board = Board(seed=seed)
    board.reset(seed=seed)
    proxy, opponent = NoisyProxy(epsilon, noise_rng(seed, epsilon)), LogicAgent()
    plays = []
    for _ in range(TICKS):
        decision = proxy.decide(board, 0)
        if decision is not None:
            play, is_random = decision
            plays.append((play, is_random, board.can_play_card_at(0, *play)))
            board.set_pending_play(0, play)
        board.step(0, opponent.choose_action(board, player=1))
    return plays


def _logic_plays(seed: int = 5) -> list[tuple[str, float, float]]:
    board = Board(seed=seed)
    board.reset(seed=seed)
    player, opponent = LogicAgent(), LogicAgent()
    plays = []
    for _ in range(TICKS):
        play = player._decide_play(board, 0)
        if play is not None:
            plays.append(play)
            board.set_pending_play(0, play)
        board.step(0, opponent.choose_action(board, player=1))
    return plays


class TestNoisyProxy:
    def test_without_noise_it_plays_exactly_like_logic_agent(self):
        plays = _proxy_plays(0.0)
        assert plays
        assert [play for play, _, _ in plays] == _logic_plays()
        assert not any(is_random for _, is_random, _ in plays)

    def test_with_full_noise_every_play_is_random_and_legal(self):
        plays = _proxy_plays(1.0)
        assert plays
        assert all(is_random and legal for _, is_random, legal in plays)
        assert [play for play, _, _ in plays] != _logic_plays()


@pytest.mark.parametrize("opponent", [LOGIC, RANDOM])
def test_the_same_seed_gives_the_same_match_record(untrained_model_path, opponent):
    coaches = {"u": CoachEngine(PolicyInspector(untrained_model_path))}
    spec = MatchSpec(REPORT, REPORT_SEEDS[0], 0.5, opponent)
    first = play_match(spec, opponent, coaches, max_steps=150)
    assert first["moves"]
    assert first == play_match(spec, opponent, coaches, max_steps=150)
    signal = first["moves"][0]["coach"]["u"]
    assert set(signal) == {"placement_advantage", "is_best", "human_prob"}


class _CheckingCoach:
    """Wraps a coach and notes, at each grading, whether the play is still unplayed: card in hand, elixir unspent."""

    def __init__(self, coach: CoachEngine):
        self.coach = coach
        self.unplayed: list[bool] = []

    def grade_move(self, board: Board, card: str, x: float, y: float, player: int = 0, opponent=None):
        in_hand = board.card_in_hand(player, card)
        self.unplayed.append(in_hand and board.elixir[player] >= cards_dic[card]["elisir"])
        return self.coach.grade_move(board, card, x, y, player=player, opponent=opponent)


def test_every_move_is_graded_before_it_is_played(untrained_model_path):
    checking = _CheckingCoach(CoachEngine(PolicyInspector(untrained_model_path)))
    record = play_match(MatchSpec(REPORT, REPORT_SEEDS[0], 0.5, LOGIC), LOGIC, {"u": checking}, max_steps=300)
    assert len(checking.unplayed) == len(record["moves"]) > 0
    assert all(checking.unplayed)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"coaches": {}}, "coach"),
        ({"epsilons": (0.0, 1.5)}, r"\[0, 1\]"),
        ({"epsilons": (0.5, 0.5)}, "unique"),
    ],
)
def test_config_rejects_an_invalid_design(changes, message):
    settings = {"opponents": {LOGIC: LOGIC}, "coaches": {"u": "model.zip"}, **changes}
    with pytest.raises(ValueError, match=message):
        ValidationConfig(**settings)


class TestCalibration:
    def test_thresholds_are_the_tenth_and_quarter_quantiles(self):
        thresholds = calibrate(np.linspace(-1.0, 1.0, 201))
        assert thresholds.blunder == pytest.approx(-0.8)
        assert thresholds.inaccuracy == pytest.approx(-0.5)

    def test_needs_advantages(self):
        with pytest.raises(ValueError):
            calibrate(np.array([]))


class TestStatistics:
    def test_auc_counts_ties_as_half(self):
        scores = np.array([1.0, 0.5, 0.5, 0.0])
        positive = np.array([True, True, False, False])
        assert auc(scores, positive) == pytest.approx(3.5 / 4)
        assert auc(scores, positive, np.array([1.0, 1.0, 0.0, 1.0])) == pytest.approx(1.0)  # weights drop a move
        assert auc(scores, np.ones(4, dtype=bool)) is None

    def test_stratified_pair_accuracy_compares_within_a_stratum_only(self):
        scores = np.array([0.9, 0.8, 0.3, 0.2])
        win = np.array([True, False, True, False])
        strata = np.array(["a", "a", "b", "b"])
        assert auc(scores, win) == pytest.approx(0.75)  # pooled, the 0.3 win loses to the 0.8 loss
        assert stratified_pair_accuracy(scores, win, strata) == pytest.approx(1.0)

    def test_spearman_uses_average_ranks(self):
        assert rankdata(np.array([3.0, 1.0, 2.0, 2.0])).tolist() == [4.0, 1.0, 2.5, 2.5]
        x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        assert spearman(x, np.exp(-x)) == pytest.approx(-1.0)
        assert spearman(x, np.ones(5)) is None

    def test_point_biserial_with_fisher_interval_and_permutation_p(self):
        win = np.array([1.0] * 10 + [0.0] * 10)
        score = np.linspace(0.0, 1.0, 20)[::-1]
        r = pearson(score, win)
        assert r is not None and r > 0.8
        low, high = fisher_interval(r, len(win))
        assert low < r < high
        assert permutation_p_value(score, win, permutations=999, seed=0) < 0.01
        assert permutation_p_value(score, np.ones(20), permutations=10, seed=0) is None

    def test_bootstrap_is_reproducible_and_covers_the_estimate(self):
        values = np.arange(40, dtype=float)
        cells = np.array(["a", "b"] * 20)

        def mean(weights: np.ndarray) -> float:
            return float(values @ weights / weights.sum())

        def undefined(weights: np.ndarray) -> None:
            return None

        first = bootstrap_intervals({"mean": mean, "undefined": undefined}, cells, resamples=200, seed=1)
        assert first == bootstrap_intervals({"mean": mean, "undefined": undefined}, cells, resamples=200, seed=1)
        intervals, kept = first
        low, high = intervals["mean"]
        assert low < values.mean() < high
        assert intervals["undefined"] is None
        assert kept == {"mean": 200, "undefined": 0}


def _tiny_config(model_path, workers: int = 1) -> ValidationConfig:
    return ValidationConfig(
        opponents={LOGIC: LOGIC, RANDOM: RANDOM},
        coaches={"u": model_path},
        calibration_seeds=SELECTION_SEEDS[:1],
        report_seeds=REPORT_SEEDS[:2],
        epsilons=(0.0, 0.5),
        max_steps=200,
        workers=workers,
        bootstrap_resamples=20,
        permutations=20,
    )


@pytest.fixture(scope="module")
def tiny_run(untrained_model_path):
    return run_validation(_tiny_config(untrained_model_path))


def test_tiny_run_saves_valid_results(tiny_run, tmp_path):
    results, records = tiny_run
    save_results(results, records, tmp_path)
    saved = json.loads((tmp_path / COACH_VALIDATION_RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert {
        "settings", "checkpoint_metadata", "matches_without_moves", "calibration",
        "manipulation_check", "metrics", "matches",
    } <= set(saved)
    assert set(saved["metrics"]["u"]) == {"known_groups_advantage", "calibrated"}
    calibrated = saved["metrics"]["u"]["calibrated"]
    assert set(calibrated) == {
        "thresholds", "known_groups", "dose_response", "outcome", "grade_distribution_epsilon_0",
        "bootstrap_resamples_kept",
    }
    assert calibrated["thresholds"] == saved["calibration"]["u"]["thresholds"]
    assert set(calibrated["dose_response"]["mean_score"]) == {"0", "0.5"}
    assert len(saved["matches"]["rows"]) == 2 * (1 + 2 * 2)  # opponents × (calibration + report seeds × ε levels)
    assert [row[:4] for row in saved["matches"]["rows"]] == sorted(row[:4] for row in saved["matches"]["rows"])
    moves = (tmp_path / MOVES_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(moves) == sum(len(record["moves"]) for record in records)


def test_tiny_run_plots(tiny_run, tmp_path):
    pytest.importorskip("matplotlib")
    from cr_rl.stats.reporting import save_experiment_plots

    assert [path.name for path in save_experiment_plots([], tiny_run[0], tmp_path)] == ["coach_validation.png"]


def test_worker_count_does_not_change_the_results(tiny_run, untrained_model_path):
    results, records = run_validation(_tiny_config(untrained_model_path, workers=2))
    assert records == tiny_run[1]
    assert results["metrics"] == tiny_run[0]["metrics"]
