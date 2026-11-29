"""Eval bar check: the board transforms, the new statistics helpers and a tiny end-to-end run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cr_rl.coach.eval_bar import EVAL_BAR_SLOPE
from cr_rl.coach.validate import LOGIC, RANDOM, REPORT, MatchSpec
from cr_rl.experiments.eval_bar_check import (
    SLOPE,
    TRACES_FILENAME,
    EvalBarConfig,
    displayed,
    equal_hands,
    lane_flipped,
    match_ticks,
    play_all,
    run_check,
    save_results,
    swapped,
)
from cr_rl.game.board import Board
from cr_rl.paths import EVAL_BAR_DIR, EVAL_BAR_RESULTS_FILENAME, PROJECT_ROOT
from cr_rl.stats.metrics import (
    StratifiedPairs,
    fit_logistic,
    logistic,
    reliability,
    reliability_statistics,
    stratified_pair_accuracy,
)
from cr_rl.training.seeds import REPORT_SEEDS, SELECTION_SEEDS

COMMITTED_RESULTS = (
    Path(__file__).resolve().parents[1] / EVAL_BAR_DIR.relative_to(PROJECT_ROOT) / EVAL_BAR_RESULTS_FILENAME
)


def _board_after(ticks: int, seed: int = REPORT_SEEDS[0]) -> Board:
    for tick, board in match_ticks(MatchSpec(REPORT, seed, 0.5, RANDOM), RANDOM):
        if tick == ticks:
            return board
    raise AssertionError("the match ended early")


class TestBoardTransforms:
    def test_the_role_swap_gives_player_0_the_view_of_player_1(self):
        board = _board_after(400)
        assert board.troops  # a board with units on it
        swap = swapped(board)
        assert np.array_equal(swap.get_observation(0), board.get_observation(1))
        assert np.array_equal(swap.get_observation(1), board.get_observation(0))

    def test_flipping_the_lanes_twice_restores_the_observation(self):
        board = _board_after(400)
        flip = lane_flipped(board)
        assert not np.array_equal(flip.get_observation(0), board.get_observation(0))
        assert np.array_equal(lane_flipped(flip).get_observation(0), board.get_observation(0))

    def test_equal_hands_make_the_fresh_board_mirrored(self):
        board = Board(seed=REPORT_SEEDS[0])
        board.reset(seed=REPORT_SEEDS[0])
        equal = equal_hands(board)
        assert np.array_equal(equal.get_observation(0), equal.get_observation(1))


def test_the_old_bar_is_the_running_min_max():
    bar = displayed(np.array([0.2, 0.2, 0.6, 0.4, 0.0, 1.0]))
    assert bar.tolist() == pytest.approx([0.5, 0.5, 1.0, 0.5, 0.0, 1.0])


class TestStatistics:
    def test_stratified_pairs_match_stratified_pair_accuracy(self):
        rng = np.random.default_rng(3)
        scores = np.round(rng.normal(size=60), 1)  # rounded, so some ties
        positive = rng.random(60) < 0.4
        strata = np.array(["a", "b", "c"] * 20)
        weights = rng.integers(0, 3, 60).astype(float)
        pairs = StratifiedPairs(scores, positive, strata)
        assert pairs.value() == pytest.approx(stratified_pair_accuracy(scores, positive, strata))
        assert pairs.value(weights) == pytest.approx(stratified_pair_accuracy(scores, positive, strata, weights))
        assert StratifiedPairs(scores, np.ones(60, dtype=bool), strata).value() is None

    def test_fit_logistic_recovers_the_slope(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(20_000, 1))
        y = (rng.random(20_000) < logistic(1.7 * x[:, 0])).astype(float)
        assert fit_logistic(x, y)[0] == pytest.approx(1.7, abs=0.08)

    def test_reliability_of_a_calibrated_and_an_overconfident_forecast(self):
        p = np.array([0.25] * 4 + [0.75] * 4)
        y = np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=float)
        calibrated = reliability(p, y, bins=4)
        assert calibrated["ece"] == pytest.approx(0.0)
        assert calibrated["brier"] == pytest.approx(0.1875)
        assert [row["n"] for row in calibrated["table"]] == [0, 4, 0, 4]
        assert reliability(np.where(p > 0.5, 1.0, 0.0), y, bins=4)["ece"] == pytest.approx(0.25)

    def test_reliability_statistics_at_unit_weights_equal_the_point_estimate(self):
        rng = np.random.default_rng(1)
        p, y = rng.random(200), (rng.random(200) < 0.5).astype(float)
        owner = np.arange(200) // 4  # 50 matches of 4 predictions
        point = reliability(p, y, bins=5)
        statistics = reliability_statistics(p, y, owner, matches=50, bins=5)
        ones = np.ones(50)
        assert statistics["brier"](ones) == pytest.approx(point["brier"])
        assert statistics["ece"](ones) == pytest.approx(point["ece"])
        assert statistics["bin2"](ones) == pytest.approx(point["table"][2]["win_rate"])
        assert statistics["brier_skill"](ones) == pytest.approx(1 - point["brier"] / point["brier_base_rate"])


def _tiny_config(model_path, workers: int = 1, max_steps=None) -> EvalBarConfig:
    return EvalBarConfig(
        opponents={LOGIC: LOGIC, RANDOM: RANDOM},
        coaches={"v2": model_path, "v3": model_path},  # the figures expect the Critic names
        selection_seeds=SELECTION_SEEDS[:1],
        report_seeds=REPORT_SEEDS[:2],
        epsilons=(0.0,),
        max_steps=max_steps,
        workers=workers,
        bootstrap_resamples=20,
        min_checkpoint_matches=1,
        lane_flip_matches=1,
    )


@pytest.fixture(scope="module")
def tiny_run(untrained_model_path):
    return run_check(_tiny_config(untrained_model_path))


def test_tiny_run_saves_valid_results(tiny_run, tmp_path):
    results, played = tiny_run
    save_results(results, played, tmp_path)
    saved = json.loads((tmp_path / EVAL_BAR_RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert {
        "settings", "checkpoint_metadata", "outcomes", "start", "discrimination", "increment", "mapping",
        "antisymmetry", "lane_flip", "example_trace",
    } <= set(saved)
    assert saved["outcomes"][REPORT]["matches"] == 2 * 2  # report seeds × opponents
    assert saved["discrimination"]["end"]["stratified_pair_accuracy"]["adv_v3"]["value"] is not None
    assert saved["mapping"]["models"][f"adv_v3/{SLOPE}"]["k"] == saved["mapping"]["models"]["adv_v3/k"]["beta"][0]
    assert saved["start"]["v3"]["a_tick0_equal_hands_max_abs"] == 0.0
    assert saved["antisymmetry"]["states"] > 0
    assert saved["antisymmetry"]["max_observation_gap"] == 0.0
    assert saved["antisymmetry"]["v3"]["max_abs_a_plus_a_swapped"] == 0.0
    traces = (tmp_path / TRACES_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(traces) == 2 * (1 + 2)  # opponents × (selection + report seeds)


def test_tiny_run_figures(tiny_run, tmp_path):
    pytest.importorskip("seaborn")
    from cr_rl.experiments.eval_bar_figures import FIGURES, save_figures

    paths = save_figures(json.loads(json.dumps(tiny_run[0])), tmp_path)
    assert sorted(path.name for path in paths) == sorted(f"{name}.{ext}" for name in FIGURES for ext in ("pdf", "png"))
    assert all(path.stat().st_size > 0 for path in paths)


def test_worker_count_does_not_change_what_is_played(untrained_model_path):
    one = play_all(_tiny_config(untrained_model_path, max_steps=100))
    two = play_all(_tiny_config(untrained_model_path, workers=2, max_steps=100))
    assert one == two
    keys = [(record["phase"], record["seed"], record["opponent"]) for record in one.traces]
    assert keys == sorted(keys)  # spec order


@pytest.mark.skipif(not COMMITTED_RESULTS.is_file(), reason="no committed Eval bar check results")
def test_the_app_slope_is_the_fitted_v3_slope():
    results = json.loads(COMMITTED_RESULTS.read_text(encoding="utf-8"))
    assert EVAL_BAR_SLOPE == pytest.approx(results["mapping"]["models"][f"adv_v3/{SLOPE}"]["k"], abs=5e-4)
