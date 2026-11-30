"""Hint check: the Hinted proxy, its p = 0 baseline and a tiny end-to-end run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cr_rl.coach.evaluator import decode_action
from cr_rl.coach.inference import PolicyInspector
from cr_rl.coach.validate import LOGIC, RANDOM, REPORT, MatchSpec
from cr_rl.experiments.eval_bar_check import match_ticks
from cr_rl.experiments.hint_check import (
    BASELINE,
    HintCheckConfig,
    HintSpec,
    hint_play,
    play_hinted,
    run_check,
    save_results,
)
from cr_rl.game.board import Board
from cr_rl.paths import (
    COACH_VALIDATION_DIR,
    COACH_VALIDATION_RESULTS_FILENAME,
    HINT_CHECK_DIR,
    HINT_CHECK_RESULTS_FILENAME,
    PROJECT_ROOT,
)
from cr_rl.training.seeds import REPORT_SEEDS

REPO = Path(__file__).resolve().parents[1]
COMMITTED_RESULTS = REPO / HINT_CHECK_DIR.relative_to(PROJECT_ROOT) / HINT_CHECK_RESULTS_FILENAME
COACH_VALIDATION_RESULTS = (
    REPO / COACH_VALIDATION_DIR.relative_to(PROJECT_ROOT) / COACH_VALIDATION_RESULTS_FILENAME
)
COACH = "untrained"


@pytest.fixture(scope="module")
def coach(untrained_model_path) -> PolicyInspector:
    return PolicyInspector(untrained_model_path)


def test_hint_play_is_the_most_likely_legal_card_play(coach):
    board = Board(seed=1)
    board.reset(seed=1)
    probs = coach.estimate(board, 0).probs

    card, _slot, zone = decode_action(board, 0, 1 + int(np.argmax(probs[1:])))
    assert card is not None and zone is not None
    assert hint_play(coach, board, 0) == (card, *board.zone_aim(0, card, zone))


@pytest.mark.parametrize("seed", REPORT_SEEDS[:2])
def test_the_baseline_is_the_coach_validation_match_at_epsilon_0(seed):
    record = play_hinted(HintSpec(seed, BASELINE, 0.0, RANDOM), RANDOM, {})
    ticks, board = list(match_ticks(MatchSpec(REPORT, seed, 0.0, RANDOM), RANDOM))[-1]

    assert (record["ticks"], record["winner"]) == (ticks, board.winner)
    assert record["followed"] == 0


def test_at_p_1_every_play_is_the_hint(coach):
    record = play_hinted(HintSpec(REPORT_SEEDS[0], COACH, 1.0, LOGIC), LOGIC, {COACH: coach}, max_steps=600)

    assert record["plays"] > 0
    assert record["followed"] == record["plays"]
    assert record["same_move"] <= record["same_card"] <= record["followed"]


@pytest.mark.parametrize("levels", [(0.0,), (1.5,), (0.5, 0.5)])
def test_config_rejects_bad_levels(levels, untrained_model_path):
    with pytest.raises(ValueError):
        HintCheckConfig(opponents={LOGIC: LOGIC}, coaches={COACH: untrained_model_path}, levels=levels)


def test_tiny_run_saves_valid_results(untrained_model_path, tmp_path):
    config = HintCheckConfig(
        opponents={LOGIC: LOGIC, RANDOM: RANDOM},
        coaches={COACH: untrained_model_path},
        report_seeds=REPORT_SEEDS[:2],
        levels=(1.0,),
        max_steps=300,
        bootstrap_resamples=50,
    )
    results = run_check(config)
    save_results(results, tmp_path)

    saved = json.loads((tmp_path / HINT_CHECK_RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert len(saved["matches"]["rows"]) == len(config.specs()) == 8
    baseline, hinted = saved["hints"][COACH]["0"], saved["hints"][COACH]["1"]
    assert baseline["matches"] == hinted["matches"] == 4
    assert baseline["paired_change"] == 0.0 and baseline["followed"] == 0
    assert hinted["followed"] == hinted["plays"] > 0
    assert set(hinted["by_opponent"]) == {LOGIC, RANDOM}


@pytest.mark.skipif(
    not (COMMITTED_RESULTS.is_file() and COACH_VALIDATION_RESULTS.is_file()), reason="no committed results"
)
def test_the_committed_baseline_is_the_coach_validation_at_epsilon_0():
    hints = json.loads(COMMITTED_RESULTS.read_text(encoding="utf-8"))["hints"]
    validation = json.loads(COACH_VALIDATION_RESULTS.read_text(encoding="utf-8"))

    expected = validation["manipulation_check"]["by_epsilon"]["0"]
    for levels in hints.values():
        assert (levels["0"]["matches"], levels["0"]["wins"]) == (expected["matches"], expected["wins"])
