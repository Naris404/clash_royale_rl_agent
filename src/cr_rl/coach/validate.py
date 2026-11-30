"""Coach validation: do move grades track how well a player actually plays?

A noisy human proxy (player 0) is LogicAgent whose every play is, with probability ε, swapped for
a uniformly random legal (card, zone) action. Each proxy move is graded by every coach model before it is
applied, with a copy of the real player 1 acting in the look-ahead; the raw signals (Placement advantage,
whether the policy would play it, its probability) are stored so any grade thresholds can be applied
afterwards. Calibration on the Selection seeds (ε = 0) sets each coach model's own thresholds (the values
behind `PLACEMENT_THRESHOLDS`); the Report seeds × ε levels × opponents measure:

- known groups: are LogicAgent moves graded above random ones (AUC)?
- dose response: does the mean match grade fall as ε rises, and does the win rate (manipulation check)?
- outcome: do grades separate won from lost matches, also within one (ε, opponent) stratum?

Usage:
  cr-rl-coach-validate --workers 5
  cr-rl-coach-validate --calibration-seeds 3 --report-seeds 4 --epsilons 0 0.5 1 --output /tmp/cv
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import platform
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from cr_rl.agents.logic import LogicAgent
from cr_rl.agents.rl import DEFAULT_MODEL_PATH, RandomAgent, RLAgent, load_compatible_model
from cr_rl.coach.evaluator import (
    GRADE_BEST,
    GRADE_BLUNDER,
    GRADE_GOOD,
    GRADE_INACCURACY,
    GRADE_SCORE,
    PLACEMENT_ROLLOUT_TICKS,
    CoachEngine,
    GradeThresholds,
    classify_grade,
    decode_action,
)
from cr_rl.coach.inference import PolicyInspector
from cr_rl.experiments.coach_accuracy import checkpoint_metadata
from cr_rl.game.board import Board
from cr_rl.game.decisions import ScheduledAgent
from cr_rl.paths import COACH_VALIDATION_DIR, COACH_VALIDATION_RESULTS_FILENAME, MODELS_DIR
from cr_rl.server.model_catalogue import CATALOGUE
from cr_rl.stats.metrics import (
    auc,
    bootstrap_intervals,
    fisher_interval,
    pearson,
    permutation_p_value,
    spearman,
    stratified_pair_accuracy,
    weighted_indices,
)
from cr_rl.training.matches import wilson_interval
from cr_rl.training.report import ENV_VERSION
from cr_rl.training.seeds import REPORT_SEEDS, SELECTION_SEEDS

logger = logging.getLogger(__name__)

MOVES_FILENAME = "moves.jsonl"  # per-move raw signals, next to results.json

LOGIC = "logic"  # LogicAgent
RANDOM = "random"  # RandomAgent: no policy at all, so the most varied matches
BOTS = (LOGIC, RANDOM)
KNOWN_MODELS = {
    "v2": DEFAULT_MODEL_PATH,
    "v3": MODELS_DIR / next(entry.filename for entry in CATALOGUE if entry.id == "v3"),
}
DEFAULT_OPPONENTS = (LOGIC, RANDOM, "v2", "v3")
DEFAULT_COACHES = ("v2", "v3")
DEFAULT_EPSILONS = (0.0, 0.25, 0.5, 0.75, 1.0)

CALIBRATION = "calibration"
REPORT = "report"
CALIBRATED = "calibrated"

# Calibrated thresholds are these Placement-advantage quantiles of the proxy's moves at ε = 0 on the Selection
# seeds: a blunder is as rare as the worst 10% of LogicAgent's placements. The quantiles were first chosen
# because, on the earlier ΔV signal, they reproduced the hand-set v2 thresholds −0.20 / −0.10
# (docs/rl-agent.md, Coach thresholds).
BLUNDER_QUANTILE = 0.10
INACCURACY_QUANTILE = 0.25
ADVANTAGE_PERCENTILES = (1, 5, 10, 20, 25, 50, 80, 90, 95, 99)

GRADES = (GRADE_BEST, GRADE_GOOD, GRADE_INACCURACY, GRADE_BLUNDER)
BOOTSTRAP_RESAMPLES = 2000
PERMUTATIONS = 10_000
STATS_SEED = 0  # fixed RNG seed of every bootstrap and permutation test


@dataclass(frozen=True, order=True)
class MatchSpec:
    """One match of the design; the field order is the order of the results."""

    phase: str  # CALIBRATION or REPORT
    seed: int
    epsilon: float
    opponent: str


@dataclass(frozen=True)
class ValidationConfig:
    opponents: dict[str, Path | str]  # name -> frozen model path, or a bot name from BOTS
    coaches: dict[str, Path]  # name -> coach model
    calibration_seeds: Sequence[int] = SELECTION_SEEDS
    report_seeds: Sequence[int] = REPORT_SEEDS
    epsilons: tuple[float, ...] = DEFAULT_EPSILONS
    max_steps: Optional[int] = None  # cut a match after this many ticks (smoke runs); None plays to the end
    workers: int = 1
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES
    permutations: int = PERMUTATIONS

    def __post_init__(self) -> None:
        if not self.coaches or not self.opponents:
            raise ValueError("at least one coach and one opponent are needed")
        if any(not 0.0 <= epsilon <= 1.0 for epsilon in self.epsilons):
            raise ValueError(f"every ε must be in [0, 1], got {self.epsilons}")
        if len(set(self.epsilons)) != len(self.epsilons):
            raise ValueError(f"ε levels must be unique, got {self.epsilons}")

    def specs(self) -> list[MatchSpec]:
        calibration = [
            MatchSpec(CALIBRATION, seed, 0.0, name) for seed in self.calibration_seeds for name in self.opponents
        ]
        report = [
            MatchSpec(REPORT, seed, float(epsilon), name)
            for seed in self.report_seeds
            for epsilon in self.epsilons
            for name in self.opponents
        ]
        return sorted(calibration + report)


# --- playing ---


@dataclass
class NoisyProxy:
    """LogicAgent whose plays are each replaced, with probability `epsilon`, by a random legal action.

    The replacement is drawn uniformly over the legal (card, zone) actions, so a card that fits more
    zones is drawn more often. Plays happen exactly when LogicAgent plays; only what is played changes.
    `rng` is separate from the Board's RNG, so the noise does not change the simulation itself.
    """

    epsilon: float
    rng: random.Random
    logic: LogicAgent = field(default_factory=LogicAgent)

    def decide(self, board: Board, player: int) -> Optional[tuple[tuple[str, float, float], bool]]:
        """(play, is_random), or None when LogicAgent does not play this tick."""
        play = self.logic._decide_play(board, player)
        if play is None:
            return None
        if self.rng.random() >= self.epsilon:
            return play, False
        actions = np.flatnonzero(board.valid_action_mask(player)[1:]) + 1
        if len(actions) == 0:
            return play, False
        card, _slot, zone = decode_action(board, player, self.rng.choice(actions.tolist()))
        assert card is not None and zone is not None
        aim = board.zone_aim(player, card, zone)
        assert aim is not None  # a legal action has an aim
        return (card, *aim), True


def noise_rng(seed: int, epsilon: float) -> random.Random:
    return random.Random(f"{seed}/{epsilon}")


def opponent_agent(opponent: Any, seed: int) -> Any:
    """Player 1 for a bot name or a frozen model, each played as in training or by the server.

    RandomAgent acts every tick and is seeded with the match seed, as in ClashRoyaleEnv; a frozen
    model is asked only at Decision points, like the server's RL Opponent.
    """
    if opponent == LOGIC:
        return LogicAgent()
    if opponent == RANDOM:
        return RandomAgent(seed=seed)
    return ScheduledAgent(RLAgent(model=opponent, deterministic=True))


def play_match(
    spec: MatchSpec, opponent: Any, coaches: dict[str, CoachEngine], max_steps: Optional[int] = None
) -> dict:
    """Play one match against a bot name or a frozen model; every proxy move is graded by every coach first."""
    board = Board(seed=spec.seed)
    board.reset(seed=spec.seed)
    proxy = NoisyProxy(spec.epsilon, noise_rng(spec.seed, spec.epsilon))
    player1 = opponent_agent(opponent, spec.seed)
    moves = []
    tick = 0
    while not board.done and (max_steps is None or tick < max_steps):
        tick += 1
        decision = proxy.decide(board, 0)
        if decision is not None:
            play, is_random = decision
            moves.append(_graded_move(board, play, is_random, tick, coaches, player1))
            board.set_pending_play(0, play)
        board.step(0, player1.choose_action(board, player=1))
    return {
        "phase": spec.phase,
        "seed": spec.seed,
        "epsilon": spec.epsilon,
        "opponent": spec.opponent,
        "winner": board.winner,
        "ticks": tick,
        "moves": moves,
    }


def _graded_move(
    board: Board,
    play: tuple[str, float, float],
    is_random: bool,
    tick: int,
    coaches: dict[str, CoachEngine],
    opponent: Any,
) -> dict:
    grades = {name: coach.grade_move(board, *play, player=0, opponent=opponent) for name, coach in coaches.items()}
    return {
        "tick": tick,
        "card": play[0],
        "zone": next(iter(grades.values())).zone,
        "random": is_random,
        "coach": {
            name: {
                "placement_advantage": grade.placement_advantage,
                "is_best": grade.grade == GRADE_BEST,
                "human_prob": grade.human_prob,
            }
            for name, grade in grades.items()
        },
    }


@dataclass
class _Worker:
    """What a worker process loads once: the opponents (bot names or models) and the coaches."""

    opponents: dict[str, Any]
    coaches: dict[str, CoachEngine]
    max_steps: Optional[int]


_worker: Optional[_Worker] = None


def load_model(path: Path) -> Any:
    model = load_compatible_model(path)
    if model is None:
        raise ValueError(f"{path} does not fit the current observation/action layout")
    return model


def _init_worker(opponents: dict[str, Path | str], coaches: dict[str, Path], max_steps: Optional[int]) -> None:
    import torch

    global _worker
    torch.set_num_threads(1)  # one thread per process, and the same arithmetic for any worker count
    paths = {path for path in (*coaches.values(), *opponents.values()) if isinstance(path, Path)}
    models = {path: load_model(path) for path in paths}
    _worker = _Worker(
        opponents={name: models.get(opponent, opponent) for name, opponent in opponents.items()},
        coaches={name: CoachEngine(PolicyInspector(model=models[path])) for name, path in coaches.items()},
        max_steps=max_steps,
    )


def _play_spec(spec: MatchSpec) -> dict:
    assert _worker is not None
    return play_match(spec, _worker.opponents[spec.opponent], _worker.coaches, _worker.max_steps)


def play_all(config: ValidationConfig) -> list[dict]:
    """Every match of the design, in spec order whatever the worker count."""
    global _worker
    specs = config.specs()
    init_args = (config.opponents, config.coaches, config.max_steps)
    if config.workers > 1:
        context = multiprocessing.get_context("spawn")
        with context.Pool(config.workers, initializer=_init_worker, initargs=init_args) as pool:
            records = collect_with_progress(pool.imap_unordered(_play_spec, specs), len(specs))
    else:
        import torch

        threads = torch.get_num_threads()
        _init_worker(*init_args)
        try:
            records = collect_with_progress(map(_play_spec, specs), len(specs))
        finally:
            _worker = None  # release the models
            torch.set_num_threads(threads)
    return sorted(records, key=_spec_key)


def collect_with_progress(records: Iterable[dict], total: int) -> list[dict]:
    """The finished match records, logging progress every 5% of the matches."""
    every = max(1, total // 20)
    collected = []
    for record in records:
        collected.append(record)
        if len(collected) % every == 0:
            logger.info("%d/%d matches", len(collected), total)
    return collected


def _spec_key(record: dict) -> MatchSpec:
    return MatchSpec(record["phase"], record["seed"], record["epsilon"], record["opponent"])


# --- calibration ---


def calibrate(advantages: np.ndarray) -> GradeThresholds:
    """Thresholds at the BLUNDER_QUANTILE and INACCURACY_QUANTILE of the proxy's Placement advantage."""
    if len(advantages) == 0:
        raise ValueError("no calibration move has a Placement advantage")
    return GradeThresholds(
        blunder=float(np.quantile(advantages, BLUNDER_QUANTILE)),
        inaccuracy=float(np.quantile(advantages, INACCURACY_QUANTILE)),
    )


def calibration_summary(matches: list[dict], coach: str) -> dict:
    moves = _Moves.collect(matches, coach)
    advantages = moves.advantage[~np.isnan(moves.advantage)]
    thresholds = calibrate(advantages)
    return {
        "moves": len(moves.advantage),
        "moves_with_advantage": len(advantages),
        "quantiles": {"blunder": BLUNDER_QUANTILE, "inaccuracy": INACCURACY_QUANTILE},
        "thresholds": _thresholds_dict(thresholds),
        "advantage_percentiles": {f"p{q}": float(np.percentile(advantages, q)) for q in ADVANTAGE_PERCENTILES},
    }


def _thresholds_dict(thresholds: GradeThresholds) -> dict[str, float]:
    return {"blunder": thresholds.blunder, "inaccuracy": thresholds.inaccuracy}


# --- analysis ---


@dataclass(frozen=True)
class _Moves:
    """One coach's raw signals of every move, flattened over the matches."""

    match: np.ndarray  # index of the move's match
    random: np.ndarray
    is_best: np.ndarray
    advantage: np.ndarray  # Placement advantage; NaN without one

    @classmethod
    def collect(cls, matches: list[dict], coach: str) -> _Moves:
        rows = [(index, move) for index, match in enumerate(matches) for move in match["moves"]]
        signals = [move["coach"][coach] for _, move in rows]
        return cls(
            match=np.array([index for index, _ in rows], dtype=int),
            random=np.array([move["random"] for _, move in rows], dtype=bool),
            is_best=np.array([signal["is_best"] for signal in signals], dtype=bool),
            advantage=np.array(
                [np.nan if s["placement_advantage"] is None else s["placement_advantage"] for s in signals], dtype=float
            ),
        )

    def grades(self, thresholds: GradeThresholds) -> np.ndarray:
        return np.array(
            [
                classify_grade(bool(best), None if np.isnan(value) else float(value), thresholds)
                for best, value in zip(self.is_best, self.advantage)
            ],
            dtype=object,
        )


@dataclass(frozen=True)
class _Design:
    """Match-level arrays of the Report matches."""

    epsilon: np.ndarray
    opponent: np.ndarray
    win: np.ndarray
    decisive: np.ndarray
    cells: np.ndarray  # (ε, opponent) stratum of each match

    @classmethod
    def of(cls, matches: list[dict]) -> _Design:
        epsilon = np.array([match["epsilon"] for match in matches], dtype=float)
        opponent = np.array([match["opponent"] for match in matches])
        winner = [match["winner"] for match in matches]
        return cls(
            epsilon=epsilon,
            opponent=opponent,
            win=np.array([w == 0 for w in winner], dtype=bool),
            decisive=np.array([w is not None for w in winner], dtype=bool),
            cells=np.array([f"{e:g}/{o}" for e, o in zip(epsilon, opponent)]),
        )

    @property
    def mixed(self) -> np.ndarray:
        """Matches with both LogicAgent and random moves expected."""
        return (self.epsilon > 0) & (self.epsilon < 1)


def _epsilon_key(epsilon: float) -> str:
    return f"{epsilon:g}"


def _distribution(grades: np.ndarray) -> dict[str, float]:
    total = len(grades)
    return {grade: float(np.sum(grades == grade) / total) if total else 0.0 for grade in GRADES}


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> Optional[float]:
    total = weights.sum()
    return float(values @ weights / total) if total else None


def match_scores(moves: _Moves, scores: np.ndarray, matches: int) -> np.ndarray:
    """Mean move score of each match; NaN for a match without graded moves."""
    counts = np.bincount(moves.match, minlength=matches)
    sums = np.bincount(moves.match, weights=scores, minlength=matches)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def known_groups_advantage(moves: _Moves, design: _Design, config: ValidationConfig) -> dict:
    """Threshold-free check: are LogicAgent moves' Placement advantages above random moves'?"""
    inside = design.mixed[moves.match] & ~np.isnan(moves.advantage)
    logic, values, owner = ~moves.random[inside], moves.advantage[inside], moves.match[inside]
    intervals, kept = bootstrap_intervals(
        {"auc": lambda w: auc(values, logic, w[owner])}, design.cells, config.bootstrap_resamples, STATS_SEED
    )
    return {
        "auc": auc(values, logic),
        "ci": intervals["auc"],
        "bootstrap_resamples_kept": kept["auc"],
        "logic_moves": int(logic.sum()),
        "random_moves": int((~logic).sum()),
    }


def threshold_metrics(
    moves: _Moves, design: _Design, thresholds: GradeThresholds, config: ValidationConfig
) -> dict:
    """Known groups, dose response and outcome metrics of one coach under one threshold set."""
    grades = moves.grades(thresholds)
    scores = np.array([GRADE_SCORE[grade] for grade in grades])
    mean = match_scores(moves, scores, len(design.epsilon))
    scored = ~np.isnan(mean)
    mean0 = np.nan_to_num(mean)
    inside = design.mixed[moves.match]
    logic, owner = ~moves.random[inside], moves.match[inside]
    outcome = scored & design.decisive
    at_level = {_epsilon_key(level): scored & (design.epsilon == level) for level in np.unique(design.epsilon)}
    baseline = outcome & (design.epsilon == 0)
    at_baseline = {str(name): baseline & (design.opponent == name) for name in np.unique(design.opponent)}

    def spearman_of(weights: np.ndarray) -> Optional[float]:
        drawn = weighted_indices(weights * scored)
        return spearman(design.epsilon[drawn], mean[drawn])

    statistics: dict[str, Callable[[np.ndarray], Optional[float]]] = {
        "auc": lambda w: auc(scores[inside], logic, w[owner]),
        "spearman": spearman_of,
        "pairs": lambda w: stratified_pair_accuracy(
            mean0[outcome], design.win[outcome], design.cells[outcome], w[outcome]
        ),
    }
    for key, mask in at_level.items():
        statistics[key] = lambda w, m=mask: _weighted_mean(mean0[m], w[m])
    intervals, kept = bootstrap_intervals(statistics, design.cells, config.bootstrap_resamples, STATS_SEED)

    win, score = design.win[outcome], mean0[outcome]
    r = pearson(score, win.astype(float))
    return {
        "thresholds": _thresholds_dict(thresholds),
        "known_groups": {
            "auc": auc(scores[inside], logic),
            "ci": intervals["auc"],
            "grade_distribution": {
                "logic": _distribution(grades[inside][logic]),
                "random": _distribution(grades[inside][~logic]),
            },
        },
        "dose_response": {
            "mean_score": {
                key: {
                    "mean": float(mean0[mask].mean()) if mask.any() else None,
                    "ci": intervals[key],
                    "matches": int(mask.sum()),
                }
                for key, mask in at_level.items()
            },
            "spearman": spearman(design.epsilon[scored], mean[scored]),
            "spearman_ci": intervals["spearman"],
        },
        "outcome": {
            "decisive_matches": int(outcome.sum()),
            "point_biserial": r,
            "point_biserial_ci": fisher_interval(r, int(outcome.sum())) if r is not None else None,
            "permutation_p": permutation_p_value(score, win.astype(float), config.permutations, STATS_SEED),
            "stratified_pair_accuracy": stratified_pair_accuracy(score, win, design.cells[outcome]),
            "stratified_pair_accuracy_ci": intervals["pairs"],
            "pair_accuracy_epsilon_0": {name: auc(mean0[mask], design.win[mask]) for name, mask in at_baseline.items()},
        },
        "grade_distribution_epsilon_0": _distribution(grades[design.epsilon[moves.match] == 0]),
        "bootstrap_resamples_kept": kept,
    }


def win_rates(matches: list[dict]) -> dict:
    """Win rate with its Wilson interval per ε, pooled and per opponent: the manipulation check."""

    def rate(group: list[dict]) -> dict:
        wins = sum(match["winner"] == 0 for match in group)
        losses = sum(match["winner"] == 1 for match in group)
        return {
            "matches": len(group),
            "wins": wins,
            "losses": losses,
            "draws": len(group) - wins - losses,
            "win_rate": wins / len(group),
            "ci": list(wilson_interval(wins, len(group))),
        }

    levels = sorted({match["epsilon"] for match in matches})
    opponents = sorted({match["opponent"] for match in matches})
    return {
        "by_epsilon": {_epsilon_key(e): rate([m for m in matches if m["epsilon"] == e]) for e in levels},
        "by_opponent": {
            name: {
                _epsilon_key(e): rate([m for m in matches if m["epsilon"] == e and m["opponent"] == name])
                for e in levels
            }
            for name in opponents
        },
    }


def analyse_coach(report: list[dict], coach: str, calibrated: GradeThresholds, config: ValidationConfig) -> dict:
    moves = _Moves.collect(report, coach)
    design = _Design.of(report)
    return {
        "known_groups_advantage": known_groups_advantage(moves, design, config),
        CALIBRATED: threshold_metrics(moves, design, calibrated, config),
    }


# --- driver ---


def run_validation(config: ValidationConfig) -> tuple[dict, list[dict]]:
    """Play the design, then calibrate and measure; returns (results, match records)."""
    records = play_all(config)
    return analyse(config, records), records


def analyse(config: ValidationConfig, records: list[dict]) -> dict:
    """Calibrate each coach on the calibration matches and measure it on the Report matches."""
    calibration_matches = [record for record in records if record["phase"] == CALIBRATION]
    report = [record for record in records if record["phase"] == REPORT]
    calibration = {coach: calibration_summary(calibration_matches, coach) for coach in config.coaches}
    thresholds = {coach: GradeThresholds(**summary["thresholds"]) for coach, summary in calibration.items()}
    return {
        "experiment": "coach_validation",
        "schema_version": 3,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform()},
        "settings": _settings(config),
        "checkpoint_metadata": {
            name: checkpoint_metadata(path)
            for name, path in {**config.opponents, **config.coaches}.items()
            if isinstance(path, Path)
        },
        "matches_without_moves": {
            phase: sum(not record["moves"] for record in records if record["phase"] == phase)
            for phase in (CALIBRATION, REPORT)
        },
        "calibration": calibration,
        "manipulation_check": win_rates(report),
        "metrics": {coach: analyse_coach(report, coach, thresholds[coach], config) for coach in config.coaches},
        "matches": match_table(records, thresholds),
    }


def _settings(config: ValidationConfig) -> dict:
    return {
        "env_version": ENV_VERSION,
        "calibration_seeds": _seed_range(config.calibration_seeds),
        "report_seeds": _seed_range(config.report_seeds),
        "epsilons": [float(epsilon) for epsilon in config.epsilons],
        "opponents": {name: str(opponent) for name, opponent in config.opponents.items()},
        "coaches": {name: str(path) for name, path in config.coaches.items()},
        "max_steps": config.max_steps,
        "bootstrap_resamples": config.bootstrap_resamples,
        "permutations": config.permutations,
        "stats_seed": STATS_SEED,
        "calibration_quantiles": {"blunder": BLUNDER_QUANTILE, "inaccuracy": INACCURACY_QUANTILE},
        "rollout_ticks": PLACEMENT_ROLLOUT_TICKS,
    }


def _seed_range(seeds: Sequence[int]) -> dict:
    return {"first": seeds[0], "count": len(seeds)} if len(seeds) else {"first": None, "count": 0}


def match_table(records: list[dict], thresholds: dict[str, GradeThresholds]) -> dict:
    """One row per match with each coach's mean move score under its calibrated thresholds."""
    scores = {}
    for coach, calibrated in thresholds.items():
        moves = _Moves.collect(records, coach)
        values = np.array([GRADE_SCORE[grade] for grade in moves.grades(calibrated)])
        scores[coach] = match_scores(moves, values, len(records))
    rows = [
        [
            record["phase"],
            record["seed"],
            record["epsilon"],
            record["opponent"],
            record["winner"],
            len(record["moves"]),
            sum(move["random"] for move in record["moves"]),
            *(_rounded(scores[coach][i]) for coach in thresholds),
        ]
        for i, record in enumerate(records)
    ]
    columns = ["phase", "seed", "epsilon", "opponent", "winner", "moves", "random_moves"]
    return {"columns": columns + [f"{coach}/{CALIBRATED}" for coach in thresholds], "rows": rows}


def _rounded(score: float) -> Optional[float]:
    return None if np.isnan(score) else round(float(score), 4)


def save_results(results: dict, records: list[dict], output: Path) -> None:
    """results.json, and every move with its match in moves.jsonl."""
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    (output / COACH_VALIDATION_RESULTS_FILENAME).write_text(text, encoding="utf-8")
    with (output / MOVES_FILENAME).open("w", encoding="utf-8") as stream:
        for record in records:
            match = {key: record[key] for key in ("phase", "seed", "epsilon", "opponent", "winner")}
            for move in record["moves"]:
                stream.write(json.dumps({**match, **move}, allow_nan=False) + "\n")


def _interval(bounds: Optional[list[float]], fmt: str = ".3f") -> str:
    return f"[{bounds[0]:{fmt}}, {bounds[1]:{fmt}}]" if bounds else "[n/a]"


def _number(value: Optional[float], fmt: str = ".3f") -> str:
    return "n/a" if value is None else f"{value:{fmt}}"


def summary_lines(results: dict) -> list[str]:
    report = [row for row in results["matches"]["rows"] if row[0] == REPORT]
    lines = [
        f"Matches: {len(results['matches']['rows']) - len(report)} calibration, {len(report)} report "
        f"(without graded moves: {results['matches_without_moves']})",
        "Win rate by eps: " + ", ".join(
            f"{eps} {_number(rate['win_rate'], '.1%')} {_interval(rate['ci'], '.1%')}"
            for eps, rate in results["manipulation_check"]["by_epsilon"].items()
        ),
    ]
    for coach, metrics in results["metrics"].items():
        thresholds = results["calibration"][coach]["thresholds"]
        median = results["calibration"][coach]["advantage_percentiles"]["p50"]
        advantage = metrics["known_groups_advantage"]
        lines.append(
            f"Coach {coach}: calibrated blunder {thresholds['blunder']:+.4f}, inaccuracy "
            f"{thresholds['inaccuracy']:+.4f} (advantage p50 {median:+.4f}); "
            f"advantage AUC logic > random {_number(advantage['auc'])} {_interval(advantage['ci'])}"
        )
        known, dose, outcome = (metrics[CALIBRATED][key] for key in ("known_groups", "dose_response", "outcome"))
        means = " ".join(f"{eps}:{_number(level['mean'])}" for eps, level in dose["mean_score"].items())
        baseline = " ".join(
            f"{opponent}:{_number(value, '.1%')}" for opponent, value in outcome["pair_accuracy_epsilon_0"].items()
        )
        lines.append(
            f"  grade AUC {_number(known['auc'])} {_interval(known['ci'])}; "
            f"mean score by eps {means}; Spearman rho {_number(dose['spearman'])} {_interval(dose['spearman_ci'])}"
        )
        lines.append(
            f"  r_pb {_number(outcome['point_biserial'])} {_interval(outcome['point_biserial_ci'])} "
            f"p={_number(outcome['permutation_p'], '.4f')}; stratified pair accuracy "
            f"{_number(outcome['stratified_pair_accuracy'], '.1%')} "
            f"{_interval(outcome['stratified_pair_accuracy_ci'], '.1%')}; eps=0 pair accuracy {baseline}"
        )
    return lines


def _model_entry(text: str) -> tuple[str, Path | str]:
    """A bot name (logic, random), a known model name (v2, v3) or NAME=PATH."""
    if text in BOTS:
        return text, text
    if text in KNOWN_MODELS:
        return text, KNOWN_MODELS[text]
    name, separator, path = text.partition("=")
    if not separator or not name or not path:
        expected = ", ".join([*BOTS, *KNOWN_MODELS])
        raise argparse.ArgumentTypeError(f"expected {expected} or NAME=PATH, got {text!r}")
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Coach validation with a noisy LogicAgent proxy")
    parser.add_argument(
        "--opponents", nargs="+", type=_model_entry, default=[_model_entry(o) for o in DEFAULT_OPPONENTS],
        metavar="OPPONENT", help="logic, random, v2, v3 or NAME=PATH (default: all four)",
    )
    parser.add_argument(
        "--coaches", nargs="+", type=_model_entry, default=[_model_entry(c) for c in DEFAULT_COACHES],
        metavar="COACH", help="v2, v3 or NAME=PATH (default: v2 v3)",
    )
    parser.add_argument("--calibration-seeds", type=int, default=len(SELECTION_SEEDS), help="first N Selection seeds")
    parser.add_argument("--report-seeds", type=int, default=len(REPORT_SEEDS), help="first N Report seeds")
    parser.add_argument("--epsilons", nargs="+", type=float, default=list(DEFAULT_EPSILONS))
    parser.add_argument("--max-steps", type=int, default=None, help="cut each match after N ticks (smoke runs)")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES, help="bootstrap resamples")
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=COACH_VALIDATION_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if any(not isinstance(path, Path) for _, path in args.coaches):
        parser.error("a coach needs a model")
    try:
        config = ValidationConfig(
            opponents=dict(args.opponents),
            coaches=dict(args.coaches),
            calibration_seeds=SELECTION_SEEDS[: args.calibration_seeds],
            report_seeds=REPORT_SEEDS[: args.report_seeds],
            epsilons=tuple(args.epsilons),
            max_steps=args.max_steps,
            workers=args.workers,
            bootstrap_resamples=args.bootstrap,
            permutations=args.permutations,
        )
    except ValueError as error:
        parser.error(str(error))
    results, records = run_validation(config)
    save_results(results, records, args.output)
    print("\n".join(summary_lines(results)))
    print(f"Saved: {args.output / COACH_VALIDATION_RESULTS_FILENAME}")


if __name__ == "__main__":
    main()
