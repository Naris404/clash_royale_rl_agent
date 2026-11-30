"""Hint check: does a player who follows the Coach's Hints win more matches?

A **Hinted proxy** (player 0) is `LogicAgent` that, whenever it plays, plays the Coach's Hint instead with
probability p: the Coach model's most likely legal card play. Noop is excluded because the timing stays
LogicAgent's, as in the Coach validation's Noisy proxy, so p = 0 is exactly that design's ε = 0 match.
Every Report seed is played against every opponent once at p = 0 (the baseline) and once per Coach model and
p > 0. The follow draws use their own RNG, the same for every Coach model, so the models differ only in
their Hints. Per Coach model and p the check reports the win rate, its paired change against the baseline
(per seed, bootstrapped over seeds), the win rate per opponent, and how often the Hint matched LogicAgent's
own card or move.

Usage:
  cr-rl-hint-check --workers 6
  cr-rl-hint-check --report-seeds 3 --levels 1 --opponents logic random --output /tmp/hint-check
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from cr_rl.agents.logic import LogicAgent
from cr_rl.coach.evaluator import decode_action, nearest_zone
from cr_rl.coach.inference import PolicyInspector
from cr_rl.coach.validate import (
    BOOTSTRAP_RESAMPLES,
    DEFAULT_COACHES,
    DEFAULT_OPPONENTS,
    KNOWN_MODELS,
    STATS_SEED,
    collect_with_progress,
    opponent_agent,
)
from cr_rl.experiments.coach_accuracy import checkpoint_metadata
from cr_rl.experiments.eval_bar_check import match_workers
from cr_rl.game.board import Board
from cr_rl.paths import HINT_CHECK_DIR, HINT_CHECK_RESULTS_FILENAME
from cr_rl.stats.metrics import CI_PERCENTILES
from cr_rl.training.matches import wilson_interval
from cr_rl.training.report import ENV_VERSION
from cr_rl.training.seeds import REPORT_SEEDS

logger = logging.getLogger(__name__)

Play = tuple[str, float, float]

BASELINE = "none"  # the Coach model of the p = 0 matches: no Hint is followed
DEFAULT_LEVELS = (0.25, 0.5, 0.75, 1.0)  # the follow probabilities p > 0; p = 0 is always played
NOOP = 0  # the action index of noop


@dataclass(frozen=True, order=True)
class HintSpec:
    """One match of the design; the field order is the order of the results."""

    seed: int
    coach: str  # the Coach model whose Hints are followed, or BASELINE
    p: float
    opponent: str


@dataclass(frozen=True)
class HintCheckConfig:
    opponents: dict[str, Path | str]  # name -> frozen model path, or a bot name
    coaches: dict[str, Path]  # name -> Coach model
    report_seeds: Sequence[int] = REPORT_SEEDS
    levels: tuple[float, ...] = DEFAULT_LEVELS
    max_steps: Optional[int] = None  # cut a match after this many ticks (smoke runs: a cut match is a draw)
    workers: int = 1
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES

    def __post_init__(self) -> None:
        if not self.coaches or not self.opponents or not len(self.report_seeds):
            raise ValueError("at least one coach, one opponent and one seed are needed")
        if any(not 0.0 < p <= 1.0 for p in self.levels) or len(set(self.levels)) != len(self.levels):
            raise ValueError(f"the levels p must be unique and in (0, 1], got {self.levels}")

    def specs(self) -> list[HintSpec]:
        baseline = [HintSpec(seed, BASELINE, 0.0, name) for seed in self.report_seeds for name in self.opponents]
        hinted = [
            HintSpec(seed, coach, float(p), name)
            for seed in self.report_seeds
            for coach in self.coaches
            for p in self.levels
            for name in self.opponents
        ]
        return sorted(baseline + hinted)


# --- playing ---


def hint_play(inspector: PolicyInspector, board: Board, player: int) -> Optional[Play]:
    """The Coach's Hint as a play: the policy's most likely legal card play (noop excluded); None without one."""
    estimate = inspector.estimate(board, player)
    if estimate is None:
        return None
    probs = estimate.probs.copy()
    probs[NOOP] = 0.0
    if probs.max() <= 0:
        return None
    card, _slot, zone = decode_action(board, player, int(np.argmax(probs)))
    aim = board.zone_aim(player, card, zone) if card is not None and zone is not None else None
    return None if card is None or aim is None else (card, *aim)


@dataclass
class HintedProxy:
    """LogicAgent whose plays are each replaced, with probability `p`, by the Coach's Hint.

    Plays happen exactly when LogicAgent plays; `rng` draws once per play, separate from the Board's RNG.
    """

    p: float
    rng: random.Random
    coach: Optional[PolicyInspector]  # None: never follows (the baseline)
    logic: LogicAgent = field(default_factory=LogicAgent)

    def decide(self, board: Board, player: int) -> Optional[tuple[Play, Optional[Play]]]:
        """(LogicAgent's play, the Hint played instead or None), or None when LogicAgent does not play this tick."""
        play = self.logic._decide_play(board, player)
        if play is None:
            return None
        if self.rng.random() < self.p and self.coach is not None:
            return play, hint_play(self.coach, board, player)
        return play, None


def hint_rng(seed: int, p: float) -> random.Random:
    return random.Random(f"{seed}/hint/{p}")


def play_hinted(
    spec: HintSpec, opponent: Any, coaches: dict[str, PolicyInspector], max_steps: Optional[int] = None
) -> dict:
    """Play one match of the Hinted proxy against a bot name or a frozen model."""
    board = Board(seed=spec.seed)
    board.reset(seed=spec.seed)
    proxy = HintedProxy(spec.p, hint_rng(spec.seed, spec.p), coaches.get(spec.coach))
    player1 = opponent_agent(opponent, spec.seed)
    plays = followed = same_card = same_move = 0
    tick = 0
    while not board.done and (max_steps is None or tick < max_steps):
        tick += 1
        decision = proxy.decide(board, 0)
        if decision is not None:
            play, hint = decision
            plays += 1
            if hint is not None:
                followed += 1
                if hint[0] == play[0]:
                    same_card += 1
                    same_move += nearest_zone(board, 0, *hint) == nearest_zone(board, 0, *play)
                play = hint
            board.set_pending_play(0, play)
        board.step(0, player1.choose_action(board, player=1))
    return {
        "seed": spec.seed,
        "coach": spec.coach,
        "p": spec.p,
        "opponent": spec.opponent,
        "winner": board.winner,
        "ticks": tick,
        "plays": plays,
        "followed": followed,
        "same_card": same_card,
        "same_move": same_move,
    }


def play_all(config: HintCheckConfig) -> list[dict]:
    """Every match of the design, in spec order whatever the worker count."""
    specs = config.specs()
    with match_workers(config.opponents, config.coaches, config.max_steps, config.workers) as run:
        return collect_with_progress(run(play_hinted, specs), len(specs))


# --- analysis ---


def _win(record: dict) -> float:
    return float(record["winner"] == 0)


def win_rate(group: list[dict]) -> dict:
    wins = sum(record["winner"] == 0 for record in group)
    losses = sum(record["winner"] == 1 for record in group)
    return {
        "matches": len(group),
        "wins": wins,
        "losses": losses,
        "draws": len(group) - wins - losses,
        "win_rate": wins / len(group),
        "ci": list(wilson_interval(wins, len(group))),
    }


def paired_change(
    group: list[dict], baseline: dict[tuple[int, str], dict], rng: np.random.Generator, resamples: int
) -> tuple[float, list[float]]:
    """Mean over seeds of each seed's mean win change against its baseline matches, with a seed bootstrap interval."""
    changes: dict[int, list[float]] = {}
    for record in group:
        reference = baseline[record["seed"], record["opponent"]]
        changes.setdefault(record["seed"], []).append(_win(record) - _win(reference))
    per_seed = np.array([np.mean(changes[seed]) for seed in sorted(changes)])
    boot = [rng.choice(per_seed, len(per_seed)).mean() for _ in range(resamples)]
    return float(per_seed.mean()), [float(bound) for bound in np.percentile(boot, CI_PERCENTILES)]


def level_summary(
    group: list[dict], baseline: dict[tuple[int, str], dict], rng: np.random.Generator, resamples: int
) -> dict:
    change, interval = paired_change(group, baseline, rng, resamples)
    followed = sum(record["followed"] for record in group)
    opponents = sorted({record["opponent"] for record in group})
    return {
        **win_rate(group),
        "paired_change": change,
        "paired_change_ci": interval,
        "by_opponent": {name: win_rate([r for r in group if r["opponent"] == name]) for name in opponents},
        "plays": sum(record["plays"] for record in group),
        "followed": followed,
        # of the followed Hints, how many were LogicAgent's own card, and its own card in the same zone
        "same_card": sum(record["same_card"] for record in group) / followed if followed else None,
        "same_move": sum(record["same_move"] for record in group) / followed if followed else None,
    }


def _level_key(p: float) -> str:
    return f"{p:g}"


def analyse(config: HintCheckConfig, records: list[dict]) -> dict:
    """Per Coach model, every level's summary; p = 0 is the shared baseline."""
    baseline_records = [record for record in records if record["coach"] == BASELINE]
    baseline = {(record["seed"], record["opponent"]): record for record in baseline_records}
    rng = np.random.default_rng(STATS_SEED)  # one stream, in coach then level order
    hints = {}
    for coach in config.coaches:
        groups = {0.0: baseline_records}
        groups.update({p: [r for r in records if r["coach"] == coach and r["p"] == p] for p in config.levels})
        hints[coach] = {
            _level_key(p): level_summary(group, baseline, rng, config.bootstrap_resamples)
            for p, group in groups.items()
        }
    return {
        "experiment": "hint_check",
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform()},
        "settings": _settings(config),
        "checkpoint_metadata": {
            name: checkpoint_metadata(path)
            for name, path in {**config.opponents, **config.coaches}.items()
            if isinstance(path, Path)
        },
        "hints": hints,
        "matches": match_table(records),
    }


def _settings(config: HintCheckConfig) -> dict:
    return {
        "env_version": ENV_VERSION,
        "report_seeds": {"first": config.report_seeds[0], "count": len(config.report_seeds)},
        "levels": [0.0, *(float(p) for p in config.levels)],
        "opponents": {name: str(opponent) for name, opponent in config.opponents.items()},
        "coaches": {name: str(path) for name, path in config.coaches.items()},
        "max_steps": config.max_steps,
        "bootstrap_resamples": config.bootstrap_resamples,
        "stats_seed": STATS_SEED,
    }


MATCH_COLUMNS = ("seed", "coach", "p", "opponent", "winner", "ticks", "plays", "followed", "same_card", "same_move")


def match_table(records: list[dict]) -> dict:
    return {"columns": list(MATCH_COLUMNS), "rows": [[record[c] for c in MATCH_COLUMNS] for record in records]}


def run_check(config: HintCheckConfig) -> dict:
    """Play the design, then measure."""
    return analyse(config, play_all(config))


def save_results(results: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    (output / HINT_CHECK_RESULTS_FILENAME).write_text(text, encoding="utf-8")


def summary_lines(results: dict) -> list[str]:
    lines = []
    for coach, levels in results["hints"].items():
        lines.append(f"Hints from {coach}: win rate [95% CI] | paired change [95% CI] | per opponent | same card / move")
        for p, entry in levels.items():
            low, high = entry["ci"]
            change_low, change_high = entry["paired_change_ci"]
            opponents = " ".join(f"{name} {rate['win_rate']:.1%}" for name, rate in entry["by_opponent"].items())
            agreement = "" if entry["same_card"] is None else f" | {entry['same_card']:.0%} / {entry['same_move']:.0%}"
            lines.append(
                f"  p={p:<4} {entry['win_rate']:.1%} [{low:.1%}, {high:.1%}] | {entry['paired_change']:+.1%} "
                f"[{change_low:+.1%}, {change_high:+.1%}] | {opponents}{agreement}"
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Hint check: a LogicAgent that follows the Coach's Hints")
    parser.add_argument("--opponents", nargs="+", choices=DEFAULT_OPPONENTS, default=list(DEFAULT_OPPONENTS))
    parser.add_argument("--coaches", nargs="+", choices=DEFAULT_COACHES, default=list(DEFAULT_COACHES))
    parser.add_argument("--report-seeds", type=int, default=len(REPORT_SEEDS), help="first N Report seeds")
    parser.add_argument(
        "--levels", nargs="+", type=float, default=list(DEFAULT_LEVELS), help="follow probabilities p > 0"
    )
    parser.add_argument("--max-steps", type=int, default=None, help="cut each match after N ticks (smoke runs)")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES, help="bootstrap resamples")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=HINT_CHECK_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        config = HintCheckConfig(
            opponents={name: KNOWN_MODELS.get(name, name) for name in args.opponents},
            coaches={name: KNOWN_MODELS[name] for name in args.coaches},
            report_seeds=REPORT_SEEDS[: args.report_seeds],
            levels=tuple(args.levels),
            max_steps=args.max_steps,
            workers=args.workers,
            bootstrap_resamples=args.bootstrap,
        )
    except ValueError as error:
        parser.error(str(error))
    results = run_check(config)
    save_results(results, args.output)
    print("\n".join(summary_lines(results)))
    print(f"Saved: {args.output / HINT_CHECK_RESULTS_FILENAME}")


if __name__ == "__main__":
    main()
