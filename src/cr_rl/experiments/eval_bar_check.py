"""Eval bar check: does the Evaluation bar predict the winner, and how well does its win chance match reality?

The Noisy proxy of the Coach validation (player 0, `cr_rl.coach.validate`) plays every (seed, ε, opponent)
of the design while every Critic is read every 0.5 s (the server's hint cadence). Per Critic the signals are:

- the old bar: the running min-max of V(s) from player 0's view over the match so far (web `normalizedValue`);
- raw V(s) from player 0's view;
- the advantage A = V(s, P0 view) − V(s, P1 view) the app now shows (`cr_rl.coach.eval_bar.advantage`);
- next to the Critic-free tower-HP difference and crowns first, tower HP as the tiebreak.

Measured on the Report seeds: within-(ε, opponent) pair accuracy over match time, paired differences, the
out-of-fold increment of A and raw V over tower HP + crowns, A on the fresh board, a role-swap antisymmetry
check and a lane-flip check. The map σ(k·A) (and variants with an intercept or time) is fitted on the
Selection seeds and its calibration measured on the Report seeds.

Usage:
  cr-rl-eval-bar --workers 12
  cr-rl-eval-bar --selection-seeds 2 --report-seeds 3 --epsilons 0 --output /tmp/eval-bar
  cr-rl-eval-bar --plots-only
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import multiprocessing
import platform
import sys
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from cr_rl.coach.eval_bar import EVAL_BAR_SLOPE, advantage
from cr_rl.coach.evaluator import HINT_EVERY_TICKS
from cr_rl.coach.inference import PolicyInspector
from cr_rl.coach.validate import (
    BOOTSTRAP_RESAMPLES,
    DEFAULT_COACHES,
    DEFAULT_EPSILONS,
    DEFAULT_OPPONENTS,
    KNOWN_MODELS,
    LOGIC,
    RANDOM,
    REPORT,
    STATS_SEED,
    MatchSpec,
    NoisyProxy,
    collect_with_progress,
    load_model,
    noise_rng,
    opponent_agent,
)
from cr_rl.experiments.coach_accuracy import checkpoint_metadata
from cr_rl.game.board import ARENA_LENGTH, ARENA_WIDTH, REGULATION_TIME, TICK_DT, Board
from cr_rl.game.cards import cards_dic
from cr_rl.paths import EVAL_BAR_DIR, EVAL_BAR_RESULTS_FILENAME
from cr_rl.stats.metrics import (
    StratifiedPairs,
    bootstrap_intervals,
    fit_logistic,
    logistic,
    pearson,
    reliability,
    reliability_statistics,
)
from cr_rl.training.report import ENV_VERSION
from cr_rl.training.seeds import REPORT_SEEDS, SELECTION_SEEDS

logger = logging.getLogger(__name__)

TRACES_FILENAME = "traces.jsonl"  # every match's samples, next to results.json (gitignored)
FIGURES_DIRNAME = "figures"

SELECTION = "selection"  # the phase whose matches fit the map
TICKS_PER_SECOND = round(1 / TICK_DT)
CHECKPOINTS = (15, 30, 60, 90, 120, 150, 180, 210, 240, 270)  # seconds of match time; plus END
END = "end"  # the last sample of a match
MIN_CHECKPOINT_MATCHES = 50  # a checkpoint with fewer decisive running matches is left out
START_TICKS = 5 * TICKS_PER_SECOND  # "the first 5 s" of the start check
START_ROUNDING = 3  # decimals of the first-5-s values kept for the start figure

CROWN_WEIGHT = 1e5  # crowns first, tower HP as the tiebreak (a lexicographic score)
HP_SCALE = 1e4  # tower HP enters the logistic models in units of 10,000 HP

INCREMENT_CHECKPOINTS = (30, 60, 90, 120, 150, 180)
FOLDS = 5  # out-of-fold folds of the increment test, by seed % FOLDS

MAP_EVERY_TICKS = 5 * TICKS_PER_SECOND  # the map is fitted on a sample every 5 s of every decisive match
TIME_CAP = 270.0  # τ = min(t, TIME_CAP) / TIME_UNIT in the time-dependent maps
TIME_UNIT = 180.0
RELIABILITY_BINS = 10
SLOPE = "k"  # σ(k·A): the map the app uses
MAP_KINDS = (SLOPE, "b+k", "k+k_t", "b+b_t+k+k_t")

# Role-swap check: boards every 25 s of these Report matches, (seed index, ε, opponent).
ANTISYMMETRY_MATCHES = ((0, 0.0, LOGIC), (5, 0.5, "v3"), (10, 1.0, RANDOM), (20, 0.25, "v2"))
ANTISYMMETRY_EVERY_TICKS = 25 * TICKS_PER_SECOND
LANE_FLIP_MATCHES = 20  # random Report matches (RNG seeded with STATS_SEED), a board every 10 s
LANE_FLIP_EVERY_TICKS = 10 * TICKS_PER_SECOND
EXAMPLE_MIN_DEFICIT = 500.0  # tower HP player 0 trails by at some point in the example match


@dataclass(frozen=True)
class EvalBarConfig:
    opponents: dict[str, Path | str]  # name -> frozen model path, or a bot name
    coaches: dict[str, Path]  # name -> Critic model
    selection_seeds: Sequence[int] = SELECTION_SEEDS
    report_seeds: Sequence[int] = REPORT_SEEDS
    epsilons: tuple[float, ...] = DEFAULT_EPSILONS
    max_steps: Optional[int] = None  # cut a match after this many ticks (smoke checks: a cut match is a draw)
    workers: int = 1
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES
    min_checkpoint_matches: int = MIN_CHECKPOINT_MATCHES
    lane_flip_matches: int = LANE_FLIP_MATCHES

    def __post_init__(self) -> None:
        if not self.coaches or not self.opponents:
            raise ValueError("at least one coach and one opponent are needed")
        if any(not 0.0 <= epsilon <= 1.0 for epsilon in self.epsilons):
            raise ValueError(f"every ε must be in [0, 1], got {self.epsilons}")

    def specs(self) -> list[MatchSpec]:
        phases = ((SELECTION, self.selection_seeds), (REPORT, self.report_seeds))
        return sorted(
            MatchSpec(phase, seed, float(epsilon), name)
            for phase, seeds in phases
            for seed in seeds
            for epsilon in self.epsilons
            for name in self.opponents
        )

    def antisymmetry_specs(self) -> list[MatchSpec]:
        return [
            MatchSpec(REPORT, self.report_seeds[index], epsilon, name)
            for index, epsilon, name in ANTISYMMETRY_MATCHES
            if index < len(self.report_seeds) and name in self.opponents
        ]

    def lane_flip_specs(self) -> list[MatchSpec]:
        rng = np.random.default_rng(STATS_SEED)
        epsilons, names = [float(e) for e in self.epsilons], list(self.opponents)
        return [
            MatchSpec(
                REPORT,
                int(self.report_seeds[rng.integers(len(self.report_seeds))]),
                float(rng.choice(epsilons)),
                str(rng.choice(names)),
            )
            for _ in range(self.lane_flip_matches)
        ]


# --- playing ---


def match_ticks(spec: MatchSpec, opponent: Any, max_steps: Optional[int] = None) -> Iterator[tuple[int, Board]]:
    """The board of a design match before its first tick (tick 0) and after every tick: the Coach validation's loop."""
    board = Board(seed=spec.seed)
    board.reset(seed=spec.seed)
    proxy = NoisyProxy(spec.epsilon, noise_rng(spec.seed, spec.epsilon))
    player1 = opponent_agent(opponent, spec.seed)
    tick = 0
    yield tick, board
    while not board.done and (max_steps is None or tick < max_steps):
        tick += 1
        decision = proxy.decide(board, 0)
        if decision is not None:
            board.set_pending_play(0, decision[0])
        board.step(0, player1.choose_action(board, player=1))
        yield tick, board


def tower_hp(board: Board, player: int) -> float:
    return sum(max(0.0, tower.hp) for tower in board.towers if tower.owner == player and tower.alive)


def _hand_cost(board: Board, player: int) -> float:
    return sum(cards_dic[card]["elisir"] for card in board.get_hand(player))


def equal_hands(board: Board) -> Board:
    """The board with player 1's hand and queue set to player 0's: a mirrored observation, so A must be 0."""
    equal = copy.deepcopy(board)
    equal.hand[1] = list(equal.hand[0])
    equal.hand_queue[1] = deque(equal.hand_queue[0])
    return equal


def _start(board: Board, coaches: dict[str, PolicyInspector]) -> dict:
    equal = equal_hands(board)
    return {
        "hand_cost": [_hand_cost(board, 0), _hand_cost(board, 1)],
        "coach": {
            name: {
                "v0": round(coach.value(board, player=0), 6),
                "a": round(advantage(coach, board, 0), 6),
                "a_equal_hands": round(advantage(coach, equal, 0), 6),
            }
            for name, coach in coaches.items()
        },
    }


def play_trace(
    spec: MatchSpec, opponent: Any, coaches: dict[str, PolicyInspector], max_steps: Optional[int] = None
) -> dict:
    """One match with V(s, P0 view) and A of every Critic, tower HP and crowns every HINT_EVERY_TICKS ticks."""
    columns: dict[str, Any] = {"tick": [], "hp0": [], "hp1": [], "crowns0": [], "crowns1": []}
    columns.update(v0={name: [] for name in coaches}, a={name: [] for name in coaches})
    start: dict = {}
    for tick, board in match_ticks(spec, opponent, max_steps):
        if tick == 0:
            start = _start(board, coaches)
        elif tick % HINT_EVERY_TICKS == 0 or board.done:
            columns["tick"].append(tick)
            for player in (0, 1):
                columns[f"hp{player}"].append(round(tower_hp(board, player), 1))
                columns[f"crowns{player}"].append(board.crowns[player])
            for name, coach in coaches.items():
                columns["v0"][name].append(round(coach.value(board, player=0), 6))
                columns["a"][name].append(round(advantage(coach, board, 0), 6))
    return {
        "phase": spec.phase,
        "seed": spec.seed,
        "epsilon": spec.epsilon,
        "opponent": spec.opponent,
        "winner": board.winner,
        "ticks": tick,
        "end_time": round(board.time, 2),
        "start": start,
        **columns,
    }


def swapped(board: Board) -> Board:
    """The board with the players' roles exchanged: owners flipped, y mirrored, hands, queues, elixir and plays swapped.

    Player 0's observation of it equals player 1's observation of the original, so A(swapped) must be −A.
    """
    swap = copy.deepcopy(board)
    swap.elixir = [board.elixir[1], board.elixir[0]]
    swap.hand = {0: list(board.hand[1]), 1: list(board.hand[0])}
    swap.hand_queue = {0: copy.deepcopy(board.hand_queue[1]), 1: copy.deepcopy(board.hand_queue[0])}
    swap.play_history = {0: list(board.play_history[1]), 1: list(board.play_history[0])}
    # keep the board order "player 0's towers first", which the observation layout follows
    towers = [tower for tower in swap.towers if tower.owner == 1] + [tower for tower in swap.towers if tower.owner == 0]
    for unit in (*towers, *swap.troops):
        unit.owner = 1 - unit.owner
        unit.y = ARENA_LENGTH - unit.y
    swap.towers = towers
    return swap


def lane_flipped(board: Board) -> Board:
    """The board mirrored in x: troops move to the other lane and each player's princess towers trade HP."""
    flip = copy.deepcopy(board)
    for troop in flip.troops:
        troop.x = ARENA_WIDTH - troop.x
    for player in (0, 1):
        left, right = [tower for tower in flip.towers if tower.owner == player and tower.name != "King_Tower"]
        left.hp, right.hp = right.hp, left.hp
        left.alive, right.alive = right.alive, left.alive
    return flip


def antisymmetry_rows(
    spec: MatchSpec, opponent: Any, coaches: dict[str, PolicyInspector], max_steps: Optional[int] = None
) -> list[dict]:
    """A and A of the role-swapped board every ANTISYMMETRY_EVERY_TICKS ticks, with the observations' largest gap."""
    rows = []
    for tick, board in match_ticks(spec, opponent, max_steps):
        if tick == 0 or tick % ANTISYMMETRY_EVERY_TICKS or board.done:
            continue
        swap = swapped(board)
        gap = max(
            float(np.abs(swap.get_observation(0) - board.get_observation(1)).max()),
            float(np.abs(swap.get_observation(1) - board.get_observation(0)).max()),
        )
        row: dict = {"seed": spec.seed, "tick": tick, "observation_gap": gap}
        for name, coach in coaches.items():
            row[name] = {"a": advantage(coach, board, 0), "a_swapped": advantage(coach, swap, 0)}
        rows.append(row)
    return rows


def lane_flip_rows(
    spec: MatchSpec, opponent: Any, coaches: dict[str, PolicyInspector], max_steps: Optional[int] = None
) -> list[dict]:
    """V(s, P0 view) and A of the board and of its lane flip every LANE_FLIP_EVERY_TICKS ticks."""
    rows = []
    for tick, board in match_ticks(spec, opponent, max_steps):
        if tick == 0 or tick % LANE_FLIP_EVERY_TICKS or board.done:
            continue
        flip = lane_flipped(board)
        rows.append(
            {
                name: {
                    "v0": coach.value(board, 0),
                    "a": advantage(coach, board, 0),
                    "v0_flipped": coach.value(flip, 0),
                    "a_flipped": advantage(coach, flip, 0),
                }
                for name, coach in coaches.items()
            }
        )
    return rows


@dataclass
class _Worker:
    """What a worker process loads once: the opponents (bot names or models) and the Critics."""

    opponents: dict[str, Any]
    coaches: dict[str, PolicyInspector]
    max_steps: Optional[int]

    def run(self, job: tuple[Callable[..., Any], Any]) -> Any:
        play, spec = job
        return play(spec, self.opponents[spec.opponent], self.coaches, self.max_steps)


_worker: Optional[_Worker] = None


def _init_worker(opponents: dict[str, Path | str], coaches: dict[str, Path], max_steps: Optional[int]) -> None:
    import torch

    global _worker
    torch.set_num_threads(1)  # one thread per process, and the same arithmetic for any worker count
    paths = {path for path in (*coaches.values(), *opponents.values()) if isinstance(path, Path)}
    models = {path: load_model(path) for path in paths}
    _worker = _Worker(
        opponents={name: models.get(opponent, opponent) for name, opponent in opponents.items()},
        coaches={name: PolicyInspector(model=models[path]) for name, path in coaches.items()},
        max_steps=max_steps,
    )


def _run_job(job: tuple[Callable[..., Any], Any]) -> Any:
    assert _worker is not None
    return _worker.run(job)


@contextmanager
def match_workers(
    opponents: dict[str, Path | str], coaches: dict[str, Path], max_steps: Optional[int], workers: int
) -> Iterator[Callable[[Callable[..., Any], list[Any]], Iterator[Any]]]:
    """A map of (play function, specs) to results in spec order, on `workers` processes.

    Each process loads the opponents and the coaches (as PolicyInspectors) once; the play function is
    called as play(spec, opponent, coaches, max_steps) with the opponent named by `spec.opponent`.
    """
    global _worker
    init_args = (opponents, coaches, max_steps)
    if workers > 1:
        context = multiprocessing.get_context("spawn")
        with context.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            yield lambda play, specs: pool.imap(_run_job, [(play, spec) for spec in specs], chunksize=2)
        return
    import torch

    threads = torch.get_num_threads()
    _init_worker(*init_args)
    try:
        yield lambda play, specs: map(_run_job, [(play, spec) for spec in specs])
    finally:
        _worker = None  # release the models
        torch.set_num_threads(threads)


@dataclass(frozen=True)
class Played:
    traces: list[dict]  # one per design match, in spec order
    antisymmetry: list[dict]
    lane_flip: list[dict]


def play_all(config: EvalBarConfig) -> Played:
    """Every design match and the boards of both symmetry checks; the same whatever the worker count."""
    specs = config.specs()
    with match_workers(config.opponents, config.coaches, config.max_steps, config.workers) as run:
        traces = collect_with_progress(run(play_trace, specs), len(specs))
        swap_rows = [row for rows in run(antisymmetry_rows, config.antisymmetry_specs()) for row in rows]
        flip_rows = [row for rows in run(lane_flip_rows, config.lane_flip_specs()) for row in rows]
    return Played(traces, swap_rows, flip_rows)


# --- analysis ---


def displayed(values: np.ndarray) -> np.ndarray:
    """The old bar (web `normalizedValue`): running min-max of V(s) over the match so far, clipped to [0, 1]."""
    low, high = np.minimum.accumulate(values), np.maximum.accumulate(values)
    span = high - low
    flat = span < 1e-6
    return np.where(flat, 0.5, np.clip((values - low) / np.where(flat, 1, span), 0, 1))


@dataclass(frozen=True)
class Trace:
    """One match's samples as arrays."""

    seed: int
    epsilon: float
    opponent: str
    winner: Optional[int]
    ticks: int
    end_time: float
    start: dict
    tick: np.ndarray
    hp0: np.ndarray  # tower HP of player 0
    hp1: np.ndarray
    crowns0: np.ndarray
    crowns1: np.ndarray
    v0: dict[str, np.ndarray]
    a: dict[str, np.ndarray]
    bar: dict[str, np.ndarray]

    @classmethod
    def of(cls, record: dict) -> Trace:
        v0 = {name: np.array(values) for name, values in record["v0"].items()}
        return cls(
            seed=record["seed"],
            epsilon=record["epsilon"],
            opponent=record["opponent"],
            winner=record["winner"],
            ticks=record["ticks"],
            end_time=record["end_time"],
            start=record["start"],
            tick=np.array(record["tick"]),
            hp0=np.array(record["hp0"]),
            hp1=np.array(record["hp1"]),
            crowns0=np.array(record["crowns0"]),
            crowns1=np.array(record["crowns1"]),
            v0=v0,
            a={name: np.array(values) for name, values in record["a"].items()},
            bar={name: displayed(values) for name, values in v0.items()},
        )

    @property
    def cell(self) -> str:
        return f"{self.epsilon:g}/{self.opponent}"

    @property
    def hp(self) -> np.ndarray:
        """Tower-HP difference, player 0 − player 1."""
        return self.hp0 - self.hp1

    @property
    def decisive(self) -> bool:
        return self.winner is not None

    def index_at(self, checkpoint: int | str) -> Optional[int]:
        """Sample index at a checkpoint (seconds) or END; None when the match ended at or before it."""
        if checkpoint == END:
            return len(self.tick) - 1
        tick = int(checkpoint) * TICKS_PER_SECOND
        if self.ticks <= tick:
            return None
        return int(np.flatnonzero(self.tick == tick)[0])

    def signals(self, i: int) -> dict[str, float]:
        hp, crowns = self.hp0[i] - self.hp1[i], self.crowns0[i] - self.crowns1[i]
        row = {"hp": float(hp), "crowns": float(crowns), "crowns_hp": float(crowns * CROWN_WEIGHT + hp)}
        for name in self.v0:
            row[f"bar_{name}"] = float(self.bar[name][i])
            row[f"raw_{name}"] = float(self.v0[name][i])
            row[f"adv_{name}"] = float(self.a[name][i])
        return row


def signal_names(coaches: Sequence[str]) -> tuple[str, ...]:
    return (*(f"{kind}_{c}" for kind in ("bar", "raw", "adv") for c in coaches), "hp", "crowns_hp")


def paired_differences(coaches: Sequence[str]) -> list[tuple[str, str]]:
    """A against each other signal of its Critic and the HP baselines, the Critics against HP, then v3 against v2."""
    pairs = [(f"adv_{c}", f"{kind}_{c}") for kind in ("bar", "raw") for c in coaches]
    pairs += [(f"adv_{c}", base) for base in ("hp", "crowns_hp") for c in coaches]
    pairs += [(f"{kind}_{c}", "hp") for kind in ("raw", "bar") for c in coaches]
    if len(coaches) == 2:
        first, second = coaches
        pairs += [(f"adv_{second}", f"adv_{first}"), (f"raw_{second}", f"raw_{first}")]
    return pairs


def _entry(value: Optional[float], interval: Optional[list[float]]) -> dict:
    return {"value": value, "ci": interval}


def summary(values: np.ndarray) -> dict:
    q = np.percentile(values, (5, 25, 50, 75, 95))
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "sd": float(values.std()),
        "p5": float(q[0]),
        "p25": float(q[1]),
        "median": float(q[2]),
        "p75": float(q[3]),
        "p95": float(q[4]),
        "share_abs_below_0.05": float(np.mean(np.abs(values) < 0.05)),
        "share_abs_below_0.1": float(np.mean(np.abs(values) < 0.1)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def outcomes(traces: list[Trace]) -> dict:
    wins = sum(t.winner == 0 for t in traces)
    losses = sum(t.winner == 1 for t in traces)
    return {
        "matches": len(traces),
        "wins": wins,
        "losses": losses,
        "draws": len(traces) - wins - losses,
        "share_reaching_overtime": float(np.mean([t.end_time > REGULATION_TIME + TICK_DT / 2 for t in traces])),
        "share_running_at": {
            str(c): float(np.mean([t.ticks > c * TICKS_PER_SECOND for t in traces])) for c in CHECKPOINTS
        },
    }


def _counts(values: np.ndarray) -> dict:
    value, count = np.unique(np.round(values, START_ROUNDING), return_counts=True)
    return {"value": value.tolist(), "count": count.tolist()}


def start_check(traces: list[Trace], coaches: Sequence[str]) -> dict:
    """A on the fresh board (0 means equal) and in the first 5 s, next to raw V(s)."""
    cost_gap = np.array([t.start["hand_cost"][0] - t.start["hand_cost"][1] for t in traces], dtype=float)
    out = {}
    for name in coaches:
        at_start = [t.start["coach"][name] for t in traces]
        a0 = np.array([s["a"] for s in at_start])
        early_a = np.concatenate([t.a[name][t.tick <= START_TICKS] for t in traces])
        early_v0 = np.concatenate([t.v0[name][t.tick <= START_TICKS] for t in traces])
        per_seed: dict[int, set[float]] = {}
        for trace, value in zip(traces, a0):
            per_seed.setdefault(trace.seed, set()).add(float(value))
        out[name] = {
            "a_tick0": summary(a0),
            "v0_tick0": summary(np.array([s["v0"] for s in at_start])),
            "a_tick0_equal_hands_max_abs": float(np.abs([s["a_equal_hands"] for s in at_start]).max()),
            "distinct_a_tick0_per_seed_max": max(len(values) for values in per_seed.values()),
            "pearson_a_tick0_hand_cost_gap": pearson(a0, cost_gap),
            "a_first_5s": summary(early_a),
            "v0_first_5s": summary(early_v0),
            "a_first_5s_counts": _counts(early_a),
            "v0_first_5s_counts": _counts(early_v0),
        }
    return out


def _at_checkpoint(traces: list[Trace], checkpoint: int | str) -> tuple[list[Trace], list[dict]]:
    """The decisive matches still running at a checkpoint and their signals there."""
    kept = [t for t in traces if t.decisive and t.index_at(checkpoint) is not None]
    return kept, [t.signals(t.index_at(checkpoint)) for t in kept]


class _PairStatistics:
    """Bootstrap statistics of several StratifiedPairs: each one's value and differences of two.

    Every value is computed once per weight vector, however many statistics use it.
    """

    def __init__(self, pairs: dict[str, StratifiedPairs]):
        self.pairs = pairs
        self._weights: Optional[np.ndarray] = None
        self._values: dict[str, Optional[float]] = {}

    def value(self, name: str, weights: Optional[np.ndarray] = None) -> Optional[float]:
        if weights is not self._weights:
            self._weights, self._values = weights, {}
        if name not in self._values:
            self._values[name] = self.pairs[name].value(weights)
        return self._values[name]

    def difference(self, a: str, b: str, weights: Optional[np.ndarray] = None) -> Optional[float]:
        first, second = self.value(a, weights), self.value(b, weights)
        return None if first is None or second is None else first - second

    def intervals(
        self, names: Sequence[str], differences: Sequence[tuple[str, str]], cells: np.ndarray, config: EvalBarConfig
    ) -> dict[str, dict]:
        """Point value and bootstrap interval of every name and every "a-b" difference."""
        statistics: dict[str, Callable[[np.ndarray], Optional[float]]] = {
            name: lambda w, name=name: self.value(name, w) for name in names
        }
        statistics.update({f"{a}-{b}": lambda w, a=a, b=b: self.difference(a, b, w) for a, b in differences})
        intervals, _ = bootstrap_intervals(statistics, cells, config.bootstrap_resamples, STATS_SEED)
        point = {name: self.value(name) for name in names}
        point.update({f"{a}-{b}": self.difference(a, b) for a, b in differences})
        return {key: _entry(point[key], intervals[key]) for key in statistics}


def discrimination(traces: list[Trace], coaches: Sequence[str], config: EvalBarConfig) -> dict:
    """Within-(ε, opponent) pair accuracy of every signal at every checkpoint, and the paired differences."""
    names, differences = signal_names(coaches), paired_differences(coaches)
    out = {}
    for checkpoint in (*CHECKPOINTS, END):
        kept, rows = _at_checkpoint(traces, checkpoint)
        if len(kept) < config.min_checkpoint_matches:
            continue
        win = np.array([t.winner == 0 for t in kept])
        cells = np.array([t.cell for t in kept])
        pairs = _PairStatistics({n: StratifiedPairs(np.array([row[n] for row in rows]), win, cells) for n in names})
        entries = pairs.intervals(names, differences, cells, config)
        out[str(checkpoint)] = {
            "matches": len(kept),
            "wins": int(win.sum()),
            "stratified_pair_accuracy": {n: entries[n] for n in names},
            "paired_difference": {f"{a}-{b}": entries[f"{a}-{b}"] for a, b in differences},
        }
    return out


def increment(traces: list[Trace], coaches: Sequence[str], config: EvalBarConfig) -> dict:
    """Does a Critic signal add to tower HP + crowns? Out-of-fold logistic scores, ranked within (ε, opponent) cells.

    Per checkpoint: win ~ cell dummies + HP difference + crown difference (baseline), and the same plus raw V or A;
    FOLDS folds by seed; the gain in stratified pair accuracy over the baseline with a bootstrap interval.
    """
    out = {}
    for checkpoint in INCREMENT_CHECKPOINTS:
        kept, rows = _at_checkpoint(traces, checkpoint)
        if len(kept) < config.min_checkpoint_matches:
            continue
        win = np.array([t.winner == 0 for t in kept])
        cells = np.array([t.cell for t in kept])
        fold = np.array([t.seed % FOLDS for t in kept])
        dummies = (cells[:, None] == np.unique(cells)[None, :]).astype(float)
        column = {n: np.array([row[n] for row in rows]) for n in ("hp", "crowns", *signal_names(coaches))}
        baseline = [column["hp"] / HP_SCALE, column["crowns"]]
        features = {"baseline": baseline}
        for name in coaches:
            for kind in ("raw", "adv"):
                features[f"baseline+{kind}_{name}"] = [*baseline, column[f"{kind}_{name}"]]
        scores = {}
        for model, columns in features.items():
            x = np.column_stack([dummies, *columns])
            score = np.zeros(len(kept))
            for f in range(FOLDS):
                beta = fit_logistic(x[fold != f], win[fold != f].astype(float))
                score[fold == f] = x[fold == f] @ beta
            scores[model] = StratifiedPairs(score, win, cells)
        compared = [(f"baseline+{kind}_{c}", "baseline") for c in coaches for kind in ("raw", "adv")]
        compared += [(f"baseline+adv_{c}", f"baseline+raw_{c}") for c in coaches]
        pairs = _PairStatistics(scores)
        gains = pairs.intervals([], compared, cells, config)
        out[str(checkpoint)] = {
            "matches": len(kept),
            "oof_stratified_pair_accuracy": {model: pairs.value(model) for model in scores},
            "gain": gains,
        }
    return out


@dataclass(frozen=True)
class _Samples:
    """Mapping samples of decisive matches: outcome, time, owning match index and every signal."""

    y: np.ndarray
    t: np.ndarray
    match: np.ndarray
    signal: dict[str, np.ndarray]

    @classmethod
    def of(cls, traces: list[Trace], checkpoints: Optional[Sequence[int]] = None) -> _Samples:
        """Every MAP_EVERY_TICKS-th tick while running (checkpoints None), or the samples at the checkpoints."""
        y, t, match, rows = [], [], [], []
        for j, trace in enumerate(traces):
            if not trace.decisive:
                continue
            if checkpoints is None:
                indices = np.flatnonzero((trace.tick % MAP_EVERY_TICKS == 0) & (trace.tick < trace.ticks))
            else:
                indices = [i for i in (trace.index_at(c) for c in checkpoints) if i is not None]
            for i in indices:
                y.append(float(trace.winner == 0))
                t.append(trace.tick[i] / TICKS_PER_SECOND)
                match.append(j)
                rows.append(trace.signals(int(i)))
        signal = {name: np.array([row[name] for row in rows]) for name in rows[0]} if rows else {}
        return cls(np.array(y), np.array(t), np.array(match, dtype=int), signal)


def map_design(kind: str, a: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Design matrix of a map: k·A, b + k·A, or either with a time-dependent slope (and intercept)."""
    tau = np.minimum(t, TIME_CAP) / TIME_UNIT
    ones = np.ones_like(a)
    columns = {
        SLOPE: [a],
        "b+k": [ones, a],
        "k+k_t": [a, a * tau],
        "b+b_t+k+k_t": [ones, tau, a, a * tau],
    }[kind]
    return np.column_stack(columns)


def _map_kinds(signal: str) -> tuple[str, ...]:
    if signal.startswith("raw"):
        return ("b+k", "b+b_t+k+k_t")  # raw V has no "0 = equal" point, so a map needs an intercept
    if signal == "hp":
        return (SLOPE, "k+k_t")
    return MAP_KINDS


def _log_loss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def mapping(selection: list[Trace], report: list[Trace], coaches: Sequence[str], config: EvalBarConfig) -> dict:
    """Maps signal -> win chance fitted on the Selection samples, calibration on the Report checkpoints."""
    fit = _Samples.of(selection)
    evaluation = _Samples.of(report, CHECKPOINTS)
    cells = np.array([t.cell for t in report])

    def evaluate(p: np.ndarray) -> dict:
        result = reliability(p, evaluation.y, RELIABILITY_BINS)
        statistics = reliability_statistics(p, evaluation.y, evaluation.match, len(report), RELIABILITY_BINS)
        intervals, _ = bootstrap_intervals(statistics, cells, config.bootstrap_resamples, STATS_SEED)
        result["bin_win_rate_ci"] = [intervals[f"bin{b}"] for b in range(RELIABILITY_BINS)]
        result.update(brier_ci=intervals["brier"], brier_skill_ci=intervals["brier_skill"], ece_ci=intervals["ece"])
        result["by_checkpoint"] = {
            str(c): {k: v for k, v in reliability(p[at], evaluation.y[at], RELIABILITY_BINS).items() if k != "table"}
            for c in CHECKPOINTS
            if (at := evaluation.t == c).sum() >= config.min_checkpoint_matches
        }
        return result

    models: dict[str, dict] = {}
    for signal in (*(f"adv_{c}" for c in coaches), "hp", *(f"raw_{c}" for c in coaches)):
        scale = HP_SCALE if signal == "hp" else 1.0
        for kind in _map_kinds(signal):
            x_fit = map_design(kind, fit.signal[signal] / scale, fit.t)
            beta = fit_logistic(x_fit, fit.y)
            p = logistic(map_design(kind, evaluation.signal[signal] / scale, evaluation.t) @ beta)
            entry: dict = {"beta": [float(b) for b in beta], "fit_log_loss": _log_loss(logistic(x_fit @ beta), fit.y)}
            if kind == SLOPE:
                entry["k"] = float(beta[0])
            if kind == "b+k":
                entry["p_at_0"] = float(logistic(beta[0]))
            entry["eval"] = evaluate(p)
            models[f"{signal}/{kind}"] = entry
            logger.info("map %s/%s beta %s Brier %.4f ECE %.4f", signal, kind, np.round(beta, 3).tolist(),
                        entry["eval"]["brier"], entry["eval"]["ece"])
    for name in coaches:
        models[f"bar_{name}/displayed"] = {"eval": evaluate(evaluation.signal[f"bar_{name}"])}
    base_rate = float(fit.y.mean())
    models["base_rate"] = {"p": base_rate, "eval": evaluate(np.full_like(evaluation.y, base_rate))}
    return {
        "fit_samples": int(len(fit.y)),
        "fit_matches": int(len(set(fit.match.tolist()))),
        "fit_win_rate": base_rate,
        "eval_samples": int(len(evaluation.y)),
        "eval_matches": int(len(set(evaluation.match.tolist()))),
        "models": models,
    }


def antisymmetry_summary(rows: list[dict], coaches: Sequence[str]) -> dict:
    """A(swapped) + A should be 0; the observation gap shows the swap mirrors the observation exactly."""
    if not rows:
        return {"states": 0}
    return {
        "states": len(rows),
        "max_observation_gap": max(row["observation_gap"] for row in rows),
        **{
            name: {
                "max_abs_a_plus_a_swapped": max(abs(row[name]["a"] + row[name]["a_swapped"]) for row in rows),
                "mean_abs_a": float(np.mean([abs(row[name]["a"]) for row in rows])),
            }
            for name in coaches
        },
    }


def lane_flip_summary(rows: list[dict], coaches: Sequence[str]) -> dict:
    """How much V(s) and A change when the board is mirrored in x (a 180° view would flip the lanes)."""
    if not rows:
        return {"states": 0}
    out: dict = {"states": len(rows)}
    for name in coaches:
        v0_change = np.array([abs(row[name]["v0"] - row[name]["v0_flipped"]) for row in rows])
        a_change = np.array([abs(row[name]["a"] - row[name]["a_flipped"]) for row in rows])
        out[name] = {
            "mean_abs_v0_change": float(v0_change.mean()),
            "p95_abs_v0_change": float(np.percentile(v0_change, 95)),
            "mean_abs_a_change": float(a_change.mean()),
            "p95_abs_a_change": float(np.percentile(a_change, 95)),
            "sd_a": float(np.std([row[name]["a"] for row in rows])),
        }
    return out


def example_trace(traces: list[Trace], coaches: Sequence[str]) -> dict:
    """An ε = 0 match vs LogicAgent won by player 0 in regulation time, both sides losing tower HP, player 0 trailing.

    Of those, the one with the deepest tower-HP deficit (more than EXAMPLE_MIN_DEFICIT); else the first decisive match.
    """
    best, deepest = None, -1.0
    for trace in traces:
        if trace.epsilon != 0 or trace.opponent != LOGIC or trace.winner != 0:
            continue
        both_hit = (trace.hp0 < trace.hp0[0]).any() and (trace.hp1 < trace.hp1[0]).any()
        regulation = trace.end_time <= REGULATION_TIME + TICK_DT / 2
        deficit = float(-trace.hp.min())
        if regulation and both_hit and deficit > EXAMPLE_MIN_DEFICIT and deficit > deepest:
            best, deepest = trace, deficit
    best = best or next((t for t in traces if t.decisive), traces[0])
    return {
        "seed": best.seed,
        "epsilon": best.epsilon,
        "opponent": best.opponent,
        "winner": best.winner,
        "end_time": best.end_time,
        "t": (best.tick / TICKS_PER_SECOND).tolist(),
        "hp0": best.hp0.tolist(),
        "hp1": best.hp1.tolist(),
        "crowns0": best.crowns0.tolist(),
        "crowns1": best.crowns1.tolist(),
        **{f"a_{name}": np.round(best.a[name], 4).tolist() for name in coaches},
    }


def analyse(config: EvalBarConfig, played: Played) -> dict:
    coaches = list(config.coaches)
    traces = [Trace.of(record) for record in played.traces]
    phase = [record["phase"] for record in played.traces]
    report = [t for t, p in zip(traces, phase) if p == REPORT]
    selection = [t for t, p in zip(traces, phase) if p == SELECTION]
    return {
        "experiment": "eval_bar",
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform()},
        "settings": _settings(config),
        "checkpoint_metadata": {
            name: checkpoint_metadata(path)
            for name, path in {**config.opponents, **config.coaches}.items()
            if isinstance(path, Path)
        },
        "outcomes": {REPORT: outcomes(report), SELECTION: outcomes(selection)},
        "start": start_check(report, coaches),
        "discrimination": discrimination(report, coaches, config),
        "increment": increment(report, coaches, config),
        "mapping": mapping(selection, report, coaches, config),
        "antisymmetry": antisymmetry_summary(played.antisymmetry, coaches),
        "lane_flip": lane_flip_summary(played.lane_flip, coaches),
        "example_trace": example_trace(report, coaches),
    }


# --- driver ---


def run_check(config: EvalBarConfig) -> tuple[dict, Played]:
    """Play the design and both symmetry checks, then measure; returns (results, what was played)."""
    played = play_all(config)
    return analyse(config, played), played


def _settings(config: EvalBarConfig) -> dict:
    return {
        "env_version": ENV_VERSION,
        "selection_seeds": _seed_range(config.selection_seeds),
        "report_seeds": _seed_range(config.report_seeds),
        "epsilons": [float(epsilon) for epsilon in config.epsilons],
        "opponents": {name: str(opponent) for name, opponent in config.opponents.items()},
        "coaches": {name: str(path) for name, path in config.coaches.items()},
        "max_steps": config.max_steps,
        "sample_every_ticks": HINT_EVERY_TICKS,
        "checkpoints_s": list(CHECKPOINTS),
        "min_checkpoint_matches": config.min_checkpoint_matches,
        "bootstrap_resamples": config.bootstrap_resamples,
        "stats_seed": STATS_SEED,
        "crown_weight": CROWN_WEIGHT,
        "increment_checkpoints_s": list(INCREMENT_CHECKPOINTS),
        "increment_folds": FOLDS,
        "map_fit_every_ticks": MAP_EVERY_TICKS,
        "map_time": {"cap_s": TIME_CAP, "unit_s": TIME_UNIT},
        "reliability_bins": RELIABILITY_BINS,
        "antisymmetry_every_ticks": ANTISYMMETRY_EVERY_TICKS,
        "lane_flip_matches": config.lane_flip_matches,
        "lane_flip_every_ticks": LANE_FLIP_EVERY_TICKS,
        "app_eval_bar_slope": EVAL_BAR_SLOPE,
    }


def _seed_range(seeds: Sequence[int]) -> dict:
    return {"first": seeds[0], "count": len(seeds)} if len(seeds) else {"first": None, "count": 0}


def save_results(results: dict, played: Played, output: Path) -> None:
    """results.json, and every match's samples in traces.jsonl."""
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    (output / EVAL_BAR_RESULTS_FILENAME).write_text(text, encoding="utf-8")
    with (output / TRACES_FILENAME).open("w", encoding="utf-8") as stream:
        for record in played.traces:
            stream.write(json.dumps(record, allow_nan=False) + "\n")


def _percent(entry: dict) -> str:
    value, interval = entry["value"], entry["ci"]
    if value is None:
        return "n/a"
    return f"{value:.1%}" + (f" [{interval[0]:.1%}, {interval[1]:.1%}]" if interval else "")


def summary_lines(results: dict) -> list[str]:
    coaches = list(results["settings"]["coaches"])
    report = results["outcomes"][REPORT]
    lines = [f"Report matches: {report['matches']} ({report['draws']} draws)"]
    for checkpoint, entry in results["discrimination"].items():
        accuracy = entry["stratified_pair_accuracy"]
        parts = [f"{name} {_percent(accuracy[name])}" for name in signal_names(coaches) if name != "crowns_hp"]
        lines.append(f"Pair accuracy at {checkpoint} ({entry['matches']} matches): " + ", ".join(parts))
    for name in coaches:
        fitted = results["mapping"]["models"][f"adv_{name}/{SLOPE}"]
        start = results["start"][name]["a_tick0"]
        lines.append(
            f"{name}: k {fitted['k']:.3f}, Brier {fitted['eval']['brier']:.4f}, ECE {fitted['eval']['ece']:.4f}; "
            f"A at tick 0 mean {start['mean']:+.4f} sd {start['sd']:.4f}"
        )
    swap = results["antisymmetry"]
    if swap["states"]:
        worst = max(swap[name]["max_abs_a_plus_a_swapped"] for name in coaches)
        lines.append(f"Antisymmetry: {swap['states']} boards, max |A + A(swapped)| {worst:.2e}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Eval bar check with the Coach validation's noisy LogicAgent proxy")
    parser.add_argument("--opponents", nargs="+", choices=DEFAULT_OPPONENTS, default=list(DEFAULT_OPPONENTS))
    parser.add_argument("--coaches", nargs="+", choices=DEFAULT_COACHES, default=list(DEFAULT_COACHES))
    parser.add_argument("--selection-seeds", type=int, default=len(SELECTION_SEEDS), help="first N Selection seeds")
    parser.add_argument("--report-seeds", type=int, default=len(REPORT_SEEDS), help="first N Report seeds")
    parser.add_argument("--epsilons", nargs="+", type=float, default=list(DEFAULT_EPSILONS))
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES, help="bootstrap resamples")
    parser.add_argument("--lane-flip-matches", type=int, default=LANE_FLIP_MATCHES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=EVAL_BAR_DIR)
    parser.add_argument("--plots-only", action="store_true", help="redraw the figures from OUTPUT/results.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not args.plots_only:
        try:
            config = EvalBarConfig(
                opponents={name: KNOWN_MODELS.get(name, name) for name in args.opponents},
                coaches={name: KNOWN_MODELS[name] for name in args.coaches},
                selection_seeds=SELECTION_SEEDS[: args.selection_seeds],
                report_seeds=REPORT_SEEDS[: args.report_seeds],
                epsilons=tuple(args.epsilons),
                workers=args.workers,
                bootstrap_resamples=args.bootstrap,
                lane_flip_matches=args.lane_flip_matches,
            )
        except ValueError as error:
            parser.error(str(error))
        results, played = run_check(config)
        save_results(results, played, args.output)
        print("\n".join(summary_lines(results)))
        print(f"Saved: {args.output / EVAL_BAR_RESULTS_FILENAME}")

    from cr_rl.experiments.eval_bar_figures import save_figures

    results = json.loads((args.output / EVAL_BAR_RESULTS_FILENAME).read_text(encoding="utf-8"))
    for path in save_figures(results, args.output / FIGURES_DIRNAME):
        print(f"Figure: {path}")


if __name__ == "__main__":
    main()
