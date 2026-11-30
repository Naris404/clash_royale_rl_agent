"""CoachEngine — move suggestions and player-play grading.

With a trained network (PolicyInspector) it uses the policy distribution and V(s);
without a model it falls back to LogicAgent heuristics (the coach always works).
A move is graded by its Placement advantage (ADR-0010).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from cr_rl.game.board import NUM_ZONES, Board
from cr_rl.game.decisions import ScheduledAgent
from cr_rl.coach.explainer import build_reason, format_hint
from cr_rl.coach.inference import PolicyEstimate, PolicyInspector
from cr_rl.agents.logic import LogicAgent

GRADE_BEST = "best"
GRADE_GOOD = "good"
GRADE_INACCURACY = "inaccuracy"
GRADE_BLUNDER = "blunder"
GRADE_UNKNOWN = "unknown"

GRADE_SCORE = {
    GRADE_BEST: 1.0,
    GRADE_GOOD: 0.75,
    GRADE_INACCURACY: 0.4,
    GRADE_BLUNDER: 0.0,
    GRADE_UNKNOWN: 0.5,
}

HINT_EVERY_TICKS = 5  # a Hint (and an evaluation sample) every 0.5 s at 10 Hz
PLACEMENT_ROLLOUT_TICKS = 30  # 3 s at 10 Hz: where v3's Placement advantage best separates good moves (ADR-0010)


@dataclass(frozen=True)
class GradeThresholds:
    """Placement-advantage cut-offs of a non-best move: at or below `blunder` a blunder, at or below `inaccuracy` an inaccuracy."""

    blunder: float
    inaccuracy: float

    def __post_init__(self) -> None:
        if not self.blunder < self.inaccuracy:
            raise ValueError(f"blunder threshold {self.blunder} must be below inaccuracy {self.inaccuracy}")


# Each Coach model's thresholds, keyed by Model catalogue id ("shipped" is the v2 Shipped model): the 0.10 and
# 0.25 quantiles of its Placement advantage over the Noisy proxy's moves at ε = 0 on the Selection seeds, measured
# by `cr-rl-coach-validate` (experiment_runs/coach_validation/results.json, docs/rl-agent.md, Coach thresholds).
PLACEMENT_THRESHOLDS = {
    "v3": GradeThresholds(blunder=-0.0616, inaccuracy=-0.0129),
    "shipped": GradeThresholds(blunder=-0.0703, inaccuracy=-0.0189),
}
DEFAULT_THRESHOLDS = PLACEMENT_THRESHOLDS["v3"]


def classify_grade(is_best: bool, advantage: Optional[float], thresholds: GradeThresholds) -> str:
    """Grade of a move from whether the policy would play it and its Placement advantage."""
    # Only the advantage grades a non-best move: the policy puts almost all its mass on one or
    # two of 53 actions, so a low probability does not mean a bad move.
    if is_best:
        return GRADE_BEST
    if advantage is not None and advantage <= thresholds.blunder:
        return GRADE_BLUNDER
    if advantage is not None and advantage <= thresholds.inaccuracy:
        return GRADE_INACCURACY
    return GRADE_GOOD


def clone_agent(agent: Any) -> Any:
    """A copy of a player's agent for a look-ahead; playing it leaves the original untouched.

    A ScheduledAgent's twin shares its frozen model; any other agent is deep-copied with its RNG state.
    """
    if isinstance(agent, ScheduledAgent):
        return agent.twin()
    return copy.deepcopy(agent)


def nearest_zone(board: Board, player: int, card: str, x: float, y: float) -> int:
    """Maps any drop position to the nearest discrete RL action zone that is legal for the card.

    A push zone is measured to its current aim point, so it competes only while it is legal.
    """
    aims = {i: board.zone_aim(player, card, i) for i in range(NUM_ZONES)}
    return min(
        (i for i, aim in aims.items() if aim is not None),
        key=lambda i: (aims[i][0] - x) ** 2 + (aims[i][1] - y) ** 2,
    )


def encode_action(board: Board, player: int, card: str, zone_idx: int) -> Optional[int]:
    """RL action index for (card, zone); None when the card is not in hand."""
    hand = board.get_hand(player)
    if card not in hand:
        return None
    slot = hand.index(card)
    if not 0 <= zone_idx < NUM_ZONES:
        return None
    return 1 + slot * NUM_ZONES + zone_idx


def decode_action(board: Board, player: int, action: int) -> tuple[Optional[str], Optional[int], Optional[int]]:
    """Action → (card, hand slot, zone); (None, None, None) for noop."""
    if action <= 0:
        return None, None, None
    slot, zone_idx = divmod(action - 1, NUM_ZONES)
    hand = board.get_hand(player)
    if slot >= len(hand):
        return None, None, None
    return hand[slot], slot, zone_idx


def _aim(board: Board, player: int, card: Optional[str], zone_idx: Optional[int]) -> Optional[tuple[float, float]]:
    if card is None or zone_idx is None:
        return None
    return board.zone_aim(player, card, zone_idx)


@dataclass
class Suggestion:
    card: Optional[str]
    slot: Optional[int]
    zone: Optional[int]
    prob: Optional[float]
    value: Optional[float]
    reason: str
    hint: str
    top: list[dict] = field(default_factory=list)
    source: str = "rl"  # "rl" | "heuristic"
    aim: Optional[tuple[float, float]] = None  # where the move lands now (a push zone's target moves)


@dataclass
class MoveGrade:
    grade: str
    score: float
    card: str
    zone: int
    human_prob: Optional[float]
    # V 3 s after the move minus the mean V over the card's legal zones, all with the opponent acting
    placement_advantage: Optional[float]
    better_zone: Optional[int]  # Better placement: the card's zone with the highest V, when it beats the move
    best_card: Optional[str]
    best_zone: Optional[int]
    best_prob: Optional[float]
    reason: str


class CoachEngine:
    """Coach facade: suggest() every tick, grade_move() after the player's play."""

    def __init__(
        self,
        inspector: Optional[PolicyInspector] = None,
        *,
        lang: str = "en",
        rollout_ticks: int = PLACEMENT_ROLLOUT_TICKS,
        thresholds: GradeThresholds = DEFAULT_THRESHOLDS,
    ):
        self.inspector = inspector or PolicyInspector()
        self.lang = lang
        self.rollout_ticks = rollout_ticks
        self.thresholds = thresholds
        self._fallback = LogicAgent() if not self.inspector.available else None

    @property
    def uses_neural_net(self) -> bool:
        return self.inspector.available

    # --- suggestions ---

    def suggest(self, board: Board, player: int = 0) -> Suggestion:
        if self.inspector.available:
            estimate = self.inspector.estimate(board, player)
            if estimate is not None:
                return self._suggestion_from_estimate(board, player, estimate)
        return self._suggestion_from_heuristic(board, player)

    def _suggestion_from_estimate(
        self, board: Board, player: int, estimate: PolicyEstimate
    ) -> Suggestion:
        card, slot, zone_idx = decode_action(board, player, estimate.action)
        top = []
        for action, prob in estimate.top_k:
            t_card, t_slot, t_zone = decode_action(board, player, action)
            top.append({"card": t_card, "slot": t_slot, "zone": t_zone, "prob": prob})
        prob = float(estimate.probs[estimate.action])
        return Suggestion(
            card=card,
            slot=slot,
            zone=zone_idx,
            prob=prob,
            value=estimate.value,
            reason=build_reason(board, player, card, zone_idx, lang=self.lang),
            hint=format_hint(card, zone_idx, prob, lang=self.lang),
            top=top,
            source="rl",
            aim=_aim(board, player, card, zone_idx),
        )

    def _suggestion_from_heuristic(self, board: Board, player: int) -> Suggestion:
        assert self._fallback is not None
        self._fallback.reset()
        play = self._fallback._decide_play(board, player)
        if play is None:
            return Suggestion(
                card=None, slot=None, zone=None, prob=None, value=None,
                reason=build_reason(board, player, None, lang=self.lang),
                hint=format_hint(None, None, None, lang=self.lang),
                source="heuristic",
            )
        card, x, y = play
        zone_idx = nearest_zone(board, player, card, x, y)
        hand = board.get_hand(player)
        slot = hand.index(card) if card in hand else None
        return Suggestion(
            card=card,
            slot=slot,
            zone=zone_idx,
            prob=None,
            value=None,
            reason=self._fallback.last_decision or build_reason(board, player, card, zone_idx, lang=self.lang),
            hint=format_hint(card, zone_idx, None, lang=self.lang),
            source="heuristic",
            aim=_aim(board, player, card, zone_idx),
        )

    def value(self, board: Board, player: int = 0) -> Optional[float]:
        """V(s) alone, cheaper than suggest(); None without a model (the heuristic has no value)."""
        return self.inspector.value(board, player)

    # --- play grading ---

    def grade_move(
        self, board: Board, card: str, x: float, y: float, player: int = 0, opponent: Any = None
    ) -> MoveGrade:
        """Grades a player's play; MUST be called BEFORE the move is applied to the board.

        `opponent` is the other player's agent; the look-ahead plays copies of it, so neither it nor
        the board changes. Without one a fresh LogicAgent stands in.
        """
        zone_idx = nearest_zone(board, player, card, x, y)

        if not self.inspector.available:
            return self._grade_with_heuristic(board, card, zone_idx, player)

        estimate = self.inspector.estimate(board, player)
        assert estimate is not None
        human_action = encode_action(board, player, card, zone_idx)
        human_prob = float(estimate.probs[human_action]) if human_action is not None else 0.0
        advantage, better_zone = self._placement(
            board, player, (card, x, y), zone_idx, opponent if opponent is not None else LogicAgent()
        )
        is_best = human_action is not None and human_action == estimate.action
        grade = classify_grade(is_best, advantage, self.thresholds)
        best_card, _, best_zone = decode_action(board, player, estimate.action)
        return MoveGrade(
            grade=grade,
            score=GRADE_SCORE[grade],
            card=card,
            zone=zone_idx,
            human_prob=human_prob,
            placement_advantage=advantage,
            better_zone=better_zone,
            best_card=best_card,
            best_zone=best_zone,
            best_prob=float(estimate.probs[estimate.action]),
            reason=build_reason(board, player, best_card, best_zone, lang=self.lang),
        )

    def _grade_with_heuristic(
        self, board: Board, card: str, zone_idx: int, player: int
    ) -> MoveGrade:
        assert self._fallback is not None
        self._fallback.reset()
        play = self._fallback._decide_play(board, player)
        if play is None:
            grade = GRADE_INACCURACY  # heuristic prefers waiting, player spent elixir
            best_card, best_zone = None, None
        else:
            best_card = play[0]
            best_zone = nearest_zone(board, player, play[0], play[1], play[2])
            if card == best_card and zone_idx == best_zone:
                grade = GRADE_BEST
            elif card == best_card:
                grade = GRADE_GOOD
            else:
                grade = GRADE_INACCURACY
        return MoveGrade(
            grade=grade,
            score=GRADE_SCORE[grade],
            card=card,
            zone=zone_idx,
            human_prob=None,
            placement_advantage=None,
            better_zone=None,
            best_card=best_card,
            best_zone=best_zone,
            best_prob=None,
            reason=build_reason(board, player, best_card, best_zone, lang=self.lang),
        )

    def _placement(
        self, board: Board, player: int, play: tuple[str, float, float], zone_idx: int, opponent: Any
    ) -> tuple[Optional[float], Optional[int]]:
        """(Placement advantage, Better placement) of the play; (None, None) when it cannot be simulated."""
        card = play[0]
        zones = [z for z in range(NUM_ZONES) if board.zone_aim(player, card, z) is not None]
        moved = self._rollout(board, player, play, opponent)
        rollouts = [(z, self._rollout(board, player, (card, *board.zone_aim(player, card, z)), opponent)) for z in zones]
        rollouts = [(z, sim) for z, sim in rollouts if sim is not None]
        if moved is None or not rollouts:
            return None, None
        values = self.inspector.values([moved] + [sim for _, sim in rollouts], player)
        assert values is not None
        move_value, zone_values = values[0], values[1:]
        top = int(np.argmax(zone_values))
        better_zone = rollouts[top][0]
        if better_zone == zone_idx or zone_values[top] <= move_value:
            better_zone = None
        return float(move_value - zone_values.mean()), better_zone

    def _rollout(
        self, board: Board, player: int, play: tuple[str, float, float], opponent: Any
    ) -> Optional[Board]:
        """A copy of the board `rollout_ticks` after the play, with the player waiting and a copy of the opponent acting."""
        sim = copy.deepcopy(board)
        if not sim.can_play_card_at(player, *play):
            return None
        sim.set_pending_play(player, play)  # as the real match applies it, on the next tick
        rival = clone_agent(opponent)
        for _ in range(self.rollout_ticks):
            if sim.done:
                break
            actions = [0, 0]  # the player waits
            actions[1 - player] = rival.choose_action(sim, 1 - player)
            sim.step(actions[0], action_p1=actions[1])
        return sim
