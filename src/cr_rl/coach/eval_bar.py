"""Evaluation bar: the Critic advantage, the win chance it maps to, and Key moments (ADR-0008).

The advantage A = V(s from the player's view) - V(s from the opponent's view) is antisymmetric
(swapping the players negates it) and 0 means an equal position, which raw V(s) does not offer.
A Key moment is a large swing of that win chance between two Hints, so the bar, the Key moments
and the Match review's evaluation graph tell the player the same story.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from cr_rl.coach.inference import PolicyInspector
    from cr_rl.game.board import Board

EVAL_BAR_SLOPE = 1.676  # fitted by cr-rl-eval-bar on the Selection seeds (logistic, no intercept)
# a win-chance swing between two Hints that makes a Key moment; set from the Eval bar check traces
# to about 12 Key moments per match (docs/rl-agent.md, Coach thresholds)
KEY_MOMENT_SWING = 0.115

# a Key moment's note by language and direction; {points} is the signed swing in points of win chance
_KEY_MOMENT_NOTES = {
    "en": {True: "Position improved ({points} pts)", False: "Position worsened ({points} pts)"},
    "pl": {True: "Pozycja się poprawiła ({points} pkt)", False: "Pozycja się pogorszyła ({points} pkt)"},
}


def advantage(inspector: PolicyInspector, board: Board, player: int) -> Optional[float]:
    """V(s) from `player`'s view minus V(s) from the opponent's view; None without a model."""
    own = inspector.value(board, player)
    other = inspector.value(board, 1 - player)
    if own is None or other is None:
        return None
    return own - other


def win_probability(advantage: float, slope: float = EVAL_BAR_SLOPE) -> float:
    """Estimated win chance σ(slope · advantage); an advantage of 0 maps to 0.5."""
    return 1.0 / (1.0 + math.exp(-slope * advantage))


@dataclass
class KeyMoment:
    time: float
    swing: float  # change of the win chance since the previous Hint, from the player's side
    win_prob: float
    note: str


class KeyMomentTracker:
    """Flags large swings of the evaluation bar's win chance, for the match's Key-moment log."""

    def __init__(self, threshold: float = KEY_MOMENT_SWING, lang: str = "en"):
        self.threshold = threshold
        self.lang = lang
        self._prev: Optional[float] = None
        self.moments: list[KeyMoment] = []

    def update(self, time_s: float, win_prob: Optional[float]) -> Optional[KeyMoment]:
        if win_prob is None:
            return None
        moment = None
        if self._prev is not None:
            swing = win_prob - self._prev
            if abs(swing) >= self.threshold:
                moment = KeyMoment(time=time_s, swing=swing, win_prob=win_prob, note=self._note(swing))
                self.moments.append(moment)
        self._prev = win_prob
        return moment

    def reset(self) -> None:
        self._prev = None
        self.moments.clear()

    def _note(self, swing: float) -> str:
        """E.g. "Position improved (+18 pts)": the swing in points of win chance."""
        improved = swing > 0
        points = f"{'+' if improved else '−'}{round(abs(swing) * 100)}"
        notes = _KEY_MOMENT_NOTES["en" if self.lang == "en" else "pl"]
        return notes[improved].format(points=points)
