"""Evaluation bar: the Critic advantage and the win chance it maps to (ADR-0008).

The advantage A = V(s from the player's view) - V(s from the opponent's view) is antisymmetric
(swapping the players negates it) and 0 means an equal position, which raw V(s) does not offer.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from cr_rl.coach.inference import PolicyInspector
    from cr_rl.game.board import Board

EVAL_BAR_SLOPE = 1.676  # fitted by cr-rl-eval-bar on the Selection seeds (logistic, no intercept)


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
