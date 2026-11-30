"""Extracting the full policy from MaskablePPO: action probabilities + V(s).

SB3 `predict` returns only the chosen action — the coach needs the distribution
(how good the alternatives are) and the state value (position eval bar).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from cr_rl.agents.rl import load_compatible_model
from cr_rl.game.board import NUM_ACTIONS, Board
from cr_rl.paths import MODELS_DIR

DEFAULT_MODEL_PATH = MODELS_DIR / "ppo_cr_best.zip"


@dataclass
class PolicyEstimate:
    """One state as evaluated by the network: best action, distribution, V(s)."""

    action: int
    probs: np.ndarray  # (NUM_ACTIONS,), masked (0 for illegal)
    value: float
    top_k: list[tuple[int, float]] = field(default_factory=list)  # (action, p) descending


class PolicyInspector:
    """Thread-safe MaskablePPO inference with the policy distribution."""

    def __init__(
        self,
        model_path: str | Path | None = DEFAULT_MODEL_PATH,
        *,
        top_k: int = 3,
        model=None,
    ):
        self.top_k = top_k
        self._lock = threading.Lock()
        self._model = model  # an already loaded policy takes precedence over model_path
        self._model_path: Path | None = None
        if model is None and model_path is not None:
            path = Path(model_path)
            if path.is_file():
                self._load(path)

    def _load(self, path: Path) -> None:
        self._model = load_compatible_model(path)
        self._model_path = path if self._model is not None else None

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def model(self):
        """The loaded MaskablePPO (the Shipped model), or None."""
        return self._model

    @property
    def model_path(self) -> Path | None:
        return self._model_path

    def estimate(
        self, board: Board, player: int = 0, *, blocked: Sequence[int] = ()
    ) -> Optional[PolicyEstimate]:
        """Policy distribution + V(s) for the state from `player`'s perspective; None without a model.

        Actions in `blocked` are masked out like illegal ones, so the distribution renormalises without them.
        """
        if self._model is None:
            return None

        import torch

        mask = board.valid_action_mask(player)
        mask[list(blocked)] = False

        with self._lock, torch.no_grad():
            obs_t = self._observation_tensor(board, player)
            device = self._model.policy.device
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)

            distribution = self._model.policy.get_distribution(obs_t, mask_t)
            probs = distribution.distribution.probs.squeeze(0).cpu().numpy()
            value = float(self._model.policy.predict_values(obs_t).item())

        # clean up floating-point artifacts on illegal actions
        probs = np.where(mask, probs, 0.0).astype(np.float64)
        total = probs.sum()
        if total > 0:
            probs /= total

        order = np.argsort(probs)[::-1]
        top_k = [(int(a), float(probs[a])) for a in order[: self.top_k] if probs[a] > 0]
        return PolicyEstimate(
            action=int(np.argmax(probs)),
            probs=probs,
            value=value,
            top_k=top_k,
        )

    def value(self, board: Board, player: int = 0) -> Optional[float]:
        """V(s) only — skips the action distribution, a faster path for the evaluation and Key moments."""
        if self._model is None:
            return None

        import torch

        with self._lock, torch.no_grad():
            return float(self._model.policy.predict_values(self._observation_tensor(board, player)).item())

    def values(self, boards: Sequence[Board], player: int = 0) -> Optional[np.ndarray]:
        """V(s) of several boards from `player`'s perspective in one forward pass; None without a model."""
        if self._model is None:
            return None

        import torch

        obs = np.stack([board.get_observation(player) for board in boards])
        with self._lock, torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self._model.policy.device)
            return self._model.policy.predict_values(obs_t).squeeze(-1).cpu().numpy().astype(float)

    def _observation_tensor(self, board: Board, player: int):
        """The player's observation as a batch-of-one float tensor on the model's device."""
        import torch

        obs = board.get_observation(player)
        return torch.as_tensor(obs, dtype=torch.float32, device=self._model.policy.device).unsqueeze(0)
