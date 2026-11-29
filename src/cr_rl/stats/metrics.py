"""Rank measures, correlations and resampling in numpy only (the Coach experiments' statistics).

Match-level weights carry the bootstrap: a resample is a vector of how often each match was drawn,
so a move counts as often as its match.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Callable, Optional

import numpy as np

CI_PERCENTILES = (2.5, 97.5)
Z_95 = NormalDist().inv_cdf(0.975)


def pair_counts(
    scores: np.ndarray, positive: np.ndarray, weights: Optional[np.ndarray] = None
) -> tuple[float, float]:
    """Weighted (correct, pairs) over positive × negative pairs; a tie counts half."""
    weights = np.ones(len(scores)) if weights is None else weights
    values, groups = np.unique(scores, return_inverse=True)
    pos = np.bincount(groups, weights=weights * positive, minlength=len(values))
    neg = np.bincount(groups, weights=weights * ~positive, minlength=len(values))
    below = np.cumsum(neg) - neg
    return float(np.sum(pos * (below + 0.5 * neg))), float(pos.sum() * neg.sum())


def auc(scores: np.ndarray, positive: np.ndarray, weights: Optional[np.ndarray] = None) -> Optional[float]:
    """Probability that a positive scores higher than a negative (ties 0.5); None without both kinds."""
    correct, pairs = pair_counts(scores, positive, weights)
    return correct / pairs if pairs else None


def stratified_pair_accuracy(
    scores: np.ndarray, positive: np.ndarray, strata: np.ndarray, weights: Optional[np.ndarray] = None
) -> Optional[float]:
    """Like `auc`, but positives are compared only with negatives of their own stratum."""
    weights = np.ones(len(scores)) if weights is None else weights
    correct = pairs = 0.0
    for stratum in np.unique(strata):
        inside = strata == stratum
        stratum_correct, stratum_pairs = pair_counts(scores[inside], positive[inside], weights[inside])
        correct += stratum_correct
        pairs += stratum_pairs
    return correct / pairs if pairs else None


def rankdata(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their average rank."""
    _, groups, counts = np.unique(values, return_inverse=True, return_counts=True)
    average = np.cumsum(counts) - (counts - 1) / 2
    return average[groups]


def pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Pearson correlation; None for fewer than two points or a constant series."""
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    return pearson(rankdata(x), rankdata(y))


def fisher_interval(r: float, n: int) -> Optional[list[float]]:
    """95% interval of a correlation from the Fisher z transform."""
    if n <= 3 or abs(r) >= 1:
        return None
    z, half_width = np.arctanh(r), Z_95 / np.sqrt(n - 3)
    return [float(np.tanh(z - half_width)), float(np.tanh(z + half_width))]


def permutation_p_value(x: np.ndarray, y: np.ndarray, permutations: int, seed: int) -> Optional[float]:
    """Two-sided p-value of the correlation of x and y against shuffled y."""
    if pearson(x, y) is None:
        return None
    zx = (x - x.mean()) / x.std()
    zy = (y - y.mean()) / y.std()
    observed = abs(zx @ zy) - 1e-9  # tolerance so a shuffle equal to the observation counts
    rng = np.random.default_rng(seed)
    hits = sum(abs(zx @ zy[rng.permutation(len(y))]) >= observed for _ in range(permutations))
    return (hits + 1) / (permutations + 1)


def bootstrap_intervals(
    statistics: dict[str, Callable[[np.ndarray], Optional[float]]],
    cells: np.ndarray,
    resamples: int,
    seed: int,
) -> tuple[dict[str, Optional[list[float]]], dict[str, int]]:
    """95% percentile intervals of match-weighted statistics, resampling matches within each design cell.

    Also returns how many resamples each statistic kept: a resample where it is undefined (None) is dropped.
    """
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(cells == cell) for cell in np.unique(cells)]
    samples: dict[str, list[float]] = {name: [] for name in statistics}
    for _ in range(resamples):
        drawn = np.concatenate([rng.choice(indices, size=len(indices)) for indices in members])
        weights = np.bincount(drawn, minlength=len(cells)).astype(float)
        for name, statistic in statistics.items():
            value = statistic(weights)
            if value is not None:
                samples[name].append(value)
    intervals = {
        name: [float(bound) for bound in np.percentile(values, CI_PERCENTILES)] if values else None
        for name, values in samples.items()
    }
    return intervals, {name: len(values) for name, values in samples.items()}


def weighted_indices(weights: np.ndarray) -> np.ndarray:
    """Match indices repeated by their bootstrap weight, for statistics that need plain samples."""
    return np.repeat(np.arange(len(weights)), weights.astype(int))


class StratifiedPairs:
    """`stratified_pair_accuracy` of fixed scores, precomputed for many bootstrap weight vectors.

    Each stratum keeps its positive × negative comparison matrix (1 correct, 0.5 tie), so a resample
    costs two small matrix products per stratum.
    """

    def __init__(self, scores: np.ndarray, positive: np.ndarray, strata: np.ndarray):
        self._parts = []
        for stratum in np.unique(strata):
            pos = np.flatnonzero((strata == stratum) & positive)
            neg = np.flatnonzero((strata == stratum) & ~positive)
            diff = scores[pos][:, None] - scores[neg][None, :]
            self._parts.append((pos, neg, (diff > 0) + 0.5 * (diff == 0)))

    def value(self, weights: Optional[np.ndarray] = None) -> Optional[float]:
        weights = np.ones(sum(len(pos) + len(neg) for pos, neg, _ in self._parts)) if weights is None else weights
        correct = pairs = 0.0
        for pos, neg, matrix in self._parts:
            correct += weights[pos] @ matrix @ weights[neg]
            pairs += weights[pos].sum() * weights[neg].sum()
        return float(correct / pairs) if pairs else None


def logistic(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iterations: int = 100) -> np.ndarray:
    """Coefficients of P(y = 1) = logistic(x @ beta) by Newton-Raphson, with a small ridge penalty on every column."""
    beta = np.zeros(x.shape[1])
    for _ in range(iterations):
        p = logistic(x @ beta)
        gradient = x.T @ (y - p) - ridge * beta
        hessian = x.T @ (x * (p * (1 - p))[:, None]) + ridge * np.eye(x.shape[1])
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def reliability_bins(p: np.ndarray, bins: int) -> np.ndarray:
    """Index of each probability's equal-width bin on [0, 1]."""
    return np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Brier score, log loss, expected calibration error (ECE) and the reliability table of predictions p of y."""
    edges = np.linspace(0, 1, bins + 1)
    index = reliability_bins(p, bins)
    table, ece = [], 0.0
    for b in range(bins):
        inside = index == b
        row: dict = {"bin": [round(edges[b], 2), round(edges[b + 1], 2)], "n": int(inside.sum())}
        if inside.any():
            row["mean_p"], row["win_rate"] = float(p[inside].mean()), float(y[inside].mean())
            ece += inside.mean() * abs(row["mean_p"] - row["win_rate"])
        table.append(row)
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "n": int(len(p)),
        "brier": float(np.mean((p - y) ** 2)),
        "brier_base_rate": float(np.mean((y.mean() - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
        "ece": float(ece),
        "mean_p": float(p.mean()),
        "win_rate": float(y.mean()),
        "table": table,
    }


def reliability_statistics(
    p: np.ndarray, y: np.ndarray, owner: np.ndarray, matches: int, bins: int = 10
) -> dict[str, Callable[[np.ndarray], Optional[float]]]:
    """Match-weighted calibration statistics for `bootstrap_intervals`: each bin's win rate, Brier, Brier skill, ECE.

    `owner` is each prediction's match index (0 .. matches − 1); a match's weight counts all its predictions.
    """
    index = reliability_bins(p, bins)
    count, wins, p_sum = (np.zeros((bins, matches)) for _ in range(3))
    np.add.at(count, (index, owner), 1)
    np.add.at(wins, (index, owner), y)
    np.add.at(p_sum, (index, owner), p)
    squared = np.bincount(owner, weights=(p - y) ** 2, minlength=matches)
    positives = np.bincount(owner, weights=y, minlength=matches)
    per_match = np.bincount(owner, minlength=matches)

    def bin_rate(b: int) -> Callable[[np.ndarray], Optional[float]]:
        def rate(w: np.ndarray) -> Optional[float]:
            n = count[b] @ w
            return float(wins[b] @ w / n) if n else None

        return rate

    def brier(w: np.ndarray) -> float:
        return float(squared @ w / (per_match @ w))

    def skill(w: np.ndarray) -> Optional[float]:
        base = positives @ w / (per_match @ w)
        # the Brier score of always predicting the base rate is base(1 − base)
        return float(1 - brier(w) / (base * (1 - base))) if 0 < base < 1 else None

    def ece(w: np.ndarray) -> float:
        n, k, s = count @ w, wins @ w, p_sum @ w
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.abs(s / n - k / n)
        return float(np.nansum(n / n.sum() * gap))

    statistics: dict[str, Callable[[np.ndarray], Optional[float]]] = {f"bin{b}": bin_rate(b) for b in range(bins)}
    statistics.update(brier=brier, brier_skill=skill, ece=ece)
    return statistics
