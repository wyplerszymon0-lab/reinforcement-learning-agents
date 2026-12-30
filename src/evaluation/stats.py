"""
Statistics for comparing RL algorithms over a few runs.

Follows Agarwal et al. (2021), "Deep Reinforcement Learning at the Edge of the
Statistical Precipice", and matches their reference package `rliable` (checked in
tests/test_stats.py against numbers it produced).

Scores are arranged as a matrix of shape (runs, tasks): one final score per
training run (seed) and environment.
"""
from typing import Callable

import numpy as np

Aggregate = Callable[[np.ndarray], float]


def _runs_by_tasks(scores: np.ndarray) -> np.ndarray:
    """A 1-D array is the runs of one task: make it a (runs, 1) matrix."""
    a = np.asarray(scores, dtype=float)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def normalize(scores: np.ndarray, low: float, high: float) -> np.ndarray:
    """(score - low) / (high - low): 0 is the low reference (e.g. a random policy), 1 the high one."""
    return (np.asarray(scores, dtype=float) - low) / (high - low)


def iqm(scores: np.ndarray) -> float:
    """Interquartile mean: the mean after cutting int(25% of n) values from each end of all scores pooled.

    Same as scipy.stats.trim_mean(scores, 0.25, axis=None), which rliable uses.
    With 3 runs on one task nothing is cut, so the IQM equals the mean.
    """
    flat = np.sort(np.asarray(scores, dtype=float), axis=None)
    cut = int(0.25 * flat.size)
    return float(np.mean(flat[cut : flat.size - cut]))


def mean_of_task_means(scores: np.ndarray) -> float:
    return float(np.mean(np.mean(scores, axis=0)))


def probability_of_improvement(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y): chance that a run of X beats a run of Y on the same task, ties count half,
    averaged over tasks. Equals the Mann-Whitney U statistic / (n_x * n_y) per task."""
    x, y = _runs_by_tasks(x), _runs_by_tasks(y)
    per_task = []
    for t in range(x.shape[1]):
        a, b = x[:, t][:, None], y[:, t][None, :]
        per_task.append(np.mean((a > b) + 0.5 * (a == b)))
    return float(np.mean(per_task))


def permutation_p(x: np.ndarray, y: np.ndarray) -> float:
    """Exact one-sided p-value for "X tends to beat Y": the share of all ways to re-split the
    pooled runs of each task into groups of X's and Y's size whose P(X > Y) is at least the
    observed one. Runs are only swapped within a task. With 3 runs against 3 one task
    splits only C(6, 3) = 20 ways, so p can never be smaller than 1/20 = 0.05."""
    from itertools import combinations, product

    x, y = _runs_by_tasks(x), _runs_by_tasks(y)
    nx = x.shape[0]
    pooled = [np.concatenate([x[:, t], y[:, t]]) for t in range(x.shape[1])]
    observed = probability_of_improvement(x, y)
    splits = [list(combinations(range(p.size), nx)) for p in pooled]
    hits = total = 0
    for choice in product(*splits):
        xs, ys = [], []
        for p, chosen in zip(pooled, choice):
            mask = np.zeros(p.size, dtype=bool)
            mask[list(chosen)] = True
            xs.append(p[mask])
            ys.append(p[~mask])
        hits += probability_of_improvement(np.column_stack(xs), np.column_stack(ys)) >= observed - 1e-12
        total += 1
    return hits / total


def _resample(scores: np.ndarray, rng: np.random.Generator, reps: int) -> np.ndarray:
    """reps stratified bootstrap samples: runs drawn with replacement within each task.
    Shape (reps, runs, tasks)."""
    runs, tasks = scores.shape
    idx = rng.integers(0, runs, size=(reps, runs, tasks))
    return np.take_along_axis(np.broadcast_to(scores, (reps, runs, tasks)), idx, axis=1)


def bootstrap_ci(
    scores: np.ndarray, stat: Aggregate, reps: int = 50_000, size: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile confidence interval of stat(scores) from a stratified bootstrap over runs."""
    samples = _resample(np.asarray(scores, dtype=float), np.random.default_rng(seed), reps)
    values = np.array([stat(s) for s in samples])
    tail = (1 - size) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def improvement_ci(
    x: np.ndarray, y: np.ndarray, reps: int = 50_000, size: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile confidence interval of P(X > Y); X and Y are resampled independently."""
    rng = np.random.default_rng(seed)
    xs = _resample(np.asarray(x, dtype=float), rng, reps)
    ys = _resample(np.asarray(y, dtype=float), rng, reps)
    values = np.array([probability_of_improvement(a, b) for a, b in zip(xs, ys)])
    tail = (1 - size) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def distinct_resamples(runs: int) -> int:
    """How many different multisets a bootstrap can draw from `runs` runs: C(2n - 1, n).
    For 3 runs only 10, so a 3-seed interval can take very few values, and it never
    reaches past the best or the worst seed."""
    from math import comb

    return comb(2 * runs - 1, runs)


def variance_split(episode_returns: np.ndarray) -> dict[str, float]:
    """Split the spread of evaluation returns of one configuration into seeds and episodes.

    episode_returns has shape (runs, episodes). Returns the standard deviation of the
    run means (between seeds), the mean within-run standard deviation (between episodes),
    and the share of total variance that lies between seeds.
    """
    r = np.asarray(episode_returns, dtype=float)
    between = float(np.var(r.mean(axis=1)))
    within = float(np.mean(np.var(r, axis=1)))
    total = between + within
    return {
        "between_seed_std": between**0.5,
        "within_seed_std": within**0.5,
        "between_seed_share": between / total if total > 0 else 0.0,
    }
