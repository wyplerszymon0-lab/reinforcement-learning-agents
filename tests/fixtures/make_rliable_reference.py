"""
Writes tests/fixtures/rliable_reference.json: numbers from the reference package rliable
(Agarwal et al. 2021) and from scipy, for tests/test_stats.py to check src/evaluation/stats.py.

Needs `pip install rliable==1.2.0` (it pulls scipy and arch); the project itself does not.
Usage:
    python tests/fixtures/make_rliable_reference.py
"""
import json
from pathlib import Path

import numpy as np
import scipy.stats
from rliable import library as rly
from rliable import metrics

rng = np.random.default_rng(22)
cases = {
    # 10 runs x 3 tasks, continuous: bootstrap intervals are smooth enough to compare
    "continuous": (rng.normal(1.0, 0.3, (10, 3)), rng.normal(0.8, 0.4, (10, 3))),
    # 3 runs x 2 tasks with ties, like the published DQN/PPO scores
    "ties": (np.array([[1.0, 0.9], [1.0, 1.2], [0.7, 1.1]]), np.array([[1.0, 1.2], [1.0, 0.8], [1.0, 1.0]])),
}
out = {}
for name, (x, y) in cases.items():
    pe, ci = rly.get_interval_estimates(
        {"x": x}, lambda s: np.array([metrics.aggregate_iqm(s), metrics.aggregate_mean(s)]),
        reps=50_000, random_state=np.random.RandomState(0),
    )
    poi_pe, poi_ci = rly.get_interval_estimates(
        {"xy": [x, y]}, lambda a, b: np.array([metrics.probability_of_improvement(a, b)]),
        reps=50_000, random_state=np.random.RandomState(0),
    )
    out[name] = {
        "x": x.tolist(),
        "y": y.tolist(),
        "iqm": float(pe["x"][0]),
        "mean": float(pe["x"][1]),
        "iqm_ci": ci["x"][:, 0].tolist(),
        "mean_ci": ci["x"][:, 1].tolist(),
        "poi": float(poi_pe["xy"][0]),
        "poi_ci": poi_ci["xy"][:, 0].tolist(),
    }
# Exact one-sided Mann-Whitney p for one task without ties = the permutation p-value.
a, b = cases["continuous"][0][:4, 0], cases["continuous"][1][:3, 0]
out["mann_whitney_exact"] = {
    "x": a.tolist(),
    "y": b.tolist(),
    "p": float(scipy.stats.mannwhitneyu(a, b, alternative="greater", method="exact").pvalue),
}
path = Path(__file__).with_name("rliable_reference.json")
path.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1)[:1500])
