import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import stats

REF = json.loads((Path(__file__).parent / "fixtures" / "rliable_reference.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", ["continuous", "ties"])
def test_point_estimates_match_rliable(case):
    ref = REF[case]
    x, y = np.array(ref["x"]), np.array(ref["y"])
    assert stats.iqm(x) == pytest.approx(ref["iqm"], abs=1e-12)
    assert stats.mean_of_task_means(x) == pytest.approx(ref["mean"], abs=1e-12)
    assert stats.probability_of_improvement(x, y) == pytest.approx(ref["poi"], abs=1e-12)


@pytest.mark.parametrize("case", ["continuous", "ties"])
def test_bootstrap_intervals_agree_with_rliable(case):
    # Different random generators, so only close: 50,000 resamples each.
    ref = REF[case]
    x, y = np.array(ref["x"]), np.array(ref["y"])
    for got, want in [
        (stats.bootstrap_ci(x, stats.iqm), ref["iqm_ci"]),
        (stats.bootstrap_ci(x, stats.mean_of_task_means), ref["mean_ci"]),
        (stats.improvement_ci(x, y, reps=20_000), ref["poi_ci"]),
    ]:
        assert got == pytest.approx(want, abs=0.02)


def test_iqm_cuts_nothing_from_three_runs():
    scores = np.array([[0.0], [1.0], [100.0]])
    assert stats.iqm(scores) == pytest.approx(np.mean(scores))
    # pooled over two tasks (6 values) it cuts one from each end
    two = np.array([[0.0, 5.0], [1.0, 6.0], [100.0, 7.0]])
    assert stats.iqm(two) == pytest.approx(np.mean([1.0, 5.0, 6.0, 7.0]))


def test_permutation_p_matches_exact_mann_whitney():
    ref = REF["mann_whitney_exact"]
    assert stats.permutation_p(np.array(ref["x"]), np.array(ref["y"])) == pytest.approx(ref["p"], abs=1e-12)


def test_three_runs_against_three_never_go_below_one_in_twenty():
    clear_win = stats.permutation_p(np.array([10.0, 11.0, 12.0]), np.array([0.0, 1.0, 2.0]))
    assert clear_win == pytest.approx(1 / 20)
    assert stats.distinct_resamples(3) == 10
    # two tasks, each a clear win: 1 of 20 x 20 splits
    x = np.array([[10.0, 10.0], [11.0, 11.0], [12.0, 12.0]])
    assert stats.permutation_p(x, x - 10) == pytest.approx(1 / 400)


def test_bootstrap_interval_stays_between_worst_and_best_seed():
    runs = np.array([[310.2], [479.0], [500.0]])
    low, high = stats.bootstrap_ci(runs, stats.mean_of_task_means, reps=5_000)
    assert 310.2 <= low and high <= 500.0


def test_variance_split_adds_up():
    rng = np.random.default_rng(0)
    episodes = rng.normal(0, 1, (3, 100)) + np.array([[0.0], [5.0], [10.0]])
    v = stats.variance_split(episodes)
    assert v["between_seed_std"] ** 2 + v["within_seed_std"] ** 2 == pytest.approx(np.var(episodes))
    assert v["between_seed_share"] > 0.9
    assert stats.variance_split(np.full((3, 5), 500.0))["between_seed_share"] == 0.0


def test_normalize_maps_references_to_zero_and_one():
    assert stats.normalize(np.array([-189.8, 200.0]), -189.8, 200.0) == pytest.approx([0.0, 1.0])
