"""
How sure is the DQN vs PPO comparison with 3 seeds? (issue #22)

1. Re-evaluates every published model on the same 100 greedy episodes as train.py
   (evaluation env seeded 10_000 + seed) and checks the means match results/runs/*.json.
   Plays a random policy on the same episodes as the low reference.
2. Normalizes each run's score: 0 = random policy, 1 = solve threshold.
3. Reports mean and IQM over both environments with stratified bootstrap 95%
   intervals, P(PPO > DQN), and how the spread splits between seeds and episodes.

Writes results/eval_episodes.json (per-episode returns), results/stats.json and
results/STATS.md.

Usage:
    python scripts/stats_report.py           # re-evaluate (about a minute on 4 processes)
    python scripts/stats_report.py --cached  # reuse results/eval_episodes.json
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import gymnasium as gym
import numpy as np

from scripts.train import ENVS, ROOT, EVAL_EPISODES
from src.evaluation import stats

RESULTS = ROOT / "results"
ALGOS = {"dqn": "DQN", "ppo": "PPO"}
ENV_NAMES = {"cartpole": "CartPole-v1", "lunarlander": "LunarLander-v3"}
REPS = 50_000


def eval_seed(seed: int) -> int:
    """train.py seeds its evaluation env with this before the first episode."""
    return 10_000 + seed


def play_model(run_file: str) -> tuple[str, list[float]]:
    """Greedy returns of one saved model, replaying train.py's evaluation episodes."""
    import torch

    from scripts.train import load_trained_agent

    torch.set_num_threads(1)
    run = json.loads(Path(run_file).read_text(encoding="utf-8"))
    agent = load_trained_agent(run, RESULTS)
    env = gym.make(run["env_id"])
    env.reset(seed=eval_seed(run["seed"]))
    returns = []
    for _ in range(EVAL_EPISODES):
        obs, _ = env.reset()
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.act(obs, training=False))
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return Path(run_file).stem, returns


def play_random(env_id: str, seed: int) -> list[float]:
    """Uniform random actions on the same evaluation episodes as the seed's models."""
    env = gym.make(env_id)
    env.reset(seed=eval_seed(seed))
    env.action_space.seed(eval_seed(seed))
    returns = []
    for _ in range(EVAL_EPISODES):
        env.reset()
        done, total = False, 0.0
        while not done:
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return returns


def evaluate_all(workers: int) -> dict:
    run_files = sorted((RESULTS / "runs").glob("*.json"))
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in run_files}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        played = dict(pool.map(play_model, [str(p) for p in run_files]))
    for name, returns in played.items():
        stored = runs[name]["evaluation"]["mean_reward"]
        if abs(float(np.mean(returns)) - stored) > 1e-6:
            raise RuntimeError(f"{name}: re-evaluated mean {np.mean(returns)} != stored {stored}")
    seeds = sorted({r["seed"] for r in runs.values()})
    random = {env: {str(s): play_random(env_id, s) for s in seeds} for env, (env_id, _) in ENVS.items()}
    return {"episodes": EVAL_EPISODES, "models": played, "random": random}


def score_matrix(data: dict, algo: str) -> tuple[np.ndarray, list[int]]:
    """Mean evaluation return per run, shape (seeds, environments)."""
    seeds = sorted({int(k.rsplit("seed", 1)[1]) for k in data["models"] if k.startswith(algo + "_")})
    m = np.array([[np.mean(data["models"][f"{algo}_{env}_seed{s}"]) for env in ENVS] for s in seeds])
    return m, seeds


def analyse(data: dict) -> dict:
    low = {env: float(np.mean([np.mean(v) for v in data["random"][env].values()])) for env in ENVS}
    high = {env: ENVS[env][1] for env in ENVS}
    raw = {a: score_matrix(data, a)[0] for a in ALGOS}
    norm = {
        a: np.column_stack([stats.normalize(raw[a][:, j], low[env], high[env]) for j, env in enumerate(ENVS)])
        for a in ALGOS
    }
    aggregates = {"mean": stats.mean_of_task_means, "iqm": stats.iqm}
    out: dict = {
        "random_policy": low,
        "threshold": high,
        "runs_per_env": raw["dqn"].shape[0],
        "distinct_resamples_per_env": stats.distinct_resamples(raw["dqn"].shape[0]),
        "aggregate": {},
        "per_env": {},
        "improvement": {},
        "variance": {},
    }
    for a in ALGOS:
        out["aggregate"][a] = {
            name: {"value": f(norm[a]), "ci": stats.bootstrap_ci(norm[a], f, reps=REPS)}
            for name, f in aggregates.items()
        }
        for j, env in enumerate(ENVS):
            col = raw[a][:, [j]]
            out["per_env"].setdefault(env, {})[a] = {
                "runs": [float(v) for v in col[:, 0]],
                "mean": float(col.mean()),
                "ci": stats.bootstrap_ci(col, stats.mean_of_task_means, reps=REPS),
            }
            seeds = score_matrix(data, a)[1]
            episodes = np.array([data["models"][f"{a}_{env}_seed{s}"] for s in seeds])
            out["variance"].setdefault(env, {})[a] = stats.variance_split(episodes)
    out["improvement"]["all"] = {
        "value": stats.probability_of_improvement(norm["ppo"], norm["dqn"]),
        "ci": stats.improvement_ci(norm["ppo"], norm["dqn"], reps=REPS),
        "permutation_p": stats.permutation_p(norm["ppo"], norm["dqn"]),
    }
    for j, env in enumerate(ENVS):
        x, y = norm["ppo"][:, [j]], norm["dqn"][:, [j]]
        out["improvement"][env] = {
            "value": stats.probability_of_improvement(x, y),
            "ci": stats.improvement_ci(x, y, reps=REPS),
            "permutation_p": stats.permutation_p(x, y),
        }
    return out


def ci_text(ci: list | tuple, digits: int = 2) -> str:
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def markdown(res: dict) -> str:
    n, k = res["runs_per_env"], res["distinct_resamples_per_env"]
    lines = [
        "# How sure is DQN vs PPO? (issue #22)",
        "",
        "Generated by `python scripts/stats_report.py`. Every model is re-evaluated on the same",
        f"{res.get('episodes', EVAL_EPISODES)} greedy episodes as in training; the means match `results/runs/*.json`.",
        f"{n} seeds per configuration; a bootstrap over {n} seeds can draw only {k} different sets,",
        "so the intervals below are coarse. 95% percentile intervals, stratified bootstrap,",
        f"{REPS:,} resamples, seed 0.",
        "",
        "## Normalized score over both environments",
        "",
        "0 = random policy, 1 = solve threshold. "
        + ", ".join(
            f"{ENV_NAMES[e]}: random {res['random_policy'][e]:.1f}, threshold {res['threshold'][e]:.0f}"
            for e in ENVS
        )
        + ".",
        "",
        "| Algorithm | Mean [95% CI] | IQM [95% CI] |",
        "| :--- | ---: | ---: |",
    ]
    for a, label in ALGOS.items():
        cells = [
            f"{res['aggregate'][a][m]['value']:.3f} {ci_text(res['aggregate'][a][m]['ci'])}"
            for m in ("mean", "iqm")
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Mean evaluation return per environment",
        "",
        "| Environment | Algorithm | Seeds | Mean [95% CI] |",
        "| :--- | :--- | :--- | ---: |",
    ]
    for env in ENVS:
        for a, label in ALGOS.items():
            e = res["per_env"][env][a]
            runs = ", ".join(f"{v:.1f}" for v in e["runs"])
            lines.append(f"| {ENV_NAMES[env]} | {label} | {runs} | {e['mean']:.1f} {ci_text(e['ci'], 1)} |")
    lines += [
        "",
        "## Probability that a PPO run beats a DQN run",
        "",
        "The bootstrap interval cannot reach past the best or worst seed, so with 3 seeds it",
        "can look certain. The exact permutation test shows the floor: 3 runs against 3 split",
        "only 20 ways, so its one-sided p-value is never below 1/20 = 0.05. Over both",
        "environments runs are swapped only within an environment (20 x 20 = 400 splits).",
        "",
        "| Scope | P(PPO > DQN) [95% CI] | Permutation p (one-sided) |",
        "| :--- | ---: | ---: |",
    ]
    for scope in ["all", *ENVS]:
        i = res["improvement"][scope]
        name = "Both environments" if scope == "all" else ENV_NAMES[scope]
        lines.append(f"| {name} | {i['value']:.2f} {ci_text(i['ci'])} | {i['permutation_p']:.3f} |")
    lines += [
        "",
        "## Where the spread comes from",
        "",
        "Standard deviation of the evaluation return between seeds (of the seed means) and",
        "between episodes of one seed, and the share of the total variance that lies between seeds.",
        "",
        "| Environment | Algorithm | Between seeds | Within a seed | Share between seeds |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for env in ENVS:
        for a, label in ALGOS.items():
            v = res["variance"][env][a]
            lines.append(
                f"| {ENV_NAMES[env]} | {label} | {v['between_seed_std']:.1f} | "
                f"{v['within_seed_std']:.1f} | {v['between_seed_share']:.1%} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cached", action="store_true", help="reuse results/eval_episodes.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cache = RESULTS / "eval_episodes.json"
    if args.cached:
        data = json.loads(cache.read_text(encoding="utf-8"))
    else:
        data = evaluate_all(args.workers)
        cache.write_text(json.dumps(data), encoding="utf-8")
    res = analyse(data)
    res["episodes"] = data["episodes"]
    (RESULTS / "stats.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (RESULTS / "STATS.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))


if __name__ == "__main__":
    main()
