# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `scripts/train.py --set key=value --tag name` overrides one hyperparameter and writes
  the run to `results/ablations/<name>/`, apart from the published results.
- `scripts/q_bias.py` compares each DQN's Q-values with the returns it actually gets.
  Without Double DQN, 2 of 3 CartPole seeds overestimate far above the possible
  maximum; with it, the bias is smaller but still there (#19).
- `scripts/stats_report.py` and `src/evaluation/stats.py`: IQM, stratified bootstrap
  intervals, P(PPO > DQN) and an exact permutation test, checked against `rliable`.
  PPO beats DQN in 92% of run pairs (p = 0.010 over both environments), but 3 seeds
  in one environment cannot go below p = 0.05 (#22).

### Changed

- CI installs exact versions from `requirements-ci.txt` (Dependabot raises them) and caches
  `.mypy_cache`: since torch 2.16 a cold type check takes about 20 minutes (#24).
- PPO on LunarLander retuned: 16 environments x 1,024 steps per update in minibatches
  of 64, no value-loss clipping, entropy coefficient 0.005, 2M step budget. Solves
  3/3 seeds (was 1/3) and 3/3 fresh seeds; the tuning history is in
  `results/RESULTS.md` (#2).
- `num_envs` can be set in `config.yaml`; `--num-envs` still overrides it.
- All 12 trained models are kept in `results/models/`, and the noise-robustness study
  is re-run on the current models: tuned PPO is now both the best clean policy and the
  most robust on LunarLander. PPO CartPole was retrained with the current code (3/3
  seeds solved, was 2/3); the DQN runs reproduced bit-for-bit (#17).

## [1.0.0] - 2026-10-01

First tagged release: DQN and PPO implemented from scratch in PyTorch, trained and
evaluated on CartPole-v1 and LunarLander-v3 with 3 seeds each.

### Added

- `scripts/enjoy.py` to watch a trained agent play in a window; replays the
  best-evaluated seed unless `--seed` is given (#1).
- Robustness to sensor noise: a seeded `GaussianObservationNoise` wrapper and
  `scripts/robustness.py`, which evaluates every saved model at 6 noise levels and
  writes `results/ROBUSTNESS.md` and a plot (#5).
- mypy type checking of `src/` and `scripts/` in CI (#4).
- Measured results for all four algorithm/environment pairs (3 seeds, 100 evaluation
  episodes) with plots, GIFs and a generated `results/RESULTS.md`.
- One `scripts/train.py` driven by `config.yaml` and `scripts/make_report.py` for
  plots, GIFs and the results table.
- Sampled-policy evaluation for PPO next to greedy evaluation.
- Seed-aggregated learning curves on an environment-step axis.
- GitHub Actions CI running the test suite.

### Changed

- PPO uses separate actor and critic networks, clipped separately.
- DQN updates every `train_freq` environment steps (CartPole: every 4 steps instead of
  every step, which oscillated and collapsed).
- `load_trained_agent()` and `model_path()` live in `scripts/train.py` instead of being
  copied into each script (#1).

### Fixed

- Early stopping never stopped training; trainers now honour the stop flag.
- PPO's shared trunk let the value gradient (~2000× the policy gradient) swamp the
  policy update after global gradient clipping.
- PPO greedy evaluation sampled actions instead of taking the argmax.
- Observation normalisation raises a clear `ValueError` for observation spaces without a
  fixed shape (#4).

### Earlier development

- 2026-05-26: initial implementation of Double DQN with a dueling architecture and PPO
  with GAE, tests, training scripts and a comparison notebook.

[1.0.0]: https://github.com/wyplerszymon0-lab/reinforcement-learning-agents/releases/tag/v1.0.0
