# Quantum circuit design with DQN: uniform replay vs. prioritized replay

Reproduction and extension of *Reinforcement Learning for Quantum Circuit Design:
Using Matrix Representations* (arXiv:2501.16509), forward matrix MDP, Bell `|Phi+>`
task, with a PyTorch DQN and a Gymnasium environment. Milestone 2 swaps the uniform
replay buffer for `reservoir.FastPERBuffer`.

## Layout
```
quantum_circuit_rl/
  gates.py        gate matrices, Kronecker embedding, CNOT, unitary fidelity
  tasks.py        Task = action set + target unitary (bell_phi_plus)
  env.py          QuantumCircuitEnv (Gymnasium): S' = A S, reward 100 on F > 0.99
  dqn/config.py   validated hyperparameter dataclasses + YAML loader
  dqn/network.py  MLP Q-network (128-128 by default)
  dqn/replay.py   UniformReplayBuffer with a FastPERBuffer-compatible batch API
  compare.py      paired bootstrap CIs, exact McNemar, LaTeX tables
  dqn/agent.py    DQN agent (hard/soft target, optional Double DQN / Huber)
  train.py        multi-round protocol, logging to CSV/JSON
  evaluate.py     greedy rollout (separate from training)
  analysis.py     comparison tables and training-curve plots
configs/          bell_paper.yaml, bell_baseline_lr1e-3.yaml, bell_paper_cap5.yaml,
                  bell_per_lr1e-3.yaml, bell_per_noIS_lr1e-3.yaml (beta = 0 ablation)
scripts/          train.py, analyze.py, run_m2_sweep.py, compare.py
docs/             SPEC.md, PLAN.md, RESULTS.md, NOTES_FOR_PRESENTATION.md
tests/            82 tests (gates, env, replay, PER, network, agent, train, compare, analysis)
```

## Setup
```bash
uv sync --dev          # Python 3.12, torch, gymnasium, numpy, pandas, matplotlib, pytest
uv run pytest -q
```

## Run
```bash
uv run python scripts/train.py --config configs/bell_paper.yaml            # 100 rounds x 100 episodes
uv run python scripts/train.py --config configs/bell_paper.yaml --rounds 5 # quick check
uv run python scripts/analyze.py results/bell_dqn_uniform_paper results/bell_dqn_uniform_lr1e-3 --out results/figures
```
Each run writes `config.yaml`, `episodes.csv` (per-episode reward / length / success /
epsilon / loss), `rounds.csv` (per-seed greedy evaluation, first-success episode) and
`summary.json`.

## Uniform vs. PER comparison (milestone 2)
```bash
uv run python scripts/run_m2_sweep.py --workers 12 --out results/m2      # 8 runs x 100 seeds
uv run python scripts/compare.py --results results/m2 --out results/m2/figures
```
`compare.py` writes paired-bootstrap tables (CSV + LaTeX), the learning-rate control
table and the beta = 0 ablation, plus `eval_success.png`, `first_success.png`,
`q0_curves.png` and per-cell training curves.

## Status and findings
See `docs/PLAN.md` for milestones and `docs/RESULTS.md` for the full results. Short
version: the uniform baseline reaches 95 % greedy success at lr 1e-3 (paper: 33 % at
lr 0.1); PER is neutral at lr 1e-3 and lifts success from 10 % to 57 % at the paper's
lr 0.1, mostly by compensating for the over-large step size.
