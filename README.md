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
  dqn/agent.py    DQN agent (hard/soft target, optional Double DQN / Huber)
  train.py        multi-round protocol, logging to CSV/JSON
  evaluate.py     greedy rollout (separate from training)
  analysis.py     comparison tables and training-curve plots
configs/          bell_paper.yaml (lr 0.1), bell_baseline_lr1e-3.yaml, bell_paper_cap5.yaml
scripts/          train.py, analyze.py
docs/             SPEC.md (paper vs code vs ours), PLAN.md, NOTES_FOR_PRESENTATION.md
tests/            54 tests (gates, env, replay, network, agent, train, analysis)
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

## Status
See `docs/PLAN.md`. Milestone 1 (environment + uniform-replay baseline) is complete;
results are summarised in `results/figures/comparison.md` after running `analyze.py`.
