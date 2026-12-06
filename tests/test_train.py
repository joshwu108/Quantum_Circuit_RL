"""End-to-end tests for the training round / experiment pipeline on tiny configs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantum_circuit_rl.dqn.config import DQNConfig, EnvConfig, EpsilonConfig, ExperimentConfig
from quantum_circuit_rl.env import QuantumCircuitEnv
from quantum_circuit_rl.evaluate import greedy_rollout
from quantum_circuit_rl.tasks import bell_phi_plus
from quantum_circuit_rl.train import run_experiment, run_round


def tiny_config(**overrides) -> ExperimentConfig:
    base = dict(
        name="tiny",
        n_rounds=2,
        episodes_per_round=6,
        eval_episodes=1,
        target_update_every_episodes=2,
        base_seed=7,
        env=EnvConfig(max_steps=4),
        dqn=DQNConfig(batch_size=4, buffer_size=100, hidden_sizes=(16,)),
        epsilon=EpsilonConfig(start=1.0, end=0.1, decay=0.9),
    )
    base.update(overrides)
    return ExperimentConfig(**base)


class ScriptedAgent:
    def __init__(self, env, names):
        self._actions = iter(env.action_names.index(n) for n in names)

    def act(self, obs, epsilon):
        return next(self._actions)


def test_greedy_rollout_reports_success_for_known_solution():
    env = QuantumCircuitEnv(bell_phi_plus(), max_steps=20)
    result = greedy_rollout(ScriptedAgent(env, ["H0", "CNOT01"]), env)
    assert result.success is True
    assert result.length == 2
    assert result.total_reward == 100.0
    assert result.circuit == ["H0", "CNOT01"]
    assert result.fidelity == pytest.approx(1.0)


def test_greedy_rollout_reports_failure_and_truncation():
    env = QuantumCircuitEnv(bell_phi_plus(), max_steps=3)
    result = greedy_rollout(ScriptedAgent(env, ["T0"] * 3), env)
    assert result.success is False and result.length == 3 and result.total_reward == 0.0


def test_run_round_returns_logs_for_every_episode():
    cfg = tiny_config()
    rr = run_round(cfg, seed=3)
    assert rr.seed == 3
    assert len(rr.episodes) == cfg.episodes_per_round
    first = rr.episodes[0]
    assert first.episode == 0 and 1 <= first.length <= cfg.env.max_steps
    assert first.epsilon == pytest.approx(1.0)
    assert rr.episodes[1].epsilon == pytest.approx(0.9)
    assert all(e.reward in (0.0, 100.0) for e in rr.episodes)
    assert all(e.success == (e.reward == 100.0) for e in rr.episodes)
    assert len(rr.eval) == cfg.eval_episodes
    assert isinstance(rr.eval_success, bool)
    # losses are None until the buffer holds a batch, then finite floats
    losses = [e.mean_loss for e in rr.episodes if e.mean_loss is not None]
    assert losses and all(np.isfinite(losses))
    assert rr.learn_steps > 0


def test_run_round_is_deterministic_for_same_seed():
    cfg = tiny_config()
    a, b = run_round(cfg, seed=11), run_round(cfg, seed=11)
    assert [e.reward for e in a.episodes] == [e.reward for e in b.episodes]
    assert [e.length for e in a.episodes] == [e.length for e in b.episodes]
    assert [e.mean_loss for e in a.episodes] == [e.mean_loss for e in b.episodes]
    assert a.eval[0].circuit == b.eval[0].circuit


def test_run_round_differs_across_seeds():
    cfg = tiny_config(episodes_per_round=10)
    a, b = run_round(cfg, seed=1), run_round(cfg, seed=2)
    assert [e.length for e in a.episodes] != [e.length for e in b.episodes]


def test_run_experiment_writes_results(tmp_path: Path):
    cfg = tiny_config()
    out = run_experiment(cfg, out_dir=tmp_path)
    assert out.n_rounds == 2
    assert 0.0 <= out.eval_success_rate <= 1.0
    assert (tmp_path / "config.yaml").exists()
    episodes = pd.read_csv(tmp_path / "episodes.csv")
    assert len(episodes) == cfg.n_rounds * cfg.episodes_per_round
    assert {"round", "seed", "episode", "reward", "length", "success", "epsilon", "mean_loss"} <= set(episodes.columns)
    rounds = pd.read_csv(tmp_path / "rounds.csv")
    assert len(rounds) == 2 and {"seed", "eval_success", "eval_length", "first_success_episode"} <= set(rounds.columns)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["eval_success_rate"] == out.eval_success_rate
    assert summary["seeds"] == [7, 8]


def test_episode_log_records_start_state_q_diagnostics():
    cfg = tiny_config()
    rr = run_round(cfg, seed=3)
    e = rr.episodes[-1]
    assert np.isfinite(e.q0_max) and 0 <= e.q0_greedy_action < 6
    assert e.mean_is_weight == pytest.approx(1.0)
    assert e.mean_abs_td is not None and np.isfinite(e.mean_abs_td)
    assert rr.greedy_flips == sum(
        a.q0_greedy_action != b.q0_greedy_action for a, b in zip(rr.episodes, rr.episodes[1:])
    )
