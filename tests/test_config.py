from pathlib import Path

import pytest

from quantum_circuit_rl.dqn.config import EpsilonConfig, ExperimentConfig, load_config

CONFIGS = sorted(Path("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_shipped_configs_load_and_round_trip(path):
    cfg = load_config(str(path))
    assert cfg.env.task == "bell_phi_plus"
    assert cfg.dqn.hidden_sizes == (128, 128)
    assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg


def test_paper_config_matches_paper_hyperparameters():
    cfg = load_config("configs/bell_paper.yaml")
    assert (cfg.dqn.gamma, cfg.dqn.batch_size, cfg.dqn.buffer_size) == (0.95, 64, 10_000)
    assert cfg.dqn.learning_rate == 0.1 and cfg.env.max_steps == 20
    assert (cfg.n_rounds, cfg.episodes_per_round) == (100, 100)
    assert cfg.env.success_reward == 100.0 and cfg.env.step_reward == 0.0


def test_epsilon_schedules():
    exp = EpsilonConfig(start=0.9, end=0.05, decay=0.995)
    assert exp.value(0) == 0.9 and exp.value(1) == pytest.approx(0.9 * 0.995)
    assert exp.value(10_000) == 0.05
    lin = EpsilonConfig(start=1.0, end=0.0, schedule="linear", linear_episodes=10)
    assert lin.value(5) == pytest.approx(0.5) and lin.value(50) == 0.0
