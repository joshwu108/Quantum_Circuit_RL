"""Prioritized replay integration (reservoir.FastPERBuffer) and determinism guarantees."""
import numpy as np
import pytest
import torch
from reservoir import FastPERBuffer

from quantum_circuit_rl.dqn.agent import DQNAgent
from quantum_circuit_rl.dqn.config import DQNConfig, EnvConfig, EpsilonConfig, ExperimentConfig, ReplayConfig
from quantum_circuit_rl.train import make_buffer, run_experiment, run_round

OBS, ACTS = 8, 4


def per_config(**replay_overrides) -> ExperimentConfig:
    return ExperimentConfig(
        name="tiny_per",
        n_rounds=2,
        episodes_per_round=6,
        target_update_every_episodes=2,
        base_seed=7,
        env=EnvConfig(max_steps=4),
        dqn=DQNConfig(batch_size=4, buffer_size=100, hidden_sizes=(16,)),
        epsilon=EpsilonConfig(start=1.0, end=0.1, decay=0.9),
        replay=ReplayConfig(kind="per", **replay_overrides),
    )


def _agent_with_buffer(cfg: ExperimentConfig, seed: int = 0):
    buf = make_buffer(cfg, (OBS,), seed)
    agent = DQNAgent(OBS, ACTS, cfg.dqn, buf, device="cpu", seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(20):
        s = rng.normal(size=OBS).astype(np.float32)
        agent.buffer.add(s, int(rng.integers(ACTS)), float(rng.normal()), rng.normal(size=OBS).astype(np.float32), False)
    return agent, buf


def test_factory_builds_reservoir_buffer_with_configured_parameters():
    cfg = per_config(alpha=0.7, beta_start=0.3, epsilon=1e-5)
    buf = make_buffer(cfg, (OBS,), seed=0)
    assert isinstance(buf, FastPERBuffer)
    assert buf.capacity == cfg.dqn.buffer_size and buf.obs_shape == (OBS,)
    assert buf.alpha == 0.7 and buf.beta == 0.3 and buf.epsilon == 1e-5


def test_new_transitions_get_max_priority_so_initial_weights_are_one():
    agent, buf = _agent_with_buffer(per_config())
    np.random.seed(0)
    batch = buf.sample(4)
    assert torch.all(batch.is_weights == 1.0)
    assert buf.total_priority == pytest.approx(buf.size)  # every leaf = 1.0 ** alpha


def test_learn_updates_priorities_from_td_errors():
    agent, buf = _agent_with_buffer(per_config())
    np.random.seed(0)
    before = buf.total_priority
    result = agent.learn()
    assert result is not None
    assert buf.total_priority != pytest.approx(before)
    # the sampled leaves now hold (|td| + eps) ** alpha instead of 1.0
    assert buf.total_priority < before or result.td_errors.max() > 1.0


def test_importance_weights_are_in_unit_interval_and_not_all_one_after_updates():
    agent, buf = _agent_with_buffer(per_config())
    np.random.seed(0)
    for _ in range(5):
        agent.learn()
    batch = buf.sample(4)
    w = batch.is_weights
    assert torch.all(w > 0) and torch.all(w <= 1.0)
    assert w.min() < 1.0


def test_alpha_zero_degenerates_to_uniform_probabilities():
    agent, buf = _agent_with_buffer(per_config(alpha=0.0))
    np.random.seed(0)
    agent.learn()
    agent.learn()
    assert buf.total_priority == pytest.approx(buf.size)
    assert torch.all(buf.sample(4).is_weights == 1.0)


def test_linear_beta_schedule():
    rc = ReplayConfig(kind="per", beta_start=0.4, beta_end=1.0)
    assert rc.beta_at(0, 100) == pytest.approx(0.4)
    assert rc.beta_at(99, 100) == pytest.approx(1.0)
    assert rc.beta_at(49.5, 100) == pytest.approx(0.7)
    assert rc.beta_at(500, 100) == pytest.approx(1.0)  # clamps
    rc2 = ReplayConfig(kind="per", beta_start=0.4, beta_end=1.0, beta_anneal_episodes=10)
    assert rc2.beta_at(9, 100) == pytest.approx(1.0)
    assert ReplayConfig(kind="uniform").beta_at(5, 10) is None


def test_run_round_anneals_beta_to_beta_end():
    rr = run_round(per_config(beta_start=0.4, beta_end=1.0), seed=3)
    assert rr.final_beta == pytest.approx(1.0)
    assert len(rr.episodes) == 6 and rr.learn_steps > 0


def test_uniform_round_reports_no_beta():
    cfg = per_config()
    cfg = ExperimentConfig(**{**cfg.__dict__, "replay": ReplayConfig(kind="uniform")})
    assert run_round(cfg, seed=3).final_beta is None


def test_per_round_is_deterministic_for_same_seed():
    cfg = per_config()
    a, b = run_round(cfg, seed=11), run_round(cfg, seed=11)
    assert [e.reward for e in a.episodes] == [e.reward for e in b.episodes]
    assert [e.mean_loss for e in a.episodes] == [e.mean_loss for e in b.episodes]
    assert a.eval[0].circuit == b.eval[0].circuit


def test_per_round_is_independent_of_previous_rounds_in_same_process():
    """FastPERBuffer draws from the legacy global np.random; a round must reseed it."""
    cfg = per_config()
    alone = run_round(cfg, seed=5)
    run_round(cfg, seed=4)  # pollute global RNG state
    after = run_round(cfg, seed=5)
    assert [e.mean_loss for e in alone.episodes] == [e.mean_loss for e in after.episodes]
    assert alone.eval[0].circuit == after.eval[0].circuit


def test_process_isolated_rounds_match_in_process_rounds(tmp_path):
    cfg = per_config()
    serial = run_experiment(cfg, out_dir=tmp_path / "serial", workers=1)
    parallel = run_experiment(cfg, out_dir=tmp_path / "parallel", workers=2)
    for rs, rp in zip(serial.rounds, parallel.rounds):
        assert rs.seed == rp.seed
        assert [e.mean_loss for e in rs.episodes] == [e.mean_loss for e in rp.episodes]
        assert rs.eval[0].circuit == rp.eval[0].circuit


def test_uniform_and_per_share_everything_but_the_buffer():
    cfg_u = ExperimentConfig(**{**per_config().__dict__, "replay": ReplayConfig(kind="uniform")})
    cfg_p = per_config()
    assert cfg_u.dqn == cfg_p.dqn and cfg_u.env == cfg_p.env and cfg_u.epsilon == cfg_p.epsilon


def test_beta_schedule_single_episode_horizon_returns_beta_end():
    assert ReplayConfig(kind="per", beta_start=0.4, beta_end=1.0).beta_at(0, 1) == pytest.approx(1.0)
