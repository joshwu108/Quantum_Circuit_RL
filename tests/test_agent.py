import numpy as np
import pytest
import torch

from quantum_circuit_rl.dqn.agent import DQNAgent
from quantum_circuit_rl.dqn.config import DQNConfig
from quantum_circuit_rl.dqn.replay import UniformReplayBuffer

OBS, ACTS = 8, 4


def make_agent(**overrides):
    cfg = DQNConfig(**{"batch_size": 4, "learning_rate": 1e-3, **overrides})
    buf = UniformReplayBuffer(capacity=100, obs_shape=(OBS,), seed=0)
    return DQNAgent(obs_dim=OBS, n_actions=ACTS, config=cfg, buffer=buf, device="cpu", seed=0), buf


def _fill(buf, n):
    rng = np.random.default_rng(0)
    for _ in range(n):
        s = rng.normal(size=OBS).astype(np.float32)
        buf.add(s, int(rng.integers(ACTS)), float(rng.normal()), rng.normal(size=OBS).astype(np.float32), bool(rng.integers(2)))


def test_greedy_action_is_argmax_of_q_values():
    agent, _ = make_agent()
    obs = np.ones(OBS, dtype=np.float32)
    with torch.no_grad():
        q = agent.q_network(torch.from_numpy(obs).unsqueeze(0))
    assert agent.act(obs, epsilon=0.0) == int(q.argmax())


def test_epsilon_one_explores_uniformly():
    agent, _ = make_agent()
    obs = np.ones(OBS, dtype=np.float32)
    actions = {agent.act(obs, epsilon=1.0) for _ in range(200)}
    assert actions == set(range(ACTS))


def test_act_is_reproducible_for_same_seed():
    a1, _ = make_agent()
    a2, _ = make_agent()
    obs = np.ones(OBS, dtype=np.float32)
    assert [a1.act(obs, 1.0) for _ in range(20)] == [a2.act(obs, 1.0) for _ in range(20)]


def test_learn_returns_none_when_buffer_too_small():
    agent, buf = make_agent()
    _fill(buf, 2)
    assert agent.learn() is None


def test_learn_returns_finite_loss_and_changes_parameters():
    agent, buf = make_agent()
    _fill(buf, 20)
    before = [p.detach().clone() for p in agent.q_network.parameters()]
    result = agent.learn()
    assert result is not None and np.isfinite(result.loss)
    assert result.td_errors.shape == (4,)
    assert any(not torch.equal(b, p.detach()) for b, p in zip(before, agent.q_network.parameters()))


def test_learn_reduces_loss_on_repeated_updates():
    agent, buf = make_agent(learning_rate=1e-2)
    _fill(buf, 4)  # exactly one batch -> same batch each time
    first = agent.learn().loss
    for _ in range(50):
        last = agent.learn().loss
    assert last < first


def test_td_target_uses_zero_bootstrap_on_terminal():
    agent, _ = make_agent(gamma=0.9)
    s2 = torch.zeros(2, OBS)
    r = torch.tensor([1.0, 1.0])
    d = torch.tensor([1.0, 0.0])
    target = agent.compute_td_target(r, s2, d)
    assert target[0].item() == pytest.approx(1.0)
    with torch.no_grad():
        assert target[1].item() == pytest.approx(1.0 + 0.9 * agent.target_network(s2[1:2]).max().item())


def test_hard_target_update_copies_weights():
    agent, buf = make_agent(target_update="hard")
    _fill(buf, 20)
    agent.learn()
    assert any(not torch.equal(a, b) for a, b in zip(agent.q_network.parameters(), agent.target_network.parameters()))
    agent.update_target_network()
    assert all(torch.equal(a, b) for a, b in zip(agent.q_network.parameters(), agent.target_network.parameters()))


def test_soft_target_update_moves_partially():
    agent, buf = make_agent(target_update="soft", target_tau=0.5)
    _fill(buf, 20)
    agent.learn()
    q = [p.detach().clone() for p in agent.q_network.parameters()]
    t = [p.detach().clone() for p in agent.target_network.parameters()]
    agent.update_target_network()
    for qp, tp, newp in zip(q, t, agent.target_network.parameters()):
        torch.testing.assert_close(newp.detach(), 0.5 * tp + 0.5 * qp)


def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        DQNConfig(gamma=1.5)
    with pytest.raises(ValueError):
        DQNConfig(target_update="sometimes")


def test_learn_result_reports_unweighted_td_and_mean_is_weight():
    agent, buf = make_agent()
    _fill(buf, 20)
    result = agent.learn()
    assert result.mean_abs_td == pytest.approx(float(np.mean(result.td_errors)))
    assert result.mean_is_weight == 1.0  # uniform replay has unit weights


def test_start_state_q_values_have_one_entry_per_action():
    agent, _ = make_agent()
    q0 = agent.q_values(np.zeros(OBS, dtype=np.float32))
    assert q0.shape == (ACTS,) and np.all(np.isfinite(q0))
