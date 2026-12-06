"""Tests for the Gymnasium quantum-circuit-design environment (forward matrix MDP).

MDP from arXiv:2501.16509, Sec. 2 and Appendix "Reward Calculation":
  state S (2^n x 2^n unitary), S0 = I, transition S' = A @ S,
  reward 100 iff |Tr(S'^dag U)|/2^n > 0.99 else 0, episode capped at max_steps gates.
"""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from quantum_circuit_rl import gates
from quantum_circuit_rl.env import QuantumCircuitEnv
from quantum_circuit_rl.tasks import bell_phi_plus

S2 = 1 / np.sqrt(2)


@pytest.fixture
def env():
    return QuantumCircuitEnv(task=bell_phi_plus(), max_steps=20)


def test_action_names_match_paper_table5(env):
    assert env.action_names == ["H0", "H1", "T0", "T1", "CNOT01", "CNOT10"]
    assert env.action_space.n == 6


def test_reset_returns_identity_observation(env):
    obs, info = env.reset(seed=0)
    assert obs.dtype == np.float32
    assert obs.shape == (2 * 16,)
    np.testing.assert_allclose(env.unitary, np.eye(4))
    np.testing.assert_allclose(obs[:16], np.eye(4).flatten())  # real part
    np.testing.assert_allclose(obs[16:], 0.0)  # imaginary part
    # |Tr(I^dag U)| / 4 = |Tr(U)| / 4 = sqrt(2)/4
    assert info["fidelity"] == pytest.approx(np.sqrt(2) / 4)
    assert info["circuit"] == []


def test_observation_is_real_then_imag_flattened(env):
    env.reset(seed=0)
    obs, *_ = env.step(env.action_names.index("T0"))
    t0 = gates.embed_single_qubit_gate("T", 0, 2)
    np.testing.assert_allclose(obs[:16], t0.real.flatten(), atol=1e-6)
    np.testing.assert_allclose(obs[16:], t0.imag.flatten(), atol=1e-6)


def test_hadamard_then_cnot_reaches_bell_target(env):
    env.reset(seed=0)
    obs, r, terminated, truncated, info = env.step(env.action_names.index("H0"))
    assert r == 0.0 and not terminated and not truncated
    obs, r, terminated, truncated, info = env.step(env.action_names.index("CNOT01"))
    assert r == 100.0
    assert terminated and not truncated
    assert info["success"] is True
    assert info["fidelity"] == pytest.approx(1.0)
    assert info["circuit"] == ["H0", "CNOT01"]
    expected = S2 * np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 1, 0, -1], [1, 0, -1, 0]])
    np.testing.assert_allclose(env.unitary, expected, atol=1e-12)


def test_gate_order_matters_cnot_then_hadamard_fails(env):
    """CNOT01 @ H0 is the target; H0 @ CNOT01 is not (left-multiplication)."""
    env.reset(seed=0)
    env.step(env.action_names.index("CNOT01"))
    _, r, terminated, _, info = env.step(env.action_names.index("H0"))
    assert r == 0.0 and not terminated
    assert info["success"] is False


def test_mirrored_circuit_prepares_phi_plus_but_is_a_different_unitary(env):
    """H1 then CNOT10 maps |00> to |Phi+> as well, yet the paper's criterion compares
    full unitaries, so this sequence is NOT rewarded. Documented as a design choice."""
    env.reset(seed=0)
    env.step(env.action_names.index("H1"))
    _, r, terminated, _, info = env.step(env.action_names.index("CNOT10"))
    phi_plus = S2 * np.array([1, 0, 0, 1])
    np.testing.assert_allclose(env.unitary @ np.array([1, 0, 0, 0]), phi_plus, atol=1e-12)
    assert r == 0.0 and not terminated


def test_episode_truncates_at_max_steps():
    env = QuantumCircuitEnv(task=bell_phi_plus(), max_steps=3)
    env.reset(seed=0)
    for _ in range(2):
        _, _, terminated, truncated, _ = env.step(env.action_names.index("T0"))
        assert not terminated and not truncated
    _, r, terminated, truncated, info = env.step(env.action_names.index("T0"))
    assert truncated and not terminated
    assert r == 0.0
    assert info["step"] == 3


def test_success_on_final_step_is_terminated_not_truncated():
    env = QuantumCircuitEnv(task=bell_phi_plus(), max_steps=2)
    env.reset(seed=0)
    env.step(env.action_names.index("H0"))
    _, r, terminated, truncated, info = env.step(env.action_names.index("CNOT01"))
    assert r == 100.0 and terminated and not truncated


def test_step_after_reset_does_not_leak_previous_episode(env):
    env.reset(seed=0)
    env.step(env.action_names.index("H0"))
    obs, info = env.reset()
    np.testing.assert_allclose(env.unitary, np.eye(4))
    assert info["circuit"] == []


def test_rejects_invalid_action(env):
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(99)


def test_reward_values_are_configurable():
    env = QuantumCircuitEnv(task=bell_phi_plus(), max_steps=20, success_reward=1.0, step_reward=-0.01)
    env.reset(seed=0)
    _, r, *_ = env.step(env.action_names.index("H0"))
    assert r == pytest.approx(-0.01)
    _, r, *_ = env.step(env.action_names.index("CNOT01"))
    assert r == pytest.approx(1.0)


def test_passes_gymnasium_env_checker(env):
    check_env(env, skip_render_check=True)
