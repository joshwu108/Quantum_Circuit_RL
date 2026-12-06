"""Uniform replay buffer. Its sample() mirrors Reservoir's FastBatch layout so a
PER buffer can be swapped in later without touching the agent."""
import numpy as np
import pytest
import torch

from quantum_circuit_rl.dqn.replay import UniformReplayBuffer


def _fill(buf, n, obs_dim=4):
    for i in range(n):
        s = np.full(obs_dim, i, dtype=np.float32)
        buf.add(s, i % 3, float(i), s + 1, done=(i % 5 == 0))


def test_size_grows_then_caps_at_capacity():
    buf = UniformReplayBuffer(capacity=5, obs_shape=(4,), seed=0)
    assert buf.size == 0 and len(buf) == 0
    _fill(buf, 3)
    assert buf.size == 3
    _fill(buf, 4)
    assert buf.size == 5


def test_sample_returns_tensors_with_expected_shapes_and_dtypes():
    buf = UniformReplayBuffer(capacity=100, obs_shape=(4,), seed=0)
    _fill(buf, 10)
    batch = buf.sample(6)
    assert batch.states.shape == (6, 4) and batch.states.dtype == torch.float32
    assert batch.next_states.shape == (6, 4)
    assert batch.actions.shape == (6,) and batch.actions.dtype == torch.int64
    assert batch.rewards.shape == (6,) and batch.rewards.dtype == torch.float32
    assert batch.dones.shape == (6,) and batch.dones.dtype == torch.float32
    assert batch.is_weights.shape == (6,) and torch.all(batch.is_weights == 1.0)
    assert isinstance(batch.indices, np.ndarray) and batch.indices.shape == (6,)


def test_sample_contents_are_consistent_transitions():
    buf = UniformReplayBuffer(capacity=100, obs_shape=(4,), seed=0)
    _fill(buf, 10)
    batch = buf.sample(8)
    for s, a, r, s2, d in zip(batch.states, batch.actions, batch.rewards, batch.next_states, batch.dones):
        i = int(s[0].item())
        assert a.item() == i % 3
        assert r.item() == float(i)
        assert torch.all(s2 == s + 1)
        assert d.item() == float(i % 5 == 0)


def test_sampling_is_reproducible_with_seed():
    a = UniformReplayBuffer(capacity=100, obs_shape=(4,), seed=123)
    b = UniformReplayBuffer(capacity=100, obs_shape=(4,), seed=123)
    _fill(a, 50)
    _fill(b, 50)
    np.testing.assert_array_equal(a.sample(16).indices, b.sample(16).indices)


def test_overwrites_oldest_when_full():
    buf = UniformReplayBuffer(capacity=4, obs_shape=(1,), seed=0)
    for i in range(6):
        buf.add(np.array([i], np.float32), 0, 0.0, np.array([i], np.float32), False)
    batch = buf.sample(4)
    assert set(batch.states.flatten().tolist()) <= {2.0, 3.0, 4.0, 5.0}


def test_sample_raises_when_not_enough_transitions():
    buf = UniformReplayBuffer(capacity=10, obs_shape=(1,), seed=0)
    _fill(buf, 3, obs_dim=1)
    with pytest.raises(ValueError):
        buf.sample(4)


def test_update_priorities_is_a_noop_for_uniform_buffer():
    buf = UniformReplayBuffer(capacity=10, obs_shape=(1,), seed=0)
    _fill(buf, 5, obs_dim=1)
    batch = buf.sample(2)
    buf.update_priorities(batch.indices, np.array([1.0, 2.0]))  # must not raise
