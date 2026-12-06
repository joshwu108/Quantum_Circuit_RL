"""Uniform experience replay with a FastPERBuffer-compatible interface.

The batch layout deliberately mirrors ``reservoir.FastPERBuffer.sample()``
(``FastBatch``): ``states, actions, rewards, next_states, dones, is_weights,
indices``. For the uniform buffer ``is_weights`` are all ones and
``update_priorities`` is a no-op, so the agent code is identical for both.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch


@dataclass(frozen=True)
class Batch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    dones: torch.Tensor
    is_weights: torch.Tensor
    indices: np.ndarray


class ReplayBuffer(Protocol):
    """Structural interface satisfied by both this buffer and reservoir.FastPERBuffer."""

    @property
    def size(self) -> int: ...

    def add(self, state, action, reward, next_state, done) -> None: ...

    def sample(self, batch_size: int) -> Batch: ...

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None: ...


class UniformReplayBuffer:
    """Fixed-capacity circular buffer; ``sample`` draws uniformly *with* replacement.

    Uniform-with-replacement is the classic DQN (Mnih et al.) choice; the
    authors' code uses ``random.sample`` (without replacement). The difference
    is negligible for a 10k buffer and batch 64 and is noted in docs/SPEC.md.
    """

    def __init__(self, capacity: int, obs_shape: tuple[int, ...], seed: int | None = None, device: str = "cpu") -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.obs_shape = tuple(obs_shape)
        self.device = device
        self._rng = np.random.default_rng(seed)
        self._states = np.zeros((capacity, *self.obs_shape), dtype=np.float32)
        self._next_states = np.zeros_like(self._states)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=np.float32)
        self._ptr = 0
        self._size = 0

    @property
    def size(self) -> int:
        return self._size

    def __len__(self) -> int:
        return self._size

    def add(self, state, action, reward, next_state, done) -> None:
        i = self._ptr
        self._states[i] = state
        self._next_states[i] = next_state
        self._actions[i] = int(action)
        self._rewards[i] = float(reward)
        self._dones[i] = float(done)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        if batch_size > self._size:
            raise ValueError(f"buffer has {self._size} transitions, need {batch_size}")
        idx = self._rng.integers(0, self._size, size=batch_size)

        def t(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(arr[idx].copy()).to(self.device)

        return Batch(
            states=t(self._states),
            actions=t(self._actions),
            rewards=t(self._rewards),
            next_states=t(self._next_states),
            dones=t(self._dones),
            is_weights=torch.ones(batch_size, dtype=torch.float32, device=self.device),
            indices=idx,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:  # noqa: ARG002
        """No-op: uniform replay has no priorities."""
        return None
