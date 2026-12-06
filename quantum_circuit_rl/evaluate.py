"""Greedy evaluation, kept separate from training.

The environment is deterministic and the greedy policy has no randomness, so a
single rollout from ``S0 = I`` fully characterises the learned policy. This is
the paper's "testing": after a training round, does the greedy agent build the
target circuit within the step limit?
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np

from quantum_circuit_rl.env import QuantumCircuitEnv


class Policy(Protocol):
    def act(self, obs: np.ndarray, epsilon: float) -> int: ...


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    length: int
    total_reward: float
    fidelity: float
    circuit: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def greedy_rollout(agent: Policy, env: QuantumCircuitEnv, seed: int | None = None) -> EpisodeResult:
    """Run one episode with epsilon = 0 and report the outcome."""
    obs, info = env.reset(seed=seed)
    total = 0.0
    while True:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs, epsilon=0.0))
        total += reward
        if terminated or truncated:
            return EpisodeResult(
                success=bool(info["success"]),
                length=int(info["step"]),
                total_reward=float(total),
                fidelity=float(info["fidelity"]),
                circuit=list(info["circuit"]),
            )
