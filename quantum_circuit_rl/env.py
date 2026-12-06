"""Gymnasium environment for quantum circuit design via the forward matrix MDP.

MDP (arXiv:2501.16509, Sec. 2 "Matrix Representation"):

* **State** ``S``: the unitary implemented by the circuit built so far, starting
  at ``S0 = I``. The agent observes ``[Re(S).flatten(), Im(S).flatten()]`` as a
  float32 vector of length ``2 * 4**n`` (the paper does not specify the encoding;
  this is the standard real/imaginary split).
* **Action** ``a``: index into the task's gate list. Transition ``S' = A_a @ S``
  (left-multiplication: the newest gate acts last, so it sits left-most).
* **Reward**: ``success_reward`` (paper: 100) when
  ``|Tr(S'^dagger U)| / 2**n > fidelity_threshold`` (paper: 0.99), else
  ``step_reward`` (paper: 0). The fidelity is invariant to global phase.
* **Termination**: on success. **Truncation**: after ``max_steps`` gates
  (paper: "max gate count = 20").

The environment is deterministic; ``reset(seed=...)`` only seeds the Gymnasium
RNG for API compliance.
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from quantum_circuit_rl import gates
from quantum_circuit_rl.tasks import Task


def unitary_to_observation(u: np.ndarray) -> np.ndarray:
    """Encode a complex matrix as ``concat(Re(u).flatten(), Im(u).flatten())`` float32."""
    return np.concatenate([u.real.flatten(), u.imag.flatten()]).astype(np.float32)


class QuantumCircuitEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        task: Task,
        max_steps: int = 20,
        success_reward: float = 100.0,
        step_reward: float = 0.0,
        fidelity_threshold: float = 0.99,
    ) -> None:
        super().__init__()
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.task = task
        self.max_steps = max_steps
        self.success_reward = float(success_reward)
        self.step_reward = float(step_reward)
        self.fidelity_threshold = float(fidelity_threshold)

        self.dim = 2**task.n_qubits
        self.action_names = task.action_names
        self._action_matrices = tuple(a.matrix for a in task.actions)
        self.action_space = spaces.Discrete(len(task.actions))
        # Entries of a unitary are bounded by 1 in modulus.
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(2 * self.dim**2,), dtype=np.float32)

        self._unitary = np.eye(self.dim, dtype=np.complex128)
        self._circuit: tuple[str, ...] = ()
        self._step_count = 0

    # ------------------------------------------------------------------ helpers
    @property
    def unitary(self) -> np.ndarray:
        """Copy of the current circuit unitary ``S``."""
        return self._unitary.copy()

    def fidelity(self) -> float:
        return gates.unitary_fidelity(self._unitary, self.task.target_unitary)

    def _info(self, success: bool) -> dict[str, Any]:
        return {
            "fidelity": self.fidelity(),
            "success": success,
            "circuit": list(self._circuit),
            "step": self._step_count,
        }

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._unitary = np.eye(self.dim, dtype=np.complex128)
        self._circuit = ()
        self._step_count = 0
        return unitary_to_observation(self._unitary), self._info(success=False)

    def step(self, action: int):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}; expected 0 <= a < {self.action_space.n}")

        # S' = A @ S  (new gate applied after the existing circuit)
        self._unitary = self._action_matrices[action] @ self._unitary
        self._circuit = self._circuit + (self.action_names[action],)
        self._step_count += 1

        success = self.fidelity() > self.fidelity_threshold
        reward = self.success_reward if success else self.step_reward
        terminated = success
        truncated = (not success) and self._step_count >= self.max_steps
        return unitary_to_observation(self._unitary), reward, terminated, truncated, self._info(success)

    def render(self) -> str:
        return " -> ".join(self._circuit) if self._circuit else "(empty circuit)"
