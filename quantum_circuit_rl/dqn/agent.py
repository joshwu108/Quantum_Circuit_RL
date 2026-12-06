"""DQN agent (Mnih et al. 2013/2015) with pluggable replay buffer.

Learning step (paper eq. 12):
    y      = r + gamma * max_a' Q_target(s', a') * (1 - done)
    loss   = mean( w_i * L(Q(s, a), y) )           L = MSE (paper) or Huber
where ``w_i`` are importance-sampling weights (all 1 for uniform replay).
Optional Double DQN replaces the max with Q_target(s', argmax_a' Q(s', a')).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from quantum_circuit_rl.dqn.config import DQNConfig
from quantum_circuit_rl.dqn.network import QNetwork
from quantum_circuit_rl.dqn.replay import ReplayBuffer


@dataclass(frozen=True)
class LearnResult:
    loss: float  # the optimised objective (importance-weighted for PER)
    td_errors: np.ndarray  # absolute TD errors, shape (batch,)
    mean_abs_td: float  # unweighted mean |TD error| on the sampled batch
    mean_is_weight: float  # mean importance-sampling weight (1.0 for uniform replay)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        config: DQNConfig,
        buffer: ReplayBuffer,
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.buffer = buffer
        self._rng = np.random.default_rng(seed)
        # Weight init draws from torch's global RNG; fork it (CPU + any CUDA devices)
        # so constructing an agent never perturbs the caller's RNG stream.
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed if seed is not None else 0)
            self.q_network = QNetwork(obs_dim, n_actions, config.hidden_sizes).to(self.device)
        self.target_network = copy.deepcopy(self.q_network)
        self.target_network.eval()
        for p in self.target_network.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=config.learning_rate)
        self._loss_fn = nn.MSELoss(reduction="none") if config.loss == "mse" else nn.SmoothL1Loss(reduction="none")
        self.learn_steps = 0

    # ------------------------------------------------------------------ acting
    def act(self, obs: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy action; ``epsilon=0`` is the greedy policy used at test time."""
        if self._rng.random() < epsilon:
            return int(self._rng.integers(self.n_actions))
        with torch.no_grad():
            q = self.q_network(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    # ---------------------------------------------------------------- learning
    def compute_td_target(self, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.config.double_dqn:
                best = self.q_network(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_network(next_states).gather(1, best).squeeze(1)
            else:
                next_q = self.target_network(next_states).max(dim=1).values
            return rewards + self.config.gamma * next_q * (1.0 - dones)

    def learn(self) -> LearnResult | None:
        """One gradient step on a sampled batch. Returns None if the buffer is too small."""
        if self.buffer.size < max(self.config.batch_size, self.config.learning_starts):
            return None
        batch = self.buffer.sample(self.config.batch_size)
        states = batch.states.to(self.device)
        actions = batch.actions.long().to(self.device)
        rewards = batch.rewards.float().to(self.device)
        next_states = batch.next_states.to(self.device)
        dones = batch.dones.float().to(self.device)
        weights = batch.is_weights.float().to(self.device)

        q_sa = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        target = self.compute_td_target(rewards, next_states, dones)
        td_errors = (target - q_sa).detach()
        loss = (weights * self._loss_fn(q_sa, target)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(self.q_network.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        self.learn_steps += 1

        abs_td = td_errors.abs().cpu().numpy()
        self.buffer.update_priorities(batch.indices, abs_td)
        return LearnResult(
            loss=float(loss.item()),
            td_errors=abs_td,
            mean_abs_td=float(abs_td.mean()),
            mean_is_weight=float(weights.mean().item()),
        )

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """Q(obs, .) from the online network, as a numpy vector (diagnostics)."""
        with torch.no_grad():
            q = self.q_network(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
        return q.squeeze(0).cpu().numpy()

    def update_target_network(self) -> None:
        """Hard copy (authors' code) or Polyak average theta_bar <- (1-tau) theta_bar + tau theta (paper text)."""
        if self.config.target_update == "hard":
            self.target_network.load_state_dict(self.q_network.state_dict())
            return
        tau = self.config.target_tau
        with torch.no_grad():
            for tp, qp in zip(self.target_network.parameters(), self.q_network.parameters()):
                tp.mul_(1.0 - tau).add_(qp, alpha=tau)
