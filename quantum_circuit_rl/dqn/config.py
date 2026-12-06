"""Hyperparameter dataclasses with validation.

Paper defaults (arXiv:2501.16509, DQN paragraph): gamma = 0.95, batch size = 64,
replay buffer = 10,000, 3 FC layers of 128 (= 2 hidden layers + output), MSE
loss, max gate count = 20, Adam with lr = 0.1 in the authors' code (the paper
calls it alpha). The epsilon schedule in the authors' code: 0.9 -> 0.05, x0.995
per episode; hard target copy every 25 episodes in the 2-qubit script.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal


@dataclass(frozen=True)
class DQNConfig:
    gamma: float = 0.95
    learning_rate: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 10_000
    hidden_sizes: tuple[int, ...] = (128, 128)
    loss: Literal["mse", "huber"] = "mse"
    double_dqn: bool = False
    grad_clip_norm: float | None = None
    target_update: Literal["hard", "soft"] = "hard"
    target_tau: float = 0.1  # used only for soft updates
    learning_starts: int = 0  # extra warm-up; learning begins at max(batch_size, learning_starts)
    train_frequency: int = 1  # gradient steps every N env steps

    def __post_init__(self) -> None:
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.batch_size < 1 or self.buffer_size < self.batch_size:
            raise ValueError("need 1 <= batch_size <= buffer_size")
        if self.loss not in ("mse", "huber"):
            raise ValueError(f"loss must be 'mse' or 'huber', got {self.loss!r}")
        if self.target_update not in ("hard", "soft"):
            raise ValueError(f"target_update must be 'hard' or 'soft', got {self.target_update!r}")
        if not 0.0 < self.target_tau <= 1.0:
            raise ValueError("target_tau must be in (0, 1]")
        if self.train_frequency < 1:
            raise ValueError("train_frequency must be >= 1")


@dataclass(frozen=True)
class EpsilonConfig:
    """Per-episode multiplicative decay (authors' code) or linear decay over episodes."""

    start: float = 0.9
    end: float = 0.05
    decay: float = 0.995  # multiplicative factor per episode (schedule='exponential')
    schedule: Literal["exponential", "linear"] = "exponential"
    linear_episodes: int = 100  # episodes to reach `end` when schedule='linear'

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"epsilon {name} must be in [0, 1], got {v}")
        if self.schedule not in ("exponential", "linear"):
            raise ValueError("schedule must be 'exponential' or 'linear'")

    def value(self, episode: int) -> float:
        """Epsilon used during training episode ``episode`` (0-indexed)."""
        if self.schedule == "linear":
            frac = min(1.0, episode / max(1, self.linear_episodes))
            return self.start + frac * (self.end - self.start)
        return max(self.end, self.start * self.decay**episode)


@dataclass(frozen=True)
class EnvConfig:
    task: str = "bell_phi_plus"
    max_steps: int = 20
    success_reward: float = 100.0
    step_reward: float = 0.0
    fidelity_threshold: float = 0.99


@dataclass(frozen=True)
class ReplayConfig:
    """Replay buffer choice. PER settings follow Schaul et al. (2016) defaults,
    which are also reservoir.FastPERBuffer's defaults: alpha = 0.6, beta 0.4 -> 1."""

    kind: Literal["uniform", "per"] = "uniform"
    # PER-only settings (unused by the uniform buffer)
    alpha: float = 0.6
    beta_start: float = 0.4
    beta_end: float = 1.0
    beta_anneal_episodes: int | None = None  # None -> anneal over the whole round
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if self.kind not in ("uniform", "per"):
            raise ValueError("replay kind must be 'uniform' or 'per'")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")
        if not (0.0 <= self.beta_start <= self.beta_end <= 1.0):
            raise ValueError("need 0 <= beta_start <= beta_end <= 1")
        if self.beta_anneal_episodes is not None and self.beta_anneal_episodes < 1:
            raise ValueError("beta_anneal_episodes must be >= 1")

    def beta_at(self, episode: float, episodes_per_round: int) -> float | None:
        """Linear importance-sampling exponent for training episode ``episode``.

        Starts at ``beta_start`` on episode 0 and reaches ``beta_end`` on the last
        annealing episode (``beta_anneal_episodes - 1`` or the round's last episode),
        then stays there. Returns None for uniform replay.
        """
        if self.kind != "per":
            return None
        horizon = self.beta_anneal_episodes if self.beta_anneal_episodes is not None else episodes_per_round
        if horizon <= 1:
            return self.beta_end
        frac = min(1.0, episode / (horizon - 1))
        return self.beta_start + frac * (self.beta_end - self.beta_start)


@dataclass(frozen=True)
class ExperimentConfig:
    """One experiment = ``n_rounds`` independent rounds (seeds), each training
    for ``episodes_per_round`` episodes and then evaluated greedily."""

    name: str = "bell_dqn_uniform"
    n_rounds: int = 100
    episodes_per_round: int = 100
    eval_episodes: int = 1  # env + greedy policy are deterministic, so >1 only repeats the same rollout
    target_update_every_episodes: int = 25
    base_seed: int = 0
    device: str = "cpu"
    env: EnvConfig = field(default_factory=EnvConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    epsilon: EpsilonConfig = field(default_factory=EpsilonConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        d = dict(d)
        nested = {
            "env": EnvConfig,
            "dqn": DQNConfig,
            "epsilon": EpsilonConfig,
            "replay": ReplayConfig,
        }
        for key, klass in nested.items():
            if key in d and isinstance(d[key], dict):
                sub = dict(d[key])
                if key == "dqn" and "hidden_sizes" in sub:
                    sub["hidden_sizes"] = tuple(sub["hidden_sizes"])
                d[key] = klass(**sub)
        return cls(**d)


def load_config(path: str) -> ExperimentConfig:
    import yaml

    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return ExperimentConfig.from_dict(data)
