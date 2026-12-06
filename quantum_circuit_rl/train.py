"""Training rounds and multi-seed experiments.

Protocol (paper Sec. "Experiments" and the authors' ``Ndqn.py``):
    for each of ``n_rounds`` rounds (independent seed, fresh agent and buffer):
        train for ``episodes_per_round`` episodes with epsilon-greedy exploration,
        one gradient step per environment step once the buffer holds a batch,
        hard/soft target update every ``target_update_every_episodes`` episodes;
        then evaluate the greedy policy once from S0 = I.
    success ratio = (#rounds whose greedy evaluation reached the target) / n_rounds.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from quantum_circuit_rl.dqn.agent import DQNAgent
from quantum_circuit_rl.dqn.config import ExperimentConfig
from quantum_circuit_rl.dqn.replay import ReplayBuffer, UniformReplayBuffer
from quantum_circuit_rl.env import QuantumCircuitEnv
from quantum_circuit_rl.evaluate import EpisodeResult, greedy_rollout
from quantum_circuit_rl.seeding import seed_everything
from quantum_circuit_rl.tasks import get_task


@dataclass(frozen=True)
class EpisodeLog:
    episode: int
    reward: float
    length: int
    success: bool
    epsilon: float
    mean_loss: float | None  # training objective (IS-weighted for PER; not comparable across replay kinds)
    learn_steps: int
    mean_abs_td: float | None = None  # unweighted |TD| on sampled batches (sampling distribution differs by kind)
    mean_is_weight: float | None = None
    q0_max: float = float("nan")  # max_a Q(S0, a) after the episode: replay-independent learning signal
    q0_greedy_action: int | None = None  # argmax_a Q(S0, a) after the episode


@dataclass(frozen=True)
class RoundResult:
    seed: int
    episodes: list[EpisodeLog]
    eval: list[EpisodeResult]
    learn_steps: int
    wall_time_s: float
    final_beta: float | None = None  # PER importance-sampling exponent at the end of training

    @property
    def eval_success(self) -> bool:
        return all(e.success for e in self.eval)

    @property
    def first_success_episode(self) -> int | None:
        return next((e.episode for e in self.episodes if e.success), None)

    @property
    def train_success_rate(self) -> float:
        return float(np.mean([e.success for e in self.episodes]))

    @property
    def greedy_flips(self) -> int:
        """Number of episodes after which the greedy action at S0 changed (policy churn)."""
        acts = [e.q0_greedy_action for e in self.episodes]
        return int(sum(a != b for a, b in zip(acts, acts[1:])))


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    rounds: list[RoundResult]

    @property
    def n_rounds(self) -> int:
        return len(self.rounds)

    @property
    def eval_success_rate(self) -> float:
        return float(np.mean([r.eval_success for r in self.rounds]))


def make_env(config: ExperimentConfig) -> QuantumCircuitEnv:
    e = config.env
    return QuantumCircuitEnv(
        task=get_task(e.task),
        max_steps=e.max_steps,
        success_reward=e.success_reward,
        step_reward=e.step_reward,
        fidelity_threshold=e.fidelity_threshold,
    )


def make_buffer(config: ExperimentConfig, obs_shape: tuple[int, ...], seed: int) -> ReplayBuffer:
    """Build the replay buffer. Both kinds expose the same ``sample``/``update_priorities`` API.

    ``reservoir.FastPERBuffer`` (the user's library, used unmodified) draws from the
    legacy global ``np.random``; ``run_round`` reseeds it per round, so results stay
    deterministic and independent of execution order or process placement.
    """
    r = config.replay
    if r.kind == "uniform":
        return UniformReplayBuffer(config.dqn.buffer_size, obs_shape, seed=seed, device=config.device)
    from reservoir import FastPERBuffer  # imported lazily so the uniform baseline has no hard dependency

    return FastPERBuffer(
        capacity=config.dqn.buffer_size,
        obs_shape=tuple(obs_shape),
        action_dim=1,
        alpha=r.alpha,
        beta=r.beta_start,
        epsilon=r.epsilon,
        device=config.device,
    )


def _run_episode(agent: DQNAgent, env: QuantumCircuitEnv, epsilon: float, train_frequency: int, step_counter: list[int]):
    obs, _ = env.reset()
    total, results, done = 0.0, [], False
    while not done:
        action = agent.act(obs, epsilon)
        next_obs, reward, terminated, truncated, info = env.step(action)
        # Only true termination (success) stops bootstrapping; a time-limit
        # truncation is not a property of the state, so the target still bootstraps.
        agent.buffer.add(obs, action, reward, next_obs, terminated)
        step_counter[0] += 1
        if step_counter[0] % train_frequency == 0:
            result = agent.learn()
            if result is not None:
                results.append(result)
        obs = next_obs
        total += reward
        done = terminated or truncated
    return total, info, results


def run_round(config: ExperimentConfig, seed: int) -> RoundResult:
    """Train a fresh agent for ``episodes_per_round`` episodes, then evaluate greedily."""
    t0 = time.perf_counter()
    seed_everything(seed)
    torch.set_num_threads(1)  # same reduction order whether rounds run serially or in worker processes
    env = make_env(config)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    obs_shape = env.observation_space.shape
    buffer = make_buffer(config, obs_shape, seed)
    agent = DQNAgent(obs_shape[0], env.action_space.n, config.dqn, buffer, device=config.device, seed=seed)

    logs: list[EpisodeLog] = []
    env_steps = [0]
    beta = None
    obs0, _ = env.reset()  # S0 = I, used for the replay-independent Q diagnostics
    for ep in range(config.episodes_per_round):
        eps = config.epsilon.value(ep)
        beta = config.replay.beta_at(ep, config.episodes_per_round)
        if beta is not None:
            buffer.beta = beta  # FastPERBuffer reads beta at every sample()
        total, info, results = _run_episode(agent, env, eps, config.dqn.train_frequency, env_steps)
        if (ep + 1) % config.target_update_every_episodes == 0:
            agent.update_target_network()
        q0 = agent.q_values(obs0)
        logs.append(
            EpisodeLog(
                episode=ep,
                reward=float(total),
                length=int(info["step"]),
                success=bool(info["success"]),
                epsilon=float(eps),
                mean_loss=float(np.mean([r.loss for r in results])) if results else None,
                learn_steps=agent.learn_steps,
                mean_abs_td=float(np.mean([r.mean_abs_td for r in results])) if results else None,
                mean_is_weight=float(np.mean([r.mean_is_weight for r in results])) if results else None,
                q0_max=float(q0.max()),
                q0_greedy_action=int(q0.argmax()),
            )
        )

    evals = [greedy_rollout(agent, env) for _ in range(config.eval_episodes)]
    return RoundResult(
        seed=seed,
        episodes=logs,
        eval=evals,
        learn_steps=agent.learn_steps,
        wall_time_s=time.perf_counter() - t0,
        final_beta=beta,
    )


def _round_worker(args: tuple[ExperimentConfig, int]) -> RoundResult:
    """Entry point for process-isolated rounds (spawned, so no inherited RNG state)."""
    config, seed = args
    return run_round(config, seed)


# ------------------------------------------------------------------ persistence
def episodes_frame(result: ExperimentResult) -> pd.DataFrame:
    rows = [
        {"round": i, "seed": r.seed, **asdict(e)}
        for i, r in enumerate(result.rounds)
        for e in r.episodes
    ]
    return pd.DataFrame(rows)


def rounds_frame(result: ExperimentResult) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(result.rounds):
        ev = r.eval[0]
        rows.append(
            {
                "round": i,
                "seed": r.seed,
                "eval_success": r.eval_success,
                "eval_length": ev.length,
                "eval_fidelity": ev.fidelity,
                "eval_circuit": " ".join(ev.circuit),
                "first_success_episode": r.first_success_episode,
                "train_success_rate": r.train_success_rate,
                "greedy_flips": r.greedy_flips,
                "learn_steps": r.learn_steps,
                "wall_time_s": r.wall_time_s,
                "final_beta": r.final_beta,
            }
        )
    return pd.DataFrame(rows)


def summarize(result: ExperimentResult) -> dict:
    rounds = rounds_frame(result)
    first = rounds["first_success_episode"].dropna()
    return {
        "name": result.config.name,
        "n_rounds": result.n_rounds,
        "seeds": [r.seed for r in result.rounds],
        "eval_success_rate": result.eval_success_rate,
        "eval_success_count": int(rounds["eval_success"].sum()),
        "train_success_rate_mean": float(rounds["train_success_rate"].mean()),
        "train_success_rate_std": float(rounds["train_success_rate"].std(ddof=0)),
        "first_success_episode_median": float(first.median()) if len(first) else None,
        "rounds_with_any_training_success": int(len(first)),
        "mean_eval_length": float(rounds["eval_length"].mean()),
        "total_wall_time_s": float(rounds["wall_time_s"].sum()),
    }


def save_experiment(result: ExperimentResult, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(result.config.to_dict(), sort_keys=False))
    episodes_frame(result).to_csv(out_dir / "episodes.csv", index=False)
    rounds_frame(result).to_csv(out_dir / "rounds.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summarize(result), indent=2))


def _report(config: ExperimentConfig, i: int, rr: RoundResult) -> None:
    ev = rr.eval[0]
    print(
        f"[{config.name}] round {i + 1}/{config.n_rounds} seed={rr.seed} "
        f"eval={'OK ' if rr.eval_success else 'FAIL'} len={ev.length} "
        f"train_succ={rr.train_success_rate:.2f} first_succ={rr.first_success_episode} "
        f"({rr.wall_time_s:.1f}s)",
        flush=True,
    )


def run_experiment(
    config: ExperimentConfig,
    out_dir: str | Path | None = None,
    verbose: bool = False,
    workers: int = 1,
) -> ExperimentResult:
    """Run all rounds. ``workers > 1`` runs each round in a fresh *spawned* process,
    which isolates global RNG state (relevant for FastPERBuffer) and parallelises."""
    seeds = [config.base_seed + i for i in range(config.n_rounds)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            rounds = []
            for i, rr in enumerate(pool.map(_round_worker, [(config, s) for s in seeds])):
                rounds.append(rr)
                if verbose:
                    _report(config, i, rr)
        result = ExperimentResult(config=config, rounds=rounds)
        if out_dir is not None:
            save_experiment(result, Path(out_dir))
        return result

    rounds = []
    for i, seed in enumerate(seeds):
        rr = run_round(config, seed)
        rounds.append(rr)
        if verbose:
            _report(config, i, rr)
    result = ExperimentResult(config=config, rounds=rounds)
    if out_dir is not None:
        save_experiment(result, Path(out_dir))
    return result
