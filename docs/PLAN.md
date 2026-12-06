# Implementation plan

## Milestone 1 - environment + uniform-replay DQN baseline  (DONE)
- [x] Gate library with paper conventions, tested against eqs. (2), (4), (5).
- [x] `QuantumCircuitEnv` (Gymnasium): unitary state, left-multiplication, fidelity reward,
      termination / truncation, `check_env` compliance.
- [x] Test that `H0 -> CNOT01` reaches the target (and that order / mirror image do not).
- [x] DQN: Q-network, uniform replay (FastPERBuffer-compatible batch API), agent with
      hard/soft target update, optional Double DQN / Huber / grad-clip.
- [x] Multi-round protocol with per-round seeds, CSV/JSON logging, deterministic replays.
- [x] Analysis: comparison table + training curves.
- [x] Run the two baselines (lr 0.1 and lr 1e-3), 100 rounds each.

## Milestone 2 - PER integration  (DONE)
- [x] `reservoir-replay[classic]` installed from git (commit f9156a0, C backend); source untouched.
- [x] `make_buffer(kind="per")` -> `FastPERBuffer(capacity, obs_shape, alpha, beta, epsilon)`;
      the agent already weights the loss by `is_weights` and calls `update_priorities(indices, |td|)`.
- [x] Linear beta schedule per episode (`ReplayConfig.beta_at`), set on `buffer.beta` each episode.
- [x] Determinism: per-round `seed_everything` reseeds the legacy global `np.random` that
      `FastPERBuffer` uses; `--workers N` runs rounds in spawned processes. Tests cover
      same-seed, order-independence and process-vs-serial equality.
- [x] Replay-independent diagnostics: `q0_max`, greedy action at S0, greedy flips, mean IS weight.

## Milestone 3 - controlled comparison  (DONE, see docs/RESULTS.md)
- [x] `scripts/run_m2_sweep.py`: lr 1e-3 x {25, 50, 100} episodes and lr 0.1 x 100 episodes,
      uniform vs PER, seeds 0-99, identical everything else.
- [x] `scripts/compare.py`: paired bootstrap 95% CIs, exact McNemar, LaTeX tables, figures.
- [x] Learning-rate control runs (uniform at lr 0.01 / 0.03, PER at 0.01) to test whether PER's
      gain at lr 0.1 is an effective-step-size effect.

## Milestone 4 - write-up assets
- Tables (`comparison.md`), figures (`training_curves.png`), config dumps for every run.
