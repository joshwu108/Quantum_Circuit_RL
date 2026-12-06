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

## Milestone 2 - PER integration (next)
- Install `reservoir-replay[classic]` from git (not on PyPI); do **not** modify its source.
- `make_buffer(kind="per")` -> `FastPERBuffer(capacity, obs_shape, alpha, beta, epsilon)`.
  Agent already consumes `batch.is_weights` and calls `update_priorities(indices, |td|)`.
- Beta schedule: set `buffer.beta` linearly per env step (library's `anneal_beta` is
  relative to the current value, so we schedule it ourselves).
- Seeding: `FastPERBuffer` uses the legacy global `np.random`; `seed_everything` already
  seeds it.
- Tests: batch layout parity with the uniform buffer; priorities change after `learn()`;
  `alpha=0` reproduces uniform sampling probabilities.

## Milestone 3 - controlled comparison
- Same seeds, same configs except `replay.kind`; 100 rounds each; also a sweep over
  `episodes_per_round` (25/50/100) to measure learning efficiency, and over PER alpha/beta.
- Metrics: eval success rate (paper statistic) with Wilson CI, first-success episode,
  training success curve, loss variance across seeds (stability).
- Statistical test: two-proportion z-test / Fisher exact on eval success counts.

## Milestone 4 - write-up assets
- Tables (`comparison.md`), figures (`training_curves.png`), config dumps for every run.
