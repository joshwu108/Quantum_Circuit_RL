# Experimental specification: paper vs. authors' code vs. this implementation

Paper: Wang et al., *Reinforcement Learning for Quantum Circuit Design: Using Matrix
Representations*, arXiv:2501.16509 (AAAI-25 template). Authors' code:
`YangletLiu/quantum-education-modules/Quantum_Circuit_Design` (files `dqn.py`,
`Ndqn.py`, `qold.py`, `Qnotebook.ipynb`, ...).

## 1. MDP (forward matrix representation)

| Item | Paper | Authors' code | This repo |
|---|---|---|---|
| State `S` | accumulated 4x4 unitary, `S0 = I` | full circuit unitary from Qiskit `unitary_simulator`, flattened complex128 | same unitary, kept exactly as a complex matrix (`env.unitary`) |
| Network input | not specified | `torch.FloatTensor(complex)` -> **imaginary part silently dropped**, 16 real features | `[Re(S).flatten(), Im(S).flatten()]`, 32 float32 features (**deviation**, documented below) |
| Transition | `S' = A S` (eq. 3) | append gate to Qiskit circuit = left-multiplication | `S' = A @ S` (`env.py`) |
| Actions (Bell Phi+) | `{H0,H1,T0,T1,CNOT01,CNOT10}` (Table 5) | `Ndqn.py`: `[H0,H1,T0,T1,CX01,CX10]` | identical order |
| Target | `U = CNOT01 (H x I)` (eq. 2) | `Operator(CNOT) @ Operator(kron(H, I))`, same matrix | `cnot(0,1) @ embed(H, 0)`, same matrix (tested against eq. 2) |
| Reward | 100 on success, else 0 | notebook / Q-learning: 100 / 0; `dqn*.py`: `-5 * circuit_size` per step, +300 on success | 100 / 0 (paper); both values configurable |
| Success | `|Tr(S'^dag U)| / 2^n > 0.99` (appendix) | identical formula | identical (`gates.unitary_fidelity`) |
| Episode cap | "max gate count = 20" | 20 (`dqn.py`), **5** (`Ndqn.py`, the 2-qubit script) | 20 (paper) in `configs/bell_paper.yaml`; configurable |
| Timeout handling | unspecified | time-outs not flagged `done` (bootstrapped) | Gymnasium `truncated`; the stored `done` flag is `terminated` only, so time-outs bootstrap (same semantics) |

### Qubit-ordering note (presentation-worthy)
The paper writes the register as `|q1 q0>` but its matrices use `H0 = H (x) I`, i.e.
qubit 0 is the **left** Kronecker factor / most-significant bit, and `CNOT01` has
control on the most-significant bit. We adopt exactly that convention, so our gate
names match the paper's equations. In the authors' Qiskit code the same matrix is
produced by the little-endian circuit `h(1); cx(1,0)` - the physics is identical, only
the labels are mirrored.

### Unitary vs. state criterion
The reward compares **unitaries**, so the mirrored circuit `H1 -> CNOT10`, which also
prepares `|Phi+>` from `|00>`, is *not* rewarded (fidelity 0). This is faithful to the
paper/authors and is pinned by a test (`test_mirrored_circuit_...`). The task is
therefore unitary synthesis of `U`, not state preparation.

## 2. DQN

| Item | Paper | Authors' `Ndqn.py` | This repo (`configs/bell_paper.yaml`) |
|---|---|---|---|
| Network | "three FC layers, each 128" | `Linear(16,128)-ReLU-Linear(128,128)-ReLU-Linear(128,6)` | `hidden_sizes=(128,128)` + output = same shape |
| Loss | MSE (eq. 12) | `nn.MSELoss` | MSE (Huber optional) |
| Target | `r + gamma max_a' Q_target(s',a')` | same, `(1-done)` mask | same; Double DQN optional, off |
| gamma | 0.95 | 0.95 | 0.95 |
| Optimizer / lr | "alpha = 0.1" (named learning rate) | `Adam(lr=0.1)` | `Adam(lr=0.1)` in `bell_paper.yaml`; `lr=1e-3` in `bell_baseline_lr1e-3.yaml` |
| Batch / buffer | 64 / 10,000 | 64 / `deque(10000)` | 64 / 10,000 circular buffer |
| Sampling | "randomly sample" | `random.sample` (without replacement) | uniform **with** replacement (classic DQN); negligible difference at this scale |
| Epsilon | not given for DQN (0.2 const for Q-learning) | 0.9 -> 0.05, x0.995 per episode | same schedule |
| Target update | soft `theta_bar <- (1-alpha) theta_bar + alpha theta`, "periodically" | hard copy every 25 episodes (+ after each success in `Ndqn.py`) | hard copy every 25 episodes (soft update available via `target_update: soft`) |
| Updates | unspecified | 1 gradient step per env step once `len(memory) >= batch` | same |
| Gradient clipping | none | none | none (optional) |
| Seeds | none | none | `base_seed + round`, seeds Python/NumPy/torch; runs are bit-reproducible (tested) |

## 3. Evaluation protocol

Paper: "we conduct 100 rounds. In each round, the agent is trained for 100 episodes,
and we measure the success ratio (in percentage) of correct testing results over the
100 rounds." `Ndqn.py` implements exactly this: 100 independent trials x (train 100
episodes, then 1 **greedy** test episode); success count out of 100.

This repo: `ExperimentConfig(n_rounds=100, episodes_per_round=100, eval_episodes=1)`;
each round uses a fresh agent, buffer and seed. Reported metrics (all saved):

* `eval_success_rate` - the paper's statistic (greedy rollout after training).
* per-episode `reward`, `length`, `success`, `epsilon`, `mean_loss` (`episodes.csv`).
* per-round `first_success_episode`, `train_success_rate`, eval circuit (`rounds.csv`).

Paper's reported value for this cell (DQN, matrix representation, Bell Phi+): **33 %**.

## 4. Deviations and why

1. **Real + imaginary observation (32 features) instead of real-only (16).** The
   authors' real-only input is an unintended cast, not a design choice; it aliases
   `T` and `T^dagger`-like states. Keeping both parts is the mathematically faithful
   encoding of the paper's state. The baseline is otherwise unchanged.
2. **Learning rate.** `lr = 0.1` is what the authors run and the paper reports; it is
   far outside Adam's usual range, so we also report `lr = 1e-3`. Both are run and
   compared; neither is presented as "the" paper number without the other.
3. **Episode cap 20 (paper) rather than 5 (`Ndqn.py`).** We follow the paper's stated
   value; it is one config line to change.
4. **Sampling with replacement** (see table).
5. **No "target update after success" extra copy** from `Ndqn.py`; we keep the
   periodic schedule only, for a clean comparison with PER later.

## 5. Ambiguities not resolvable from the sources

* DQN epsilon schedule, optimizer and update period are absent from the paper; we take
  them from the code.
* Whether paper rounds used a 5- or 20-gate cap is unclear (paper says 20, 2-qubit
  code says 5).
* The paper's DQN table is a single number per task with no seeds or variance.

## 6. Milestone 2: prioritized replay (our extension, not part of the paper)

| Item | Setting |
|---|---|
| Library | `reservoir-replay` 0.7.0, `FastPERBuffer`, C sum-tree backend, installed from git commit `f9156a0`; source unmodified |
| Priorities | new transitions get the running max priority; after each gradient step `update_priorities(indices, |TD|)` with `p = (|TD| + 1e-6)^0.6` |
| Sampling | stratified proportional sampling (one draw per segment of the sum tree) |
| IS weights | `w_i = (N P(i))^(-beta) / max_j w_j`, multiplied into the per-sample MSE before averaging |
| beta | linear from 0.4 (episode 0) to 1.0 (last episode of the round), set on `buffer.beta` each episode |
| Ablation | `beta = 0` throughout -> all weights 1 (prioritised sampling only) |
| Determinism | `FastPERBuffer` draws from the legacy global `np.random`; `run_round` reseeds Python/NumPy/torch with the round seed; rounds optionally run in spawned processes (`--workers`) |
| Everything else | identical to the uniform baseline config |
