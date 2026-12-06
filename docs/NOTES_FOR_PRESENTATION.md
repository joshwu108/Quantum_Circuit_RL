# Mathematical and RL design notes (for the presentation)

## 1. Why the state is a unitary, and why left-multiplication
A circuit is a product of gate matrices. If the gates applied so far implement `S`
and we append gate `A`, the new circuit implements `A S` - the latest gate acts last on
the state vector, so it sits left-most in the product (paper eq. 3). The MDP is
deterministic: `S' = f(S, a) = A_a S`. Starting from `S0 = I`, the Bell target is
`U = CNOT01 (H (x) I)`: "H on qubit 0, then CNOT". Reversing the order gives
`(H (x) I) CNOT01 != U`, which our test `test_gate_order_matters...` pins down.

## 2. Qubit ordering / Kronecker convention
With two qubits the basis is `|q0 q1>` with qubit 0 the most-significant bit, so a gate
`G` on qubit 0 is `G (x) I` and on qubit 1 is `I (x) G`. `CNOT01` (control 0, target 1)
permutes `|10> <-> |11>`, i.e. rows/cols 2 and 3. Qiskit uses the opposite
(little-endian) order; the same matrix is `cx(1, 0)` there. Choosing one convention and
testing against the paper's printed matrices avoids the most common bug in this task.

## 3. Success metric: Hilbert-Schmidt overlap
`F(S, U) = |Tr(S^dag U)| / 2^n`. For unitaries `|Tr(S^dag U)| <= 2^n` with equality iff
`S = e^{i phi} U`, so `F = 1` exactly when the circuits are equal up to a global phase,
which is physically unobservable. The threshold `F > 0.99` is the paper's; with a
discrete Clifford+T gate set, reachable unitaries are either equal to `U` up to phase
(`F = 1`) or far from it, so the threshold is not delicate here (identity has
`F = sqrt(2)/4 ~ 0.35`).

Important consequence: this is **unitary synthesis**, not state preparation. The
circuit `H1 -> CNOT10` also maps `|00> -> |Phi+>` but implements a different unitary
(`F = 0`), so it earns no reward. The paper's framing ("Bell state") slightly undersells
the strictness of its own criterion.

## 4. Observation encoding
Neural nets take real inputs. We feed `[Re(S), Im(S)]` flattened (32 numbers). The
authors' code cast the complex array to `float32`, which keeps only the real part; with
`T` gates in the action set that discards information (`T` and `T^dagger` have the same
real part). This is a deliberate, documented deviation.

## 5. Reward and discounting
Reward is sparse: 100 on reaching `U`, 0 otherwise, episode ends on success or after
20 gates. With `gamma = 0.95`, the optimal Q-values are `Q*(S0, H0) = 0.95 * 100 = 95`
and `Q*(S1, CNOT01) = 100` (compare the paper's tabular Table 1 with gamma = 0.9: 90 and
100). Because reaching `U` later is discounted, the optimal policy prefers the shortest
circuit without any explicit length penalty - this is the role of `gamma < 1`.

## 6. DQN update
Target `y = r + gamma (1 - done) max_a' Q_target(s', a')`; loss `MSE(Q(s, a), y)`. The
target network is a delayed copy of the online network, which stabilises the regression
target (otherwise the target moves with every gradient step). Hard copy every 25
episodes follows the authors' code; the paper describes a Polyak (soft) update, which
is available as a config switch.

`done` is set only on **success** (termination). A time-limit cutoff is a property of
the clock, not of the state, so the last transition of a truncated episode still
bootstraps from `Q_target(s')` - the standard Gymnasium `terminated` vs `truncated`
distinction.

## 7. Exploration
Epsilon-greedy, `0.9 -> 0.05` with factor `0.995` per episode (the authors' schedule).
Over 100 episodes epsilon only falls to about `0.55`, so training is dominated by random
exploration; the greedy test policy is what is evaluated. This is why first-success
episode and training success rate are useful efficiency metrics in addition to the
paper's final success ratio.

## 8. Why prioritized replay might help here (hypothesis for milestone 2)
Reward is sparse: in a 100-episode round most transitions have reward 0 and tiny TD
error, while the few successful transitions carry all the learning signal. Uniform
replay samples them in proportion to their frequency (a few percent of the buffer). PER
samples proportionally to `|TD error|^alpha`, so the rare informative transitions are
replayed far more often, which should raise the probability that the greedy policy has
learned `Q(S0, H0) > Q(S0, other)` and `Q(S1, CNOT01) > ...` within 100 episodes.
Importance-sampling weights `w_i = (N P(i))^(-beta)` correct the resulting bias in the
gradient; beta is annealed toward 1.

## 9. Reproducibility
Each round `r` uses seed `base_seed + r` for Python, NumPy (legacy global RNG, which
Reservoir uses) and torch; the agent and buffer have their own `default_rng(seed)`
streams; the env is deterministic. Two runs with the same seed produce identical logs
(tested). PER and uniform experiments will use the same seed set, so differences are due
to the sampling scheme and not to seed luck.
