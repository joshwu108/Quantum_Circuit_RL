# Results

All numbers: Bell |Phi+>, forward matrix MDP, gate cap 20, 100 independent rounds
(seeds 0-99), greedy evaluation after training. Tables/figures: `results/figures`
(milestone 1) and `results/m2/figures` (milestone 2). Every run directory holds its
`config.yaml`, `episodes.csv`, `rounds.csv`, `summary.json`.

## Part A - Reproduction of the paper's DQN baseline (uniform replay)

Paper (arXiv:2501.16509, Table 6): DQN, matrix representation, Bell |Phi+>: **33 %**.

| Config | Greedy success | Train success rate | Median first success |
|---|---|---|---|
| Paper-faithful: Adam lr 0.1, cap 20, 100 ep | **10 %** | 7.8 % | ep 19 |
| lr 0.1, cap 5 (authors' 2-qubit script) | 58 % | 12.6 % | ep 20 |
| lr 1e-3, cap 20, 100 ep | **95 %** | 18.8 % | ep 18 |

Reading: the paper's 33 % lies between the two lr = 0.1 variants, and the paper and
the authors' code disagree on the episode cap (20 vs 5), so the cap is the most
plausible source of the gap. With a conventional Adam learning rate the task is almost
solved in 100 episodes. The learned circuit is the minimal `H0 -> CNOT01` in 98 % of
successful rounds; two rounds found the valid 4-gate alternative `H1 CNOT10 H1 H0`.
Deviations from the paper/code are listed in `docs/SPEC.md` (real+imag observation
instead of the authors' real-only cast; sampling with replacement; no extra target copy
on success).

## Part B - Our proposed change: prioritized experience replay (reservoir.FastPERBuffer)

Design: identical environment, network, optimizer, epsilon schedule, target-update
schedule, seeds and evaluation; only the replay buffer differs. PER uses the Schaul et
al. defaults (alpha 0.6, beta 0.4 -> 1.0 linearly over the round, eps 1e-6). Paired
statistics over the 100 shared seeds: paired-bootstrap 95 % CIs (10,000 resamples) and
an exact McNemar test for the binary success outcome.

### B1. Main grid (`results/m2/figures/paired_all.csv`, `eval_success.png`)

| Cell | Uniform success | PER success | Delta (PER - U) [95 % CI] | McNemar p |
|---|---|---|---|---|
| lr 1e-3, 25 ep | 4 % | 1 % | -0.03 [-0.07, +0.01] | 0.38 |
| lr 1e-3, 50 ep | 58 % | 57 % | -0.01 [-0.08, +0.06] | 1.00 |
| lr 1e-3, 100 ep | 95 % | 90 % | -0.05 [-0.10, 0.00] | 0.13 |
| lr 0.1, 100 ep | 10 % | 57 % | **+0.47 [+0.36, +0.58]** | < 1e-3 |

Other paired metrics (same file):

* **Training success rate**: no difference at lr 1e-3 (CIs include 0); +5.1 points
  [+3.6, +6.6] at lr 0.1.
* **Episodes to first success** (censored at budget): no difference in any cell
  (all CIs include 0). This is expected: before the first success every transition has
  reward 0, both buffers hold the same data, and discovery is driven by the shared
  epsilon-greedy stream. PER cannot speed up *discovery* of a sparse reward; it can only
  change how fast the reward is *propagated* once found.
* **Start-state value `max_a Q(S0,a)`** (optimum 95; replay-independent): at lr 1e-3
  / 100 ep PER is *behind* uniform (72.0 vs 80.7, Delta -8.7 [-14.2, -3.2]); at lr 0.1 PER
  is far ahead (27.5 vs 7.5, Delta +20.1 [+12.7, +28.9]).
* **Gate count of the greedy circuit**: every successful circuit is the minimal 2-gate
  solution for PER; uniform at lr 1e-3/100 ep had 2 of 95 successes use 4 gates.
* **Stability**: policy churn at S0 (`greedy_flips`) is equal at lr 1e-3 and lower for
  PER at lr 0.1 (23.3 vs 28.1 flips, Delta -4.8 [-8.0, -1.7]). The raw training loss is
  **not** comparable between methods (PER's is importance-weighted and computed on a
  non-uniform sample), so `final_loss` is reported only as a diagnostic.

### B2. Why PER helps at lr 0.1 and not at lr 1e-3 (`lr_confound.csv`, `ablation_beta0.*`)

The mean importance-sampling weight in PER batches is **about 0.03** (max-weight
normalisation with a sparse-reward buffer: a few high-TD transitions dominate, the
minimum priority is tiny, so sampled items get weights far below 1). PER therefore takes
gradient steps roughly 30x smaller than uniform at the same nominal learning rate.

Learning-rate control (uniform replay at intermediate rates, 100 ep):

| Method | lr | Success | mean IS weight |
|---|---|---|---|
| uniform | 1e-3 | 95 % | 1 |
| uniform | 1e-2 | 68 % | 1 |
| uniform | 3e-2 | 51 % | 1 |
| uniform | 1e-1 | 10 % | 1 |
| PER | 1e-3 | 90 % | 0.031 |
| PER | 1e-2 | 79 % | 0.034 |
| PER | 1e-1 | 57 % | 0.029 |

Ablation, PER with beta = 0 (prioritised sampling, all IS weights = 1):

| Cell | Uniform | PER beta=0 | Full PER | beta=0 vs uniform Delta [CI] |
|---|---|---|---|---|
| lr 1e-3, 50 ep | 58 % | 63 % | 57 % | +0.05 [-0.02, +0.13] |
| lr 1e-3, 100 ep | 95 % | 93 % | 90 % | -0.02 [-0.07, +0.03] |
| lr 0.1, 100 ep | 10 % | 44 % | 57 % | **+0.34 [+0.23, +0.45]** |

Interpretation:

1. At lr 0.1 uniform DQN is unstable (training loss ~37, `Q(S0)` stuck near 7).
   Part of PER's gain is a smaller effective step (IS weights), but prioritised sampling
   alone (beta = 0) still recovers 44 % vs 10 %, so prioritisation itself genuinely
   helps when optimisation is noisy: the rare rewarded transitions are replayed often
   enough for `Q(S1, CNOT01)` and then `Q(S0, H0)` to be learned despite the noise.
2. At a well-chosen lr the sparse-reward signal is already propagated by uniform
   replay within the budget; PER brings no measurable benefit, and with IS weights it
   slightly *slows* value propagation (lower `Q(S0)`, 90 % vs 95 %, CI touching 0).
3. The 25-episode cell is uninformative for either method: with a hard target copy
   every 25 episodes, `Q(S0, .)` can only be bootstrapped after the single copy at
   episode 25, so almost no round can evaluate successfully regardless of replay.

### B3. Answer to the research question

* **Learning speed** (episodes to first success, training success curves): PER does
  **not** improve it at the tuned learning rate; discovery of the sparse reward is
  exploration-bound and identical for both buffers.
* **Final success rate**: **no improvement** at lr 1e-3 (if anything a small, not
  significant, decrease); a **large, significant improvement at the paper's lr 0.1**
  (10 % -> 57 %, and 44 % with prioritised sampling alone).
* **Stability**: PER is more robust to the paper's over-large learning rate (fewer
  greedy-policy flips, higher and steadier `Q(S0)`), partly because its IS weights act
  as an implicit step-size reduction.

So, in the paper's own setting PER would roughly quintuple the reported DQN success
rate, but the fairer comparison, after fixing the learning rate, shows PER is neutral.
The honest headline is: *PER mostly compensates for a poor optimiser setting; it does
not accelerate sparse-reward discovery in this 2-qubit task.*

## Files for the LaTeX report
* Tables: `results/m2/figures/paired_<cell>.tex` (booktabs), `paired_all.csv`,
  `lr_confound.csv`, `ablation_beta0_summary.csv`, `ablation_beta0_paired.csv`,
  `success_lengths.csv`; milestone-1 table `results/figures/comparison.csv`.
* Figures: `eval_success.png`, `first_success.png`, `q0_curves.png`,
  `curves_<cell>.png`; milestone-1 `results/figures/training_curves.png`.
* Reproduce everything: `scripts/run_m2_sweep.py --workers 12`, the three confound and
  three ablation runs listed in `docs/PLAN.md`, then `scripts/compare.py`.
