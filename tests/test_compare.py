"""Paired uniform-vs-PER statistics."""
import numpy as np
import pandas as pd
import pytest

from quantum_circuit_rl.compare import (
    mcnemar_exact_p,
    paired_bootstrap_ci,
    paired_metrics,
    per_seed_metrics,
)


def test_paired_bootstrap_ci_recovers_mean_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, size=200)
    b = a + 0.5 + rng.normal(0.0, 0.1, size=200)
    est = paired_bootstrap_ci(b, a, n_boot=2000, seed=1)
    assert est.diff == pytest.approx(0.5, abs=0.05)
    assert est.lo < 0.5 < est.hi
    assert est.hi - est.lo < 0.1


def test_paired_bootstrap_ci_is_deterministic_for_seed():
    a = np.arange(10.0)
    b = a[::-1]
    assert paired_bootstrap_ci(a, b, seed=3) == paired_bootstrap_ci(a, b, seed=3)


def test_paired_bootstrap_ci_handles_identical_arrays():
    a = np.ones(20)
    est = paired_bootstrap_ci(a, a, seed=0)
    assert est.diff == 0.0 and est.lo == 0.0 and est.hi == 0.0


def test_mcnemar_exact_p_values():
    # no discordant pairs -> p = 1
    assert mcnemar_exact_p(np.array([1, 1, 0]), np.array([1, 1, 0])) == 1.0
    # 10 wins for treatment, 0 for control -> two-sided p = 2 * 0.5**10
    t = np.array([1] * 10 + [1] * 5)
    c = np.array([0] * 10 + [1] * 5)
    assert mcnemar_exact_p(t, c) == pytest.approx(2 * 0.5**10)


def _fake_experiment(name, n_seeds=6, succ=(1, 1, 0, 1, 0, 1), first=(3, 5, None, 2, None, 7), ep_per_round=10):
    rounds = pd.DataFrame(
        {
            "round": range(n_seeds),
            "seed": range(n_seeds),
            "eval_success": [bool(s) for s in succ],
            "eval_length": [2 if s else ep_per_round for s in succ],
            "first_success_episode": [np.nan if f is None else f for f in first],
            "train_success_rate": [0.1 * (i + 1) for i in range(n_seeds)],
        }
    )
    eps = pd.DataFrame(
        [
            {"round": r, "seed": r, "episode": e, "mean_loss": float(r + e), "success": e > 5, "reward": 0.0, "length": 3}
            for r in range(n_seeds)
            for e in range(ep_per_round)
        ]
    )
    return name, rounds, eps


def test_per_seed_metrics_censors_missing_first_success_at_budget():
    name, rounds, eps = _fake_experiment("x")
    m = per_seed_metrics(rounds, eps, episodes_per_round=10, final_window=3)
    assert list(m.index) == list(range(6))
    assert m.loc[2, "first_success_episode"] == 10 and m.loc[0, "first_success_episode"] == 3
    assert m.loc[2, "any_training_success"] == 0 and m.loc[0, "any_training_success"] == 1
    # final-window loss: mean over episodes 7,8,9 of (r + e) = r + 8
    assert m.loc[1, "final_loss"] == pytest.approx(9.0)
    assert m.loc[0, "eval_success"] == 1 and m.loc[0, "eval_length"] == 2


def test_paired_metrics_table_has_ci_columns_and_same_seed_alignment():
    _, r_u, e_u = _fake_experiment("u", succ=(1, 0, 0, 1, 0, 1), first=(3, None, None, 2, None, 7))
    _, r_p, e_p = _fake_experiment("p", succ=(1, 1, 0, 1, 1, 1), first=(2, 5, None, 1, 4, 3))
    mu = per_seed_metrics(r_u, e_u, 10)
    mp = per_seed_metrics(r_p, e_p, 10)
    table = paired_metrics(mp, mu, n_boot=500, seed=0)
    assert {"metric", "per_mean", "uniform_mean", "diff", "ci_lo", "ci_hi", "n_pairs"} <= set(table.columns)
    row = table.set_index("metric").loc["eval_success"]
    assert row["diff"] == pytest.approx(2 / 6)
    assert row["n_pairs"] == 6
    assert "p_mcnemar" in table.columns and not np.isnan(row["p_mcnemar"])
    with pytest.raises(ValueError):
        paired_metrics(mp, mu.iloc[:-1], n_boot=10, seed=0)


def test_per_seed_metrics_includes_stability_columns():
    name, rounds, eps = _fake_experiment("x")
    eps = eps.assign(q0_max=eps["episode"].astype(float), q0_greedy_action=(eps["episode"] % 2), mean_abs_td=1.0, mean_is_weight=0.5)
    rounds = rounds.assign(greedy_flips=[9] * len(rounds))
    m = per_seed_metrics(rounds, eps, episodes_per_round=10, final_window=3)
    assert m.loc[0, "q0_max_std_final"] == pytest.approx(np.std([7.0, 8.0, 9.0]))
    assert m.loc[0, "greedy_flips"] == 9
    assert m.loc[0, "final_abs_td"] == pytest.approx(1.0)
