"""Paired comparison of two replay schemes run on identical seeds.

Every round ``i`` of the PER experiment and of the uniform experiment used seed
``base_seed + i``, the same environment, network initialisation, epsilon schedule
and evaluation. Metrics are therefore compared *per seed* (paired), which removes
seed-to-seed variance from the comparison. Confidence intervals come from a
paired bootstrap over seeds (percentile method); for the binary eval-success
outcome an exact McNemar test on discordant pairs is also reported.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd


# (learning rate, episodes per round) cells of the milestone-2 sweep; shared by the sweep and compare scripts.
SWEEP_CELLS: tuple[tuple[float, int], ...] = ((1e-3, 25), (1e-3, 50), (1e-3, 100), (0.1, 100))


def cell_name(lr: float, episodes: int) -> str:
    return f"lr{lr:g}_ep{episodes}"


@dataclass(frozen=True)
class PairedEstimate:
    diff: float  # mean(treatment - control)
    lo: float
    hi: float


def paired_bootstrap_ci(treatment: np.ndarray, control: np.ndarray, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> PairedEstimate:
    t = np.asarray(treatment, dtype=float)
    c = np.asarray(control, dtype=float)
    if t.shape != c.shape or t.ndim != 1:
        raise ValueError("treatment and control must be 1-D arrays of equal length")
    d = t - c
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return PairedEstimate(diff=float(d.mean()), lo=float(lo), hi=float(hi))


def mcnemar_exact_p(treatment: np.ndarray, control: np.ndarray) -> float:
    """Two-sided exact McNemar test for paired binary outcomes."""
    t_ok = np.asarray(treatment).astype(bool)
    c_ok = np.asarray(control).astype(bool)
    b = int(np.sum(t_ok & ~c_ok))  # treatment succeeded, control failed
    c = int(np.sum(~t_ok & c_ok))  # control succeeded, treatment failed
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) * 0.5**n
    return float(min(1.0, 2.0 * tail))


def per_seed_metrics(rounds: pd.DataFrame, episodes: pd.DataFrame, episodes_per_round: int, final_window: int = 10) -> pd.DataFrame:
    """One row per seed with the metrics we compare.

    ``first_success_episode`` is right-censored at ``episodes_per_round`` for seeds
    that never succeeded during training (a conservative convention; the
    uncensored fraction is reported separately as ``any_training_success``).
    ``final_loss`` is the mean training objective over the last ``final_window``
    episodes. **It is not comparable across replay kinds**: for PER it is
    importance-weighted and computed on a non-uniform sample. Replay-independent
    stability measures are ``q0_max_std_final`` (std of max_a Q(S0, a) over the
    final window) and ``greedy_flips`` (how often the greedy action at S0 changed).
    """
    r = rounds.set_index("seed").sort_index()
    first = r["first_success_episode"]
    last = episodes[episodes["episode"] >= episodes_per_round - final_window]
    g = last.groupby("seed")
    cols = {
        "eval_success": r["eval_success"].astype(int),
        "eval_length": r["eval_length"].astype(float),
        "train_success_rate": r["train_success_rate"].astype(float),
        "first_success_episode": first.fillna(episodes_per_round).astype(float),
        "any_training_success": first.notna().astype(int),
        "final_loss": g["mean_loss"].mean().reindex(r.index),
    }
    if "q0_max" in episodes.columns:
        cols["q0_max_std_final"] = g["q0_max"].std(ddof=0).reindex(r.index)
        cols["q0_max_final"] = g["q0_max"].mean().reindex(r.index)
    if "mean_abs_td" in episodes.columns:
        cols["final_abs_td"] = g["mean_abs_td"].mean().reindex(r.index)
    if "mean_is_weight" in episodes.columns:
        cols["final_is_weight"] = g["mean_is_weight"].mean().reindex(r.index)
    if "greedy_flips" in r.columns:
        cols["greedy_flips"] = r["greedy_flips"].astype(float)
    out = pd.DataFrame(cols)
    out.index.name = "seed"
    return out


METRIC_LABELS = {
    "eval_success": "Greedy eval success (fraction)",
    "train_success_rate": "Training success rate",
    "first_success_episode": "Episodes to first success (censored at budget)",
    "any_training_success": "Seeds with any training success (fraction)",
    "eval_length": "Gate count of greedy circuit (20 = failure)",
    "q0_max_final": "max_a Q(S0,a), last 10 episodes (optimum 95)",
    "q0_max_std_final": "Std of max_a Q(S0,a) over last 10 episodes",
    "greedy_flips": "Greedy-action changes at S0 during training",
    "final_abs_td": "Mean |TD| on sampled batches, last 10 ep. (diagnostic)",
    "final_loss": "Training objective, last 10 ep. (IS-weighted for PER; diagnostic)",
}


def paired_metrics(per: pd.DataFrame, uniform: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    if not per.index.equals(uniform.index):
        raise ValueError("PER and uniform results must cover identical seeds")
    rows = []
    for metric, label in METRIC_LABELS.items():
        if metric not in per.columns or metric not in uniform.columns:
            continue
        t, c = per[metric].to_numpy(float), uniform[metric].to_numpy(float)
        mask = ~(np.isnan(t) | np.isnan(c))
        est = paired_bootstrap_ci(t[mask], c[mask], n_boot=n_boot, seed=seed)
        rows.append(
            {
                "metric": metric,
                "label": label,
                "per_mean": float(np.mean(t[mask])),
                "uniform_mean": float(np.mean(c[mask])),
                "diff": est.diff,
                "ci_lo": est.lo,
                "ci_hi": est.hi,
                "n_pairs": int(mask.sum()),
                "p_mcnemar": mcnemar_exact_p(t[mask], c[mask]) if metric in ("eval_success", "any_training_success") else np.nan,
            }
        )
    return pd.DataFrame(rows)


def success_length_summary(rounds_per: pd.DataFrame, rounds_uniform: pd.DataFrame) -> pd.DataFrame:
    """Gate count of *successful* greedy circuits only (unpaired: success sets differ)."""
    rows = []
    for name, r in (("per", rounds_per), ("uniform", rounds_uniform)):
        ok = r[r["eval_success"]]
        rows.append(
            {
                "method": name,
                "n_success": int(len(ok)),
                "mean_gates": float(ok["eval_length"].mean()) if len(ok) else np.nan,
                "frac_minimal_2_gates": float((ok["eval_length"] == 2).mean()) if len(ok) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def to_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    """Compact LaTeX table of paired differences with 95% CIs."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Metric & PER & Uniform & $\Delta$ (PER $-$ Uniform) [95\% CI] \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"{row['label']} & {row['per_mean']:.3f} & {row['uniform_mean']:.3f} & "
            f"{row['diff']:+.3f} [{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}] \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"
