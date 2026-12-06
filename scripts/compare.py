"""CLI: paired uniform-vs-PER comparison for the milestone-2 sweep.

    uv run python scripts/compare.py --results results/m2 --out results/m2/figures

Writes, per (lr, episodes) cell: paired_<cell>.csv / .tex; plus overall
paired_all.csv, success_lengths.csv, and figures:
    curves_<cell>.png   training success / reward / length / loss, uniform vs PER
    first_success.png   ECDF of episodes-to-first-success per cell
    eval_success.png    greedy success rate per cell with paired-difference CIs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantum_circuit_rl.analysis import SERIES_COLORS, load_experiment, plot_training_curves  # noqa: E402
from quantum_circuit_rl.compare import (  # noqa: E402
    SWEEP_CELLS as CELLS,
    cell_name,
    paired_metrics,
    per_seed_metrics,
    success_length_summary,
    to_latex,
)

UNI, PER = SERIES_COLORS[0], SERIES_COLORS[1]


def load_cell(results: Path, lr: float, ep: int):
    u = load_experiment(results / f"bell_uniform_{cell_name(lr, ep)}")
    p = load_experiment(results / f"bell_per_{cell_name(lr, ep)}")
    return u, p


def plot_first_success(cells, out: Path) -> None:
    fig, axes = plt.subplots(1, len(cells), figsize=(3.6 * len(cells), 3.4), constrained_layout=True, sharey=True)
    for ax, (lr, ep, mu, mp) in zip(np.atleast_1d(axes), cells):
        for m, color, label in ((mu, UNI, "uniform"), (mp, PER, "PER")):
            x = np.sort(m["first_success_episode"].to_numpy())
            y = np.arange(1, len(x) + 1) / len(x)
            ax.step(x, y, where="post", color=color, linewidth=2, label=label)
        ax.set_title(f"lr={lr:g}, {ep} episodes", loc="left", fontsize=10)
        ax.set_xlabel("episodes to first success")
        ax.grid(True, color="#e5e4e0", linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("fraction of seeds")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Episodes until the first successful training circuit (ECDF over 100 seeds; censored at budget)", fontsize=10)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_q0(cells_loaded, out: Path) -> None:
    """max_a Q(S0, a) over training: a replay-independent view of learning and stability."""
    fig, axes = plt.subplots(1, len(cells_loaded), figsize=(3.6 * len(cells_loaded), 3.4), constrained_layout=True)
    for ax, (lr, ep, u, pr) in zip(np.atleast_1d(axes), cells_loaded):
        for exp, color, label in ((u, UNI, "uniform"), (pr, PER, "PER")):
            piv = exp.episodes.pivot(index="episode", columns="round", values="q0_max")
            m, sd = piv.mean(axis=1), piv.std(axis=1, ddof=0)
            ax.plot(piv.index, m, color=color, linewidth=2, label=label)
            ax.fill_between(piv.index, m - sd, m + sd, color=color, alpha=0.15, linewidth=0)
        ax.axhline(95.0, color="#52514e", linewidth=1, linestyle="--")
        ax.set_title(f"lr={lr:g}, {ep} episodes", loc="left", fontsize=10)
        ax.set_xlabel("training episode")
        ax.grid(True, color="#e5e4e0", linewidth=0.8)
        for sname in ("top", "right"):
            ax.spines[sname].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("max_a Q(S0, a)   (dashed: optimum 95)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Start-state value estimate during training (mean +/- std over 100 seeds)", fontsize=10)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def confound_table(results: Path, confound: Path) -> pd.DataFrame:
    """Learning-rate control: is PER's gain at lr=0.1 just a smaller effective step size?"""
    rows = []
    runs = [
        ("uniform", 0.001, results / "bell_uniform_lr0.001_ep100"),
        ("uniform", 0.01, confound / "bell_uniform_lr0.01_ep100"),
        ("uniform", 0.03, confound / "bell_uniform_lr0.03_ep100"),
        ("uniform", 0.1, results / "bell_uniform_lr0.1_ep100"),
        ("per", 0.001, results / "bell_per_lr0.001_ep100"),
        ("per", 0.01, confound / "bell_per_lr0.01_ep100"),
        ("per", 0.1, results / "bell_per_lr0.1_ep100"),
    ]
    for method, lr, path in runs:
        if not (path / "summary.json").exists():
            continue
        e = load_experiment(path)
        rows.append(
            {
                "method": method,
                "lr": lr,
                "eval_success_rate": e.summary["eval_success_rate"],
                "train_success_rate": e.summary["train_success_rate_mean"],
                "mean_is_weight": float(e.episodes["mean_is_weight"].mean()),
                "effective_lr_mean_w": lr * float(e.episodes["mean_is_weight"].mean()),
                "q0_max_final_mean": float(e.episodes[e.episodes["episode"] >= 90]["q0_max"].mean()),
            }
        )
    return pd.DataFrame(rows)


def ablation_tables(results: Path, ablation: Path, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """beta = 0 ablation (prioritised sampling, no IS weights) vs uniform and vs full PER, paired."""
    summary_rows, paired_rows = [], []
    for lr, ep in CELLS:
        path = ablation / f"bell_pernoIS_{cell_name(lr, ep)}"
        if not (path / "summary.json").exists():
            continue
        u, pr = load_cell(results, lr, ep)
        ab = load_experiment(path)
        mu = per_seed_metrics(u.rounds, u.episodes, ep)
        mp = per_seed_metrics(pr.rounds, pr.episodes, ep)
        ma = per_seed_metrics(ab.rounds, ab.episodes, ep)
        for method, m in (("uniform", mu), ("per_beta0", ma), ("per", mp)):
            summary_rows.append(
                {
                    "cell": cell_name(lr, ep),
                    "method": method,
                    "eval_success_rate": m["eval_success"].mean(),
                    "train_success_rate": m["train_success_rate"].mean(),
                    "q0_max_final": m["q0_max_final"].mean(),
                    "mean_is_weight": m["final_is_weight"].mean(),
                }
            )
        for control_name, control in (("uniform", mu), ("per", mp)):
            t = paired_metrics(ma, control, n_boot=n_boot, seed=0)
            t = t[t["metric"].isin(["eval_success", "train_success_rate", "q0_max_final", "first_success_episode"])]
            t.insert(0, "cell", cell_name(lr, ep))
            t.insert(1, "control", control_name)
            paired_rows.append(t.rename(columns={"per_mean": "per_beta0_mean", "uniform_mean": "control_mean"}))
    return pd.DataFrame(summary_rows), pd.concat(paired_rows, ignore_index=True) if paired_rows else pd.DataFrame()


def plot_eval_success(table: pd.DataFrame, out: Path) -> None:
    sub = table[table["metric"] == "eval_success"].reset_index(drop=True)
    x = np.arange(len(sub))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    w = 0.36
    ax0.bar(x - w / 2, sub["uniform_mean"], w, color=UNI, label="uniform")
    ax0.bar(x + w / 2, sub["per_mean"], w, color=PER, label="PER")
    ax0.set_xticks(x, sub["cell"])
    ax0.set_ylim(0, 1)
    ax0.set_ylabel("greedy eval success rate")
    ax0.set_title("Final success rate", loc="left", fontsize=10)
    ax0.legend(frameon=False, fontsize=9)
    err = np.vstack([sub["diff"] - sub["ci_lo"], sub["ci_hi"] - sub["diff"]])
    ax1.errorbar(x, sub["diff"], yerr=err, fmt="o", color="#0b0b0b", capsize=4)
    ax1.axhline(0, color="#52514e", linewidth=1)
    ax1.set_xticks(x, sub["cell"])
    ax1.set_ylabel("PER - uniform (paired, 95% CI)")
    ax1.set_title("Paired difference in success rate", loc="left", fontsize=10)
    for ax in (ax0, ax1):
        ax.grid(True, axis="y", color="#e5e4e0", linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/m2")
    p.add_argument("--out", default="results/m2/figures")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--confound", default="results/m2_confound")
    p.add_argument("--ablation", default="results/m2_ablation")
    args = p.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_rows, cells, lengths, loaded = [], [], [], []
    for lr, ep in CELLS:
        u, pr = load_cell(results, lr, ep)
        mu = per_seed_metrics(u.rounds, u.episodes, ep)
        mp = per_seed_metrics(pr.rounds, pr.episodes, ep)
        table = paired_metrics(mp, mu, n_boot=args.n_boot, seed=0)
        table.insert(0, "cell", cell_name(lr, ep))
        table.insert(1, "lr", lr)
        table.insert(2, "episodes", ep)
        table.to_csv(out / f"paired_{cell_name(lr, ep)}.csv", index=False)
        (out / f"paired_{cell_name(lr, ep)}.tex").write_text(
            to_latex(table, f"Paired PER vs. uniform replay, Bell $\\Phi^+$, lr={lr:g}, {ep} episodes/round, 100 seeds.", f"tab:paired_{cell_name(lr, ep)}")
        )
        all_rows.append(table)
        cells.append((lr, ep, mu, mp))
        loaded.append((lr, ep, u, pr))
        sl = success_length_summary(pr.rounds, u.rounds)
        sl.insert(0, "cell", cell_name(lr, ep))
        lengths.append(sl)
        plot_training_curves([u, pr], out / f"curves_{cell_name(lr, ep)}.png", window=max(3, ep // 10))

    table_all = pd.concat(all_rows, ignore_index=True)
    table_all.to_csv(out / "paired_all.csv", index=False)
    pd.concat(lengths, ignore_index=True).to_csv(out / "success_lengths.csv", index=False)
    plot_first_success(cells, out / "first_success.png")
    plot_eval_success(table_all, out / "eval_success.png")
    plot_q0(loaded, out / "q0_curves.png")
    conf = confound_table(results, Path(args.confound))
    conf.to_csv(out / "lr_confound.csv", index=False)
    (out / "lr_confound.md").write_text(conf.to_markdown(index=False, floatfmt=".3f"))
    print("\nLearning-rate control (uniform at intermediate lr vs PER):")
    print(conf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    abl_summary, abl_paired = ablation_tables(results, Path(args.ablation), args.n_boot)
    if len(abl_summary):
        abl_summary.to_csv(out / "ablation_beta0_summary.csv", index=False)
        abl_paired.to_csv(out / "ablation_beta0_paired.csv", index=False)
        (out / "ablation_beta0.md").write_text(
            abl_summary.to_markdown(index=False, floatfmt=".3f") + "\n\n" + abl_paired.to_markdown(index=False, floatfmt=".3f")
        )
        print("\nAblation: PER with beta = 0 (prioritised sampling, unit IS weights):")
        print(abl_summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(abl_paired[["cell", "control", "metric", "per_beta0_mean", "control_mean", "diff", "ci_lo", "ci_hi", "p_mcnemar"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    show = table_all[["cell", "metric", "per_mean", "uniform_mean", "diff", "ci_lo", "ci_hi", "p_mcnemar"]]
    pd.set_option("display.width", 200)
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    (out / "paired_all.md").write_text(show.to_markdown(index=False, floatfmt=".3f"))
    print(f"\nwrote tables and figures to {out}")


if __name__ == "__main__":
    main()
