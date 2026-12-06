"""Load saved experiments, build comparison tables, and plot training curves.

Curves show the mean across rounds (seeds) of a moving average over episodes,
with a +/- 1 std band; one line per experiment so uniform replay and PER can be
overlaid directly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Fixed categorical order (colorblind-validated reference palette); never cycled.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


@dataclass(frozen=True)
class LoadedExperiment:
    name: str
    path: Path
    episodes: pd.DataFrame
    rounds: pd.DataFrame
    summary: dict


def load_experiment(path: str | Path) -> LoadedExperiment:
    path = Path(path)
    summary = json.loads((path / "summary.json").read_text())
    return LoadedExperiment(
        name=summary["name"],
        path=path,
        episodes=pd.read_csv(path / "episodes.csv"),
        rounds=pd.read_csv(path / "rounds.csv"),
        summary=summary,
    )


def comparison_table(experiments: list[LoadedExperiment]) -> pd.DataFrame:
    cols = [
        "n_rounds",
        "eval_success_rate",
        "train_success_rate_mean",
        "train_success_rate_std",
        "first_success_episode_median",
        "rounds_with_any_training_success",
        "mean_eval_length",
    ]
    rows = [{"experiment": e.name, **{c: e.summary.get(c) for c in cols}} for e in experiments]
    return pd.DataFrame(rows)


def _curve(df: pd.DataFrame, column: str, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-round moving average of ``column`` over episodes, then mean/std across rounds."""
    pivot = df.pivot(index="episode", columns="round", values=column).astype(float)
    smoothed = pivot.rolling(window, min_periods=1).mean()
    return smoothed.index.to_numpy(), smoothed.mean(axis=1).to_numpy(), smoothed.std(axis=1, ddof=0).to_numpy()


_PANELS = [
    ("success", "Training success rate", "fraction of episodes reaching target"),
    ("reward", "Episode reward", "return"),
    ("length", "Episode length", "gates per episode"),
    ("mean_loss", "TD loss", "mean MSE per episode"),
]


def plot_training_curves(experiments: list[LoadedExperiment], out_path: str | Path, window: int = 10) -> None:
    if len(experiments) > len(SERIES_COLORS):
        raise ValueError(f"at most {len(SERIES_COLORS)} experiments can be overlaid")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (col, title, ylabel) in zip(axes.flat, _PANELS):
        for color, exp in zip(SERIES_COLORS, experiments):
            x, mean, std = _curve(exp.episodes, col, window)
            ax.plot(x, mean, color=color, linewidth=2, label=exp.name)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("training episode")
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#e5e4e0", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Bell |Phi+> DQN: mean +/- std across rounds (moving average, window={window})", fontsize=11)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
