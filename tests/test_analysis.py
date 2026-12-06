from pathlib import Path

import pandas as pd

from quantum_circuit_rl.analysis import comparison_table, load_experiment, plot_training_curves
from quantum_circuit_rl.dqn.config import DQNConfig, EnvConfig, ExperimentConfig
from quantum_circuit_rl.train import run_experiment


def _make(tmp_path: Path, name: str) -> Path:
    cfg = ExperimentConfig(
        name=name, n_rounds=2, episodes_per_round=8, base_seed=1,
        env=EnvConfig(max_steps=4), dqn=DQNConfig(batch_size=4, buffer_size=50, hidden_sizes=(8,)),
    )
    out = tmp_path / name
    run_experiment(cfg, out_dir=out)
    return out


def test_load_experiment_returns_frames_and_summary(tmp_path):
    exp = load_experiment(_make(tmp_path, "a"))
    assert exp.name == "a"
    assert len(exp.episodes) == 16 and len(exp.rounds) == 2
    assert "eval_success_rate" in exp.summary


def test_comparison_table_has_one_row_per_experiment(tmp_path):
    exps = [load_experiment(_make(tmp_path, n)) for n in ("a", "b")]
    table = comparison_table(exps)
    assert isinstance(table, pd.DataFrame) and list(table["experiment"]) == ["a", "b"]
    assert {"eval_success_rate", "train_success_rate_mean", "first_success_episode_median"} <= set(table.columns)


def test_plot_training_curves_writes_png(tmp_path):
    exps = [load_experiment(_make(tmp_path, n)) for n in ("a", "b")]
    out = tmp_path / "curves.png"
    plot_training_curves(exps, out, window=3)
    assert out.exists() and out.stat().st_size > 1000
