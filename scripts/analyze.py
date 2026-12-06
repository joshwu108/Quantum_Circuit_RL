"""CLI: compare saved experiments and plot training curves.

    uv run python scripts/analyze.py results/bell_dqn_uniform_paper results/bell_dqn_uniform_lr1e-3 --out results/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantum_circuit_rl.analysis import comparison_table, load_experiment, plot_training_curves  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="+", help="result directories")
    p.add_argument("--out", default="results/figures")
    p.add_argument("--window", type=int, default=10)
    args = p.parse_args()

    exps = [load_experiment(d) for d in args.experiments]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = comparison_table(exps)
    table.to_csv(out / "comparison.csv", index=False)
    (out / "comparison.md").write_text(table.to_markdown(index=False))
    plot_training_curves(exps, out / "training_curves.png", window=args.window)
    print(table.to_string(index=False))
    print(f"wrote {out / 'comparison.csv'}, {out / 'comparison.md'}, {out / 'training_curves.png'}")


if __name__ == "__main__":
    main()
