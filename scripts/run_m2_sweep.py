"""Milestone-2 sweep: uniform vs PER on identical seeds, budgets and hyperparameters.

Grid (Bell |Phi+>, gate cap 20, seeds 0-99, everything else from bell_baseline_lr1e-3.yaml):
    lr 1e-3  x  episodes {25, 50, 100}  x  replay {uniform, per}
    lr 0.1   x  episodes {100}          x  replay {uniform, per}   (paper's learning rate)

    uv run python scripts/run_m2_sweep.py --workers 12 --out results/m2
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantum_circuit_rl.compare import SWEEP_CELLS as GRID, cell_name  # noqa: E402
from quantum_circuit_rl.dqn.config import ReplayConfig, load_config  # noqa: E402
from quantum_circuit_rl.train import run_experiment, summarize  # noqa: E402


def run_name(lr: float, episodes: int, kind: str) -> str:
    return f"bell_{kind}_{cell_name(lr, episodes)}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="configs/bell_baseline_lr1e-3.yaml")
    p.add_argument("--per", default="configs/bell_per_lr1e-3.yaml", help="supplies the PER replay section")
    p.add_argument("--out", default="results/m2")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rounds", type=int, default=None, help="override n_rounds (smoke tests)")
    args = p.parse_args()

    base = load_config(args.base)
    per_replay: ReplayConfig = load_config(args.per).replay
    assert per_replay.kind == "per"
    for lr, episodes in GRID:
        for kind in ("uniform", "per"):
            replay = per_replay if kind == "per" else ReplayConfig(kind="uniform")
            cfg = dataclasses.replace(
                base,
                name=run_name(lr, episodes, kind),
                episodes_per_round=episodes,
                dqn=dataclasses.replace(base.dqn, learning_rate=lr),
                replay=replay,
                **({"n_rounds": args.rounds} if args.rounds else {}),
            )
            out = Path(args.out) / cfg.name
            if (out / "summary.json").exists():
                print(f"skip {cfg.name} (exists)", flush=True)
                continue
            t0 = time.perf_counter()
            res = run_experiment(cfg, out_dir=out, workers=args.workers)
            s = summarize(res)
            print(
                f"{cfg.name}: eval={s['eval_success_rate']:.2f} train={s['train_success_rate_mean']:.3f} "
                f"first_med={s['first_success_episode_median']} ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
