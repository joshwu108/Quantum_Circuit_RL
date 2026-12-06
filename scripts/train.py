"""CLI: run a multi-round DQN experiment from a YAML config.

    uv run python scripts/train.py --config configs/bell_paper.yaml --out results/bell_paper
    uv run python scripts/train.py --config configs/bell_paper.yaml --rounds 5 --episodes 50  # quick override
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantum_circuit_rl.dqn.config import load_config  # noqa: E402
from quantum_circuit_rl.train import run_experiment, summarize  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out", default=None, help="output directory (default: results/<config name>)")
    p.add_argument("--rounds", type=int, default=None, help="override n_rounds")
    p.add_argument("--episodes", type=int, default=None, help="override episodes_per_round")
    p.add_argument("--seed", type=int, default=None, help="override base_seed")
    p.add_argument("--lr", type=float, default=None, help="override dqn.learning_rate")
    p.add_argument("--name", default=None, help="override experiment name")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="rounds run in parallel, each in a fresh spawned process")
    args = p.parse_args()

    cfg = load_config(args.config)
    overrides = {k: v for k, v in {"n_rounds": args.rounds, "episodes_per_round": args.episodes, "base_seed": args.seed}.items() if v is not None}
    if args.lr is not None:
        overrides["dqn"] = dataclasses.replace(cfg.dqn, learning_rate=args.lr)
    if args.name is not None:
        overrides["name"] = args.name
    cfg = dataclasses.replace(cfg, **overrides)
    out = Path(args.out) if args.out else Path("results") / cfg.name
    result = run_experiment(cfg, out_dir=out, verbose=not args.quiet, workers=args.workers)
    print(json.dumps(summarize(result), indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
