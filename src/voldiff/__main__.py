"""Command line: python -m voldiff <stage> [--seed K] [--small]."""

import argparse
from pathlib import Path

from .config import FAST, FULL
from .evaluation.figures import draw
from .evaluation.run import evaluate
from .training.finetune import finetune
from .training.pretrain import pretrain
from .training.volgan import train_volgan

STAGES = {"train": pretrain, "volgan": train_volgan, "finetune": finetune}


def main():
    parser = argparse.ArgumentParser(prog="voldiff")
    parser.add_argument("stage", choices=[*STAGES, "evaluate", "figures"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    cfg = FAST if args.small else FULL
    if args.stage in STAGES:
        STAGES[args.stage](cfg, Path("runs") / cfg.name / f"seed{args.seed}", args.seed)
    elif args.stage == "evaluate":
        evaluate(cfg, args.seed)
    else:
        draw(Path("results") / cfg.name)


if __name__ == "__main__":
    main()
