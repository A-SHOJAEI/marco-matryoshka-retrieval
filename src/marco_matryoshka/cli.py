from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data import run_data_pipeline
from .eval import run_evaluation
from .report import write_report
from .train import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="marco-matryoshka",
        description="Research pipeline for Matryoshka dense retrieval on MS MARCO",
    )
    parser.add_argument(
        "command",
        choices=["data", "train", "eval", "report"],
        help="Pipeline stage to execute",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config(args.config)

    if args.command == "data":
        run_data_pipeline(cfg)
    elif args.command == "train":
        run_training(cfg)
    elif args.command == "eval":
        run_evaluation(cfg)
    elif args.command == "report":
        write_report(
            results_path=(Path(cfg.paths["artifacts_dir"]) / "results.json"),
            report_path=(Path(cfg.paths["artifacts_dir"]) / "report.md"),
        )
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
