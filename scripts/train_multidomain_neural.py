"""Run progressive multi-domain neural experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from topicsense.training.multidomain_neural import (
    DOMAINS,
    run_domain_neural_experiments,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Progressive multi-domain TextCNN and BiLSTM experiments."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/multidomain_neural.yaml"),
    )
    parser.add_argument(
        "--domain",
        choices=("all", *DOMAINS),
        default="all",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    project_root = Path.cwd()

    domains = DOMAINS if args.domain == "all" else (args.domain,)

    for domain in domains:
        run_domain_neural_experiments(
            domain=domain,
            config=config,
            project_root=project_root,
        )


if __name__ == "__main__":
    main()
