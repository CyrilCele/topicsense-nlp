"""Run progressive multi-domain transformer experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from topicsense.training.multidomain_transformers import (
    run_multidomain_transformer_experiments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-domain DistilBERT and frozen-embedding experiments."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/multidomain_transformers.yaml"),
    )
    parser.add_argument(
        "--domain",
        choices=("all", "news", "academic", "social_media"),
        default="all",
    )
    parser.add_argument(
        "--experiment",
        choices=("all", "distilbert", "frozen_embeddings"),
        default="all",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()

    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    project_root = config_path.parent.parent
    run_multidomain_transformer_experiments(
        config=config,
        project_root=project_root,
        domain=args.domain,
        experiment=args.experiment,
    )


if __name__ == "__main__":
    main()
