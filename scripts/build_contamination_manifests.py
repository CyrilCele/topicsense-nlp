"""Build train-test contamination sensitivity manifests."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from topicsense.data.contamination import build_contamination_manifests

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_project_path(value: str | Path) -> Path:
    """Resolve a configured or command-line path relative to the project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_configuration(config_path: Path) -> dict[str, Any]:
    """Load the dataset configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        configuration = yaml.safe_load(file)

    if not isinstance(configuration, dict):
        raise ValueError("The configuration must contain a YAML mapping.")

    if "dataset" not in configuration or "splitting" not in configuration:
        raise ValueError("Configuration must contain dataset and splitting sections.")

    return configuration


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Build reproducible sensitivity manifests from the "
            "20 Newsgroups duplicate-body audit."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data.yaml",
        help="Path to the dataset YAML configuration.",
    )
    parser.add_argument("--raw-path", type=Path)
    parser.add_argument("--body-audit-path", type=Path)
    parser.add_argument("--leakage-report-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    """Build manifests and print a concise summary."""
    args = parse_args()
    configuration = load_configuration(resolve_project_path(args.config))

    dataset_config = configuration["dataset"]
    splitting_config = configuration["splitting"]

    contamination_manifest = resolve_project_path(
        splitting_config["contamination_manifest"]
    )

    raw_path = resolve_project_path(
        args.raw_path or dataset_config["output_file"]
    )
    body_audit_path = resolve_project_path(
        args.body_audit_path or splitting_config["body_audit_report"]
    )
    leakage_report_path = resolve_project_path(
        args.leakage_report_path or splitting_config["near_duplicate_report"]
    )
    output_dir = resolve_project_path(
        args.output_dir or contamination_manifest.parent
    )

    manifest = build_contamination_manifests(
        raw_path=raw_path,
        body_audit_path=body_audit_path,
        leakage_report_path=leakage_report_path,
        output_dir=output_dir,
    )

    print("Contamination manifests generated successfully.")
    print(f"Output directory: {output_dir}")
    print("Summary:")

    for key, value in manifest["summary"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
