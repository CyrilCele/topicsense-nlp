"""Acquire and preserve independent, labelled multi-domain text datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi


def sha256_text(text: str) -> str:
    """Return the SHA-256 digest of a UTF-8 text value."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source_dataset(repository: str) -> DatasetDict:
    """Load a Hugging Face dataset and require named splits."""
    if repository == "cardiffnlp/tweet_topic_single":
        base_url = (
            "https://huggingface.co/datasets/cardiffnlp/"
            "tweet_topic_single/raw/main/dataset/split_temporal"
        )
        temporal_splits = (
            "train_2020",
            "validation_2020",
            "test_2021",
        )
        data_files = {
            split: f"{base_url}/{split}.single.json" for split in temporal_splits
        }
        loaded = load_dataset("json", data_files=data_files)
    else:
        loaded = load_dataset(repository)

    if isinstance(loaded, Dataset):
        raise TypeError(f"{repository} returned a single Dataset, not named splits.")

    if not isinstance(loaded, DatasetDict):
        raise TypeError(f"Unsupported dataset object for {repository}.")

    return loaded


def label_to_string(dataset: Dataset, field: str, value: Any) -> str:
    """Decode ClassLabel values while preserving ordinary string labels."""
    feature = dataset.features.get(field)

    if hasattr(feature, "int2str") and isinstance(value, int):
        return str(feature.int2str(value))

    if value is None:
        raise ValueError(f"Null label found in field {field!r}.")

    return str(value)


def resolve_text(record: dict[str, Any], field: str) -> str:
    """Read a non-empty source text field."""
    value = record.get(field)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty text in source field {field!r}.")

    return value


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write canonical records as UTF-8 JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    temporary.replace(path)


def prepare_records(
    dataset: Dataset,
    *,
    dataset_name: str,
    domain: str,
    split_name: str,
    text_field: str,
    label_field: str,
    id_field: str | None,
) -> list[dict[str, Any]]:
    """Convert a source split into the canonical TopicSense record schema."""
    records: list[dict[str, Any]] = []

    for source in dataset:
        text = resolve_text(source, text_field)
        label = label_to_string(dataset, label_field, source.get(label_field))

        content_hash = sha256_text(text)

        source_id_value = source.get(id_field) if id_field else None
        source_id = (
            str(source_id_value) if source_id_value is not None else content_hash
        )

        records.append(
            {
                "record_id": f"{dataset_name}:{split_name}:{source_id}",
                "source_record_id": source_id,
                "dataset": dataset_name,
                "domain": domain,
                "source_split": split_name,
                "text": text,
                "label": label,
                "content_sha256": content_hash,
            }
        )

    if not records:
        raise ValueError(f"{dataset_name}/{split_name} contains no records.")

    return records


def validate_splits(
    splits: dict[str, list[dict[str, Any]]],
    *,
    dataset_name: str,
) -> None:
    """Reject source-ID and exact-content overlap between partitions."""
    seen_ids: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}

    for split_name, records in splits.items():
        for record in records:
            source_id = record["source_record_id"]
            content_hash = record["content_sha256"]

            previous_id_split = seen_ids.get(source_id)
            if previous_id_split is not None and previous_id_split != split_name:
                raise ValueError(
                    f"{dataset_name}: source ID {source_id!r} occurs in "
                    f"both {previous_id_split!r} and {split_name!r}."
                )

            previous_hash_split = seen_hashes.get(content_hash)
            if previous_hash_split is not None and previous_hash_split != split_name:
                raise ValueError(
                    f"{dataset_name}: exact text duplicate occurs in "
                    f"both {previous_hash_split!r} and {split_name!r}."
                )

            seen_ids.setdefault(source_id, split_name)
            seen_hashes.setdefault(content_hash, split_name)


def dataset_revision(repository: str) -> str | None:
    """Retrieve the current Hub commit SHA for provenance."""
    try:
        return HfApi().dataset_info(repository).sha
    except Exception as error:
        print(f"WARNING: Could not resolve Hub revision for {repository}: {error}")
        return None


def acquire_dataset(
    *,
    name: str,
    specification: dict[str, Any],
    output_root: Path,
    random_seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    """Acquire one dataset, preserve its partitions and write provenance."""
    repository = str(specification["repository"])
    output_dir = output_root / name
    manifest_path = output_dir / "manifest.json"

    expected_files = [
        output_dir / f"{split}.jsonl" for split in ("train", "validation", "test")
    ]

    if (
        not overwrite
        and manifest_path.exists()
        and all(path.is_file() for path in expected_files)
    ):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        for split_path in expected_files:
            if (
                sha256_file(split_path)
                != manifest["partitions"][split_path.stem]["sha256"]
            ):
                raise ValueError(
                    f"{name}: existing file checksum mismatch: {split_path}"
                )

        print(f"  Existing verified acquisition found; skipping {name}.")
        return manifest

    if not overwrite and (
        manifest_path.exists() or any(path.exists() for path in expected_files)
    ):
        raise FileExistsError(
            f"Incomplete acquisition found for {name} at {output_dir}. "
            "Inspect it before using --overwrite."
        )

    source = load_source_dataset(repository)
    source_splits = dict(specification["source_splits"])

    if "train" not in source_splits or "test" not in source_splits:
        raise ValueError(f"{name} must define both training and test source splits.")

    for source_name in source_splits.values():
        if source_name not in source:
            raise KeyError(
                f"{repository} has no split {source_name!r}; "
                f"available splits: {list(source)}"
            )

    if "validation" not in source_splits:
        train_source_name = source_splits["train"]
        train_dataset = source[train_source_name]
        fraction = float(specification["validation_fraction"])
        stratify_field = specification.get("stratify_field")

        if not 0.0 < fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1.")

        split_options: dict[str, Any] = {
            "test_size": fraction,
            "seed": random_seed,
        }

        if stratify_field:
            split_options["stratify_by_column"] = stratify_field

        divided = train_dataset.train_test_split(**split_options)
        selected_sources = {
            "train": divided["train"],
            "validation": divided["test"],
            "test": source[source_splits["test"]],
        }
    else:
        selected_sources = {
            canonical: source[source_name]
            for canonical, source_name in source_splits.items()
        }

    id_field = specification.get("id_field")
    splits: dict[str, list[dict[str, Any]]] = {}

    for split_name, dataset in selected_sources.items():
        splits[split_name] = prepare_records(
            dataset,
            dataset_name=name,
            domain=str(specification["domain"]),
            split_name=split_name,
            text_field=str(specification["text_field"]),
            label_field=str(specification["label_field"]),
            id_field=str(id_field) if id_field else None,
        )

    validate_splits(splits, dataset_name=name)

    output_dir.mkdir(parents=True, exist_ok=True)
    split_metadata: dict[str, Any] = {}

    for split_name, records in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        write_jsonl(path, records)

        split_metadata[split_name] = {
            "document_count": len(records),
            "class_distribution": dict(
                sorted(Counter(row["label"] for row in records).items())
            ),
            "file": path.name,
            "sha256": sha256_file(path),
        }

    manifest = {
        "dataset": name,
        "domain": specification["domain"],
        "repository": repository,
        "hub_revision": dataset_revision(repository),
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "random_seed": random_seed,
        "split_policy": specification.get(
            "split_policy",
            "stratified_train_validation_split_with_official_test",
        ),
        "source_splits": source_splits,
        "text_field": specification["text_field"],
        "label_field": specification["label_field"],
        "id_field": id_field,
        "license_status": specification["license_status"],
        "preprocessing_applied": [],
        "partitions": split_metadata,
        "total_documents": sum(
            item["document_count"] for item in split_metadata.values()
        ),
        "number_of_classes": len(
            {record["label"] for records in splits.values() for record in records}
        ),
        "cross_split_source_id_overlap": 0,
        "cross_split_exact_text_overlap": 0,
    }

    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Acquire Task 3 multi-domain text datasets."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/multidomain.yaml"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing multi-domain acquisition outputs.",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    random_seed = int(config["project"]["random_seed"])
    output_root = Path(config["output"]["root"])

    summaries = []

    for name, specification in config["datasets"].items():
        print(f"\nAcquiring {name}: {specification['repository']}")
        manifest = acquire_dataset(
            name=name,
            specification=specification,
            output_root=output_root,
            random_seed=random_seed,
            overwrite=args.overwrite,
        )
        summaries.append(manifest)

        print(
            f"  Documents: {manifest['total_documents']:,} | "
            f"Classes: {manifest['number_of_classes']}"
        )
        for split, details in manifest["partitions"].items():
            print(
                f"  {split:>10}: {details['document_count']:>7,} | "
                f"{len(details['class_distribution'])} classes"
            )

    print("\nMulti-domain acquisition completed.")
    print(f"Manifests: {len(summaries)}")
    print(f"Output: {output_root}")


if __name__ == "__main__":
    main()
