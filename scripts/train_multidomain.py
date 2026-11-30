"""Progressive supervised classification and independent test evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

WORD_PATTERN = re.compile(r"\b[\w]+(?:['’][\w]+)?\b", flags=re.UNICODE)


@lru_cache(maxsize=1)
def get_stemmer() -> SnowballStemmer:
    return SnowballStemmer("english")


def normalize_document(text: str) -> str:
    """Normalize Unicode and whitespace without discarding document content."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def tokenize_and_stem(text: str) -> list[str]:
    """Remove English stop words and apply Snowball stemming."""
    normalized = normalize_document(text).casefold()
    tokens = WORD_PATTERN.findall(normalized)

    return [
        get_stemmer().stem(token) for token in tokens if token not in ENGLISH_STOP_WORDS
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []

    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from error

            if not isinstance(record.get("text"), str):
                raise ValueError(f"Missing text in {path}, line {line_number}")

            if not isinstance(record.get("label"), str):
                raise ValueError(f"Missing label in {path}, line {line_number}")

            records.append(record)

    if not records:
        raise ValueError(f"No records found in {path}")

    return records


def load_domain(
    data_root: Path,
    name: str,
) -> dict[str, list[dict[str, Any]]]:
    """Load and checksum-verify all three acquired partitions."""
    domain_dir = data_root / name
    manifest_path = domain_dir / "manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = {}

    for split in ("train", "validation", "test"):
        metadata = manifest["partitions"][split]
        path = domain_dir / metadata["file"]

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != metadata["sha256"]:
            raise ValueError(f"{name}/{split}: checksum verification failed")

        records = read_jsonl(path)

        if len(records) != metadata["document_count"]:
            raise ValueError(f"{name}/{split}: document count mismatch")

        splits[split] = records

    return splits


def validate_partitions(
    splits: dict[str, list[dict[str, Any]]],
    dataset_name: str,
) -> None:
    """Reject record and exact-content leakage across partitions."""
    seen_ids: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}

    for split_name, records in splits.items():
        for record in records:
            source_id = record["source_record_id"]
            content_hash = record["content_sha256"]

            if source_id in seen_ids and seen_ids[source_id] != split_name:
                raise ValueError(f"{dataset_name}: source ID leakage across partitions")

            if content_hash in seen_hashes and seen_hashes[content_hash] != split_name:
                raise ValueError(
                    f"{dataset_name}: exact-content leakage across partitions"
                )

            seen_ids.setdefault(source_id, split_name)
            seen_hashes.setdefault(content_hash, split_name)


def progressive_indices(
    labels: list[str],
    fractions: list[float],
    seed: int,
) -> dict[float, np.ndarray]:
    """Create deterministic nested stratified training subsets."""
    grouped: dict[str, list[int]] = defaultdict(list)

    for index, label in enumerate(labels):
        grouped[label].append(index)

    rng = np.random.default_rng(seed)
    shuffled: dict[str, np.ndarray] = {}

    for label in sorted(grouped):
        indices = np.asarray(grouped[label], dtype=int)
        rng.shuffle(indices)
        shuffled[label] = indices

    result = {}

    for fraction in fractions:
        selected = []

        for label in sorted(shuffled):
            indices = shuffled[label]
            count = min(
                len(indices),
                max(1, int(np.floor(len(indices) * fraction))),
            )
            selected.extend(indices[:count].tolist())

        result[fraction] = np.asarray(sorted(selected), dtype=int)

    return result


def build_model(
    model_name: str,
    model_config: dict[str, Any],
    vectorizer_config: dict[str, Any],
    random_state: int = 42,
) -> Pipeline:
    """Build a text classification pipeline with optional class balancing."""
    balanced = model_name.endswith("_balanced")
    base_model_name = model_name.removesuffix("_balanced") if balanced else model_name

    vectorizer = TfidfVectorizer(
        preprocessor=normalize_document,
        tokenizer=tokenize_and_stem,
        token_pattern=None,
        lowercase=False,
        ngram_range=tuple(vectorizer_config["ngram_range"]),
        min_df=int(vectorizer_config["min_df"]),
        max_df=float(vectorizer_config["max_df"]),
        sublinear_tf=bool(vectorizer_config["sublinear_tf"]),
    )

    if base_model_name == "multinomial_nb":
        if balanced:
            raise ValueError("MultinomialNB does not support class_weight='balanced'.")
        estimator = MultinomialNB(alpha=float(model_config["alpha"]))

    elif base_model_name == "logistic_regression":
        estimator = LogisticRegression(
            C=float(model_config["C"]),
            max_iter=int(model_config["max_iter"]),
            random_state=random_state,
            class_weight="balanced" if balanced else None,
        )

    elif base_model_name == "linear_svc":
        estimator = LinearSVC(
            C=float(model_config["C"]),
            random_state=random_state,
            class_weight="balanced" if balanced else None,
        )

    else:
        raise ValueError(f"Unsupported classifier: {model_name}")

    return Pipeline(
        [
            ("tfidf", vectorizer),
            ("classifier", estimator),
        ]
    )


def calculate_metrics(
    actual: list[str],
    predicted: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(
            precision_score(actual, predicted, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(actual, predicted, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(actual, predicted, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(actual, predicted, average="weighted", zero_division=0)
        ),
    }


def write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(content, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_domain(
    name: str,
    splits: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    """Run progressive validation experiments and one final test evaluation."""
    validate_partitions(splits, name)

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    train_texts = [record["text"] for record in train]
    train_labels = [record["label"] for record in train]

    validation_texts = [record["text"] for record in validation]
    validation_labels = [record["label"] for record in validation]

    test_texts = [record["text"] for record in test]
    test_labels = [record["label"] for record in test]

    seed = int(config["project"]["random_seed"])
    training_config = config["training"]
    fractions = [float(value) for value in training_config["fractions"]]

    subsets = progressive_indices(train_labels, fractions, seed)

    model_configs = training_config["models"]
    vectorizer_config = training_config["vectorizer"]

    domain_output = output_root / name
    domain_output.mkdir(parents=True, exist_ok=True)

    progressive_results = []
    candidates = []

    print(f"\n{'=' * 72}")
    print(f"DOMAIN: {name}")
    print(f"Training: {len(train):,}")
    print(f"Validation: {len(validation):,}")
    print(f"Test: {len(test):,}")
    print(f"{'=' * 72}")

    for fraction in fractions:
        indices = subsets[fraction]

        subset_texts = [train_texts[index] for index in indices]
        subset_labels = [train_labels[index] for index in indices]

        print(f"\nTraining fraction: {fraction:.0%} ({len(indices):,} documents)")

        for model_name, model_config in model_configs.items():
            model = build_model(
                model_name,
                model_config,
                vectorizer_config,
                random_state=seed,
            )

            model.fit(subset_texts, subset_labels)
            predictions = model.predict(validation_texts)

            metrics = calculate_metrics(validation_labels, predictions)

            result = {
                "dataset": name,
                "training_fraction": fraction,
                "training_documents": len(indices),
                "classifier": model_name,
                **metrics,
            }

            progressive_results.append(result)
            candidates.append(
                {
                    "validation_macro_f1": metrics["macro_f1"],
                    "validation_accuracy": metrics["accuracy"],
                    "training_fraction": fraction,
                    "training_documents": len(indices),
                    "classifier": model_name,
                    "model_config": model_config,
                }
            )

            print(
                f"  {model_name:<22} "
                f"accuracy={metrics['accuracy']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f}"
            )

    progressive_path = domain_output / "progressive_metrics.csv"

    with progressive_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(progressive_results[0]),
        )
        writer.writeheader()
        writer.writerows(progressive_results)

    # Select the final model using validation results only.
    selected = max(
        candidates,
        key=lambda candidate: (
            candidate["validation_macro_f1"],
            candidate["validation_accuracy"],
            candidate["training_fraction"],
        ),
    )

    print("\nSelected configuration:")
    print(
        f"  Classifier: {selected['classifier']}\n"
        f"  Training fraction: {selected['training_fraction']:.0%}\n"
        f"  Validation macro F1: {selected['validation_macro_f1']:.4f}"
    )

    # Refit the selected classifier using all development data.
    development_records = train + validation
    development_texts = [record["text"] for record in development_records]
    development_labels = [record["label"] for record in development_records]

    final_model = build_model(
        selected["classifier"],
        selected["model_config"],
        vectorizer_config,
        random_state=seed,
    )

    final_model.fit(development_texts, development_labels)

    # Save the final fitted model independently for each domain.
    model_dir = Path("models/multidomain") / name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump(final_model, model_path)

    # The independent test set is evaluated only after model selection.
    test_predictions = final_model.predict(test_texts)

    test_metrics = calculate_metrics(test_labels, test_predictions)

    class_labels = sorted(set(development_labels) | set(test_labels))

    report = classification_report(
        test_labels,
        test_predictions,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        test_labels,
        test_predictions,
        labels=class_labels,
    )

    confusion_path = domain_output / "confusion_matrix.csv"

    with confusion_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual/predicted", *class_labels])

        for label, row in zip(class_labels, matrix, strict=True):
            writer.writerow([label, *row.tolist()])

    write_json(
        domain_output / "classification_report.json",
        report,
    )

    prediction_path = domain_output / "test_predictions.jsonl"

    with prediction_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as stream:
        for record, predicted in zip(
            test,
            test_predictions,
            strict=True,
        ):
            stream.write(
                json.dumps(
                    {
                        "record_id": record["record_id"],
                        "actual_label": record["label"],
                        "predicted_label": str(predicted),
                        "correct": record["label"] == predicted,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    final_result = {
        "dataset": name,
        "classifier": selected["classifier"],
        "selected_training_fraction": selected["training_fraction"],
        "selected_training_documents": selected["training_documents"],
        "development_documents": len(development_records),
        "test_documents": len(test),
        "number_of_classes": len(class_labels),
        "class_labels": class_labels,
        "validation_macro_f1": selected["validation_macro_f1"],
        "validation_accuracy": selected["validation_accuracy"],
        "test_metrics": test_metrics,
        "selection_policy": (
            "Highest validation macro F1; accuracy and training fraction break ties."
        ),
        "model_artifact": str(model_path),
        "test_evaluated_once_after_model_selection": True,
    }

    write_json(
        domain_output / "final_test_metrics.json",
        final_result,
    )

    print("\nIndependent test results:")
    for metric, value in test_metrics.items():
        print(f"  {metric:<18} {value:.4f}")

    print(f"\nSaved results: {domain_output}")

    return final_result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Progressive multi-domain supervised text classification."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/multidomain_training.yaml"),
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    data_root = Path(config["data"]["root"])
    output_root = Path(config["output"]["root"])
    output_root.mkdir(parents=True, exist_ok=True)

    results = []

    for name in config["data"]["datasets"]:
        splits = load_domain(data_root, name)

        result = run_domain(
            name=name,
            splits=splits,
            config=config,
            output_root=output_root,
        )

        results.append(result)

    summary_path = output_root / "multidomain_test_summary.csv"

    with summary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        fields = [
            "dataset",
            "classifier",
            "selected_training_fraction",
            "development_documents",
            "test_documents",
            "number_of_classes",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
        ]

        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        for result in results:
            writer.writerow(
                {
                    "dataset": result["dataset"],
                    "classifier": result["classifier"],
                    "selected_training_fraction": result["selected_training_fraction"],
                    "development_documents": result["development_documents"],
                    "test_documents": result["test_documents"],
                    "number_of_classes": result["number_of_classes"],
                    **result["test_metrics"],
                }
            )

    write_json(
        output_root / "multidomain_test_summary.json",
        results,
    )

    print("\n" + "=" * 72)
    print("MULTI-DOMAIN EXPERIMENTS COMPLETED")
    print("=" * 72)
    print(f"Domains evaluated: {len(results)}")
    print(f"Test summary: {summary_path}")


if __name__ == "__main__":
    main()
