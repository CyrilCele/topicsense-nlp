"""Progressive multi-domain TextCNN and BiLSTM experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from topicsense.evaluation.metrics import calculate_classification_metrics
from topicsense.models.neural import BiLSTM, TextCNN
from topicsense.preprocessing.text import preprocess_text
from topicsense.training.neural import (
    PADDING_INDEX,
    build_vocabulary,
    encode_documents,
)

DOMAINS = ("news", "academic", "social_media")
ARCHITECTURES = ("textcnn", "bilstm")
DEFAULT_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)


def _read_domain_partition(
    data_root: Path,
    domain: str,
    split_name: str,
) -> list[dict[str, Any]]:
    """Read one partition without accessing any other partition."""
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")
    if split_name not in ("train", "validation", "test"):
        raise ValueError(f"Unsupported partition: {split_name}")

    path = data_root / domain / f"{split_name}.jsonl"
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(f"Invalid record in {path}, line {line_number}")

            for field in ("record_id", "text", "label", "source_split"):
                if not isinstance(record.get(field), str) or not record[field]:
                    raise ValueError(
                        f"Missing or invalid {field} in {path}, "
                        f"line {line_number}"
                    )

            if record["source_split"] != split_name:
                raise ValueError(
                    f"Unexpected source_split in {path}, line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(f"Empty {split_name} partition for {domain}")

    return records


def read_domain_development_splits(
    data_root: Path,
    domain: str,
) -> dict[str, list[dict[str, Any]]]:
    """Read only training and validation; never access the test partition."""
    splits = {
        "train": _read_domain_partition(data_root, domain, "train"),
        "validation": _read_domain_partition(data_root, domain, "validation"),
    }
    validate_domain_splits(splits, domain)
    return splits


def read_domain_test_split(
    data_root: Path,
    domain: str,
    development_splits: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Load test data only after development selection and final refitting."""
    test_records = _read_domain_partition(data_root, domain, "test")
    validate_domain_splits(
        {**development_splits, "test": test_records},
        domain,
    )

    development_labels = {
        record["label"]
        for records in development_splits.values()
        for record in records
    }
    test_labels = {record["label"] for record in test_records}
    unknown = test_labels - development_labels

    if unknown:
        raise ValueError(f"Unknown labels in {domain}/test: {unknown}")

    return test_records


def read_domain_splits(
    data_root: Path,
    domain: str,
) -> dict[str, list[dict[str, Any]]]:
    """Read and validate all three partitions (for audits and tests)."""
    splits = {
        split_name: _read_domain_partition(data_root, domain, split_name)
        for split_name in ("train", "validation", "test")
    }
    validate_domain_splits(splits, domain)
    return splits


def validate_domain_splits(
    splits: dict[str, list[dict[str, Any]]],
    domain: str,
) -> None:
    """Reject duplicate IDs and exact-text leakage across supplied partitions."""
    for required in ("train", "validation"):
        if required not in splits:
            raise ValueError(f"Missing {required} partition for {domain}")

    ids: dict[str, str] = {}
    texts: dict[str, str] = {}

    for split_name in ("train", "validation", "test"):
        if split_name not in splits:
            continue

        for record in splits[split_name]:
            record_id = record["record_id"]
            text_digest = hashlib.sha256(
                record["text"].encode("utf-8")
            ).hexdigest()

            if record_id in ids:
                if ids[record_id] == split_name:
                    raise ValueError(
                        f"Duplicate record ID within {domain}/{split_name}: "
                        f"{record_id}"
                    )

                raise ValueError(
                    f"Record ID overlap in {domain}: {record_id} "
                    f"({ids[record_id]} and {split_name})"
                )

            if (
                text_digest in texts
                and texts[text_digest] != split_name
            ):
                raise ValueError(
                    f"Exact-text overlap in {domain}: "
                    f"{texts[text_digest]} and {split_name}"
                )

            ids[record_id] = split_name
            texts[text_digest] = split_name

    train_labels = {record["label"] for record in splits["train"]}
    validation_labels = {record["label"] for record in splits["validation"]}

    if train_labels != validation_labels:
        raise ValueError(
            f"Training and validation classes differ for {domain}: "
            f"{train_labels ^ validation_labels}"
        )


def progressive_indices(
    labels: list[str],
    fractions: tuple[float, ...] | list[float],
    seed: int,
) -> dict[float, list[int]]:
    """Create deterministic, nested, approximately stratified subsets."""
    if not labels:
        raise ValueError("Cannot sample an empty training partition.")

    requested = sorted(set(float(value) for value in fractions))

    if not requested or requested[0] <= 0 or requested[-1] > 1:
        raise ValueError("Fractions must be in the interval (0, 1].")

    by_class: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[label].append(index)

    rng = random.Random(seed)
    class_orders: dict[str, list[int]] = {}

    for label in sorted(by_class):
        indices = by_class[label].copy()
        rng.shuffle(indices)
        class_orders[label] = indices

    results: dict[float, list[int]] = {}
    previous_size = 0

    for fraction in requested:
        selected: list[int] = []

        for label in sorted(class_orders):
            class_indices = class_orders[label]
            count = max(1, int(np.ceil(len(class_indices) * fraction)))
            selected.extend(class_indices[:count])

        selected = sorted(set(selected))

        if len(selected) < previous_size:
            raise RuntimeError("Progressive subsets are not nested.")

        results[fraction] = selected
        previous_size = len(selected)

    return results


def _prepare_texts(
    records: list[dict[str, Any]],
    preprocessing: dict[str, Any],
) -> list[str]:
    return [
        preprocess_text(
            record["text"],
            representation=preprocessing.get("representation", "full_message"),
            lowercase=bool(preprocessing.get("lowercase", False)),
            remove_stopwords=bool(preprocessing.get("remove_stopwords", True)),
            stemming=bool(preprocessing.get("stemming", True)),
        )
        for record in records
    ]


def _build_model(
    architecture: str,
    vocabulary_size: int,
    number_of_classes: int,
    config: dict[str, Any],
) -> nn.Module:
    if architecture == "textcnn":
        return TextCNN(
            vocabulary_size=vocabulary_size,
            num_classes=number_of_classes,
            embedding_dim=int(config["embedding_dim"]),
            num_filters=int(config["num_filters"]),
            kernel_sizes=tuple(int(value) for value in config["kernel_sizes"]),
            dropout=float(config["dropout"]),
            padding_index=PADDING_INDEX,
        )

    if architecture == "bilstm":
        return BiLSTM(
            vocabulary_size=vocabulary_size,
            num_classes=number_of_classes,
            embedding_dim=int(config["embedding_dim"]),
            hidden_size=int(config["hidden_size"]),
            num_layers=int(config["num_layers"]),
            dropout=float(config["dropout"]),
            padding_index=PADDING_INDEX,
        )

    raise ValueError(f"Unsupported architecture: {architecture}")


def _make_loader(
    texts: list[str],
    labels: list[int],
    vocabulary: dict[str, int],
    sequence_length: int,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    encoded = encode_documents(
        texts,
        vocabulary,
        max_sequence_length=sequence_length,
    )
    label_tensor = torch.tensor(labels, dtype=torch.long)
    dataset = TensorDataset(encoded, label_tensor)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
    )


def _predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], float]:
    model.eval()
    predictions: list[int] = []
    started = time.perf_counter()

    with torch.inference_mode():
        for input_ids, _ in loader:
            logits = model(input_ids.to(device))
            predictions.extend(torch.argmax(logits, dim=1).cpu().tolist())

    return predictions, time.perf_counter() - started


def _fit(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader | None,
    validation_labels: list[str] | None,
    class_labels: list[str],
    config: dict[str, Any],
    device: torch.device,
    *,
    fixed_epochs: int | None = None,
) -> tuple[nn.Module, int, list[dict[str, float | int]]]:
    """Fit a model, selecting its epoch using validation macro-F1."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()

    maximum_epochs = (
        int(fixed_epochs) if fixed_epochs is not None else int(config["epochs"])
    )
    patience = int(config["patience"])
    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, maximum_epochs + 1):
        model.train()
        total_loss = 0.0
        documents_seen = 0

        for input_ids, batch_labels in train_loader:
            input_ids = input_ids.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(input_ids), batch_labels)
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float(config["max_grad_norm"]),
            )
            optimizer.step()

            count = batch_labels.size(0)
            total_loss += loss.item() * count
            documents_seen += count

        if fixed_epochs is not None:
            # Final refitting uses train + validation data. Do not evaluate
            # against validation again or select final weights using it.
            history.append(
                {
                    "epoch": epoch,
                    "training_loss": total_loss / max(documents_seen, 1),
                }
            )
            continue

        if validation_loader is None or validation_labels is None:
            raise ValueError("Validation data is required for progressive fitting.")

        predictions, _ = _predict(model, validation_loader, device)
        metrics = calculate_classification_metrics(
            validation_labels,
            [class_labels[index] for index in predictions],
            class_labels=class_labels,
        )

        history.append(
            {
                "epoch": epoch,
                "training_loss": total_loss / max(documents_seen, 1),
                "validation_macro_f1": metrics["macro_f1"],
                "validation_accuracy": metrics["accuracy"],
            }
        )

        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1

        if fixed_epochs is None and stale_epochs >= patience:
            break

    if fixed_epochs is not None:
        # Keep the weights from the final prescribed training epoch.
        return model, maximum_epochs, history

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)
    return model, best_epoch, history


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_domain_neural_experiments(
    domain: str,
    config: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Run progressive TextCNN/BiLSTM experiments and final test evaluation."""
    data_root = project_root / config["data"]["root"]

    # Only development partitions are accessible during model selection.
    splits = read_domain_development_splits(data_root, domain)
    train_records = splits["train"]
    validation_records = splits["validation"]

    preprocessing = config.get("preprocessing", {})
    train_texts = _prepare_texts(train_records, preprocessing)
    validation_texts = _prepare_texts(validation_records, preprocessing)

    class_labels = sorted({record["label"] for record in train_records})
    label_to_id = {label: index for index, label in enumerate(class_labels)}

    for split_name, records in splits.items():
        unknown = {record["label"] for record in records} - set(class_labels)
        if unknown:
            raise ValueError(f"Unknown labels in {domain}/{split_name}: {unknown}")

    train_labels = [record["label"] for record in train_records]
    validation_labels = [record["label"] for record in validation_records]
    validation_ids = [label_to_id[label] for label in validation_labels]

    seed = int(config["project"]["random_seed"])
    fractions = tuple(float(value) for value in config["training"]["fractions"])
    subsets = progressive_indices(train_labels, fractions, seed)

    training_config = config["training"]
    vocabulary_config = config["vocabulary"]
    device = torch.device("cpu")
    torch.set_num_threads(int(training_config.get("num_threads", 1)))

    output_dir = project_root / "results/multidomain" / domain / "neural"
    artifact_dir = project_root / "models/multidomain" / domain / "neural"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    progressive_results: list[dict[str, Any]] = []
    final_results: list[dict[str, Any]] = []
    final_models: list[dict[str, Any]] = []

    for architecture in ARCHITECTURES:
        model_config = config["models"][architecture]
        candidates: list[dict[str, Any]] = []

        for fraction in fractions:
            indices = subsets[fraction]
            subset_texts = [train_texts[index] for index in indices]
            subset_labels = [label_to_id[train_labels[index]] for index in indices]

            vocabulary = build_vocabulary(
                subset_texts,
                max_size=int(vocabulary_config["max_size"]),
                min_frequency=int(vocabulary_config["min_frequency"]),
            )

            sequence_length = int(training_config["max_sequence_length"])
            batch_size = int(training_config["batch_size"])

            train_loader = _make_loader(
                subset_texts,
                subset_labels,
                vocabulary,
                sequence_length,
                batch_size,
                shuffle=True,
                seed=seed,
            )
            validation_loader = _make_loader(
                validation_texts,
                validation_ids,
                vocabulary,
                sequence_length,
                batch_size,
                shuffle=False,
                seed=seed,
            )

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

            model = _build_model(
                architecture,
                len(vocabulary),
                len(class_labels),
                model_config,
            )

            started = time.perf_counter()
            model, best_epoch, history = _fit(
                model,
                train_loader,
                validation_loader,
                validation_labels,
                class_labels,
                training_config,
                device,
            )
            fit_seconds = time.perf_counter() - started

            predictions, prediction_seconds = _predict(
                model,
                validation_loader,
                device,
            )
            predicted_labels = [class_labels[index] for index in predictions]
            metrics = calculate_classification_metrics(
                validation_labels,
                predicted_labels,
                class_labels=class_labels,
            )

            row = {
                "domain": domain,
                "architecture": architecture,
                "training_fraction": fraction,
                "training_documents": len(indices),
                "validation_documents": len(validation_records),
                "vocabulary_size": len(vocabulary),
                "best_epoch": best_epoch,
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "fit_seconds": fit_seconds,
                "prediction_seconds": prediction_seconds,
            }
            progressive_results.append(row)

            # Preserve completed experiments if a later run is interrupted.
            progressive_path = output_dir / "progressive_metrics.csv"
            with progressive_path.open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=list(progressive_results[0]),
                )
                writer.writeheader()
                writer.writerows(progressive_results)

            _write_json(
                output_dir / "experiment_progress.json",
                {
                    "domain": domain,
                    "status": "in_progress",
                    "completed_progressive_runs": len(progressive_results),
                    "expected_progressive_runs": (
                        len(ARCHITECTURES) * len(fractions)
                    ),
                    "progressive_experiments": progressive_results,
                },
            )

            candidates.append(
                {
                    "fraction": fraction,
                    "best_epoch": best_epoch,
                    "validation_macro_f1": metrics["macro_f1"],
                    "validation_accuracy": metrics["accuracy"],
                    "history": history,
                }
            )

            print(
                f"{domain} | {architecture} | {fraction:.0%} | "
                f"validation macro-F1={metrics['macro_f1']:.4f}"
            )

        selected = max(
            candidates,
            key=lambda item: (
                item["validation_macro_f1"],
                item["validation_accuracy"],
                item["fraction"],
            ),
        )

        # Rebuild vocabulary using all development text, not the test set.
        development_records = train_records + validation_records
        development_texts = train_texts + validation_texts
        development_labels = train_labels + validation_labels
        development_ids = [label_to_id[label] for label in development_labels]

        vocabulary = build_vocabulary(
            development_texts,
            max_size=int(vocabulary_config["max_size"]),
            min_frequency=int(vocabulary_config["min_frequency"]),
        )

        sequence_length = int(training_config["max_sequence_length"])
        batch_size = int(training_config["batch_size"])

        development_loader = _make_loader(
            development_texts,
            development_ids,
            vocabulary,
            sequence_length,
            batch_size,
            shuffle=True,
            seed=seed,
        )

        # The selected epoch count is fixed from validation-based selection.
        # No test labels or predictions are used in this final fit.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        final_model = _build_model(
            architecture,
            len(vocabulary),
            len(class_labels),
            model_config,
        )

        final_model, _, _ = _fit(
            final_model,
            development_loader,
            None,
            None,
            class_labels,
            training_config,
            device,
            fixed_epochs=int(selected["best_epoch"]),
        )

        # Save the final model before any test data is loaded.
        prefix = architecture
        artifact_path = artifact_dir / f"{prefix}.pt"

        torch.save(
            {
                "model_state_dict": final_model.state_dict(),
                "vocabulary": vocabulary,
                "class_labels": class_labels,
                "architecture": architecture,
                "model_config": model_config,
                "max_sequence_length": sequence_length,
                "preprocessing": preprocessing,
                "random_seed": seed,
                "selected_training_fraction": selected["fraction"],
                "selected_epoch": selected["best_epoch"],
            },
            artifact_path,
        )

        final_models.append(
            {
                "architecture": architecture,
                "model": final_model,
                "vocabulary": vocabulary,
                "model_config": model_config,
                "selected": selected,
                "artifact_path": artifact_path,
                "development_documents": len(development_records),
            }
        )

    # Both architectures have now completed validation-based selection and
    # final refitting. Only now may the held-out test partition be accessed.
    _write_json(
        output_dir / "experiment_progress.json",
        {
            "domain": domain,
            "status": "final_models_fitted_test_evaluation_pending",
            "completed_progressive_runs": len(progressive_results),
            "completed_final_refits": len(final_models),
            "progressive_experiments": progressive_results,
        },
    )

    test_records = read_domain_test_split(data_root, domain, splits)
    test_texts = _prepare_texts(test_records, preprocessing)
    test_labels = [record["label"] for record in test_records]
    test_ids = [label_to_id[label] for label in test_labels]

    # Evaluate each final model once against the same untouched test partition.
    for final_model_info in final_models:
        architecture = final_model_info["architecture"]
        final_model = final_model_info["model"]
        vocabulary = final_model_info["vocabulary"]
        selected = final_model_info["selected"]
        artifact_path = final_model_info["artifact_path"]

        test_loader = _make_loader(
            test_texts,
            test_ids,
            vocabulary,
            sequence_length,
            batch_size,
            shuffle=False,
            seed=seed,
        )
        test_predictions, test_prediction_seconds = _predict(
            final_model,
            test_loader,
            device,
        )
        predicted_test_labels = [
            class_labels[index] for index in test_predictions
        ]

        test_metrics = calculate_classification_metrics(
            test_labels,
            predicted_test_labels,
            class_labels=class_labels,
        )

        prefix = architecture
        report = classification_report(
            test_labels,
            predicted_test_labels,
            labels=class_labels,
            output_dict=True,
            zero_division=0,
        )
        matrix = confusion_matrix(
            test_labels,
            predicted_test_labels,
            labels=class_labels,
        )

        with (output_dir / f"{prefix}_confusion_matrix.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual/predicted", *class_labels])
            for label, values in zip(class_labels, matrix, strict=True):
                writer.writerow([label, *values.tolist()])

        _write_json(output_dir / f"{prefix}_classification_report.json", report)

        with (output_dir / f"{prefix}_test_predictions.jsonl").open(
            "w", encoding="utf-8"
        ) as stream:
            for record, prediction in zip(
                test_records, predicted_test_labels, strict=True
            ):
                stream.write(
                    json.dumps(
                        {
                            "record_id": record["record_id"],
                            "actual_label": record["label"],
                            "predicted_label": prediction,
                            "correct": record["label"] == prediction,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        final_result = {
            "domain": domain,
            "architecture": architecture,
            "selected_training_fraction": selected["fraction"],
            "selected_training_documents": len(
                subsets[selected["fraction"]]
            ),
            "selected_epoch": selected["best_epoch"],
            "validation_macro_f1": selected["validation_macro_f1"],
            "validation_accuracy": selected["validation_accuracy"],
            "development_documents": final_model_info["development_documents"],
            "test_documents": len(test_records),
            "class_labels": class_labels,
            "test_metrics": test_metrics,
            "test_prediction_seconds": test_prediction_seconds,
            "model_artifact": str(artifact_path.relative_to(project_root)),
            "preprocessing": preprocessing,
            "test_evaluated_once_after_selection": True,
        }
        final_results.append(final_result)
        _write_json(output_dir / f"{prefix}_final_test_metrics.json", final_result)

    progressive_path = output_dir / "progressive_metrics.csv"
    with progressive_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(progressive_results[0]),
        )
        writer.writeheader()
        writer.writerows(progressive_results)

    _write_json(
        output_dir / "experiment_progress.json",
        {
            "domain": domain,
            "status": "complete",
            "completed_progressive_runs": len(progressive_results),
            "completed_final_refits": len(final_models),
            "completed_test_evaluations": len(final_results),
            "progressive_experiments": progressive_results,
        },
    )

    _write_json(
        output_dir / "experiment_summary.json",
        {
            "domain": domain,
            "training_documents": len(train_records),
            "validation_documents": len(validation_records),
            "test_documents": len(test_records),
            "fractions": list(fractions),
            "preprocessing": preprocessing,
            "primary_selection_metric": "validation_macro_f1",
            "progressive_experiments": progressive_results,
            "final_test_results": final_results,
        },
    )

    return {
        "domain": domain,
        "progressive_results": progressive_results,
        "final_results": final_results,
        "output_dir": str(output_dir),
    }
