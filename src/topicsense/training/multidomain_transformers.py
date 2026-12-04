"""Progressive multi-domain DistilBERT and frozen MiniLM experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from topicsense.evaluation.metrics import calculate_classification_metrics
from topicsense.preprocessing.text import preprocess_text
from topicsense.training.multidomain_neural import (
    read_domain_development_splits,
    read_domain_test_split,
)

DOMAINS = ("news", "academic", "social_media")
MODEL_TYPES = ("distilbert", "frozen_embeddings")
DEFAULT_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _config_fingerprint(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prepare_texts(
    records: list[dict[str, Any]],
    preprocessing: dict[str, Any],
) -> list[str]:
    return [
        preprocess_text(
            record["text"],
            representation=str(preprocessing.get("representation", "full_message")),
            lowercase=bool(preprocessing.get("lowercase", True)),
            remove_stopwords=bool(preprocessing.get("remove_stopwords", False)),
            stemming=bool(preprocessing.get("stemming", False)),
        )
        for record in records
    ]


def _progressive_subsets(
    labels: list[str],
    fractions: list[float],
    seed: int,
) -> dict[float, list[int]]:
    """Create deterministic, nested, stratified subsets."""
    if not labels:
        raise ValueError("Cannot create subsets from empty labels.")

    if any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError("Progressive fractions must be in (0, 1].")

    rng = np.random.default_rng(seed)
    by_class: dict[str, list[int]] = {}

    for label in sorted(set(labels)):
        indices = np.flatnonzero(np.asarray(labels) == label).tolist()
        rng.shuffle(indices)
        by_class[label] = indices

    result: dict[float, list[int]] = {}
    for fraction in sorted(set(fractions)):
        selected: list[int] = []

        for indices in by_class.values():
            count = min(len(indices), max(1, int(np.ceil(len(indices) * fraction))))
            selected.extend(indices[:count])

        selected.sort()
        result[float(fraction)] = selected

    return result


def _select_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("No progressive experiment results are available.")

    return max(
        rows,
        key=lambda row: (
            float(row["validation_macro_f1"]),
            float(row["validation_accuracy"]),
            float(row["training_fraction"]),
        ),
    )


def _tokenize(
    texts: list[str],
    labels: list[int],
    tokenizer: Any,
    max_length: int,
    description: str,
) -> Dataset:
    dataset = Dataset.from_dict({"text": texts, "labels": labels})

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    return dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc=description,
    )


def _compute_transformer_metrics(
    evaluation: Any,
    class_labels: list[str],
) -> dict[str, float]:
    logits, labels = evaluation
    predicted_indices = np.argmax(np.asarray(logits), axis=1)
    actual = [class_labels[int(index)] for index in labels]
    predicted = [class_labels[int(index)] for index in predicted_indices]

    metrics = calculate_classification_metrics(
        actual,
        predicted,
        class_labels=class_labels,
    )

    # Hugging Face Trainer requires scalar evaluation metrics.
    # Keep detailed per-class reports and confusion matrices for final
    # evaluation, but do not pass them to the Trainer callback.
    scalar_metric_names = (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    )
    return {
        name: float(metrics[name])
        for name in scalar_metric_names
    }


def _training_arguments(
    *,
    output_dir: Path,
    settings: dict[str, Any],
    seed: int,
    progressive: bool,
    train_dataset_size: int,
) -> TrainingArguments:
    batch_size = int(settings["batch_size"])
    accumulation_steps = int(settings["gradient_accumulation_steps"])
    epochs = int(settings["epochs"])
    warmup_ratio = float(settings.get("warmup_ratio", 0.0))

    if train_dataset_size < 1:
        raise ValueError("Training dataset must contain at least one document.")
    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError("warmup_ratio must be between 0 and 1.")

    batches_per_epoch = int(np.ceil(train_dataset_size / batch_size))
    optimizer_steps_per_epoch = int(
        np.ceil(batches_per_epoch / accumulation_steps)
    )
    total_training_steps = optimizer_steps_per_epoch * epochs
    warmup_steps = int(round(total_training_steps * warmup_ratio))

    values: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": int(settings["eval_batch_size"]),
        "gradient_accumulation_steps": accumulation_steps,
        "learning_rate": float(settings["learning_rate"]),
        "weight_decay": float(settings["weight_decay"]),
        "warmup_steps": warmup_steps,
        "max_grad_norm": float(settings.get("max_grad_norm", 1.0)),
        "logging_strategy": "epoch",
        "save_strategy": "epoch" if progressive else "no",
        "load_best_model_at_end": progressive,
        "report_to": "none",
        "seed": seed,
        "data_seed": seed,
        "dataloader_num_workers": int(settings.get("num_workers", 0)),
        "dataloader_pin_memory": False,
        "remove_unused_columns": True,
        "use_cpu": True,
        "save_total_limit": 1,
    }

    if progressive:
        values.update(
            {
                "eval_strategy": "epoch",
                "metric_for_best_model": "macro_f1",
                "greater_is_better": True,
            }
        )
    else:
        values["eval_strategy"] = "no"

    return TrainingArguments(**values)


def _make_distilbert_model(
    model_name: str,
    class_labels: list[str],
) -> Any:
    label_to_id = {label: index for index, label in enumerate(class_labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(class_labels),
        id2label=id_to_label,
        label2id=label_to_id,
    )
    model.config.problem_type = "single_label_classification"
    return model


def _make_trainer(
    *,
    model: Any,
    arguments: TrainingArguments,
    tokenizer: Any,
    train_dataset: Dataset,
    validation_dataset: Dataset | None,
    class_labels: list[str],
    progressive: bool,
    early_stopping_patience: int = 1,
) -> Trainer:
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(evaluation: Any) -> dict[str, float]:
        return _compute_transformer_metrics(evaluation, class_labels)

    callbacks = (
        [
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience
            )
        ]
        if progressive
        else []
    )

    return Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics if progressive else None,
        callbacks=callbacks,
    )


def _require_complete_fractions(
    rows: list[dict[str, Any]],
    model_type: str,
    fractions: list[float],
) -> None:
    """Reject missing or duplicated progressive experiment results."""
    model_rows = [
        row for row in rows if row.get("model_type") == model_type
    ]
    observed = [float(row["training_fraction"]) for row in model_rows]
    expected = sorted(set(float(value) for value in fractions))

    if len(observed) != len(set(observed)):
        raise ValueError(
            f"{model_type} has duplicate progressive training fractions."
        )

    if sorted(observed) != expected:
        missing = sorted(set(expected) - set(observed))
        unexpected = sorted(set(observed) - set(expected))
        raise RuntimeError(
            f"{model_type} progressive experiments are incomplete. "
            f"Missing fractions: {missing}; unexpected fractions: {unexpected}."
        )


def _selected_checkpoint_epoch(trainer: Trainer) -> float:
    """Return the epoch associated with Trainer's actual best checkpoint."""
    checkpoint = trainer.state.best_model_checkpoint
    if not checkpoint:
        raise RuntimeError(
            "DistilBERT did not record a best checkpoint during validation."
        )

    checkpoint_name = Path(checkpoint).name
    try:
        best_step = int(checkpoint_name.rsplit("-", 1)[1])
    except (IndexError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot determine the best checkpoint step from {checkpoint!r}."
        ) from exc

    matching = [
        item
        for item in trainer.state.log_history
        if item.get("step") is not None
        and int(item["step"]) == best_step
        and item.get("eval_macro_f1") is not None
        and item.get("epoch") is not None
    ]

    if len(matching) != 1:
        raise RuntimeError(
            "Could not uniquely match the best DistilBERT checkpoint "
            f"(step {best_step}) to its validation epoch."
        )

    return float(matching[0]["epoch"])


def _run_distilbert_progressive(
    *,
    domain: str,
    train_texts: list[str],
    train_labels: list[str],
    validation_texts: list[str],
    validation_labels: list[str],
    class_labels: list[str],
    tokenizer: Any,
    settings: dict[str, Any],
    fractions: list[float],
    seed: int,
    output_dir: Path,
    previous_rows: list[dict[str, Any]],
    fingerprint: str,
) -> list[dict[str, Any]]:
    label_to_id = {label: index for index, label in enumerate(class_labels)}
    train_label_ids = [label_to_id[label] for label in train_labels]
    validation_label_ids = [label_to_id[label] for label in validation_labels]

    subsets = _progressive_subsets(train_labels, fractions, seed)
    completed = {
        float(row["training_fraction"])
        for row in previous_rows
        if row.get("model_type") == "distilbert"
    }
    rows = list(previous_rows)
    max_length = int(settings["max_sequence_length"])
    model_name = str(settings["model_name"])

    for fraction in fractions:
        if float(fraction) in completed:
            continue

        indices = subsets[float(fraction)]
        subset_texts = [train_texts[index] for index in indices]
        subset_labels = [train_label_ids[index] for index in indices]

        train_dataset = _tokenize(
            subset_texts,
            subset_labels,
            tokenizer,
            max_length,
            f"{domain}: tokenising DistilBERT training {fraction:.0%}",
        )
        validation_dataset = _tokenize(
            validation_texts,
            validation_label_ids,
            tokenizer,
            max_length,
            f"{domain}: tokenising DistilBERT validation",
        )

        with tempfile.TemporaryDirectory(prefix="topicsense-distilbert-") as temp:
            model = _make_distilbert_model(model_name, class_labels)
            arguments = _training_arguments(
                output_dir=Path(temp) / "trainer",
                settings=settings,
                seed=seed,
                progressive=True,
                train_dataset_size=len(train_dataset),
            )
            trainer = _make_trainer(
                model=model,
                arguments=arguments,
                tokenizer=tokenizer,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                class_labels=class_labels,
                progressive=True,
                early_stopping_patience=int(settings["patience"]),
            )

            started = time.perf_counter()
            trainer.train()
            fit_seconds = time.perf_counter() - started

            prediction = trainer.predict(validation_dataset)
            metrics = _compute_transformer_metrics(
                (prediction.predictions, prediction.label_ids),
                class_labels,
            )
            best_epoch = _selected_checkpoint_epoch(trainer)

        row = {
            "domain": domain,
            "model_type": "distilbert",
            "training_fraction": float(fraction),
            "training_documents": len(indices),
            "validation_documents": len(validation_texts),
            "selected_epoch": best_epoch,
            "validation_accuracy": metrics["accuracy"],
            "validation_macro_precision": metrics["macro_precision"],
            "validation_macro_recall": metrics["macro_recall"],
            "validation_macro_f1": metrics["macro_f1"],
            "validation_weighted_f1": metrics["weighted_f1"],
            "fit_seconds": fit_seconds,
        }
        rows.append(row)
        _write_csv(output_dir / "progressive_metrics.csv", rows)
        _write_json(
            output_dir / "experiment_progress.json",
            {
                "domain": domain,
                "status": "in_progress",
                "config_fingerprint": fingerprint,
                "completed_distilbert_fractions": sorted(
                    float(item["training_fraction"])
                    for item in rows
                    if item["model_type"] == "distilbert"
                ),
                "progressive_results": rows,
            },
        )

    return rows


def _encode(
    encoder: SentenceTransformer,
    texts: list[str],
    settings: dict[str, Any],
    description: str,
) -> np.ndarray:
    if not texts:
        raise ValueError(f"Cannot encode empty document collection: {description}")

    return np.asarray(
        encoder.encode(
            texts,
            batch_size=int(settings["batch_size"]),
            convert_to_numpy=True,
            normalize_embeddings=bool(settings["normalize_embeddings"]),
            show_progress_bar=True,
        ),
        dtype=np.float32,
    )


def _run_frozen_progressive(
    *,
    domain: str,
    train_embeddings: np.ndarray,
    train_labels: list[str],
    validation_embeddings: np.ndarray,
    validation_labels: list[str],
    settings: dict[str, Any],
    fractions: list[float],
    seed: int,
    output_dir: Path,
    previous_rows: list[dict[str, Any]],
    fingerprint: str,
) -> list[dict[str, Any]]:
    classifier_settings = settings["classifier"]
    subsets = _progressive_subsets(train_labels, fractions, seed)
    completed = {
        float(row["training_fraction"])
        for row in previous_rows
        if row.get("model_type") == "frozen_embeddings"
    }
    rows = list(previous_rows)

    for fraction in fractions:
        if float(fraction) in completed:
            continue

        indices = subsets[float(fraction)]
        classifier = LogisticRegression(
            C=float(classifier_settings["C"]),
            max_iter=int(classifier_settings["max_iter"]),
            class_weight=classifier_settings.get("class_weight"),
            random_state=seed,
        )

        started = time.perf_counter()
        classifier.fit(train_embeddings[indices], [train_labels[i] for i in indices])
        fit_seconds = time.perf_counter() - started

        predictions = classifier.predict(validation_embeddings)
        metrics = calculate_classification_metrics(
            validation_labels,
            [str(value) for value in predictions],
            class_labels=sorted(set(train_labels)),
        )

        row = {
            "domain": domain,
            "model_type": "frozen_embeddings",
            "training_fraction": float(fraction),
            "training_documents": len(indices),
            "validation_documents": len(validation_labels),
            "selected_epoch": None,
            "validation_accuracy": float(metrics["accuracy"]),
            "validation_macro_precision": float(metrics["macro_precision"]),
            "validation_macro_recall": float(metrics["macro_recall"]),
            "validation_macro_f1": float(metrics["macro_f1"]),
            "validation_weighted_f1": float(metrics["weighted_f1"]),
            "fit_seconds": fit_seconds,
        }
        rows.append(row)
        _write_csv(output_dir / "progressive_metrics.csv", rows)
        _write_json(
            output_dir / "experiment_progress.json",
            {
                "domain": domain,
                "status": "in_progress",
                "config_fingerprint": fingerprint,
                "completed_frozen_fractions": sorted(
                    float(item["training_fraction"])
                    for item in rows
                    if item["model_type"] == "frozen_embeddings"
                ),
                "progressive_results": rows,
            },
        )

    return rows


def _finalize_distilbert(
    *,
    train_texts: list[str],
    train_labels: list[str],
    validation_texts: list[str],
    validation_labels: list[str],
    class_labels: list[str],
    tokenizer: Any,
    settings: dict[str, Any],
    selected: dict[str, Any],
    seed: int,
    artifact_dir: Path,
) -> Trainer:
    label_to_id = {label: index for index, label in enumerate(class_labels)}
    texts = train_texts + validation_texts
    labels = train_labels + validation_labels
    label_ids = [label_to_id[label] for label in labels]

    dataset = _tokenize(
        texts,
        label_ids,
        tokenizer,
        int(settings["max_sequence_length"]),
        "Tokenising final DistilBERT development data",
    )

    final_settings = dict(settings)
    final_settings["epochs"] = max(1, int(np.ceil(float(selected["selected_epoch"]))))

    with tempfile.TemporaryDirectory(prefix="topicsense-distilbert-final-") as temp:
        model = _make_distilbert_model(str(settings["model_name"]), class_labels)
        arguments = _training_arguments(
            output_dir=Path(temp) / "trainer",
            settings=final_settings,
            seed=seed,
            progressive=False,
            train_dataset_size=len(dataset),
        )
        trainer = _make_trainer(
            model=model,
            arguments=arguments,
            tokenizer=tokenizer,
            train_dataset=dataset,
            validation_dataset=None,
            class_labels=class_labels,
            progressive=False,
        )
        trainer.train()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(artifact_dir))
        tokenizer.save_pretrained(str(artifact_dir))

    return trainer


def _finalize_frozen(
    *,
    train_embeddings: np.ndarray,
    validation_embeddings: np.ndarray,
    train_labels: list[str],
    validation_labels: list[str],
    settings: dict[str, Any],
    seed: int,
    artifact_dir: Path,
    class_labels: list[str],
) -> LogisticRegression:
    classifier_settings = settings["classifier"]
    classifier = LogisticRegression(
        C=float(classifier_settings["C"]),
        max_iter=int(classifier_settings["max_iter"]),
        class_weight=classifier_settings.get("class_weight"),
        random_state=seed,
    )

    embeddings = np.concatenate(
        [train_embeddings, validation_embeddings],
        axis=0,
    )
    labels = train_labels + validation_labels
    classifier.fit(embeddings, labels)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, artifact_dir / "classifier.joblib")
    _write_json(
        artifact_dir / "metadata.json",
        {
            "model_type": "frozen_embeddings",
            "embedding_model": settings["model_name"],
            "embedding_model_is_frozen": True,
            "encoder_artifact_included": False,
            "class_labels": class_labels,
            "classifier_parameters": classifier_settings,
            "random_seed": seed,
        },
    )
    return classifier


def _write_test_outputs(
    *,
    domain: str,
    model_type: str,
    test_records: list[dict[str, Any]],
    predictions: list[str],
    class_labels: list[str],
    metrics_dir: Path,
    extra: dict[str, Any],
) -> dict[str, Any]:
    actual = [record["label"] for record in test_records]
    metrics = calculate_classification_metrics(
        actual,
        predictions,
        class_labels=class_labels,
    )
    report = classification_report(
        actual,
        predictions,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predictions, labels=class_labels)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        metrics_dir / f"{model_type}_classification_report.json",
        report,
    )

    with (metrics_dir / f"{model_type}_confusion_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual/predicted", *class_labels])
        for label, values in zip(class_labels, matrix, strict=True):
            writer.writerow([label, *values.tolist()])

    with (metrics_dir / f"{model_type}_test_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as stream:
        for record, prediction in zip(test_records, predictions, strict=True):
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

    result = {
        "domain": domain,
        "model_type": model_type,
        "test_documents": len(test_records),
        "class_labels": class_labels,
        "test_metrics": metrics,
        "test_evaluated_once_after_selection_and_final_refit": True,
        **extra,
    }
    _write_json(metrics_dir / f"{model_type}_final_test_metrics.json", result)
    return result


def run_domain_experiments(
    config: dict[str, Any],
    *,
    project_root: Path,
    domain: str,
    experiment: str = "all",
) -> dict[str, Any]:
    """Run selected transformer experiments for one domain."""
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")
    if experiment not in ("all", *MODEL_TYPES):
        raise ValueError(f"Unsupported experiment: {experiment}")

    seed = int(config["project"]["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    data_root = project_root / config["data"]["root"]
    results_dir = (
        project_root
        / config["outputs"]["results_root"]
        / domain
        / "transformers"
    )
    models_dir = (
        project_root
        / config["outputs"]["models_root"]
        / domain
        / "transformers"
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    fingerprint = _config_fingerprint(
        {
            "config": config,
            "domain": domain,
            "experiment": experiment,
        }
    )
    progress_path = results_dir / "experiment_progress.json"
    previous_rows: list[dict[str, Any]] = []

    if progress_path.exists():
        if not config["progressive"].get("resume_completed", True):
            raise FileExistsError(
                f"Existing progress will not be overwritten: {progress_path}"
            )

        previous = json.loads(progress_path.read_text(encoding="utf-8"))
        if previous.get("config_fingerprint") != fingerprint:
            raise ValueError(
                "Existing transformer progress belongs to a different "
                "configuration or experiment selection. Preserve it and use "
                "a separate output directory."
            )

        status = previous.get("status")
        if status == "complete":
            summary_path = results_dir / "experiment_summary.json"
            if not summary_path.exists():
                raise RuntimeError(
                    "Run is marked complete but its summary is missing. "
                    "Refusing to evaluate the test set again."
                )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            return {
                "domain": domain,
                "progressive_results": summary["progressive_results"],
                "selected_models": summary["selected_models"],
                "final_test_results": summary["final_test_results"],
            }

        if status == "test_evaluation_started":
            raise RuntimeError(
                "A previous run entered test evaluation but did not finish. "
                "Do not rerun automatically: inspect its test outputs and "
                "progress file before deciding how to proceed."
            )

        previous_rows = previous.get("progressive_results", [])

    splits = read_domain_development_splits(data_root, domain)
    train_records = splits["train"]
    validation_records = splits["validation"]

    train_labels = [record["label"] for record in train_records]
    validation_labels = [record["label"] for record in validation_records]
    class_labels = sorted(set(train_labels))

    if set(validation_labels) != set(class_labels):
        raise ValueError("Training and validation class labels do not match.")

    preprocessing = config["preprocessing"]
    train_texts = _prepare_texts(train_records, preprocessing)
    validation_texts = _prepare_texts(validation_records, preprocessing)
    fractions = [float(value) for value in config["progressive"]["fractions"]]

    selected_models: dict[str, Any] = {}
    final_trainers: dict[str, Any] = {}
    final_results: list[dict[str, Any]] = []
    rows = list(previous_rows)

    run_distilbert = experiment in ("all", "distilbert")
    run_frozen = experiment in ("all", "frozen_embeddings")

    tokenizer = None
    if run_distilbert:
        settings = config["distilbert"]
        if not settings.get("enabled", True):
            raise ValueError("DistilBERT is disabled in the configuration.")

        tokenizer = AutoTokenizer.from_pretrained(str(settings["model_name"]))
        rows = _run_distilbert_progressive(
            domain=domain,
            train_texts=train_texts,
            train_labels=train_labels,
            validation_texts=validation_texts,
            validation_labels=validation_labels,
            class_labels=class_labels,
            tokenizer=tokenizer,
            settings=settings,
            fractions=fractions,
            seed=seed,
            output_dir=results_dir,
            previous_rows=rows,
            fingerprint=fingerprint,
        )
        _require_complete_fractions(rows, "distilbert", fractions)
        distilbert_rows = [
            row for row in rows if row["model_type"] == "distilbert"
        ]
        selected = _select_best(distilbert_rows)
        selected_models["distilbert"] = selected

        final_trainers["distilbert"] = _finalize_distilbert(
            train_texts=train_texts,
            train_labels=train_labels,
            validation_texts=validation_texts,
            validation_labels=validation_labels,
            class_labels=class_labels,
            tokenizer=tokenizer,
            settings=settings,
            selected=selected,
            seed=seed,
            artifact_dir=models_dir / "distilbert",
        )

    encoder = None
    train_embeddings = None
    validation_embeddings = None
    if run_frozen:
        settings = config["frozen_embeddings"]
        if not settings.get("enabled", True):
            raise ValueError("Frozen embedding experiment is disabled.")

        encoder = SentenceTransformer(str(settings["model_name"]), device="cpu")
        train_embeddings = _encode(
            encoder, train_texts, settings, "Encoding development training data"
        )
        validation_embeddings = _encode(
            encoder,
            validation_texts,
            settings,
            "Encoding development validation data",
        )

        rows = _run_frozen_progressive(
            domain=domain,
            train_embeddings=train_embeddings,
            train_labels=train_labels,
            validation_embeddings=validation_embeddings,
            validation_labels=validation_labels,
            settings=settings,
            fractions=fractions,
            seed=seed,
            output_dir=results_dir,
            previous_rows=rows,
            fingerprint=fingerprint,
        )
        _require_complete_fractions(rows, "frozen_embeddings", fractions)
        frozen_rows = [
            row for row in rows if row["model_type"] == "frozen_embeddings"
        ]
        selected = _select_best(frozen_rows)
        selected_models["frozen_embeddings"] = selected

        final_trainers["frozen_embeddings"] = _finalize_frozen(
            train_embeddings=train_embeddings,
            validation_embeddings=validation_embeddings,
            train_labels=train_labels,
            validation_labels=validation_labels,
            settings=settings,
            seed=seed,
            artifact_dir=models_dir / "frozen_embeddings",
            class_labels=class_labels,
        )

    # No test partition is read before all selected models have been refitted.
    _write_json(
        progress_path,
        {
            "domain": domain,
            "status": "final_models_fitted_test_pending",
            "config_fingerprint": fingerprint,
            "completed_progressive_runs": len(rows),
            "selected_models": selected_models,
            "progressive_results": rows,
        },
    )

    _write_json(
        progress_path,
        {
            "domain": domain,
            "status": "test_evaluation_started",
            "config_fingerprint": fingerprint,
            "completed_progressive_runs": len(rows),
            "selected_models": selected_models,
            "progressive_results": rows,
        },
    )

    test_records = read_domain_test_split(data_root, domain, splits)
    test_labels = [record["label"] for record in test_records]
    test_texts = _prepare_texts(test_records, preprocessing)

    if run_distilbert:
        label_to_id = {label: index for index, label in enumerate(class_labels)}
        test_label_ids = [label_to_id[label] for label in test_labels]
        test_dataset = _tokenize(
            test_texts,
            test_label_ids,
            tokenizer,
            int(config["distilbert"]["max_sequence_length"]),
            "Tokenising held-out test documents",
        )
        prediction = final_trainers["distilbert"].predict(test_dataset)
        predicted_indices = np.argmax(prediction.predictions, axis=1)
        predictions = [class_labels[int(index)] for index in predicted_indices]

        selected = selected_models["distilbert"]
        final_results.append(
            _write_test_outputs(
                domain=domain,
                model_type="distilbert",
                test_records=test_records,
                predictions=predictions,
                class_labels=class_labels,
                metrics_dir=results_dir,
                extra={
                    "selected_training_fraction": selected["training_fraction"],
                    "selected_epoch": selected["selected_epoch"],
                    "validation_macro_f1": selected["validation_macro_f1"],
                    "model_artifact": str(
                        (models_dir / "distilbert").relative_to(project_root)
                    ),
                },
            )
        )

    if run_frozen:
        test_embeddings = _encode(
            encoder,
            test_texts,
            config["frozen_embeddings"],
            "Encoding held-out test documents",
        )
        predictions = [
            str(value)
            for value in final_trainers["frozen_embeddings"].predict(test_embeddings)
        ]
        selected = selected_models["frozen_embeddings"]
        final_results.append(
            _write_test_outputs(
                domain=domain,
                model_type="frozen_embeddings",
                test_records=test_records,
                predictions=predictions,
                class_labels=class_labels,
                metrics_dir=results_dir,
                extra={
                    "selected_training_fraction": selected["training_fraction"],
                    "validation_macro_f1": selected["validation_macro_f1"],
                    "model_artifact": str(
                        (models_dir / "frozen_embeddings").relative_to(project_root)
                    ),
                },
            )
        )

    _write_json(
        progress_path,
        {
            "domain": domain,
            "status": "complete",
            "config_fingerprint": fingerprint,
            "completed_progressive_runs": len(rows),
            "completed_final_refits": len(final_trainers),
            "completed_test_evaluations": len(final_results),
            "selected_models": selected_models,
            "progressive_results": rows,
            "final_test_results": final_results,
        },
    )
    _write_json(
        results_dir / "experiment_summary.json",
        {
            "domain": domain,
            "training_documents": len(train_records),
            "validation_documents": len(validation_records),
            "test_documents": len(test_records),
            "class_labels": class_labels,
            "progressive_fractions": fractions,
            "selected_models": selected_models,
            "final_test_results": final_results,
        },
    )

    return {
        "domain": domain,
        "progressive_results": rows,
        "selected_models": selected_models,
        "final_test_results": final_results,
    }


def run_multidomain_transformer_experiments(
    config: dict[str, Any],
    *,
    project_root: Path,
    domain: str = "all",
    experiment: str = "all",
) -> list[dict[str, Any]]:
    """Run transformer experiments for one or all supported domains."""
    domains = list(config["data"]["domains"]) if domain == "all" else [domain]

    invalid = set(domains) - set(DOMAINS)
    if invalid:
        raise ValueError(f"Unsupported domains: {sorted(invalid)}")

    results = []
    for current_domain in domains:
        print(f"\n{'=' * 72}")
        print(f"TRANSFORMER EXPERIMENTS: {current_domain.upper()}")
        print(f"{'=' * 72}")

        results.append(
            run_domain_experiments(
                config,
                project_root=project_root,
                domain=current_domain,
                experiment=experiment,
            )
        )

    return results
