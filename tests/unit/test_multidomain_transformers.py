"""Tests for progressive multi-domain transformer experiments."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import topicsense.training.multidomain_transformers as mt


def _base_config() -> dict:
    return {
        "project": {"random_seed": 42},
        "data": {
            "root": "data/raw/multidomain",
            "domains": ["news", "academic", "social_media"],
        },
        "preprocessing": {
            "representation": "full_message",
            "lowercase": True,
            "remove_stopwords": False,
            "stemming": False,
        },
        "progressive": {
            "fractions": [0.10, 0.25, 0.50, 0.75, 1.00],
            "selection_metric": "macro_f1",
            "resume_completed": True,
        },
        "distilbert": {
            "enabled": True,
            "model_name": "distilbert-base-uncased",
            "max_sequence_length": 32,
            "batch_size": 2,
            "eval_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "epochs": 2,
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "max_grad_norm": 1.0,
            "patience": 1,
            "num_workers": 0,
            "save_model": True,
        },
        "frozen_embeddings": {
            "enabled": True,
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "batch_size": 2,
            "normalize_embeddings": False,
            "classifier": {
                "C": 1.0,
                "max_iter": 100,
                "class_weight": None,
            },
            "save_model": True,
            "cache_development_embeddings": False,
        },
        "outputs": {
            "results_root": "results/multidomain",
            "models_root": "models/multidomain",
        },
    }


def _development_splits() -> dict:
    return {
        "train": [
            {"record_id": "tr1", "text": "news alpha", "label": "alpha"},
            {"record_id": "tr2", "text": "news beta", "label": "beta"},
            {"record_id": "tr3", "text": "more alpha", "label": "alpha"},
            {"record_id": "tr4", "text": "more beta", "label": "beta"},
        ],
        "validation": [
            {"record_id": "va1", "text": "validation alpha", "label": "alpha"},
            {"record_id": "va2", "text": "validation beta", "label": "beta"},
        ],
    }


def _test_records() -> list[dict]:
    return [
        {"record_id": "te1", "text": "held-out alpha", "label": "alpha"},
        {"record_id": "te2", "text": "held-out beta", "label": "beta"},
    ]


def _progress_row(model_type: str, fraction: float = 1.0) -> dict:
    return {
        "domain": "news",
        "model_type": model_type,
        "training_fraction": fraction,
        "training_documents": 4,
        "validation_documents": 2,
        "selected_epoch": 1.0 if model_type == "distilbert" else None,
        "validation_accuracy": 0.9,
        "validation_macro_precision": 0.9,
        "validation_macro_recall": 0.9,
        "validation_macro_f1": 0.9,
        "validation_weighted_f1": 0.9,
        "fit_seconds": 0.1,
    }


def test_progressive_subsets_are_nested_and_stratified() -> None:
    labels = ["a"] * 20 + ["b"] * 20
    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]

    first = mt._progressive_subsets(labels, fractions, seed=42)
    second = mt._progressive_subsets(labels, fractions, seed=42)

    assert first == second

    previous: set[int] = set()
    for fraction in fractions:
        current = set(first[fraction])
        assert previous.issubset(current)
        assert len(current) == 2 * int(np.ceil(20 * fraction))
        assert sum(labels[index] == "a" for index in current) == len(current) // 2
        assert sum(labels[index] == "b" for index in current) == len(current) // 2
        previous = current


def test_progressive_subsets_reject_invalid_fractions() -> None:
    with pytest.raises(ValueError, match="fractions"):
        mt._progressive_subsets(["a", "b"], [0.0, 1.0], seed=42)


def test_model_selection_uses_validation_macro_f1() -> None:
    rows = [
        {
            "training_fraction": 1.0,
            "validation_macro_f1": 0.70,
            "validation_accuracy": 0.95,
        },
        {
            "training_fraction": 0.50,
            "validation_macro_f1": 0.82,
            "validation_accuracy": 0.85,
        },
        {
            "training_fraction": 0.75,
            "validation_macro_f1": 0.82,
            "validation_accuracy": 0.85,
        },
    ]

    selected = mt._select_best(rows)

    # Macro-F1 ties are resolved by accuracy, then training fraction.
    assert selected["training_fraction"] == 0.75


def test_training_arguments_use_configured_optimisation_settings(
    tmp_path: Path,
) -> None:
    settings = _base_config()["distilbert"]

    arguments = mt._training_arguments(
        output_dir=tmp_path / "trainer",
        settings=settings,
        seed=42,
        progressive=True,
        train_dataset_size=100,
    )

    # 100 documents / batch size 2 / accumulation 1 * 2 epochs = 100 steps.
    assert arguments.warmup_steps == 10
    assert arguments.max_grad_norm == pytest.approx(1.0)
    assert arguments.num_train_epochs == 2
    assert arguments.per_device_train_batch_size == 2
    assert arguments.per_device_eval_batch_size == 2
    assert arguments.load_best_model_at_end is True
    assert arguments.use_cpu is True


def test_test_partition_is_loaded_only_after_both_final_refits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _base_config()
    events: list[str] = []

    monkeypatch.setattr(
        mt,
        "read_domain_development_splits",
        lambda data_root, domain: _development_splits(),
    )

    class FakeTokenizer:
        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        mt.AutoTokenizer,
        "from_pretrained",
        lambda model_name: FakeTokenizer(),
    )
    monkeypatch.setattr(
        mt,
        "SentenceTransformer",
        lambda *args, **kwargs: object(),
    )

    def fake_distilbert_progressive(**kwargs):
        assert kwargs["fingerprint"]
        fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
        return kwargs["previous_rows"] + [
            _progress_row("distilbert", fraction)
            for fraction in fractions
        ]

    def fake_frozen_progressive(**kwargs):
        assert kwargs["fingerprint"]
        fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
        return kwargs["previous_rows"] + [
            _progress_row("frozen_embeddings", fraction)
            for fraction in fractions
        ]

    monkeypatch.setattr(
        mt, "_run_distilbert_progressive", fake_distilbert_progressive
    )
    monkeypatch.setattr(
        mt, "_run_frozen_progressive", fake_frozen_progressive
    )

    class FakeDistilBERT:
        def save_model(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

        def predict(self, dataset):
            return SimpleNamespace(
                predictions=np.asarray([[2.0, 0.0], [0.0, 2.0]])
            )

    def finalize_distilbert(**kwargs):
        events.append("distilbert_refitted")
        return FakeDistilBERT()

    class FakeClassifier:
        def predict(self, embeddings):
            return np.asarray(["alpha", "beta"])

    def finalize_frozen(**kwargs):
        events.append("frozen_refitted")
        return FakeClassifier()

    monkeypatch.setattr(mt, "_finalize_distilbert", finalize_distilbert)
    monkeypatch.setattr(mt, "_finalize_frozen", finalize_frozen)
    monkeypatch.setattr(
        mt,
        "_tokenize",
        lambda texts, labels, tokenizer, max_length, description: object(),
    )
    monkeypatch.setattr(
        mt,
        "_encode",
        lambda encoder, texts, settings, description: np.zeros(
            (len(texts), 3), dtype=np.float32
        ),
    )

    def load_test_partition(data_root, domain, development_splits):
        assert events == ["distilbert_refitted", "frozen_refitted"]
        events.append("test_partition_loaded")
        return _test_records()

    monkeypatch.setattr(mt, "read_domain_test_split", load_test_partition)

    def write_test_outputs(**kwargs):
        events.append(f"evaluated_{kwargs['model_type']}")
        return {
            "model_type": kwargs["model_type"],
            "test_metrics": {"accuracy": 1.0, "macro_f1": 1.0},
        }

    monkeypatch.setattr(mt, "_write_test_outputs", write_test_outputs)

    result = mt.run_domain_experiments(
        config,
        project_root=tmp_path,
        domain="news",
        experiment="all",
    )

    assert events == [
        "distilbert_refitted",
        "frozen_refitted",
        "test_partition_loaded",
        "evaluated_distilbert",
        "evaluated_frozen_embeddings",
    ]
    assert len(result["final_test_results"]) == 2
    results_dir = tmp_path / "results/multidomain/news/transformers"
    assert (results_dir / "experiment_progress.json").exists()
    assert (results_dir / "experiment_summary.json").exists()


def test_resume_rejects_different_configuration(
    tmp_path: Path,
) -> None:
    config = _base_config()
    results_dir = (
        tmp_path / "results/multidomain/news/transformers"
    )
    results_dir.mkdir(parents=True)

    progress = {
        "domain": "news",
        "status": "in_progress",
        "config_fingerprint": "not-the-current-fingerprint",
        "progressive_results": [],
    }
    (results_dir / "experiment_progress.json").write_text(
        json.dumps(progress),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="different"):
        mt.run_domain_experiments(
            config,
            project_root=tmp_path,
            domain="news",
            experiment="all",
        )


def test_completed_run_returns_saved_results_without_loading_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _base_config()
    results_dir = tmp_path / "results/multidomain/news/transformers"
    results_dir.mkdir(parents=True)

    fingerprint = mt._config_fingerprint(
        {
            "config": config,
            "domain": "news",
            "experiment": "all",
        }
    )
    expected = {
        "progressive_results": [_progress_row("distilbert")],
        "selected_models": {"distilbert": {"training_fraction": 1.0}},
        "final_test_results": [{"model_type": "distilbert"}],
    }

    (results_dir / "experiment_progress.json").write_text(
        json.dumps(
            {
                "domain": "news",
                "status": "complete",
                "config_fingerprint": fingerprint,
            }
        ),
        encoding="utf-8",
    )
    (results_dir / "experiment_summary.json").write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    def unexpected_data_access(*args, **kwargs):
        pytest.fail("A completed run must not access the datasets again.")

    monkeypatch.setattr(
        mt, "read_domain_development_splits", unexpected_data_access
    )
    monkeypatch.setattr(
        mt, "read_domain_test_split", unexpected_data_access
    )

    result = mt.run_domain_experiments(
        config,
        project_root=tmp_path,
        domain="news",
        experiment="all",
    )

    assert result["progressive_results"] == expected["progressive_results"]
    assert result["selected_models"] == expected["selected_models"]
    assert result["final_test_results"] == expected["final_test_results"]


def test_interrupted_test_evaluation_is_not_repeated(
    tmp_path: Path,
) -> None:
    config = _base_config()
    results_dir = tmp_path / "results/multidomain/news/transformers"
    results_dir.mkdir(parents=True)

    fingerprint = mt._config_fingerprint(
        {
            "config": config,
            "domain": "news",
            "experiment": "all",
        }
    )
    (results_dir / "experiment_progress.json").write_text(
        json.dumps(
            {
                "domain": "news",
                "status": "test_evaluation_started",
                "config_fingerprint": fingerprint,
                "progressive_results": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="test evaluation"):
        mt.run_domain_experiments(
            config,
            project_root=tmp_path,
            domain="news",
            experiment="all",
        )


def test_progressive_selection_rejects_missing_fractions() -> None:
    rows = [
        _progress_row("distilbert", 0.10),
        _progress_row("distilbert", 0.25),
        _progress_row("distilbert", 0.50),
    ]

    with pytest.raises(RuntimeError, match="incomplete"):
        mt._require_complete_fractions(
            rows,
            "distilbert",
            [0.10, 0.25, 0.50, 0.75, 1.00],
        )


def test_progressive_selection_rejects_duplicate_fractions() -> None:
    rows = [
        _progress_row("frozen_embeddings", 0.10),
        _progress_row("frozen_embeddings", 0.10),
        _progress_row("frozen_embeddings", 0.25),
    ]

    with pytest.raises(ValueError, match="duplicate"):
        mt._require_complete_fractions(
            rows,
            "frozen_embeddings",
            [0.10, 0.25],
        )


def test_progressive_selection_accepts_all_fractions() -> None:
    rows = [
        _progress_row("distilbert", fraction)
        for fraction in [0.10, 0.25, 0.50, 0.75, 1.00]
    ]

    mt._require_complete_fractions(
        rows,
        "distilbert",
        [0.10, 0.25, 0.50, 0.75, 1.00],
    )


def test_selected_checkpoint_epoch_uses_best_checkpoint_step() -> None:
    trainer = SimpleNamespace(
        state=SimpleNamespace(
            best_model_checkpoint="/tmp/checkpoint-200",
            log_history=[
                {"step": 100, "epoch": 1.0, "eval_macro_f1": 0.90},
                {"step": 200, "epoch": 2.0, "eval_macro_f1": 0.95},
                {"step": 300, "epoch": 3.0, "eval_macro_f1": 0.95},
            ],
        )
    )

    assert mt._selected_checkpoint_epoch(trainer) == 2.0


def test_selected_checkpoint_epoch_rejects_missing_checkpoint() -> None:
    trainer = SimpleNamespace(
        state=SimpleNamespace(
            best_model_checkpoint=None,
            log_history=[],
        )
    )

    with pytest.raises(RuntimeError, match="best checkpoint"):
        mt._selected_checkpoint_epoch(trainer)



def test_transformer_metrics_return_only_scalar_aggregates() -> None:
    evaluation = (
        np.asarray([
            [3.0, 1.0],
            [2.0, 1.0],
            [1.0, 3.0],
        ]),
        np.asarray([0, 1, 1]),
    )

    metrics = mt._compute_transformer_metrics(
        evaluation,
        ["alpha", "beta"],
    )

    assert set(metrics) == {
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    }
    assert all(isinstance(value, float) for value in metrics.values())
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] >= 0.0
    assert metrics["macro_f1"] <= 1.0


def test_transformer_metrics_ignore_nested_report_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mt,
        "calculate_classification_metrics",
        lambda *args, **kwargs: {
            "accuracy": 0.8,
            "macro_precision": 0.7,
            "macro_recall": 0.6,
            "macro_f1": 0.65,
            "weighted_f1": 0.78,
            "per_class": {"alpha": {"f1_score": 0.5}},
            "confusion_matrix": [[2, 1], [0, 3]],
            "class_labels": ["alpha", "beta"],
        },
    )

    evaluation = (
        np.asarray([[2.0, 0.0], [0.0, 2.0]]),
        np.asarray([0, 1]),
    )

    metrics = mt._compute_transformer_metrics(
        evaluation,
        ["alpha", "beta"],
    )

    assert metrics == {
        "accuracy": 0.8,
        "macro_precision": 0.7,
        "macro_recall": 0.6,
        "macro_f1": 0.65,
        "weighted_f1": 0.78,
    }
