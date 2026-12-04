"""Tests for progressive multi-domain neural experiments."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from topicsense.training.multidomain_neural import (
    _fit,
    progressive_indices,
    read_domain_development_splits,
    read_domain_splits,
    read_domain_test_split,
    validate_domain_splits,
)


def _record(record_id: str, split: str, text: str, label: str) -> dict:
    return {
        "record_id": record_id,
        "source_split": split,
        "text": text,
        "label": label,
        "dataset": "test",
        "domain": "news",
    }


def test_read_domain_splits_loads_all_three_partitions(tmp_path: Path) -> None:
    domain_dir = tmp_path / "news"
    domain_dir.mkdir()

    partitions = {
        "train": [
            _record("tr1", "train", "alpha training", "a"),
            _record("tr2", "train", "beta training", "b"),
        ],
        "validation": [
            _record("va1", "validation", "alpha validation", "a"),
            _record("va2", "validation", "beta validation", "b"),
        ],
        "test": [
            _record("te1", "test", "alpha testing", "a"),
            _record("te2", "test", "beta testing", "b"),
        ],
    }

    for split, records in partitions.items():
        (domain_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    result = read_domain_splits(tmp_path, "news")

    assert set(result) == {"train", "validation", "test"}
    assert [len(result[key]) for key in result] == [2, 2, 2]


def test_read_domain_splits_rejects_wrong_partition_metadata(
    tmp_path: Path,
) -> None:
    domain_dir = tmp_path / "news"
    domain_dir.mkdir()

    for split in ("train", "validation", "test"):
        actual_split = "validation" if split == "test" else split
        record = _record(
            f"{split}-1",
            actual_split,
            f"unique text {split}",
            "a",
        )
        (domain_dir / f"{split}.jsonl").write_text(
            json.dumps(record) + "\n",
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match="Unexpected source_split"):
        read_domain_splits(tmp_path, "news")


def test_partition_validation_rejects_duplicate_ids() -> None:
    splits = {
        "train": [_record("same", "train", "training alpha", "a")],
        "validation": [
            _record("same", "validation", "validation beta", "a")
        ],
        "test": [_record("test", "test", "testing gamma", "a")],
    }

    with pytest.raises(ValueError, match="Record ID overlap"):
        validate_domain_splits(splits, "news")


def test_partition_validation_rejects_duplicate_ids_within_partition() -> None:
    splits = {
        "train": [
            _record("duplicate", "train", "training alpha", "a"),
            _record("duplicate", "train", "training beta", "b"),
        ],
        "validation": [
            _record("va1", "validation", "validation alpha", "a"),
            _record("va2", "validation", "validation beta", "b"),
        ],
        "test": [
            _record("te1", "test", "testing gamma", "a"),
        ],
    }

    with pytest.raises(ValueError, match="Duplicate record ID within"):
        validate_domain_splits(splits, "news")


def test_partition_validation_rejects_exact_text_overlap() -> None:
    splits = {
        "train": [_record("tr", "train", "identical document", "a")],
        "validation": [
            _record("va", "validation", "identical document", "a")
        ],
        "test": [_record("te", "test", "different document", "a")],
    }

    with pytest.raises(ValueError, match="Exact-text overlap"):
        validate_domain_splits(splits, "news")


def test_partition_validation_allows_duplicates_within_test_partition() -> None:
    splits = {
        "train": [
            _record("tr1", "train", "training alpha", "a"),
            _record("tr2", "train", "training beta", "b"),
        ],
        "validation": [
            _record("va1", "validation", "validation alpha", "a"),
            _record("va2", "validation", "validation beta", "b"),
        ],
        "test": [
            _record("te1", "test", "repeated test document", "a"),
            _record("te2", "test", "repeated test document", "a"),
        ],
    }

    validate_domain_splits(splits, "news")


def test_partition_validation_still_rejects_cross_partition_text_overlap() -> None:
    splits = {
        "train": [
            _record("tr1", "train", "training alpha", "a"),
            _record("tr2", "train", "training beta", "b"),
        ],
        "validation": [
            _record("va1", "validation", "validation alpha", "a"),
            _record("va2", "validation", "validation beta", "b"),
        ],
        "test": [
            _record("te1", "test", "training alpha", "a"),
        ],
    }

    with pytest.raises(ValueError, match="Exact-text overlap"):
        validate_domain_splits(splits, "news")


def test_progressive_indices_are_deterministic_and_nested() -> None:
    labels = ["a"] * 100 + ["b"] * 100 + ["c"] * 100
    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]

    first = progressive_indices(labels, fractions, seed=42)
    second = progressive_indices(labels, fractions, seed=42)

    assert first == second

    previous: set[int] = set()
    for fraction in fractions:
        current = set(first[fraction])
        assert previous.issubset(current)
        previous = current

    assert len(first[0.10]) == 30
    assert len(first[1.00]) == 300


def test_progressive_indices_reject_invalid_fractions() -> None:
    with pytest.raises(ValueError, match="Fractions"):
        progressive_indices(["a", "b"], [0.0, 1.0], seed=42)


class TinyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(10, 4)
        self.output = nn.Linear(4, 2)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        return self.output(embedded.mean(dim=1))


def test_final_refit_does_not_consult_validation_data() -> None:
    features = torch.tensor(
        [[1, 2], [2, 3], [4, 5], [5, 6]],
        dtype=torch.long,
    )
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=2,
        shuffle=False,
    )

    config = {
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "max_grad_norm": 1.0,
        "patience": 2,
        "epochs": 5,
    }

    model, selected_epoch, history = _fit(
        TinyClassifier(),
        loader,
        None,
        None,
        ["a", "b"],
        config,
        torch.device("cpu"),
        fixed_epochs=2,
    )

    assert isinstance(model, TinyClassifier)
    assert selected_epoch == 2
    assert len(history) == 2
    assert all("validation_macro_f1" not in item for item in history)
    assert all("training_loss" in item for item in history)


def test_development_loader_does_not_require_or_read_test_partition(
    tmp_path: Path,
) -> None:
    domain_dir = tmp_path / "news"
    domain_dir.mkdir()

    train = [
        _record("tr1", "train", "alpha training", "a"),
        _record("tr2", "train", "beta training", "b"),
    ]
    validation = [
        _record("va1", "validation", "alpha validation", "a"),
        _record("va2", "validation", "beta validation", "b"),
    ]

    for split, records in (("train", train), ("validation", validation)):
        (domain_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    result = read_domain_development_splits(tmp_path, "news")

    assert set(result) == {"train", "validation"}
    assert not (domain_dir / "test.jsonl").exists()


def test_test_partition_is_loaded_separately_after_development(
    tmp_path: Path,
) -> None:
    domain_dir = tmp_path / "news"
    domain_dir.mkdir()

    train = [
        _record("tr1", "train", "alpha training", "a"),
        _record("tr2", "train", "beta training", "b"),
    ]
    validation = [
        _record("va1", "validation", "alpha validation", "a"),
        _record("va2", "validation", "beta validation", "b"),
    ]

    for split, records in (("train", train), ("validation", validation)):
        (domain_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    development = read_domain_development_splits(tmp_path, "news")

    test = [
        _record("te1", "test", "alpha testing", "a"),
        _record("te2", "test", "beta testing", "b"),
    ]
    (domain_dir / "test.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in test),
        encoding="utf-8",
    )

    loaded_test = read_domain_test_split(tmp_path, "news", development)

    assert loaded_test == test


def test_deferred_test_loader_rejects_unknown_test_labels(
    tmp_path: Path,
) -> None:
    domain_dir = tmp_path / "news"
    domain_dir.mkdir()

    train = [
        _record("tr1", "train", "alpha training", "a"),
        _record("tr2", "train", "beta training", "b"),
    ]
    validation = [
        _record("va1", "validation", "alpha validation", "a"),
        _record("va2", "validation", "beta validation", "b"),
    ]

    for split, records in (("train", train), ("validation", validation)):
        (domain_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    development = read_domain_development_splits(tmp_path, "news")
    test = [_record("te1", "test", "unknown testing", "unknown")]
    (domain_dir / "test.jsonl").write_text(
        json.dumps(test[0]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown labels in news/test"):
        read_domain_test_split(tmp_path, "news", development)
