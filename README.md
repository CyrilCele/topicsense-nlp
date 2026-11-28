# TopicSense-NLP

**Reproducible research on supervised multi-class text classification using the 20 Newsgroups dataset.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 1. Overview

TopicSense-NLP is a reproducible natural language processing research project investigating supervised text classification. It compares classical machine-learning models, neural networks, and transformer-based approaches on the 20 Newsgroups dataset.

The project examines how model architecture, text representation, and preprocessing choices affect multi-class classification performance. Experiments are organised into Jupyter notebooks, with reusable functionality implemented in a Python package.

## 2. Research Objectives

- Explore and validate the 20 Newsgroups dataset.
- Establish classical machine-learning baselines.
- Evaluate neural-network approaches to text classification.
- Investigate transformer-based representations and fine-tuning.
- Compare model performance using consistent evaluation metrics.
- Examine classification errors and identify patterns in model performance.
- Maintain reproducible data processing and experiment organisation.

## 3. Dataset

The project uses the **20 Newsgroups dataset**, a collection of newsgroup documents organised into 20 topic categories.

| Dataset characteristic | Value |
|:---|---:|
| Number of documents | 18,846 |
| Number of classes | 20 |
| Original training documents | 11,314 |
| Original test documents | 7,532 |
| Development training documents | 9,042 |
| Validation documents | 2,262 |

The development pool contains 11,304 documents after excluding 10 contaminated records from the original training partition. The resulting development split contains 9,042 training and 2,262 validation documents.

The original official test partition remains unchanged at 7,532 documents. For the clean-test sensitivity evaluation, 13 implicated records are excluded, leaving 7,519 evaluation documents.

The original training and test partitions are preserved. Model development and comparison use the training and validation partitions. The official test partition is kept separate from model selection.

Dataset preprocessing and split information are maintained under `data/`.

## 4. Models and Experiments

The experiments investigate three model families.

### 4.1 Classical Machine Learning

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine

These models are evaluated using Bag-of-Words and TF-IDF representations, with experiments considering full-message and message-body text.

### 4.2 Neural Networks

- TextCNN
- Bidirectional LSTM (BiLSTM)

### 4.3 Transformer-Based Approaches

- Fine-tuned DistilBERT
- Frozen Sentence Transformer embeddings with Logistic Regression

The experiments compare 16 configurations across the three model families.

## 5. Evaluation

Model performance is assessed using standard multi-class classification metrics:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrices
- Class-level classification reports

The validation set is used for model comparison and error analysis. Validation results must not be interpreted as performance on the untouched official test set.

The strongest validation configuration recorded in the experiments is **Linear SVM with TF-IDF features using full-message text**, achieving:

| Metric | Validation result |
|:---|---:|
| Accuracy | 91.47% |
| Macro F1-score | 0.9138 |

These figures are validation results, not official test-set results.

## 6. Repository Structure

```text
topicsense-nlp/
├── configs/
├── data/
├── docs/
├── notebooks/
├── scripts/
├── src/
│   └── topicsense/
│       ├── data/
│       ├── evaluation/
│       ├── features/
│       ├── models/
│       │   ├── classical/
│       │   └── neural/
│       ├── preprocessing/
│       └── training/
├── tests/
├── .gitignore
├── pyproject.toml
├── README.md
└── uv.lock
```

## 7. Technology Stack

| Technology | Purpose |
|:---|:---|
| Python 3.12 | Primary programming language |
| uv | Dependency and environment management |
| NumPy | Numerical computing |
| pandas | Data manipulation |
| scikit-learn | Classical machine learning and evaluation |
| PyTorch | Neural-network modelling |
| Hugging Face Transformers | Transformer architectures and fine-tuning |
| Sentence Transformers | Sentence embeddings |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| JupyterLab | Interactive research notebooks |
| pytest | Automated testing |
| Ruff | Linting and code formatting |
| mypy | Static type checking |

## 8. Getting Started

### 8.1 Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

### 8.2 Installation

Clone the repository:

```bash
git clone https://github.com/CyrilCele/topicsense-nlp.git
cd topicsense-nlp
```

Install the project and its dependency groups:

```bash
uv sync --all-groups
```

### 8.3 Reproduce Dataset Preparation

Run these commands before opening the notebooks:

```bash
uv run python scripts/download_data.py
uv run python scripts/validate_data.py
uv run python scripts/analyze_leakage.py
uv run python scripts/build_contamination_manifests.py
```

Notebook 02 generates the development split manifests required by subsequent experiments.

Generated datasets, reports, model checkpoints, and evaluation outputs are stored locally and are not distributed with the repository.

### 8.4 Run the Notebooks

Start JupyterLab:

```bash
uv run jupyter lab
```

Open the notebooks in numerical order, beginning with dataset exploration.

### 8.5 Run Tests

```bash
uv run pytest
```

### 8.5 Run Code-Quality Checks

```bash
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy src scripts
```

## 9. Reproducibility

The project uses configuration files, version-controlled dependency specifications, organised dataset partitions, reusable Python modules, and sequential research notebooks to support reproducibility.

The `uv.lock` file records the resolved dependency versions. Experiment configurations are maintained in `configs/`, while reusable implementation code is maintained in `src/topicsense/`.

## 10. License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 11. Author

**Nkululeko Cyril Cele**

- GitHub: [@CyrilCele](https://github.com/CyrilCele)
- Project: [TopicSense-NLP](https://github.com/CyrilCele/topicsense-nlp)

TopicSense-NLP is an academic and professional portfolio project demonstrating supervised natural language processing, classical machine learning, deep learning, transformer architectures, systematic model evaluation, error analysis, and reproducible experimentation.

---

**TopicSense-NLP — Research rigor. Reproducible engineering. Measurable intelligence.**