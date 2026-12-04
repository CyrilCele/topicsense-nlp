# TopicSense-NLP

**Reproducible research on supervised multi-class text classification across news, academic, and social-media domains.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 1. Overview

TopicSense-NLP is a reproducible natural language processing research project investigating supervised multi-class text classification.

The project compares classical machine-learning models, neural networks, and transformer-based approaches across three text domains:

- News articles
- Academic papers
- Social-media posts

It also retains the original 20 Newsgroups benchmark as a separate experimental workflow.

The research investigates how model architecture, text representation, preprocessing, training-data size, and domain characteristics affect classification performance.

The project combines reusable Python modules, configuration-driven training workflows, progressive experiments, evaluation pipelines, and sequential Jupyter notebooks.

**Task clarification:** Despite the project's name, the implemented task is supervised multi-class text classification, not unsupervised topic modeling.

## 2. Research Objectives

- Explore and prepare labelled text datasets from different domains.
- Establish classical machine-learning baselines.
- Evaluate neural-network approaches to text classification.
- Investigate transformer fine-tuning and frozen sentence representations.
- Compare model performance across different training-data fractions.
- Evaluate generalisation using separate held-out test partitions.
- Investigate the effects of class imbalance and temporal distribution shift.
- Analyse classification errors and per-class performance.
- Maintain reproducible data processing, experiment configurations, and evaluation outputs.

## 3. Datasets

### 3.1 Multi-domain datasets

The primary multi-domain experiments use three independently labelled datasets.

| Dataset | Training | Validation | Test | Classes |
|:---|---:|---:|---:|---:|
| News articles | 96,000 | 24,000 | 7,600 | 4 |
| Academic papers | 3,292 | 412 | 412 | 6 |
| Social-media posts | 2,858 | 352 | 1,693 | 6 |
| **Total** | **102,150** | **24,764** | **9,705** | **16 domain-specific labels** |

The datasets contain 136,619 documents in total.

The label spaces are domain-specific. The project does not treat these datasets as a single shared 16-class classification problem.

**Dataset sources:**

| Domain | Source |
|:---|:---|
| News | [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) |
| Academic | [arxiv-cs-subfield](https://huggingface.co/datasets/Tiansve/arxiv-cs-subfield) |
| Social media | [tweet_topic_single](https://huggingface.co/datasets/cardiffnlp/tweet_topic_single) |

The social-media dataset uses a temporal split: training and validation documents originate from 2020, while the held-out test documents originate from 2021. This allows the experiments to examine performance under temporal distribution shift.

Dataset provenance, source revisions, class distributions, split information, checksums, and licensing considerations are documented in `docs/dataset_card.md`.

### 3.2 Original 20 Newsgroups benchmark

The original 20 Newsgroups workflow is retained as a separate benchmark.

| Dataset characteristic | Value |
|:---|---:|
| Number of documents | 18,846 |
| Number of classes | 20 |
| Original training documents | 11,314 |
| Original test documents | 7,532 |
| Development training documents | 9,042 |
| Validation documents | 2,262 |

The development pool contains 11,304 documents after excluding 10 contaminated records from the original training partition.

The original official test partition remains unchanged at 7,532 documents. For the clean-test sensitivity evaluation, 13 implicated records are excluded, leaving 7,519 evaluation documents.

The original training and test partitions are preserved. Model development and comparison use the training and validation partitions, keeping the official test partition separate from model selection.

## 4. Models and Experiments

The multi-domain experiments compare five model configurations.

### 4.1 Classical machine learning

Classical classifiers use the shared text-preprocessing and feature-extraction workflow.

The experiments compare five classifier configurations across five progressive training fractions.

### 4.2 Neural networks

- TextCNN
- Bidirectional LSTM (BiLSTM)

### 4.3 Transformer-based approaches

- Fine-tuned DistilBERT
- Frozen Sentence Transformer embeddings with Logistic Regression

The frozen embedding approach uses `sentence-transformers/all-MiniLM-L6-v2`.

### 4.4 Progressive experimentation

Experiments use the following training fractions:

- 10%
- 25%
- 50%
- 75%
- 100%

Across the three domains, the project completed:

| Experiment family | Progressive experiments |
|:---|---:|
| Classical machine learning | 75 |
| Neural networks | 30 |
| Transformers | 30 |
| **Total** | **135** |

This represents 45 progressive experiments per domain across the three model families.

## 5. Evaluation Methodology

The evaluation protocol separates model training, validation-based selection, final refitting, and held-out testing.

1. Progressive training subsets are constructed from the training partition.
2. Candidate models are evaluated using validation data.
3. Validation macro F1 is used as the primary model-selection metric.
4. The selected configuration is refitted using the combined training and validation partitions.
5. The held-out test partition is evaluated after final refitting.

Test data is not used for model selection, preprocessing decisions, vocabulary construction, hyperparameter tuning, or early stopping.

The final evaluation reports:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Per-class classification metrics
- Confusion matrices

## 6. Multi-domain Results

The following table summarises final held-out test performance.

| Domain | Model | Accuracy | Macro F1 |
|:---|:---|---:|---:|
| News | Classical Linear SVC | 92.74% | 92.72% |
| News | TextCNN | 90.97% | 90.96% |
| News | BiLSTM | 91.11% | 91.08% |
| News | Fine-tuned DistilBERT | **94.76%** | **94.77%** |
| News | Frozen Sentence Transformer | 89.63% | 89.62% |
| Academic | Classical Linear SVC | **75.00%** | **74.65%** |
| Academic | TextCNN | 63.83% | 64.48% |
| Academic | BiLSTM | 62.62% | 62.63% |
| Academic | Fine-tuned DistilBERT | 71.36% | 70.82% |
| Academic | Frozen Sentence Transformer | 73.06% | 72.91% |
| Social media | Balanced Logistic Regression | 75.37% | 57.22% |
| Social media | TextCNN | 66.86% | 39.23% |
| Social media | BiLSTM | 63.67% | 37.73% |
| Social media | Fine-tuned DistilBERT | **84.58%** | **62.86%** |
| Social media | Frozen Sentence Transformer | 82.58% | 62.61% |

### 6.1 Key findings

**News articles:** Fine-tuned DistilBERT achieves the strongest overall performance, with 94.76% accuracy and 94.77% macro F1. Classical Linear SVC also provides a strong baseline.

**Academic papers:** Classical Linear SVC achieves the highest macro F1 at 74.65%. The frozen Sentence Transformer configuration performs competitively, demonstrating that frozen representations can provide a useful alternative to fine-tuning.

**Social-media posts:** Fine-tuned DistilBERT achieves the highest macro F1 at 62.86%. The difference between accuracy and macro F1 highlights the impact of class imbalance and uneven per-class performance. The temporal separation between 2020 development data and 2021 test data also introduces distribution shift.

Detailed metrics, classification reports, predictions, and confusion matrices are stored under `results/multidomain/`.

## 7. Original 20 Newsgroups Benchmark Results

The original benchmark investigates classical, neural, and transformer-based approaches using its own experimental configurations.

The strongest recorded validation configuration is **Linear SVM with TF-IDF features using full-message text**.

| Metric | Validation result |
|:---|---:|
| Accuracy | 91.47% |
| Macro F1-score | 0.9138 |

These are validation results, not official test-set results. They are reported separately from the multi-domain held-out test results.

## 8. Repository Structure

```text
topicsense-nlp/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── docs/
│   ├── architecture.md
│   ├── dataset_card.md
│   ├── experiments.md
│   ├── methodology.md
│   └── model_card.md
├── models/
│   └── multidomain/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_classical_ml.ipynb
│   ├── 04_neural_networks.ipynb
│   ├── 05_transformer_experiments.ipynb
│   ├── 06_model_comparison.ipynb
│   └── 07_error_analysis.ipynb
├── results/
│   └── multidomain/
│       ├── news/
│       ├── academic/
│       ├── social_media/
│       └── baseline/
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
│   └── unit/
├── .gitattributes
├── .gitignore
├── LICENSE
├── pyproject.toml
└── uv.lock
```

## 9. Technology Stack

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

## 10. Getting Started

### 10.1 Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

### 10.2 Installation

Clone the repository:

```bash
git clone https://github.com/CyrilCele/topicsense-nlp.git
cd topicsense-nlp
```

Install the project and its dependency groups:

```bash
uv sync --all-groups
```

### 10.3 Original 20 Newsgroups data preparation

The following commands belong to the original 20 Newsgroups workflow:

```bash
uv run python scripts/download_data.py
uv run python scripts/validate_data.py
uv run python scripts/analyze_leakage.py
uv run python scripts/build_contamination_manifests.py
```

Notebook 02 generates the development split manifests required by subsequent original benchmark experiments.

### 10.4 Multi-domain experiments

The multi-domain datasets, configurations, experiment outputs, and model artifacts are organised separately from the original benchmark.

The primary configuration files are:

```text
configs/multidomain_neural.yaml
configs/multidomain_transformers.yaml
```

The corresponding training entry points are:

```text
scripts/train_multidomain_neural.py
scripts/train_multidomain_transformers.py
```

To inspect the available command-line options before running a workflow:

```bash
uv run python scripts/train_multidomain_neural.py --help
uv run python scripts/train_multidomain_transformers.py --help
```

**Note:** Re-running the training workflows can require substantial computational resources, particularly for transformer fine-tuning. The committed experiment results and model artifacts can be inspected without retraining.

### 10.5 Run the notebooks

Start JupyterLab:

```bash
uv run jupyter lab
```

Open the seven notebooks in numerical order, beginning with dataset exploration.

The notebooks document the original benchmark and the multi-domain experimental workflow. Notebook 04 and Notebook 05 contain the neural and transformer experiment integrations, while Notebooks 06 and 07 provide consolidated comparison and error analysis.

### 10.6 Run tests

Run the complete test suite:

```bash
uv run pytest
```

### 10.7 Run code-quality checks

```bash
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy src scripts
```

## 11. Results and Reproducibility

The repository contains the source code, configurations, experiment records, evaluation outputs, and saved model artifacts used by the completed multi-domain experiments.

Reproducibility is supported through:

- Version-controlled source code and configuration files.
- The `uv.lock` dependency lock file.
- Dataset manifests and source revision information.
- Recorded split sizes and class distributions.
- SHA-256 checksums.
- Fixed random seeds.
- Progressive experiment summaries.
- Saved evaluation metrics and predictions.
- Unit tests and sequential research notebooks.

Large model-weight files are managed using Git LFS. Local caches and machine-specific files are excluded through `.gitignore`.

Re-running the complete experiments may require significant computation and access to the original dataset sources.

## 12. Documentation

Additional project documentation is available in `docs/`:

| Document | Description |
|:---|:---|
| `architecture.md` | Software architecture, modules, workflows, and repository organisation |
| `dataset_card.md` | Dataset provenance, composition, splits, integrity, and limitations |
| `methodology.md` | Experimental design, preprocessing, model selection, and evaluation protocol |
| `experiments.md` | Progressive experiments, results, comparisons, and analysis |
| `model_card.md` | Model configurations, intended uses, performance, and limitations |

## 13. Limitations and Responsible Use

Model performance varies by domain, dataset size, class distribution, and temporal characteristics.

The social-media experiments demonstrate that accuracy alone can obscure weak performance on minority classes. Macro F1 and per-class metrics are therefore important when interpreting results.

The academic and social-media datasets are smaller than the news dataset, and the social-media test partition introduces temporal distribution shift.

The models are experimental research artefacts, not validated production systems. Their predictions should not be treated as authoritative without appropriate evaluation and human oversight.

Dataset licensing conditions are separate from the repository's software licence. Consult `docs/dataset_card.md` and the original dataset sources before redistributing dataset content or using it in other contexts.

## 14. License

The project source code is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

Dataset and pretrained-model terms may differ from the project's software licence. Users are responsible for reviewing the applicable source terms.

---

## 15. Author

**Nkululeko Cyril Cele**

- GitHub: [@CyrilCele](https://github.com/CyrilCele)
- Project: [TopicSense-NLP](https://github.com/CyrilCele/topicsense-nlp)

TopicSense-NLP is an academic and professional portfolio project demonstrating supervised natural language processing, classical machine learning, deep learning, transformer architectures, systematic model evaluation, error analysis, and reproducible experimentation.

---

**TopicSense-NLP — Research rigor. Reproducible engineering. Measurable intelligence.**