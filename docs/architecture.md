# TopicSense-NLP Architecture

**Project:** TopicSense-NLP
**Task:** Supervised multi-class text classification
**Status:** Experimental implementation complete

## 1. System overview

TopicSense-NLP is a Python-based research project for supervised multi-class text classification. It implements and compares classical machine-learning, neural-network, and transformer-based approaches.

The project supports four dataset workflows:

1. The original 20 Newsgroups benchmark.
2. News article classification.
3. Academic paper classification.
4. Social-media post classification.

The three multi-domain datasets are evaluated independently because their label spaces and data characteristics differ.

The system is organised into reusable Python modules, configuration files, command-line training scripts, experiment outputs, tests, and numbered Jupyter notebooks.

## 2. Architectural principles

The architecture follows these principles:

- **Separation of concerns:** Data preparation, preprocessing, feature extraction, model training, evaluation, and reporting are implemented as distinct responsibilities.
- **Reproducibility:** Experiments use fixed random seeds, configuration files, recorded dataset manifests, and saved outputs.
- **Progressive experimentation:** Models are evaluated at increasing training-data fractions.
- **Validation-based selection:** Validation macro F1 guides model selection and early stopping where applicable.
- **Held-out testing:** Test data is reserved for final evaluation after model selection and refitting.
- **Reusable implementation:** Training workflows are implemented in Python modules and invoked through scripts and notebooks.
- **Traceability:** Results, predictions, confusion matrices, model artifacts, and experiment summaries are stored in structured directories.

## 3. Technology stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Environment and dependency management | uv |
| Data processing | NumPy, pandas |
| Classical machine learning | scikit-learn |
| Neural networks | PyTorch |
| Transformer fine-tuning | Hugging Face Transformers |
| Sentence embeddings | Sentence Transformers |
| Configuration | YAML |
| Interactive experimentation | Jupyter |
| Visualisation | Matplotlib, Seaborn |
| Testing | pytest |
| Code quality | Ruff, mypy |

The exact dependency versions are maintained in the repository's dependency configuration and lock files.

## 4. Repository organisation

The principal repository structure is:

```text
topicsense-nlp/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── results/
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
└── tests/
    └── unit/
```

Generated data, experiment outputs, and model artifacts are organised separately from reusable source code. Some generated files are excluded from ordinary Git tracking, while large model weights are managed using Git LFS.

## 5. Source-code responsibilities

### 5.1 Data

The data modules support dataset loading, validation, preparation, and split management.

The multi-domain datasets are stored under:

```text
data/raw/multidomain/
├── news/
├── academic/
└── social_media/
```

Each domain contains training, validation, and test partitions together with a dataset manifest.

The manifests record dataset provenance, source revisions, split information, class distributions, and file checksums.

### 5.2 Preprocessing

The preprocessing modules provide reusable text-normalisation and token-processing functionality.

The classical and neural workflows use their configured preprocessing pipelines. The transformer workflow preserves the text representation expected by its tokenizer rather than applying the classical stemming and stopword-removal pipeline.

The shared classical preprocessing implementation is located at:

```text
src/topicsense/preprocessing/text.py
```

It includes English stopword removal and Snowball stemming.

### 5.3 Features

The feature modules support the transformations required by classical machine-learning approaches, including text vectorisation and numerical feature representations.

Transformer-based workflows use their respective tokenizers or sentence-embedding models.

### 5.4 Models

The model modules contain reusable model implementations and related functionality.

The project includes:

- Classical machine-learning classifiers.
- TextCNN.
- Bidirectional LSTM.
- Fine-tuned DistilBERT.
- Frozen Sentence Transformer embeddings with Logistic Regression.

### 5.5 Training

The training modules implement the experiment workflows, including progressive training, validation-based selection, final refitting, test evaluation, checkpoint handling, and result persistence.

The multi-domain neural and transformer implementations are:

```text
src/topicsense/training/multidomain_neural.py
src/topicsense/training/multidomain_transformers.py
```

### 5.6 Evaluation

The evaluation modules support classification metrics, classification reports, confusion matrices, and prediction outputs.

The multi-domain experiments report accuracy, precision, recall, macro F1, weighted F1, and per-class performance.

## 6. Multi-domain experiment architecture

### 6.1 Dataset partitions

Each domain has independent training, validation, and test partitions.

| Domain | Training | Validation | Test |
|---|---:|---:|---:|
| News | 96,000 | 24,000 | 7,600 |
| Academic | 3,292 | 412 | 412 |
| Social media | 2,858 | 352 | 1,693 |

The social-media dataset uses a temporal split: training and validation data originate from 2020, while the test data originates from 2021.

### 6.2 Progressive experiment design

Each model family is evaluated using five training fractions:

- 10%
- 25%
- 50%
- 75%
- 100%

The subsets are constructed deterministically and preserve the intended stratified sampling design where applicable.

The multi-domain experiment comprises:

- 75 classical experiments.
- 30 neural-network experiments.
- 30 transformer experiments.

This gives 135 progressive experiments across the three domains.

### 6.3 Model selection and final evaluation

The architecture enforces the following execution sequence:

1. Load the development partitions.
2. Construct the progressive training subsets.
3. Train candidate configurations.
4. Evaluate candidates using validation data.
5. Select the best configuration using validation macro F1.
6. Refit the selected model using the combined training and validation data.
7. Load the held-out test partition for final evaluation.
8. Save metrics, predictions, reports, confusion matrices, and model artifacts.

Test data is not used for vocabulary construction, preprocessing decisions, model selection, hyperparameter tuning, or early stopping.

### 6.4 Classical workflow

The classical workflow compares five classifier configurations per domain across the five training fractions.

The selected configuration is refitted using the combined training and validation data before final test evaluation.

### 6.5 Neural workflow

The neural workflow evaluates TextCNN and BiLSTM across all three domains.

The implementation includes deterministic progressive subsets, validation-based early stopping, final refitting, and held-out test evaluation.

The main configuration and entry point are:

```text
configs/multidomain_neural.yaml
scripts/train_multidomain_neural.py
```

### 6.6 Transformer workflow

The transformer workflow evaluates:

- Fine-tuned DistilBERT.
- Frozen Sentence Transformer embeddings with Logistic Regression.

DistilBERT uses validation-based model selection and final refitting. The frozen embedding workflow generates sentence representations and trains a downstream classifier.

The main configuration and entry point are:

```text
configs/multidomain_transformers.yaml
scripts/train_multidomain_transformers.py
```

## 7. Configuration and execution

Experiment settings are maintained in YAML configuration files rather than being scattered throughout the training scripts.

The principal multi-domain configurations are:

```text
configs/multidomain_neural.yaml
configs/multidomain_transformers.yaml
```

The corresponding scripts provide command-line entry points for the training workflows.

The original 20 Newsgroups benchmark retains its own data preparation, training, evaluation, and notebook workflow. It is documented as a separate benchmark rather than being merged into the three-domain label space.

## 8. Results and artifact organisation

Multi-domain results are organised by domain:

```text
results/multidomain/
├── news/
├── academic/
├── social_media/
└── baseline/
```

The domain-specific result directories contain experiment summaries, metrics, classification reports, confusion matrices, predictions, and progress information.

Saved model artifacts are organised under:

```text
models/multidomain/
```

The original 20 Newsgroups results remain separate from the multi-domain experiment outputs.

Large transformer model weights are tracked using Git LFS. Generated caches and other reproducible or machine-specific files are handled through the repository's ignore rules.

## 9. Notebook architecture

The project retains its seven-notebook sequence. Each notebook has a distinct role in the experimental workflow.

| Notebook | Responsibility |
|---|---|
| `01_data_exploration.ipynb` | Initial dataset exploration and inspection |
| `02_data_preprocessing.ipynb` | Preprocessing, dataset preparation, and split handling |
| `03_classical_ml.ipynb` | Classical machine-learning experiments |
| `04_neural_networks.ipynb` | Neural-network experiments, including the multi-domain workflow |
| `05_transformer_experiments.ipynb` | Transformer and frozen-embedding experiments |
| `06_model_comparison.ipynb` | Model comparison and consolidated performance analysis |
| `07_error_analysis.ipynb` | Classification errors, confusion matrices, and per-class analysis |

The original 20 Newsgroups sections are retained in the relevant notebooks. Multi-domain sections extend the existing notebook structure rather than replacing the original workflow.

The notebooks consume the reusable Python modules and saved experiment outputs. They are not intended to duplicate the complete training implementations.

## 10. Testing and quality assurance

The project uses pytest for automated testing.

Unit tests cover core functionality, including the multi-domain neural and transformer workflows.

The repository also uses Ruff for linting and formatting checks and mypy for static type checking.

The completed implementation passed the full test suite:

- 73 tests passed.
- Ruff checks passed across the repository.

Experiment artifacts were separately audited for completeness, including progressive experiment records, final model artifacts, test prediction counts, classification reports, and confusion-matrix dimensions.

## 11. Reproducibility and integrity

Reproducibility is supported through:

- Fixed random seeds.
- Versioned dataset source revisions.
- Dataset manifests and SHA-256 checksums.
- Recorded split sizes and class distributions.
- Configuration-driven experiments.
- Progressive experiment summaries.
- Saved final model artifacts.
- Automated unit tests.
- Git version control and Git LFS for large model weights.

The repository records the experiment outputs used for the reported results. Reproducing the experiments from scratch may require substantial computational resources, particularly for transformer fine-tuning.

## 12. Architectural limitations

- The three multi-domain datasets have different label spaces and should be interpreted independently.
- The social-media temporal split introduces distribution shift.
- Academic and social-media datasets are smaller than the news dataset.
- Neural and transformer workflows have higher computational requirements than classical models.
- Saved model artifacts and experiment results represent the documented datasets and configurations; they do not guarantee generalisation to new domains.
- The original 20 Newsgroups workflow and the multi-domain experiments are separate experimental tracks.

## 13. Conclusion

TopicSense-NLP uses a modular, configuration-driven architecture to support supervised text classification across news, academic, and social-media domains while retaining its original 20 Newsgroups benchmark.

The separation of data preparation, preprocessing, feature extraction, model training, evaluation, and notebook reporting supports maintainability and reproducibility. Progressive experimentation and validation-based model selection provide a consistent framework for comparing classical, neural, and transformer-based approaches.
