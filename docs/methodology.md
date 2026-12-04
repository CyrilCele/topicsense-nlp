# Methodology

## 1. Research objective

TopicSense-NLP investigates supervised multi-class text classification across three different text domains:

- News articles
- Academic papers
- Social-media posts

The objective is to compare classical machine-learning, neural-network, and transformer-based approaches under a consistent experimental protocol. The project also investigates how performance changes as progressively larger portions of the available training data are used.

Although the original project includes a 20 Newsgroups benchmark, the multi-domain experiments extend the evaluation to distinct datasets with different label spaces, document characteristics, class distributions, and dataset sizes.

This is a supervised classification task: each document is associated with an existing category label, and models learn to predict those labels.

## 2. Dataset selection and preparation

### 2.1 Data sources

Three datasets were selected to represent the target domains:

| Domain | Dataset source | Number of classes |
|---|---|---:|
| News | AG News | 4 |
| Academic | arXiv CS subfield dataset | 6 |
| Social media | CardiffNLP Tweet Topic Single | 6 |

The datasets are maintained as separate classification tasks. Their labels are domain-specific and are not combined into a shared 16-class prediction problem.

The original 20 Newsgroups dataset remains part of the project's historical benchmark workflow.

### 2.2 Dataset partitions

Each multi-domain dataset is organised into training, validation, and test partitions.

| Domain | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| News | 96,000 | 24,000 | 7,600 | 127,600 |
| Academic | 3,292 | 412 | 412 | 4,116 |
| Social media | 2,858 | 352 | 1,693 | 4,903 |
| **Total** | **102,150** | **24,764** | **9,705** | **136,619** |

News and academic data use stratified partitions. The social-media dataset retains its temporal structure: training and validation data come from 2020, while the test data comes from 2021. This provides an evaluation under temporal distribution shift rather than a random split of the same period.

The source dataset revisions, retrieval information, class counts, partition sizes, and SHA-256 checksums are recorded in the domain-specific manifests under `data/raw/multidomain/`.

### 2.3 Data integrity and leakage prevention

Data preparation and validation check the following:

- Required document text and labels are present.
- Partition records have valid identifiers where identifiers are available.
- Source records do not overlap across partitions by identifier.
- Exact document text does not overlap across partitions.
- Class distributions and partition sizes agree with the recorded manifests.
- Dataset checksums support reproducibility and integrity verification.

The manifests and validation procedures provide traceability between the source datasets and the prepared experimental partitions.

## 3. Text preprocessing

Preprocessing is configured according to the model family because classical and neural approaches do not necessarily require identical input transformations.

### 3.1 Classical machine-learning preprocessing

The classical workflow applies the shared text-preprocessing pipeline, including:

1. Text normalisation and lowercasing.
2. Stopword removal.
3. Stemming using NLTK's Snowball Stemmer.
4. Feature extraction from the processed text.

The stopword list uses scikit-learn's English stopword collection. The resulting text features are supplied to the classical classifiers.

### 3.2 Neural-network preprocessing

The neural workflow uses a vocabulary-based representation. Its configuration specifies lowercasing, stopword removal, and stemming, together with a vocabulary limit of 30,000 tokens, a minimum token frequency of two, and a maximum sequence length of 256 tokens.

Text is converted into token sequences and padded or truncated to the configured sequence length for model input.

### 3.3 Transformer preprocessing

Transformer experiments use the model-specific tokenizer and preserve the full message text. The configured transformer sequence length is 128 tokens.

The transformer workflow does not apply the classical stemming and stopword-removal transformations. This preserves the input expected by the pretrained transformer tokenizer.

## 4. Model families

Five model configurations are evaluated in each domain.

### 4.1 Classical machine learning

The classical experiments compare five classifier configurations using the shared text feature-extraction workflow. The candidate models are evaluated progressively, and the best configuration is selected using validation macro-F1.

The final selected classifier is refitted using the combined training and validation data before evaluation on the held-out test partition.

### 4.2 TextCNN

TextCNN applies convolutional filters over token representations to learn local patterns that are useful for document classification.

The model is trained using the configured vocabulary and sequence-length settings. Validation macro-F1 is used to monitor performance and determine the selected training duration.

### 4.3 Bidirectional LSTM

The Bidirectional Long Short-Term Memory network processes token sequences in both forward and backward directions. This enables the model to use contextual information from both sides of a sequence.

The model follows the same progressive training and validation-selection protocol as TextCNN.

### 4.4 Fine-tuned DistilBERT

DistilBERT is fine-tuned for each domain-specific classification task. The experiments use the `distilbert-base-uncased` pretrained model and its corresponding tokenizer.

The configured maximum sequence length is 128 tokens. Training uses a learning rate of 2e-5, weight decay of 0.01, and a maximum of two epochs per progressive experiment. Validation macro-F1 is used for model selection.

### 4.5 Frozen sentence-transformer embeddings

The frozen embedding approach uses `sentence-transformers/all-MiniLM-L6-v2` to generate document representations. The pretrained encoder remains frozen, and a Logistic Regression classifier is trained on the resulting embeddings.

This approach evaluates the usefulness of pretrained sentence representations without fine-tuning the encoder on the target dataset.

## 5. Progressive training experiments

Each model family is evaluated using five training-data fractions:

- 10%
- 25%
- 50%
- 75%
- 100%

The fractions are generated from the training partition. Where applicable, deterministic stratified sampling is used to preserve class representation.

For each domain:

- Five classical classifier configurations are evaluated at each of the five fractions.
- TextCNN and BiLSTM are each evaluated at all five fractions.
- DistilBERT and frozen sentence-transformer embeddings are each evaluated at all five fractions.

This produces 45 progressive experiments per domain and 135 across the three domains:

| Model group | Experiments per domain | Experiments across three domains |
|---|---:|---:|
| Classical machine learning | 25 | 75 |
| Neural networks | 10 | 30 |
| Transformers and sentence embeddings | 10 | 30 |
| **Total** | **45** | **135** |

The purpose of progressive evaluation is to examine how model performance changes as more labelled training data becomes available.

## 6. Validation and model selection

The validation partition is used for model selection and is kept separate from the final test evaluation.

Validation macro-F1 is the primary selection metric because it gives equal weight to each class, making it useful when class distributions are imbalanced.

Depending on the model family, validation results guide:

- Selection of the training-data fraction.
- Selection of the classical classifier configuration.
- Neural-network early stopping and selected training duration.
- Transformer training duration and model selection.

Accuracy is retained as a secondary measure and may be used as a tie-breaker where specified by the experiment implementation.

The validation partition is not used as the final test set.

## 7. Final refitting and held-out test evaluation

After model selection, the selected configuration is refitted using the combined training and validation partitions.

For neural models, the selected training duration is used during the final refit. For DistilBERT, the selected epoch count is used for the final training run rather than selecting checkpoints using the held-out test data.

The test partition is loaded for final evaluation only after model selection and final refitting have been completed.

The test data does not influence:

- Training-data fraction selection.
- Vocabulary construction or feature selection.
- Hyperparameter selection.
- Early stopping or checkpoint selection.
- Final model configuration selection.

This separation is intended to provide an unbiased estimate of generalisation to the held-out test partition, subject to the characteristics and limitations of each source dataset.

## 8. Evaluation metrics

The final evaluation reports multiple complementary metrics.

### 8.1 Accuracy

Accuracy is the proportion of correctly classified test documents.

### 8.2 Precision

Precision measures the proportion of predicted examples for a class that belong to that class.

### 8.3 Recall

Recall measures the proportion of actual examples of a class that are correctly identified.

### 8.4 Macro-F1

Macro-F1 is the unweighted mean of the F1 scores across classes. It gives each class equal importance and is particularly informative when class distributions are imbalanced.

### 8.5 Weighted-F1

Weighted-F1 averages class F1 scores using each class's support as its weight. It reflects performance while accounting for the distribution of test examples.

### 8.6 Per-class reports and confusion matrices

Per-class precision, recall, F1, and support are retained to identify differences in performance between categories. Confusion matrices provide a further view of which categories are most frequently confused.

All final model comparisons use the same domain-specific held-out test partition.

## 9. Experiment tracking and reproducibility

The project uses a fixed random seed of 42 where deterministic sampling and model configuration permit it.

Experiment configurations are stored in YAML files:

- `configs/multidomain_neural.yaml`
- `configs/multidomain_transformers.yaml`

The experiment scripts are:

- `scripts/train_multidomain_neural.py`
- `scripts/train_multidomain_transformers.py`

The corresponding training implementations are maintained under `src/topicsense/training/`.

Progress records, experiment summaries, evaluation metrics, classification reports, confusion matrices, predictions, and model artifacts are saved under the `results/` and `models/` directories.

The transformer workflow also records experiment fingerprints and progress information to support safe resumption and prevent completed experiments from being needlessly repeated.

The original 20 Newsgroups workflow remains available in the earlier notebooks and associated project components.

## 10. Notebook workflow

The project retains a seven-notebook sequence:

1. `01_data_exploration.ipynb` — initial data exploration.
2. `02_preprocessing.ipynb` — preprocessing and development-data preparation.
3. `03_classical_models.ipynb` — classical machine-learning experiments.
4. `04_neural_networks.ipynb` — neural-network experiments, including the multi-domain workflow.
5. `05_transformer_experiments.ipynb` — transformer and frozen-embedding experiments.
6. `06_model_comparison.ipynb` — model comparison across the original benchmark and multi-domain experiments.
7. `07_error_analysis.ipynb` — error analysis and per-class performance inspection.

The notebooks preserve the original project structure while integrating the additional multi-domain experiments.

## 11. Methodological limitations

The datasets differ substantially in size, label definitions, class balance, and text characteristics. Consequently, results should primarily be interpreted within each domain rather than as a direct ranking of datasets.

The academic dataset is considerably smaller than the news dataset. Its test metrics may therefore be more sensitive to individual classification errors.

The social-media test partition comes from a later year than the training and validation partitions. Its results reflect both classification difficulty and temporal distribution shift. In particular, accuracy and macro-F1 can tell different stories when the test distribution is imbalanced.

The pretrained transformer models also differ in computational cost and training requirements from the classical and neural approaches. Their results should be interpreted alongside those practical considerations.

Finally, dataset source licensing and redistribution conditions must be checked against the original dataset terms before redistributing source records or derived data.

## 12. Summary

The methodology combines three-domain supervised text classification, progressive training-data evaluation, validation-based model selection, final refitting, and held-out test evaluation.

The consistent separation of training, validation, and test data supports fairer comparisons between model families. Reporting accuracy alongside macro-F1, weighted-F1, per-class metrics, and confusion matrices provides a more complete assessment of performance across domains with different class distributions.