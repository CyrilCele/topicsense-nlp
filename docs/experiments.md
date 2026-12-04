# TopicSense-NLP — Experiment Documentation

## 1. Overview

TopicSense-NLP investigates supervised multi-class text classification across three domains:

- News articles.
- Academic papers.
- Social-media posts.

The project compares classical machine-learning models, neural-network architectures and transformer-based approaches using progressive training experiments.

The original 20 Newsgroups benchmark is retained as an earlier research component. The multi-domain experiments extend the project to different text types, dataset sizes, label spaces and partitioning strategies.

The task is supervised classification: models learn from labelled documents and predict predefined categories. The project does not perform unsupervised topic modelling.

## 2. Multi-Domain Experimental Datasets

The multi-domain experiments use the following datasets:

| Domain | Dataset | Training | Validation | Test | Classes |
|---|---|---:|---:|---:|---:|
| News | AG News | 96,000 | 24,000 | 7,600 | 4 |
| Academic | arXiv CS Subfield | 3,292 | 412 | 412 | 6 |
| Social media | Tweet Topic Single | 2,858 | 352 | 1,693 | 6 |
| **Total** | | **102,150** | **24,764** | **9,705** | **16 domain-specific classes** |

The news and academic datasets use stratified training-validation partitions. The social-media dataset uses a temporal split, with 2020 training and validation data and a 2021 test partition.

The datasets have different label spaces. Model comparisons are therefore performed within each domain rather than treating the three datasets as one common classification task.

Dataset provenance and partition details are documented in `docs/dataset_card.md`.

## 3. Experimental Design

The multi-domain experiments use five model configurations or architecture families:

1. Classical machine learning.
2. TextCNN.
3. Bidirectional LSTM (BiLSTM).
4. Fine-tuned DistilBERT.
5. Frozen Sentence Transformer embeddings with Logistic Regression.

Each model family is evaluated independently within the news, academic and social-media domains.

### 3.1 Progressive Training Fractions

Experiments progressively increase the amount of available training data.

The training fractions are:

| Fraction | Percentage |
|---|---:|
| 0.10 | 10% |
| 0.25 | 25% |
| 0.50 | 50% |
| 0.75 | 75% |
| 1.00 | 100% |

The progressive experiments investigate how classification performance changes as more labelled training documents become available.

Subsets are constructed deterministically using the configured random seed. Where applicable, stratified sampling preserves class representation.

The validation partition is used to select the most appropriate training fraction and model configuration.

### 3.2 Experiment Counts

The completed progressive experiment coverage is:

| Model family | Experiments per domain | Domains | Total |
|---|---:|---:|---:|
| Classical machine learning | 25 | 3 | 75 |
| Neural networks | 10 | 3 | 30 |
| Transformer-based approaches | 10 | 3 | 30 |
| **Total** | **45** | **3** | **135** |

The classical experiments evaluate five classifier configurations at five training fractions per domain.

The neural experiments evaluate TextCNN and BiLSTM at five training fractions per domain.

The transformer experiments evaluate fine-tuned DistilBERT and frozen sentence embeddings with Logistic Regression at five training fractions per domain.

The final evaluation stage contains 15 model evaluations: five model families across three domains.

## 4. Classical Machine-Learning Experiments

The classical experiments use the shared text-preprocessing and feature-extraction workflow.

The evaluated model configurations include classical probabilistic and linear classification approaches.

The experiments investigate the effects of:

- Training-set size.
- Text preprocessing.
- Feature representation.
- Class imbalance.
- Classifier selection.

The shared preprocessing implementation is maintained in:

`src/topicsense/preprocessing/text.py`

The multi-domain classical experiments use validation macro F1-score to select the final configuration.

The selected model is refitted using the combined training and validation data before its held-out test evaluation.

### 4.1 Selected Classical Results

| Domain | Selected model | Training fraction | Test accuracy | Test macro F1 |
|---|---|---:|---:|---:|
| News | Linear SVC | 100% | 92.74% | 92.72% |
| Academic | Linear SVC | 75% | 75.00% | 74.65% |
| Social media | Balanced Logistic Regression | 100% | 75.37% | 57.22% |

The social-media model uses class weighting to address the imbalanced training distribution.

Its accuracy is substantially higher than its macro F1-score. This difference indicates uneven performance across the six categories, particularly for minority classes.

## 5. Neural-Network Experiments

Two neural-network architectures are evaluated.

### 5.1 TextCNN

TextCNN applies convolutional operations over token representations to identify local textual patterns useful for classification.

### 5.2 Bidirectional LSTM

BiLSTM processes token sequences in both forward and backward directions, allowing contextual information from both directions to contribute to classification.

Both architectures use progressive training fractions and validation-based early stopping.

The selected training duration is used when fitting the final model on the combined training and validation data.

### 5.3 Neural Test Results

| Domain | Architecture | Test accuracy | Test macro F1 |
|---|---|---:|---:|
| News | TextCNN | 90.97% | 90.96% |
| News | BiLSTM | 91.11% | 91.08% |
| Academic | TextCNN | 63.83% | 64.48% |
| Academic | BiLSTM | 62.62% | 62.63% |
| Social media | TextCNN | 66.86% | 39.23% |
| Social media | BiLSTM | 63.67% | 37.73% |

The neural results demonstrate differences across domains.

News classification produces strong results for both architectures. Academic classification is more challenging, while social-media macro F1 remains comparatively low despite higher accuracy.

The social-media results reflect the difficulty of classifying imbalanced categories under a temporally shifted test distribution.

## 6. Transformer Experiments

Two transformer-based approaches are evaluated.

### 6.1 Fine-Tuned DistilBERT

The project uses `distilbert-base-uncased` for supervised multi-class classification.

The pretrained transformer is fine-tuned using the training data. Validation performance supports model selection and early stopping.

The final model is refitted using the combined training and validation data with the selected training duration.

### 6.2 Frozen Sentence Transformer Embeddings

The project uses `sentence-transformers/all-MiniLM-L6-v2` to generate sentence embeddings.

The embedding model remains frozen. Logistic Regression is trained on the resulting document representations.

This approach investigates whether fixed pretrained representations can provide competitive classification performance without fine-tuning the underlying transformer.

### 6.3 Transformer Test Results

| Domain | Model | Test accuracy | Test macro F1 |
|---|---|---:|---:|
| News | DistilBERT | 94.76% | 94.77% |
| News | Frozen embeddings | 89.63% | 89.62% |
| Academic | DistilBERT | 71.36% | 70.82% |
| Academic | Frozen embeddings | 73.06% | 72.91% |
| Social media | DistilBERT | 84.58% | 62.86% |
| Social media | Frozen embeddings | 82.58% | 62.61% |

Fine-tuned DistilBERT achieves the strongest transformer result on news and social media.

Frozen sentence embeddings achieve slightly higher accuracy and macro F1 on academic papers.

The results show that fine-tuning does not necessarily outperform frozen representations in every domain.

## 7. Consolidated Multi-Domain Test Results

The following table consolidates the final held-out test accuracy and macro F1-score across all five model families.

| Domain | Model family | Test accuracy | Test macro F1 |
|---|---|---:|---:|
| News | Classical Linear SVC | 92.74% | 92.72% |
| News | TextCNN | 90.97% | 90.96% |
| News | BiLSTM | 91.11% | 91.08% |
| News | DistilBERT | 94.76% | 94.77% |
| News | Frozen embeddings | 89.63% | 89.62% |
| Academic | Classical Linear SVC | 75.00% | 74.65% |
| Academic | TextCNN | 63.83% | 64.48% |
| Academic | BiLSTM | 62.62% | 62.63% |
| Academic | DistilBERT | 71.36% | 70.82% |
| Academic | Frozen embeddings | 73.06% | 72.91% |
| Social media | Balanced Logistic Regression | 75.37% | 57.22% |
| Social media | TextCNN | 66.86% | 39.23% |
| Social media | BiLSTM | 63.67% | 37.73% |
| Social media | DistilBERT | 84.58% | 62.86% |
| Social media | Frozen embeddings | 82.58% | 62.61% |

### 7.1 Results Interpretation

**News**

DistilBERT achieves the highest held-out test accuracy and macro F1-score. The classical Linear SVC also provides a strong baseline, outperforming both neural architectures and the frozen-embedding approach.

**Academic papers**

The classical Linear SVC achieves the strongest macro F1-score. Frozen sentence embeddings slightly outperform fine-tuned DistilBERT. The neural architectures produce lower results on this dataset.

**Social media**

DistilBERT achieves the strongest test accuracy and macro F1-score among the evaluated approaches. However, the difference between accuracy and macro F1 indicates that performance is not uniform across the six categories.

The social-media test partition comes from 2021, whereas training and validation use 2020 data. Temporal distribution shift and class imbalance are important considerations when interpreting these results.

### 7.2 Interpretation Across Domains

The results do not establish that one architecture is universally superior.

Performance depends on the dataset, label distribution, training-set size, text characteristics and model configuration.

The results support domain-specific model selection rather than assuming that the best model on one dataset will also be the best on another.

## 8. Evaluation Protocol

The project maintains separate roles for training, validation and test data.

### 8.1 Training

Training data is used to fit model parameters.

Progressive experiments use the configured training fractions to investigate the relationship between data quantity and model performance.

### 8.2 Validation

Validation data supports:

- Model selection.
- Training-fraction selection.
- Hyperparameter selection.
- Early stopping.
- Checkpoint selection where applicable.

Macro F1-score is the primary selection metric because it gives equal importance to each class.

### 8.3 Final Refitting

After selection, the final model is fitted using the combined training and validation partitions.

For neural and transformer models, the selected training duration is retained for final refitting.

### 8.4 Held-Out Test Evaluation

The test partition is kept separate from model fitting and selection.

The final test evaluation is performed after the final models have been fitted.

The test data does not influence:

- Vocabulary construction.
- Training subsets.
- Hyperparameter selection.
- Early stopping.
- Checkpoint selection.
- Training-fraction selection.

The test evaluation records the final model performance independently of the validation-based selection process.

## 9. Evaluation Metrics

The project uses the following evaluation measures:

- Accuracy.
- Macro precision.
- Macro recall.
- Macro F1-score.
- Weighted F1-score.
- Per-class precision, recall and F1-score.
- Confusion matrices.

Accuracy measures the proportion of correct predictions.

Macro F1 calculates the F1-score independently for each class and then averages the results equally across classes.

Weighted F1 accounts for the number of true examples in each class.

Per-class metrics and confusion matrices provide additional insight into category-specific strengths and weaknesses.

Macro F1 is particularly important for the imbalanced social-media dataset.

## 10. Experiment Outputs

Experiment outputs are organised under:

`results/multidomain/`

The results include:

- Progressive experiment summaries.
- Experiment progress records.
- Final test metrics.
- Classification reports.
- Confusion matrices.
- Prediction files.
- Model metadata.
- Evaluation summaries.

Model artifacts are maintained under:

`models/multidomain/`

The outputs are separated by domain and model family to support reproducibility and comparative analysis.

The experiment configurations are maintained in:

- `configs/multidomain_neural.yaml`
- `configs/multidomain_transformers.yaml`

The corresponding classical experiment configuration and supporting scripts are maintained in the project configuration and source directories.

## 11. Notebook Sequence

The research is documented through seven sequential notebooks.

| Notebook | Research stage |
|---|---|
| `01_dataset_exploration.ipynb` | Dataset exploration |
| `02_data_preprocessing.ipynb` | Data preparation and preprocessing |
| `03_classical_baselines.ipynb` | Classical machine-learning experiments |
| `04_neural_networks.ipynb` | Neural-network experiments |
| `05_transformer_experiments.ipynb` | Transformer experiments |
| `06_model_comparison.ipynb` | Comparative model evaluation |
| `07_error_analysis.ipynb` | Classification error analysis |

The multi-domain neural workflows are integrated into Notebook 04, and the transformer workflows are integrated into Notebook 05.

Notebook 06 consolidates the multi-domain experimental results while retaining the original 20 Newsgroups comparison material.

Notebook 07 extends error analysis to the multi-domain classification results, including social-media class-level performance and representative prediction errors.

The notebooks document the research workflow; the reusable implementations and experiment runners are maintained in the Python package and scripts.

## 12. Testing and Validation

The completed implementation was checked using automated tests and code-quality checks.

The recorded verification results are:

- `pytest -q`: 73 tests passed.
- `ruff check .`: all checks passed.

The experiment artifacts were also audited for:

- Completed progressive experiments.
- Final model artifacts.
- Expected test prediction counts.
- Per-class evaluation reports.
- Confusion matrix dimensions.
- Test partition support totals.
- Experiment completion status.

These checks support the integrity of the recorded results.

## 13. Original 20 Newsgroups Experiments

The project retains its original 20 Newsgroups research workflow.

The original comparison covered 16 configurations:

| Model family | Configurations |
|---|---:|
| Classical machine learning | 12 |
| Neural networks | 2 |
| Transformer-based approaches | 2 |
| **Total** | **16** |

The strongest recorded validation configuration was Linear SVM with TF-IDF features using full-message text.

Its recorded validation metrics were:

| Metric | Validation result |
|---|---:|
| Accuracy | 91.47% |
| Macro F1-score | 0.9138 |

These are historical validation results from the original 20 Newsgroups workflow. They must not be confused with the multi-domain held-out test results reported in this document.

## 14. Limitations

The experimental findings are subject to several limitations:

- The three domains use different datasets and label spaces.
- Dataset sizes differ substantially.
- The social-media dataset has an imbalanced class distribution.
- The social-media test partition is temporally separated from training and validation.
- Performance may depend on preprocessing and model configuration.
- Neural and transformer architectures have different computational requirements.
- Aggregate metrics do not fully describe class-specific performance.
- Results do not establish generalisation to arbitrary unseen domains.

The results should be interpreted in relation to their individual dataset characteristics and experimental protocols.

## 15. Conclusion

TopicSense-NLP provides a multi-domain experimental framework for supervised multi-class text classification.

The completed research includes 135 progressive experiments across classical machine learning, neural networks and transformer-based approaches, followed by 15 final held-out test evaluations.

The results demonstrate that model performance depends on the characteristics of the domain and dataset. Classical, neural and transformer-based methods each provide competitive results in different settings.

The project combines reproducible dataset preparation, progressive training, validation-based model selection, held-out testing, model comparison and error analysis to support a systematic evaluation of supervised text classification.