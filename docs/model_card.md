# TopicSense-NLP Model Card

**Project:** TopicSense-NLP
**Task:** Supervised multi-class text classification
**Status:** Experimental models trained and evaluated
**Primary evaluation:** Held-out test sets for three text domains

## 1. Model overview

TopicSense-NLP investigates supervised multi-class text classification across three domains:

- News articles
- Academic papers
- Social-media posts

The project compares five model configurations:

1. Classical machine-learning classifiers using shared text preprocessing and feature extraction.
2. TextCNN neural network.
3. Bidirectional LSTM (BiLSTM) neural network.
4. Fine-tuned DistilBERT.
5. Frozen Sentence Transformer embeddings with a Logistic Regression classifier.

The task is supervised classification: each document is assigned one label from the relevant domain's predefined label set. The project does not perform unsupervised topic discovery.

## 2. Intended use

The models are intended for:

- Research and educational experimentation in multi-domain text classification.
- Comparing classical, neural, and transformer-based approaches.
- Investigating how model performance changes as training data increases.
- Studying classification performance across different document types and label distributions.

The models are experimental baselines. They have not been established as production-ready systems and should not be used as the sole basis for consequential decisions.

## 3. Data used

The experiments use three domain-specific datasets.

| Domain | Training | Validation | Test | Classes |
|---|---:|---:|---:|---:|
| News | 96,000 | 24,000 | 7,600 | 4 |
| Academic | 3,292 | 412 | 412 | 6 |
| Social media | 2,858 | 352 | 1,693 | 6 |
| **Total** | **102,150** | **24,764** | **9,705** | **16 domain-specific labels** |

The labels are defined separately for each domain; this is not a shared 16-class classification task.

Dataset sources:

- News: `fancyzhx/ag_news`
- Academic: `Tiansve/arxiv-cs-subfield`
- Social media: `cardiffnlp/tweet_topic_single`

The dataset card (`docs/dataset_card.md`) documents source revisions, split sizes, class distributions, integrity checks, and licensing considerations.

## 4. Model configurations

### 4.1 Classical machine learning

Classical classifiers use the project's shared text-preprocessing and feature-extraction workflow. Candidate configurations are compared using validation performance. The selected configuration is refitted on the combined training and validation data before final test evaluation.

### 4.2 TextCNN

TextCNN is a convolutional neural network for text classification. It uses tokenised input and a learned vocabulary representation to identify local textual patterns associated with the target classes.

### 4.3 BiLSTM

The BiLSTM model uses bidirectional recurrent layers to represent sequential context from both directions. It is trained using the same progressive data fractions and validation-based model-selection protocol as TextCNN.

### 4.4 Fine-tuned DistilBERT

DistilBERT is fine-tuned for each domain's classification task. The selected training duration is determined using validation performance. The final model is refitted using the combined training and validation data.

### 4.5 Frozen Sentence Transformer embeddings

The frozen Sentence Transformer configuration uses `sentence-transformers/all-MiniLM-L6-v2` to generate document embeddings. The embedding model remains frozen, and a Logistic Regression classifier is trained on the resulting representations.

## 5. Evaluation protocol

The project uses a progressive training design with fractions of:

- 10%
- 25%
- 50%
- 75%
- 100%

The evaluation protocol separates training, model selection, and final testing:

1. Progressive training subsets are drawn from the training partition.
2. Validation data is used for model selection, hyperparameter decisions, and early stopping where applicable.
3. The selected configuration is refitted using the combined training and validation partitions.
4. The held-out test partition is evaluated after final refitting.

Test data is not used for training, preprocessing decisions, vocabulary construction, checkpoint selection, or model selection.

The primary selection metric is validation macro F1. Final test reporting includes accuracy, precision, recall, macro F1, weighted F1, per-class classification metrics, and confusion matrices.

## 6. Final test results

The following table reports the final held-out test accuracy and macro F1 for all 15 domain-model combinations.

| Domain | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| News | Classical Linear SVC | 92.74% | 92.72% |
| News | TextCNN | 90.97% | 90.96% |
| News | BiLSTM | 91.11% | 91.08% |
| News | Fine-tuned DistilBERT | 94.76% | 94.77% |
| News | Frozen Sentence Transformer | 89.63% | 89.62% |
| Academic | Classical Linear SVC | 75.00% | 74.65% |
| Academic | TextCNN | 63.83% | 64.48% |
| Academic | BiLSTM | 62.62% | 62.63% |
| Academic | Fine-tuned DistilBERT | 71.36% | 70.82% |
| Academic | Frozen Sentence Transformer | 73.06% | 72.91% |
| Social media | Classical balanced Logistic Regression | 75.37% | 57.22% |
| Social media | TextCNN | 66.86% | 39.23% |
| Social media | BiLSTM | 63.67% | 37.73% |
| Social media | Fine-tuned DistilBERT | 84.58% | 62.86% |
| Social media | Frozen Sentence Transformer | 82.58% | 62.61% |

Results are rounded to two decimal places. Detailed metrics, per-class reports, confusion matrices, and predictions are stored under `results/multidomain/`.

## 7. Performance interpretation

### News

News classification produces the strongest and most consistent results. Fine-tuned DistilBERT achieves the highest test accuracy and macro F1 among the evaluated configurations. The classical Linear SVC and both neural models also provide strong baselines.

### Academic papers

Academic classification is more challenging than news classification. The classical Linear SVC achieves the highest macro F1 in this domain, while the frozen Sentence Transformer configuration performs competitively. The smaller dataset limits the amount of labelled training information available to the models.

### Social-media posts

Social-media results require particular care when interpreting accuracy. The test set comes from 2021, while the training and validation data come from 2020. This temporal separation introduces distribution shift.

The test set is also imbalanced. The difference between accuracy and macro F1 indicates that performance is not uniform across classes. Fine-tuned DistilBERT achieves the highest macro F1 among the evaluated social-media models, but minority-class performance remains a limitation.

## 8. Limitations and risks

- **Domain dependence:** A model trained for one domain should not be assumed to perform well on another.
- **Dataset size:** The academic and social-media training sets are substantially smaller than the news training set.
- **Class imbalance:** Uneven class distributions can produce high accuracy alongside weaker minority-class performance.
- **Temporal distribution shift:** Social-media language and topic distributions may change over time. The 2021 test set may not represent future data.
- **Label definitions:** Models learn the supplied dataset labels and inherit their scope, ambiguity, and potential annotation limitations.
- **Language coverage:** These experiments do not establish reliable performance on languages or dialects outside the datasets' represented text.
- **Generalisation:** Held-out performance on these datasets does not guarantee performance on other sources, platforms, or time periods.
- **Computational requirements:** Fine-tuning transformer models requires more computational resources than the classical baselines.

## 9. Ethical considerations

Automated text classification can produce incorrect or misleading labels. Predictions should be reviewed when used in research or other applications where classification errors matter.

Social-media text may contain personal, sensitive, or context-dependent information. Users should consider privacy, dataset terms, and the potential consequences of automated classification before deploying these models.

The project does not establish that model predictions are unbiased or suitable for decisions affecting individuals or groups.

## 10. Reproducibility and artifacts

The repository includes:

- Dataset manifests and integrity information.
- Configuration files for the training workflows.
- Training scripts and reusable source modules.
- Progressive experiment summaries.
- Final evaluation metrics and classification reports.
- Confusion matrices and test predictions.
- Saved model artifacts.
- Unit tests and numbered Jupyter notebooks documenting the workflow.

The principal result directories are:

- `results/multidomain/news/`
- `results/multidomain/academic/`
- `results/multidomain/social_media/`

The original 20 Newsgroups experiments remain part of the repository as a separate benchmark workflow. Their results should not be conflated with the multi-domain results documented in this model card.

## 11. Appropriate interpretation

The reported metrics describe performance on the specified held-out test partitions under the documented evaluation protocol. They should not be interpreted as guarantees of real-world performance.

For comparisons across models, macro F1 is particularly informative because it gives equal weight to each class. Accuracy and weighted F1 provide complementary views, especially where class distributions are uneven.

**Overall conclusion:** Fine-tuned DistilBERT provides the strongest results for news and social-media classification, while classical Linear SVC performs best on the academic dataset by macro F1. The results demonstrate that model performance depends on domain, dataset size, label distribution, and temporal characteristics.
