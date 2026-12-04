# TopicSense-NLP — Dataset Card

**Project:** TopicSense-NLP
**Task:** Supervised multi-class text classification
**Project version:** 1.0.0

## 1. Dataset Overview

TopicSense-NLP investigates supervised text classification across four dataset sources:

1. 20 Newsgroups — historical Usenet discussions and the original benchmark.
2. AG News — news article classification.
3. arXiv CS Subfield — academic research-paper classification.
4. Tweet Topic Single — social-media topic classification.

The multi-domain experiments use the three latter datasets to evaluate generalisation across different types of text. The original 20 Newsgroups experiments remain part of the project's earlier research workflow.

This is a supervised classification project. Documents are assigned to predefined labels; the experiments do not perform unsupervised topic discovery.

## 2. Multi-Domain Dataset Summary

| Domain | Source dataset | Training | Validation | Test | Classes |
|---|---|---:|---:|---:|---:|
| News | AG News | 96,000 | 24,000 | 7,600 | 4 |
| Academic | arXiv CS Subfield | 3,292 | 412 | 412 | 6 |
| Social media | Tweet Topic Single | 2,858 | 352 | 1,693 | 6 |
| **Total** | | **102,150** | **24,764** | **9,705** | **16 domain-specific classes** |

The class labels are specific to each domain. The 16 labels must not be interpreted as one shared classification label space.

## 3. Dataset Sources and Provenance

The multi-domain datasets were retrieved from Hugging Face Hub repositories. The manifests record the repository, source revision, retrieval timestamp, partition information and SHA-256 checksums.

| Domain | Hugging Face repository | Pinned revision |
|---|---|---|
| News | `fancyzhx/ag_news` | `eb185aade064a813bc0b7f42de02595523103ca4` |
| Academic | `Tiansve/arxiv-cs-subfield` | `0c6d64894d3bc8af596af86883081b63ac3caf01` |
| Social media | `cardiffnlp/tweet_topic_single` | `87b7a0d1c402dbb481db649569c556d9aa27ac05` |

The source manifests are stored at:

- `data/raw/multidomain/news/manifest.json`
- `data/raw/multidomain/academic/manifest.json`
- `data/raw/multidomain/social_media/manifest.json`

The manifests identify the retrieval time as 30 November 2026 and record random seed 42.

### 3.1 News

The news dataset is AG News, retrieved from `fancyzhx/ag_news`.

The four labels are:

- `Business`
- `Sci/Tech`
- `Sports`
- `World`

The train and validation partitions contain 24,000 and 6,000 documents per class, respectively. The test partition contains 1,900 documents per class.

### 3.2 Academic Papers

The academic dataset is `Tiansve/arxiv-cs-subfield`.

The six labels are:

- `ai_general`
- `cl_nlp`
- `cv_vision`
- `ir_retrieval`
- `lg_ml`
- `stat_ml`

The dataset contains approximately balanced class distributions across its training, validation and test partitions.

### 3.3 Social Media

The social-media dataset is `cardiffnlp/tweet_topic_single`.

The six labels are:

- `arts_&_culture`
- `business_&_entrepreneurs`
- `daily_life`
- `pop_culture`
- `science_&_technology`
- `sports_&_gaming`

The class distribution is imbalanced. In particular, the training data has substantially fewer examples for arts and culture, business and entrepreneurs, and science and technology than for pop culture and sports and gaming.

## 4. Partitioning Strategy

The multi-domain datasets use two partitioning strategies.

### 4.1 Stratified Partitions

News and academic data use a stratified training-validation split alongside the source test partition.

| Domain | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| News | 96,000 | 24,000 | 7,600 | 127,600 |
| Academic | 3,292 | 412 | 412 | 4,116 |

Stratification preserves the class distribution across partitions as closely as possible.

### 4.2 Temporal Partitions

Social-media data uses a temporal partition policy:

| Partition | Source split | Documents |
|---|---|---:|
| Training | `train_2020` | 2,858 |
| Validation | `validation_2020` | 352 |
| Test | `test_2021` | 1,693 |

The 2021 test partition is later than the 2020 development partitions. This design provides an evaluation under temporal distribution shift rather than a random stratified split.

The difference in time period and class distribution must be considered when interpreting social-media test results.

## 5. Data Integrity

The three multi-domain manifests record the following integrity checks:

| Domain | Cross-split source-ID overlap | Cross-split exact-text overlap |
|---|---:|---:|
| News | 0 | 0 |
| Academic | 0 | 0 |
| Social media | 0 | 0 |

These checks indicate that no source-ID or exact-text overlap was detected between the partitions under the recorded checks.

Each manifest also records the SHA-256 checksum of its train, validation and test JSONL files. These checksums support verification of the prepared dataset files.

The JSONL records use text and label fields. Social-media records additionally use an ID field. The news and academic manifests do not specify a source ID field.

No text preprocessing is applied during dataset acquisition. Preprocessing is performed by the experiment pipelines according to their configurations.

## 6. Original 20 Newsgroups Benchmark

The original project workflow also uses the 20 Newsgroups dataset.

It contains 18,846 documents across 20 newsgroup categories:

| Partition | Documents |
|---|---:|
| Original training | 11,314 |
| Official test | 7,532 |
| Total | 18,846 |

The original training partition is decontaminated and divided into 9,042 development-training documents and 2,262 validation documents. Ten records are excluded from the original training partition during decontamination.

A separate clean-test sensitivity evaluation excludes 13 implicated records from the unchanged official test partition, producing a 7,519-document sensitivity subset.

These 20 Newsgroups partitions and sensitivity results belong to the original benchmark workflow. They are distinct from the three multi-domain datasets.

## 7. Data Storage

The multi-domain data is organised as follows:

```text
data/
└── raw/
    └── multidomain/
        ├── news/
        │   ├── manifest.json
        │   ├── train.jsonl
        │   ├── validation.jsonl
        │   └── test.jsonl
        ├── academic/
        │   ├── manifest.json
        │   ├── train.jsonl
        │   ├── validation.jsonl
        │   └── test.jsonl
        └── social_media/
            ├── manifest.json
            ├── train.jsonl
            ├── validation.jsonl
            └── test.jsonl
```

Generated datasets, model checkpoints, reports and evaluation outputs are maintained locally and are not necessarily distributed with the repository.

## 8. Licensing and Redistribution

Dataset availability on Hugging Face does not by itself establish unrestricted redistribution rights.

The source manifests record these licensing qualifications:

- **AG News:** Verify the original AG News terms before redistribution.
- **arXiv CS Subfield:** Hugging Face metadata reports CC-BY-4.0, while the dataset card also describes non-commercial research-use conditions. Review the source terms and reconcile these statements before redistribution.
- **Tweet Topic Single:** Hugging Face metadata reports `other`; exact redistribution terms require verification.

Users should consult the source repositories and original dataset terms before redistributing dataset contents or using them for purposes beyond the documented research.

## 9. Intended Uses

The datasets support:

- Supervised multi-class text classification.
- News article categorisation.
- Academic paper classification.
- Social-media topic classification.
- Comparison of classical machine-learning models.
- Neural text classification.
- Transformer fine-tuning and frozen-embedding approaches.
- Progressive training-size experiments.
- Cross-domain analysis of classification behaviour.
- Classification error analysis.

## 10. Limitations

The datasets have different sizes, label spaces, class distributions and partitioning strategies. Their results should therefore be interpreted within each domain rather than as a direct comparison of identical classification tasks.

Additional limitations include:

- The news dataset contains four predefined categories and does not represent every type of news content.
- The academic dataset covers selected computer-science subfields rather than the full range of academic research.
- The social-media dataset is imbalanced and uses a temporally later test partition.
- Social-media language, vocabulary and topic distributions may change over time.
- Dataset labels may not capture every reasonable interpretation of a document.
- Performance on these datasets does not establish generalisation to all unseen domains or languages.
- Dataset licensing and redistribution conditions require source-level review.

The original 20 Newsgroups dataset additionally represents historical Usenet discussions rather than contemporary online communication.

## 11. Ethical Considerations

The datasets contain text documents, including user-generated social-media content. They are used for topic classification research.

Predictions should not be treated as assessments of an author's identity, personal characteristics, beliefs or intentions. Dataset use should respect the source terms, privacy expectations and applicable requirements.

## 12. Reproducibility

Reproducibility is supported through:

- Pinned source repository revisions.
- Dataset manifests.
- Recorded retrieval timestamps.
- Partition counts and class distributions.
- SHA-256 file checksums.
- Recorded random seed.
- Explicit experiment configurations.
- Separate training, validation and test partitions.

The manifests provide a record of the dataset versions and partition characteristics used by the multi-domain experiments.

## 13. Summary

TopicSense-NLP combines its original 20 Newsgroups benchmark with three multi-domain datasets covering news, academic papers and social media.

The multi-domain datasets contain 136,619 documents in total, including 102,150 training documents, 24,764 validation documents and 9,705 test documents.

Their documented provenance, partitioning, integrity checks and limitations provide the foundation for the project's progressive supervised classification experiments.
