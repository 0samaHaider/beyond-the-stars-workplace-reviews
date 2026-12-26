# Beyond the Stars: Sentiment, Topics and Explanations on Workplace Reviews

This project analyses Glassdoor reviews to show employers what employees praise and what they criticise. It has three parts:

1. **Classification:** is a review positive or negative?
2. **Topic analysis:** which of six workplace topics does it praise or criticise?
3. **Explanation:** which words drive the best classifier, and do they include the complaints?

**Research question:** in 4–5 star reviews, do topic analysis and the classifier's explanations draw attention to the same complaints?

**Short answer:** only in part. 53.2% of 4–5 star reviews contain a complaint. The most common one, work/life balance, is the one that the explanations least often treat as negative.

**Authors:** Osama Haider, Victoria Antai Bassey, Meeran
**Course:** Business Intelligence and Big Data Analysis, MS Data Science, University of Milano-Bicocca
**Report:** [reports/TransparentReviews_report.pdf](reports/TransparentReviews_report.pdf)

## Main results

### Classification

| Set | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Validation | Majority class | 0.7328 | 0.4229 |
| Validation | Frozen BERT-Tiny + logistic regression | 0.7848 | 0.7517 |
| Validation | TF-IDF + logistic regression | 0.8791 | 0.8544 |
| Validation | **Fine-tuned BERT-Tiny (selected)** | **0.8967** | **0.8613** |
| Test | Fine-tuned BERT-Tiny | 0.8993 | 0.8556 |

On the test set, the model finds 96.5% of positive reviews and 70.1% of negative ones.

### Topics and explanations

| Topic | Complaint, 1–2 stars | Complaint, 3 stars | Complaint, 4–5 stars | SHAP opposes the positive prediction |
|---|---:|---:|---:|---:|
| Work/life balance | 27.3% | 23.5% | 19.2% | 42.7% |
| Compensation and benefits | 33.9% | 28.9% | 17.8% | 74.2% |
| Career opportunities | 23.5% | 19.0% | 12.4% | 43.5% |
| Senior management | 51.4% | 28.8% | 11.1% | 77.8% |
| Culture and values | 27.7% | 15.0% | 7.4% | 58.9% |
| Diversity and inclusion | 4.8% | 1.8% | 0.8% | 46.7% (30 records) |

- **Topic quality:** checked by hand on 180 sentences, the topic is right in 89.4% and the polarity in 99.4%. On 60 whole reviews, recall is only 0.48 in the cons and 0.36 in the pros, so the real complaint rates may be higher.
- **Explanations:** SHAP highlights 50.0% of 2,828 complaint sentences. Deleting a complaint raises the positive probability in 78.3% of cases, but changes the predicted class in only 0.28%.

## Data

The source is [Glassdoor Job Reviews 2](https://www.kaggle.com/datasets/davidgauthier/glassdoor-job-reviews-2) on Kaggle: 9,901,889 reviews from January 2008 to July 2023. The raw file (about 3.7 GB) is not in this repository.

| Stage | Reviews |
|---|---:|
| Raw file | 9,901,889 |
| After removing invalid ratings and duplicates | 8,972,193 |
| Loaded into MongoDB (three samples, overlaps removed) | 105,701 |
| Labelled set: 1–2 stars negative, 4–5 stars positive | 30,000 |
| Training / validation / test, split by company | 21,092 / 4,210 / 4,698 |

The topic rates use separate samples drawn from the raw file: 20,000 reviews with 1–2 stars, 20,000 with 3 stars and 38,150 with 4–5 stars, with at most 50 reviews per company.

## Repository structure

```text
├── data/
│   ├── mongodb/                 Labelled set exported from MongoDB (JSON Lines)
│   ├── sampled/                 4–5 star sample and the three topic samples
│   ├── predictions/             Topic analysis results
│   └── part3_xai/               Part III datasets, SHAP values and deletion tests
├── models/classification/
│   └── bert_tiny_fine_tuned/    Fine-tuned model and tokenizer
├── notebooks/
│   ├── 01_data_understanding/   01: dataset inspection
│   ├── 02_data_preparation/     02: cleaning, 03: sampling, 04: splitting, MongoDB
│   ├── 03_classification/       05: four classifiers
│   ├── 04_three_star_analysis/  06: scoring of 3-star reviews
│   ├── 05_analysis/             07: topic analysis
│   └── PART3_analysis.ipynb     SHAP explanations and comparison with topics
└── reports/
    ├── topic_analysis/          Part II tables, figures and manual labels
    └── part3_xai/               Part III tables, figures and its own README
```

## Setup

The topic analysis and Part III ran on Python 3.12.10. Everything runs on a CPU.

```bash
git clone https://github.com/0samaHaider/beyond-the-stars-workplace-reviews.git
cd beyond-the-stars-workplace-reviews
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS and Linux. Then install the packages:

```bash
pip install jupyter pandas numpy pyarrow matplotlib seaborn scikit-learn scipy torch transformers sentence-transformers vaderSentiment shap tqdm pymongo kagglehub
```

The exact versions used for Part III are in [part3_software_versions.csv](reports/part3_xai/tables/part3_software_versions.csv).

## How to run

Start each notebook from its own folder, because the paths are relative to it.

### Use the saved files (no raw data needed)

- **`07_topic_analysis.ipynb`** loads the saved topic samples. The first run downloads the `all-MiniLM-L6-v2` model.
- **`PART3_analysis.ipynb`** uses the saved model, topic results and SHAP values.

### Run the full pipeline

Notebook 01 downloads the raw file from Kaggle to `data/raw/all_reviews.csv`. If you already have the file, put it there yourself. Then run the notebooks in this order:

| Order | Notebook | Produces |
|---:|---|---|
| 1 | `01_dataset_inspection` | Raw file and a first look at the data |
| 2 | `02_data_cleaning` | Cleaned dataset |
| 3 | `03_data_sampling` | Labelled, 3-star and 4–5 star samples |
| 4 | `mongodb_integration` | MongoDB collection and the labelled JSON export |
| 5 | `04_data_splitting` | Company-based training, validation and test files |
| 6 | `05_classification` | Four models and the test results |
| 7 | `06_three_star_review_analysis` | Predictions for 3-star reviews |
| 8 | `07_topic_analysis` | Topics, polarity and validation |
| 9 | `PART3_analysis` | SHAP explanations and final comparison |

`mongodb_integration` needs a MongoDB server on `localhost:27017`, or a `MONGODB_URI` environment variable. Change `PROJECT_ROOT` in that notebook to your own folder first.

## Method in brief

- **No label leakage:** the model reads only the title, pros and cons. Ratings, sub-ratings, opinions and company details are left out.
- **No company overlap:** no company appears in more than one of the training, validation and test sets.
- **Topics:** keywords first, then sentence similarity when no keyword matches (cosine of at least 0.50, or 0.55 for diversity and inclusion). A topic in the pros is praise, and a topic in the cons is a complaint.
- **Explanations:** SHAP Partition Explainer on 2,500 reviews of 4–5 stars that contain a complaint and are predicted positive. The results are tested by deleting each complaint.
- **Random seed:** 42 for sampling and splitting.

## Reproducibility notes

- The cleaned dataset and the split files are not in the repository. Notebooks 01–04 recreate them from the raw file.
- Notebook 06 also needs `three_star_manual_review_sample_labeled.csv`, which is not in the repository. Without it, the notebook stops at section 7, after the predictions but before they are saved.
- Fine-tuning does not fix a PyTorch seed, so a new training run can give slightly different scores. The saved model is the one used in the report.
- The random-split company-overlap test and the classifier results by topic, both in the report, are not in the notebooks yet.
- Do not overwrite the manual labels: `topic_validation_sentences.csv` and `topic_validation_reviews.csv` in `reports/topic_analysis/`, and `manual_validation_100.csv` in `reports/part3_xai/tables/`.

## Limitations

- Labels come from star ratings, not from human judgement.
- The classifier misses about 30% of negative test reviews, and its margin over TF-IDF is small (0.0069 Macro-F1).
- The manual labels come from one annotator, so there is no agreement score.
- The explanations cover only short 4–5 star reviews that the model predicts as positive.
- The results do not show what causes dissatisfaction.

## AI assistance

Claude (Anthropic) helped check the report's numbers against the code, prepare the LaTeX and flow chart, and draft the slides and this README.

## References

- Devlin et al. (2019), *BERT*, NAACL-HLT.
- Lundberg and Lee (2017), *A unified approach to interpreting model predictions*, NeurIPS.
- Pedregosa et al. (2011), *Scikit-learn*, JMLR 12.
