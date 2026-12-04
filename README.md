
# Beyond the Stars: Do Classifier Explanations Surface Complaints in Highly Rated Workplace Reviews?

## Business Intelligence and Big Data Analysis

### Project Overview

This project investigates whether topic analysis and machine learning model explanations identify the same recurring workplace complaints in highly rated Glassdoor reviews.

The main objective is to understand whether employee complaints can still be found in reviews with positive overall ratings (4–5 stars), and whether different analytical approaches highlight similar workplace issues.

### Research Question

**Among 4–5-star Glassdoor reviews, how often do topic analysis and the best classifier's explanations surface each recurring workplace complaint, and do they draw attention to the same issues?**

### Project Objectives

The project is divided into three main parts:

**Part 1 — Data Preparation and Classification**
- Inspect and understand the Glassdoor dataset.
- Clean and prepare review data.
- Create sentiment labels:
  - 1–2 stars: Negative
  - 4–5 stars: Positive
  - 3 stars: Excluded from classifier training.
- Develop and evaluate multiple classification models.
- Select the best-performing classifier.
- Analyse three-star reviews separately.

**Part 2 — Topic and Polarity Analysis**
- Identify recurring workplace topics in employee reviews.
- Analyse the polarity of each identified topic.
- Distinguish between praised, criticised, and mixed workplace aspects.
- Compare topic patterns across different rating groups.
- Validate topic assignments and polarity results.

**Part 3 — Explainable AI and Comparison**
- Apply explainability techniques to the selected classifier.
- Identify which words and phrases influence model predictions.
- Examine whether explanations surface workplace complaints in highly rated reviews.
- Compare classifier explanations with topic-analysis results.
- Identify agreements, disagreements, and recurring patterns.

### Dataset

The project uses the Glassdoor employee-review dataset containing approximately 9.9 million reviews.

The original dataset includes information such as:

- Overall rating
- Review title
- Pros
- Cons
- Company information
- Job title
- Review date
- Recommendation indicators
- Sub-ratings

The main textual inputs used for analysis are:

- `title`
- `pros`
- `cons`

The original dataset is not included in this repository because of its size.

### Methodology

#### 1. Sentiment Classification

Reviews are grouped into two classes:

| Overall Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 4–5 stars | Positive |
| 3 stars | Separate analysis |

The following approaches will be investigated:

1. Majority-class baseline
2. TF-IDF with Logistic Regression
3. Frozen pretrained encoder with a classifier
4. Fine-tuned pretrained encoder

Model performance will be evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Confusion matrix

#### 2. Three-Star Review Analysis

Three-star reviews will be excluded from model training and analysed separately.

The selected classifier will be used to score these reviews. Reviews will then be grouped into probability bands for further inspection and manual auditing.

#### 3. Workplace Topic Analysis

The initial workplace topics are:

1. Career opportunities
2. Compensation and benefits
3. Senior management
4. Work-life balance
5. Culture and values
6. Diversity and inclusion

Topic assignment will be performed at sentence level using keyword matching and semantic similarity.

Topic polarity will be classified as:

- **Praised:** Topic appears in positive review content.
- **Criticised:** Topic appears in negative review content.
- **Mixed:** Both praise and criticism are present.

#### 4. Explainability

Explainability techniques such as LIME and SHAP will be investigated to understand which textual features influence the selected classifier's predictions.

The analysis will focus on held-out 4–5-star reviews.

#### 5. Final Comparison

The final analysis will compare:

- Workplace complaints identified through topic analysis.
- Workplace complaints surfaced through classifier explanations.

The comparison will examine which topics are identified by both approaches, which are identified by only one approach, and where the approaches disagree.

### Repository Structure

```text
beyond-the-stars-workplace-reviews/
│
├── README.md
├── .gitignore
├── requirements.txt
│
├── configs/
│   └── project_config.yaml
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   ├── 01_data_understanding/
│   ├── 02_data_preparation/
│   ├── 03_classification/
│   ├── 04_three_star_analysis/
│   ├── 05_topic_analysis/
│   ├── 06_explainability/
│   └── 07_comparison/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── analysis/
│   └── visualization/
│
├── reports/
│   ├── figures/
│   ├── tables/
│   └── results/
│
├── tests/
└── logs/
```

### Technologies and Libraries

The project will primarily use Python and the following libraries:

- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn
- **Deep learning and NLP:** PyTorch, Transformers
- **Text processing:** NLTK, spaCy
- **Semantic similarity:** Sentence Transformers
- **Explainability:** LIME, SHAP
- **Visualisation:** Matplotlib, Seaborn
- **Data storage:** MongoDB / PyMongo
- **Development:** Jupyter Notebook

Additional libraries may be introduced depending on the experiments.

### Getting Started

#### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/beyond-the-stars-workplace-reviews.git

cd beyond-the-stars-workplace-reviews
```

#### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

#### 3. Install dependencies

```bash
pip install -r requirements.txt
```

#### 4. Prepare the dataset

Place the original dataset in:

```text
data/raw/
```

Expected filename:

```text
all_reviews.csv
```

#### 5. Start working

Open the project in Jupyter Notebook or JupyterLab and begin with the notebooks in the following order:

1. Data Understanding
2. Data Preparation
3. Classification
4. Three-Star Analysis
5. Topic Analysis
6. Explainability
7. Final Comparison

### Important Experimental Considerations

- Use company-level splitting to avoid company overlap between training, validation, and test datasets.
- Keep three-star reviews separate from classifier training and evaluation.
- Avoid rating-related and other label-leaking features in model inputs.
- Use fixed random seeds where appropriate.
- Document experimental settings and model configurations.
- Report actual experimental results rather than assumed or estimated findings.

### Project Status

**Currently in the setup and data-understanding phase.**

Experimental results, visualisations, and final conclusions will be added as the project progresses.

---

**Course:** Business Intelligence and Big Data Analysis  
**Project:** Beyond the Stars  
**Language:** Python