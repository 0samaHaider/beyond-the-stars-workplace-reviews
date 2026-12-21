# Part III - Explainable AI Analysis

## Research Objective

Investigate whether explanations of positive workplace
review classifications adequately surface employee
complaints identified through independent topic analysis.

## Main Notebook

notebooks/PART3_analysis.ipynb

## Required Input Files

- data/mongodb/labelled_classification_sample.json
- data/sampled/high_rated_complaint_sample.parquet
- data/predictions/topic_analysis/high_rated_complaint_sample/part3_sentence_topics.parquet
- data/predictions/topic_analysis/high_rated_complaint_sample/part3_review_topics.parquet
- data/predictions/topic_analysis/high_rated_complaint_sample/part3_review_flags.parquet

## Trained Classifier

The original fine-tuned BERT-Tiny classifier from Part I
is stored in:

models/classification/bert_tiny_fine_tuned/

The directory contains the model weights, configuration
and tokenizer files.

No additional classifier training is required for Part III.

## Software Environment

The software versions used for the analysis are recorded in:

reports/part3_xai/tables/part3_software_versions.csv

Experiment settings, random seeds and the model
fingerprint are recorded in:

reports/part3_xai/tables/part3_experiment_settings.json

## Execution Workflow

Open PART3_analysis.ipynb from the notebooks directory.

The notebook performs the following stages:

1. Data loading and leakage prevention.
2. Model input reconstruction and truncation checks.
3. Classification and stratified review sampling.
4. SHAP explanation generation.
5. Complaint matching and salience analysis.
6. Deletion and controlled deletion experiments.
7. Explanation stability evaluation.
8. Influential-word and topic comparison.
9. Unseen-company robustness evaluation.
10. Human complaint validation.
11. Employer recommendations and conclusions.

Saved explanations and checkpoints allow completed
SHAP computations to be reused.

## Generated Outputs

data/part3_xai/datasets/
    Selected datasets, predictions and analysis samples.

data/part3_xai/explanations/
    SHAP contributions, complaint mappings and
    deletion experiment results.

reports/part3_xai/tables/
    Evaluation results, human validation, software
    versions and experiment settings.

reports/part3_xai/figures/
    Visualisations generated during the analysis.

## Manual Validation

The original human annotations are stored in:

reports/part3_xai/tables/manual_validation_100.csv

Their corresponding explanation records are stored in:

reports/part3_xai/tables/validation_shap_reference.csv

These files must be preserved and must not be overwritten.

## Reproducibility Limitations

Random seeds and experiment parameters are recorded.
Minor numerical differences may occur across software
versions, hardware and execution environments.
