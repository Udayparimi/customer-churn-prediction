# Telecom churn | Who should a retention team contact?

[Open in Colab](https://colab.research.google.com/github/Udayparimi/customer-churn-prediction/blob/codex/analytics-evaluation/Customer_Churn_Prediction.ipynb) · [View notebook](Customer_Churn_Prediction.ipynb)

Compare logistic regression, random forest and XGBoost on the same unseen customers. Then estimate how many churners a team could reach if it could contact only 5%, 10% or 20% of accounts.

**For a retention analyst** · A list of **141 contacts** contained **102 of the 374** holdout churners. That is 72.3% precision, 27.3% recall and 2.72× lift at the 10% budget.

![Logistic regression leads at 0.831 ROC AUC, followed by XGBoost and random forest](docs/review/comparison.svg)

## Run the analysis

1. Place the IBM Telco Customer Churn sample `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the working directory. In Colab, upload it with the Files panel.
2. Run all cells in order. The first cell installs the Python packages.
3. Read `model_comparison.csv` for ROC AUC, recall and average precision. Open `outreach.csv` to compare contact budgets.

## Interpret the simulation

A lift of 2 means the contacted group has twice the churn rate of the full test set. The simulation ranks held-out customers by a fixed logistic regression model. Class weighting changes the scores, so use them for ranking only. This analysis cannot tell us whether contacting someone would prevent churn.

The notebook drops incomplete records, reserves a stratified 20% test sample and learns scaling and categories on training rows only.

`churn_kpis.csv` and `churn_by_segment.csv` summarize the test set. Customer scores and identifiers stay in memory. Use only approved sample data and keep notebook outputs private.

## Model comparison

| Model | ROC AUC | Recall | Average precision |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.831 | 0.799 | 0.605 |
| XGBoost | 0.805 | 0.626 | 0.594 |
| Random forest | 0.788 | 0.599 | 0.540 |

Classifier recall uses the classifier decision rule. Budget recall uses only the top-ranked contacts. The source is a customer snapshot with a churn label. No future time window is inferred. A useful next test is to freeze the model and validate on a later cohort before running a randomized outreach trial.

## Check the analysis

After installing the dependencies, run `python test_evaluation.py`. It trains all three classifiers on synthetic data and verifies that exports contain only held-out accounts.

## Reproduced sample run

With Python 3.12 and the pinned packages, the [IBM public sample](https://github.com/IBM/watsonx-ai-samples/blob/master/cpd4.5/data/customer_churn/WA_FnUseC_TelcoCustomerChurn.csv) supplied 7,043 rows. Save it under the filename above. After cleaning, 7,032 remained and 1,407 customers were held out. Logistic regression reached 0.831 ROC AUC, random forest 0.788 and XGBoost 0.805. At a 10% outreach budget the logistic ranking captured 102 of 374 observed churners from 141 contacts. This is retrospective ranking performance. It does not measure retention caused by outreach.

## Reproduce locally

Use Python 3.12 with a fresh virtual environment and activate it before installing. Run from a scratch copy of the repository because repeated runs replace CSV exports. Place the public input beside the notebook. Run all cells in order.

```sh
python -m pip install -r requirements.txt
python test_evaluation.py
python -m pip install jupyterlab
python -m jupyterlab
```

The synthetic test checks evaluation logic independently of a full public-data run. Keep input files, row-level outputs and executed notebook cells out of commits. No database, hosted login or server backup is required for this offline workflow.

### Media and license

The comparison graphic is original and uses aggregate results from the cited sample. Follow the dataset provider’s access and reuse terms. Dependencies retain their own licenses. No standalone project license is included. Ask the author before redistribution.
