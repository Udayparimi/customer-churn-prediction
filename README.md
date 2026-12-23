# Telecom churn | Who should a retention team contact?

[Open in Colab](https://colab.research.google.com/github/Udayparimi/customer-churn-prediction/blob/codex/analytics-evaluation/Customer_Churn_Prediction.ipynb) · [View notebook](Customer_Churn_Prediction.ipynb)

Compare logistic regression, random forest and XGBoost on the same unseen customers. Then estimate how many churners a team could reach if it could contact only 5%, 10% or 20% of accounts.

## Run the analysis

1. Place the IBM Telco Customer Churn sample `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the working directory. In Colab, upload it with the Files panel.
2. Run all cells in order. The first cell installs the Python packages.
3. Read `model_comparison.csv` for ROC AUC, recall and average precision. Open `outreach.csv` to compare contact budgets.

## Interpret the simulation

A lift of 2 means the contacted group has twice the churn rate of the full test set. The simulation ranks held-out customers by a fixed logistic regression model. Class weighting changes the scores, so use them for ranking only. This analysis cannot tell us whether contacting someone would prevent churn.

The notebook drops incomplete records, reserves a stratified 20% test sample and learns scaling and categories on training rows only.

`churn_kpis.csv` and `churn_by_segment.csv` summarize the test set. Customer scores and identifiers stay in memory. Use only approved sample data and keep notebook outputs private.

## Check the analysis

After installing the dependencies, run `python test_evaluation.py`. It trains all three classifiers on synthetic data and verifies that exports contain only held-out accounts.

## Reproduced sample run

With Python 3.12 and the pinned packages, the [IBM public sample](https://github.com/IBM/watsonx-ai-samples/blob/master/cpd4.5/data/customer_churn/WA_FnUseC_TelcoCustomerChurn.csv) supplied 7,043 rows. Save it under the filename above. After cleaning, 1,407 customers were held out. Logistic regression reached 0.831 ROC AUC, random forest 0.788 and XGBoost 0.805. At a 10% outreach budget the logistic ranking captured 102 of 374 observed churners from 141 contacts. This is retrospective ranking performance. It does not measure retention caused by outreach.

## Local checks

Use a clean Python 3.12 environment. Install the direct dependencies with `python -m pip install -r requirements.txt`. Run `python test_evaluation.py` for a synthetic regression test. Use a separate working directory for full notebook runs because exports replace files with the same names. Only use public samples in shared notebooks. Keep local data, generated CSV files and notebook cell outputs out of Git.
