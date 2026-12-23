# Telecom churn | Who should a retention team contact?

[Open in Colab](https://colab.research.google.com/github/Udayparimi/customer-churn-prediction/blob/codex/analytics-evaluation/Customer_Churn_Prediction.ipynb) · [View notebook](Customer_Churn_Prediction.ipynb)

Compare logistic regression, random forest and XGBoost on the same unseen customers. Then estimate how many churners a team could reach if it could contact only 5%, 10% or 20% of accounts.

## Run the analysis

1. Place the IBM Telco Customer Churn sample `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the working directory. In Colab, upload it with the Files panel.
2. Run all cells in order. The first cell installs the Python packages.
3. Read `model_comparison.csv` for ROC AUC, recall and average precision. Open `outreach.csv` to compare contact budgets.

## Interpret the simulation

A lift of 2 means the contacted group has twice the churn rate of the full test set. The simulation ranks held-out customers by a fixed logistic regression model. Class weighting changes the scores, so use them for ranking only. This analysis cannot tell us whether contacting someone would prevent churn.

The notebook drops incomplete records, reserves a stratified 20% test sample and learns scaling and categories on training rows only. Earlier results used a different preprocessing procedure. Run the revised analysis for comparable scores.

`churn_kpis.csv` and `churn_by_segment.csv` summarize the test set. Keep `churn_holdout.csv` local because it contains customer-level data.

## Check the analysis

After installing the dependencies, run `python test_evaluation.py`. It trains all three classifiers on synthetic data and verifies that exports contain only held-out accounts.
