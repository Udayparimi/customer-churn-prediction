# Customer Churn Prediction

**XGBoost AUC 0.84** on Telco dataset (7k customers)

## Models
| Model | AUC |
|-------|-----|
| Logistic | 0.82 |
| Random Forest | 0.84 |
| **XGBoost** | **0.85** |

## Top Churn Drivers
1. Month-to-Month contract (50% churn)
2. Short tenure (<12 months)
3. High monthly charges

## Run it
Open `churn_analysis.ipynb` in Colab + upload Telco CSV

**Live**: [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Udayparimi/customer-churn-prediction/blob/main/churn_analysis.ipynb)
