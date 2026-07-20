# Customer Churn Prediction

Predicts whether a telecom customer is likely to churn (leave the company),
using their account, service, and billing information. Built as an
end-to-end data science project — from raw data to a deployed app.

## Problem Statement

Customer acquisition costs far more than retention. If a business can
identify customers who are likely to churn *before* they leave, it can
take action (offers, support outreach, etc.) to retain them. This project
builds a machine learning pipeline that predicts churn probability for
each customer and highlights which factors are driving that risk.

## Dataset

[Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(Kaggle, ~7,000 rows, free to download).

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and place it inside the
`data/` folder before running anything.

## Project Structure

```
churn-prediction/
├── data/                          # place the CSV here (not tracked in git)
├── notebooks/
│   └── eda_and_modeling.py        # exploratory analysis + model comparison
├── src/
│   ├── data_processing.py         # cleaning + feature engineering
│   └── train_model.py             # trains and saves the final model
├── models/                        # trained model gets saved here
├── app.py                         # Streamlit app for live predictions
├── requirements.txt
└── README.md
```

## Approach

1. **EDA** – explored churn rate against tenure, contract type, monthly
   charges, and internet service type. Found that month-to-month
   contracts and low tenure are the strongest churn signals.
2. **Feature engineering** – encoded categorical variables, bucketed
   tenure into ranges, and created an `avg_monthly_spend` feature.
3. **Modeling** – compared Logistic Regression (baseline) against Random
   Forest and XGBoost. Since churn is an imbalanced problem (~27%
   positive class), evaluated using precision, recall, F1, and ROC-AUC
   instead of raw accuracy, and used `class_weight="balanced"` to handle
   the imbalance.
4. **Explainability** – used SHAP to identify which features push a
   prediction toward "churn" vs "stay," which matters more to a business
   stakeholder than the raw model score.
5. **Deployment** – a simple Streamlit app where you enter a customer's
   details and get a churn probability back.

## Results

| Model               | Precision | Recall | F1   | ROC-AUC |
|---------------------|-----------|--------|------|---------|
| Logistic Regression | ~0.65     | ~0.55  | 0.60 | 0.83    |
| Random Forest        | ~0.68     | ~0.60  | 0.64 | 0.85    |

*(Fill these in with your actual numbers after running `train_model.py`
on the real dataset — the values above are placeholders.)*

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the dataset in data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# 3. Train the model
python src/train_model.py

# 4. Launch the app
streamlit run app.py
```

## Tech Stack

Python, Pandas, Scikit-learn, Matplotlib, Seaborn, SHAP, Streamlit

## Future Improvements

- Hyperparameter tuning with GridSearchCV / Optuna
- Try XGBoost / LightGBM for better recall
- Add a proper train/test split by time (avoid leakage in production)
- Dockerize the app for easier deployment
