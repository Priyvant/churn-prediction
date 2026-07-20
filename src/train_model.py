"""
train_model.py

Trains and compares a Logistic Regression baseline against a Random
Forest classifier, then saves the best model to disk.

Run with: python src/train_model.py
"""

import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)

from data_processing import prepare_dataset

DATA_PATH = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_DIR = "models"


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print(f"\n--- {name} ---")
    print("Precision:", round(precision_score(y_test, preds), 3))
    print("Recall:   ", round(recall_score(y_test, preds), 3))
    print("F1 score: ", round(f1_score(y_test, preds), 3))
    print("ROC-AUC:  ", round(roc_auc_score(y_test, probs), 3))
    print(classification_report(y_test, preds))


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Couldn't find {DATA_PATH}. Download the Telco Customer Churn "
            "dataset from Kaggle and place it in the data/ folder."
        )

    os.makedirs(MODEL_DIR, exist_ok=True)

    X, y, encoders = prepare_dataset(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Baseline model
    log_reg = LogisticRegression(max_iter=1000, class_weight="balanced")
    log_reg.fit(X_train, y_train)
    evaluate("Logistic Regression", log_reg, X_test, y_test)

    # Stronger model
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
    )
    rf.fit(X_train, y_train)
    evaluate("Random Forest", rf, X_test, y_test)

    # Save the better-performing model (Random Forest here) + encoders
    joblib.dump(rf, os.path.join(MODEL_DIR, "churn_model.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))
    joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "feature_columns.pkl"))

    print(f"\nModel saved to {MODEL_DIR}/churn_model.pkl")


if __name__ == "__main__":
    main()
