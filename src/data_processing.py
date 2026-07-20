"""
data_processing.py

Handles loading, cleaning, and feature engineering for the
Telco Customer Churn dataset.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV file."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data types and handle missing/blank values."""
    df = df.copy()

    # TotalCharges is read as object because of blank strings for new customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # customerID is not useful for modeling
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create a few extra features that help the model."""
    df = df.copy()

    # Average monthly spend across the customer's lifetime
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    # Bucket tenure into ranges — easier for tree models to split on
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 60, 100],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5yr+"],
    )

    return df


def encode_features(df: pd.DataFrame, target_col: str = "Churn"):
    """Label-encode all categorical columns. Returns encoded df and encoders."""
    df = df.copy()
    encoders = {}

    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    categorical_cols += [c for c in df.select_dtypes(include="category").columns]

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders


def prepare_dataset(path: str, target_col: str = "Churn"):
    """Full pipeline: load -> clean -> engineer -> encode."""
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)
    df, encoders = encode_features(df, target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    return X, y, encoders
