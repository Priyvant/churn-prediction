# %% [markdown]
# # Customer Churn — EDA & Modeling
# This file is written in "notebook cell" style (`# %%` markers).
# Open it in VS Code / Jupyter and each `# %%` block runs as a separate cell.
# You can also just run it top to bottom as a plain script.

# %%
import sys
sys.path.append("../src")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from data_processing import load_data, clean_data, engineer_features, encode_features
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

sns.set_style("whitegrid")

# %% [markdown]
# ## 1. Load and clean data

# %%
df = load_data("../data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df = clean_data(df)
df.head()

# %% [markdown]
# ## 2. Exploratory Data Analysis

# %%
churn_rate = df["Churn"].value_counts(normalize=True) * 100
print(churn_rate)

# %%
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.xticks(rotation=15)
plt.show()

# %%
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True)
plt.title("Tenure Distribution by Churn")
plt.show()

# %%
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.show()

# %% [markdown]
# **Observations:**
# - Month-to-month contracts churn far more than 1-2 year contracts.
# - Customers with low tenure (new customers) churn more.
# - Higher monthly charges are associated with higher churn.

# %% [markdown]
# ## 3. Feature engineering + encoding

# %%
df_fe = engineer_features(df)
df_encoded, encoders = encode_features(df_fe)

X = df_encoded.drop(columns=["Churn"])
y = df_encoded["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# %% [markdown]
# ## 4. Train a Random Forest

# %%
rf = RandomForestClassifier(
    n_estimators=300, max_depth=8, class_weight="balanced", random_state=42
)
rf.fit(X_train, y_train)

# %% [markdown]
# ## 5. Explainability with SHAP

# %%
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test)

# Summary plot: which features push predictions toward churn
shap.summary_plot(shap_values[1], X_test, plot_type="bar")

# %% [markdown]
# The SHAP plot shows which features matter most — typically contract
# type, tenure, and monthly charges dominate. This is far more useful to
# a business stakeholder than a single accuracy number.
