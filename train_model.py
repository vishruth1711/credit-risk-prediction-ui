import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

# -----------------------------------
# 1. Load Dataset
# -----------------------------------

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

columns = [
    "Status", "Duration", "CreditHistory", "Purpose", "CreditAmount",
    "Savings", "Employment", "InstallmentRate", "PersonalStatusSex",
    "OtherDebtors", "Residence", "Property", "Age", "OtherInstallmentPlans",
    "Housing", "ExistingCredits", "Job", "Dependents", "Telephone",
    "ForeignWorker", "Target"
]

data = pd.read_csv(url, sep=' ', names=columns)

# Convert target: 1=Good, 2=Bad → 1/0
data["Target"] = data["Target"].map({1: 1, 2: 0})

# -----------------------------------
# 2. Feature Engineering
# -----------------------------------

# Extract Gender safely
data["Gender"] = data["PersonalStatusSex"].apply(
    lambda x: "Male" if x in ["A91", "A93", "A94"] else "Female"
)

data = data.drop(columns=["PersonalStatusSex"])

# Separate features and target
X = data.drop("Target", axis=1)
y = data["Target"]

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include="object").columns.tolist()
numerical_cols = X.select_dtypes(include=["int64"]).columns.tolist()

# -----------------------------------
# 3. Preprocessing Pipeline
# -----------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# -----------------------------------
# 4. Model + Pipeline
# -----------------------------------

model = XGBClassifier(
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# -----------------------------------
# 5. Train-Test Split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------------
# 6. Hyperparameter Tuning
# -----------------------------------

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 5],
    "model__learning_rate": [0.05, 0.1]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring="roc_auc",
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# -----------------------------------
# 7. Evaluation
# -----------------------------------

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# -----------------------------------
# 8. Save Model
# -----------------------------------

joblib.dump(best_model, "credit_risk_model.pkl")

print("Model saved successfully as credit_risk_model.pkl")