"""
train_models.py
----------------
Trains all 5 required classification models on the Breast Cancer Wisconsin
(Diagnostic) dataset (UCI ML Repository / sklearn.datasets.load_breast_cancer),
evaluates them, and saves:

  - Each trained model as a .pkl file inside model/
  - The fitted StandardScaler as model/scaler.pkl
  - The held-out test split as test_data.csv (project root) for use by app.py
  - A metrics summary as model/model_results.csv

Run this once (from the project-folder directory) before launching the
Streamlit app:

    python model/train_models.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                              recall_score, f1_score, matthews_corrcoef)

RANDOM_STATE = 42

# Resolve paths relative to this file so the script works regardless of the
# working directory it's launched from.
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
MODEL_DIR = THIS_DIR


def main():
    # -----------------------------------------------------------
    # 1. Load dataset (569 instances, 30 features, binary target)
    # -----------------------------------------------------------
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df.rename(columns={"target": "diagnosis"}, inplace=True)

    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"]

    # -----------------------------------------------------------
    # 2. Train/test split + scaling
    # -----------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save the untouched test split (features + true label) so app.py and
    # the grader can run predictions/metrics without retraining anything.
    test_df = X_test.copy()
    test_df.insert(0, "diagnosis", y_test.values)
    test_df.to_csv(os.path.join(PROJECT_ROOT, "test_data.csv"), index=False)

    # -----------------------------------------------------------
    # 3. Define the 5 required models
    # -----------------------------------------------------------
    models = {
        "logistic_regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        "decision_tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "naive_bayes": GaussianNB(),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }

    needs_scaling = {"logistic_regression", "knn"}

    # -----------------------------------------------------------
    # 4. Train, evaluate, and save each model
    # -----------------------------------------------------------
    results = []

    for key, model in models.items():
        Xtr, Xte = (X_train_scaled, X_test_scaled) if key in needs_scaling else (X_train, X_test)

        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_proba = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") \
            else model.decision_function(Xte)

        results.append({
            "Model": key,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "AUC Score": round(roc_auc_score(y_test, y_proba), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1 Score": round(f1_score(y_test, y_pred), 4),
            "MCC Score": round(matthews_corrcoef(y_test, y_pred), 4),
        })

        joblib.dump(model, os.path.join(MODEL_DIR, f"{key}.pkl"))
        print(f"Saved model/{key}.pkl")

    # Save the fitted scaler (needed at inference time for LR & KNN)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print("Saved model/scaler.pkl")

    # Save feature column order (needed to align uploaded CSVs correctly)
    joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "feature_columns.pkl"))
    print("Saved model/feature_columns.pkl")

    results_df = pd.DataFrame(results).set_index("Model")
    results_df.to_csv(os.path.join(MODEL_DIR, "model_results.csv"))
    print("\nSaved model/model_results.csv\n")
    print(results_df.to_string())


if __name__ == "__main__":
    main()
