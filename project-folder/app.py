"""
Streamlit app for the Classification Models & Evaluation Metrics assignment.

Dataset : Breast Cancer Wisconsin (Diagnostic) - UCI ML Repository
Models  : Logistic Regression, Decision Tree, KNN, Gaussian Naive Bayes,
          Random Forest (Ensemble) - pre-trained and loaded from model/*.pkl
Metrics : Accuracy, AUC, Precision, Recall, F1, MCC

Run locally:
    pip install -r requirements.txt
    python model/train_models.py      # one-time: creates model/*.pkl + test_data.csv
    streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                              recall_score, f1_score, matthews_corrcoef,
                              confusion_matrix)

# -----------------------------------------------------------------
# Paths & constants
# -----------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "model")
TEST_DATA_PATH = os.path.join(APP_DIR, "test_data.csv")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "K-Nearest Neighbors": "knn.pkl",
    "Naive Bayes (Gaussian)": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl",
}
NEEDS_SCALING = {"Logistic Regression", "K-Nearest Neighbors"}
TARGET_COL = "diagnosis"

st.set_page_config(page_title="Classification Model Explorer", layout="wide")


# -----------------------------------------------------------------
# Cached loaders
# -----------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    missing = [f for f in list(MODEL_FILES.values()) + ["scaler.pkl", "feature_columns.pkl"]
               if not os.path.exists(os.path.join(MODEL_DIR, f))]
    if missing:
        return None, None, None, missing

    models = {name: joblib.load(os.path.join(MODEL_DIR, fname))
              for name, fname in MODEL_FILES.items()}
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
    return models, scaler, feature_columns, []


@st.cache_data
def load_default_test_data():
    if os.path.exists(TEST_DATA_PATH):
        return pd.read_csv(TEST_DATA_PATH)
    return None


def compute_metrics(y_true, y_pred, y_proba):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC Score": roc_auc_score(y_true, y_proba),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "MCC Score": matthews_corrcoef(y_true, y_pred),
    }


def predict_with_model(model_name, model, scaler, X):
    Xin = scaler.transform(X) if model_name in NEEDS_SCALING else X
    y_pred = model.predict(Xin)
    y_proba = model.predict_proba(Xin)[:, 1] if hasattr(model, "predict_proba") \
        else model.decision_function(Xin)
    return y_pred, y_proba


# -----------------------------------------------------------------
# Load models
# -----------------------------------------------------------------
models, scaler, feature_columns, missing = load_artifacts()

st.title("🔬 Classification Models & Evaluation Metrics")
st.caption(
    "Dataset: Breast Cancer Wisconsin (Diagnostic) — UCI ML Repository · "
    "569 instances · 30 features · Binary classification (0 = Malignant, 1 = Benign)"
)

if missing:
    st.error(
        "Model artifacts not found: " + ", ".join(missing) +
        "\n\nRun `python model/train_models.py` first to generate the trained "
        "models, scaler, and test_data.csv before launching this app."
    )
    st.stop()

# -----------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------
st.sidebar.header("⚙️ Controls")

data_source = st.sidebar.radio(
    "Data source",
    ["Use bundled test_data.csv", "Upload my own CSV"],
)

if data_source == "Upload my own CSV":
    uploaded = st.sidebar.file_uploader(
        "Upload a CSV with the same 30 feature columns "
        "(optionally including a 'diagnosis' label column)",
        type=["csv"],
    )
    eval_df = pd.read_csv(uploaded) if uploaded is not None else None
else:
    eval_df = load_default_test_data()

selected_models = st.sidebar.multiselect(
    "Models to run",
    list(MODEL_FILES.keys()),
    default=list(MODEL_FILES.keys()),
)

if eval_df is None:
    st.info("👈 Choose a data source in the sidebar to get started.")
    st.stop()

has_labels = TARGET_COL in eval_df.columns
X_eval = eval_df.drop(columns=[TARGET_COL]) if has_labels else eval_df.copy()

# Align columns to training feature order (fill any missing with 0, ignore extras)
X_eval = X_eval.reindex(columns=feature_columns, fill_value=0)

# -----------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Model Comparison", "🔍 Predictions", "📁 Data Preview"])

with tab3:
    st.subheader("Loaded evaluation data")
    st.write(f"Shape: {eval_df.shape[0]} rows × {eval_df.shape[1]} columns")
    st.dataframe(eval_df.head(20), use_container_width=True)
    if not has_labels:
        st.warning(
            "No 'diagnosis' column found — predictions will be shown, but "
            "evaluation metrics (accuracy, AUC, etc.) require true labels."
        )

with tab2:
    st.subheader("Per-model predictions")
    pred_table = pd.DataFrame(index=X_eval.index)
    for name in selected_models:
        y_pred, y_proba = predict_with_model(name, models[name], scaler, X_eval)
        pred_table[f"{name} — Prediction"] = y_pred
        pred_table[f"{name} — P(Benign)"] = np.round(y_proba, 4)
    st.dataframe(pred_table.head(50), use_container_width=True)
    st.caption("Prediction: 0 = Malignant, 1 = Benign. Showing first 50 rows.")

with tab1:
    if not has_labels:
        st.warning(
            "Upload/select data that includes the true 'diagnosis' label to "
            "compute evaluation metrics. Showing predictions only (see the "
            "Predictions tab)."
        )
    else:
        y_true = eval_df[TARGET_COL]
        results = []
        for name in selected_models:
            y_pred, y_proba = predict_with_model(name, models[name], scaler, X_eval)
            row = {"Model": name}
            row.update(compute_metrics(y_true, y_pred, y_proba))
            results.append(row)

        results_df = pd.DataFrame(results).set_index("Model").round(4)
        st.subheader("Evaluation metrics")
        st.dataframe(results_df.style.highlight_max(axis=0, color="#c6f5d0"),
                     use_container_width=True)

        st.subheader("Metric comparison chart")
        st.bar_chart(results_df)

        st.subheader("Confusion matrix")
        cm_model = st.selectbox("Select a model", selected_models)
        y_pred, _ = predict_with_model(cm_model, models[cm_model], scaler, X_eval)
        cm = confusion_matrix(y_true, y_pred)
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Malignant (0)", "Actual: Benign (1)"],
            columns=["Predicted: Malignant (0)", "Predicted: Benign (1)"],
        )
        st.table(cm_df)

        csv = results_df.to_csv().encode("utf-8")
        st.download_button("⬇️ Download metrics as CSV", csv, "model_results.csv", "text/csv")

st.sidebar.markdown("---")
st.sidebar.caption(
    "Models are pre-trained (see `model/train_models.py`) and loaded from "
    "`model/*.pkl` — this app only performs inference and evaluation."
)
