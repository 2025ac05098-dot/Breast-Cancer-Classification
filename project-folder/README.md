# Breast Cancer Wisconsin Diagnosis Classification Project

## a. Problem Statement

Breast cancer is one of the most common cancers affecting women worldwide. Early and accurate diagnosis is essential for effective treatment and better patient outcomes. This project aims to build and evaluate machine learning classification models to predict whether a tumor is malignant or benign using the Breast Cancer Wisconsin (Diagnostic) dataset. The objective is to compare multiple classifiers based on standard evaluation metrics and identify the best-performing model for this dataset.

## b. Dataset Description

| Field | Details |
|---|---|
| Dataset Name | Breast Cancer Wisconsin (Diagnostic) Data Set |
| Source | UCI Machine Learning Repository / sklearn.datasets.load_breast_cancer |
| Task | Binary classification |
| Target Variable | diagnosis: 0 = Malignant, 1 = Benign |
| Number of Instances | 569 |
| Number of Features | 30 real-valued features |
| Description | The dataset contains measurements from breast mass images that describe cell nuclei characteristics used for tumor classification. |

This dataset is suitable for binary classification because the target variable indicates whether the tumor is malignant or benign.

## c. GitHub Repository Link

GitHub Repository: [https://github.com/jchauhan0205-ship-it/Breast-Cancer-Wisconsin](https://github.com/2025ac05098-dot/Breast-Cancer-Classification.git)

This repository contains all required project files, including the Python source code, trained models, dataset, and documentation.

## d. Models Used

The following machine learning models were trained and evaluated on the dataset:

1. Logistic Regression
2. Decision Tree
3. kNN (K-Nearest Neighbors)
4. Naive Bayes
5. Random Forest (Ensemble)

### Comparison Table of Evaluation Metrics

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9561 | 0.9931 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |

### Observations on Model Performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | This model achieved the best overall performance, with the highest Accuracy, AUC, Precision, Recall, F1, and MCC. It is highly reliable and provides a strong balance between sensitivity and specificity for this dataset. |
| Decision Tree | This model performed relatively well but had lower accuracy and AUC compared to the other models. It is simpler and interpretable, but it is less robust on this dataset. |
| kNN | This model performed well with high recall and strong classification performance. However, it was slightly below Logistic Regression in overall metrics. |
| Naive Bayes | This model showed stable performance with very good AUC, but its Accuracy and MCC were lower than Logistic Regression and kNN. It is fast and simple, but less accurate on this dataset. |
| Random Forest (Ensemble) | This model produced excellent results, especially in AUC and balanced classification metrics. Its performance is close to Logistic Regression, but it is still slightly behind in overall evaluation. |

### Overall Winner for the Dataset

The overall winner for this dataset is the Logistic Regression model because it achieved the highest values across the most important evaluation metrics, including accuracy, AUC, precision, recall, F1 score, and MCC.

This makes Logistic Regression the most effective model for predicting malignant vs. benign tumors in the Breast Cancer Wisconsin dataset.

---

## Project Files

- app.py — Streamlit application to load the trained models and evaluate predictions
- requirements.txt — Python dependencies
- test_data.csv — Held-out dataset used for evaluation
- model/train_models.py — Model training and evaluation script
- model/model_results.csv — Summary of the model metrics
- model/model_training_and_evaluation.ipynb — Notebook for training and analysis

## Summary

This project demonstrates how multiple machine learning models can be trained, evaluated, and compared for breast cancer diagnosis. Among the tested models, Logistic Regression emerged as the best-performing classifier for the chosen dataset.
