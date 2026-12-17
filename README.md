# Interactive Imbalanced Fraud Detection Engine

An end-to-end, interactive machine learning pipeline built in **Google Colab** to detect fraudulent financial transactions under severe class imbalance, optimize decision thresholds based on business costs, and explain risk predictions dynamically using `ipywidgets`.

---

## Overview

In real-world transaction monitoring, fraudulent cases make up a tiny fraction of total activity. Standard accuracy metrics can be misleading on imbalanced datasets, and a fixed `0.5` probability threshold is rarely optimal when missed fraud (**False Negatives**) and false alerts (**False Positives**) carry different operational costs.

This project combines leakage-safe preprocessing, synthetic minority oversampling (`SMOTE`), cost-aware threshold tuning, model-agnostic feature importance, and an interactive transaction simulator so users can inspect both model performance and individual transaction risk explanations.

---

## Key Features & Methodology

* **Imbalanced Data & Leakage-Free Pipeline:** Uses `imblearn.pipeline.Pipeline` with `SMOTE` applied strictly within training splits alongside a `ColumnTransformer` (`StandardScaler` for numerical features and `OneHotEncoder` for categorical features).
* **Domain Feature Engineering:** Builds behavioral and contextual signals such as log-transformed transaction amounts, amount-to-30-day-average ratios, hourly vs. 24-hour transaction velocity, odd-hour indicators, and a composite risk flag count.
* **Model Benchmarking:** Evaluates **Logistic Regression**, **Random Forest**, and **HistGradientBoosting** using **ROC-AUC** and **Precision-Recall AUC (PR-AUC)**, prioritizing PR-AUC for imbalanced fraud detection.
* **Cost-Sensitive Threshold Optimization:** Tunes classification thresholds to minimize expected financial cost (`FN × FN_Cost + FP × FP_Cost`) rather than relying blindly on a default `0.5` cutoff.
* **Explainability (`Permutation Importance`):** Measures how much test
*
