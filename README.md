# Telecom Churn - Learning Curve Diagnostic

## Overview
This project focuses on diagnosing a Logistic Regression model trained on a telecom churn dataset. The goal was to use learning curves to identify whether the model is suffering from high bias or high variance and to decide on the best next steps for improvement.

## Technical Details
* **Pipeline:** I used a `Pipeline` that includes `StandardScaler` for feature scaling and `LogisticRegression`.
* **Imbalance Handling:** Since the churn dataset is imbalanced, I used `class_weight='balanced'` in the model and used **F1-Score** as the primary metric instead of accuracy.
* **Validation:** I used `StratifiedKFold` with 5 splits to ensure each fold has a representative mix of churn and non-churn cases.

## Learning Curve Analysis
Based on the generated plot (`learning_curve.png`):

1. **Bias vs. Variance:** The model clearly suffers from **High Bias (Underfitting)**. Both the training and validation scores are very close to each other, but they have plateaued at a relatively low F1-score (around 0.35 - 0.40).
2. **Data Impact:** Collecting more data will likely **not** help. The validation curve has already flattened out, meaning the model has learned all it can within its current mathematical limits.
3. **Model Complexity:** The model is too simple for this data. Because the gap between training and validation is so small, it means the model isn't overfitting, but it's failing to capture the complex patterns in the dataset.

## Recommended Next Steps
* **Increase Model Capacity:** My main recommendation is to move to a more complex model like a **Random Forest** or **XGBoost**.
* **Feature Engineering:** Adding polynomial features or interaction terms could help the current Logistic Regression model find non-linear relationships that it is currently missing.