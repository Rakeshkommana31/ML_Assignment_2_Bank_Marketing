# Machine Learning Assignment 2
## Bank Marketing Classification using Multiple ML Models

---

## Problem Statement

The objective of this project is to develop and compare multiple machine learning classification models to predict whether a customer will subscribe to a term deposit based on marketing campaign data.

---

## Dataset Description

- Source: UCI Machine Learning Repository – Bank Marketing Dataset
- Total Instances: 41,188
- Total Features: 20 input features (after removing duration)
- Target Variable: y (1 = subscribed, 0 = not subscribed)
- The dataset is imbalanced (~11% positive class)
- The feature "duration" was removed to prevent data leakage.

---

## Models Implemented

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (kNN)
4. Gaussian Naive Bayes
5. Random Forest (Ensemble)
6. XGBoost (Ensemble)

---

## Model Comparison Table

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|--------|----------|------|------------|--------|------|------|
| Logistic Regression | 0.901 | 0.801 | 0.690 | 0.223 | 0.337 | 0.355 |
| Decision Tree | 0.840 | 0.623 | 0.308 | 0.334 | 0.320 | 0.230 |
| kNN | 0.896 | 0.733 | 0.575 | 0.280 | 0.377 | 0.353 |
| Naive Bayes | 0.729 | 0.773 | 0.254 | 0.724 | 0.376 | 0.307 |
| Random Forest | 0.896 | 0.778 | 0.573 | 0.300 | 0.393 | 0.364 |
| XGBoost | 0.901 | 0.798 | 0.623 | 0.300 | 0.405 | 0.386 |

---

## Model Observations

- Logistic Regression: High accuracy and strong AUC but low recall.
- Decision Tree: Moderate recall but weaker generalization.
- kNN: Balanced but not superior to ensemble methods.
- Naive Bayes: Highest recall but low precision.
- Random Forest: Balanced and stable performance.
- XGBoost: Best overall MCC and strong class separation.

---

## Conclusion

- Naive Bayes is suitable when maximizing recall is important.
- XGBoost provides the best overall balanced performance.
- Random Forest also performs strongly with stable metrics.
