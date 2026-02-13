import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

st.set_page_config(page_title="Bank Marketing ML App")

st.title("📊 Bank Marketing Term Deposit Prediction")
st.write("Compare multiple classification models on the Bank Marketing dataset.")

# -----------------------------
# Data Loading & Preprocessing
# -----------------------------

@st.cache_data
def load_and_prepare_data():
    df = pd.read_csv("bank-additional-full.csv", sep=';')

    # Remove data leakage feature
    df = df.drop("duration", axis=1)

    # Encode target
    df["y"] = df["y"].map({"yes": 1, "no": 0})

    X = df.drop("y", axis=1)
    y = df["y"]

    # One-hot encoding
    X = pd.get_dummies(X, drop_first=True)

    return X, y

X, y = load_and_prepare_data()

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling for specific models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Model Selection
# -----------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "kNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, eval_metric='logloss', random_state=42)
}

selected_model_name = st.selectbox("Select a Model", list(models.keys()))
model = models[selected_model_name]

# -----------------------------
# Model Training & Evaluation
# -----------------------------

if selected_model_name in ["Logistic Regression", "kNN", "Naive Bayes"]:
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
else:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

# -----------------------------
# Display Metrics
# -----------------------------

st.subheader("Evaluation Metrics")

st.write(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
st.write(f"AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
st.write(f"Precision: {precision_score(y_test, y_pred):.4f}")
st.write(f"Recall: {recall_score(y_test, y_pred):.4f}")
st.write(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
st.write(f"MCC: {matthews_corrcoef(y_test, y_pred):.4f}")

# -----------------------------
# Confusion Matrix
# -----------------------------

st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
st.write(cm)

# -----------------------------
# Classification Report
# -----------------------------

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))
