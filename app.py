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

# ----------------------------------------------------
# Page Configuration
# ----------------------------------------------------
st.set_page_config(page_title="Bank Marketing ML App", layout="wide")

st.title("Bank Marketing Classification Dashboard- 2025AA05639")
st.markdown("**Author:** Rakesh  |  M.Tech AIML")
st.markdown("---")

# ----------------------------------------------------
# Load and Prepare Training Data
# ----------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("bank-additional-full.csv", sep=';')
    df = df.drop("duration", axis=1)
    df["y"] = df["y"].map({"yes": 1, "no": 0})
    return df

df = load_data()

X = df.drop("y", axis=1)
y = df["y"]


X = pd.get_dummies(X, drop_first=True)

# Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling (for required models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


st.sidebar.title("Model Controls")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "kNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, eval_metric='logloss', random_state=42)
}

selected_model_name = st.sidebar.selectbox(
    "Select a Classification Model",
    list(models.keys())
)

model = models[selected_model_name]

# ----------------------------------------------------
# Train Selected Model
# ----------------------------------------------------
if selected_model_name in ["Logistic Regression", "kNN", "Naive Bayes"]:
    model.fit(X_train_scaled, y_train)
else:
    model.fit(X_train, y_train)

# ----------------------------------------------------
# File Upload Option (Mandatory Requirement)
# ----------------------------------------------------
st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader(
    "Upload Test Dataset (CSV format)",
    type=["csv"]
)

# ----------------------------------------------------
# Prediction Logic
# ----------------------------------------------------
if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file, sep=';')

    if "duration" in test_df.columns:
        test_df = test_df.drop("duration", axis=1)

    test_df["y"] = test_df["y"].map({"yes": 1, "no": 0})

    X_new = test_df.drop("y", axis=1)
    y_true = test_df["y"]

    X_new = pd.get_dummies(X_new, drop_first=True)
    X_new = X_new.reindex(columns=X.columns, fill_value=0)

    if selected_model_name in ["Logistic Regression", "kNN", "Naive Bayes"]:
        X_new_scaled = scaler.transform(X_new)
        y_pred = model.predict(X_new_scaled)
        y_prob = model.predict_proba(X_new_scaled)[:, 1]
    else:
        y_pred = model.predict(X_new)
        y_prob = model.predict_proba(X_new)[:, 1]

else:
    if selected_model_name in ["Logistic Regression", "kNN", "Naive Bayes"]:
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    y_true = y_test

# ----------------------------------------------------
# Evaluation Metrics
# ----------------------------------------------------
st.subheader(" Evaluation Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.4f}")
col2.metric("AUC Score", f"{roc_auc_score(y_true, y_prob):.4f}")
col3.metric("Precision", f"{precision_score(y_true, y_pred):.4f}")

col4, col5, col6 = st.columns(3)

col4.metric("Recall", f"{recall_score(y_true, y_pred):.4f}")
col5.metric("F1 Score", f"{f1_score(y_true, y_pred):.4f}")
col6.metric("MCC", f"{matthews_corrcoef(y_true, y_pred):.4f}")

# ----------------------------------------------------
# Confusion Matrix
# ----------------------------------------------------
st.subheader("Confusion Matrix")
cm = confusion_matrix(y_true, y_pred)
st.write(cm)

# ----------------------------------------------------
# Classification Report
# ----------------------------------------------------
st.subheader("📄 Classification Report")
st.text(classification_report(y_true, y_pred))
