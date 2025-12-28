import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Mobile Price Prediction",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Mobile Price Range Prediction")
st.markdown("### Machine Learning Web App using XGBoost")

# =========================
# Sidebar
# =========================
st.sidebar.header("⚙️ Options")
option = st.sidebar.radio(
    "Choose Section:",
    ["Overview", "Data Exploration", "Train Model", "Prediction"]
)

# =========================
# Load Data
# =========================
@st.cache_data
def load_data():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    return train, test

train, test = load_data()

# =========================
# Overview
# =========================
if option == "Overview":
    st.subheader("📌 Dataset Overview")

    col1, col2 = st.columns(2)
    col1.metric("Training Rows", train.shape[0])
    col2.metric("Test Rows", test.shape[0])

    st.write("### Training Data Preview")
    st.dataframe(train.head())

# =========================
# Data Exploration
# =========================
elif option == "Data Exploration":
    st.subheader("📊 Data Exploration")

    feature = st.selectbox("Select Feature", train.columns)

    fig, ax = plt.subplots()
    if feature != "price_range":
        sns.histplot(train[feature], kde=True, ax=ax)
    else:
        sns.countplot(x=train[feature], ax=ax)

    st.pyplot(fig)

    st.write("### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(train.corr(), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# =========================
# Train Model
# =========================
elif option == "Train Model":
    st.subheader("🤖 Model Training")

    test_size = st.slider("Validation Size", 0.1, 0.4, 0.2)

    X = train.drop("price_range", axis=1)
    y = train["price_range"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=42
    )

    if st.button("🚀 Train Model"):
        with st.spinner("Training Model..."):
            model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        st.success(f"Model Accuracy: {acc:.4f}")

        st.text("Classification Report")
        st.code(classification_report(y_val, y_pred))

        st.text("Confusion Matrix")
        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix(y_val, y_pred), annot=True, fmt="d", ax=ax)
        st.pyplot(fig)

        joblib.dump(model, "model.pkl")
        st.success("✅ Model saved as model.pkl")

# =========================
# Prediction
# =========================
elif option == "Prediction":
    st.subheader("🔮 Predict Price Range")

    try:
        model = joblib.load("model.pkl")
        st.success("Model Loaded Successfully")
    except:
        st.error("Model not found. Train the model first.")
        st.stop()

    input_data = {}
    for col in train.drop("price_range", axis=1).columns:
        input_data[col] = st.number_input(col, value=float(train[col].mean()))

    if st.button("📈 Predict"):
        input_df = pd.DataFrame([input_data])
        prediction = model.predict(input_df)[0]

        st.success(f"Predicted Price Range: **{prediction}**")
