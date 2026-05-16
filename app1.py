import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(
    page_title="Stacking Classifier",
    layout="wide"
)

st.title("Stacking Classifier on Credit Dataset")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("credit_data.csv")
    return data

try:

    # -------------------------------
    # Read Dataset
    # -------------------------------
    data = load_data()

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    # -------------------------------
    # Missing Values
    # -------------------------------
    st.subheader("Missing Values")
    st.write(data.isnull().sum())

    # -------------------------------
    # Encode Categorical Columns
    # -------------------------------
    encoder = LabelEncoder()

    for col in data.columns:
        if data[col].dtype == "object":
            data[col] = encoder.fit_transform(
                data[col].astype(str)
            )

    # -------------------------------
    # Select Target Column
    # -------------------------------
    target_column = data.columns[-1]

    st.subheader("Target Column")
    st.write(target_column)

    # -------------------------------
    # Features and Target
    # -------------------------------
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Convert to numeric
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(0)

    y = pd.to_numeric(y, errors="coerce")
    y = y.fillna(0)

    # -------------------------------
    # Train Test Split
    # -------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    st.subheader("Train Test Split")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Training Shape")
        st.write(X_train.shape)

    with col2:
        st.write("Testing Shape")
        st.write(X_test.shape)

    # -------------------------------
    # Base Models
    # -------------------------------
    estimators = [
        (
            "rf",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        ),
        (
            "dt",
            DecisionTreeClassifier(
                max_depth=5,
                random_state=42
            )
        ),
        (
            "gb",
            GradientBoostingClassifier(
                n_estimators=100,
                random_state=42
            )
        )
    ]

    # -------------------------------
    # Final Estimator
    # -------------------------------
    final_estimator = LogisticRegression()

    # -------------------------------
    # Stacking Classifier
    # -------------------------------
    model = StackingClassifier(
        estimators=estimators,
        final_estimator=final_estimator
    )

    # -------------------------------
    # Train Model
    # -------------------------------
    model.fit(X_train, y_train)

    # -------------------------------
    # Prediction
    # -------------------------------
    y_pred = model.predict(X_test)

    # -------------------------------
    # Evaluation
    # -------------------------------
    accuracy = accuracy_score(y_test, y_pred)

    st.subheader("Model Accuracy")
    st.metric("Accuracy", f"{accuracy:.4f}")

    # -------------------------------
    # Classification Report
    # -------------------------------
    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df)

    # -------------------------------
    # Confusion Matrix
    # -------------------------------
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    st.pyplot(fig)

    # -------------------------------
    # Correlation Heatmap
    # -------------------------------
    st.subheader("Correlation Heatmap")

    heatmap_data = data.copy()

    for col in heatmap_data.columns:
        heatmap_data[col] = pd.to_numeric(
            heatmap_data[col],
            errors="coerce"
        )

    heatmap_data = heatmap_data.fillna(0)

    fig2, ax2 = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        heatmap_data.corr(),
        cmap="coolwarm",
        ax=ax2
    )

    ax2.set_title("Correlation Heatmap")

    st.pyplot(fig2)

except FileNotFoundError:
    st.error(
        "credit_data.csv file not found. "
        "Please place the dataset in the same folder as app.py"
    )

except Exception as e:
    st.error(f"Error: {e}")