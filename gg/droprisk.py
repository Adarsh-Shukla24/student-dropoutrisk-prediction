import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Student Dropout Risk Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Dropout Risk Prediction System")
st.write("An Early Warning System to identify students who may be at risk of dropping out.")


@st.cache_data
def create_data(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    attendance = rng.integers(30, 101, n)
    marks = rng.integers(20, 101, n)
    assignments = rng.integers(0, 11, n)
    study_hours = np.round(rng.uniform(0.0, 8.0, n), 1)
    family_support = rng.integers(1, 6, n)

    risk_score = (
        (100 - attendance) * 0.35
        + (100 - marks) * 0.30
        + (10 - assignments) * 2.0
        + (8.0 - study_hours) * 2.0
        + (5 - family_support) * 3.0
    )

    dropout = (risk_score > 55).astype(int)

    return pd.DataFrame({
        "Attendance": attendance,
        "Marks": marks,
        "Assignments": assignments,
        "Study_Hours": study_hours,
        "Family_Support": family_support,
        "Dropout": dropout
    })


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df.drop("Dropout", axis=1)
    y = df["Dropout"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    clf.fit(X_train, y_train)

    predictions = clf.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    return clf, acc


data = create_data()
model, accuracy = train_model(data)

# Dashboard metrics
st.subheader("📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Total Students", len(data))
col2.metric("At-Risk Students", int(data["Dropout"].sum()))
col3.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.divider()

# Charts
left, right = st.columns(2)

with left:
    st.subheader("Attendance Distribution")
    attendance_dist = (
        data["Attendance"]
        .value_counts()
        .reindex(range(30, 101), fill_value=0)
        .sort_index()
    )
    st.bar_chart(attendance_dist)

with right:
    st.subheader("Dropout Risk Distribution")
    risk_counts = (
        data["Dropout"]
        .map({0: "Low Risk", 1: "At Risk"})
        .value_counts()
        .reindex(["Low Risk", "At Risk"], fill_value=0)
    )
    st.bar_chart(risk_counts)

st.divider()

# Prediction section
st.subheader("🔍 Predict Student Dropout Risk")
st.write("Enter student information below:")

c1, c2 = st.columns(2)

with c1:
    attendance_input = st.slider("Attendance (%)", 0, 100, 75)
    marks_input = st.slider("Marks (%)", 0, 100, 65)
    assignments_input = st.slider("Completed Assignments (out of 10)", 0, 10, 7)

with c2:
    study_input = st.slider("Daily Study Hours", 0.0, 8.0, 4.0, step=0.1)
    support_input = st.slider("Family Support (1 to 5)", 1, 5, 3)

if st.button("Predict Dropout Risk", type="primary"):
    student = pd.DataFrame([{
        "Attendance": attendance_input,
        "Marks": marks_input,
        "Assignments": assignments_input,
        "Study_Hours": study_input,
        "Family_Support": support_input
    }])

    probability = float(model.predict_proba(student)[0][1])

    st.subheader("Prediction Result")

    if probability >= 0.65:
        st.error("HIGH RISK: Student needs immediate academic support.")
    elif probability >= 0.35:
        st.warning("MEDIUM RISK: Student needs regular monitoring.")
    else:
        st.success("LOW RISK: Student is currently performing well.")

    st.write(f"Estimated model risk probability: {probability * 100:.2f}%")

st.divider()

# Dataset preview
with st.expander("View Dataset"):
    st.dataframe(data.head(50), width="stretch")

st.caption(
    "Note: This project uses a synthetic demonstration dataset. "
    "Predictions are educational estimates, not validated real-world dropout assessments."
)