import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("../models/model.pkl")

st.set_page_config(page_title="Student Performance Dashboard", layout="wide")

st.title("🎓 Student Performance Prediction System")

# =============================
# SIDEBAR INPUT
# =============================
st.sidebar.header("📥 Input Student Data")

study_hours = st.sidebar.slider("Study Hours", 0.0, 12.0, 5.0)
attendance = st.sidebar.slider("Attendance (%)", 0.0, 100.0, 75.0)
previous_scores = st.sidebar.slider("Previous Scores", 0.0, 100.0, 60.0)
sleep_hours = st.sidebar.slider("Sleep Hours", 0.0, 12.0, 7.0)

# =============================
# PREDICTION
# =============================
st.subheader("🔮 Prediction")

input_data = pd.DataFrame({
    "study_hours": [study_hours],
    "attendance": [attendance],
    "previous_scores": [previous_scores],
    "sleep_hours": [sleep_hours]
})

if st.button("Predict"):

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.success(f"✅ PASS")
        else:
            st.error(f"❌ FAIL")

    with col2:
        st.info(f"Confidence: {probability:.2f}")

    st.write("### Input Summary")
    st.dataframe(input_data)

# =============================
# MODEL PERFORMANCE
# =============================
st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

with col1:
    if os.path.exists("../outputs/confusion_matrix.png"):
        st.image("../outputs/confusion_matrix.png", caption="Confusion Matrix")

with col2:
    if os.path.exists("../outputs/classification_report.txt"):
        with open("../outputs/classification_report.txt", "r") as f:
            report = f.read()
        st.text("Classification Report")
        st.code(report)

# =============================
# FAIRNESS DASHBOARD
# =============================
st.subheader("⚖️ Fairness Dashboard")

if os.path.exists("../outputs/fairness_report.csv"):
    fairness_df = pd.read_csv("../outputs/fairness_report.csv")

    st.write("### Group-wise F1 Scores")
    st.dataframe(fairness_df)

    st.bar_chart(fairness_df.set_index("Group"))

    max_f1 = fairness_df["F1"].max()
    min_f1 = fairness_df["F1"].min()
    gap = max_f1 - min_f1

    st.warning(f"⚠️ Performance Gap: {gap:.3f}")

# =============================
# FEATURE IMPORTANCE
# =============================
st.subheader("📈 Feature Importance")

if os.path.exists("../outputs/feature_importance.png"):
    st.image("../outputs/feature_importance.png")

# =============================
# FOOTER
# =============================
st.markdown("---")
st.caption("Built using Scikit-learn + Streamlit | Industry ML Project")