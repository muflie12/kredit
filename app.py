
# =========================================================
# IMPORT LIBRARY
# =========================================================

# Library utama
import pandas as pd
import numpy as np

# Visualisasi
import matplotlib.pyplot as plt
import seaborn as sns

# Penyimpanan model
import joblib

# Streamlit
import streamlit as st

# =========================================================
# SCIKIT-LEARN
# =========================================================

# Split data
from sklearn.model_selection import train_test_split

# Normalisasi data
from sklearn.preprocessing import StandardScaler

# Feature selection
from sklearn.feature_selection import SelectKBest, f_classif

# Algoritma KNN
from sklearn.neighbors import KNeighborsClassifier

# Evaluasi model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc
)

# =========================================================
# CONFIG STREAMLIT
# =========================================================
st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="🏦",
    layout="wide"
)

# =========================================================
# LOAD MODEL, SCALER, FEATURES
# =========================================================
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

# =========================================================
# STYLE UI
# =========================================================
st.markdown("""
<style>
.main {
    background-color: #f4f6f9;
}

.big-title {
    font-size: 36px;
    font-weight: bold;
    color: #1e3a8a;
}

.card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.1);
}

.stButton>button {
    width: 100%;
    background: linear-gradient(90deg,#2563eb,#1d4ed8);
    color: white;
    height: 50px;
    font-size: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================
st.markdown("<div class='big-title'>🏦 Credit Risk AI - GiveMeSomeCredit</div>", unsafe_allow_html=True)
st.write("Prediksi risiko gagal bayar nasabah menggunakan Machine Learning (KNN)")

st.divider()

# =========================================================
# INPUT FORM (SESUAI DATASET)
# =========================================================
col1, col2 = st.columns(2)

with col1:
    RevolvingUtilizationOfUnsecuredLines = st.number_input(
        "Revolving Utilization",
        0.0, 10.0, 0.5
    )

    age = st.slider("Age", 18, 100, 30)

    NumberOfTime30_59DaysPastDueNotWorse = st.number_input(
        "30-59 Days Past Due",
        0, 20, 0
    )

    DebtRatio = st.number_input(
        "Debt Ratio",
        0.0, 10.0, 0.5
    )

    MonthlyIncome = st.number_input(
        "Monthly Income",
        0, 100000, 5000
    )

with col2:
    NumberOfOpenCreditLinesAndLoans = st.number_input(
        "Open Credit Lines",
        0, 30, 5
    )

    NumberOfTimes90DaysLate = st.number_input(
        "90 Days Late",
        0, 20, 0
    )

    NumberRealEstateLoansOrLines = st.number_input(
        "Real Estate Loans",
        0, 20, 1
    )

    NumberOfTime60_89DaysPastDueNotWorse = st.number_input(
        "60-89 Days Late",
        0, 20, 0
    )

    NumberOfDependents = st.number_input(
        "Dependents",
        0, 10, 0
    )

st.divider()

# =========================================================
# PREDICTION
# =========================================================
if st.button("🔍 Predict Credit Risk"):

    # =====================================================
    # INPUT ARRAY (WAJIB SESUAI FEATURES)
    # =====================================================
    input_data = np.array([[

        RevolvingUtilizationOfUnsecuredLines,
        age,
        NumberOfTime30_59DaysPastDueNotWorse,
        DebtRatio,
        MonthlyIncome,
        NumberOfOpenCreditLinesAndLoans,
        NumberOfTimes90DaysLate,
        NumberRealEstateLoansOrLines,
        NumberOfTime60_89DaysPastDueNotWorse,
        NumberOfDependents

    ]])

    # =====================================================
    # SCALING
    # =====================================================
    input_scaled = scaler.transform(input_data)

    # =====================================================
    # PREDICTION
    # =====================================================
    probability = model.predict_proba(input_scaled)[0][1]

    threshold = 0.3
    prediction = 1 if probability >= threshold else 0

    # =====================================================
    # OUTPUT
    # =====================================================
    st.subheader("📊 Hasil Prediksi")

    colA, colB = st.columns(2)

    with colA:
        st.metric("Probabilitas Gagal Bayar", f"{probability:.2%}")

    with colB:
        st.progress(float(probability))

    # =====================================================
    # RESULT BOX
    # =====================================================
    if prediction == 1:
        st.error("⚠️ Risiko Tinggi: Nasabah berpotensi gagal bayar.")
    else:
        st.success("✅ Risiko Rendah: Nasabah aman.")

    # =====================================================
    # INTERPRETASI
    # =====================================================
    st.subheader("🧠 Interpretasi Risiko")

    if probability >= 0.7:
        st.warning("Risiko sangat tinggi")
    elif probability >= 0.4:
        st.info("Risiko sedang")
    else:
        st.success("Risiko rendah")

# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption("AI Credit Risk System • KNN • GiveMeSomeCredit Dataset")
