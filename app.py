import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# LOAD MODEL & DATA
# -----------------------------
@st.cache_resource
def load_model():
    with open("final_pipeline.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv("fraud_clean_data.csv")

pipeline = load_model()
df = load_data()

# -----------------------------
# STREAMLIT CONFIG
# -----------------------------
st.set_page_config(page_title="Fraud Detection App", layout="centered")

# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Project Overview", "🔍 Fraud Prediction"]
)

# =============================
# PAGE 1: INTRO / OVERVIEW
# =============================
if page == "🏠 Project Overview":

    st.title("🚨 Fraud Detection System")
    st.markdown("### Machine Learning Based Financial Transaction Analysis")

    st.markdown("---")

    st.markdown("""
    ### 🎯 Project Goal
    The goal of this project is to **detect fraudulent financial transactions**
    using a trained **machine learning pipeline**.
    """)

    st.markdown("""
    ### 🧠 What This System Does
    - Accepts transaction details as input  
    - Automatically preprocesses the data  
    - Predicts the **probability of fraud**  
    - Classifies transactions as **FRAUD** or **NOT FRAUD**
    """)

    st.markdown("""
    ### ⚙️ Decision Logic
    - If **Fraud Probability ≥ 50%** → 🚨 **FRAUD**
    - Else → ✅ **NOT FRAUD**
    """)

    st.markdown("""
    ### 📌 Why Fraud Detection Is Important
    - Financial fraud leads to **huge monetary losses**
    - Manual fraud detection is slow and error-prone
    - Machine learning enables **real-time, data-driven decisions**
    """)

    st.markdown("""
    ### 👤 Intended Users
    - Banks and financial institutions  
    - Fraud & risk analysts  
    - Fintech companies  
    - Students learning ML deployment  
    """)

    st.success("👉 Use the sidebar to go to **Fraud Prediction**")

# =============================
# PAGE 2: FRAUD PREDICTION
# =============================
else:

    st.title("🔍 Fraud Prediction")
    st.write("Test transactions using the trained Machine Learning model")

    # -----------------------------
    # MODE SELECTION
    # -----------------------------
    mode = st.radio(
        "Select Mode",
        ["Manual Input", "Test Using Real Data"]
    )

    # =============================
    # MODE 1: MANUAL INPUT
    # =============================
    if mode == "Manual Input":

        st.subheader("Enter Transaction Details")

        step = st.number_input("Time Step (hours)", min_value=1, value=120)
        type_ = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT"])
        amount = st.number_input("Transaction Amount", min_value=0.0, value=5000.0)

        oldbalanceOrg = st.number_input("Sender Balance Before", min_value=0.0, value=10000.0)
        newbalanceOrig = st.number_input("Sender Balance After", min_value=0.0, value=5000.0)

        oldbalanceDest = st.number_input("Receiver Balance Before", min_value=0.0, value=0.0)
        newbalanceDest = st.number_input("Receiver Balance After", min_value=0.0, value=0.0)

        # Feature engineering (same as training)
        balance_diff_org = oldbalanceOrg - newbalanceOrig
        balance_diff_dest = newbalanceDest - oldbalanceDest

        input_df = pd.DataFrame([{
            "step": step,
            "type": type_,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
            "balance_diff_org": balance_diff_org,
            "balance_diff_dest": balance_diff_dest
        }])

        if st.button("🔍 Predict Fraud"):
            prob = pipeline.predict_proba(input_df)[0][1]

            # ✅ FINAL PIPELINE LOGIC (0.5 THRESHOLD)
            decision = "🚨 FRAUD" if prob >= 0.5 else "✅ NOT FRAUD"

            st.markdown("---")
            st.subheader("Prediction Result")

            st.write(f"**Fraud Probability:** {prob*100:.2f}%")
            st.write(f"**Final Decision:** {decision}")

            if decision == "🚨 FRAUD":
                st.error("⚠️ This transaction is classified as FRAUD.")
            else:
                st.success("✔️ This transaction is classified as NOT FRAUD.")

    # =============================
    # MODE 2: REAL DATA TESTING
    # =============================
    else:
        st.subheader("Test Using Real Dataset")

        row_id = st.number_input(
            "Select Row Number",
            min_value=0,
            max_value=len(df) - 1,
            value=0
        )

        sample = df.iloc[[row_id]]
        X_sample = sample.drop("isFraud", axis=1)

        if st.button("🔍 Predict This Transaction"):
            prob = pipeline.predict_proba(X_sample)[0][1]

            # ✅ FINAL PIPELINE LOGIC (0.5 THRESHOLD)
            decision = "🚨 FRAUD" if prob >= 0.5 else "✅ NOT FRAUD"

            st.markdown("---")
            st.subheader("Transaction Details")
            st.dataframe(sample)

            st.subheader("Prediction Result")
            st.write(f"**Fraud Probability:** {prob*100:.2f}%")
            st.write(f"**Final Decision:** {decision}")
