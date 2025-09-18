import streamlit as st
import requests

API_URL = "https://api.example.com/data" # Replace with your actual API URL()https://api.example.com/data

st.title("💳Credit Risk Prediction")

with st.form("credit_form"):
    c1,c2 = st.columns(2)
    with c1:
        loan_amnt = st.number_input("Loan Amount",min_value=500.0,value=10000.0,step=1000.0)
        annual_inc = st.number_input("Annual Income",min_value=0.0,value=60000.0,step=1000.0)
        dti = st.number_input("DTI (Debt to Income)",min_value=0.0,value=18.0,step=0.1)
    with c2:
        int_rate = st.text_input("Interest Rate (e.g., 13.5%)",value="13.5%")

    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {
        "loan_amnt": loan_amnt,
        "annual_inc": annual_inc,
        "dti": dti,
        "int_rate": int_rate
    }
    try:
        res = requests.post(f"{API_URL}/predict",json=payload,timeout=20)
        res.raise_for_status()
        out = res.json()
        st.success(f"Risk Score: {out['risk_score']:.3f}")
        if out["is_high_risk"]:
            st.error("⚠️ High Risk")
        else:
            st.info("✅ Low Risk")
    except Exception as e:
        st.error(f"API error: {e}")