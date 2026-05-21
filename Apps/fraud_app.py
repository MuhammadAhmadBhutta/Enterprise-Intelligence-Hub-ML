# Location: Apps/fraud_app.py
import os
import streamlit as st
import pandas as pd
from pycaret.classification import load_model, predict_model

st.set_page_config(
    page_title="Financial Fraud Guard",
    page_icon="🛡️",
    layout="wide"
)

# 1. Resolve relative model path safely
MODEL_PATH = "Models/fraud_pipeline"
if not os.path.exists(f"{MODEL_PATH}.pkl"):
    MODEL_PATH = "../Models/fraud_pipeline"

@st.cache_resource
def load_pycaret_pipeline(path):
    return load_model(path)

try:
    pipeline = load_pycaret_pipeline(MODEL_PATH)
except Exception as e:
    st.error(f"Could not load the model pipeline. Verification path tried: {MODEL_PATH}.pkl")
    st.stop()

# 2. UI Header Layout
st.title("🛡️ Enterprise Intelligence Hub: Financial Fraud Guard")
st.markdown("""
This module analyzes transaction metadata in real-time to isolate anomalous patterns 
and flag high-risk transfers before clearance processing.
""")
st.divider()  # FIXED: Replaced invalid st.hr() with st.divider()

# 3. Create Multi-Column Form Layout for User Inputs
st.subheader("Transaction Metadata Entry")

col1, col2, col3 = st.columns(3)

with col1:
    transaction_amount = st.number_input("Transaction Amount ($)", min_value=0.0, max_value=100000.0, value=250.0, step=10.0)
    avg_monthly_balance = st.number_input("Avg Monthly Balance ($)", min_value=0.0, max_value=1000000.0, value=5000.0, step=100.0)
    account_age_days = st.number_input("Account Age (Days)", min_value=0, max_value=10000, value=365, step=10)
    payment_channel = st.selectbox("Payment Channel", ["Online", "Mobile App", "ATM", "In-Branch"])

with col2:
    login_attempts = st.slider("Login Attempts (Current Session)", min_value=1, max_value=10, value=1)
    failed_transactions_last_30d = st.slider("Failed Transactions (Last 30 Days)", min_value=0, max_value=10, value=0)
    daily_transaction_count = st.number_input("Daily Transaction Count", min_value=0, max_value=200, value=3, step=1)
    payment_method = st.selectbox("Payment Method", ["Credit Card", "Debit Card", "ACH Transfer", "Wire Transfer", "Crypto"])

with col3:
    device_risk_score = st.slider("Device Risk Score", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
    geo_distance_km = st.number_input("Geo Distance from Home (KM)", min_value=0.0, max_value=20000.0, value=10.0, step=1.0)
    session_duration_minutes = st.number_input("Session Duration (Minutes)", min_value=0.0, max_value=120.0, value=15.0, step=1.0)
    authentication_type = st.selectbox("Authentication Type", ["Password", "PIN", "2FA SMS", "Biometric", "None"])

# Advanced Indicators Expandable Section
with st.expander("Advanced Network & Risk Indicators"):
    col4, col5, col6, col7 = st.columns(4)
    with col4:
        transfer_frequency = st.slider("Transfer Frequency Score", min_value=0.0, max_value=1.0, value=0.2)
    with col5:
        anomaly_score = st.slider("Engine Anomaly Score", min_value=0.0, max_value=1.0, value=0.15)
    with col6:
        transaction_velocity_score = st.slider("Transaction Velocity Score", min_value=0.0, max_value=1.0, value=0.1)
    with col7:
        transaction_time_hour = st.slider("Hour of Day", min_value=0, max_value=23, value=14)
        card_present_flag = st.checkbox("Card Present", value=True)
        international_transaction_flag = st.checkbox("International Transaction", value=False)
        suspicious_ip_flag = st.checkbox("Suspicious IP Address", value=False)

# Convert checkboxes to binary flags matching updated dataset structure
card_present_val = 1 if card_present_flag else 0
intl_val = 1 if international_transaction_flag else 0
suspicious_val = 1 if suspicious_ip_flag else 0

# 4. Engine Processing & Prediction Logic
st.markdown("---")
if st.button("📊 Evaluate Risk Profile", type="primary"):
    
    # Pack variables with matching training feature strings
    input_data = pd.DataFrame([{
        'transaction_amount': transaction_amount,
        'login_attempts': login_attempts,
        'device_risk_score': device_risk_score,
        'transfer_frequency': transfer_frequency,
        'anomaly_score': anomaly_score,
        'account_age_days': account_age_days,
        'transaction_time_hour': transaction_time_hour,
        'failed_transactions_last_30d': failed_transactions_last_30d,
        'avg_monthly_balance': avg_monthly_balance,
        'daily_transaction_count': daily_transaction_count,
        'geo_distance_km': geo_distance_km,
        'session_duration_minutes': session_duration_minutes,
        'transaction_velocity_score': transaction_velocity_score,
        'payment_channel': payment_channel,
        'payment_method': payment_method,
        'authentication_type': authentication_type,
        'card_present_flag': card_present_val,
        'international_transaction_flag': intl_val,
        'suspicious_ip_flag': suspicious_val
    }])
    
    # Generate pipeline prediction
    predictions = predict_model(pipeline, data=input_data)
    
    # --- FIXED: SAFE EXTRACTION LOGIC TO PREVENT KEYERROR ---
    if 'prediction_label' in predictions.columns:
        prediction_class = predictions['prediction_label'].iloc[0]
    elif 'fraud_flag' in predictions.columns:
        prediction_class = predictions['fraud_flag'].iloc[0]
    else:
        prediction_class = predictions.iloc[:, -1].iloc[0]

    if 'prediction_score' in predictions.columns:
        confidence_score = predictions['prediction_score'].iloc[0]
    else:
        confidence_score = 1.0  # Safe fallback value if score isn't returned
    # --------------------------------------------------------
    
    # 5. Conditional UI Response Rendering
    st.subheader("Security Diagnostic Result")
    
    if str(prediction_class) in ['1', '1.0', 'True']:
        st.error(f"### 🚨 HIGH RISK: SUSPICIOUS TRANSACTION DETECTED")
        st.markdown(f"""
        **System Recommendation:** Freeze settlement processing immediately and route to a compliance security analyst.
        *   **Risk Engine Status:** Fraud Flag Triggered
        *   **Model Confidence Assessment:** {confidence_score * 100:.2f}%
        """)
    else:
        st.success(f"### ✅ APPROVED: TRANSACTION IS SAFE")
        st.markdown(f"""
        **System Recommendation:** Allow standard clearance processing to proceed normally.
        *   **Risk Engine Status:** Normal Activity Verified
        *   **Model Confidence Assessment:** {confidence_score * 100:.2f}%
        """)