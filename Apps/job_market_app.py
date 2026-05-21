# Location: Apps/job_market_app.py
import os
import streamlit as st
import pandas as pd
from pycaret.regression import load_model, predict_model

# App Page Layout Configuration
st.set_page_config(
    page_title="Job Market Insights",
    page_icon="📈",
    layout="wide"
)

# 1. Resolve relative model path safely regardless of terminal invocation root
MODEL_PATH = "Models/job_insights_pipeline"
if not os.path.exists(f"{MODEL_PATH}.pkl"):
    MODEL_PATH = "../Models/job_insights_pipeline"

@st.cache_resource
def load_regression_pipeline(path):
    """Caches model artifact in memory to prevent slow re-loads during widget adjustments."""
    return load_model(path)

try:
    pipeline = load_regression_pipeline(MODEL_PATH)
except Exception as e:
    st.error(f"Could not load the regression pipeline. Path verification failed for: {MODEL_PATH}.pkl")
    st.stop()

# 2. UI Layout & Headers
st.title("📈 Enterprise Intelligence Hub: Job Market Insights")
st.markdown("""
Predict job posting application traffic and demand volume based on location, compensation structures, 
seniority levels, and visibility metrics.
""")
st.divider()

# 3. Multi-Column Input Parameters Structure
st.subheader("Position Parameters")
col1, col2 = st.columns(2)

with col1:
    work_type = st.selectbox("Work Arrangement", ["FULL_TIME", "PART_TIME", "CONTRACT", "INTERNSHIP", "TEMPORARY"])
    level = st.selectbox("Seniority Level", ["Associate", "Mid-Senior level", "Director", "Entry level", "Executive", "Intern"])
    job_location = st.text_input("Job Location/Region", value="New York, NY")
    job_domain = st.text_input("Job Domain / Industry Code", value="it")

with col2:
    pay_period = st.selectbox("Pay Interval", ["YEARLY", "MONTHLY", "WEEKLY", "HOURLY"])
    compensation = st.number_input("Base Compensation Value ($)", min_value=0.0, value=95000.0, step=5000.0)
    views = st.number_input("Expected View Count (Visibility)", min_value=0, value=120, step=10)
    
    # Render switches or checkboxes for logical flags
    c1, c2 = st.columns(2)
    with c1:
        remote_allowed = st.checkbox("Remote Allowed", value=True)
    with c2:
        sponsored = st.checkbox("Sponsored (Paid Traffic Add)", value=False)

# Convert boolean flags to structural categorical strings/floats expected by your PyCaret setup
remote_val = 1.0 if remote_allowed else 0.0
sponsored_val = 1.0 if sponsored else 0.0

# 4. Prediction Core Execution
st.markdown("---")
if st.button("🚀 Forecast Application Demand", type="primary"):
    
    # Construct input vector matching the pipeline schema columns exactly
    input_df = pd.DataFrame([{
        'pay_period': pay_period,
        'work_type': work_type,
        'job_location': job_location,
        'remote_allowed': remote_val,
        'views': views,
        'level': level,
        'sponsored': sponsored_val,
        'compensation': compensation,
        'job_domain': job_domain
    }])
    
    # Pass inputs directly through the pre-processing and model inference steps
    predictions = predict_model(pipeline, data=input_df)
    
    # PyCaret Regression appends forecasts to the 'prediction_label' column
    predicted_applies = predictions['prediction_label'].iloc[0]
    
    # Prevent illogical negative application outputs if model variance swings below zero
    final_display_count = max(0, int(round(predicted_applies)))

    # 5. Render Output Metrics Dashboard
    st.subheader("Demand Prediction Assessment")
    
    # Visually stunning KPI tracking card setup
    m_col1, m_col2, m_col3 = st.columns([1, 1, 2])
    with m_col1:
        st.metric(
            label="Forecasted Application Count", 
            value=f"{final_display_count:,} Applies", 
            delta=f"{int(views - final_display_count)} views-to-app gap",
            delta_color="off"
        )
    with m_col2:
        # Simple rule-of-thumb categorization for context
        if final_display_count < 15:
            demand_tier = "Low Volume Demand"
        elif final_display_count <= 50:
            demand_tier = "Moderate Demand"
        else:
            demand_tier = "High-Velocity Position"
            
        st.metric(label="Market Competition Class", value=demand_tier)
        
    with m_col3:
        # Contextual insights based on values input
        st.info(f"""
        **Pipeline Analysis Insights:**  
        With an allocation of **{views} view iterations**, this configuration is expected to yield approximately **{final_display_count} application submittals**. To increase this number, consider modifying the position parameters (such as adjusting the **Work Arrangement** to allow Remote options or boosting the baseline compensation scale).
        """)