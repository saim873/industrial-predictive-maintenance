
import streamlit as st
import pandas as pd
import joblib

# Load trained model and preprocessor
model = joblib.load("best_machine_failure_model.pkl")
preprocessor = joblib.load("machine_preprocessor.pkl")

# Page configuration
st.set_page_config(
    page_title="Industrial Predictive Maintenance",
    page_icon="🏭",
    layout="wide"
)

# Dashboard title
st.title("🏭 Industrial Predictive Maintenance System")

st.write(
    "Machine Learning Based Machine Failure Prediction"
)

st.divider()

# Sidebar
st.sidebar.header("Machine Parameters")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

air_temp = st.sidebar.number_input(
    "Air Temperature (K)",
    min_value=295.3,
    max_value=304.5,
    value=300.5
)

process_temp = st.sidebar.number_input(
    "Process Temperature (K)",
    min_value=305.7,
    max_value=313.8,
    value=310.2
)

rpm = st.sidebar.number_input(
    "Rotational Speed (rpm)",
    min_value=1168,
    max_value=2886,
    value=1500
)

torque = st.sidebar.number_input(
    "Torque (Nm)",
    min_value=3.8,
    max_value=76.6,
    value=40.0
)

tool_wear = st.sidebar.number_input(
    "Tool Wear (min)",
    min_value=0,
    max_value=253,
    value=100
)

# Main dashboard
st.subheader("Machine Information")

col1, col2, col3 = st.columns(3)

col1.metric("Air Temperature", f"{air_temp} K")
col2.metric("Rotational Speed", f"{rpm} rpm")
col3.metric("Tool Wear", f"{tool_wear} min")

st.divider()

# Prediction button
if st.button("Predict Machine Failure", type="primary"):

    input_data = pd.DataFrame({
        "Type": [machine_type],
        "Air temperature [K]": [air_temp],
        "Process temperature [K]": [process_temp],
        "Rotational speed [rpm]": [rpm],
        "Torque [Nm]": [torque],
        "Tool wear [min]": [tool_wear]
    })

    # Preprocess input
    processed_data = preprocessor.transform(input_data)

    # Model prediction
    prediction = model.predict(processed_data)[0]

    probability = model.predict_proba(
        processed_data
    )[0][1]

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    col1.metric(
        "Failure Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:

        col2.error("⚠️ Machine Failure Predicted")

        st.warning(
            "The model predicts a possible machine failure. "
            "Inspect the machine and arrange maintenance."
        )

    else:

        col2.success("✅ No Machine Failure Predicted")

        st.success(
            "The model predicts normal machine operation."
        )

    st.caption(
        "Predictions are estimates from a trained ML model, "
        "not guarantees of actual machine condition."
    )

st.divider()

st.subheader("About This Project")

st.write("""
This project uses Machine Learning algorithms to estimate
industrial machine failure based on operating parameters.

Models explored:
- Logistic Regression
- Decision Tree
- Random Forest

Dataset: AI4I 2020 Predictive Maintenance Dataset.
""")
