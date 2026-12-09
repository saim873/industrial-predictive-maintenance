
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# INDUSTRIAL PREDICTIVE MAINTENANCE SYSTEM
# ==========================================

st.set_page_config(
    page_title="Industrial Predictive Maintenance",
    page_icon="🏭",
    layout="wide"
)

# LOAD MODEL AND PREPROCESSOR
@st.cache_resource
def load_files():
    model = joblib.load("best_machine_failure_model.pkl")
    preprocessor = joblib.load("machine_preprocessor.pkl")
    return model, preprocessor

try:
    model, preprocessor = load_files()
except Exception as e:
    st.error("Could not load model files.")
    st.code(str(e))
    st.stop()

# TITLE
st.title("🏭 Industrial Predictive Maintenance System")
st.write(
    "An ML-based system that predicts possible machine failures "
    "using machine operating parameters."
)

st.divider()

# SIDEBAR - MACHINE PARAMETERS
st.sidebar.header("⚙️ Machine Parameters")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

air_temp = st.sidebar.slider(
    "Air Temperature (K)", 295.3, 304.5, 300.5
)

process_temp = st.sidebar.slider(
    "Process Temperature (K)", 305.7, 313.8, 310.2
)

rotational_speed = st.sidebar.slider(
    "Rotational Speed (RPM)", 1168, 2886, 1500
)

torque = st.sidebar.slider(
    "Torque (Nm)", 3.8, 76.6, 40.0
)

tool_wear = st.sidebar.slider(
    "Tool Wear (minutes)", 0, 253, 100
)

# MACHINE PARAMETERS DASHBOARD
st.subheader("📊 Current Machine Parameters")

col1, col2, col3 = st.columns(3)

col1.metric("Air Temperature", f"{air_temp:.2f} K")
col2.metric("Rotational Speed", f"{rotational_speed} RPM")
col3.metric("Tool Wear", f"{tool_wear} min")

st.divider()

# MACHINE FAILURE PREDICTION
st.subheader("🔍 Machine Failure Prediction")

if st.button("Predict Machine Condition", type="primary"):

    input_data = pd.DataFrame({
        "Type": [machine_type],
        "Air temperature [K]": [air_temp],
        "Process temperature [K]": [process_temp],
        "Rotational speed [rpm]": [rotational_speed],
        "Torque [Nm]": [torque],
        "Tool wear [min]": [tool_wear]
    })

    try:
        processed_data = preprocessor.transform(input_data)
        prediction = model.predict(processed_data)[0]

        st.subheader("Prediction Results")

        if hasattr(model, "predict_proba"):
            score = model.predict_proba(processed_data)[0][1]

            st.metric(
                "Model Failure Score",
                f"{score * 100:.2f}%"
            )

            st.caption(
                "This is the model's estimated score, "
                "not a guaranteed real-world failure probability."
            )

        if prediction == 1:
            st.error("⚠️ MACHINE FAILURE PREDICTED")
            st.warning(
                "The model predicts a possible machine failure. "
                "Inspection and maintenance may be needed."
            )
        else:
            st.success("✅ NO MACHINE FAILURE PREDICTED")
            st.info(
                "The model predicts normal machine operation "
                "for these input parameters."
            )

    except Exception as e:
        st.error("Prediction could not be completed.")
        st.code(str(e))

st.divider()

# MODEL PERFORMANCE EVALUATION
st.header("📈 Model Performance Evaluation")

st.write(
    "Results obtained using the 20% held-out test dataset."
)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", "97.75%")
col2.metric("Precision", "69.49%")
col3.metric("Recall", "60.29%")
col4.metric("F1 Score", "64.57%")
col5.metric("ROC-AUC", "79.68%")

st.caption(
    "These are test-set evaluation results, not live prediction metrics."
)

st.divider()

# CONFUSION MATRIX
st.subheader("🔢 Confusion Matrix")

confusion_matrix = pd.DataFrame(
    [[1914, 18], [27, 41]],
    index=["Actual Normal", "Actual Failure"],
    columns=["Predicted Normal", "Predicted Failure"]
)

st.dataframe(
    confusion_matrix,
    use_container_width=True
)

st.write("Interpretation:")
st.write("- 1914 normal machines correctly predicted.")
st.write("- 41 machine failures correctly predicted.")
st.write("- 18 normal machines incorrectly predicted as failures.")
st.write("- 27 failures incorrectly predicted as normal.")

st.divider()

# MODEL COMPARISON
st.subheader("📊 Model Comparison")

comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [82.45, 97.75, 97.90],
    "F1 Score": [24.19, 64.57, 58.00]
})

st.dataframe(
    comparison,
    use_container_width=True
)

st.write("Accuracy Comparison")
st.bar_chart(
    comparison.set_index("Model")[["Accuracy"]]
)

st.write("F1 Score Comparison")
st.bar_chart(
    comparison.set_index("Model")[["F1 Score"]]
)

st.info(
    "Decision Tree was selected as the final model because "
    "it achieved the highest F1 score among the three models."
)

st.divider()

# FEATURE IMPORTANCE
st.subheader("🎯 Feature Importance")

if hasattr(model, "feature_importances_"):
    try:
        feature_names = preprocessor.get_feature_names_out()

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index("Feature")
        )

        st.dataframe(
            importance_df,
            use_container_width=True
        )

    except Exception as e:
        st.warning("Feature importance could not be displayed.")
        st.caption(str(e))
else:
    st.info("Feature importance is not available for this model.")

st.divider()

# ABOUT PROJECT
st.header("ℹ️ About This Project")

st.write("""
Industrial Predictive Maintenance System uses Machine Learning
to predict possible machine failures from operating parameters.

Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI)

Machine Learning Algorithms:
- Logistic Regression
- Decision Tree
- Random Forest

Final Selected Model: Decision Tree

Input Features:
- Machine Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

Target:
Machine Failure (0 = Normal, 1 = Failure)
""")

st.caption(
    "Developed as a Machine Learning Predictive Maintenance Project."
)
