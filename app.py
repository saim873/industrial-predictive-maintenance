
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

# ==========================================
# LOAD TRAINED MODEL AND PREPROCESSOR
# ==========================================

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

# ==========================================
# TITLE
# ==========================================

st.title("🏭 Industrial Predictive Maintenance System")

st.write(
    "An intelligent Machine Learning system designed to "
    "predict possible industrial machine failures using "
    "operating parameters."
)

st.caption(
    "AI4I 2020 Predictive Maintenance Dataset | "
    "Machine Learning Dashboard"
)

st.divider()

# ==========================================
# SIDEBAR - MACHINE PARAMETERS
# ==========================================

st.sidebar.header("⚙️ Machine Parameters")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

air_temp = st.sidebar.slider(
    "Air Temperature (K)",
    295.3, 304.5, 300.5
)

process_temp = st.sidebar.slider(
    "Process Temperature (K)",
    305.7, 313.8, 310.2
)

rotational_speed = st.sidebar.slider(
    "Rotational Speed (RPM)",
    1168, 2886, 1500
)

torque = st.sidebar.slider(
    "Torque (Nm)",
    3.8, 76.6, 40.0
)

tool_wear = st.sidebar.slider(
    "Tool Wear (minutes)",
    0, 253, 100
)

# ==========================================
# CURRENT MACHINE PARAMETERS
# ==========================================

st.subheader("📊 Current Machine Parameters")

col1, col2, col3 = st.columns(3)

col1.metric("Air Temperature", f"{air_temp:.2f} K")
col2.metric("Rotational Speed", f"{rotational_speed} RPM")
col3.metric("Tool Wear", f"{tool_wear} min")

col4, col5, col6 = st.columns(3)

col4.metric("Process Temperature", f"{process_temp:.2f} K")
col5.metric("Torque", f"{torque:.2f} Nm")
col6.metric("Machine Type", machine_type)

st.divider()


# ==========================================
# MACHINE FAILURE PREDICTION
# ==========================================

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

        probabilities = model.predict_proba(processed_data)[0]

        classes = list(model.classes_)

        failure_index = classes.index(1)

        score = probabilities[failure_index] * 100

        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        result_col1.metric(
            "Model Failure Score",
            f"{score:.4f}%"
        )

        if prediction == 1:
            result_col2.error("⚠️ FAILURE PREDICTED")
            st.warning(
                "The model predicts a possible machine failure."
            )
        else:
            result_col2.success("✅ NORMAL CONDITION")
            st.success(
                "The model predicts normal machine operation."
            )

        # Diagnostic information
        with st.expander("Technical Prediction Details"):
            st.write("Model classes:", classes)
            st.write("Raw prediction:", int(prediction))
            st.write("Class probabilities:", probabilities)

        st.caption(
            "This is a model score, not a guaranteed "
            "real-world failure probability."
        )

    except Exception as e:
        st.error("Prediction could not be completed.")
        st.exception(e)


# ==========================================
# MODEL PERFORMANCE EVALUATION
# ==========================================

st.header("📈 Model Performance Evaluation")

st.write(
    "Performance results obtained using the "
    "20% held-out test dataset."
)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", "97.75%")
col2.metric("Precision", "69.49%")
col3.metric("Recall", "60.29%")
col4.metric("F1 Score", "64.57%")
col5.metric("ROC-AUC", "79.68%")

st.caption(
    "These metrics represent offline test-set evaluation, "
    "not live prediction performance."
)

st.divider()

# ==========================================
# CONFUSION MATRIX
# ==========================================

st.subheader("🔢 Confusion Matrix")

st.write(
    "Comparison between actual machine conditions "
    "and model predictions."
)

confusion_matrix = pd.DataFrame(
    [[1914, 18], [27, 41]],
    index=["Actual Normal", "Actual Failure"],
    columns=["Predicted Normal", "Predicted Failure"]
)

# Display without matplotlib dependency
st.dataframe(
    confusion_matrix,
    use_container_width=True
)

st.markdown("**Interpretation:**")

cm1, cm2 = st.columns(2)

cm1.metric("Correct Normal Predictions", "1,914")
cm1.metric("Correct Failure Predictions", "41")

cm2.metric("False Alarms", "18")
cm2.metric("Missed Failures", "27")

st.divider()


# ==========================================
# MODEL COMPARISON
# ==========================================

st.header("📊 Machine Learning Model Comparison")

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

st.subheader("Accuracy Comparison")

accuracy_chart = comparison.set_index("Model")[["Accuracy"]]

st.bar_chart(accuracy_chart)

st.subheader("F1 Score Comparison")

f1_chart = comparison.set_index("Model")[["F1 Score"]]

st.bar_chart(f1_chart)

st.info(
    "Decision Tree was selected as the final model because "
    "it achieved the highest F1 score among the three models."
)

st.divider()


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

st.header("🎯 Feature Importance")

st.write(
    "Feature importance shows how much each input feature "
    "contributes to the Decision Tree model's predictions."
)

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
            importance_df,
            x="Feature",
            y="Importance"
        )

        st.dataframe(
            importance_df.style.format({
                "Importance": "{:.4f}"
            }),
            use_container_width=True
        )

    except Exception as e:
        st.warning(
            "Feature importance could not be displayed."
        )
        st.caption(str(e))

else:
    st.info(
        "Feature importance is not available for this model."
    )

st.divider()

# ==========================================
# ABOUT PROJECT
# ==========================================

st.header("ℹ️ About This Project")

st.write("""
### Industrial Predictive Maintenance System

This project uses Machine Learning to predict possible
industrial machine failures based on operating parameters.

**Dataset:**
AI4I 2020 Predictive Maintenance Dataset (UCI)

**Machine Learning Algorithms:**
- Logistic Regression
- Decision Tree
- Random Forest

**Final Selected Model:** Decision Tree

**Input Features:**
- Machine Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

**Prediction Target:**
Machine Failure

- 0 = Normal Operation
- 1 = Machine Failure
""")

st.divider()

# ==========================================
# FOOTER
# ==========================================

st.caption(
    "Industrial Predictive Maintenance System | "
    "Machine Learning Project"
)
