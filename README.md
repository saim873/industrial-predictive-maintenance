# 🏭 Industrial Predictive Maintenance System

A Machine Learning-based prototype that classifies machine operating conditions as **Normal (0)** or **Machine Failure (1)** using the AI4I 2020 Predictive Maintenance Dataset. The trained model is deployed through an interactive Streamlit dashboard.

## 🚀 Live Demo

[Open the Industrial Predictive Maintenance Dashboard](https://industrial-predictive-maintenance-vuxwomsbhhlnsckqjqrjej.streamlit.app/)

## 📌 Project Overview

Unexpected machine failures can interrupt production and increase maintenance costs. This project demonstrates how Machine Learning can analyze machine operating parameters and predict whether a machine's current input conditions indicate a normal or failure state.

Users manually enter machine parameters through the dashboard and receive a prediction.

> **Scope:** This is a working ML dashboard prototype. It does not connect to physical sensors, PLCs, Arduino, or IoT devices. It does not continuously monitor machines or estimate exact remaining useful life (RUL) or time-to-failure.

## 📊 Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset  
**Records:** 10,000  
**Original Features:** 14  
**Missing Values:** 0 reported during notebook inspection  
**Target:** `Machine failure`

- `0` = No machine failure
- `1` = Machine failure

### Class Distribution

| Class | Records | Percentage |
|---|---:|---:|
| Normal | 9,661 | 96.61% |
| Failure | 339 | 3.39% |

## ⚙️ Input Features

The model uses six input features:

1. `Type` — Machine type (L, M, or H)
2. `Air temperature [K]`
3. `Process temperature [K]`
4. `Rotational speed [rpm]`
5. `Torque [Nm]`
6. `Tool wear [min]`

`UDI`, `Product ID`, and failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) were excluded from model inputs. Failure-mode flags were excluded to avoid target leakage.

## 🧠 Machine Learning Workflow

1. Load and inspect the dataset.
2. Select six input features and the `Machine failure` target.
3. Split the data into 80% training (8,000 records) and 20% testing (2,000 records).
4. Use stratified splitting with `random_state=42`.
5. Scale numerical features using `StandardScaler`.
6. Encode machine type using `OneHotEncoder(handle_unknown="ignore")`.
7. Train and evaluate three Machine Learning algorithms:
   - Logistic Regression
   - Decision Tree
   - Random Forest
8. Compare model performance using Accuracy, Precision, Recall, and F1 Score.
9. Select the Decision Tree based on its highest F1 Score.
10. Save the trained model and fitted preprocessor using Joblib.
11. Load the saved artifacts in the Streamlit application for predictions.

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 82.45% | 14.18% | 82.35% | 24.19% |
| Decision Tree | 97.75% | 69.49% | 60.29% | 64.57% |
| Random Forest | 97.90% | 90.62% | 42.65% | 58.00% |

### Selected Model: Decision Tree

The Decision Tree was selected because it achieved the highest F1 Score (64.57%) among the three evaluated models.

**Additional Evaluation Results:**

- ROC-AUC: 79.68%
- Test-set actual failures: 68
- True Positives: 41
- False Negatives: 27

**Confusion Matrix:**

```text
[[1914, 18],
 [  27, 41]]
```

The dataset is imbalanced, so accuracy alone is not enough to evaluate performance. The model detected 41 out of 68 actual failures and missed 27. This limitation is important when considering real-world applications.

## 🖥️ Dashboard Features

The deployed Streamlit dashboard includes:

- Machine type selection (L, M, H)
- Operating parameter controls
- Machine failure prediction
- Normal / Failure result display
- Model score display
- Technical prediction details
- Prediction history for the current session
- CSV download of prediction history
- Clear-history control
- Model performance metrics
- Confusion matrix visualization
- Model comparison visualization
- Feature importance visualization
- Project information section

**Important Notes:**

- Prediction history is session-based and is not stored in a permanent database.
- The displayed score is the Decision Tree's class score, not a calibrated guarantee of real-world failure probability. Decision Trees can produce extreme scores such as 0% or 100%.

## 🛠️ Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Google Colab
- GitHub
- Streamlit Community Cloud

## 📁 Repository Structure

```text
industrial-predictive-maintenance/
│
├── app.py
├── requirements.txt
├── best_machine_failure_model.pkl
├── machine_preprocessor.pkl
└── README.md
```

| File | Description |
|---|---|
| `app.py` | Streamlit dashboard application |
| `requirements.txt` | Required Python dependencies |
| `best_machine_failure_model.pkl` | Trained Decision Tree model |
| `machine_preprocessor.pkl` | Fitted preprocessing transformer |
| `README.md` | Project documentation |

## ▶️ Run Locally

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the Project Folder

```bash
cd industrial-predictive-maintenance
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** Keep both `.pkl` files in the same project directory as `app.py`.

## ⚠️ Limitations and Future Improvements

### Current Limitations

- No physical sensor or IoT integration.
- Machine parameters are entered manually.
- No live data streaming.
- No exact time-to-failure or remaining-useful-life prediction.
- No failure-mode classification.
- No permanent database-backed prediction history.
- No automated email/SMS alerts or maintenance scheduling.
- The selected model missed 27 of 68 actual failures in the test set.

### Future Improvements

- Improve failure detection recall.
- Evaluate different classification thresholds.
- Calibrate probability estimates.
- Validate the model on external machine datasets.
- Integrate real sensors and IoT devices after suitable hardware and safety validation.
- Add permanent database storage.
- Implement automated maintenance alerts.
- Explore Remaining Useful Life (RUL) prediction as a separate modelling task.

## ⚖️ Disclaimer

This project is developed for academic and learning purposes. Its predictions are estimates generated by a Machine Learning model trained on a public dataset. They are not a guarantee of actual machine condition and should not be used as the sole basis for safety-critical maintenance decisions.

## 📚 Dataset Reference

AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository.

---

**Developed as a Machine Learning and Predictive Maintenance project.**
