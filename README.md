# An Intelligent Heart Disease Prediction Framework Using Machine Learning
### Web Application: **CardioSense**

---

## 📌 Executive Summary

**CardioSense** is a clinical decision-support web application and explainable machine learning framework designed for early detection, multi-model consensus, and explainable risk stratification of cardiovascular diseases. 

The framework systematically trains, tunes, and evaluates five premier machine learning algorithms (**XGBoost, Logistic Regression, Support Vector Machine (SVM), Random Forest, and K-Nearest Neighbors (KNN)**), applies **GridSearchCV hyperparameter optimization**, enforces **Stratified 5-Fold Cross-Validation**, and delivers transparent interpretability via **SHAP (SHapley Additive exPlanations)**.

Additionally, **CardioSense** incorporates a verified **Nearby Doctors in Hospitals** directory, enabling patients to locate specialized cardiologists, find 24/7 cardiac emergency centers, and book consultations directly.

---

## 🩺 System Capabilities & Architecture

1. **5 Supervised Machine Learning Algorithms**:
   - **XGBoost (Extreme Gradient Boosting)**: Gradient boosted decision trees optimized with regularized objective loss.
   - **Logistic Regression**: Linear diagnostic baseline with L2 penalty and probability calibration.
   - **Support Vector Machine (SVM)**: Radial basis function (RBF) and linear kernels maximizing hyperplane margins.
   - **Random Forest Classifier**: Ensemble of 200 de-correlated decision trees with entropy/gini criteria.
   - **K-Nearest Neighbors (KNN)**: Non-parametric instance-based classifier utilizing Manhattan distance metrics.

2. **Hyperparameter Tuning via GridSearchCV**:
   - Exhaustive grid search over multi-dimensional parameter spaces (learning rates, estimators, depth, regularizations, neighbor weights).
   - Prevents underfitting and overfitting while selecting optimal estimator parameters.

3. **Stratified 5-Fold Cross-Validation**:
   - Class-balanced cross-validation computing Mean ± Standard Deviation across:
     - **Accuracy**
     - **Precision**
     - **Recall / Sensitivity**
     - **F1-Score**
     - **Area Under ROC Curve (ROC-AUC)**

4. **Explainable AI (XAI) via SHAP**:
   - **Global Explainability**: Identifies cohort-wide biomarker importance using `TreeExplainer` mean absolute Shapley values.
   - **Local Patient Explanations**: Instant patient-level waterfall breakdown indicating which clinical parameters increased cardiovascular risk (+) and which acted as protective factors (-).

5. **Nearby Doctors & Hospitals Directory**:
   - Searchable and filterable database of verified cardiologists across major metropolitan hospitals.
   - Filter by city/location, specialization (Interventional, Electrophysiology, Heart Failure, Surgery), 24/7 Emergency Cardiac Care, and Teleconsultation.
   - Real-time appointment scheduling workflow with persistent confirmation tokens (`CS-APT-XXXX`).
   - Hospital partner onboarding form to register new doctors and clinics dynamically.

---

## 📊 Dataset: UCI Cleveland Heart Disease

The framework trains on 13 multimodal clinical and angiographic features:
- `age`: Age in years
- `sex`: Biological sex (1 = Male, 0 = Female)
- `cp`: Chest pain type (0: Typical Angina, 1: Atypical Angina, 2: Non-anginal, 3: Asymptomatic)
- `trestbps`: Resting blood pressure (mm Hg upon hospital admission)
- `chol`: Serum cholesterol (mg/dl)
- `fbs`: Fasting blood sugar > 120 mg/dl indicator
- `restecg`: Resting electrocardiographic results (0: Normal, 1: ST-T wave abnormality, 2: LV hypertrophy)
- `thalach`: Maximum heart rate achieved during exercise stress test
- `exang`: Exercise-induced angina (1 = Yes, 0 = No)
- `oldpeak`: ST depression induced by exercise relative to rest (mm)
- `slope`: Slope of peak exercise ST segment (0: Upsloping, 1: Flat, 2: Downsloping)
- `ca`: Number of major coronary vessels (0-3) visualized by fluoroscopy
- `thal`: Thallium nuclear perfusion defect (1: Normal, 2: Fixed, 3: Reversible)
- `target`: 1 = Heart Disease Detected, 0 = Normal / Healthy

---

## 🚀 Quick Start & Launch Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Pip

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-train and Tune All Models
```bash
python src/train.py
```
*Executes GridSearchCV, runs 5-Fold Cross-Validation, calculates SHAP attributions, and updates saved models.*

### 3. Launch the CardioSense Web Application
```bash
python run.py
```
*Or:*
```bash
python app.py
```
The application will launch on `http://127.0.0.1:5000` (or the next available port) and open your browser automatically.

### 4. Run the Automated Test Suite
```bash
python test_app.py
```

---

## 📁 Project Directory Layout

```
d:\MINI\
├── app.py                      # Flask application server & REST APIs
├── run.py                      # Production launcher with port detection & browser launch
├── test_app.py                 # Automated diagnostic test suite (9 test categories)
├── requirements.txt            # Python dependencies
├── README.md                   # Complete documentation
├── data\
│   ├── heart.csv               # UCI Cleveland Heart Disease dataset (Cleaned & Validated)
│   ├── doctors.json            # Verified cardiology specialists & hospitals database
│   └── appointments.json       # Confirmed consultation bookings
├── models\
│   ├── best_params.json        # Optimal hyperparameters from GridSearchCV
│   ├── cv_results.json         # 5-Fold Stratified Cross-Validation metrics
│   ├── test_metrics.json       # Holdout test set metrics (Accuracy, Precision, Recall, F1, AUC)
│   ├── roc_data.json           # Receiver Operating Characteristic curve coordinates
│   ├── confusion_matrices.json # True/False Positives & Negatives per algorithm
│   ├── shap_summary.json       # Precomputed SHAP feature importance & distributions
│   ├── scaler.joblib           # Fitted StandardScaler
│   ├── shap_tree_explainer.joblib # Trained TreeExplainer artifact
│   ├── xgboost_model.joblib    # Trained XGBoost model
│   ├── logistic_regression_model.joblib # Trained Logistic Regression model
│   ├── svm_model.joblib        # Trained SVM model
│   ├── random_forest_model.joblib # Trained Random Forest model
│   └── knn_model.joblib        # Trained KNN model
├── src\
│   ├── __init__.py
│   ├── data_loader.py          # Preprocessing, normalization, and summary statistics
│   ├── train.py                # GridSearchCV, Stratified K-Fold CV, and SHAP pipeline
│   ├── predictor.py            # Real-time multi-model inference & local SHAP interpreter
│   └── doctor_service.py       # Nearby doctor search, filtering, and booking service
├── static\
│   ├── css\style.css           # Custom clinical styling, heartbeat animations, print layout
│   └── js\app.js               # Frontend JavaScript logic
└── templates\
    ├── base.html               # Responsive layout, top emergency banner, navigation
    ├── index.html              # Executive dashboard, model comparison, pipeline overview
    ├── predict.html            # Patient risk predictor, circular gauge, and SHAP waterfall
    ├── doctors.html            # Dedicated Nearby Doctors in Hospitals page & booking modal
    ├── models_benchmark.html   # Performance charts, ROC curves, GridSearchCV parameters
    ├── shap_analysis.html      # SHAP Explainability Lab and clinical interpretation matrix
    └── dataset.html            # Cleveland dataset explorer & feature dictionary
```

---

## 🌐 Web Application Pages & Endpoints

| Route | Method | Description |
|---|---|---|
| `/` | `GET` | Executive Dashboard: Key metrics, model leaderboards, and system workflow |
| `/predict` | `GET` | Patient Diagnosis: Form with presets, risk gauge, consensus, and SHAP waterfall |
| `/doctors` | `GET` | **Nearby Doctors**: Searchable database of cardiologists and hospitals |
| `/models-benchmark` | `GET` | ML Benchmarks: GridSearchCV parameters, 5-fold CV table, ROC curves |
| `/shap-analysis` | `GET` | SHAP Lab: Global feature importance, TreeExplainer details, directional impact |
| `/dataset` | `GET` | Dataset Explorer: 13 clinical biomarkers, distributions, and sample records |
| `/api/predict` | `POST` | REST API for patient risk prediction and instant SHAP attributions |
| `/api/doctors` | `GET` | REST API to filter doctors by city, specialty, emergency, and rating |
| `/api/book-appointment` | `POST` | REST API to book an appointment and generate a confirmed token |
| `/api/add-doctor` | `POST` | REST API for onboarding new doctors or clinics into the directory |

---

## 🏆 Model Performance Benchmark Summary

| Algorithm | Holdout Accuracy | Precision | Recall | F1-Score | ROC-AUC | Optimal Hyperparameters |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **85.25%** | **88.00%** | **78.57%** | **0.8302** | **0.9156** | `C=0.01`, `solver='liblinear'`, `penalty='l2'` |
| **Support Vector Machine (SVM)** | **85.25%** | **91.30%** | 75.00% | 0.8235 | 0.9037 | `C=0.1`, `gamma='auto'`, `kernel='rbf'` |
| **Random Forest** | 81.97% | 86.96% | 71.43% | 0.7843 | **0.9123** | `n_estimators=200`, `max_depth=4`, `criterion='gini'` |
| **XGBoost** | 81.97% | 86.96% | 71.43% | 0.7843 | 0.9069 | `n_estimators=100`, `max_depth=3`, `learning_rate=0.05` |
| **K-Nearest Neighbors (KNN)** | 80.33% | 86.36% | 67.86% | 0.7600 | **0.9172** | `n_neighbors=11`, `weights='uniform'`, `metric='manhattan'` |
