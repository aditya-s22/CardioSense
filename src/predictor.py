import os
import json
import joblib
import numpy as np
import pandas as pd
try:
    from src.data_loader import FEATURE_NAMES, FEATURE_METADATA
except (ImportError, ModuleNotFoundError):
    from data_loader import FEATURE_NAMES, FEATURE_METADATA

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

class HeartDiseasePredictor:
    """
    Intelligent Prediction Engine supporting all 5 ML models (XGBoost, Logistic Regression,
    SVM, Random Forest, KNN), ensemble consensus, and patient-specific SHAP explainability.
    """
    def __init__(self):
        self.scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
        self.models = {
            'xgboost': joblib.load(os.path.join(MODELS_DIR, 'xgboost_model.joblib')),
            'logistic_regression': joblib.load(os.path.join(MODELS_DIR, 'logistic_regression_model.joblib')),
            'svm': joblib.load(os.path.join(MODELS_DIR, 'svm_model.joblib')),
            'random_forest': joblib.load(os.path.join(MODELS_DIR, 'random_forest_model.joblib')),
            'knn': joblib.load(os.path.join(MODELS_DIR, 'knn_model.joblib'))
        }
        
        # Load SHAP TreeExplainer
        shap_explainer_path = os.path.join(MODELS_DIR, 'shap_tree_explainer.joblib')
        if os.path.exists(shap_explainer_path):
            self.shap_explainer = joblib.load(shap_explainer_path)
        else:
            self.shap_explainer = None

        # Load metadata
        with open(os.path.join(MODELS_DIR, 'metadata.json')) as f:
            self.metadata = json.load(f)
        with open(os.path.join(MODELS_DIR, 'best_params.json')) as f:
            self.best_params = json.load(f)
        with open(os.path.join(MODELS_DIR, 'test_metrics.json')) as f:
            self.test_metrics = json.load(f)

    def validate_and_format_input(self, input_dict):
        """Converts raw form dictionary into valid numerical vector."""
        formatted = {}
        for feat in FEATURE_NAMES:
            val = input_dict.get(feat)
            if val is None or val == '':
                val = FEATURE_METADATA[feat]['default']
            formatted[feat] = float(val)
        return formatted

    def predict_patient(self, input_data, model_name='best'):
        """
        Runs heart disease risk inference, computes multi-model consensus,
        calculates local SHAP values, and formats clinical advice.
        """
        formatted_features = self.validate_and_format_input(input_data)
        feature_df = pd.DataFrame([formatted_features], columns=FEATURE_NAMES)
        scaled_features = self.scaler.transform(feature_df)
        scaled_df = pd.DataFrame(scaled_features, columns=FEATURE_NAMES)

        # Multi-model consensus evaluation across all 5 models
        all_model_results = {}
        probabilities = []
        for name, model in self.models.items():
            pred = int(model.predict(scaled_df)[0])
            if hasattr(model, 'predict_proba'):
                prob = float(model.predict_proba(scaled_df)[0][1])
            else:
                prob = 0.5
            all_model_results[name] = {
                'prediction': pred,
                'prediction_label': 'Heart Disease Risk Detected' if pred == 1 else 'Low / Normal Risk',
                'probability': round(prob * 100, 2),
                'confidence': round(abs(prob - 0.5) * 200, 1),
                'metrics': self.test_metrics.get(name, {})
            }
            probabilities.append(prob)

        # Selected model inference
        if model_name == 'best' or model_name not in self.models:
            chosen_model_key = self.metadata['champion_model']
        else:
            chosen_model_key = model_name

        selected_model = self.models[chosen_model_key]
        primary_pred = int(selected_model.predict(scaled_df)[0])
        primary_prob = float(selected_model.predict_proba(scaled_df)[0][1])

        # Consensus score
        mean_prob = float(np.mean(probabilities))
        ensemble_pred = 1 if mean_prob >= 0.5 else 0

        # Calculate local SHAP explanation
        shap_explanation = self._explain_patient_shap(scaled_df, formatted_features)

        # Clinical Risk Stratification
        risk_score = round(primary_prob * 100, 1)
        if risk_score < 25:
            risk_tier = 'Minimal Risk'
            risk_color = '#10B981' # Emerald
            risk_urgency = 'Routine Annual Checkup'
            recommendation = (
                "Cardiovascular health appears optimal. Maintain a balanced diet low in saturated fats, "
                "engage in 150 minutes of moderate aerobic exercise weekly, and undergo periodic lipid & blood pressure checks."
            )
            suggested_specialist = "Preventive Cardiologist / General Physician"
        elif risk_score < 50:
            risk_tier = 'Mild / Moderate Risk'
            risk_color = '#F59E0B' # Amber
            risk_urgency = 'Schedule Non-Urgent Consultation (Within 2-4 Weeks)'
            recommendation = (
                "Mild risk elevation detected. Consider scheduling an elective ECG, 2D Echocardiogram, and comprehensive "
                "lipid profile. Implement dietary sodium restriction and structured cardiovascular exercise under supervision."
            )
            suggested_specialist = "Clinical & Preventive Cardiologist"
        elif risk_score < 75:
            risk_tier = 'High Risk'
            risk_color = '#EF4444' # Rose/Red
            risk_urgency = 'Prompt Cardiology Consultation Required (Within 3-5 Days)'
            recommendation = (
                "Elevated indicators of coronary artery disease detected. Prompt specialist consultation advised. "
                "A Treadmill Stress Test (TMT), CT Coronary Calcium Scan, or CT Angiography may be indicated to evaluate ischemia."
            )
            suggested_specialist = "Interventional Cardiologist"
        else:
            risk_tier = 'Critical / Severe Risk'
            risk_color = '#7F1D1D' # Deep Crimson
            risk_urgency = 'Immediate Clinical Evaluation Recommended'
            recommendation = (
                "Urgent cardiac risk flagged. The combination of multiple clinical indicators suggests active myocardial "
                "ischemia or significant vascular involvement. Please consult a cardiologist or emergency cardiac care center immediately."
            )
            suggested_specialist = "Emergency Cardiac Care / Interventional Cardiologist"

        return {
            'patient_data': formatted_features,
            'primary_result': {
                'model_name': chosen_model_key,
                'model_display_name': chosen_model_key.replace('_', ' ').title(),
                'prediction': primary_pred,
                'has_disease': primary_pred == 1,
                'risk_percentage': risk_score,
                'risk_tier': risk_tier,
                'risk_color': risk_color,
                'risk_urgency': risk_urgency,
                'recommendation': recommendation,
                'suggested_specialist': suggested_specialist
            },
            'ensemble_result': {
                'average_risk_percentage': round(mean_prob * 100, 1),
                'consensus_prediction': ensemble_pred,
                'models_in_agreement': sum(1 for m in all_model_results.values() if m['prediction'] == primary_pred),
                'total_models': len(self.models)
            },
            'all_models': all_model_results,
            'shap_explanation': shap_explanation
        }

    def _explain_patient_shap(self, scaled_df, raw_features):
        """Computes patient-specific SHAP attributions using TreeExplainer."""
        if self.shap_explainer is None:
            return None

        # Compute SHAP values for this instance
        shap_vals = self.shap_explainer.shap_values(scaled_df)
        
        # Binary classification unpacking
        if isinstance(shap_vals, list):
            instance_shap = shap_vals[1][0]
        elif shap_vals.ndim == 3:
            instance_shap = shap_vals[0, :, 1]
        elif shap_vals.ndim == 2:
            instance_shap = shap_vals[0]
        else:
            instance_shap = shap_vals

        base_val = getattr(self.shap_explainer, 'expected_value', 0.5)
        if isinstance(base_val, (list, np.ndarray)):
            base_val = base_val[1] if len(base_val) > 1 else base_val[0]

        contributions = []
        for feat, val, raw_val in zip(FEATURE_NAMES, instance_shap, raw_features.values()):
            meta = FEATURE_METADATA.get(feat, {})
            label = meta.get('label', feat)
            
            # Plain English interpretation of why this factor pushed risk up or down
            is_risk_increasing = val > 0
            abs_val = abs(val)
            
            if is_risk_increasing:
                explanation = f"{label} (value: {raw_val}) increases heart disease risk (+{abs_val:.3f} SHAP)"
            else:
                explanation = f"{label} (value: {raw_val}) acts as a protective factor (-{abs_val:.3f} SHAP)"

            contributions.append({
                'feature': feat,
                'feature_label': label,
                'raw_value': raw_val,
                'shap_value': round(float(val), 4),
                'abs_shap': round(float(abs_val), 4),
                'direction': 'increases_risk' if is_risk_increasing else 'reduces_risk',
                'explanation': explanation
            })

        # Sort by absolute impact
        contributions.sort(key=lambda x: x['abs_shap'], reverse=True)

        risk_factors = [c for c in contributions if c['direction'] == 'increases_risk']
        protective_factors = [c for c in contributions if c['direction'] == 'reduces_risk']

        return {
            'base_value': round(float(base_val), 4),
            'top_contributors': contributions[:7],
            'all_contributions': contributions,
            'top_risk_factors': risk_factors[:4],
            'top_protective_factors': protective_factors[:4],
            'explainer_type': 'SHAP TreeExplainer (XGBoost/RandomForest)'
        }

_predictor_instance = None
def get_predictor():
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = HeartDiseasePredictor()
    return _predictor_instance

if __name__ == '__main__':
    predictor = get_predictor()
    # Sample high risk patient
    sample_patient = {
        'age': 62, 'sex': 1, 'cp': 0, 'trestbps': 148, 'chol': 268,
        'fbs': 1, 'restecg': 1, 'thalach': 122, 'exang': 1, 'oldpeak': 2.6,
        'slope': 1, 'ca': 2, 'thal': 3
    }
    result = predictor.predict_patient(sample_patient, model_name='best')
    print("Prediction Result:")
    print(f"Risk: {result['primary_result']['risk_percentage']}% ({result['primary_result']['risk_tier']})")
    print(f"Top Risk Factor: {result['shap_explanation']['top_risk_factors'][0]['explanation']}")
    print(f"Consensus: {result['ensemble_result']['models_in_agreement']}/5 models agree")
