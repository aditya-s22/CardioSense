import os
import json
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

try:
    from src.data_loader import prepare_data, FEATURE_NAMES
except (ImportError, ModuleNotFoundError):
    from data_loader import prepare_data, FEATURE_NAMES

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

# Hyperparameter search grids for GridSearchCV
PARAM_GRIDS = {
    'xgboost': {
        'n_estimators': [50, 100, 150],
        'max_depth': [3, 4, 5],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.8, 1.0],
        'eval_metric': ['logloss']
    },
    'logistic_regression': {
        'C': [0.01, 0.1, 1.0, 5.0, 10.0],
        'solver': ['liblinear', 'lbfgs'],
        'max_iter': [1000]
    },
    'svm': {
        'C': [0.1, 1.0, 5.0, 10.0],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto'],
        'probability': [True]
    },
    'random_forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 4, 6, 8],
        'min_samples_split': [2, 5, 10],
        'criterion': ['gini', 'entropy']
    },
    'knn': {
        'n_neighbors': [3, 5, 7, 9, 11, 15],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
}

def get_base_estimators():
    """Initializes base estimators for each of the 5 algorithms."""
    return {
        'xgboost': XGBClassifier(random_state=42),
        'logistic_regression': LogisticRegression(random_state=42),
        'svm': SVC(probability=True, random_state=42),
        'random_forest': RandomForestClassifier(random_state=42),
        'knn': KNeighborsClassifier()
    }

def train_and_tune_all():
    """
    Executes GridSearchCV hyperparameter tuning, Stratified K-Fold Cross Validation,
    Test Set Evaluation, and SHAP Global Feature Importance calculation.
    """
    print("=" * 70)
    print("An Intelligent Heart Disease Prediction Framework using Machine Learning")
    print("Starting Model Training, GridSearchCV Tuning, Cross-Validation & SHAP")
    print("=" * 70)

    data = prepare_data()
    X_train = data['X_train_scaled']
    X_test = data['X_test_scaled']
    y_train = data['y_train']
    y_test = data['y_test']

    base_estimators = get_base_estimators()
    best_models = {}
    best_params = {}
    cv_results = {}
    test_metrics = {}
    roc_data = {}
    confusion_matrices = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

    for name, estimator in base_estimators.items():
        print(f"\n[+] Tuning and Training: {name.upper()} with GridSearchCV...")
        grid = GridSearchCV(
            estimator=estimator,
            param_grid=PARAM_GRIDS[name],
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            refit=True
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        best_models[name] = best_model
        best_params[name] = grid.best_params_
        print(f"    Optimal Parameters for {name}: {grid.best_params_}")
        print(f"    Best CV ROC-AUC: {grid.best_score_:.4f}")

        # Perform comprehensive 5-fold cross-validation on the best tuned model
        cv_scores = cross_validate(
            best_model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        cv_results[name] = {
            'accuracy_mean': round(float(np.mean(cv_scores['test_accuracy'])), 4),
            'accuracy_std': round(float(np.std(cv_scores['test_accuracy'])), 4),
            'precision_mean': round(float(np.mean(cv_scores['test_precision'])), 4),
            'precision_std': round(float(np.std(cv_scores['test_precision'])), 4),
            'recall_mean': round(float(np.mean(cv_scores['test_recall'])), 4),
            'recall_std': round(float(np.std(cv_scores['test_recall'])), 4),
            'f1_mean': round(float(np.mean(cv_scores['test_f1'])), 4),
            'f1_std': round(float(np.std(cv_scores['test_f1'])), 4),
            'roc_auc_mean': round(float(np.mean(cv_scores['test_roc_auc'])), 4),
            'roc_auc_std': round(float(np.std(cv_scores['test_roc_auc'])), 4)
        }

        # Test Set Evaluation
        y_pred = best_model.predict(X_test)
        if hasattr(best_model, "predict_proba"):
            y_proba = best_model.predict_proba(X_test)[:, 1]
        else:
            y_proba = best_model.decision_function(X_test)
            y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())

        test_acc = accuracy_score(y_test, y_pred)
        test_prec = precision_score(y_test, y_pred, zero_division=0)
        test_rec = recall_score(y_test, y_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_pred, zero_division=0)
        test_auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)

        test_metrics[name] = {
            'accuracy': round(float(test_acc), 4),
            'precision': round(float(test_prec), 4),
            'recall': round(float(test_rec), 4),
            'f1': round(float(test_f1), 4),
            'roc_auc': round(float(test_auc), 4)
        }

        confusion_matrices[name] = {
            'tn': int(cm[0][0]),
            'fp': int(cm[0][1]),
            'fn': int(cm[1][0]),
            'tp': int(cm[1][1])
        }

        # ROC Curve points
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        # Downsample points for smooth JSON serialization
        idx = np.linspace(0, len(fpr) - 1, min(25, len(fpr)), dtype=int)
        roc_data[name] = {
            'fpr': [round(float(fpr[i]), 4) for i in idx],
            'tpr': [round(float(tpr[i]), 4) for i in idx],
            'auc': round(float(test_auc), 4)
        }

        # Save model artifact
        model_path = os.path.join(MODELS_DIR, f"{name}_model.joblib")
        joblib.dump(best_model, model_path)
        print(f"    Saved {name} model to {model_path}")

    # Determine best overall algorithm
    best_algo = max(test_metrics, key=lambda k: test_metrics[k]['f1'] + test_metrics[k]['roc_auc'])
    print(f"\n[+] Champion Model: {best_algo.upper()} (F1: {test_metrics[best_algo]['f1']}, ROC-AUC: {test_metrics[best_algo]['roc_auc']})")

    # =========================================================================
    # SHAP Explainability Pipeline
    # =========================================================================
    print("\n[+] Computing SHAP Global Explainability with TreeExplainer...")
    xgb_model = best_models['xgboost']
    rf_model = best_models['random_forest']

    # Using XGBoost as primary SHAP explainer
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)
    
    # Handle shap_values dimensions (binary classification)
    if isinstance(shap_values, list):
        shap_vals_class1 = shap_values[1]
    elif shap_values.ndim == 3:
        shap_vals_class1 = shap_values[:, :, 1]
    else:
        shap_vals_class1 = shap_values

    # Mean absolute SHAP values per feature for global importance
    mean_abs_shap = np.abs(shap_vals_class1).mean(axis=0)
    shap_importance = {}
    for feat, imp in zip(FEATURE_NAMES, mean_abs_shap):
        shap_importance[feat] = round(float(imp), 4)

    # Sort descending
    sorted_importance = dict(sorted(shap_importance.items(), key=lambda item: item[1], reverse=True))

    # Precalculate summary distributions for each feature
    shap_feature_details = {}
    for idx, feat in enumerate(FEATURE_NAMES):
        vals = shap_vals_class1[:, idx]
        feature_raw_vals = data['X_test_raw'][feat].values
        # Positive impact = indicates increased disease risk
        # Negative impact = indicates reduced disease risk / protective
        pos_impact_count = int(np.sum(vals > 0))
        neg_impact_count = int(np.sum(vals < 0))
        shap_feature_details[feat] = {
            'importance_rank': list(sorted_importance.keys()).index(feat) + 1,
            'mean_shap': sorted_importance[feat],
            'direction_summary': (
                "Higher values typically elevate cardiovascular risk"
                if np.corrcoef(feature_raw_vals, vals)[0, 1] > 0
                else "Lower values or abnormal findings elevate cardiovascular risk"
            ),
            'positive_impact_ratio': round(pos_impact_count / len(vals), 2),
            'negative_impact_ratio': round(neg_impact_count / len(vals), 2)
        }

    shap_data = {
        'feature_importance': sorted_importance,
        'feature_details': shap_feature_details,
        'base_value': round(float(explainer.expected_value if not isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value[1]), 4),
        'explainer_model': 'xgboost'
    }

    # Save SHAP explainer for local real-time inference
    joblib.dump(explainer, os.path.join(MODELS_DIR, 'shap_tree_explainer.joblib'))

    # Save all metadata to JSON files
    with open(os.path.join(MODELS_DIR, 'best_params.json'), 'w') as f:
        json.dump(best_params, f, indent=2)

    with open(os.path.join(MODELS_DIR, 'cv_results.json'), 'w') as f:
        json.dump(cv_results, f, indent=2)

    with open(os.path.join(MODELS_DIR, 'test_metrics.json'), 'w') as f:
        json.dump(test_metrics, f, indent=2)

    with open(os.path.join(MODELS_DIR, 'confusion_matrices.json'), 'w') as f:
        json.dump(confusion_matrices, f, indent=2)

    with open(os.path.join(MODELS_DIR, 'roc_data.json'), 'w') as f:
        json.dump(roc_data, f, indent=2)

    with open(os.path.join(MODELS_DIR, 'shap_summary.json'), 'w') as f:
        json.dump(shap_data, f, indent=2)

    metadata = {
        'champion_model': best_algo,
        'algorithms_trained': list(base_estimators.keys()),
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'features': FEATURE_NAMES
    }
    with open(os.path.join(MODELS_DIR, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 70)
    print("All Models Successfully Tuned, Evaluated, and Exported with SHAP Explanations!")
    print("=" * 70)

if __name__ == '__main__':
    train_and_tune_all()
