import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'heart.csv')
SCALER_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'scaler.joblib')

FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

FEATURE_METADATA = {
    'age': {
        'label': 'Age',
        'unit': 'years',
        'desc': 'Age in years',
        'min': 20, 'max': 90, 'default': 55
    },
    'sex': {
        'label': 'Gender',
        'unit': '0=Female, 1=Male',
        'desc': 'Biological sex (1 = Male, 0 = Female)',
        'options': [{'val': 1, 'text': 'Male'}, {'val': 0, 'text': 'Female'}],
        'default': 1
    },
    'cp': {
        'label': 'Chest Pain Type',
        'unit': 'category',
        'desc': '0 = Typical Angina, 1 = Atypical Angina, 2 = Non-anginal pain, 3 = Asymptomatic',
        'options': [
            {'val': 0, 'text': '0 - Typical Angina'},
            {'val': 1, 'text': '1 - Atypical Angina'},
            {'val': 2, 'text': '2 - Non-anginal Pain'},
            {'val': 3, 'text': '3 - Asymptomatic'}
        ],
        'default': 0
    },
    'trestbps': {
        'label': 'Resting Blood Pressure',
        'unit': 'mm Hg',
        'desc': 'Resting blood pressure in mm Hg upon hospital admission',
        'min': 80, 'max': 210, 'default': 130
    },
    'chol': {
        'label': 'Serum Cholesterol',
        'unit': 'mg/dl',
        'desc': 'Serum cholestoral in mg/dl',
        'min': 100, 'max': 600, 'default': 240
    },
    'fbs': {
        'label': 'Fasting Blood Sugar > 120 mg/dl',
        'unit': '0=False, 1=True',
        'desc': 'Fasting blood sugar > 120 mg/dl indicator for diabetes risk',
        'options': [{'val': 0, 'text': 'No (<= 120 mg/dl)'}, {'val': 1, 'text': 'Yes (> 120 mg/dl)'}],
        'default': 0
    },
    'restecg': {
        'label': 'Resting Electrocardiographic Results',
        'unit': 'category',
        'desc': '0 = Normal, 1 = ST-T wave abnormality, 2 = Left ventricular hypertrophy',
        'options': [
            {'val': 0, 'text': '0 - Normal'},
            {'val': 1, 'text': '1 - ST-T Wave Abnormality'},
            {'val': 2, 'text': '2 - Left Ventricular Hypertrophy (Estes)'}
        ],
        'default': 0
    },
    'thalach': {
        'label': 'Maximum Heart Rate Achieved',
        'unit': 'bpm',
        'desc': 'Maximum heart rate achieved during exercise stress test',
        'min': 60, 'max': 220, 'default': 150
    },
    'exang': {
        'label': 'Exercise Induced Angina',
        'unit': '0=No, 1=Yes',
        'desc': 'Anginal chest pain triggered by physical exertion',
        'options': [{'val': 0, 'text': 'No'}, {'val': 1, 'text': 'Yes'}],
        'default': 0
    },
    'oldpeak': {
        'label': 'ST Depression (Oldpeak)',
        'unit': 'mm',
        'desc': 'ST depression induced by exercise relative to rest',
        'min': 0.0, 'max': 7.0, 'default': 1.0, 'step': 0.1
    },
    'slope': {
        'label': 'Slope of Peak Exercise ST Segment',
        'unit': 'category',
        'desc': '0 = Upsloping, 1 = Flat, 2 = Downsloping',
        'options': [
            {'val': 0, 'text': '0 - Upsloping'},
            {'val': 1, 'text': '1 - Flat'},
            {'val': 2, 'text': '2 - Downsloping'}
        ],
        'default': 1
    },
    'ca': {
        'label': 'Major Vessels Colored by Fluoroscopy',
        'unit': '0-3 vessels',
        'desc': 'Number of major coronary blood vessels (0-3) visualized',
        'options': [
            {'val': 0, 'text': '0 Vessels'},
            {'val': 1, 'text': '1 Vessel'},
            {'val': 2, 'text': '2 Vessels'},
            {'val': 3, 'text': '3 Vessels'}
        ],
        'default': 0
    },
    'thal': {
        'label': 'Thalassemia Heart Defect',
        'unit': 'category',
        'desc': '1 = Normal blood flow, 2 = Fixed defect, 3 = Reversible defect',
        'options': [
            {'val': 1, 'text': '1 - Normal Blood Flow'},
            {'val': 2, 'text': '2 - Fixed Defect'},
            {'val': 3, 'text': '3 - Reversible Defect'}
        ],
        'default': 2
    }
}

def load_data(filepath=DATA_PATH):
    """Loads and verifies the Heart Disease dataset."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    df = pd.read_csv(filepath)
    return df

def prepare_data(test_size=0.2, random_state=42):
    """
    Preprocesses the dataset, scales the numerical features, and returns
    train/test splits along with the fitted StandardScaler.
    """
    df = load_data()
    X = df[FEATURE_NAMES].copy()
    y = df['target'].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert scaled arrays back to DataFrames for feature name preservation
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=FEATURE_NAMES, index=X_train.index)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=FEATURE_NAMES, index=X_test.index)

    # Save the scaler for inference
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)

    return {
        'X_raw': X,
        'y': y,
        'X_train_raw': X_train,
        'X_test_raw': X_test,
        'X_train_scaled': X_train_scaled_df,
        'X_test_scaled': X_test_scaled_df,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler
    }

def get_dataset_summary():
    """Generates comprehensive dataset statistics for the dashboard."""
    df = load_data()
    stats = {}
    for col in FEATURE_NAMES:
        col_series = df[col]
        stats[col] = {
            'mean': round(float(col_series.mean()), 2),
            'std': round(float(col_series.std()), 2),
            'min': round(float(col_series.min()), 2),
            'max': round(float(col_series.max()), 2),
            'median': round(float(col_series.median()), 2),
        }
    
    total_samples = len(df)
    disease_cases = int((df['target'] == 1).sum())
    healthy_cases = int((df['target'] == 0).sum())
    
    return {
        'total_samples': total_samples,
        'num_features': len(FEATURE_NAMES),
        'disease_cases': disease_cases,
        'healthy_cases': healthy_cases,
        'disease_rate': round((disease_cases / total_samples) * 100, 1),
        'feature_stats': stats,
        'feature_metadata': FEATURE_METADATA
    }

if __name__ == '__main__':
    data = prepare_data()
    print("Dataset prepared successfully!")
    print(f"Training shape: {data['X_train_scaled'].shape}, Test shape: {data['X_test_scaled'].shape}")
    summary = get_dataset_summary()
    print(f"Total samples: {summary['total_samples']}, Disease cases: {summary['disease_cases']}")
