import json
from app import app

def run_tests():
    client = app.test_client()
    print("=== Running CardioSense Diagnostic Suite ===")

    # 1. Test Home / Dashboard
    res = client.get('/')
    assert res.status_code == 200, f"Home failed: {res.status_code}"
    print("[PASS] GET / (Dashboard Home)")

    # 2. Test Predict Page
    res = client.get('/predict')
    assert res.status_code == 200, f"Predict page failed: {res.status_code}"
    print("[PASS] GET /predict (Patient Risk Predictor & SHAP)")

    # 3. Test Nearby Doctors Page
    res = client.get('/doctors')
    assert res.status_code == 200, f"Doctors page failed: {res.status_code}"
    assert b"Nearby Doctors in Hospitals Directory" in res.data
    print("[PASS] GET /doctors (Nearby Doctors & Hospitals Directory)")

    # 4. Test Model Benchmarks Page
    res = client.get('/models-benchmark')
    assert res.status_code == 200, f"Benchmarks page failed: {res.status_code}"
    assert b"GridSearchCV" in res.data
    print("[PASS] GET /models-benchmark (GridSearchCV & Cross-Validation)")

    # 5. Test SHAP Analysis Page
    res = client.get('/shap-analysis')
    assert res.status_code == 200, f"SHAP page failed: {res.status_code}"
    assert b"TreeExplainer" in res.data
    print("[PASS] GET /shap-analysis (Explainable AI SHAP Lab)")

    # 6. Test Dataset Page
    res = client.get('/dataset')
    assert res.status_code == 200, f"Dataset page failed: {res.status_code}"
    print("[PASS] GET /dataset (UCI Cleveland Dataset Explorer)")

    # 7. Test Prediction API across multiple models
    test_patient = {
        'age': 60, 'sex': 1, 'cp': 0, 'trestbps': 145, 'chol': 260,
        'fbs': 1, 'restecg': 1, 'thalach': 120, 'exang': 1, 'oldpeak': 2.5,
        'slope': 1, 'ca': 2, 'thal': 3
    }

    for model in ['best', 'xgboost', 'logistic_regression', 'svm', 'random_forest', 'knn']:
        res = client.post('/api/predict', json={'model': model, 'features': test_patient})
        assert res.status_code == 200, f"Predict API failed for {model}: {res.status_code}"
        data = res.get_json()['data']
        assert 'primary_result' in data
        assert 'shap_explanation' in data
        assert 'all_models' in data
        print(f"[PASS] POST /api/predict (Model: {model}) -> Risk: {data['primary_result']['risk_percentage']}% ({data['primary_result']['risk_tier']})")

    # 8. Test Doctor Search API
    res = client.get('/api/doctors?city=New+York')
    assert res.status_code == 200
    docs = res.get_json()['doctors']
    assert len(docs) > 0
    print(f"[PASS] GET /api/doctors?city=New+York -> Found {len(docs)} doctors in New York")

    # 9. Test Appointment Booking API
    sample_booking = {
        'doctor_id': 'DOC-001',
        'doctor_name': 'Dr. Sarah Jenkins',
        'hospital': 'Mount Sinai Heart Hospital',
        'patient_name': 'Alexander Hamilton',
        'patient_phone': '+1 (555) 987-6543',
        'patient_email': 'alex@example.com',
        'appointment_date': '2026-11-15',
        'appointment_time': '10:30 AM',
        'consultation_type': 'In-Person Hospital Visit',
        'symptoms_notes': 'Occasional exertional angina; CardioSense risk score 84%'
    }
    res = client.post('/api/book-appointment', json=sample_booking)
    assert res.status_code == 200
    booking_res = res.get_json()['booking']
    assert 'booking_id' in booking_res
    print(f"[PASS] POST /api/book-appointment -> Confirmed Booking ID: {booking_res['booking_id']}")

    print("\n[SUCCESS] ALL 9 CARDIOSENSE SYSTEM TEST SUITES PASSED SUCCESSFULLY!")

if __name__ == '__main__':
    run_tests()
