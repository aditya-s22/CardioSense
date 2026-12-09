import os
import json
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from flask_cors import CORS

from src.data_loader import get_dataset_summary, load_data, FEATURE_METADATA, FEATURE_NAMES
from src.predictor import get_predictor
from src.doctor_service import get_doctor_service

app = Flask(__name__)
CORS(app)
app.config['SECRET_KEY'] = 'cardiosense-secret-key-2026'

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Load precomputed benchmarks
def load_benchmarks():
    benchmarks = {}
    files = {
        'best_params': 'best_params.json',
        'cv_results': 'cv_results.json',
        'test_metrics': 'test_metrics.json',
        'confusion_matrices': 'confusion_matrices.json',
        'roc_data': 'roc_data.json',
        'shap_summary': 'shap_summary.json',
        'metadata': 'metadata.json'
    }
    for key, filename in files.items():
        filepath = os.path.join(MODELS_DIR, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                benchmarks[key] = json.load(f)
        else:
            benchmarks[key] = {}
    return benchmarks

# =============================================================================
# WEB PAGES (HTML Templates)
# =============================================================================

@app.route('/')
def index():
    """CardioSense Executive Dashboard Home."""
    benchmarks = load_benchmarks()
    doc_service = get_doctor_service()
    dataset_summary = get_dataset_summary()
    featured_doctors = doc_service.get_all_doctors()[:3]
    filter_opts = doc_service.get_filter_options()

    return render_template(
        'index.html',
        benchmarks=benchmarks,
        dataset_summary=dataset_summary,
        featured_doctors=featured_doctors,
        filter_opts=filter_opts
    )

@app.route('/predict')
def predict_page():
    """Intelligent Patient Heart Disease Prediction & SHAP Explanations."""
    benchmarks = load_benchmarks()
    doctor_id = request.args.get('doc_id')
    doc_service = get_doctor_service()
    doctor = doc_service.get_doctor_by_id(doctor_id) if doctor_id else None

    return render_template(
        'predict.html',
        features=FEATURE_METADATA,
        models=benchmarks.get('test_metrics', {}),
        champion_model=benchmarks.get('metadata', {}).get('champion_model', 'random_forest'),
        selected_doctor=doctor
    )

@app.route('/doctors')
def doctors_page():
    """Nearby Doctors & Hospitals Cardiology Directory Dashboard."""
    doc_service = get_doctor_service()
    filter_opts = doc_service.get_filter_options()
    doctors = doc_service.get_all_doctors()
    appointments = doc_service.get_all_appointments()

    return render_template(
        'doctors.html',
        doctors=doctors,
        filter_opts=filter_opts,
        appointments=appointments
    )

@app.route('/models-benchmark')
def models_benchmark_page():
    """Comprehensive Model Evaluation, GridSearchCV Tuning, and Cross-Validation."""
    benchmarks = load_benchmarks()
    return render_template(
        'models_benchmark.html',
        benchmarks=benchmarks
    )

@app.route('/shap-analysis')
def shap_analysis_page():
    """Explainable AI (XAI) with SHAP Global & Local Interpretations."""
    benchmarks = load_benchmarks()
    shap_summary = benchmarks.get('shap_summary', {})
    feature_meta = FEATURE_METADATA

    return render_template(
        'shap_analysis.html',
        shap_summary=shap_summary,
        feature_meta=feature_meta
    )

@app.route('/dataset')
def dataset_page():
    """Interactive Dataset Explorer & Clinical Features Dictionary."""
    summary = get_dataset_summary()
    df = load_data()
    sample_data = df.head(15).to_dict(orient='records')

    return render_template(
        'dataset.html',
        summary=summary,
        sample_data=sample_data,
        feature_names=FEATURE_NAMES
    )

# =============================================================================
# REST API ENDPOINTS
# =============================================================================

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Inference API for single-patient clinical prediction and SHAP calculation."""
    try:
        data = request.get_json(force=True)
        model_name = data.get('model', 'best')
        patient_features = data.get('features', {})

        predictor = get_predictor()
        result = predictor.predict_patient(patient_features, model_name=model_name)
        return jsonify({'status': 'success', 'data': result})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/doctors', methods=['GET'])
def api_get_doctors():
    """API for searching and filtering nearby cardiology doctors and clinics."""
    query = request.args.get('q', '')
    city = request.args.get('city', '')
    specialty = request.args.get('specialty', '')
    emergency = request.args.get('emergency', 'false').lower() == 'true'
    teleconsult = request.args.get('teleconsult', 'false').lower() == 'true'
    min_rating = float(request.args.get('min_rating', 0.0))

    doc_service = get_doctor_service()
    filtered = doc_service.search_and_filter(
        query=query,
        city=city,
        specialty=specialty,
        emergency_only=emergency,
        teleconsult_only=teleconsult,
        min_rating=min_rating
    )
    return jsonify({'status': 'success', 'count': len(filtered), 'doctors': filtered})

@app.route('/api/book-appointment', methods=['POST'])
def api_book_appointment():
    """API to register a consultation appointment."""
    try:
        data = request.get_json(force=True)
        if not data.get('doctor_id') or not data.get('patient_name'):
            return jsonify({'status': 'error', 'message': 'Doctor ID and Patient Name are required'}), 400

        doc_service = get_doctor_service()
        booking = doc_service.book_appointment(data)
        return jsonify({'status': 'success', 'booking': booking})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/add-doctor', methods=['POST'])
def api_add_doctor():
    """API for hospital or doctor onboarding into the directory."""
    try:
        data = request.get_json(force=True)
        if not data.get('name') or not data.get('hospital'):
            return jsonify({'status': 'error', 'message': 'Doctor Name and Hospital are required'}), 400

        doc_service = get_doctor_service()
        doctor = doc_service.add_doctor(data)
        return jsonify({'status': 'success', 'doctor': doctor})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/benchmarks', methods=['GET'])
def api_get_benchmarks():
    """Returns ML models comparison and SHAP metadata."""
    return jsonify(load_benchmarks())



@app.route('/doctor-portal')
def doctor_portal_page():
    svc = get_doctor_service()
    doctor = svc.get_doctor_by_id(session.get('doctor_id')) if session.get('doctor_id') else None
    return render_template('doctor_portal.html', doctor=doctor, doctors=svc.get_all_doctors())


@app.route('/api/doctor/login', methods=['POST'])
def doctor_login():
    data = request.get_json(force=True)
    doc = get_doctor_service().verify_doctor_pin(data.get('doctor_id'), data.get('pin', ''))
    if not doc:
        return jsonify({'success': False, 'error': 'Invalid doctor or PIN'}), 401
    session['doctor_id'] = doc['id']
    return jsonify({'success': True})


@app.route('/api/doctor/logout', methods=['POST'])
def doctor_logout():
    session.pop('doctor_id', None)
    return jsonify({'success': True})


@app.route('/api/doctor/appointments')
def doctor_appointments():
    doctor_id = session.get('doctor_id')
    if not doctor_id:
        return jsonify({'success': False, 'error': 'Not logged in'}), 401
    items = get_doctor_service().get_appointments_for_doctor(doctor_id, request.args.get('status'))
    return jsonify({'success': True, 'appointments': items})


@app.route('/api/doctor/appointments/<booking_id>/<action>', methods=['POST'])
def doctor_respond(booking_id, action):
    doctor_id = session.get('doctor_id')
    if not doctor_id:
        return jsonify({'success': False, 'error': 'Not logged in'}), 401
    note = (request.get_json(silent=True) or {}).get('note', '')
    booking, error = get_doctor_service().update_appointment_status(booking_id, doctor_id, action, note)
    if error:
        return jsonify({'success': False, 'error': error}), 400
    return jsonify({'success': True, 'booking': booking})




if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\n=======================================================")
    print(f" CardioSense Web Application is launching on http://127.0.0.1:{port}")
    print(f" Intelligent Heart Disease Prediction & Nearby Doctors System")
    print(f"=======================================================\n")
    app.run(host='0.0.0.0', port=port, debug=True)
