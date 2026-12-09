import os
import json
import uuid
from datetime import datetime

try:
    from src.notifier import send_sms, appointment_confirmed_message, appointment_rejected_message
except (ImportError, ModuleNotFoundError):
    from notifier import send_sms, appointment_confirmed_message, appointment_rejected_message

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
DOCTORS_FILE = os.path.join(DATA_DIR, 'doctors.json')
APPOINTMENTS_FILE = os.path.join(DATA_DIR, 'appointments.json')


class DoctorService:
    """
    Manages the verified cardiology directory, doctor registrations, patient
    appointment bookings and the doctor-side accept / reject workflow.
    """
    def __init__(self):
        self.doctors_file = DOCTORS_FILE
        self.appointments_file = APPOINTMENTS_FILE
        self._ensure_files()

    def _ensure_files(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        if not os.path.exists(self.appointments_file):
            with open(self.appointments_file, 'w') as f:
                json.dump([], f)

    def _read_appointments(self):
        self._ensure_files()
        with open(self.appointments_file, 'r', encoding='utf-8') as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []

    def _write_appointments(self, appointments):
        with open(self.appointments_file, 'w', encoding='utf-8') as f:
            json.dump(appointments, f, indent=2)

    # ------------------------------------------------------------------ doctors
    def get_all_doctors(self):
        if not os.path.exists(self.doctors_file):
            return []
        with open(self.doctors_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def get_doctor_by_id(self, doc_id):
        for doc in self.get_all_doctors():
            if doc['id'] == doc_id:
                return doc
        return None

    def search_and_filter(self, query=None, city=None, specialty=None, emergency_only=False,
                          teleconsult_only=False, min_rating=0.0):
        doctors = self.get_all_doctors()
        results = []
        q = (query or '').strip().lower()
        target_city = (city or '').strip().lower()
        target_specialty = (specialty or '').strip().lower()

        for doc in doctors:
            if q:
                match = (
                    q in doc.get('name', '').lower() or
                    q in doc.get('hospital', '').lower() or
                    q in doc.get('specialty', '').lower() or
                    q in doc.get('city', '').lower() or
                    q in doc.get('about', '').lower()
                )
                if not match:
                    continue
            if target_city and target_city != 'all' and target_city not in doc.get('city', '').lower():
                continue
            if target_specialty and target_specialty != 'all' and target_specialty not in doc.get('specialty', '').lower():
                continue
            if emergency_only and not doc.get('emergency_24x7', False):
                continue
            if teleconsult_only and not doc.get('teleconsultation', False):
                continue
            if float(doc.get('rating', 0.0)) < float(min_rating):
                continue
            results.append(doc)
        return results

    def get_filter_options(self):
        doctors = self.get_all_doctors()
        cities = sorted(list(set(doc.get('city') for doc in doctors if doc.get('city'))))
        specialties = sorted(list(set(doc.get('specialty') for doc in doctors if doc.get('specialty'))))
        return {
            'cities': cities,
            'specialties': specialties,
            'total_doctors': len(doctors),
            'emergency_centers': sum(1 for d in doctors if d.get('emergency_24x7')),
            'teleconsult_doctors': sum(1 for d in doctors if d.get('teleconsultation'))
        }

    def add_doctor(self, doc_data):
        doctors = self.get_all_doctors()
        # max-based id so ids never collide after deletions
        next_num = max([int(d['id'].split('-')[1]) for d in doctors if d.get('id', '').startswith('DOC-')] + [0]) + 1
        phone = doc_data.get('phone', '+1 (555) 000-0000').strip()

        doctor_entry = {
            "id": f"DOC-{next_num:03d}",
            "name": doc_data.get('name', 'Dr. Cardiologist').strip(),
            "qualification": doc_data.get('qualification', 'MD (Cardiology)').strip(),
            "specialty": doc_data.get('specialty', 'General Cardiologist').strip(),
            "hospital": doc_data.get('hospital', 'Cardiology Care Center').strip(),
            "city": doc_data.get('city', 'New York').strip(),
            "address": doc_data.get('address', 'Cardiac Center').strip(),
            "experience_years": int(doc_data.get('experience_years', 10)),
            "rating": round(float(doc_data.get('rating', 4.8)), 1),
            "reviews_count": int(doc_data.get('reviews_count', 12)),
            "consultation_fee": int(doc_data.get('consultation_fee', 100)),
            "phone": phone,
            "email": doc_data.get('email', 'contact@hospital.org').strip(),
            "available_days": doc_data.get('available_days', ["Monday", "Wednesday", "Friday"]),
            "available_time": doc_data.get('available_time', '09:00 AM - 05:00 PM'),
            "emergency_24x7": bool(doc_data.get('emergency_24x7', False)),
            "teleconsultation": bool(doc_data.get('teleconsultation', True)),
            "about": doc_data.get('about', 'Specialist in cardiovascular patient care.').strip(),
            "badges": ["Verified Clinic", "CardioSense Partner"]
        }
        # Optional portal PIN; if omitted the last 4 digits of the phone number are used
        if doc_data.get('portal_pin'):
            doctor_entry['portal_pin'] = str(doc_data['portal_pin']).strip()

        doctors.append(doctor_entry)
        with open(self.doctors_file, 'w', encoding='utf-8') as f:
            json.dump(doctors, f, indent=2)
        return doctor_entry

    # ------------------------------------------------------------ doctor login
    def verify_doctor_pin(self, doctor_id, pin):
        """
        Portal login. Uses doctor['portal_pin'] when present, otherwise the last
        4 digits of the doctor's phone number. Change this for production use.
        """
        doc = self.get_doctor_by_id(doctor_id)
        if not doc:
            return None
        expected = str(doc.get('portal_pin') or ''.join(c for c in doc.get('phone', '') if c.isdigit())[-4:])
        if expected and str(pin).strip() == expected:
            return doc
        return None

    # ------------------------------------------------------------ appointments
    def book_appointment(self, appointment_data):
        """Books an appointment. It starts as 'Pending' until the doctor accepts it."""
        appointments = self._read_appointments()

        token = f"CS-APT-{uuid.uuid4().hex[:6].upper()}"
        doc = self.get_doctor_by_id(appointment_data.get('doctor_id'))
        doctor_name = doc['name'] if doc else appointment_data.get('doctor_name', 'Consultant Cardiologist')
        hospital_name = doc['hospital'] if doc else appointment_data.get('hospital', 'Cardiac Care Hospital')

        booking = {
            'booking_id': token,
            'doctor_id': appointment_data.get('doctor_id'),
            'doctor_name': doctor_name,
            'hospital': hospital_name,
            'patient_name': appointment_data.get('patient_name', 'Patient').strip(),
            'patient_email': appointment_data.get('patient_email', '').strip(),
            'patient_phone': appointment_data.get('patient_phone', '').strip(),
            'appointment_date': appointment_data.get('appointment_date', datetime.today().strftime('%Y-%m-%d')),
            'appointment_time': appointment_data.get('appointment_time', '10:00 AM'),
            'consultation_type': appointment_data.get('consultation_type', 'In-Person Hospital Visit'),
            'patient_risk_score': appointment_data.get('patient_risk_score', 'N/A'),
            'symptoms_notes': appointment_data.get('symptoms_notes', 'Routine Heart Assessment').strip(),
            'booked_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'status': 'Pending',
            'doctor_note': '',
            'responded_at': None,
            'sms_status': None
        }
        appointments.insert(0, booking)
        self._write_appointments(appointments)
        return booking

    def get_all_appointments(self):
        return self._read_appointments()

    def get_appointments_for_doctor(self, doctor_id, status=None):
        items = [a for a in self._read_appointments() if a.get('doctor_id') == doctor_id]
        if status and status.lower() != 'all':
            items = [a for a in items if a.get('status', '').lower() == status.lower()]
        return items

    def update_appointment_status(self, booking_id, doctor_id, action, note=''):
        """
        action: 'accept' or 'reject'. Only the doctor who owns the appointment may change it.
        On success the patient is notified by SMS. Returns (booking, error).
        """
        if action not in ('accept', 'reject'):
            return None, 'Invalid action'

        appointments = self._read_appointments()
        for apt in appointments:
            if apt['booking_id'] != booking_id:
                continue
            if apt.get('doctor_id') != doctor_id:
                return None, 'This appointment belongs to another doctor'
            if apt.get('status') != 'Pending':
                return None, f"Appointment is already {apt.get('status')}"

            apt['status'] = 'Confirmed' if action == 'accept' else 'Rejected'
            apt['doctor_note'] = (note or '').strip()
            apt['responded_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            message = appointment_confirmed_message(apt) if action == 'accept' else appointment_rejected_message(apt)
            if apt.get('patient_phone'):
                sms = send_sms(apt['patient_phone'], message)
                apt['sms_status'] = sms.get('status')
            else:
                apt['sms_status'] = 'no_phone'

            self._write_appointments(appointments)
            return apt, None
        return None, 'Appointment not found'


_doctor_service_instance = None
def get_doctor_service():
    global _doctor_service_instance
    if _doctor_service_instance is None:
        _doctor_service_instance = DoctorService()
    return _doctor_service_instance
