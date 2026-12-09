import os
import json
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
SMS_LOG_FILE = os.path.join(DATA_DIR, 'sms_log.json')


def normalize_phone(phone, default_country_code='+91'):
    """Converts '098109 22042' / '9810922042' / '+91 98109 22042' into E.164 format."""
    raw = ''.join(ch for ch in str(phone) if ch.isdigit() or ch == '+')
    if raw.startswith('+'):
        return raw
    digits = raw.lstrip('0')
    if len(digits) == 12 and digits.startswith('91'):
        return '+' + digits
    return f"{default_country_code}{digits}"


def _log(entry):
    os.makedirs(DATA_DIR, exist_ok=True)
    logs = []
    if os.path.exists(SMS_LOG_FILE):
        try:
            with open(SMS_LOG_FILE, 'r', encoding='utf-8') as f:
                logs = json.load(f)
        except json.JSONDecodeError:
            logs = []
    logs.insert(0, entry)
    with open(SMS_LOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(logs[:500], f, indent=2)


def send_sms(to_phone, message):
    """
    Sends an SMS through Twilio when TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN and
    TWILIO_FROM_NUMBER are set in the environment. Otherwise runs in SIMULATION
    mode: the SMS is printed to the console and saved in data/sms_log.json.
    Returns {'status': 'sent'|'simulated'|'failed', ...}
    """
    to = normalize_phone(to_phone)
    sid = os.getenv('TWILIO_ACCOUNT_SID')
    token = os.getenv('TWILIO_AUTH_TOKEN')
    sender = os.getenv('TWILIO_FROM_NUMBER')

    entry = {'to': to, 'message': message, 'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

    if sid and token and sender:
        try:
            from twilio.rest import Client
            msg = Client(sid, token).messages.create(body=message, from_=sender, to=to)
            entry.update({'status': 'sent', 'provider_id': msg.sid})
        except Exception as exc:  # network, invalid number, trial-account restrictions...
            entry.update({'status': 'failed', 'error': str(exc)})
    else:
        entry['status'] = 'simulated'
        print(f"[SMS SIMULATION] -> {to}: {message}")

    _log(entry)
    return entry


def appointment_confirmed_message(b):
    return (
        f"CardioSense: Your appointment is CONFIRMED. Ref {b['booking_id']}. "
        f"{b['doctor_name']}, {b['hospital']}. "
        f"{b['appointment_date']} at {b['appointment_time']} ({b['consultation_type']}). "
        f"Please arrive 15 min early and carry your reports."
    )


def appointment_rejected_message(b):
    reason = b.get('doctor_note') or 'the doctor is unavailable at that time'
    return (
        f"CardioSense: Sorry, your appointment request {b['booking_id']} with "
        f"{b['doctor_name']} could not be accepted ({reason}). "
        f"Please book another slot or doctor on CardioSense."
    )
