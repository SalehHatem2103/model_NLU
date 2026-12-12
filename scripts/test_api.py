import requests
import json

# Test the /template endpoint (this doesn't need NLU models)
url = 'http://127.0.0.1:5000/template'

# Test 1: CREATE_MEDICATION_REMINDER with all slots
data = {
    'intent': 'CREATE_MEDICATION_REMINDER',
    'slots': {
        'medication_name': 'دواء الضغط',
        'time': 'الساعة 8 صباحاً',
        'frequency_text': 'يومياً'
    }
}
r = requests.post(url, json=data, timeout=60)
print('Test 1 - CREATE_MEDICATION_REMINDER (full):')
print(json.dumps(r.json(), ensure_ascii=False, indent=2))
print()

# Test 2: CREATE_MEDICATION_REMINDER missing slots
data = {
    'intent': 'CREATE_MEDICATION_REMINDER',
    'slots': {
        'time': 'الساعة 8 صباحاً'
    }
}
r = requests.post(url, json=data, timeout=60)
print('Test 2 - CREATE_MEDICATION_REMINDER (missing medication_name):')
print(json.dumps(r.json(), ensure_ascii=False, indent=2))
print()

# Test 3: SOS
data = {
    'intent': 'SOS',
    'slots': {
        'emergency_number': '123',
        'location': 'القاهرة، مصر'
    }
}
r = requests.post(url, json=data, timeout=60)
print('Test 3 - SOS:')
print(json.dumps(r.json(), ensure_ascii=False, indent=2))
print()

# Test 4: GET_APPOINTMENTS empty
data = {
    'intent': 'GET_APPOINTMENTS',
    'slots': {
        'appointments_list': '',
        'no_appointments_text': 'لا توجد مواعيد قادمة'
    }
}
r = requests.post(url, json=data, timeout=60)
print('Test 4 - GET_APPOINTMENTS (empty):')
print(json.dumps(r.json(), ensure_ascii=False, indent=2))
print()

# Test 5: /intents endpoint
r = requests.get('http://127.0.0.1:5000/intents', timeout=60)
print('Test 5 - /intents endpoint:')
result = r.json()
for i in result['intents']:
    req = i.get('required_slots', [])
    opt = i.get('optional_slots', [])
    print(f"  {i['intent']}: template={i['has_template']}, required={req}, optional={opt}")