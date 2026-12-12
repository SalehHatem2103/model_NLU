import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def test_understand(text, expected_intent=None):
    r = requests.post(f"{BASE_URL}/api/v1/nlu/understand", json={"text": text})
    data = r.json()
    intent = data.get("intent")
    status = "✓" if expected_intent is None or intent == expected_intent else "✗"
    print(f"{status} '{text}' -> {intent} (source: {data.get('source')}, detail: {data.get('detail')})")
    if data.get("slots"):
        print(f"    Slots: {data['slots']}")
    if data.get("missing_slots"):
        print(f"    Missing: {data['missing_slots']}")
    if data.get("followup_question"):
        print(f"    Followup: {data['followup_question']}")
    return data

def test_render(intent, slots, backend_result):
    r = requests.post(f"{BASE_URL}/api/v1/responses/render", json={
        "intent": intent,
        "slots": slots,
        "backend_result": backend_result
    })
    data = r.json()
    print(f"  {intent}: {data.get('response')}")
    if data.get("followup_question"):
        print(f"  Followup: {data['followup_question']}")
    return data

print("=== HEALTH CHECK ===")
r = requests.get(f"{BASE_URL}/health")
print(f"Health: {r.json()['status']}")
print()

print("=== UNDERSTAND ENDPOINT TESTS ===")
print()

# Medication intents
print("--- Medication ---")
test_understand("عايز أعرف مواعيد أدويتي", "GET_MEDICATION_SCHEDULE")
test_understand("فكرني أاخد الدوا بنادول الساعة 8", "CREATE_MEDICATION_REMINDER")
test_understand("أخدت الدوا بنادول", "UPDATE_MEDICATION_STATUS")
test_understand("ماخدتش الدوا", "UPDATE_MEDICATION_STATUS")
test_understand("عايز أشوف قائمة الأدوية", "GET_MEDICATIONS")
test_understand("وريني أدويتي", "GET_MEDICATIONS")

print()
print("--- Appointments ---")
test_understand("احجز موعد مع دكتور قلب", "CREATE_APPOINTMENT")
test_understand("إلغاء الموعد", "CANCEL_APPOINTMENT")
test_understand("ألغي موعدي عند الدكتور", "CANCEL_APPOINTMENT")
test_understand("عايز أعرف مواعيدي", "GET_APPOINTMENTS")

print()
print("--- Communication ---")
test_understand("اتصل بدكتور أحمد", "CALL_CONTACT")
test_understand("كلم الصيدلي", "CALL_CONTACT")
test_understand("هات لي دكتور", "CALL_CONTACT")
test_understand("ابعث رسالة لمحمد على الواتساب", "SEND_MESSAGE")
test_understand("ارسل لمحمد على التلجرام", "SEND_MESSAGE")
test_understand("كلم أحمد على الواتساب", "SEND_MESSAGE")

print()
print("--- Emergency ---")
test_understand("إسعاف بسرعة", "SOS")
test_understand("الحقني", "SOS")
test_understand("أنا مش قادر أتنفس", "SOS")

print()
print("--- Out of Scope ---")
test_understand("الطقس النهاردة", "OUT_OF_SCOPE")
test_understand("افتح اليوتيوب", "OUT_OF_SCOPE")

print()
print("=== RENDER ENDPOINT TESTS ===")
print()

# GET_MEDICATIONS
print("--- GET_MEDICATIONS ---")
test_render("GET_MEDICATIONS", {}, {"status": "success", "data": {"medications": []}})
test_render("GET_MEDICATIONS", {}, {"status": "success", "data": {"medications": [{"name": "بنادول", "dosage": "500mg", "schedule": "كل 8 ساعات"}]}})

# GET_MEDICATION_SCHEDULE
print("--- GET_MEDICATION_SCHEDULE ---")
test_render("GET_MEDICATION_SCHEDULE", {"medication_list": ["بنادول"]}, {"status": "success", "data": {"schedules": [{"medication": "بنادول", "times": ["8 صباحاً", "4 مساءً"]}]}})

# CREATE_MEDICATION_REMINDER
print("--- CREATE_MEDICATION_REMINDER ---")
test_render("CREATE_MEDICATION_REMINDER", {"medication_name": "بنادول", "time": "8"}, {"status": "success"})
test_render("CREATE_MEDICATION_REMINDER", {"medication_name": "بنادول"}, {"status": "missing_information", "missing_fields": ["time"]})

# UPDATE_MEDICATION_STATUS
print("--- UPDATE_MEDICATION_STATUS ---")
test_render("UPDATE_MEDICATION_STATUS", {"medication_name": "بنادول", "dose_status": "taken"}, {"status": "success"})
test_render("UPDATE_MEDICATION_STATUS", {"medication_name": "بنادول", "dose_status": "skipped"}, {"status": "success"})

# CREATE_APPOINTMENT
print("--- CREATE_APPOINTMENT ---")
test_render("CREATE_APPOINTMENT", {"doctor_name": "دكتور أحمد", "date_time": "الجمعة 10 صباحاً"}, {"status": "success", "data": {"appointment_id": "123"}})

# GET_APPOINTMENTS
print("--- GET_APPOINTMENTS ---")
test_render("GET_APPOINTMENTS", {}, {"status": "success", "data": {"appointments": [{"doctor": "دكتور أحمد", "time": "الجمعة 10 صباحاً"}]}})
test_render("GET_APPOINTMENTS", {}, {"status": "success", "data": {"appointments": []}})

# CANCEL_APPOINTMENT
print("--- CANCEL_APPOINTMENT ---")
test_render("CANCEL_APPOINTMENT", {"appointment_id": "123"}, {"status": "success"})

# CALL_CONTACT
print("--- CALL_CONTACT ---")
test_render("CALL_CONTACT", {"contact_name": "دكتور أحمد"}, {"status": "success"})

# SEND_MESSAGE
print("--- SEND_MESSAGE ---")
test_render("SEND_MESSAGE", {"contact_name": "محمد", "message_preview": "حبيبي"}, {"status": "success"})

# SOS
print("--- SOS ---")
test_render("SOS", {}, {"status": "success"})

# CONFIRM_SOS
print("--- CONFIRM_SOS ---")
test_render("CONFIRM_SOS", {}, {"status": "success"})

print()
print("=== ALL TESTS COMPLETED ===")