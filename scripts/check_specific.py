import csv
import sys
sys.path.insert(0, '.')
from nlu_router import route

# Check specific cases
test_cases = [
    # CALL_CONTACT with medical context
    ("هات لي دكتور العيون على الخط", "CALL_CONTACT"),
    ("عايز أتكلم مع الصيدلي", "CALL_CONTACT"),
    ("هات لي طبيب الأسنان", "CALL_CONTACT"),
    # SEND_MESSAGE cases
    ("ابعت للعيادة رسالة حجز", "SEND_MESSAGE"),
    ("كلم صديقي العزيز على التليجرام", "SEND_MESSAGE"),
    # MANAGE_MEDICATION
    ("أوقف تذكير الدواء", "MANAGE_MEDICATION"),
    # CONFIRM_SOS cases
    ("حساسي بالدوار", "CONFIRM_SOS"),
    ("مش عارف أكمل اليوم", "CONFIRM_SOS"),
    # SOS cases
    ("اتصل بالإسعاف بسرعة", "SOS"),  # NLU-0331 expects SOS
]

for text, expected in test_cases:
    r = route(text)
    print(f"'{text}' -> Expected: {expected}, Got: {r['intent']} [{r['source']}: {r['detail']}]")