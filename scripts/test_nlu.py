import requests
import json

# Test the /test endpoint (NLU Router)
url = 'http://127.0.0.1:5000/test'

test_cases = [
    "فكرني بالدواء الساعة 8",
    "اتصل بالإسعاف",
    "الحقني",
    "عايز احجز عند الدكتور",
    "ألغي موعدي عند الدكتور",
    "ابعت رسالة للدكتور أحمد",
    "أنا تعبان",
    "افتح اليوتيوب",
    "ضيق في التنفس",
]

for text in test_cases:
    data = {"text": text}
    r = requests.post(url, json=data, timeout=120)
    result = r.json()
    print(f"Input: {text}")
    print(f"  Intent: {result.get('intent')}, Source: {result.get('source')}, Conf: {result.get('conf')}")
    print()