from response_templates import extract_slots
from nlu_router import route

tests = [
    'فكرني أاخد الدوا بنادول الساعة 8',
    'فكرني أاخد الدوا الساعة 8',
    'نبهني أدخن الدوا بروبرانولول في 9 صباحاً',
    'ذكرني بالدوا الضغط بكرة',
]

for text in tests:
    r = route(text)
    slots = extract_slots(text, r['intent'])
    print('Text:', text)
    print('Intent:', r['intent'])
    print('Slots:', slots)
    print()