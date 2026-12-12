from response_templates import extract_slots
from nlu_router import route

tests = [
    # GET_MEDICATIONS
    'عايز أعرف الأدوية',
    'وريني قائمة أدويتي',
    'إيه الأدوية اللي عندي',

    # GET_MEDICATION_SCHEDULE
    'مواعيد أدويتي',
    'إمتى آخذ الدوا',
    'جدول الدوا',

    # UPDATE_MEDICATION_STATUS
    'أخدت الدوا بنادول',
    'سجلت إني أخدت الدوا',
    'ماخدتش الدوا',

    # SEND_MESSAGE
    'ابعث رسالة لمحمد على الواتساب',
    'ارسل لمحمد على التلجرام',
    'بعت رسالة لأحمد',

    # CALL_CONTACT
    'اتصل بدكتور أحمد',
    'كلم الصيدلي',
    'هات لي دكتور',
]

for text in tests:
    r = route(text)
    slots = extract_slots(text, r['intent'])
    print('Text:', text)
    print('Intent:', r['intent'])
    print('Slots:', slots)
    print()