from nlu_router import route

tests = [
    # Medication intents
    ('اعرض أدويتي', 'GET_MEDICATIONS'),
    ('وريني الأدوية اللي باخدها', 'GET_MEDICATIONS'),
    ('إيه الأدوية المسجلة عندي؟', 'GET_MEDICATIONS'),
    ('قائمة الأدوية الخاصة بي', 'GET_MEDICATIONS'),
    ('اعرض مواعيد أدويتي', 'GET_MEDICATION_SCHEDULE'),
    ('مواعيد الدواء إيه؟', 'GET_MEDICATION_SCHEDULE'),
    ('الدواء ده آخده إمتى؟', 'GET_MEDICATION_SCHEDULE'),
    ('جدول أدويتي اليوم', 'GET_MEDICATION_SCHEDULE'),
    ('فكرني بالدواء الساعة ٨', 'CREATE_MEDICATION_REMINDER'),
    ('اعمل تذكير لميعاد الدواء', 'CREATE_MEDICATION_REMINDER'),
    ('نبهني لما ميعاد الجرعة ييجي', 'CREATE_MEDICATION_REMINDER'),
    ('سجل إني أخدت الدواء', 'UPDATE_MEDICATION_STATUS'),
    ('أنا أخدت جرعة النهارده', 'UPDATE_MEDICATION_STATUS'),
    ('سجل الجرعة إني ماخدتهاش', 'UPDATE_MEDICATION_STATUS'),
    ('نسيت أخد الدواء', 'UPDATE_MEDICATION_STATUS'),

    # Appointment intents (should use ARBERTv2)
    ('عايز أحجز موعد عند الدكتور', 'CREATE_APPOINTMENT'),
    ('احجزلي موعد عند دكتور العيون بكرة', 'CREATE_APPOINTMENT'),
    ('ألغي موعدي عند الدكتور', 'CANCEL_APPOINTMENT'),
    ('امسح موعد دكتور الأسنان', 'CANCEL_APPOINTMENT'),
    ('عايز اعرف مواعيدي', 'GET_APPOINTMENTS'),
    ('ديلي مواعيدي الجاية', 'GET_APPOINTMENTS'),

    # Call/Message (Kandil7)
    ('اتصل بماما', 'CALL_CONTACT'),
    ('كلم بابا', 'CALL_CONTACT'),
    ('ابعت رسالة لبابا', 'SEND_MESSAGE'),
    ('ارسل واتساب لماما', 'SEND_MESSAGE'),

    # SOS
    ('الحقني', 'SOS'),
    ('إسعاف', 'SOS'),
    ('مش بخير', 'CONFIRM_SOS'),
    ('تعبان', 'CONFIRM_SOS'),

    # Out of scope
    ('كم الساعة الآن؟', 'OUT_OF_SCOPE'),
    ('شغل لي أغنية', 'OUT_OF_SCOPE'),
    ('عايز بيتزا', 'OUT_OF_SCOPE'),
]

print("Testing full routing...")
for text, expected in tests:
    r = route(text)
    status = "✓" if r['intent'] == expected else "✗"
    print(f"{status} {text} -> {r['intent']} [{r['source']}: {r['detail']}] (expected: {expected})")