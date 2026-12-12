from scripts.nlu_router import route

# Test medication intents
tests = [
    # GET_MEDICATIONS
    'اعرض أدويتي',
    'وريني الأدوية اللي باخدها',
    'إيه الأدوية المسجلة عندي؟',
    'قائمة الأدوية الخاصة بي',

    # GET_MEDICATION_SCHEDULE
    'اعرض مواعيد أدويتي',
    'مواعيد الدواء إيه؟',
    'الدواء ده آخده إمتى؟',
    'جدول أدويتي اليوم',

    # CREATE_MEDICATION_REMINDER
    'فكرني بالدواء الساعة ٨',
    'اعمل تذكير لميعاد الدواء',
    'نبهني لما ميعاد الجرعة ييجي',

    # UPDATE_MEDICATION_STATUS
    'سجل إني أخدت الدواء',
    'أنا أخدت جرعة النهارده',
    'سجل الجرعة إني ماخدتهاش',
    'نسيت أخد الدواء',
]

for t in tests:
    r = route(t)
    print(f'{t} -> {r["intent"]} [{r["source"]}: {r["detail"]}]')