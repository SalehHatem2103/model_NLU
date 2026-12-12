with open('scripts/route_command.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Insert new word sets after line 93 (CANCEL_VERBS)
new_lines = [
    '\n',
    '# كلمات إدراج/عرض الأدوية (لـ GET_MEDICATIONS)\n',
    'LIST_MED_WORDS = _norm_set({"عرض", "وريني", "ورني", "أظهر", "أعرض", "إيه", "ايه", "قائمة", "لستة", "كل", "الكل"})\n',
    '\n',
    '# كلمات جدول/مواعيد الأدوية (لـ GET_MEDICATION_SCHEDULE)\n',
    'SCHEDULE_WORDS = _norm_set({"مواعيد", "جدول", "إمتى", "امتى", "متى", "الساعة", "ميعاد", "وقت"})\n',
    '\n',
    '# كلمات إنشاء تذكير (لـ CREATE_MEDICATION_REMINDER)\n',
    'REMINDER_CREATE_WORDS = _norm_set({"فكرني", "نبهني", "ذكرني", "اضبط", "حط", "سجل", "عمل", "اعمل", "اضافة", "أضف", "ضيف"})\n',
    '\n',
    '# كلمات تحديث حالة الدواء (لـ UPDATE_MEDICATION_STATUS)\n',
    'STATUS_UPDATE_WORDS = _norm_set({"أخدت", "اخدت", "أخذت", "سجل", "تاكيد", "تأكيد", "انتهيت", "خلصت", "تممت"})\n',
    '\n',
    '# كلمات نفي لتحديث الحالة (ماخدتش، ما أخدتش، إلخ)\n',
    'STATUS_NEGATION_WORDS = _norm_set({"مأخدتش", "ماخدتش", "ما أخدتش", "مااخدتش", "لم آخذ", "لم اخذ", "نسيت", "نسيان", "فوته", "فوتني", "skipped", "missed"})\n',
    '\n',
]

# Insert after line 93 (index 93)
result = lines[:94] + new_lines + lines[94:]

with open('scripts/route_command.py', 'w', encoding='utf-8') as f:
    f.writelines(result)
print('Done inserting word sets')