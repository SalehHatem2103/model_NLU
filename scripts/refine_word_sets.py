with open('scripts/route_command.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix REMINDER_CREATE_WORDS - remove "سجل" as it's more for status updates
old_reminder = '''# كلمات إنشاء تذكير (لـ CREATE_MEDICATION_REMINDER)
REMINDER_CREATE_WORDS = _norm_set({"فكرني", "نبهني", "ذكرني", "اضبط", "حط", "سجل", "عمل", "اعمل", "اضافة", "أضف", "ضيف"})'''

new_reminder = '''# كلمات إنشاء تذكير (لـ CREATE_MEDICATION_REMINDER)
# "سجل" أُزيل من هنا لأنه يُستخدم أكثر لتحديث الحالة (سجل إني أخدت)
REMINDER_CREATE_WORDS = _norm_set({"فكرني", "نبهني", "ذكرني", "اضبط", "حط", "عمل", "اعمل", "اضافة", "أضف", "ضيف"})'''

if old_reminder in content:
    content = content.replace(old_reminder, new_reminder)
    print("Fixed REMINDER_CREATE_WORDS")
else:
    print("Could not find REMINDER_CREATE_WORDS")

# Fix STATUS_UPDATE_WORDS - make it more specific
old_status = '''# كلمات تحديث حالة الدواء (لـ UPDATE_MEDICATION_STATUS)
STATUS_UPDATE_WORDS = _norm_set({"أخدت", "اخدت", "أخذت", "سجل", "تاكيد", "تأكيد", "انتهيت", "خلصت", "تممت"})'''

new_status = '''# كلمات تحديث حالة الدواء (لـ UPDATE_MEDICATION_STATUS)
# "سجل" هنا مع سياق الماضي (أخدت/أخذت) أو النفي
STATUS_UPDATE_WORDS = _norm_set({"أخدت", "اخدت", "أخذت", "سجل", "تاكيد", "تأكيد", "انتهيت", "خلصت", "تممت"})'''

if old_status in content:
    content = content.replace(old_status, new_status)
    print("Fixed STATUS_UPDATE_WORDS (comment only)")
else:
    print("Could not find STATUS_UPDATE_WORDS")

# Now fix the logic in rule_route to better distinguish
# The issue is that has_status_update is true when "سجل" is present
# We need to require either past tense verb OR negation for status update
old_logic = '''        # 1. UPDATE_MEDICATION_STATUS: تقرير أخذ/عدم أخذ الدواء
        # يتطلب: كلمة دواء + (كلمة تحديث حالة أو نفي) + لا يوجد طلب إنشاء تذكير مستقبلي
        if (has_status_update or has_negation) and not (has_reminder_create or has_alarm_words or (has_remind_words and timed)):
            if has_negation:
                return "UPDATE_MEDICATION_STATUS", "medication+status+negation"
            return "UPDATE_MEDICATION_STATUS", "medication+status+taken"'''

new_logic = '''        # 1. UPDATE_MEDICATION_STATUS: تقرير أخذ/عدم أخذ الدواء
        # يتطلب: كلمة دواء + (فعل ماضٍ صريح أو نفي) + لا يوجد طلب إنشاء تذكير مستقبلي
        # "سجل" وحده لا يكفي - يحتاج "أخدت/أخذت" أو نفي
        has_past_tense = bool(allc & _norm_set({"أخدت", "اخدت", "أخذت", "انتهيت", "خلصت", "تممت"}))
        if (has_past_tense or has_negation) and not (has_reminder_create or has_alarm_words or (has_remind_words and timed)):
            if has_negation:
                return "UPDATE_MEDICATION_STATUS", "medication+status+negation"
            return "UPDATE_MEDICATION_STATUS", "medication+status+taken"'''

if old_logic in content:
    content = content.replace(old_logic, new_logic)
    print("Fixed UPDATE_MEDICATION_STATUS logic")
else:
    print("Could not find UPDATE_MEDICATION_STATUS logic")
    idx = content.find("UPDATE_MEDICATION_STATUS: تقرير")
    if idx >= 0:
        print(f"Found at {idx}: {repr(content[idx:idx+300])}")

with open('scripts/route_command.py', 'w', encoding='utf-8') as f:
    f.write(content)
print("Done")