with open('scripts/route_command.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find and replace the rule_route function start to move medication checks before COMMUNICATION_VERBS check
old_start = '''def rule_route(text):
    norm = normalize(text)
    toks = norm.split()
    allc = set().union(*[candidates(t) for t in toks]) if toks else set()
    timed = bool(allc & TIME_MARK) or bool(re.search(r"\\d", norm))

    # التحقق من سياق منبه صريح (ليس دواء)
    alarm_context = bool(allc & ALARM_CONTEXT)

    # إذا كان الإجراء الأساسي اتصال/إرسال والكلمة الطبية مجرد سياق -> اترك للموديل يحدد القصد
    if allc & COMMUNICATION_VERBS and allc & MED:
        return None

    # دواء: تمييز بين العرض، الجدول، التذكير، وتحديث الحالة
    if allc & MED:'''

new_start = '''def rule_route(text):
    norm = normalize(text)
    toks = norm.split()
    allc = set().union(*[candidates(t) for t in toks]) if toks else set()
    timed = bool(allc & TIME_MARK) or bool(re.search(r"\\d", norm))

    # التحقق من سياق منبه صريح (ليس دواء)
    alarm_context = bool(allc & ALARM_CONTEXT)

    # دواء: تمييز بين العرض، الجدول، التذكير، وتحديث الحالة
    # يتم فحص هذا أولاً قبل أفعال التواصل لتجنب تصنيف "سجل الدواء" كرسالة
    if allc & MED:
        # التحقق من النفي أولاً (لـ UPDATE_MEDICATION_STATUS)
        has_negation = bool(allc & STATUS_NEGATION_WORDS)
        has_status_update = bool(allc & STATUS_UPDATE_WORDS)
        has_list_request = bool(allc & LIST_MED_WORDS)
        has_schedule_request = bool(allc & SCHEDULE_WORDS)
        has_reminder_create = bool(allc & REMINDER_CREATE_WORDS)
        has_alarm_words = bool(allc & ALARM_WORDS)
        has_remind_words = bool(allc & REMIND)
        has_cancel_verbs = bool(allc & CANCEL_VERBS)

        # 1. UPDATE_MEDICATION_STATUS: تقرير أخذ/عدم أخذ الدواء
        # يتطلب: كلمة دواء + (كلمة تحديث حالة أو نفي) + لا يوجد طلب إنشاء تذكير مستقبلي
        if (has_status_update or has_negation) and not (has_reminder_create or has_alarm_words or (has_remind_words and timed)):
            if has_negation:
                return "UPDATE_MEDICATION_STATUS", "medication+status+negation"
            return "UPDATE_MEDICATION_STATUS", "medication+status+taken"

        # 2. GET_MEDICATIONS: طلب عرض/إدراج الأدوية
        # كلمات: عرض، وريني، إيه، قائمة، لستة، الكل
        if has_list_request and not (has_schedule_request or has_reminder_create or has_alarm_words or (has_remind_words and timed)):
            return "GET_MEDICATIONS", "medication+list"

        # 3. CREATE_MEDICATION_REMINDER: إنشاء تذكير مستقبلي
        # كلمات: فكرني، نبهني، ذكرني، اضبط، حط + وقت/منبه
        if (has_reminder_create or has_alarm_words or (has_remind_words and timed)) and not has_negation:
            if has_alarm_words or (has_remind_words and timed):
                return "CREATE_MEDICATION_REMINDER", "medication+alarm"
            return "CREATE_MEDICATION_REMINDER", "medication+remind"

        # 4. GET_MEDICATION_SCHEDULE: استفسار عن مواعيد/جدول الدواء
        # كلمات: مواعيد، جدول، إمتى، الساعة، ميعاد، وقت
        if has_schedule_request:
            return "GET_MEDICATION_SCHEDULE", "medication+schedule"

        # 5. دواء + إلغاء/إيقاف -> قد يكون إلغاء تذكير (لا نعتبره تحديث حالة)
        if has_cancel_verbs:
            return None  # يترك للموديل أو قواعد أخرى

        # 6. دواء + أفعال إنشاء عامة -> افتراضي للجدول (للاستفسارات العامة)
        if allc & CREATE_VERBS:
            return "GET_MEDICATION_SCHEDULE", "medication+create-verb"

        # 7. كلمة دواء وحدها -> افتراضي للجدول (للاستفسارات العامة مثل "إمتى معاد جرعتي؟")
        return "GET_MEDICATION_SCHEDULE", "medication-keyword"

    # إذا كان الإجراء الأساسي اتصال/إرسال والكلمة الطبية مجرد سياق -> اترك للموديل يحدد القصد
    # يتم بعد فحص نوايا الدواء لتجنب تصنيف "سجل الدواء" كرسالة
    if allc & COMMUNICATION_VERBS and allc & MED:
        return None'''

if old_start in content:
    content = content.replace(old_start, new_start)
    with open('scripts/route_command.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Successfully fixed rule_route priority")
else:
    print("ERROR: Could not find the exact text to replace")
    idx = content.find("إذا كان الإجراء الأساسي")
    if idx >= 0:
        print(f"Found at index {idx}: {repr(content[idx:idx+300])}")
