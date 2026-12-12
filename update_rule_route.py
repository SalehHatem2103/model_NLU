with open('scripts/route_command.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find and replace the medication section in rule_route
old_med_section = '''    # دوا + منبه/تذكير بوقت = إنشاء تذكير دواء | دوا + إضافة/تعديل = إدارة الدواء
    if allc & MED:
        # دواء + إلغاء/إيقاف/توقف -> إدارة الدواء (إلغاء تذكير، تعديل جرعة، إلخ)
        if allc & CANCEL_VERBS:
            return "MANAGE_MEDICATION", "medication+cancel"
        # إذا كان فيه سياق منبه صريح (منبه، تنبيه، استيقاظ) -> هذا منبه عام مش دواء
        if alarm_context and not ((allc & ALARM_WORDS) or ((allc & REMIND) and timed)):
            return None  # يترك للموديل
        if (allc & ALARM_WORDS) or ((allc & REMIND) and timed):
            return "CREATE_MEDICATION_REMINDER", "medication+alarm"
        # دوا + تذكير من غير وقت صريح = إنشاء تذكير دواء (الافتراضي)
        if allc & REMIND:
            return "CREATE_MEDICATION_REMINDER", "medication+remind"
        if allc & CREATE_VERBS:
            return "MANAGE_MEDICATION", "medication+create-verb"
        if allc & MED:                        # الدوا الأول (عشان "إمتى معاد جرعتي؟")
            return "GET_MEDICATION_SCHEDULE", "medication-keyword"'''

new_med_section = '''    # دواء: تمييز بين العرض، الجدول، التذكير، وتحديث الحالة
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
        return "GET_MEDICATION_SCHEDULE", "medication-keyword"'''

if old_med_section in content:
    content = content.replace(old_med_section, new_med_section)
    with open('scripts/route_command.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Successfully updated rule_route medication section")
else:
    print("ERROR: Could not find the exact old medication section")
    # Debug: show what we're looking for
    idx = content.find("دوا + منبه")
    if idx >= 0:
        print(f"Found at index {idx}: {repr(content[idx:idx+200])}")
    else:
        print("Not found at all")
