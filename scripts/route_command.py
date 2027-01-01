import re

DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")

def normalize(s):
    s = DIAC.sub("", str(s))
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي").replace("ء", "")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

PREFIXES = ["وال", "بال", "فال", "كال", "لل", "ال", "و", "ب", "ل", "ف", "ك", "ها"]
SUFFIXES = ["ي", "ك", "ه", "نا", "ها", "هم", "لي"]

def candidates(tok):
    c = {tok}
    for p in PREFIXES:
        if tok.startswith(p) and len(tok) > len(p) + 1:
            c.add(tok[len(p):])
    for x in list(c):
        for s in SUFFIXES:
            if x.endswith(s) and len(x) > len(s) + 2:
                c.add(x[:-len(s)])
    return c

def within_one_edit(a, b):
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))

# ---- القواعد: كلمات مفتاحية (كود فقط، مش داتا) ----
MED = {"دوا", "ادويه", "ادويت", "جرعه", "جرعت", "جرعات", "حبوب", "حباي", "حبايه", "مضاد", "حيوي", "مكمل", "غذائي", "المضاد", "الحيوي", "المكمل", "الغذائي", "مضاد حيوي", "مكمل غذائي", "علاج", "خطة"}
APPT = {"ميعاد", "معاد", "مواعيد", "موعد", "حجز", "حجوزات", "احجز", "كشف", "كشوفات", "كشوف", "قائمه", "قائمة", "لسته", "لستة"}
APPT_PHRASES = [
    r"\bعندي (?:ال)?(?:دكتور|طبيب|كشف|عياده)\b",
    r"\b(?:هروح|اروح) (?:ل)?(?:ال)?(?:دكتور|طبيب|عياده|مستشفي)\b",
]
# الجمل دي بتروح للموديل مش للقواعد
EXCLUDE = {
    # إنشاء منبه / رسالة / مكالمة (أفعال تواصل تُستثنى من check OUT_OF_SCOPE العالمي في النلا.router)
    "منبه", "منبهات", "اضبط", "نبهني", "حط", "ابعت", "ابعته", "بعت", "بعته",
    "ارسل", "رساله", "واتساب", "واتس", "اتصل", "كلم", "رن", "سجل",
    # إنشاء / حذف / تعديل موعد
    "ضيف", "اضف", "اضيف", "احجز", "رتب", "امسح", "احذف", "الغي", "الغ", "حدد", "احدد", "تحديد",
    "حذف", "ازاله", "ازل", "تمسح", "مسح", "ضبط", "اسجل", "تسجل", "كرر",
    # سياقات غير طبية
    "قطار", "قطارات", "طياره", "طايره", "طيران", "رحله", "باص", "مباراه", "مباريات",
    "حفله", "حفلات", "فعاليات", "مسرح", "سينما",
    # قوايم وإيميلات
    "قايمه", "ايميل", "email", "بريد",
    # حجوزات غير طبية (مطعم، فندق، هدية، إلخ) -> OUT_OF_SCOPE
    "مطعم", "مطاعم", "فندق", "فنادق", "هدية", "هدايا", "فاتورة", "فواتير",
    "سينما", "تذاكر", "تذكرة", "طيران", "رحلة", "سفر",
    "عيد", "عيد ميلاد", "احتفال", "حفل", "زفاف",
    "مقر", "عمل", "وظيفة", "مقابلة",
    # وسائل تواصل ووسائل التواصل الاجتماعي -> OUT_OF_SCOPE
    "انشر", "اقرأ", "اكتب",
    # مواصلات عامة -> OUT_OF_SCOPE
    "أتوبيس", "أتوبيسات",
    # مواقع تواصل اجتماعي غير طبية -> OUT_OF_SCOPE
    "بوست", "بوستات", "فيسبوك", "فيس بوك", "تغريدة", "تغريدات", "إنستجرام", "انستجرام", "تيك توك", "سناب شات",
}
REMIND = {"ذكرني", "فكرني"}
TIME_MARK = {"ساعه", "كل", "عند", "بعد", "مساء", "صباحا"}
ALARM_WORDS = {"منبه", "منبهات", "نبهني", "اضبط"}
CREATE_VERBS = {"ضيف", "اضف", "اضيف", "اضافه", "سجل", "حط", "غير", "عدل", "احجز", "حجز", "حدث", "حدث بيانات"}
FUZZY_VERBS = {"احجز", "امسح", "احذف", "الغي", "اضيف"}      # بتتطابق مع غلطة حرف واحد (طول 4+)

# وسياق منبه/تذكير صريح للتمييز بين منبه دواء ومنبه عام
ALARM_CONTEXT = {"منبه", "منبهات", "تنبيه", "تذكير", "صحه", "صحي", "استيقاظ", "اصحى", "صحي"}

# كل التوكنات المطابقة ضدها allc التي هي مُطبيعة (normalize)،
# فلو بقيت مجموعات الكلمات كما هي (مكتوبة بالأحرف الأصلية) لن تتطابق.
# نُطبيع كل المجموعات هنا مرة واحدة عند التحميل.
def _norm_set(s):
    return {normalize(w) for w in s}

MED = _norm_set(MED)
APPT = _norm_set(APPT)
EXCLUDE = _norm_set(EXCLUDE)
CREATE_VERBS = _norm_set(CREATE_VERBS)
FUZZY_VERBS = _norm_set(FUZZY_VERBS)
ALARM_WORDS = _norm_set(ALARM_WORDS)
REMIND = _norm_set(REMIND)
TIME_MARK = _norm_set(TIME_MARK)
ALARM_CONTEXT = _norm_set(ALARM_CONTEXT)

# أفعال إلغاء الدواء (مُطبيعة)
CANCEL_VERBS = _norm_set({"أوقف", "إلغاء", "حذف", "مسح", "توقف", "أوقفت", "ألغيت", "حذفت", "مسحت", "الغي", "الغا", "الغ"})

# كلمات إدراج/عرض الأدوية (لـ GET_MEDICATIONS)
LIST_MED_WORDS = _norm_set({"عرض", "وريني", "ورني", "أظهر", "أعرض", "إيه", "ايه", "قائمة", "لستة", "كل", "الكل", "ديلي"})

# كلمات جدول/مواعيد الأدوية (لـ GET_MEDICATION_SCHEDULE)
SCHEDULE_WORDS = _norm_set({"مواعيد", "جدول", "إمتى", "امتى", "متى", "الساعة", "ميعاد", "وقت",
    "جرعات", "جرعه", "جرعت", "خطة", "علاج", "بكرة", "النهارده", "القادم", "التالي", "التالية", "الجاي", "الجاية"})

# كلمات إنشاء تذكير (لـ CREATE_MEDICATION_REMINDER)
# "سجل" أُزيل من هنا لأنه يُستخدم أكثر لتحديث الحالة (سجل إني أخدت)
REMINDER_CREATE_WORDS = _norm_set({"فكرني", "نبهني", "ذكرني", "اضبط", "حط", "عمل", "اعمل", "اضافة", "أضف", "ضيف"})

# كلمات تحديث حالة الدواء (لـ UPDATE_MEDICATION_STATUS)
# "سجل" هنا مع سياق الماضي (أخدت/أخذت/خدت) أو النفي
STATUS_UPDATE_WORDS = _norm_set({"أخدت", "اخدت", "أخذت", "خدت", "سجل", "تاكيد", "تأكيد", "انتهيت", "خلصت", "تممت"})

# كلمات نفي لتحديث الحالة (ماخدتش، ما أخدتش، إلخ)
STATUS_NEGATION_WORDS = _norm_set({"مأخدتش", "ماخدتش", "ماخدتهاش", "ما أخدتش", "مااخدتش", "اخدتش", "لم آخذ", "لم اخذ", "نسيت", "نسيان", "فوته", "فوتني", "skipped", "missed"})

# كلمات إدارة الدواء (لـ MANAGE_MEDICATION - backward compatibility)
# إضافة، تعديل، تحديث بيانات الدواء (لا تشمل الإلغاء/الحذف - تلك تعود للموديل)
MANAGE_MED_WORDS = _norm_set({"ضيف", "اضف", "اضيف", "اضافة", "أضف", "ضيف", "سجل", "حط", "غير", "عدل", "حدث", "حدث بيانات", "حدثبيانات"})

# كلمات إيقاف/إلغاء الدواء - تُترك للموديل (كما في التصميم الأصلي)
# "أوقف", "إيقاف", "توقف", "ألغي", "الغ", "احذف", "امسح", "مسح", "حذف", "إزالة", "ازل"
# موجودة في CANCEL_VERBS وتعود None


APPT_CANCEL_VERBS = _norm_set({"امسح", "احذف", "الغي", "الغ", "الغا", "لغي", "سحب", "حذف", "إزالة", "أزل", "تمسح", "مسح"})

# أفعال التواصل التي يجب ألا تُطلق OUT_OF_SCOPE عالميًا (تُترك للموديل)
# يُستثنى من global EXCLUDE check في nlu_router.route()
COMMUNICATION_VERBS = _norm_set({"اتصل", "كلم", "رن", "ارسل", "ابعت", "بعت", "بعته", "اكتب", "سجل", "اسجل", "اتصل", "حط", "هات", "واتساب", "واتس", "رساله"})

# أفعال الاتصال فقط (مكالمة، ليس إرسال رسالة) — تُستخدم لقاعدة الاتصال بجهة اتصال
CALL_VERBS_LOCAL = _norm_set({"اتصل", "كلم", "رن", "هات", "تكلم", "اتكلم", "هاتلي", "هاتلى"})

# كلمات تدل على إرسال رسالة (وليس مكالمة)
MESSAGE_VERBS = _norm_set({"ارسل", "ابعت", "بعت", "بعته", "اكتب", "سجل", "اسجل", "واتساب", "واتس", "رساله", "رسالة", "تسجيل", "صوتي", "تسجيله", "صوتية", "تلجرام", "تيليجرام", "ماسنجر", "فيسبوك", "انستا"})

# سياقات منصات الرسائل
MESSAGE_PLATFORMS = _norm_set({"واتساب", "واتس", "تلجرام", "تيليجرام", "ماسنجر", "فيسبوك", "انستا", "انستجرام", "سلاك", "ايميل", "بريد"})

# EXCLUDE غير التواصلية فقط → تُستخدم في global OUT_OF_SCOPE check
NON_COMM_EXCLUDE = EXCLUDE - COMMUNICATION_VERBS

# سياقات غير طبية للحجوزات (مُธรรมะ للمقارنة ضد allc)
NON_MEDICAL_BOOKING = _norm_set({"مطعم", "مطاعم", "فندق", "فنادق", "هدية", "هدايا", "سينما", "تذاكر", "تذكرة", "طيران", "رحلة", "سفر", "عيد", "عيد ميلاد", "احتفال", "حفل", "زفاف", "مقر", "عمل", "وظيفة", "مقابلة", "أتوبيس", "أتوبيسات", "باص", "باصات", "قطار", "قطارات", "جامعة", "مشروع", "جامعة"})

def rule_route(text):
    norm = normalize(text)
    toks = norm.split()
    allc = set().union(*[candidates(t) for t in toks]) if toks else set()
    timed = bool(allc & TIME_MARK) or bool(re.search(r"\d", norm))

    # التحقق من سياق منبه صريح (ليس دواء)
    alarm_context = bool(allc & ALARM_CONTEXT)

    # إرسال رسالة: كشف نية الإرسال أولاً (قبل الدواء/المواعيد)
    # إذا وجد فعل إرسال + سياق رسالة (رسالة، واتساب، تسجيل، صوتي، منصات، أو علامات محتوى الرسالة) -> SEND_MESSAGE
    # سياق الرسالة يغلب على حجز المواعيد
    has_message_verb = bool(allc & MESSAGE_VERBS)
    # رسالة محتوى: "أن/قول/بأن/أنه/إني" تدل على أن ما يلي هو محتوى الرسالة
    message_content_markers = _norm_set({"أن", "قول", "بأن", "انه", "انه", "ان", "إني", "اني"})
    has_message_context = (bool(allc & MESSAGE_PLATFORMS) or
                           bool(allc & _norm_set({"رسالة", "رساله", "تسجيل", "صوتي", "تسجيله", "صوتية", "فون", "الخط"})) or
                           bool(allc & message_content_markers))
    if has_message_verb and has_message_context:
        # استثناء فقط: إذا كان السياق أساسي دواء مع فعل إنشاء تذكير/تحديث حالة صريح
        if not (allc & MED and (allc & REMINDER_CREATE_WORDS or allc & ALARM_WORDS or allc & STATUS_UPDATE_WORDS)):
            return "SEND_MESSAGE", "message+verb+context"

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
        # يتطلب: كلمة دواء + (فعل ماضٍ صريح أو نفي) + لا يوجد طلب إنشاء تذكير مستقبلي
        # "سجل" وحده لا يكفي - يحتاج "أخدت/أخذت/خدت" أو نفي
        has_past_tense = bool(allc & _norm_set({"أخدت", "اخدت", "أخذت", "خدت", "انتهيت", "خلصت", "تممت"}))
        if (has_past_tense or has_negation) and not (has_reminder_create or has_alarm_words or (has_remind_words and timed)):
            if has_negation:
                return "UPDATE_MEDICATION_STATUS", "medication+status+negation"
            return "UPDATE_MEDICATION_STATUS", "medication+status+taken"

        # 2. CREATE_MEDICATION_REMINDER: إنشاء تذكير مستقبلي (أولوية أعلى من جدول الاستفسارات)
        # كلمات: فكرني، نبهني، ذكرني، اضبط، حط + وقت/منبه
        # هذا يتقدم على GET_MEDICATION_SCHEDULE لأن كلمات الجدول (ميعاد، الساعة، كل) تظهر في أوامر الإنشاء أيضاً
        if (has_reminder_create or has_alarm_words or (has_remind_words and timed)) and not has_negation:
            if has_alarm_words or (has_remind_words and timed):
                return "CREATE_MEDICATION_REMINDER", "medication+alarm"
            return "CREATE_MEDICATION_REMINDER", "medication+remind"

        # 3. MANAGE_MEDICATION: إدارة الدواء (إضافة، تعديل، حذف، إيقاف) - backward compatibility
        # كلمات:ضيف، أضف، سجل، حط، غير، عدل، حدث، أوقف، ألغي، احذف، امسح
        # يتم فحصه قبل الجدول لأن عمليات التعديل غالباً ما تذكر "ميعاد/وقت/جرعة" كشيء يتم تعديله
        # ولكن ليس إذا كان هناك وقت/منبه صريح لإنشاء تذكير جديد (فهذا CREATE_MEDICATION_REMINDER)
        # وليس إذا كان هناك نفي/ماضٍ (فهذا UPDATE_MEDICATION_STATUS)
        has_manage_words = bool(allc & MANAGE_MED_WORDS)
        if has_manage_words and not (has_alarm_words or (has_remind_words and timed) or has_negation):
            # تجنب التداخل مع CREATE_MEDICATION_REMINDER (الذي يحتاج وقت/منبه صريح للإنشاء)
            # تجنب التداخل مع UPDATE_MEDICATION_STATUS (الذي يحتاج ماضٍ/نفي)
            return "MANAGE_MEDICATION", "medication+manage"

        # 4. GET_MEDICATION_SCHEDULE: استفسار عن مواعيد/جدول الدواء
        # إذا وجد طلب جدول/مواعيد مع دواء -> GET_MEDICATION_SCHEDULE
        # حتى لو فيه "ديلي/إيه/قائمة" - الكلمات الجدولية تغلب
        # ولكن ليس إذا كان فيه أفعال إلغاء (ألغي ميعاد الدواء -> نموذج)
        if has_schedule_request and not has_cancel_verbs:
            return "GET_MEDICATION_SCHEDULE", "medication+schedule"

        # 5. GET_MEDICATIONS: طلب عرض/إدراج الأدوية (قائمة بسيطة)
        # كلمات: عرض، وريني، إيه، قائمة، لستة، الكل
        # لكن ليس إذا كان فيه كلمات إنشاء تذكير أو جدول
        if has_list_request and not (has_reminder_create or has_alarm_words or (has_remind_words and timed)):
            return "GET_MEDICATIONS", "medication+list"

        # 6. دواء + إلغاء/إيقاف -> قد يكون إلغاء تذكير (لا نعتبره تحديث حالة)
        # يجب أن يكون قبل فحص الجدول لتجنب تصنيف "ألغي ميعاد الدواء" كجدول
        if has_cancel_verbs:
            return None  # يترك للموديل أو قواعد أخرى

        # 7. دواء + أفعال إنشاء عامة -> افتراضي للجدول (للاستفسارات العامة)
        if allc & CREATE_VERBS:
            return "GET_MEDICATION_SCHEDULE", "medication+create-verb"

        # 8. كلمة دواء وحدها -> افتراضي للجدول (للاستفسارات العامة مثل "إمتى معاد جرعتي؟")
        return "GET_MEDICATION_SCHEDULE", "medication-keyword"

    # اتصال بشخص أو جهة اتصال -> CALL_CONTACT
    # أفعال الاتصال (اتصل، كلم، رن، هات، إلخ) من غير سياق موعد/حجز -> مكالمة
    # يتم بعد فحص الدواء والرسالة لتجنب تداخل السياقات، وقبل المواعيد لالتقاط "اتصل بالدكتور" إلخ
    if allc & CALL_VERBS_LOCAL and not (allc & APPT):
        return "CALL_CONTACT", "call-verb"

    # إذا كان الإجراء الأساسي اتصال/إرسال والكلمة الطبية مجرد سياق -> اترك للموديل يحدد القصد
    # يتم بعد فحص نوايا الدواء لتجنب تصنيف "سجل الدواء" كرسالة
    if allc & COMMUNICATION_VERBS and allc & MED:
        return None

    # حجوزات/إلغاءات المواعيد: الإلغاء له الأولوية على الإنشاء (مثال: "الغي حجز العيادة")
    if allc & APPT:
        if allc & APPT_CANCEL_VERBS:
            return "CANCEL_APPOINTMENT", "appointment+cancel-verb"
        if allc & CREATE_VERBS and not (allc & NON_MEDICAL_BOOKING):
            return "CREATE_APPOINTMENT", "appointment+create-verb"
        # مواعيد عامة من غير فعل إنشاء/إلغاء -> GET_APPOINTMENTS (إلا إذا كان سياق غير طبي)
        if not (allc & NON_MEDICAL_BOOKING):
            return "GET_APPOINTMENTS", "appointment-keyword"
        # سياق غير طبي -> يخرج للقواعد العامة

    fuzzy = any(len(t) >= 4 and any(within_one_edit(t, v) for v in FUZZY_VERBS) for t in toks)
    if fuzzy or (allc & EXCLUDE):
        return None
    if (allc & REMIND) and timed:
        return None                       # تذكير بوقت صريح من غير دوا

    if any(re.search(p, norm) for p in APPT_PHRASES):
        return "GET_APPOINTMENTS", "appointment-phrase"
    return None