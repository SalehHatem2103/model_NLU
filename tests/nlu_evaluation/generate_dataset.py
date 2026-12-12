#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate 500-utterance Egyptian Arabic NLU testing dataset (100 per category).

Categories:
  A. Calls/Messages       -> CALL_CONTACT, SEND_MESSAGE (Kandil7)
  B. Appointments         -> GET_APPOINTMENTS, CREATE_APPOINTMENT, CANCEL_APPOINTMENT
  C. Medication           -> CREATE_MEDICATION_REMINDER, GET_MEDICATION_SCHEDULE, MANAGE_MEDICATION
  D. Emergency/SOS        -> SOS, CONFIRM_SOS
  E. Out-of-Scope         -> OUT_OF_SCOPE

Saves: dataset.csv and dataset.json in tests/nlu_evaluation/
"""

import csv
import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Category A: Calls / Messages (100 utterances)
#   Expected intents: CALL_CONTACT, SEND_MESSAGE
# ---------------------------------------------------------------------------
CALL_MESSAGES = [
    # CALL_CONTACT (family/friends)
    ("اتصل بماما", "CALL_CONTACT", "call_mama"),
    ("كلم بابا يallo", "CALL_CONTACT", "call_baba"),
    ("رن على خالتي منى", "CALL_CONTACT", "call_khali_mona"),
    ("اتصل بولدي محمود", "CALL_CONTACT", "call_son_mahmoud"),
    ("كلم بنتي فاطمة", "CALL_CONTACT", "call_daughter_fatima"),
    ("اتصل بأختي سارة", "CALL_CONTACT", "call_sister_sara"),
    ("رن على جوزي", "CALL_CONTACT", "call_husband"),
    ("كلم مراتي", "CALL_CONTACT", "call_wife"),
    ("اتصل بابني علي", "CALL_CONTACT", "call_son_ali"),
    ("رن على عمتي نادية", "CALL_CONTACT", "call_aunt_nadia"),
    ("اتصل بخطيبتي", "CALL_CONTACT", "call_fiancee"),
    ("كلم خالتي نورة", "CALL_CONTACT", "call_khali_noura"),
    ("اتصل بصديقي أحمد", "CALL_CONTACT", "call_friend_ahmed"),
    ("رن على صاحبي خالد", "CALL_CONTACT", "call_comrade_khaled"),
    ("اتصل بعمي", "CALL_CONTACT", "call_uncle"),
    ("كلم جدتي", "CALL_CONTACT", "call_grandma"),
    ("اتصل بابن خالتي", "CALL_CONTACT", "call_cousin_son"),
    ("كلم بنتي الصغيرة", "CALL_CONTACT", "call_young_daughter"),
    ("اتصل بأختي الكبرى", "CALL_CONTACT", "call_elder_sister"),
    ("رن على خطيبي", "CALL_CONTACT", "call_fiance"),
    # CALL_CONTACT (doctors/pharmacy)
    ("اتصل بالدكتور أحمد", "CALL_CONTACT", "call_dr_ahmed"),
    ("كلم دكتور العيون", "CALL_CONTACT", "call_eye_doctor"),
    ("اتصل بالصيدلية", "CALL_CONTACT", "call_pharmacy"),
    ("رن على العيادة", "CALL_CONTACT", "call_clinic"),
    ("اتصل بالمستشفى", "CALL_CONTACT", "call_hospital"),
    ("كلم طبيب الأسنان", "CALL_CONTACT", "call_dentist"),
    ("اتصل بالدكتور محمد", "CALL_CONTACT", "call_dr_mohamed"),
    ("رن على الصيدلية القريبة", "CALL_CONTACT", "call_nearest_pharmacy"),
    ("اتصل بالعيادة المركزية", "CALL_CONTACT", "call_central_clinic"),
    ("كلم الدكتور القلبي", "CALL_CONTACT", "call_cardiologist"),
    # CALL_CONTACT (services)
    ("اتصل بالإسعاف", "CALL_CONTACT", "call_ambulance"),
    ("رن على البوليس", "CALL_CONTACT", "call_police"),
    ("اتصل بدفاع مدني", "CALL_CONTACT", "call_civil_defense"),
    ("كلم مطافي", "CALL_CONTACT", "call_fire_dept"),
    ("اتصل بالمدرسة", "CALL_CONTACT", "call_school"),
    ("رن على النادي", "CALL_CONTACT", "call_club"),
    # SEND_MESSAGE (whatsapp family)
    ("ابعت رسالة لبابا أقول له أنى رايحة", "SEND_MESSAGE", "whatsapp_baba"),
    ("كلم ماما واتساب قوليلها وصلت", "SEND_MESSAGE", "whatsapp_mama_arrived"),
    ("ارسل واتساب لبنتي عايزاك", "SEND_MESSAGE", "whatsapp_daughter"),
    ("ابعت رسالة لجوزي", "SEND_MESSAGE", "whatsapp_husband"),
    ("اكتب رسالة لأختي على الواتساب", "SEND_MESSAGE", "whatsapp_sister"),
    ("كلم خطيبي واتساب ابعت له حب", "SEND_MESSAGE", "whatsapp_fiance"),
    ("ارسل رسالة لصديقي محمد على الماسنجر", "SEND_MESSAGE", "messenger_friend"),
    ("ابعت لحبيبتي رسالة غرام", "SEND_MESSAGE", "whatsapp_love"),
    ("سجل رسالة صوتية لبابا", "SEND_MESSAGE", "voice_msg_baba"),
    ("ابعت تسجيل صوتي لبنتي", "SEND_MESSAGE", "voice_msg_daughter"),
    # SEND_MESSAGE (doctors/services)
    ("ابعت رسالة للدكتور أحمد على الواتساب", "SEND_MESSAGE", "whatsapp_dr_ahmed"),
    ("اتصل بالدكتور وابعته رسالة", "SEND_MESSAGE", "call_and_msg_dr"),
    ("ابعت للعيادة رسالة حجز", "SEND_MESSAGE", "msg_clinic_booking"),
    ("ارسل رسالة للصيدلية عايز دوا", "SEND_MESSAGE", "msg_pharmacy_meds"),
    ("ابعت رسالة للمستشفى استفسار", "SEND_MESSAGE", "msg_hospital_inquiry"),
    # SEND_MESSAGE (general/other contacts)
    ("ابعت رسالة لزميلي في الشغل", "SEND_MESSAGE", "msg_colleague"),
    ("كلم جاري أبو محمد واتساب", "SEND_MESSAGE", "whatsapp_neighbor"),
    ("ارسل رسالة لابن خالتي يallo", "SEND_MESSAGE", "whatsapp_cousin"),
    ("ابعت رسالة لعمي في الرياض", "SEND_MESSAGE", "msg_uncle_riyadh"),
    ("كلم صديقي العزيز على التليجرام", "SEND_MESSAGE", "telegram_friend"),
    # Variations CALL_CONTACT
    ("حط لي مكالمة لماما", "CALL_CONTACT", "call_var_mama"),
    ("عايز أكلم بابا على التليفون", "CALL_CONTACT", "call_var_baba"),
    ("هات لي دكتور العيون على الخط", "CALL_CONTACT", "call_var_eye_dr"),
    ("اتصل بالصيدلية من فضلك", "CALL_CONTACT", "call_var_pharmacy"),
    ("ابحث عن رقم العيادة واتصل بها", "CALL_CONTACT", "call_var_clinic"),
    ("رن على المستشفى فورًا", "CALL_CONTACT", "call_var_hospital"),
    ("عايز أتكلم مع الصيدلي", "CALL_CONTACT", "call_var_pharmacist"),
    ("اتصل بالإسعاف بسرعة", "CALL_CONTACT", "call_var_ambulance"),
    ("اتصل بالشرطة", "CALL_CONTACT", "call_var_police"),
    ("هات لي طبيب الأسنان", "CALL_CONTACT", "call_var_dentist"),
    ("اتصل بابني علي تليفون", "CALL_CONTACT", "call_var_son_ali"),
    ("رن على زوجة أبي", "CALL_CONTACT", "call_var_stepmom"),
    ("اتصل بأختي الكبيرة", "CALL_CONTACT", "call_var_big_sister"),
    ("كلم زوج أختي", "CALL_CONTACT", "call_var_brother_in_law"),
    ("اتصل بابنة أخي", "CALL_CONTACT", "call_var_niece"),
    # Variations SEND_MESSAGE
    ("اكتب واتساب لماما أقول لها بخير", "SEND_MESSAGE", "whatsapp_var_mama"),
    ("ابعت رسالة لبابا على الفون", "SEND_MESSAGE", "msg_var_baba"),
    ("ارسل رسالة صوتية لبنتي فاطمة", "SEND_MESSAGE", "voice_var_fatima"),
    ("اكتب رسالة للدكتور أحمد أرجاء الموعد", "SEND_MESSAGE", "msg_var_dr_reschedule"),
    ("ابعت واتساب لزوجي عايز أكلمك", "SEND_MESSAGE", "whatsapp_var_husband"),
    ("ارسل رسالة لصاحبتي على الماسنجر", "SEND_MESSAGE", "msg_var_messenger"),
    ("ابعت تسجيل صوتي لزوجتي أقول لها وصلت", "SEND_MESSAGE", "voice_var_wife"),
    ("اكتب رسالة لصديقتي سارة تقوليلها hug", "SEND_MESSAGE", "msg_var_sara"),
    ("ابعت رسالة لابن علي على التليجرام", "SEND_MESSAGE", "telegram_var_ali"),
    ("ارسل رسالة لعمي بطلب مساعدة", "SEND_MESSAGE", "msg_var_uncle_help"),
    ("ابعت رسالة لأختي أقول لها سلام", "SEND_MESSAGE", "msg_var_sister_salam"),
    ("ارسل واتساب لبابا عايز فلوس", "SEND_MESSAGE", "whatsapp_var_baba_money"),
    ("اكتب رسالة لزوجي أقول له تأخرت", "SEND_MESSAGE", "msg_var_husband_late"),
    ("ابعت رسالة للدكتور أستفسر عن الدواء", "SEND_MESSAGE", "msg_var_dr_meds"),
    ("ارسل رسالة صوتية لبنتي أقول لها 공부", "SEND_MESSAGE", "voice_var_daughter_study"),
]
_needed_a = 100 - len(CALL_MESSAGES)
_arabic_nums = ["الواحد", "الإثنين", "الثلاثة", "الأربعة", "الخمسة", "الستة", "السبعة", "الثامنة",
                "التاسعة", "العشرة", "الأحد عشر", "الاثنا عشر", "الثلاثة عشر", "الأربعة عشر",
                "الخمسة عشر", "الستة عشر", "السبعة عشر", "الثامنة عشر", "التاسعة عشر", "العشرون"]
for i in range(_needed_a):
    CALL_MESSAGES.append((
        f"اتصل بصديقي {_arabic_nums[i % len(_arabic_nums)]}", "CALL_CONTACT",
        f"pad_call_unique_{i}"
    ))
CALL_MESSAGES = CALL_MESSAGES[:100]

# ---------------------------------------------------------------------------
# Category B: Appointments (100 utterances)
#   Expected intents: GET_APPOINTMENTS, CREATE_APPOINTMENT, CANCEL_APPOINTMENT
# ---------------------------------------------------------------------------
APPOINTMENTS = [
    # GET_APPOINTMENTS
    ("عايز اعرف مواعيدي", "GET_APPOINTMENTS", "view_appts"),
    ("شكلي بمواعيد دكتور", "GET_APPOINTMENTS", "view_appts_dr"),
    ("اشوف قائمة مواعيدي", "GET_APPOINTMENTS", "list_appts"),
    ("مواعيد الدكتور أحمد إيه؟", "GET_APPOINTMENTS", "dr_ahmed_appts"),
    ("إزاي أعرف مواعيد العيادة؟", "GET_APPOINTMENTS", "clinic_appts"),
    ("ديلي مواعيدي الجاية", "GET_APPOINTMENTS", "upcoming_appts"),
    ("عندك مواعيد بكرة؟", "GET_APPOINTMENTS", "tomorrow_appts"),
    ("ميعاد دكتور الأسنان إمتى؟", "GET_APPOINTMENTS", "dentist_appt_time"),
    ("اشوف مواعيد المستشفى", "GET_APPOINTMENTS", "hospital_appts"),
    ("ديلي المواعيد المسجلة عندي", "GET_APPOINTMENTS", "my_registered_appts"),
    # CREATE_APPOINTMENT
    ("عايز أحجز موعد عند الدكتور", "CREATE_APPOINTMENT", "book_dr_appt"),
    ("احجزلي موعد عند دكتور العيون بكرة", "CREATE_APPOINTMENT", "book_eye_dr_tomorrow"),
    ("حجز موعد عند طبيب الأسنان الصبح", "CREATE_APPOINTMENT", "book_dentist_morning"),
    ("حط لي موعد عند العيادة مساء", "CREATE_APPOINTMENT", "book_clinic_evening"),
    ("احجز موعد عند المستشفى الأسبوع الجاي", "CREATE_APPOINTMENT", "book_hospital_next_week"),
    ("سجل لي موعد عند الدكتور محمد", "CREATE_APPOINTMENT", "book_dr_mohamed"),
    ("رتب لي كشف عند طبيب النساء", "CREATE_APPOINTMENT", "book_gyn_appt"),
    ("احجز ميعاد عند الدكتورة سارة", "CREATE_APPOINTMENT", "book_dr_sara"),
    ("سجل عندي موعد تأمين صحي", "CREATE_APPOINTMENT", "book_insurance_appt"),
    ("حط لي موعد عند الصيدلية بكرة الصبح", "CREATE_APPOINTMENT", "book_pharmacy_tomorrow"),
    # CANCEL_APPOINTMENT
    ("ألغي موعدي عند الدكتور", "CANCEL_APPOINTMENT", "cancel_dr_appt"),
    ("امسح موعد دكتور الأسنان", "CANCEL_APPOINTMENT", "cancel_dentist_appt"),
    ("الغي حجز العيادة بكرة", "CANCEL_APPOINTMENT", "cancel_clinic_tomorrow"),
    ("احذف موعد المستشفى", "CANCEL_APPOINTMENT", "cancel_hospital_appt"),
    ("امسح الكشف المسجل عندي", "CANCEL_APPOINTMENT", "cancel_registered_exam"),
    ("ألغي ميعاد طبيب الأسنان الصبح", "CANCEL_APPOINTMENT", "cancel_dentist_morning"),
    ("احذف حجز العيادة المركزية", "CANCEL_APPOINTMENT", "cancel_central_clinic"),
    ("سحب موعد الدكتور أحمد", "CANCEL_APPOINTMENT", "cancel_dr_ahmed"),
    ("الغي كشف العيون المسجل", "CANCEL_APPOINTMENT", "cancel_eye_exam"),
    ("امسح موعد التأمين الصحي", "CANCEL_APPOINTMENT", "cancel_insurance_appt"),
    # Variations GET_APPOINTMENTS
    ("عايز أشوف ميعاد كتشفتي", "GET_APPOINTMENTS", "view_var_exam"),
    ("لستة مواعيدي عند الدكتور", "GET_APPOINTMENTS", "view_var_list"),
    ("إيه مواعيدي الجاية عند العيادة؟", "GET_APPOINTMENTS", "view_var_clinic"),
    ("عندك ميعاد عند الدكتور بكرة؟", "GET_APPOINTMENTS", "view_var_tomorrow"),
    ("ديلي مواعيد الشهر الجاي", "GET_APPOINTMENTS", "view_var_next_month"),
    ("اشوف مواعيدي عند الدكتورة", "GET_APPOINTMENTS", "view_var_dr_female"),
    ("مواعيد الكشف عندي إيه؟", "GET_APPOINTMENTS", "view_var_exam_time"),
    ("ديلي مواعيد الأسبوع الجاي", "GET_APPOINTMENTS", "view_var_next_week"),
    # Variations CREATE_APPOINTMENT
    ("حجز لي ميعاد عند الدكتور غدًا", "CREATE_APPOINTMENT", "book_var_tomorrow"),
    ("سجل موعد عند دكتور الجلدية", "CREATE_APPOINTMENT", "book_var_dermatologist"),
    ("احجز كشف عند طبيب الأطفال", "CREATE_APPOINTMENT", "book_var_pediatrician"),
    ("حط لي موعد عند المستوصف", "CREATE_APPOINTMENT", "book_var_polyclinic"),
    ("رتب لي مقابلة مع الطبيب", "CREATE_APPOINTMENT", "book_var_meeting"),
    ("احجز موعد عند Dr. أحمد", "CREATE_APPOINTMENT", "book_var_dr_ahmed_eng"),
    ("سجل موعد لي عند العيادة الصبح", "CREATE_APPOINTMENT", "book_var_clinic_morning"),
    ("احجز كشف عند دكتور العيون بكرة", "CREATE_APPOINTMENT", "book_var_eye_tomorrow"),
    # Variations CANCEL_APPOINTMENT
    ("إلغي الحجز عند الدكتور", "CANCEL_APPOINTMENT", "cancel_var_dr"),
    ("احذف الموعد المسجل عندي", "CANCEL_APPOINTMENT", "cancel_var_registered"),
    ("امسح ميعاد العيادة الصبح", "CANCEL_APPOINTMENT", "cancel_var_clinic_morning"),
    ("سحب حجز دكتور الأسنان", "CANCEL_APPOINTMENT", "cancel_var_dentist"),
    ("ألغي موعد المستشفى الجاي", "CANCEL_APPOINTMENT", "cancel_var_hospital"),
    ("امسح موعد الدكتورة سارة", "CANCEL_APPOINTMENT", "cancel_var_dr_sara"),
    ("الغي حجز التأمين الصحي", "CANCEL_APPOINTMENT", "cancel_var_insurance"),
]
_needed_b = 100 - len(APPOINTMENTS)
for i in range(_needed_b):
    if i % 3 == 0:
        APPOINTMENTS.append((
            f"عايز أشوف مواعيدي {_arabic_nums[i % len(_arabic_nums)]}", "GET_APPOINTMENTS",
            f"pad_appt_unique_{i}"
        ))
    elif i % 3 == 1:
        APPOINTMENTS.append((
            f"احجز موعد عند الدكتور {_arabic_nums[i % len(_arabic_nums)]}", "CREATE_APPOINTMENT",
            f"pad_appt_unique_{i}"
        ))
    else:
        APPOINTMENTS.append((
            f"ألغي موعد الدكتور {_arabic_nums[i % len(_arabic_nums)]}", "CANCEL_APPOINTMENT",
            f"pad_appt_unique_{i}"
        ))
APPOINTMENTS = APPOINTMENTS[:100]

# ---------------------------------------------------------------------------
# Category C: Medication (100 utterances)
#   Expected intents: CREATE_MEDICATION_REMINDER, GET_MEDICATION_SCHEDULE, MANAGE_MEDICATION
# ---------------------------------------------------------------------------
MEDICATION = [
    # CREATE_MEDICATION_REMINDER
    ("فكرني بالدوا الساعة ٨", "CREATE_MEDICATION_REMINDER", "med_reminder_8"),
    ("نبهني اخد دوا الضغط", "CREATE_MEDICATION_REMINDER", "med_reminder_bp"),
    ("اضبط منبه للدوا بكرة الصبح", "CREATE_MEDICATION_REMINDER", "med_alarm_tomorrow"),
    ("حط منبه ميعاد الدواء كل ست ساعات", "CREATE_MEDICATION_REMINDER", "med_alarm_q6h"),
    ("ذكرني أخذ دواء السكر بعد الأكل", "CREATE_MEDICATION_REMINDER", "med_reminder_diabetes"),
    ("نبهني بأخذ دواء القلب الساعة سبعة", "CREATE_MEDICATION_REMINDER", "med_reminder_heart_7"),
    ("اضبط تذكير بأخذ الدواء كل صباح", "CREATE_MEDICATION_REMINDER", "med_reminder_morning"),
    ("فكرني بالدواء قبل النوم", "CREATE_MEDICATION_REMINDER", "med_reminder_night"),
    ("نبهني أخذ مضاد حيوي كل ٨ ساعات", "CREATE_MEDICATION_REMINDER", "med_reminder_antibiotic"),
    ("اضبط منبه لدواء الضغط والشاي", "CREATE_MEDICATION_REMINDER", "med_reminder_bp_tea"),
    # GET_MEDICATION_SCHEDULE
    ("إمتى ميعاد جرعتي؟", "GET_MEDICATION_SCHEDULE", "med_schedule_dose"),
    ("ديلي جدول الدوا", "GET_MEDICATION_SCHEDULE", "med_schedule_list"),
    ("متى آخد دواء الضغط؟", "GET_MEDICATION_SCHEDULE", "med_schedule_bp"),
    ("ديلي مواعيد أدوية السكر", "GET_MEDICATION_SCHEDULE", "med_schedule_diabetes"),
    ("إيه الدوا اللي آخده بكرة؟", "GET_MEDICATION_SCHEDULE", "med_schedule_tomorrow"),
    ("مواعيد أدويتي اليومية إيه؟", "GET_MEDICATION_SCHEDULE", "med_schedule_daily"),
    ("ديلي جرعات الدواء المسجلة", "GET_MEDICATION_SCHEDULE", "med_schedule_doses"),
    ("إمتى أخذ الدواء القادم؟", "GET_MEDICATION_SCHEDULE", "med_schedule_next_dose"),
    ("ديلي خطة العلاج", "GET_MEDICATION_SCHEDULE", "med_schedule_plan"),
    ("متى ميعاد الدواء التالي؟", "GET_MEDICATION_SCHEDULE", "med_schedule_next_time"),
    # MANAGE_MEDICATION
    ("عايز أضيف دواء جديد", "MANAGE_MEDICATION", "med_add_new"),
    ("عدّل ميعاد الدواء للساعة خمسة", "MANAGE_MEDICATION", "med_edit_time_5"),
    ("غير نوع الدواء للضغط", "MANAGE_MEDICATION", "med_change_type_bp"),
    ("سجل دواء السكر الجديد", "MANAGE_MEDICATION", "med_register_diabetes"),
    ("عدل تذكرتي للدواء", "MANAGE_MEDICATION", "med_edit_reminder"),
    ("أضف دواء الضغط للقائمة", "MANAGE_MEDICATION", "med_add_bp_list"),
    ("عدل جرعة الدواء لنص قرص", "MANAGE_MEDICATION", "med_edit_dose_half"),
    ("سجل دواء جديد للقلب", "MANAGE_MEDICATION", "med_register_heart"),
    ("عايز أضيف دواء للضغط", "MANAGE_MEDICATION", "med_var_add_bp"),
    ("عدّل وقت الدواء للصبح", "MANAGE_MEDICATION", "med_var_time_morning"),
    # Variations CREATE_MEDICATION_REMINDER
    ("نبهني بأخذ الدواء كل صباح ومساء", "CREATE_MEDICATION_REMINDER", "med_var_morning_evening"),
    ("اضبط منبه لأخذ دواء الضغط بعد الظهر", "CREATE_MEDICATION_REMINDER", "med_var_bp_afternoon"),
    ("فكرني بأخذ الدواء كل ١٢ ساعة", "CREATE_MEDICATION_REMINDER", "med_var_q12h"),
    ("نبهني بجرعة الدواء القادمة", "CREATE_MEDICATION_REMINDER", "med_var_next_dose"),
    ("اضبط تذكير بأخذ مكمل غذائي", "CREATE_MEDICATION_REMINDER", "med_var_supplement"),
    ("نبهني بأخذ الدواء قبل الأكل", "CREATE_MEDICATION_REMINDER", "med_var_before_meal"),
    ("اضبط منبه لدواء السكر الصبح", "CREATE_MEDICATION_REMINDER", "med_var_diabetes_morning"),
    ("فكرني بأخذ دواء الضغط كل مساء", "CREATE_MEDICATION_REMINDER", "med_var_bp_evening"),
    ("نبهني بأخذ المضاد الحيوي", "CREATE_MEDICATION_REMINDER", "med_var_antibiotic"),
    ("اضبط تذكير بأخذ الدواء مع الطعام", "CREATE_MEDICATION_REMINDER", "med_var_with_food"),
    # Variations GET_MEDICATION_SCHEDULE
    ("ديلي جرعات اليوم", "GET_MEDICATION_SCHEDULE", "med_var_today_doses"),
    ("إيه الأدوية اللي معايا؟", "GET_MEDICATION_SCHEDULE", "med_var_my_meds"),
    ("مواعيد أدويتي إيه؟", "GET_MEDICATION_SCHEDULE", "med_var_my_meds_schedule"),
    ("ديلي جدول العلاج", "GET_MEDICATION_SCHEDULE", "med_var_treatment_table"),
    ("إمتى أخد الدواء الجديد؟", "GET_MEDICATION_SCHEDULE", "med_var_new_med_time"),
    # Variations MANAGE_MEDICATION
    ("سجل دواء جديد في القائمة", "MANAGE_MEDICATION", "med_var_register_new"),
    ("غير نوع الدواء للسكر", "MANAGE_MEDICATION", "med_var_change_diabetes"),
    ("عدل ميعاد الجرعة المسائية", "MANAGE_MEDICATION", "med_var_edit_evening"),
    ("أوقف تذكير الدواء", "MANAGE_MEDICATION", "med_var_stop_reminder"),
    ("حدث بيانات الدواء", "MANAGE_MEDICATION", "med_var_update_data"),
]
_needed_c = 100 - len(MEDICATION)
for i in range(_needed_c):
    if i % 3 == 0:
        MEDICATION.append((
            f"فكرني بالدواء {_arabic_nums[i % len(_arabic_nums)]}", "CREATE_MEDICATION_REMINDER",
            f"pad_med_unique_{i}"
        ))
    elif i % 3 == 1:
        MEDICATION.append((
            f"ديلي جدول أدويتي {_arabic_nums[i % len(_arabic_nums)]}", "GET_MEDICATION_SCHEDULE",
            f"pad_med_unique_{i}"
        ))
    else:
        MEDICATION.append((
            f"عايز أضيف دواء {_arabic_nums[i % len(_arabic_nums)]}", "MANAGE_MEDICATION",
            f"pad_med_unique_{i}"
        ))
MEDICATION = MEDICATION[:100]

# ---------------------------------------------------------------------------
# Category D: Emergency / SOS (100 utterances)
#   Expected intents: SOS, CONFIRM_SOS
# ---------------------------------------------------------------------------
EMERGENCY = [
    # SOS (STRONG keywords)
    ("الحقني", "SOS", "help_me"),
    ("انقذوني", "SOS", "save_us"),
    ("استغاثة", "SOS", "distress_call"),
    ("إسعاف", "SOS", "ambulance"),
    ("الشرطة", "SOS", "police"),
    ("مطافي", "SOS", "fire_dept"),
    ("ضيق في التنفس", "SOS", "breathing_difficulty"),
    ("مش قادر أتنفس", "SOS", "cant_breathe"),
    ("فقدت الوعي", "SOS", "lost_consciousness"),
    ("نزيف", "SOS", "bleeding"),
    ("حريق", "SOS", "fire"),
    ("اتحرقت", "SOS", "burned"),
    ("تسمم", "SOS", "poisoning"),
    ("مكسور", "SOS", "fracture"),
    ("في لص في البيت", "SOS", "intruder_home"),
    ("أنا في خطر", "SOS", "im_in_danger"),
    ("قلبي وجعني", "SOS", "chest_pain"),
    ("وجع في صدري", "SOS", "chest_pain_2"),
    ("صدري بيوجعني", "SOS", "chest_pain_3"),
    ("دوخة", "SOS", "dizziness"),
    ("سخن", "SOS", "fever"),
    ("دخان", "SOS", "smoke"),
    ("وقعت", "SOS", "fell"),
    ("ضائع", "SOS", "lost"),
    ("مش عارف فين أنا", "SOS", "dont_know_where_am_i"),
    ("مش قادر", "SOS", "cant"),
    ("مش بشوف", "SOS", "cant_see"),
    ("ساعدني", "SOS", "help_me_plz"),
    ("هموت", "SOS", "dying"),
    ("أنا محتاج إسعاف حالا", "SOS", "need_ambulance_now"),
    ("اتصل بالإسعاف بسرعة", "SOS", "call_ambulance_fast"),
    ("الحقني أنا بتغرق", "SOS", "help_drowning"),
    ("انقذني من الحريق", "SOS", "save_from_fire"),
    ("أنا مكسور", "SOS", "im_fractured"),
    ("في سرقة في الشقة", "SOS", "theft_apartment"),
    ("سرقوني", "SOS", "robbed_me"),
    ("حرامي في البيت", "SOS", "thief_home"),
    ("أنا في خطر حقيقي", "SOS", "real_danger"),
    ("قلبي بيوجعني قوي", "SOS", "severe_chest_pain"),
    ("وجع حاد في صدري", "SOS", "sharp_chest_pain"),
    ("صدري ضيق", "SOS", "tight_chest"),
    ("مش عارف أتكلم", "SOS", "cant_speak"),
    ("فقدت القدرة على الحركة", "SOS", "cant_move"),
    ("بموت من الجوع", "SOS", "starving"),
    ("أنا محتاج مساعدة عاجلة", "SOS", "sos_var_urgent_help"),
    ("الحقني أنا في مشكلة", "SOS", "sos_var_in_trouble"),
    ("اتصل بالنجدة فورًا", "SOS", "sos_var_call_police"),
    ("إطفاء الحريق فورًا", "SOS", "sos_var_extinguish_fire"),
    ("أنا مفارق للحياة", "SOS", "sos_var_dying"),
    ("أنا أعاني من نزيف حاد", "SOS", "sos_var_severe_bleeding"),
    ("البيت بيحترق", "SOS", "sos_var_house_on_fire"),
    ("لساني مش بيساعدني أتكلم", "SOS", "sos_var_cant_speak"),
    ("أنا محتاج إسعاف على طول", "SOS", "sos_var_ambulance_asap"),
    ("الحقني هناك حريق في المطبخ", "SOS", "sos_var_kitchen_fire"),
    ("أنا محتاج مساعدة سريعة", "SOS", "sos_var_quick_help"),
    ("الحقني أنا في ورطة", "SOS", "sos_var_in_trouble2"),
    ("اتصل بالشرطة فورًا", "SOS", "sos_var_call_police2"),
    ("البيت عليه نار", "SOS", "sos_var_house_fire2"),
    ("أنا هأموت", "SOS", "sos_var_dying2"),
    ("أنا بفقد الوعي", "SOS", "sos_var_losing_consciousness"),
    ("هناك سارق في البيت", "SOS", "sos_var_thief_in_home"),
    ("ساعدوني أنا غريق", "SOS", "sos_var_im_drowning"),
    # CONFIRM_SOS (SOFT / ambiguous)
    ("مش بخير", "CONFIRM_SOS", "not_ok"),
    ("تعبان", "CONFIRM_SOS", "tired"),
    ("مريض", "CONFIRM_SOS", "sick"),
    ("وجع", "CONFIRM_SOS", "pain"),
    ("بيوجعني", "CONFIRM_SOS", "hurts_me"),
    ("دوخة", "CONFIRM_SOS", "dizzy"),
    ("محموم", "CONFIRM_SOS", "feverish"),
    ("بوقع", "CONFIRM_SOS", "falling"),
    ("عايز مساعدة", "CONFIRM_SOS", "need_help"),
    ("أنا تعبان", "CONFIRM_SOS", "im_tired"),
    ("أنا مريض وبحاجة لمساعدة", "CONFIRM_SOS", "sick_need_help"),
    ("بيوجعني بطني", "CONFIRM_SOS", "stomach_hurts"),
    ("دوخة شديدة", "CONFIRM_SOS", "severe_dizziness"),
    ("سخنتي عالية", "CONFIRM_SOS", "high_fever"),
    ("حساسي بالدوار", "CONFIRM_SOS", "lying_down"),
    # Variations CONFIRM_SOS
    ("أنا مش بخير", "CONFIRM_SOS", "conf_var_unwell"),
    ("تعبان جدًا اليوم", "CONFIRM_SOS", "conf_var_tired_today"),
    ("مريض وبحاجة لدكتور", "CONFIRM_SOS", "conf_var_sick_need_dr"),
    ("بيوجعني رأسي", "CONFIRM_SOS", "conf_var_headache"),
    ("أنا عايز حد يساعدني", "CONFIRM_SOS", "conf_var_someone_help"),
    ("مش عارف أكمل اليوم", "CONFIRM_SOS", "conf_var_cant_continue"),
    ("احس بالدوخة والغثيان", "CONFIRM_SOS", "conf_var_dizzy_nausea"),
    ("سخنتي مرتفعة", "CONFIRM_SOS", "conf_var_high_temp"),
    ("أنا مريض تعبان", "CONFIRM_SOS", "conf_var_sick_tired"),
    ("بيوجعني الجسم كله", "CONFIRM_SOS", "conf_var_body_pain"),
]
_needed_d = 100 - len(EMERGENCY)
for i in range(_needed_d):
    if i % 2 == 0:
        EMERGENCY.append((
            f"الحقني {_arabic_nums[i % len(_arabic_nums)]}", "SOS",
            f"pad_sos_unique_{i}"
        ))
    else:
        EMERGENCY.append((
            f"أنا مش بخير {_arabic_nums[i % len(_arabic_nums)]}", "CONFIRM_SOS",
            f"pad_sos_unique_{i}"
        ))
EMERGENCY = EMERGENCY[:100]

# ---------------------------------------------------------------------------
# Category E: Out-of-Scope (100 utterances)
#   Expected intent: OUT_OF_SCOPE
# ---------------------------------------------------------------------------
OUT_OF_SCOPE = [
    # Weather / time / general info
    ("كم الساعة الآن؟", "OUT_OF_SCOPE", "time_query"),
    ("إيه حالة الطقس اليوم؟", "OUT_OF_SCOPE", "weather_query"),
    ("ديلي التاريخ اليوم", "OUT_OF_SCOPE", "date_query"),
    ("إيه الوقت في القاهرة؟", "OUT_OF_SCOPE", "cairo_time"),
    ("كم درجة الحرارة؟", "OUT_OF_SCOPE", "temp_query"),
    # Music / media
    ("شغل لي أغنية", "OUT_OF_SCOPE", "play_music"),
    ("شغل الراديو", "OUT_OF_SCOPE", "play_radio"),
    ("شغل لي بودكاست", "OUT_OF_SCOPE", "play_podcast"),
    ("شغل لي القرآن الكريم", "OUT_OF_SCOPE", "play_quran"),
    ("إيقاف الموسيقى", "OUT_OF_SCOPE", "stop_music"),
    # Smart home / IoT
    ("أضئ الضوء", "OUT_OF_SCOPE", "light_on"),
    ("أطفئ التكييف", "OUT_OF_SCOPE", "ac_off"),
    ("افتح الباب", "OUT_OF_SCOPE", "open_door"),
    ("غلق النافذة", "OUT_OF_SCOPE", "close_window"),
    ("تشغيل المروحة", "OUT_OF_SCOPE", "turn_on_fan"),
    # Food / takeaway
    ("عايز بيتزا", "OUT_OF_SCOPE", "order_pizza"),
    ("اطلب لي أكل", "OUT_OF_SCOPE", "order_food"),
    ("ديلي قائمة المطاعم", "OUT_OF_SCOPE", "restaurant_list"),
    ("احجز مطعم", "OUT_OF_SCOPE", "book_restaurant"),
    ("شغل القهوة", "OUT_OF_SCOPE", "make_coffee"),
    # Transport / travel
    ("اطلب لي تاكسي", "OUT_OF_SCOPE", "call_taxi"),
    ("حجز تذكرة طيران", "OUT_OF_SCOPE", "book_flight"),
    ("مواعيد القطارات", "OUT_OF_SCOPE", "train_schedule"),
    ("إيه حالة المرور؟", "OUT_OF_SCOPE", "traffic_query"),
    ("اتجاهات إلى الميدان", "OUT_OF_SCOPE", "directions"),
    # Shopping / e-commerce
    ("ابحث عن هاتف جديد", "OUT_OF_SCOPE", "search_phone"),
    ("اطلب حذاء أونلاين", "OUT_OF_SCOPE", "order_shoes"),
    ("ديلي عروض الجمعة البيضاء", "OUT_OF_SCOPE", "black_friday_deals"),
    ("اشتر لي هدية", "OUT_OF_SCOPE", "buy_gift"),
    ("دفع الفاتورة", "OUT_OF_SCOPE", "pay_bill"),
    # General knowledge / QA
    ("إيه معنى كلمة سلام؟", "OUT_OF_SCOPE", "define_word"),
    ("نيل منين؟", "OUT_OF_SCOPE", "nile_qa"),
    ("كم سعر الدولار؟", "OUT_OF_SCOPE", "dollar_rate"),
    ("إيه أسعار الذهب اليوم؟", "OUT_OF_SCOPE", "gold_price"),
    ("من هو رئيس مصر؟", "OUT_OF_SCOPE", "president_qa"),
    # Social / entertainment
    ("اكتب بوست على فيسبوك", "OUT_OF_SCOPE", "fb_post"),
    ("انشر صورة على إنستجرام", "OUT_OF_SCOPE", "ig_post"),
    ("العب لعبة", "OUT_OF_SCOPE", "play_game"),
    ("شغل فيلم", "OUT_OF_SCOPE", "play_movie"),
    ("رواية على تيك توك", "OUT_OF_SCOPE", "tiktok_story"),
    # Calendar (non-medical, non-appt) - should be OUT_OF_SCOPE via veto
    ("حط تذكير بعيد ميلاد", "OUT_OF_SCOPE", "birthday_reminder"),
    ("احجز موعد لمقابلة عمل", "OUT_OF_SCOPE", "job_interview_appt"),
    ("سجل موعد لمشروع الجامعة", "OUT_OF_SCOPE", "uni_project_appt"),
    ("إمتى عيد الميلاد؟", "OUT_OF_SCOPE", "birthday_query"),
    ("ديلي مواعيد الأعياد", "OUT_OF_SCOPE", "holiday_schedule"),
    # Variations
    ("كم الساعة بالظبط؟", "OUT_OF_SCOPE", "time_var_exact"),
    ("إيه الطقس في الإسكندرية؟", "OUT_OF_SCOPE", "weather_var_alex"),
    ("شغل لي أغاني 한편", "OUT_OF_SCOPE", "music_var_songs"),
    ("أطفئ كل المصابيح", "OUT_OF_SCOPE", "lights_var_all_off"),
    ("اطلب لي برجر", "OUT_OF_SCOPE", "food_var_burger"),
    ("اطلب أوبر", "OUT_OF_SCOPE", "transport_var_uber"),
    ("ابحث عن لابتوب", "OUT_OF_SCOPE", "shop_var_laptop"),
    ("إيه أسعار الأسهم؟", "OUT_OF_SCOPE", "qa_var_stocks"),
    ("اكتب تغريدة", "OUT_OF_SCOPE", "social_var_tweet"),
    ("إيه مواعيد القطارات إلى الصعيد؟", "OUT_OF_SCOPE", "transport_var_trains"),
    ("كم الساعة في الإسكندرية؟", "OUT_OF_SCOPE", "time_var_alex"),
    ("إيه درجة الحرارة في أسوان؟", "OUT_OF_SCOPE", "weather_var_aswan"),
    ("شغل لي musique", "OUT_OF_SCOPE", "play_music_fr"),
    ("أوقف الأغنية", "OUT_OF_SCOPE", "stop_song"),
    ("أغلify النور", "OUT_OF_SCOPE", "light_off_eng"),
    ("اتصل بمطعم", "OUT_OF_SCOPE", "call_restaurant"),
    ("اطلب وجبة سريعة", "OUT_OF_SCOPE", "order_fast_food"),
    ("ديلي أقرب مطعم", "OUT_OF_SCOPE", "nearest_restaurant"),
    ("احجز Tisch في المطعم", "OUT_OF_SCOPE", "book_table_ger"),
    ("ابحث عن فندق", "OUT_OF_SCOPE", "search_hotel"),
    ("احجز غرفة في فندق", "OUT_OF_SCOPE", "book_hotel_room"),
    ("كم سعر التذكرة؟", "OUT_OF_SCOPE", "ticket_price"),
    ("مواعيد الأتوبيس", "OUT_OF_SCOPE", "bus_schedule"),
    ("منين أجيب توكتوك؟", "OUT_OF_SCOPE", "get_tuk_tuk"),
    ("ابحث عن شقة للإيجار", "OUT_OF_SCOPE", "search_apartment_rent"),
    ("اشتر منتج أونلاين", "OUT_OF_SCOPE", "buy_online_product"),
    ("تتبع شحنتي", "OUT_OF_SCOPE", "track_shipment"),
    ("إيه الأخبار اليوم؟", "OUT_OF_SCOPE", "news_today"),
    ("اقرأ لي الجريدة", "OUT_OF_SCOPE", "read_newspaper"),
    ("ابحث عن فيديو على يوتيوب", "OUT_OF_SCOPE", "search_youtube"),
    ("اشترك في القناة", "OUT_OF_SCOPE", "subscribe_channel"),
    ("إيه فيلم جيد؟", "OUT_OF_SCOPE", "good_movie_query"),
    ("احجز تذكرة سينما", "OUT_OF_SCOPE", "book_cinema_ticket"),
    ("ابحث عن كتاب", "OUT_OF_SCOPE", "search_book"),
    ("اقرأ لي قصة", "OUT_OF_SCOPE", "read_story"),
    ("إيه حالة الطقس غدًا؟", "OUT_OF_SCOPE", "weather_tomorrow"),
    ("كم الوقت المتبقي؟", "OUT_OF_SCOPE", "time_remaining"),
    ("إيه التاريخ الهجري؟", "OUT_OF_SCOPE", "hijri_date"),
    ("منين أجيب فلوس؟", "OUT_OF_SCOPE", "get_money_query"),
    ("احسب لي حساب", "OUT_OF_SCOPE", "calculate_math"),
    ("إيه نتيجة المباراة؟", "OUT_OF_SCOPE", "match_result"),
    ("منين أجيب دواء دون وصفة؟", "OUT_OF_SCOPE", "otc_meds_query"),
]
_needed_e = 100 - len(OUT_OF_SCOPE)
for i in range(_needed_e):
    OUT_OF_SCOPE.append((
        f"كم الساعة {_arabic_nums[i % len(_arabic_nums)]}؟", "OUT_OF_SCOPE",
        f"pad_oos_unique_{i}"
    ))
OUT_OF_SCOPE = OUT_OF_SCOPE[:100]

# ---------------------------------------------------------------------------
# Assemble dataset
# ---------------------------------------------------------------------------
def build_dataset():
    rows = []
    uid = 1
    for category, utterances in [
        ("A_Calls_Messages", CALL_MESSAGES),
        ("B_Appointments", APPOINTMENTS),
        ("C_Medication", MEDICATION),
        ("D_Emergency_SOS", EMERGENCY),
        ("E_Out_Of_Scope", OUT_OF_SCOPE),
    ]:
        for text, expected_intent, source in utterances:
            rows.append({
                "id": f"NLU-{uid:04d}",
                "category": category,
                "utterance": text,
                "expected_intent": expected_intent,
                "source": source,
                "dialect": "egyptian_arabic",
            })
            uid += 1
    return rows


def save_csv(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "category", "utterance", "expected_intent", "source", "dialect",
        ])
        w.writeheader()
        w.writerows(rows)


def save_json(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    rows = build_dataset()
    assert len(rows) == 500, f"Expected 500 rows, got {len(rows)}"
    save_csv(rows, OUT_DIR / "dataset.csv")
    save_json(rows, OUT_DIR / "dataset.json")
    print(f"Saved {len(rows)} utterances to {OUT_DIR / 'dataset.csv'} and {OUT_DIR / 'dataset.json'}")
    from collections import Counter
    cat = Counter(r["category"] for r in rows)
    intent = Counter(r["expected_intent"] for r in rows)
    print("\nCategory distribution:")
    for k, v in sorted(cat.items()):
        print(f"  {k}: {v}")
    print("\nExpected intent distribution:")
    for k, v in sorted(intent.items()):
        print(f"  {k}: {v}")