from nlu_router import route

tests = [
    # Appointment fixes
    'حجز موعد عند طبيب الأسنان الصبح',
    'حجز لي ميعاد عند الدكتور غدًا',
    # Non-medical booking fixes
    'احجز مطعم',
    'احجز تذكرة سينما',
    'احجز غرفة في فندق',
    'اتصل بمطعم',
    'اكتب بوست على فيسبوك',
    'انشر صورة على إنستجرام',
    'اكتب تغريدة',
    'مواعيد الأتوبيس',
    'اقرأ لي الجريدة',
    # Medication fixes
    'حدث بيانات الدواء',
    'أوقف تذكير الدواء',
    # Emergency (should still work)
    'اتصل بالإسعاف',
    'مش قادر',
    'أنا هأموت',
    'ضيق في التنفس',
    # Still expected to fail (police/fire/theft - medical only app)
    'الشرطة',
    'مطافي',
    'في لح في البيت',
]

for t in tests:
    r = route(t)
    print(t, '->', r['intent'], '[', r['source'], ']')
