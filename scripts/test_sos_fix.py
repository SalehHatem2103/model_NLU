from nlu_router import route
tests = [
    'دايخ اتصل بل دكتور',
    'دايخ',
    'دوخة',
    'محموم',
    'بوقع',
    'سخن',
    'الحقني',
    'إسعاف',
    'مش بخير',
    'تعبان',
]
for t in tests:
    r = route(t)
    print(f"{t} -> {r['intent']} [{r['source']}: {r['detail']}]")