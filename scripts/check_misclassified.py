import csv
import sys
sys.path.insert(0, '.')
from nlu_router import route

with open('../tests/nlu_evaluation/dataset.csv', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    samples = list(reader)

print("=== SOS vs CALL_CONTACT (ambulance) ===")
for s in samples:
    if 'إسعاف' in s['utterance'] or 'اسعاف' in s['utterance']:
        r = route(s['utterance'])
        print(f"{s['id']}: '{s['utterance']}' -> Expected: {s['expected_intent']}, Got: {r['intent']} [{r['source']}]")

print("\n=== SEND_MESSAGE misclassified as CALL_CONTACT ===")
for s in samples:
    if s['expected_intent'] == 'SEND_MESSAGE' and 'واتساب' not in s['utterance']:
        r = route(s['utterance'])
        if r['intent'] != 'SEND_MESSAGE':
            print(f"{s['id']}: '{s['utterance']}' -> Expected: {s['expected_intent']}, Got: {r['intent']} [{r['source']}]")

print("\n=== OUT_OF_SCOPE false positives ===")
for s in samples:
    if s['expected_intent'] != 'OUT_OF_SCOPE':
        r = route(s['utterance'])
        if r['intent'] == 'OUT_OF_SCOPE':
            print(f"{s['id']}: '{s['utterance']}' -> Expected: {s['expected_intent']}, Got: OUT_OF_SCOPE [{r['source']}: {r['detail']}]")

print("\n=== GET_MEDICATION_SCHEDULE misclassified as GET_MEDICATIONS ===")
for s in samples:
    if s['expected_intent'] == 'GET_MEDICATION_SCHEDULE':
        r = route(s['utterance'])
        if r['intent'] == 'GET_MEDICATIONS':
            print(f"{s['id']}: '{s['utterance']}' -> Expected: GET_MEDICATION_SCHEDULE, Got: GET_MEDICATIONS [{r['source']}: {r['detail']}]")

print("\n=== GET_MEDICATION_SCHEDULE misclassified as OUT_OF_SCOPE ===")
for s in samples:
    if s['expected_intent'] == 'GET_MEDICATION_SCHEDULE':
        r = route(s['utterance'])
        if r['intent'] == 'OUT_OF_SCOPE':
            print(f"{s['id']}: '{s['utterance']}' -> Expected: GET_MEDICATION_SCHEDULE, Got: OUT_OF_SCOPE [{r['source']}: {r['detail']}]")