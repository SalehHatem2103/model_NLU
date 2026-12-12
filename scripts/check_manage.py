import csv
with open('../tests/nlu_evaluation/dataset.csv', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row['expected_intent'] == 'MANAGE_MEDICATION':
            print(f"{row['id']}: '{row['utterance']}'")