import pandas as pd
from nlu_router import route

df = pd.read_csv('tests/nlu_evaluation/dataset.csv')

results = []
for _, row in df.iterrows():
    text = row['utterance']
    expected = row['expected_intent']
    r = route(text)
    predicted = r['intent']
    correct = predicted == expected
    if not correct and expected in ['SOS', 'CONFIRM_SOS']:
        results.append({
            'id': row['id'],
            'expected': expected,
            'predicted': predicted,
            'source': r['source'],
            'detail': r['detail'],
            'text': text
        })

for r in results:
    print(f"  {r['id']}: expected={r['expected']} predicted={r['predicted']} [{r['source']}:{r['detail']}] text='{r['text']}'")