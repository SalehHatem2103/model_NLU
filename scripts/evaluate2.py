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
    results.append({
        'id': row['id'],
        'category': row['category'],
        'expected': expected,
        'predicted': predicted,
        'source': r['source'],
        'detail': r['detail'],
        'correct': correct,
        'text': text
    })

results_df = pd.DataFrame(results)

# Show MANAGE_MEDICATION predictions
print("=== MANAGE_MEDICATION samples (expected) ===")
manage = results_df[results_df['expected'] == 'MANAGE_MEDICATION']
for _, r in manage.iterrows():
    print(f"  {r['id']}: predicted={r['predicted']} [{r['source']}:{r['detail']}] text='{r['text']}'")

print("\n=== GET_MEDICATION_SCHEDULE errors ===")
sched = results_df[(results_df['expected'] == 'GET_MEDICATION_SCHEDULE') & (~results_df['correct'])]
for _, r in sched.iterrows():
    print(f"  {r['id']}: predicted={r['predicted']} [{r['source']}:{r['detail']}] text='{r['text']}'")

print("\n=== CONFIRM_SOS errors ===")
sos = results_df[(results_df['expected'] == 'CONFIRM_SOS') & (~results_df['correct'])]
for _, r in sos.iterrows():
    print(f"  {r['id']}: predicted={r['predicted']} [{r['source']}:{r['detail']}] text='{r['text']}'")

print("\n=== SOS errors ===")
sos = results_df[(results_df['expected'] == 'SOS') & (~results_df['correct'])]
for _, r in sos.iterrows():
    print(f"  {r['id']}: predicted={r['predicted']} [{r['source']}:{r['detail']}] text='{r['text']}'")

print("\n=== SEND_MESSAGE errors ===")
sm = results_df[(results_df['expected'] == 'SEND_MESSAGE') & (~results_df['correct'])]
for _, r in sm.iterrows():
    print(f"  {r['id']}: predicted={r['predicted']} [{r['source']}:{r['detail']}] text='{r['text']}'")

print("\n=== CALL_CONTACT errors ===")
cc = results_df[(results_df['expected'] == 'CALL_CONTACT') & (~results_df['correct'])]
for _, r in cc.iterrows():
    print(f"  {r['id']}: predicted={r['predicted']} [{r['source']}:{r['detail']}] text='{r['text']}'")

print("\n=== OUT_OF_SCOPE false positives ===")
oos = results_df[(results_df['expected'] == 'OUT_OF_SCOPE') & (~results_df['correct'])]
for _, r in oos.iterrows():
    print(f"  {r['id']}: predicted={r['predicted']} [{r['source']}:{r['detail']}] text='{r['text']}'")

# Full confusion matrix
print("\n=== Full Confusion Matrix ===")
all_intents = sorted(set(results_df['expected'].unique()) | set(results_df['predicted'].unique()))
cm = pd.crosstab(results_df['expected'], results_df['predicted'], margins=True)
print(cm.to_string())