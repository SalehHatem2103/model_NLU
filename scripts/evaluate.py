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
        'correct': correct
    })

results_df = pd.DataFrame(results)

# Overall accuracy
print(f"Overall accuracy: {results_df['correct'].mean():.4f} ({results_df['correct'].sum()}/{len(results_df)})")
print()

# Per-intent metrics
for intent in sorted(results_df['expected'].unique()):
    subset = results_df[results_df['expected'] == intent]
    tp = ((results_df['predicted'] == intent) & (results_df['expected'] == intent)).sum()
    fp = ((results_df['predicted'] == intent) & (results_df['expected'] != intent)).sum()
    fn = ((results_df['predicted'] != intent) & (results_df['expected'] == intent)).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    acc = (subset['correct'].mean())
    print(f"{intent}: acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} (n={len(subset)})")

print()

# Per-category metrics
for cat in sorted(results_df['category'].unique()):
    subset = results_df[results_df['category'] == cat]
    acc = subset['correct'].mean()
    print(f"{cat}: acc={acc:.4f} (n={len(subset)})")

# Confusion matrix for medication intents
print("\n=== Medication Intent Confusion ===")
med_intents = ['CREATE_MEDICATION_REMINDER', 'GET_MEDICATION_SCHEDULE', 'GET_MEDICATIONS', 'UPDATE_MEDICATION_STATUS', 'MANAGE_MEDICATION']
med_results = results_df[results_df['expected'].isin(med_intents) | results_df['predicted'].isin(med_intents)]
print(med_results.groupby(['expected', 'predicted']).size().unstack(fill_value=0))