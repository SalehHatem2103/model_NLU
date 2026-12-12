import pandas as pd
df = pd.read_csv('tests/nlu_evaluation/dataset.csv')
# Show MANAGE_MEDICATION samples
med = df[df['expected_intent'] == 'MANAGE_MEDICATION']
for _, row in med.iterrows():
    print(f"{row['id']}: {row['utterance']}")