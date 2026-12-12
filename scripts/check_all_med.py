import pandas as pd
df = pd.read_csv('tests/nlu_evaluation/dataset.csv')
# Show all medication samples
med = df[df['category'] == 'C_Medication']
for _, row in med.iterrows():
    print(f"{row['id']}: [{row['expected_intent']}] {row['utterance']}")