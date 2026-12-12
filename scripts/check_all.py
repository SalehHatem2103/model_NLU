import pandas as pd
df = pd.read_csv('tests/nlu_evaluation/dataset.csv')
for _, row in df.iterrows():
    print(f"{row['id']}: [{row['expected_intent']}] {row['utterance']}")