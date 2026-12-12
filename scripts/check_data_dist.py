import pandas as pd
from pathlib import Path

ROOT = Path("raw/massive_ar/ar-SA")
for split in ["train", "validation", "test"]:
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    print(f"{split}: {len(df)} samples")
    print(f"  unique intents: {df['intent'].nunique()}")
    print(f"  intent distribution (top 10):")
    print(df['intent'].value_counts().head(10))
    print()