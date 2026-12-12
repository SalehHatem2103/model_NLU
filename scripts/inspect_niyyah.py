#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inspect the NIYYAH dataset from Hugging Face.
"""

from datasets import load_dataset
import json
import pandas as pd
from collections import Counter

print("Loading NIYYAH dataset...")
ds = load_dataset("niyyah/niyyah")

print("\n=== Dataset Structure ===")
print(f"Dataset type: {type(ds)}")
print(f"Splits: {list(ds.keys())}")

for split_name, split_data in ds.items():
    print(f"\n--- Split: {split_name} ---")
    print(f"  Number of samples: {len(split_data)}")
    print(f"  Features: {split_data.features}")
    print(f"  Column names: {split_data.column_names}")

    # Show first few samples
    print(f"  First 3 samples:")
    for i in range(min(3, len(split_data))):
        sample = split_data[i]
        print(f"    Sample {i}: {sample}")

# Check label distribution - NIYYAH uses Arabic column names
label_col = 'النية'  # intent
text_col = 'نص_الجملة'  # sentence text

print("\n=== Label Distribution ===")
all_labels = set()
for split_name, split_data in ds.items():
    print(f"\n--- Split: {split_name} ---")
    print(f"  Label column: {label_col}")
    print(f"  Text column: {text_col}")

    labels = split_data[label_col]
    dist = Counter(labels)
    all_labels.update(dist.keys())
    print(f"  Unique labels: {len(dist)}")
    print(f"  Distribution:")
    for label, count in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"    {label}: {count}")

print(f"\n=== All Unique Labels Across Splits ({len(all_labels)}) ===")
for label in sorted(all_labels):
    print(f"  - {label}")

# Save inspection results
output_dir = "E:/code/python/sanad_ai/tests/niyyah_evaluation"
import os
os.makedirs(output_dir, exist_ok=True)

with open(f"{output_dir}/dataset_inspection.md", "w", encoding="utf-8") as f:
    f.write("# NIYYAH Dataset Inspection\n\n")
    f.write(f"## Dataset Info\n")
    f.write(f"- Splits: {list(ds.keys())}\n")
    for split_name, split_data in ds.items():
        f.write(f"- {split_name}: {len(split_data)} samples\n")
        f.write(f"  - Features: {split_data.features}\n")
        f.write(f"  - Columns: {split_data.column_names}\n")

    f.write(f"\n## Label Distribution\n")
    f.write(f"- Label column: {label_col}\n")
    f.write(f"- Text column: {text_col}\n")
    f.write(f"- Total unique labels: {len(all_labels)}\n\n")

    for split_name, split_data in ds.items():
        f.write(f"\n### Split: {split_name}\n")
        labels = split_data[label_col]
        dist = Counter(labels)
        f.write(f"- Unique labels: {len(dist)}\n")
        f.write(f"- Distribution:\n")
        for label, count in sorted(dist.items(), key=lambda x: -x[1]):
            f.write(f"  - {label}: {count}\n")

    f.write(f"\n## All Unique Labels\n")
    for label in sorted(all_labels):
        f.write(f"- {label}\n")

print(f"\nInspection saved to {output_dir}/dataset_inspection.md")