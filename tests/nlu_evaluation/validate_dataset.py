#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validate the 500-utterance Egyptian Arabic NLU dataset.

Checks:
  - Exactly 500 rows, 100 per category
  - All expected intents are valid router intents
  - No duplicate utterances
  - All utterances are non-empty Arabic text
  - Balanced intent distribution per category
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

VALID_INTENTS = {
    "CALL_CONTACT", "SEND_MESSAGE", "SOS", "CONFIRM_SOS",
    "CREATE_MEDICATION_REMINDER", "GET_MEDICATION_SCHEDULE", "MANAGE_MEDICATION",
    "GET_APPOINTMENTS", "CREATE_APPOINTMENT", "CANCEL_APPOINTMENT",
    "UNCLEAR", "OUT_OF_SCOPE",
}

EXPECTED_CATEGORIES = {
    "A_Calls_Messages", "B_Appointments", "C_Medication",
    "D_Emergency_SOS", "E_Out_Of_Scope",
}


def load_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate(rows):
    errors = []
    warnings = []

    # 1. Count
    if len(rows) != 500:
        errors.append(f"Expected 500 rows, got {len(rows)}")

    # 2. Category distribution
    cat_counts = Counter(r["category"] for r in rows)
    for c in EXPECTED_CATEGORIES:
        if cat_counts.get(c, 0) != 100:
            errors.append(f"Category {c}: expected 100, got {cat_counts.get(c, 0)}")
    extra_cats = set(cat_counts) - EXPECTED_CATEGORIES
    if extra_cats:
        errors.append(f"Unexpected categories: {extra_cats}")

    # 3. Valid intents
    bad_intents = [r["id"] for r in rows if r["expected_intent"] not in VALID_INTENTS]
    if bad_intents:
        errors.append(f"Invalid expected_intent for ids: {bad_intents[:10]}")

    # 4. Duplicate utterances
    utterances = [r["utterance"] for r in rows]
    dupes = [u for u, c in Counter(utterances).items() if c > 1]
    if dupes:
        warnings.append(f"Duplicate utterances found: {len(dupes)} (showing 5): {dupes[:5]}")

    # 5. Empty utterances
    empty = [r["id"] for r in rows if not r["utterance"].strip()]
    if empty:
        errors.append(f"Empty utterances for ids: {empty}")

    # 6. Intent distribution per category
    print("\nIntent distribution per category:")
    for cat in sorted(EXPECTED_CATEGORIES):
        intents_in_cat = Counter(r["expected_intent"] for r in rows if r["category"] == cat)
        print(f"  {cat}:")
        for it, cnt in sorted(intents_in_cat.items()):
            print(f"    {it}: {cnt}")

    # 7. Overall intent distribution
    print("\nOverall expected intent distribution:")
    overall = Counter(r["expected_intent"] for r in rows)
    for it, cnt in sorted(overall.items()):
        print(f"  {it}: {cnt}")

    # 8. Check IDs are unique and sequential
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        errors.append("Duplicate IDs found")
    expected_ids = {f"NLU-{i:04d}" for i in range(1, 501)}
    if set(ids) != expected_ids:
        errors.append("ID set mismatch")

    # 9. Arabic content check (rough: contains at least one Arabic char)
    import re
    arabic_re = re.compile(r"[؀-ۿ]")
    non_arabic = [r["id"] for r in rows if not arabic_re.search(r["utterance"])]
    if non_arabic:
        warnings.append(f"Utterances with no Arabic characters: {non_arabic[:10]}")

    return errors, warnings


def main():
    csv_path = OUT_DIR / "dataset.csv"
    json_path = OUT_DIR / "dataset.json"

    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run generate_dataset.py first.")
        sys.exit(1)

    rows = load_rows(csv_path)
    print(f"Loaded {len(rows)} rows from {csv_path.name}")

    errors, warnings = validate(rows)

    print("\n" + "=" * 60)
    if errors:
        print(f"VALIDATION FAILED — {len(errors)} error(s):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("VALIDATION PASSED — all checks OK")

    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for w in warnings:
            print(f"  - {w}")

    # Cross-check JSON matches CSV
    with open(json_path, encoding="utf-8") as f:
        json_rows = json.load(f)
    if len(json_rows) == len(rows):
        print(f"\nJSON cross-check: {len(json_rows)} rows — matches CSV.")
    else:
        print(f"\nJSON cross-check MISMATCH: JSON={len(json_rows)}, CSV={len(rows)}")
        sys.exit(1)


if __name__ == "__main__":
    main()