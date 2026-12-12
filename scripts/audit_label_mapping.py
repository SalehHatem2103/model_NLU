#!/usr/bin/env python3
"""
MASSIVE-to-SANAD Label Mapping Audit.
Classifies all 60 MASSIVE labels as Direct / Approximate / Unsupported for SANAD intents.
Reviews actual utterance examples for every proposed mapping.
"""
import pandas as pd
import pyarrow.parquet as pq
import json
from pathlib import Path
from collections import Counter

ROOT = Path("raw/massive_ar/ar-SA")
OUTPUT_DIR = Path("experiments/label_mapping")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load label names
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]

# Load data (use original for mapping audit)
data = {}
for split in ["train", "validation", "test"]:
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    data[split] = df

all_data = pd.concat([data["train"], data["validation"], data["test"]], ignore_index=True)

# Current MASSIVE_MAP from nlu_router.py
MASSIVE_MAP = {
    "calendar_query": "GET_APPOINTMENTS",
    "calendar_set": "CREATE_APPOINTMENT",
    "calendar_remove": "CANCEL_APPOINTMENT"
}

# SANAD intents (from route_command.py)
SANAD_INTENTS = [
    "GET_APPOINTMENTS",
    "CREATE_APPOINTMENT",
    "CANCEL_APPOINTMENT",
    "OUT_OF_SCOPE",
    "UNCLEAR"
]

# Calendar keywords for detecting related labels
calendar_keywords = ["calendar", "schedule", "appointment", "meeting", "event", "reminder", "date", "time"]

# ============================================================
# CLASSIFY EACH MASSIVE LABEL
# ============================================================
mapping_rows = []

for intent_idx, massive_label in enumerate(NAMES):
    # Get example utterances for this label
    subset = all_data[all_data["intent"] == intent_idx]
    examples = subset["utt"].head(5).tolist()

    # Check if directly mapped
    if massive_label in MASSIVE_MAP:
        sanad_intent = MASSIVE_MAP[massive_label]
        mapping_type = "Approximate"  # Initially Approximate per requirements
        justification = f"Currently mapped to {sanad_intent} in MASSIVE_MAP. Semantic compatibility with SANAD doctor appointments must be verified from examples."
    else:
        # Check for calendar-related keywords
        is_calendar_related = any(kw in massive_label.lower() for kw in calendar_keywords)

        if is_calendar_related:
            mapping_type = "Approximate"
            sanad_intent = "POTENTIAL_CALENDAR"
            justification = f"Label name suggests calendar/scheduling relevance ('{massive_label}'). Requires example review to determine if maps to SANAD calendar intents."
        else:
            mapping_type = "Unsupported"
            sanad_intent = "OUT_OF_SCOPE"
            justification = f"Label '{massive_label}' not related to calendar/appointment domain. Would map to OUT_OF_SCOPE in SANAD."

    mapping_rows.append({
        "MASSIVE_label": massive_label,
        "MASSIVE_index": int(intent_idx),
        "SANAD_intent": sanad_intent,
        "Mapping_Type": mapping_type,
        "Justification": justification,
        "Example_Utterances": " | ".join(examples),
        "Train_Count": int((data["train"]["intent"] == intent_idx).sum()),
        "Val_Count": int((data["validation"]["intent"] == intent_idx).sum()),
        "Test_Count": int((data["test"]["intent"] == intent_idx).sum())
    })

# ============================================================
# DETAILED REVIEW OF CALENDAR INTENTS
# ============================================================
print("=== CALENDAR INTENT EXAMPLES ===")
cal_labels = ["calendar_query", "calendar_set", "calendar_remove"]
for label in cal_labels:
    idx = NAMES.index(label)
    subset = all_data[all_data["intent"] == idx]
    print(f"\n{label} (idx={idx}) -> {MASSIVE_MAP[label]}")
    print(f"  Train: {len(subset[subset.index.isin(data['train'].index)])}, Val: {len(subset[subset.index.isin(data['validation'].index)])}, Test: {len(subset[subset.index.isin(data['test'].index)])}")
    for ex in subset["utt"].head(10):
        print(f"    '{ex}'")

# ============================================================
# CHECK OTHER POTENTIALLY RELATED LABELS
# ============================================================
print("\n=== OTHER POTENTIALLY CALENDAR-RELATED LABELS ===")
for intent_idx, massive_label in enumerate(NAMES):
    if massive_label not in MASSIVE_MAP and any(kw in massive_label.lower() for kw in calendar_keywords):
        subset = all_data[all_data["intent"] == intent_idx]
        print(f"\n{massive_label} (idx={intent_idx})")
        print(f"  Count: {len(subset)}")
        for ex in subset["utt"].head(5):
            print(f"    '{ex}'")

# ============================================================
# SAVE MAPPING TABLE
# ============================================================
mapping_df = pd.DataFrame(mapping_rows)
mapping_df.to_csv(OUTPUT_DIR / "mapping_table.csv", index=False, encoding="utf-8")
print(f"\nSaved mapping_table.csv to {OUTPUT_DIR}")

# ============================================================
# SAVE JUSTIFICATION DOCUMENT
# ============================================================
with open(OUTPUT_DIR / "justification.md", "w", encoding="utf-8") as f:
    f.write("# MASSIVE-to-SANAD Label Mapping Justification\n\n")
    f.write(f"**Generated:** 2026-12-08\n\n")
    f.write("## Mapping Rules\n\n")
    f.write("- **Direct**: MASSIVE label directly equivalent to SANAD intent (none initially)\n")
    f.write("- **Approximate**: MASSIVE label semantically related but not identical; requires verification\n")
    f.write("- **Unsupported**: MASSIVE label outside SANAD domain; maps to OUT_OF_SCOPE\n\n")

    f.write("## Current MASSIVE_MAP\n\n")
    for massive, sanad in MASSIVE_MAP.items():
        f.write(f"- `{massive}` -> `{sanad}` (Approximate - requires verification)\n")
    f.write("\n")

    f.write("## Full Mapping Table (60 labels)\n\n")
    f.write("| MASSIVE Label | SANAD Intent | Type | Justification | Train | Val | Test |\n")
    f.write("|---------------|--------------|------|---------------|-------|-----|------|\n")
    for row in mapping_rows:
        just = row["Justification"].replace("|", "\\|")
        f.write(f"| {row['MASSIVE_label']} | {row['SANAD_intent']} | {row['Mapping_Type']} | {just} | {row['Train_Count']} | {row['Val_Count']} | {row['Test_Count']} |\n")

    f.write("\n## Calendar Intent Analysis\n\n")
    f.write("### calendar_query -> GET_APPOINTMENTS (Approximate)\n")
    f.write("- MASSIVE: General calendar queries (events, reminders, meetings)\n")
    f.write("- SANAD: Doctor appointment queries only\n")
    f.write("- **Gap**: MASSIVE includes non-medical calendar events\n")
    f.write("- **Examples**:\n")
    subset = all_data[all_data["intent"] == NAMES.index("calendar_query")]
    for ex in subset["utt"].head(10):
        f.write(f"  - '{ex}'\n")

    f.write("\n### calendar_set -> CREATE_APPOINTMENT (Approximate)\n")
    f.write("- MASSIVE: Setting any calendar event/reminder\n")
    f.write("- SANAD: Creating doctor appointments only\n")
    f.write("- **Gap**: MASSIVE includes non-medical events\n")
    f.write("- **Examples**:\n")
    subset = all_data[all_data["intent"] == NAMES.index("calendar_set")]
    for ex in subset["utt"].head(10):
        f.write(f"  - '{ex}'\n")

    f.write("\n### calendar_remove -> CANCEL_APPOINTMENT (Approximate)\n")
    f.write("- MASSIVE: Removing any calendar event\n")
    f.write("- SANAD: Cancelling doctor appointments only\n")
    f.write("- **Gap**: MASSIVE includes non-medical events\n")
    f.write("- **Examples**:\n")
    subset = all_data[all_data["intent"] == NAMES.index("calendar_remove")]
    for ex in subset["utt"].head(10):
        f.write(f"  - '{ex}'\n")

    f.write("\n## Other Calendar-Related Labels\n\n")
    for intent_idx, massive_label in enumerate(NAMES):
        if massive_label not in MASSIVE_MAP and any(kw in massive_label.lower() for kw in calendar_keywords):
            subset = all_data[all_data["intent"] == intent_idx]
            f.write(f"\n### {massive_label} (Unsupported -> OUT_OF_SCOPE)\n")
            f.write(f"- Count: {len(subset)}\n")
            f.write(f"- Examples:\n")
            for ex in subset["utt"].head(5):
                f.write(f"  - '{ex}'\n")
            f.write(f"- Rationale: Not directly equivalent to doctor appointment operations\n")

    f.write("\n## Experiment Design\n\n")
    f.write("### Experiment A (Primary): 60-label MASSIVE Classification\n")
    f.write("- Preserve original 60-label space\n")
    f.write("- Compatible with existing NLU interface\n")
    f.write("- Model outputs MASSIVE labels; router maps via MASSIVE_MAP\n\n")

    f.write("### Experiment B (Separate): SANAD-Mapped Intent Classification\n")
    f.write("- Collapse labels to SANAD intents: GET_APPOINTMENTS, CREATE_APPOINTMENT, CANCEL_APPOINTMENT, OUT_OF_SCOPE, UNCLEAR\n")
    f.write("- Unsupported MASSIVE labels -> OUT_OF_SCOPE\n")
    f.write("- Requires defining UNCLEAR handling\n")
    f.write("- NOT implemented without explicit approval\n\n")

    f.write("## Recommendations\n\n")
    f.write("1. Keep calendar_query, calendar_set, calendar_remove as **Approximate** mappings\n")
    f.write("2. Do NOT map recommendation_events or other labels to doctor appointments\n")
    f.write("3. Do NOT force unsupported intents into SANAD classes\n")
    f.write("4. Primary experiment: 60-label MASSIVE classification (Experiment A)\n")
    f.write("5. Router interface unchanged unless label audit justifies change with evidence\n")

print("Done!")