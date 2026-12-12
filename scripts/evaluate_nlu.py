#!/usr/bin/env python3
"""
Evaluation script for SANAD NLU router against the held-out dataset.
Tests all intent categories: Calls/Messages, Appointments, Medication, Emergency/SOS, Out of Scope.
"""

import sys
import csv
from pathlib import Path

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent))

from nlu_router import route

def load_dataset(csv_path):
    """Load the evaluation dataset."""
    samples = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:  # utf-8-sig handles BOM
        reader = csv.DictReader(f)
        for row in reader:
            samples.append({
                'id': row['﻿id'] if '﻿id' in row else row['id'],
                'category': row['category'],
                'utterance': row['utterance'],
                'expected_intent': row['expected_intent'],
                'source': row['source'],
                'dialect': row['dialect']
            })
    return samples

def evaluate(samples):
    """Run evaluation and compute metrics."""
    results = []

    for sample in samples:
        text = sample['utterance']
        expected = sample['expected_intent']

        try:
            result = route(text)
            predicted = result.get('intent', 'ERROR')
            source = result.get('source', 'unknown')
        except Exception as e:
            predicted = f'ERROR: {e}'
            source = 'error'

        correct = (predicted == expected)
        results.append({
            'id': sample['id'],
            'category': sample['category'],
            'utterance': text,
            'expected': expected,
            'predicted': predicted,
            'source': source,
            'correct': correct
        })

    return results

def compute_metrics(results):
    """Compute per-category and overall metrics."""
    from collections import defaultdict

    # Overall
    total = len(results)
    correct = sum(1 for r in results if r['correct'])

    # Per category
    cat_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    intent_stats = defaultdict(lambda: {'total': 0, 'correct': 0, 'predicted_as': defaultdict(int)})

    for r in results:
        cat = r['category']
        exp = r['expected']
        pred = r['predicted']

        cat_stats[cat]['total'] += 1
        if r['correct']:
            cat_stats[cat]['correct'] += 1

        intent_stats[exp]['total'] += 1
        intent_stats[exp]['predicted_as'][pred] += 1
        if r['correct']:
            intent_stats[exp]['correct'] += 1

    return {
        'overall': {'total': total, 'correct': correct, 'accuracy': correct/total if total else 0},
        'per_category': dict(cat_stats),
        'per_intent': dict(intent_stats)
    }

def print_report(metrics, results):
    """Print detailed evaluation report."""
    print("=" * 80)
    print("SANAD NLU EVALUATION REPORT")
    print("=" * 80)

    # Overall
    ov = metrics['overall']
    print(f"\nOVERALL: {ov['correct']}/{ov['total']} = {ov['accuracy']:.2%}")

    # Per category
    print("\nPER CATEGORY:")
    print("-" * 80)
    for cat in ['A_Calls_Messages', 'B_Appointments', 'C_Medication', 'D_Emergency_SOS', 'E_Out_Of_Scope']:
        if cat in metrics['per_category']:
            s = metrics['per_category'][cat]
            acc = s['correct'] / s['total'] if s['total'] else 0
            print(f"  {cat:25s} : {s['correct']:3d}/{s['total']:3d} = {acc:.2%}")

    # Per intent (medication focus)
    print("\nPER INTENT (Medication focus):")
    print("-" * 80)
    med_intents = ['CREATE_MEDICATION_REMINDER', 'GET_MEDICATION_SCHEDULE', 'GET_MEDICATIONS', 'UPDATE_MEDICATION_STATUS', 'MANAGE_MEDICATION']
    for intent in med_intents:
        if intent in metrics['per_intent']:
            s = metrics['per_intent'][intent]
            acc = s['correct'] / s['total'] if s['total'] else 0
            print(f"  {intent:30s} : {s['correct']:3d}/{s['total']:3d} = {acc:.2%}")
            if s['predicted_as']:
                print(f"    Predicted as: {dict(s['predicted_as'])}")

    # Appointment intents
    print("\nPER INTENT (Appointments):")
    print("-" * 80)
    appt_intents = ['GET_APPOINTMENTS', 'CREATE_APPOINTMENT', 'CANCEL_APPOINTMENT']
    for intent in appt_intents:
        if intent in metrics['per_intent']:
            s = metrics['per_intent'][intent]
            acc = s['correct'] / s['total'] if s['total'] else 0
            print(f"  {intent:30s} : {s['correct']:3d}/{s['total']:3d} = {acc:.2%}")

    # SOS/CONFIRM_SOS
    print("\nPER INTENT (Emergency):")
    print("-" * 80)
    sos_intents = ['SOS', 'CONFIRM_SOS']
    for intent in sos_intents:
        if intent in metrics['per_intent']:
            s = metrics['per_intent'][intent]
            acc = s['correct'] / s['total'] if s['total'] else 0
            print(f"  {intent:30s} : {s['correct']:3d}/{s['total']:3d} = {acc:.2%}")

    # Call/Message
    print("\nPER INTENT (Calls/Messages):")
    print("-" * 80)
    call_intents = ['CALL_CONTACT', 'SEND_MESSAGE']
    for intent in call_intents:
        if intent in metrics['per_intent']:
            s = metrics['per_intent'][intent]
            acc = s['correct'] / s['total'] if s['total'] else 0
            print(f"  {intent:30s} : {s['correct']:3d}/{s['total']:3d} = {acc:.2%}")

    # OUT_OF_SCOPE
    print("\nPER INTENT (Out of Scope):")
    print("-" * 80)
    if 'OUT_OF_SCOPE' in metrics['per_intent']:
        s = metrics['per_intent']['OUT_OF_SCOPE']
        acc = s['correct'] / s['total'] if s['total'] else 0
        print(f"  {'OUT_OF_SCOPE':30s} : {s['correct']:3d}/{s['total']:3d} = {acc:.2%}")
        # Show false positives (non-OOS predicted as OOS)
        fp = 0
        for r in results:
            if r['expected'] != 'OUT_OF_SCOPE' and r['predicted'] == 'OUT_OF_SCOPE':
                fp += 1
        print(f"  False positives (non-OOS -> OOS): {fp}")

    # Misclassified samples
    print("\nMISCLASSIFIED SAMPLES:")
    print("-" * 80)
    misclassified = [r for r in results if not r['correct']]
    for r in misclassified[:30]:  # Show first 30
        print(f"  [{r['id']}] '{r['utterance'][:50]}...'")
        print(f"    Expected: {r['expected']}, Predicted: {r['predicted']} ({r['source']})")
    if len(misclassified) > 30:
        print(f"  ... and {len(misclassified) - 30} more")

def save_predictions(results, output_path):
    """Save predictions to CSV for analysis."""
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'category', 'utterance', 'expected_intent', 'predicted_intent', 'source', 'correct'])
        for r in results:
            writer.writerow([r['id'], r['category'], r['utterance'], r['expected'], r['predicted'], r['source'], r['correct']])

def main():
    dataset_path = Path(__file__).parent.parent / 'tests' / 'nlu_evaluation' / 'dataset.csv'
    print(f"Loading dataset from {dataset_path}")

    samples = load_dataset(dataset_path)
    print(f"Loaded {len(samples)} samples")

    print("Running evaluation...")
    results = evaluate(samples)

    metrics = compute_metrics(results)
    print_report(metrics, results)

    # Save predictions
    output_path = Path(__file__).parent.parent / 'tests' / 'nlu_evaluation' / 'predictions_new.csv'
    save_predictions(results, output_path)
    print(f"\nPredictions saved to {output_path}")

    # Return exit code based on key metrics
    ov = metrics['overall']

    # Check critical metrics
    medication_acc = 0
    med_total = 0
    for intent in ['CREATE_MEDICATION_REMINDER', 'GET_MEDICATION_SCHEDULE', 'GET_MEDICATIONS', 'UPDATE_MEDICATION_STATUS']:
        if intent in metrics['per_intent']:
            s = metrics['per_intent'][intent]
            medication_acc += s['correct']
            med_total += s['total']

    oos_fp = sum(1 for r in results if r['expected'] != 'OUT_OF_SCOPE' and r['predicted'] == 'OUT_OF_SCOPE')
    oos_fp_rate = oos_fp / sum(1 for r in results if r['expected'] != 'OUT_OF_SCOPE')

    print("\n" + "=" * 80)
    print("KEY METRICS CHECK:")
    print("=" * 80)
    print(f"Overall Accuracy: {ov['accuracy']:.2%}")
    print(f"Medication Intents Accuracy: {medication_acc}/{med_total} = {medication_acc/med_total:.2%}" if med_total else "Medication Intents: N/A")
    print(f"OUT_OF_SCOPE False Positive Rate: {oos_fp}/{sum(1 for r in results if r['expected'] != 'OUT_OF_SCOPE')} = {oos_fp_rate:.2%}")

    # Targets from requirements
    print("\nTARGETS:")
    print(f"  Appointments (GET/CREATE/CANCEL) >= 99%: ", end="")
    appt_total = sum(metrics['per_intent'].get(i, {}).get('total', 0) for i in ['GET_APPOINTMENTS', 'CREATE_APPOINTMENT', 'CANCEL_APPOINTMENT'])
    appt_correct = sum(metrics['per_intent'].get(i, {}).get('correct', 0) for i in ['GET_APPOINTMENTS', 'CREATE_APPOINTMENT', 'CANCEL_APPOINTMENT'])
    appt_acc = appt_correct / appt_total if appt_total else 0
    print(f"{appt_acc:.2%} {'✓' if appt_acc >= 0.99 else '✗'}")

    print(f"  Medication Precision >= 90%: ", end="")
    # Precision = TP / (TP + FP) for each medication intent
    med_precision_ok = True
    for intent in ['CREATE_MEDICATION_REMINDER', 'GET_MEDICATION_SCHEDULE', 'GET_MEDICATIONS', 'UPDATE_MEDICATION_STATUS']:
        if intent in metrics['per_intent']:
            s = metrics['per_intent'][intent]
            tp = s['correct']
            pred_as_intent = sum(1 for r in results if r['predicted'] == intent)
            prec = tp / pred_as_intent if pred_as_intent else 0
            if prec < 0.90:
                med_precision_ok = False
            print(f"    {intent}: {prec:.2%}")
    print(f"  Overall: {'✓' if med_precision_ok else '✗'}")

    print(f"  Medication Recall >= 80%: ", end="")
    med_recall_ok = True
    for intent in ['CREATE_MEDICATION_REMINDER', 'GET_MEDICATION_SCHEDULE', 'GET_MEDICATIONS', 'UPDATE_MEDICATION_STATUS']:
        if intent in metrics['per_intent']:
            s = metrics['per_intent'][intent]
            rec = s['correct'] / s['total'] if s['total'] else 0
            if rec < 0.80:
                med_recall_ok = False
            print(f"    {intent}: {rec:.2%}")
    print(f"  Overall: {'✓' if med_recall_ok else '✗'}")

    print(f"  OUT_OF_SCOPE FP < 5%: {oos_fp_rate:.2%} {'✓' if oos_fp_rate < 0.05 else '✗'}")
    print(f"  SOS/CONFIRM_SOS: ", end="")
    sos_ok = True
    for intent in ['SOS', 'CONFIRM_SOS']:
        if intent in metrics['per_intent']:
            s = metrics['per_intent'][intent]
            rec = s['correct'] / s['total'] if s['total'] else 0
            if rec < 0.90:
                sos_ok = False
            print(f"    {intent}: {rec:.2%}")
    print(f"  Overall: {'✓' if sos_ok else '✗'}")

    return 0 if (appt_acc >= 0.99 and med_precision_ok and med_recall_ok and oos_fp_rate < 0.05 and sos_ok) else 1

if __name__ == '__main__':
    sys.exit(main())