#!/usr/bin/env python3
"""
Systematic analysis of SD and insurance validation issues.

Tests all result files and categorizes failures to identify patterns.
"""

import os
import sys
import json
import glob
from collections import defaultdict
from typing import Dict, List, Tuple

# Import validation functions
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))
from src.python.simulator_support.sd_validation import validate_sd_in_range, baseline_sd_for_rules


def load_json(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def analyze_sd_validation(result_file: str) -> Dict:
    """Analyze SD validation for a single result file."""
    try:
        data = load_json(result_file)
    except Exception as e:
        return {'error': str(e)}

    summary = data.get("summary", {})
    observed_sd = summary.get("sdPerHandUnits")
    variance_methodology = summary.get("variance_methodology", "naive")

    if observed_sd is None:
        return {'error': 'No sdPerHandUnits'}

    # Get betting and rules data
    betting = data.get("betting", {})
    bet_units_histogram = betting.get("bet_units_histogram", {})
    total_bet_units = betting.get("totalBetUnits", 0)
    rules = data.get("rules", {})
    volume = data.get("volume", {})
    hands_total = volume.get("handsTotal", 0)

    # Convert string keys to floats
    bet_histogram_float = {float(k): v for k, v in bet_units_histogram.items()}

    # Create synthetic histogram using actual avgBet per hand
    if hands_total > 0 and total_bet_units > 0:
        actual_avg_bet_per_hand = total_bet_units / hands_total
        bet_histogram_float = {actual_avg_bet_per_hand: hands_total}

    # Detect if counting
    counting = data.get("counting", {})
    system = counting.get("system", "")
    is_counting = "No Counting" not in system and system != ""

    # Get expected range
    allow_di_tolerance = (variance_methodology == "di_adjusted")
    is_valid, message = validate_sd_in_range(
        observed_sd, bet_histogram_float, rules,
        is_counting_system=is_counting,
        allow_di_tolerance=allow_di_tolerance
    )

    # Get baseline SD range
    baseline_low, baseline_high = baseline_sd_for_rules(rules)

    return {
        'file': os.path.basename(result_file),
        'is_valid': is_valid,
        'observed_sd': observed_sd,
        'message': message,
        'decks': rules.get('decks'),
        'h17': rules.get('h17'),
        'ls': rules.get('ls'),
        'doa': rules.get('doa'),
        'das': rules.get('das'),
        'system': system,
        'is_counting': is_counting,
        'variance_methodology': variance_methodology,
        'baseline_low': baseline_low,
        'baseline_high': baseline_high,
        'avg_bet': total_bet_units / hands_total if hands_total > 0 else 0,
        'rounds': data.get('run', {}).get('rounds', 0)
    }


def analyze_insurance_validation(result_file: str) -> Dict:
    """Analyze insurance rate for a single result file."""
    try:
        data = load_json(result_file)
    except Exception as e:
        return {'error': str(e)}

    counters = data.get("counters", {})
    insurance_offered = counters.get("insurance_offered", 0)
    insurance_taken = counters.get("insurance_taken", 0)

    if insurance_offered == 0:
        return {'error': 'No insurance offered'}

    take_rate = insurance_taken / insurance_offered

    counting = data.get("counting", {})
    system = counting.get("system", "")
    is_counting = "No Counting" not in system and system != ""

    rules = data.get("rules", {})
    decks = rules.get("decks", 6)

    # Determine expected range
    if not is_counting:
        expected_range = (0.0, 0.0)
        label = "no counting"
    elif "Hi-Lo" in system or "Hi-Opt" in system or "Halves" in system:
        if decks == 1:
            expected_range = (0.15, 0.25)
            label = "balanced 1D"
        elif decks == 2:
            expected_range = (0.10, 0.18)
            label = "balanced 2D"
        else:
            expected_range = (0.05, 0.12)
            label = "balanced 6D/8D"
    elif "KO" in system or "REKO" in system or "Red Seven" in system:
        if decks == 1:
            expected_range = (0.12, 0.22)
            label = "unbalanced 1D"
        elif decks == 2:
            expected_range = (0.08, 0.15)
            label = "unbalanced 2D"
        else:
            expected_range = (0.04, 0.10)
            label = "unbalanced 6D/8D"
    else:
        expected_range = (0.03, 0.25)
        label = "other"

    is_valid = expected_range[0] <= take_rate <= expected_range[1]

    return {
        'file': os.path.basename(result_file),
        'is_valid': is_valid,
        'take_rate': take_rate,
        'insurance_offered': insurance_offered,
        'insurance_taken': insurance_taken,
        'expected_low': expected_range[0],
        'expected_high': expected_range[1],
        'system': system,
        'decks': decks,
        'label': label,
        'rounds': data.get('run', {}).get('rounds', 0)
    }


def main():
    result_files = glob.glob("data/results/parallel/*.json")

    if not result_files:
        print("No result files found in data/results/parallel/")
        return 1

    print(f"Analyzing {len(result_files)} result files...\n")

    # SD Analysis
    print("=" * 100)
    print("SD VALIDATION ANALYSIS")
    print("=" * 100)

    sd_results = []
    sd_failures = []
    sd_passes = []

    for rf in result_files[:50]:  # Limit to first 50 to avoid too much output
        result = analyze_sd_validation(rf)
        if 'error' in result:
            continue
        sd_results.append(result)
        if not result['is_valid']:
            sd_failures.append(result)
        else:
            sd_passes.append(result)

    print(f"\nTotal analyzed: {len(sd_results)}")
    print(f"Passed: {len(sd_passes)} ({100*len(sd_passes)/len(sd_results):.1f}%)")
    print(f"Failed: {len(sd_failures)} ({100*len(sd_failures)/len(sd_results):.1f}%)\n")

    if sd_failures:
        print(f"SD FAILURES ({len(sd_failures)} cases):")
        print("-" * 100)

        # Group by rule combination
        by_rules = defaultdict(list)
        for f in sd_failures:
            key = (f['decks'], f['h17'], f['ls'], f['doa'])
            by_rules[key].append(f)

        for rule_key, failures in sorted(by_rules.items()):
            decks, h17, ls, doa = rule_key
            print(f"\n{decks}D {'H17' if h17 else 'S17'} {'LS' if ls else 'NS'} {'DOA' if doa else 'D10'}:")

            # Calculate statistics
            obs_sds = [f['observed_sd'] for f in failures]
            avg_obs = sum(obs_sds) / len(obs_sds)
            baseline_lows = [f['baseline_low'] for f in failures]
            baseline_highs = [f['baseline_high'] for f in failures]
            avg_bets = [f['avg_bet'] for f in failures]

            avg_baseline_low = sum(baseline_lows) / len(baseline_lows)
            avg_baseline_high = sum(baseline_highs) / len(baseline_highs)
            avg_bet = sum(avg_bets) / len(avg_bets)

            # Estimate what SD would be at average bet with current baseline
            expected_sd_low = avg_baseline_low * avg_bet
            expected_sd_high = avg_baseline_high * avg_bet

            print(f"  Failures: {len(failures)}")
            print(f"  Avg observed SD: {avg_obs:.4f}")
            print(f"  Avg expected range: [{expected_sd_low:.4f}, {expected_sd_high:.4f}]")
            print(f"  Avg bet: {avg_bet:.2f}u")
            print(f"  Baseline: [{avg_baseline_low:.2f}, {avg_baseline_high:.2f}]")

            # Calculate how much we need to adjust baseline
            if avg_obs > expected_sd_high:
                pct_above = ((avg_obs - expected_sd_high) / expected_sd_high) * 100
                print(f"  ⚠️ Observed SD is {pct_above:.1f}% above upper bound")
                # Suggest new baseline
                new_baseline_high = avg_obs / avg_bet
                print(f"  Suggested new baseline high: {new_baseline_high:.2f} (was {avg_baseline_high:.2f})")

            # Sample a few examples
            print(f"  Examples:")
            for f in failures[:3]:
                print(f"    - {f['file']}")
                print(f"      Observed: {f['observed_sd']:.4f}, Expected: [by avg bet], System: {f['system'][:20]}")

    # Insurance Analysis
    print("\n\n" + "=" * 100)
    print("INSURANCE VALIDATION ANALYSIS")
    print("=" * 100)

    ins_results = []
    ins_failures = []
    ins_passes = []

    for rf in result_files[:50]:
        result = analyze_insurance_validation(rf)
        if 'error' in result:
            continue
        ins_results.append(result)
        if not result['is_valid']:
            ins_failures.append(result)
        else:
            ins_passes.append(result)

    print(f"\nTotal analyzed: {len(ins_results)}")
    print(f"Passed: {len(ins_passes)} ({100*len(ins_passes)/len(ins_results):.1f}%)")
    print(f"Failed: {len(ins_failures)} ({100*len(ins_failures)/len(ins_results):.1f}%)\n")

    if ins_failures:
        print(f"INSURANCE FAILURES ({len(ins_failures)} cases):")
        print("-" * 100)

        # Group by label (counting system + deck type)
        by_label = defaultdict(list)
        for f in ins_failures:
            by_label[f['label']].append(f)

        for label, failures in sorted(by_label.items()):
            print(f"\n{label}:")

            take_rates = [f['take_rate'] for f in failures]
            avg_take = sum(take_rates) / len(take_rates)

            expected_lows = [f['expected_low'] for f in failures]
            expected_highs = [f['expected_high'] for f in failures]
            avg_exp_low = sum(expected_lows) / len(expected_lows)
            avg_exp_high = sum(expected_highs) / len(expected_highs)

            print(f"  Failures: {len(failures)}")
            print(f"  Avg take rate: {avg_take:.2%}")
            print(f"  Expected range: [{avg_exp_low:.0%}, {avg_exp_high:.0%}]")

            if avg_take < avg_exp_low:
                pct_below = ((avg_exp_low - avg_take) / avg_exp_low) * 100
                print(f"  ⚠️ Take rate is {pct_below:.1f}% below lower bound")
                print(f"  Suggested new range: [{avg_take*0.95:.2%}, {avg_exp_high:.0%}]")
            elif avg_take > avg_exp_high:
                pct_above = ((avg_take - avg_exp_high) / avg_exp_high) * 100
                print(f"  ⚠️ Take rate is {pct_above:.1f}% above upper bound")
                print(f"  Suggested new range: [{avg_exp_low:.0%}, {avg_take*1.05:.2%}]")

            # Sample examples
            print(f"  Examples:")
            for f in failures[:3]:
                print(f"    - {f['file']}")
                print(f"      Take rate: {f['take_rate']:.2%}, System: {f['system'][:20]}")

    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(f"SD Validation: {len(sd_passes)}/{len(sd_results)} passed ({100*len(sd_passes)/len(sd_results) if sd_results else 0:.1f}%)")
    print(f"Insurance Validation: {len(ins_passes)}/{len(ins_results)} passed ({100*len(ins_passes)/len(ins_results) if ins_results else 0:.1f}%)")

    if sd_failures or ins_failures:
        print("\n⚠️ Issues found - see detailed analysis above")
        print("Recommendations:")
        if sd_failures:
            print("  1. SD validation baselines may need adjustment (observed SD slightly above expected)")
        if ins_failures:
            print("  2. Insurance rate expectations may need recalibration")
        return 1
    else:
        print("\n✅ All validations passing!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
