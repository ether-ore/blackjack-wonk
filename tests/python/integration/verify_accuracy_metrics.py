#!/usr/bin/env python3
"""Validate accuracy telemetry invariants for lite simulator output."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Import SD validation utilities
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))
from src.python.simulator_support.sd_validation import validate_sd_in_range, baseline_sd_for_rules

EV_BASELINES: Dict[str, Dict[str, float]] | None = None


ACTIONS: tuple[str, ...] = ("hit", "stand", "double", "split", "surrender")


# Win/Loss/Push rate expectations by rule set
# Key: (decks, h17, das, ls)
# Value: (win_min, win_max, loss_min, loss_max, push_min, push_max)
#
# Base expectations calibrated from simulator empirical results:
# - 6D S17 DAS no-LS: Win 43.42%, Loss 47.99%, Push 8.59%
# - 6D S17 DAS LS:    Win 42.49%, Loss 49.19%, Push 8.32%
#
# Literature ranges (basic strategy):
# - Win:  42-44%
# - Loss: 47-50%
# - Push: 8-10%
#
# Rule effects:
# - H17 vs S17: H17 reduces win rate ~0.2%, increases loss rate ~0.2%
# - DAS: Increases win rate ~0.1-0.2%
# - LS: Increases loss rate (surrenders count as losses) ~1-1.5%
# - More decks: Slightly increases house edge (~0.1% per deck level)
#
BASELINE_WLP_LOOKUP: Dict[Tuple[int, bool, bool, bool], Tuple[float, float, float, float, float, float]] = {
    (1, False, False, False): (0.428, 0.445, 0.470, 0.490, 0.079, 0.088),  # 1D S17 NDAS NS DOA+D10
    (1, False, False, True): (0.418, 0.436, 0.482, 0.502, 0.077, 0.085),  # 1D S17 NDAS LS DOA+D10
    (1, False, True, False): (0.428, 0.445, 0.470, 0.490, 0.079, 0.088),  # 1D S17 DAS NS DOA+D10
    (1, False, True, True): (0.418, 0.436, 0.482, 0.502, 0.077, 0.085),  # 1D S17 DAS LS DOA+D10
    (1, True, False, False): (0.427, 0.445, 0.471, 0.491, 0.079, 0.087),  # 1D H17 NDAS NS DOA+D10
    (1, True, False, True): (0.416, 0.433, 0.486, 0.506, 0.076, 0.084),  # 1D H17 NDAS LS DOA+D10
    (1, True, True, False): (0.427, 0.445, 0.471, 0.491, 0.079, 0.087),  # 1D H17 DAS NS DOA+D10
    (1, True, True, True): (0.416, 0.433, 0.486, 0.506, 0.076, 0.084),  # 1D H17 DAS LS DOA+D10
    (2, False, False, False): (0.426, 0.444, 0.470, 0.489, 0.081, 0.089),  # 2D S17 NDAS NS DOA+D10
    (2, False, False, True): (0.417, 0.435, 0.482, 0.502, 0.078, 0.086),  # 2D S17 NDAS LS DOA+D10
    (2, False, True, False): (0.426, 0.444, 0.470, 0.490, 0.081, 0.089),  # 2D S17 DAS NS DOA+D10
    (2, False, True, True): (0.417, 0.435, 0.482, 0.502, 0.078, 0.086),  # 2D S17 DAS LS DOA+D10
    (2, True, False, False): (0.426, 0.443, 0.471, 0.491, 0.080, 0.089),  # 2D H17 NDAS NS DOA+D10
    (2, True, False, True): (0.415, 0.432, 0.485, 0.505, 0.077, 0.085),  # 2D H17 NDAS LS DOA+D10
    (2, True, True, False): (0.426, 0.443, 0.471, 0.491, 0.080, 0.089),  # 2D H17 DAS NS DOA+D10
    (2, True, True, True): (0.415, 0.432, 0.485, 0.506, 0.077, 0.085),  # 2D H17 DAS LS DOA+D10
    (6, False, False, False): (0.426, 0.443, 0.470, 0.489, 0.082, 0.090),  # 6D S17 NDAS NS DOA+D10
    (6, False, False, True): (0.417, 0.434, 0.482, 0.502, 0.079, 0.087),  # 6D S17 NDAS LS DOA+D10
    (6, False, True, False): (0.426, 0.443, 0.470, 0.490, 0.082, 0.090),  # 6D S17 DAS NS DOA+D10
    (6, False, True, True): (0.416, 0.434, 0.482, 0.502, 0.079, 0.087),  # 6D S17 DAS LS DOA+D10
    (6, True, False, False): (0.425, 0.442, 0.471, 0.491, 0.081, 0.090),  # 6D H17 NDAS NS DOA+D10
    (6, True, False, True): (0.414, 0.432, 0.485, 0.505, 0.078, 0.086),  # 6D H17 NDAS LS DOA+D10
    (6, True, True, False): (0.425, 0.442, 0.471, 0.491, 0.081, 0.090),  # 6D H17 DAS NS DOA+D10
    (6, True, True, True): (0.414, 0.432, 0.485, 0.505, 0.078, 0.086),  # 6D H17 DAS LS DOA+D10
    (8, False, False, False): (0.426, 0.443, 0.470, 0.489, 0.082, 0.090),  # 8D S17 NDAS NS DOA+D10
    (8, False, False, True): (0.417, 0.434, 0.481, 0.501, 0.079, 0.087),  # 8D S17 NDAS LS DOA+D10
    (8, False, True, False): (0.425, 0.443, 0.470, 0.489, 0.082, 0.090),  # 8D S17 DAS NS DOA+D10
    (8, False, True, True): (0.417, 0.434, 0.481, 0.502, 0.079, 0.087),  # 8D S17 DAS LS DOA+D10
    (8, True, False, False): (0.425, 0.442, 0.471, 0.491, 0.081, 0.090),  # 8D H17 NDAS NS DOA+D10
    (8, True, False, True): (0.415, 0.432, 0.485, 0.505, 0.078, 0.086),  # 8D H17 NDAS LS DOA+D10
    (8, True, True, False): (0.425, 0.442, 0.471, 0.491, 0.081, 0.090),  # 8D H17 DAS NS DOA+D10
    (8, True, True, True): (0.414, 0.432, 0.485, 0.505, 0.078, 0.086),  # 8D H17 DAS LS DOA+D10
}

# Default fallback ranges (very conservative)
DEFAULT_WLP_RANGES = (0.410, 0.445, 0.470, 0.500, 0.075, 0.100)


def get_expected_wlp_ranges(rules: Dict) -> Tuple[float, float, float, float, float, float]:
    """
    Get expected win/loss/push rate ranges based on game rules.

    Args:
        rules: Dictionary containing game rules:
            - decks (int): Number of decks (1, 2, 6, 8)
            - h17 (bool): Hit soft 17
            - das (bool): Double after split
            - ls (bool): Late surrender allowed

    Returns:
        Tuple of (win_min, win_max, loss_min, loss_max, push_min, push_max)

    Notes:
        - Falls back to 6D ranges if deck count not found
        - Falls back to DEFAULT_WLP_RANGES if no match found
    """
    decks = int(rules.get("decks", 6))
    h17 = bool(rules.get("h17", False))
    das = bool(rules.get("das", True))
    ls = bool(rules.get("ls", False))

    key = (decks, h17, das, ls)

    # Try exact match
    if key in BASELINE_WLP_LOOKUP:
        return BASELINE_WLP_LOOKUP[key]

    # Fallback: try 6D with same h17/das/ls
    fallback_key = (6, h17, das, ls)
    if fallback_key in BASELINE_WLP_LOOKUP:
        return BASELINE_WLP_LOOKUP[fallback_key]

    # Final fallback
    return DEFAULT_WLP_RANGES


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def get_ev_baseline(manifest_id: str) -> Dict[str, float] | None:
    global EV_BASELINES
    if not manifest_id:
        return None
    if EV_BASELINES is None:
        baseline_path = os.path.join(os.path.dirname(__file__), "../../../data/validation/ev_baselines.v1.json")
        try:
            data = load_json(baseline_path)
            entries = data.get("entries", [])
            EV_BASELINES = {e["manifest_id"]: e for e in entries if "manifest_id" in e}
        except Exception:
            EV_BASELINES = {}
    return EV_BASELINES.get(manifest_id)


def float_env(name: str, fallback: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return fallback
    try:
        return float(raw)
    except ValueError:
        return fallback


def int_env(name: str, fallback: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return fallback
    try:
        return int(raw)
    except ValueError:
        return fallback


def is_conditioned_round_sample(data: Dict) -> bool:
    """Return True when result frequencies reflect a conditioned subset of rounds."""
    betting = data.get("betting", {})
    wonging = betting.get("wonging", {}) if isinstance(betting, dict) else {}
    rounds_sat_out = wonging.get("rounds_sat_out")
    total_rounds = wonging.get("total_rounds")
    rounds_played = wonging.get("rounds_played")
    if isinstance(rounds_sat_out, (int, float)) and rounds_sat_out > 0:
        return True
    if isinstance(total_rounds, (int, float)) and isinstance(rounds_played, (int, float)) and total_rounds > rounds_played:
        return True

    forced_state = data.get("forced_state", {})
    if not isinstance(forced_state, dict):
        return False
    return bool(
        forced_state.get("accepted_hands")
        or forced_state.get("accepted_rounds")
        or forced_state.get("count_name")
        or forced_state.get("count_min") is not None
        or forced_state.get("count_max") is not None
    )


def ev_monotonicity_mode(data: Dict) -> str:
    """Resolve the monotonicity policy for the current counting system."""
    counting = data.get("counting", {})
    validation = counting.get("validation", {}) if isinstance(counting, dict) else {}
    ev_validation = validation.get("ev_monotonicity", {}) if isinstance(validation, dict) else {}
    mode = ev_validation.get("mode")
    if mode in {"strict", "depth_stratified"}:
        return mode

    # Back-compat for stored results generated before counting.validation was surfaced.
    system = str((counting or {}).get("system", ""))
    if "Ace-Ten Front" in system or "Ace/Ten Front" in system:
        return "depth_stratified"
    return "strict"


def ev_monotonicity_note(data: Dict) -> str | None:
    counting = data.get("counting", {})
    validation = counting.get("validation", {}) if isinstance(counting, dict) else {}
    ev_validation = validation.get("ev_monotonicity", {}) if isinstance(validation, dict) else {}
    note = ev_validation.get("note")
    return str(note) if note else None


def append_context_warnings(data: Dict, warnings: List[str]) -> None:
    if is_conditioned_round_sample(data):
        warnings.append(
            "W20: unconditional dealer-upcard, blackjack-rate, and pair-frequency checks skipped for conditioned round sample"
        )
    if ev_monotonicity_mode(data) == "depth_stratified":
        note = ev_monotonicity_note(data)
        suffix = f" ({note})" if note else ""
        warnings.append(
            "W21: aggregate EV monotonicity check skipped for depth-stratified counting variable"
            f"{suffix}"
        )


def is_progression_strategy(data: Dict) -> bool:
    """
    Detect if this is a progression betting strategy.

    Progression strategies (Labouchere, Martingale, Plus 50%, etc.) are mathematically
    proven losing strategies. They're included for educational purposes to demonstrate
    why negative progressions don't work.

    We skip EV and SD validation for these since we KNOW they will have poor performance -
    that's their nature, not a simulation bug.
    """
    # Check betting policy mode (set by simulator based on BVM kind)
    betting = data.get("betting", {})
    policy = betting.get("policy", {})
    mode = policy.get("mode", "")

    return mode == "progression"


def validate_sd(data: Dict, errors: List[str]) -> None:
    """Validate standard deviation using dynamic range calculation based on betting pattern and rules.

    The simulator now exposes:
    - `summary.sdPerHandUnits` as the observed per-hand SD alias
    - `summary.risk_primary` as the canonical risk contract
    - `summary.observed` / `summary.naive` as the measured variance blocks

    Note: Progression strategies are skipped because their complex bet sequences don't match
    any simple scaling assumptions.
    """
    # Skip SD validation for progression strategies
    # Their bet patterns (increase after loss, etc.) violate simple scaling assumptions
    if is_progression_strategy(data):
        return

    summary = data.get("summary", {})
    if "sdPerHandUnits" not in summary:
        errors.append("A3: summary.sdPerHandUnits missing")
        return

    observed_sd = summary["sdPerHandUnits"]
    variance_methodology = summary.get("variance_methodology", "observed_hand")
    observed = summary.get("observed", {}) if isinstance(summary.get("observed"), dict) else {}
    risk_primary = summary.get("risk_primary", {}) if isinstance(summary.get("risk_primary"), dict) else {}

    # Extract betting data and rules
    betting = data.get("betting", {})
    bet_units_histogram = betting.get("bet_units_histogram", {})
    rules = data.get("rules", {})

    if not bet_units_histogram:
        # Fallback to old static validation if betting histogram missing
        if not (1.10 <= observed_sd <= 1.18):
            errors.append(f"A3: sdPerHandUnits {observed_sd:.6f} outside expected range [1.10, 1.18] (no betting histogram available)")
        return

    # The bet histogram counts initial bets per round, but SD is calculated per hand.
    # For counting systems with splits/doubles, totalBetUnits includes all bets (initial + split + double).
    # We need to use the actual avgBet per hand for validation.
    total_bet_units = betting.get("totalBetUnits", 0)
    volume = data.get("volume", {})
    hands_total = volume.get("handsTotal", 0)

    # Convert string keys to floats (supports fractional bets like CLB's 1.6 units)
    bet_histogram_float = {float(k): v for k, v in bet_units_histogram.items()}

    # IMPORTANT: Always use the actual bet_units_histogram for SD validation
    #
    # The bet_units_histogram contains INITIAL bet sizes per round (before splits/doubles)
    # totalBetUnits includes split/double units, which inflates avgBet by ~8-10%
    #
    # For SD validation, we need E[initial_bet] from the histogram, NOT totalBetUnits/handsTotal
    #
    # Previous approach created a synthetic histogram at (totalBetUnits/handsTotal), which:
    # - Inflated expected SD for flat betting by ~10%
    # - Inflated expected SD for counting systems by ~8-10%
    # - Caused systematic validation failures
    #
    # The actual bet_units_histogram is correct for all betting patterns:
    # - Flat: single entry (e.g., {1: 1000000000})
    # - Spread: multiple entries (e.g., {1: 40%, 2: 26%, 4: 18%, ...})
    # - The sd_per_hand() function correctly calculates E[bet] and RMS from this histogram

    # Detect if this is a counting system. This still matters for legacy
    # chapter10 validation, but the observed per-hand alias should always be
    # checked against plain RMS scaling because it measures realized per-hand
    # volatility rather than the legacy DI-adjusted model.
    counting = data.get("counting", {})
    system = counting.get("system", "")
    is_counting = "No Counting" not in system and system != ""

    # Legacy diagnostic path only: independently validate raw chapter10 accumulators if present.
    if variance_methodology == "chapter10":
        if "chapter10" not in summary:
            errors.append("A3: variance_methodology is 'chapter10' but summary.chapter10 missing")
            return

        ch10_data = summary["chapter10"]
        simulator_sd = ch10_data.get("sd", 0)

        # INDEPENDENT VALIDATION: Recalculate SD from raw accumulators
        # This validates that TypeScript and Python implementations produce the same result
        if all(k in ch10_data for k in ["sum_b", "sum_w", "sum_b2", "sum_w2", "sum_bw", "count"]):
            count = ch10_data["count"]
            if count > 0:
                # Recalculate expectations from raw sums (independent of simulator)
                sum_b = ch10_data["sum_b"]
                sum_w = ch10_data["sum_w"]
                sum_b2 = ch10_data["sum_b2"]
                sum_w2 = ch10_data["sum_w2"]
                sum_bw = ch10_data["sum_bw"]

                E_b = sum_b / count
                E_w = sum_w / count
                E_b2 = sum_b2 / count
                E_w2 = sum_w2 / count
                E_bw = sum_bw / count

                # Calculate variances and covariance
                Var_b = E_b2 - (E_b * E_b)
                Var_w = E_w2 - (E_w * E_w)  # σ₀²
                Cov_bw = E_bw - (E_b * E_w)

                # BJW variance decomposition: Var(P) = E[b²]×σ₀² + Var(b)×μ² + 2×Cov(b,w)×E[b]×μ
                mu = E_w  # EV per unit bet
                sigma0_squared = Var_w

                validator_variance = E_b2 * sigma0_squared + Var_b * mu * mu + 2 * Cov_bw * E_b * mu
                validator_sd = (validator_variance ** 0.5) if validator_variance >= 0 else 0

                # Compare validator's calculation to simulator's calculation
                # Allow small numerical precision difference (< 0.001)
                sd_diff = abs(validator_sd - simulator_sd)
                if sd_diff > 0.001:
                    errors.append(
                        f"A3: summary.chapter10 SD mismatch - validator calculated {validator_sd:.6f} "
                        f"but simulator reported {simulator_sd:.6f} (diff: {sd_diff:.6f}). "
                        f"This indicates implementation error in TypeScript or Python formula."
                    )

                # Verify sdPerHandUnits matches summary.chapter10 SD
                if abs(observed_sd - simulator_sd) > 0.001:
                    errors.append(
                        f"A3: sdPerHandUnits ({observed_sd:.6f}) should equal chapter10.sd ({simulator_sd:.6f}) "
                        f"for variance_methodology='chapter10' (diff: {abs(observed_sd - simulator_sd):.6f})"
                    )
            else:
                errors.append("A3: chapter10.count is 0, cannot validate summary.chapter10 SD")
        else:
            # Raw accumulators missing - this is a critical error
            missing = [k for k in ["sum_b", "sum_w", "sum_b2", "sum_w2", "sum_bw", "count"] if k not in ch10_data]
            errors.append(
                f"A3: summary.chapter10 raw accumulators missing: {', '.join(missing)}. "
                f"Cannot perform independent validation of BJW variance decomposition."
            )
    else:
        if variance_methodology == "observed_round":
            if not observed:
                errors.append("A3: variance_methodology is 'observed_round' but summary.observed missing")
            if not risk_primary:
                errors.append("A3: variance_methodology is 'observed_round' but summary.risk_primary missing")
            observed_round_sd = observed.get("sd_per_round")
            risk_primary_sd = risk_primary.get("sd")
            if isinstance(observed_round_sd, (int, float)) and isinstance(risk_primary_sd, (int, float)):
                if abs(float(observed_round_sd) - float(risk_primary_sd)) > 0.001:
                    errors.append(
                        f"A3: risk_primary.sd ({float(risk_primary_sd):.6f}) should equal observed.sd_per_round "
                        f"({float(observed_round_sd):.6f}) for variance_methodology='observed_round'"
                    )
        elif variance_methodology == "observed_hand":
            if not risk_primary:
                errors.append("A3: variance_methodology is 'observed_hand' but summary.risk_primary missing")
            risk_primary_sd = risk_primary.get("sd")
            if isinstance(risk_primary_sd, (int, float)) and abs(float(risk_primary_sd) - float(observed_sd)) > 0.001:
                errors.append(
                    f"A3: risk_primary.sd ({float(risk_primary_sd):.6f}) should equal sdPerHandUnits "
                    f"({float(observed_sd):.6f}) for variance_methodology='observed_hand'"
                )

        # Validate the observed per-hand alias directly using measured per-hand
        # volatility expectations, not the legacy DI-adjusted counting model.
        is_valid, message = validate_sd_in_range(
            observed_sd,
            bet_histogram_float,
            rules,
            is_counting_system=False,
        )

        if not is_valid:
            errors.append(f"A3: {message}")


def validate_dealer_upcards(data: Dict, errors: List[str]) -> None:
    if is_conditioned_round_sample(data):
        return
    hist = data.get("dealer_upcard_histogram")
    if not isinstance(hist, dict):
        errors.append("A4: dealer_upcard_histogram missing or not an object")
        return
    total = sum(hist.values())
    if total <= 0:
        errors.append("A4: dealer_upcard_histogram has zero total")
        return
    ace_share = hist.get("A", 0) / total
    ten_share = hist.get("T", 0) / total
    if not (0.075 <= ace_share <= 0.079):
        errors.append(f"A4: Ace share {ace_share:.4%} outside 7.5%-7.9% range")
    if not (0.303 <= ten_share <= 0.313):
        errors.append(f"A4: Ten share {ten_share:.4%} outside 30.3%-31.3% range")


def validate_dealer_upcard_distribution_full(data: Dict, warnings: List[str]) -> None:
    """
    Validate all dealer upcard ranks are within expected ranges.

    Validates that all non-ten ranks (2-9, A) are ~7.69% and ten-value cards
    are ~30.77% of dealer upcards. Uses tighter bounds than validate_dealer_upcards().

    Note: This is a supplementary check to validate_dealer_upcards() (A4).
    A4 checks Ace/Ten with loose bounds for errors; this checks all ranks with
    tighter bounds for warnings.
    """
    if is_conditioned_round_sample(data):
        return
    dealer_hist = data.get("dealer_upcard_histogram", {})
    if not dealer_hist:
        return

    total = sum(dealer_hist.values())
    if total == 0:
        return

    # Expected frequencies
    expected_non_ten = 4 / 52  # 7.692%
    expected_ten = 16 / 52  # 30.769%

    # Check non-ten ranks (allow ±5% deviation)
    for rank in ["2", "3", "4", "5", "6", "7", "8", "9", "A"]:
        observed = dealer_hist.get(rank, 0) / total
        lower = expected_non_ten * 0.95  # 7.31%
        upper = expected_non_ten * 1.05  # 8.08%

        if not (lower <= observed <= upper):
            warnings.append(
                f"W8: dealer {rank} frequency {observed:.4%} outside "
                f"expected range [{lower:.4%}, {upper:.4%}]"
            )

    # Check ten-value cards (tighter bounds: ±2%)
    observed_ten = dealer_hist.get("T", 0) / total
    lower_ten = expected_ten * 0.98  # 30.15%
    upper_ten = expected_ten * 1.02  # 31.38%

    if not (lower_ten <= observed_ten <= upper_ten):
        warnings.append(
            f"W8: dealer T frequency {observed_ten:.4%} outside "
            f"expected range [{lower_ten:.4%}, {upper_ten:.4%}]"
        )


def validate_histograms(data: Dict, errors: List[str]) -> None:
    meta = data.get("count_histogram_meta")
    hist = data.get("count_histogram")
    if not meta or not hist:
        errors.append("A5: count_histogram or metadata missing")
        return
    dimensions = meta.get("dimensions") or []
    binning = meta.get("binning") or {}
    rounds_total = data.get("round_level", {}).get("rounds_total")
    if rounds_total is None:
        rounds_total = data.get("run", {}).get("rounds")
    for dim in dimensions:
        if dim not in hist:
            errors.append(f"A5: histogram missing dimension {dim}")
            continue
        bins = hist[dim]
        total = sum(bins.values())
        if rounds_total is not None and total != rounds_total:
            errors.append(f"A5: histogram total for {dim} {total} != rounds_total {rounds_total}")
        if dim not in binning:
            errors.append(f"A5: binning metadata missing for dimension {dim}")


def validate_monotonicity(data: Dict, errors: List[str]) -> None:
    """
    Validate EV monotonicity using evByBucket data.

    Uses evByBucket instead of ev_monotonicity because:
    - evByBucket uses the actual betting bins (via calculateBucket with Math.trunc)
    - ev_monotonicity uses histogram bins (via recordHistogramValue with Math.round)
    - Different rounding methods can assign the same round to different bins
    - Monotonicity should be validated against actual betting decisions
    """
    if ev_monotonicity_mode(data) != "strict":
        return
    ev_buckets = data.get("evByBucket")
    if not ev_buckets:
        errors.append("A6: evByBucket missing")
        return

    # Get epsilon and thresholds from ev_monotonicity if available, otherwise use defaults
    # Default epsilon increased to 0.01 to account for statistical variance in smaller bins
    mono = data.get("ev_monotonicity", {})
    epsilon = float_env("EPSILON", 0.01)
    min_rounds = int_env("MIN_ROUNDS_PER_BIN", mono.get("min_rounds_per_bin", 50000))
    region_min_bin = int_env("REGION_MIN_BIN", mono.get("region_min_bin", 2))

    # Sort buckets by bin number
    sorted_buckets = sorted(ev_buckets, key=lambda b: b['bucket'])

    prev_ev: float | None = None
    prev_bin: int | None = None
    for bucket_data in sorted_buckets:
        bin_val = bucket_data['bucket']
        if bin_val < region_min_bin:
            continue
        rounds = bucket_data['rounds']
        if rounds < min_rounds:
            continue
        ev = bucket_data['evPerHandUnits']

        if prev_ev is not None and ev + epsilon < prev_ev:
            errors.append(
                f"A6: monotonicity violation at bin {bin_val} (ev {ev:.6f})"
                f" < previous bin {prev_bin} ev {prev_ev:.6f} - epsilon"
            )
            return
        if prev_ev is None or ev > prev_ev:
            prev_ev = ev
            prev_bin = bin_val
    # ok if no errors appended


def validate_monotonicity_statistical(data: Dict, warnings: List[str]) -> None:
    """
    Validate EV monotonicity using statistical significance testing.

    Enhancement over validate_monotonicity() which uses a fixed epsilon.
    This version accounts for sample size variance - small bins have higher
    uncertainty in EV estimates.

    Uses z-test to detect statistically significant decreases in EV between
    consecutive count bins. Expects EV to increase (or stay flat) as count increases.

    Theory:
    - Each bin's EV estimate has standard error SE = SD / sqrt(n)
    - For comparing two bins: SE_diff = sqrt(SE₁² + SE₂²)
    - z-score = (EV₂ - EV₁) / SE_diff
    - z < -1.96 indicates significant decrease (p < 0.05)

    Note: Uses SD ≈ 1.15 units/hand as baseline (may vary by game rules).
    Uses evByBucket data (actual betting bins) instead of ev_monotonicity (histogram bins).
    """
    if ev_monotonicity_mode(data) != "strict":
        return
    ev_buckets = data.get("evByBucket")
    if not ev_buckets:
        return

    # Use baseline SD from game rules if available
    rules = data.get("rules", {})
    try:
        sd_low, sd_high = baseline_sd_for_rules(rules)
        sd = (sd_low + sd_high) / 2  # Use midpoint of baseline range
    except Exception:
        sd = 1.15  # Fallback to typical 6D S17 value

    min_rounds = int_env("MIN_ROUNDS_PER_BIN_STAT", 10000)  # Lower threshold since using statistics
    region_min_bin = int_env("REGION_MIN_BIN", 2)

    # Sort buckets by bin number
    sorted_buckets = sorted(ev_buckets, key=lambda b: b['bucket'])

    prev_bin = None
    prev_ev = None
    prev_rounds = None

    for bucket_data in sorted_buckets:
        bin_val = bucket_data['bucket']
        if bin_val < region_min_bin:
            continue

        rounds = bucket_data['rounds']
        if rounds < min_rounds:
            continue

        ev = bucket_data['evPerHandUnits']

        if prev_bin is not None and prev_rounds is not None:
            # Calculate standard error for difference between bins
            se_prev = sd / (prev_rounds ** 0.5)
            se_curr = sd / (rounds ** 0.5)
            se_diff = (se_prev**2 + se_curr**2) ** 0.5

            # Calculate z-score for EV difference
            # Positive z-score = EV increased (good)
            # Negative z-score = EV decreased (potentially bad)
            z_score = (ev - prev_ev) / se_diff if se_diff > 0 else 0

            # Test for statistically significant decrease (z < -1.96 at p=0.05)
            if z_score < -1.96:
                warnings.append(
                    f"W9: statistically significant monotonicity violation at bin {bin_val} "
                    f"(EV {ev:.6f} < bin {prev_bin} EV {prev_ev:.6f}, z={z_score:.2f}, p<0.05, "
                    f"n₁={prev_rounds:,}, n₂={rounds:,})"
                )

        prev_bin = bin_val
        prev_ev = ev
        prev_rounds = rounds


def validate_decision_taps(data: Dict, errors: List[str]) -> None:
    """
    Validate that decision taps are internally consistent.

    Note: actions_by_state_upcard counts individual player actions (hit, stand, double, split, surrender).
    Each hand can have multiple actions (e.g., hit-hit-stand = 3 actions), so total actions > total hands.
    We validate internal consistency rather than comparing to rounds.
    """
    taps = data.get("actions_by_state_upcard")
    if not isinstance(taps, dict):
        errors.append("A7: actions_by_state_upcard missing")
        return

    # Count each action type
    action_counts = {action: 0 for action in ACTIONS}
    for counts in taps.values():
        if isinstance(counts, dict):
            for action in ACTIONS:
                action_counts[action] += counts.get(action, 0)

    # Validate doubles consistency
    doubles_from_taps = action_counts["double"]
    doubles_from_summary = data.get("summary", {}).get("doubles", 0)
    if doubles_from_summary > 0 and doubles_from_taps != doubles_from_summary:
        errors.append(
            f"A7: doubles mismatch - taps: {doubles_from_taps}, "
            f"summary: {doubles_from_summary}"
        )

    # Validate splits consistency
    splits_from_taps = action_counts["split"]
    splits_from_volume = data.get("volume", {}).get("split_events", 0)
    if splits_from_volume > 0 and splits_from_taps != splits_from_volume:
        errors.append(
            f"A7: splits mismatch - taps: {splits_from_taps}, "
            f"volume: {splits_from_volume}"
        )

    # Validate terminating actions + inferred busts = total hands
    # Note: Player busts don't record a terminating action (stand/double/surrender)
    # When player hits and busts, the hand ends immediately with no explicit action
    # So: handsTotal = terminating_actions + player_busts
    handsTotal = data.get("hand_summary", {}).get("handsTotal", 0)
    terminating_actions = (
        action_counts["stand"] +
        action_counts["double"] +
        action_counts["surrender"]
    )

    if handsTotal > 0:
        if terminating_actions > handsTotal:
            errors.append(
                f"A7: terminating actions {terminating_actions} > handsTotal {handsTotal}"
            )
        else:
            # Infer bust count from missing terminating actions
            inferred_busts = handsTotal - terminating_actions
            bust_rate = inferred_busts / handsTotal

            # Expected player bust rate for basic strategy: 25-32%
            # This is well-established in literature
            if not (0.22 <= bust_rate <= 0.35):
                errors.append(
                    f"A7: inferred bust rate {bust_rate:.4%} outside expected range [22%, 35%] "
                    f"(terminating: {terminating_actions}, hands: {handsTotal}, busts: {inferred_busts})"
                )


def canonical_to_state_key(label: str) -> str:
    if "v" not in label:
        return label
    player, dealer = label.split("v", 1)
    prefix = player[0]
    payload = player[1:]
    if prefix == "S":
        try:
            total = int(payload)
        except ValueError:
            return label
        kicker = max(0, total - 11)
        return f"A,{kicker}v{dealer}"
    if prefix == "H":
        return f"H{payload}v{dealer}"
    if prefix == "P":
        return f"P{payload}v{dealer}"
    return label


def load_deviation_policy(key: str) -> Dict | None:
    if not key:
        return None
    root = Path("data/rules/deviations")
    if not root.exists():
        return None
    matches = list(root.rglob(f"{key}.deviation_policy.v1.json"))
    if not matches:
        return None
    try:
        with matches[0].open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def configured_deviation_keys(data: Dict) -> List[str]:
    """Return configured deviation pack keys from result metadata."""
    stack_keys = list(data.get("deviation_stack_keys") or [])
    if stack_keys:
        return [str(key) for key in stack_keys if key]

    single = data.get("deviations_key")
    if not single:
        return []
    return [key for key in str(single).split("+") if key]


def configured_deviation_packs(data: Dict) -> List[tuple[str, Dict]]:
    """Load configured deviation packs referenced by a result payload."""
    packs: List[tuple[str, Dict]] = []
    for key in configured_deviation_keys(data):
        policy = load_deviation_policy(key)
        if policy:
            packs.append((key, policy))
    return packs


def deviation_rule_to_state_key(rule: Dict) -> str | None:
    when = rule.get("when", {})
    dealer = when.get("dealer_up")
    if not dealer:
        return None
    if "player_kind" in when and "total" in when:
        kind = when["player_kind"]
        total = when["total"]
        canonical = f"{kind}{total}v{dealer}"
        return canonical_to_state_key(canonical)
    if "pair_rank" in when:
        rank = when["pair_rank"]
        canonical = f"P{rank}{rank}v{dealer}"
        return canonical_to_state_key(canonical)
    return None


def deviation_rule_action(rule: Dict) -> str | None:
    action = rule.get("do")
    mapping = {
        "H": "hit",
        "S": "stand",
        "D": "double",
        "DH": "double",
        "DS": "double",
        "P": "split",
        "SU": "surrender",
    }
    return mapping.get(action)


def get_count_histogram(data: Dict, bucket_kind: str) -> Dict[int, int] | None:
    hist = data.get("count_histogram", {})
    if not isinstance(hist, dict):
        return None
    bins = hist.get(bucket_kind)
    if not isinstance(bins, dict):
        return None
    out: Dict[int, int] = {}
    for k, v in bins.items():
        try:
            out[int(k)] = int(v)
        except (TypeError, ValueError):
            continue
    return out or None


def build_deviation_state_rules(data: Dict) -> tuple[Dict[str, List[Dict]], str | None, Dict[int, int] | None]:
    """Return count-index deviation rules for W1D share validation.

    Loads deviation packs from either:
    - `deviations_key` (single pack, legacy)
    - `deviation_stack_keys` (multi-pack stack, new)

    Compositional and unconditional packs are excluded from this validation —
    their count-histogram model can't handle composition subsets. They are
    validated separately by telemetry-existence checks (deviation_counters).
    """
    # Load and filter to index-kind packs only
    index_packs: list[Dict] = []
    for _, policy in configured_deviation_packs(data):
        pack_kind = policy.get("kind", "index")
        if pack_kind in ("compositional", "unconditional"):
            continue  # excluded from count-histogram share validation
        index_packs.append(policy)

    if not index_packs:
        return {}, None, None

    # Use the first index pack's bucket_kind (stacks typically share the same bucketing)
    bucket_kind = index_packs[0].get("bucket_kind")
    if not bucket_kind:
        bucket_kind = data.get("counting", {}).get("bucket_name")
    if not bucket_kind:
        meta_dims = (data.get("count_histogram_meta", {}) or {}).get("dimensions") or []
        bucket_kind = "TC" if "TC" in meta_dims else (meta_dims[0] if meta_dims else None)

    count_hist = get_count_histogram(data, bucket_kind) if bucket_kind else None

    rules_by_state: Dict[str, List[Dict]] = {}
    for policy in index_packs:
        for rule in policy.get("rules", []):
            state_key = deviation_rule_to_state_key(rule)
            action = deviation_rule_action(rule)
            if not state_key or not action:
                continue
            rules_by_state.setdefault(state_key, []).append(rule)

    return rules_by_state, bucket_kind, count_hist


def validate_compositional_deviation_telemetry(data: Dict, warnings: List[str]) -> None:
    """Confirm compositional/unconditional packs emitted deviation telemetry."""
    compositional_keys = [
        key
        for key, policy in configured_deviation_packs(data)
        if policy.get("kind", "index") in ("compositional", "unconditional")
    ]
    if not compositional_keys:
        return

    counters = data.get("counters", {})
    deviation_counters = counters.get("deviation_counters", {}) if isinstance(counters, dict) else {}
    if not isinstance(deviation_counters, dict):
        deviation_counters = {}

    missing = []
    for key in compositional_keys:
        if not any(counter_key.startswith(f"{key}/") and count > 0 for counter_key, count in deviation_counters.items()):
            missing.append(key)

    if missing:
        warnings.append(
            "W1C: configured compositional/unconditional deviation packs recorded no deviation telemetry: "
            + ", ".join(sorted(missing))
        )


def deviation_actions_present(rules_by_state: Dict[str, List[Dict]], actions: set[str]) -> bool:
    for rules in rules_by_state.values():
        for rule in rules:
            action = deviation_rule_action(rule)
            if action in actions:
                return True
    return False


def expected_action_shares_for_state(
    base_action: str,
    rules: List[Dict],
    bucket_kind: str,
    count_hist: Dict[int, int]
) -> Dict[str, float] | None:
    if not rules or not count_hist:
        return None
    total_rounds = sum(count_hist.values())
    if total_rounds <= 0:
        return None

    action_rounds: Dict[str, int] = {}
    for count_val, rounds in count_hist.items():
        action = base_action
        for rule in rules:
            when = rule.get("when", {})
            if bucket_kind == "TC":
                ge = when.get("tc_ge")
                le = when.get("tc_le")
            else:
                ge = when.get("rc_ge")
                le = when.get("rc_le")

            if ge is None and le is None:
                applies = True
            else:
                applies = True
                if ge is not None and count_val < ge:
                    applies = False
                if le is not None and count_val > le:
                    applies = False

            if applies:
                rule_action = deviation_rule_action(rule)
                if rule_action:
                    action = rule_action
        action_rounds[action] = action_rounds.get(action, 0) + rounds

    return {action: cnt / total_rounds for action, cnt in action_rounds.items()}


def validate_first_decision_map(data: Dict, errors: List[str], warnings: List[str]) -> None:
    taps = data.get("actions_by_state_upcard_first")
    if not isinstance(taps, dict):
        errors.append("A10: actions_by_state_upcard_first missing or not an object")
        return

    total = 0

    sources = data.get("actions_by_state_upcard_first_sources")
    no_decision_total = 0
    if isinstance(sources, dict):
        for counts in sources.values():
            if isinstance(counts, dict):
                no_decision_total += counts.get("no_decision", 0)

    debug = data.get("debug", {}) or {}
    # fall back to the natural counters when the source map is unavailable
    # account naturals separately since they don't appear in the first-decision map

    player_naturals = debug.get("playerNaturalCount", 0)
    dealer_naturals = debug.get("dealerNaturalCount", 0)
    natural_pushes = debug.get("naturalPushCount", 0)

    debug_no_decision = player_naturals + dealer_naturals + natural_pushes

    if not no_decision_total:
        no_decision_total = debug_no_decision
    elif debug_no_decision and debug_no_decision != no_decision_total:
        warnings.append("W2: debug natural counters do not match first-decision no-decision totals")

    total += no_decision_total

    for counts in taps.values():
        if isinstance(counts, dict):
            total += sum(counts.get(action, 0) for action in ACTIONS)

    rounds_total = data.get("round_level", {}).get("rounds_total")
    if rounds_total is None:
        rounds_total = data.get("run", {}).get("rounds")
    if rounds_total is not None and total != rounds_total:
        errors.append(f"A10: first-decision taps total {total} != rounds_total {rounds_total}")

    threshold = float_env("FIRST_DECISION_DOMINANCE_THRESHOLD", 0.95)

    # Get game rules for rule-aware expectations
    rules = data.get("rules", {})
    ls_enabled = rules.get("ls", False)
    h17 = rules.get("h17", False)
    doa = rules.get("doa", True)  # Double on any (vs D10)

    # Canonical basic strategy expectations
    # These are rule-aware and adapt to LS, H17/S17, DAS/NDAS, DOA/D10 variations
    canonical_expectations = {
        # Universal checks (apply to all rule sets)
        "H11vT": "double",         # Always double 11 vs T
        "H12v4": "stand",          # Always stand 12 vs 4
        "H12v5": "stand",          # Always stand 12 vs 5
        "H12v6": "stand",          # Always stand 12 vs 6
        "H17v2": "stand",          # Always stand on hard 17+
        "P88v9": "split",          # Always split 8,8 vs 9
        "P88vA": "split",          # Always split 8,8 vs A
        "P99vT": "stand",          # Never split 9,9 vs T
    }

    # Soft double checks (only for DOA, not D10)
    if doa:
        canonical_expectations.update({
            "S18v3": "double",     # Always double soft 18 vs 3 (DOA only)
            "S18v4": "double",     # Always double soft 18 vs 4 (DOA only)
            "S18v5": "double",     # Always double soft 18 vs 5 (DOA only)
            "S18v6": "double",     # Always double soft 18 vs 6 (DOA only)
        })

    # LS-aware checks (surrender when LS enabled, hit when LS disabled)
    if ls_enabled:
        canonical_expectations["H15vT"] = "surrender"  # Surrender 15 vs T (LS only)
        canonical_expectations["H16v9"] = "surrender"  # Surrender 16 vs 9 (LS only)
        canonical_expectations["H16vT"] = "surrender"  # Surrender 16 vs T (LS only)
        canonical_expectations["H16vA"] = "surrender"  # Surrender 16 vs A (LS only)
    else:
        canonical_expectations["H16v9"] = "hit"        # Hit 16 vs 9 (no LS)
        # Note: H15vT, H16vT, H16vA are hit without LS, but not added to checks
        # to avoid warnings on counting strategies that deviate

    # H17/S17-aware checks
    # S18v2 differs: Stand in S17, Double in H17
    # (Not added to checks yet to avoid complexity)

    deviation_rules_by_state, bucket_kind, count_hist = build_deviation_state_rules(data)
    canonical_by_state = {canonical_to_state_key(k): v for k, v in canonical_expectations.items()}
    if deviation_rules_by_state and bucket_kind and count_hist:
        for state_key, dev_rules in deviation_rules_by_state.items():
            if state_key not in canonical_by_state:
                continue
            counts = taps.get(state_key)
            if not isinstance(counts, dict):
                continue
            total_for_state = sum(counts.get(action, 0) for action in ACTIONS)
            if total_for_state <= 0:
                continue
            expected_action = canonical_by_state.get(state_key)
            expected_shares = expected_action_shares_for_state(expected_action, dev_rules, bucket_kind, count_hist)
            if not expected_shares:
                continue
            action_set = {deviation_rule_action(r) for r in dev_rules}
            action_set.discard(None)
            abs_floor = 0.15 if action_set & {"hit", "stand", "double", "split"} else 0.05
            for action, expected_share in expected_shares.items():
                if expected_share < 0.05:
                    continue
                observed_share = counts.get(action, 0) / total_for_state
                se = (expected_share * (1 - expected_share) / total_for_state) ** 0.5
                tolerance = max(4.0 * se, abs_floor)
                if abs(observed_share - expected_share) > tolerance:
                    warnings.append(
                        f"W1D: state {state_key} {action} share {observed_share:.3f} "
                        f"outside expected {expected_share:.3f} ± {tolerance:.3f}"
                    )

    for canonical, expected_action in canonical_expectations.items():
        state_key = canonical_to_state_key(canonical)
        counts = taps.get(state_key)
        if not isinstance(counts, dict):
            continue
        if state_key in deviation_rules_by_state:
            continue
        total_for_state = sum(counts.get(action, 0) for action in ACTIONS)
        if total_for_state <= 0:
            continue
        ratio = counts.get(expected_action, 0) / total_for_state
        if ratio < threshold:
            warnings.append(
                f"W1: state {state_key} {expected_action} share {ratio:.3f} "
                f"below threshold {threshold:.2f}")


def validate_bet_trace(data: Dict, errors: List[str]) -> None:
    counts = data.get("bet_trace_counts")
    samples = data.get("bet_trace_samples")
    if not counts or not isinstance(counts, dict):
        errors.append("A8: bet_trace_counts missing")
        return
    if counts.get("unmatched_rules"):
        errors.append("A8: unmatched_rules must be zero")
    bucket_matches = counts.get("bucket_matches") or {}
    total_matches = sum(bucket_matches.values())
    rounds_total = data.get("round_level", {}).get("rounds_total")
    if rounds_total is None:
        rounds_total = data.get("run", {}).get("rounds")
    if rounds_total is not None and total_matches != rounds_total:
        errors.append(f"A8: bucket match total {total_matches} != rounds_total {rounds_total}")
    if not samples or len(samples) < 1:
        errors.append("A8: bet_trace_samples must contain at least one entry")


def validate_units_guard(data: Dict, errors: List[str]) -> None:
    guard = data.get("units_dollars_guard")
    if not guard:
        errors.append("A9: units_dollars_guard missing")
        return
    if guard.get("units_mode") and guard.get("dollar_to_unit_conversions") != 0:
        errors.append("A9: dollar_to_unit_conversions must be zero in units mode")
    if guard.get("units_mode") and not guard.get("assert_no_conversion_in_units_mode"):
        errors.append("A9: assert_no_conversion_in_units_mode must be true in units mode")


def validate_blackjack_frequency(data: Dict, errors: List[str]) -> None:
    """
    Validate player blackjack frequency matches theoretical expectation.

    Expected blackjack rate: P(A,T) + P(T,A) = (4/52 * 16/51) + (16/52 * 4/51) ≈ 4.827%

    Note: Observed rates may be slightly lower (~6% deficit) due to dealer peek removing
    some blackjacks from the count when dealer also has blackjack (push scenario).
    """
    if is_conditioned_round_sample(data):
        return
    counters = data.get("counters", {})
    blackjacks = counters.get("blackjacks", 0)

    rounds_total = data.get("run", {}).get("rounds", 0)
    if rounds_total == 0:
        errors.append("A11: Cannot validate blackjack frequency - rounds_total is 0")
        return

    observed_rate = blackjacks / rounds_total

    # Expected: P(A,T) + P(T,A) = (4/52 * 16/51) + (16/52 * 4/51) ≈ 4.827%
    expected_rate = (4/52) * (16/51) + (16/52) * (4/51)

    # Allow ±10% deviation to account for:
    # - Dealer peek reducing observed blackjacks (when dealer also has BJ = push)
    # - Statistical variance in finite samples
    lower_bound = expected_rate * 0.90  # 4.34%
    upper_bound = expected_rate * 1.10  # 5.31%

    if not (lower_bound <= observed_rate <= upper_bound):
        errors.append(
            f"A11: blackjack rate {observed_rate:.4%} outside expected range "
            f"[{lower_bound:.4%}, {upper_bound:.4%}] (theoretical: {expected_rate:.4%})"
        )


def validate_insurance_offered(data: Dict, errors: List[str]) -> None:
    """
    Validate insurance is offered exactly when dealer shows Ace.

    Insurance should be offered to the player before any other action when the dealer's
    upcard is an Ace. The number of times insurance is offered should match the number
    of dealer Aces exactly.
    """
    counters = data.get("counters", {})
    insurance_offered = counters.get("insurance_offered", 0)

    dealer_hist = data.get("dealer_upcard_histogram", {})
    dealer_aces = dealer_hist.get("A", 0)

    if dealer_aces > 0 and insurance_offered != dealer_aces:
        errors.append(
            f"A12: insurance offered {insurance_offered} != dealer aces {dealer_aces}"
        )


def validate_pair_frequency(data: Dict, errors: List[str]) -> None:
    """
    Validate initial pair frequency matches theoretical expectation.

    Expected pair rate varies by deck count (composition-dependent):
      - 1D: 5.88% (finite deck effect)
      - 2D: 6.79%
      - 6D: 7.39%
      - 8D: 7.47%
      - ∞D: 7.69% (infinite deck limit)

    Formula: P(pair in d-deck) = 13 * C(4d, 2) / C(52d, 2)
    Where C(n,k) is binomial coefficient n choose k

    Breakdown:
      - P(22) = P(33) = ... = P(99) = C(4d, 2) / C(52d, 2) each (9 ranks)
      - P(TT) = C(16d, 2) / C(52d, 2) (10, J, Q, K combined)
      - Total for 9 ranks + tens = 13 * C(4d, 2) / C(52d, 2)
    """
    if is_conditioned_round_sample(data):
        return
    round_level = data.get("round_level", {})
    pairs_total = round_level.get("initial_pairs_total", 0)
    rounds_total = round_level.get("rounds_total", 0)

    if rounds_total == 0:
        errors.append("A13: Cannot validate pair frequency - rounds_total is 0")
        return

    # Get deck count from rules
    rules = data.get("rules", {})
    decks = rules.get("decks", 6)

    # Calculate theoretical pair rate based on deck count
    # Formula: 13 * C(4d, 2) / C(52d, 2)
    cards_per_rank = 4 * decks
    total_cards = 52 * decks
    pairs_per_rank = (cards_per_rank * (cards_per_rank - 1)) / 2
    total_pairs = (total_cards * (total_cards - 1)) / 2
    expected_rate = (13 * pairs_per_rank) / total_pairs

    observed_rate = pairs_total / rounds_total

    # Allow ±5% deviation to account for statistical variance
    lower_bound = expected_rate * 0.95
    upper_bound = expected_rate * 1.05

    if not (lower_bound <= observed_rate <= upper_bound):
        errors.append(
            f"A13: pair rate {observed_rate:.4%} outside expected range "
            f"[{lower_bound:.4%}, {upper_bound:.4%}] (theoretical: {expected_rate:.4%}, {decks}D)"
        )


def validate_pair_rank_distribution(data: Dict, warnings: List[str]) -> None:
    """
    Validate initial pair distribution by rank.

    Expectations:
      - Non-ten ranks (2-9, A) should be approximately equal
      - Ten pairs (T,T) should be higher due to 4x cards per rank (T/J/Q/K)
    """
    if is_conditioned_round_sample(data):
        return
    round_level = data.get("round_level", {})
    pairs_by_rank = round_level.get("initial_pairs_by_rank", {})
    pairs_total = round_level.get("initial_pairs_total", 0)

    if not isinstance(pairs_by_rank, dict) or pairs_total <= 0:
        return

    # Skip tiny samples (avoid noisy warnings)
    if pairs_total < 10000:
        return

    # Validate totals consistency
    total_from_ranks = sum(pairs_by_rank.values())
    if total_from_ranks != pairs_total:
        warnings.append(
            f"W17: initial_pairs_by_rank total {total_from_ranks} != initial_pairs_total {pairs_total}"
        )

    # initial_pairs_by_rank groups 10/J/Q/K into a single "T" bucket of four ranks.
    # Since each rank has the same count (4d), expected shares are:
    # - non-ten ranks: 1/13 each
    # - tens bucket: 4/13
    expected_non_ten = 1 / 13
    expected_ten = 4 / 13

    # Use a z-score style bound with a small absolute floor to avoid tiny SEs at huge n
    rules = data.get("rules", {})
    decks = rules.get("decks", 6)
    abs_floor = 0.002 if decks in (1, 2) else 0.001

    def out_of_bounds(observed: float, expected: float) -> bool:
        se = (expected * (1 - expected) / pairs_total) ** 0.5
        return abs(observed - expected) > max(4.0 * se, abs_floor)

    for rank in ["2", "3", "4", "5", "6", "7", "8", "9", "A"]:
        observed = pairs_by_rank.get(rank, 0) / pairs_total
        if out_of_bounds(observed, expected_non_ten):
            warnings.append(
                f"W17: pair rank {rank} frequency {observed:.4%} outside expected "
                f"{expected_non_ten:.4%} (±4σ)"
            )

    observed_ten = pairs_by_rank.get("T", 0) / pairs_total
    if out_of_bounds(observed_ten, expected_ten):
        warnings.append(
            f"W17: pair rank T frequency {observed_ten:.4%} outside expected "
            f"{expected_ten:.4%} (±4σ)"
        )


def validate_dealer_upcard_when_pair(data: Dict, warnings: List[str]) -> None:
    """
    Validate dealer upcard distribution when player has a pair.

    The dealer upcard distribution should be statistically indistinguishable
    from the overall dealer upcard distribution (independence check).
    """
    overall = data.get("dealer_upcard_histogram", {})
    pair_hist = data.get("dealer_upcard_when_pair_histogram", {})

    if not isinstance(overall, dict) or not isinstance(pair_hist, dict):
        return

    total_overall = sum(overall.values())
    total_pair = sum(pair_hist.values())
    if total_overall <= 0 or total_pair <= 0:
        return

    initial_pairs_total = data.get("round_level", {}).get("initial_pairs_total", 0)
    if initial_pairs_total and total_pair != initial_pairs_total:
        warnings.append(
            f"W18: dealer_upcard_when_pair_histogram total {total_pair} != initial_pairs_total {initial_pairs_total}"
        )

    ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "A"]
    for rank in ranks:
        expected = overall.get(rank, 0) / total_overall
        observed = pair_hist.get(rank, 0) / total_pair
        se = (expected * (1 - expected) / total_pair) ** 0.5 if total_pair > 0 else 0.0
        if se == 0:
            continue
        if abs(observed - expected) > max(4.0 * se, 0.0015):
            warnings.append(
                f"W18: dealer {rank} frequency with pair {observed:.4%} deviates from overall "
                f"{expected:.4%} (±4σ)"
            )


def validate_split_depth_histogram(data: Dict, errors: List[str], warnings: List[str]) -> None:
    """
    Validate split depth histogram consistency and max_splits enforcement.
    """
    round_level = data.get("round_level", {})
    hist = round_level.get("split_depth_histogram", {})
    if not isinstance(hist, dict) or not hist:
        return

    rounds_total = round_level.get("rounds_total", 0)
    total_from_hist = sum(hist.values())
    if rounds_total and total_from_hist != rounds_total:
        warnings.append(
            f"W19: split_depth_histogram total {total_from_hist} != rounds_total {rounds_total}"
        )

    max_splits = data.get("rules", {}).get("max_splits")
    if max_splits is None:
        return

    for depth_key in hist.keys():
        try:
            depth = int(depth_key)
        except (TypeError, ValueError):
            continue
        count = hist.get(depth_key, 0)
        if count and depth > max_splits:
            errors.append(
                f"A15: split depth {depth} exceeds rules.max_splits {max_splits}"
            )

def validate_win_loss_push_rates(data: Dict, errors: List[str], warnings: List[str]) -> None:
    """
    Validate hand outcome rates against rule-aware basic strategy expectations.

    Uses dynamic range calculation based on game rules (decks, H17/S17, DAS, LS).
    Ranges are calibrated from empirical simulator results and adjusted based on
    known rule effects.

    Note: Counting strategies may shift rates slightly (more aggressive play at
    favorable counts can reduce win rate and increase loss rate).
    """
    hand_summary = data.get("hand_summary", {})
    handsTotal = hand_summary.get("handsTotal", 0)

    if handsTotal == 0:
        errors.append("A14: Cannot validate win/loss/push rates - handsTotal is 0")
        return

    win_rate = hand_summary.get("winRateHand", 0)
    loss_rate = hand_summary.get("lossRateHand", 0)
    push_rate = hand_summary.get("pushRateHand", 0)

    # Get expected ranges based on rules
    rules = data.get("rules", {})
    win_min, win_max, loss_min, loss_max, push_min, push_max = get_expected_wlp_ranges(rules)

    # Extract rule info for reporting
    decks = rules.get("decks", 6)
    h17 = rules.get("h17", False)
    das = rules.get("das", True)
    ls = rules.get("ls", False)
    rule_desc = f"{decks}D {'H17' if h17 else 'S17'} {'DAS' if das else 'no-DAS'} {'LS' if ls else 'no-LS'}"

    deviation_rules_by_state, _, _ = build_deviation_state_rules(data)
    if deviation_rules_by_state:
        # Widen ranges slightly for deviation-driven strategy changes
        widen = 0.003  # 0.3%
        win_min = max(0.0, win_min - widen)
        win_max = min(1.0, win_max + widen)
        loss_min = max(0.0, loss_min - widen)
        loss_max = min(1.0, loss_max + widen)
        push_min = max(0.0, push_min - widen)
        push_max = min(1.0, push_max + widen)
        warn_code = "W3D"
        rule_desc = f"{rule_desc} + deviations"
    else:
        warn_code = "W3"

    # Validate against rule-specific ranges
    if not (win_min <= win_rate <= win_max):
        warnings.append(
            f"{warn_code}: win rate {win_rate:.4%} outside expected range "
            f"[{win_min:.1%}, {win_max:.1%}] for {rule_desc}"
        )

    if not (loss_min <= loss_rate <= loss_max):
        warnings.append(
            f"{warn_code}: loss rate {loss_rate:.4%} outside expected range "
            f"[{loss_min:.1%}, {loss_max:.1%}] for {rule_desc}"
        )

    if not (push_min <= push_rate <= push_max):
        warnings.append(
            f"{warn_code}: push rate {push_rate:.4%} outside expected range "
            f"[{push_min:.1%}, {push_max:.1%}] for {rule_desc}"
        )

    # Sanity check: must sum to 100%
    total_rate = win_rate + loss_rate + push_rate
    if abs(total_rate - 1.0) > 0.001:
        errors.append(
            f"A14: win+loss+push rates sum to {total_rate:.6f}, not 1.0"
        )


def validate_double_frequency(data: Dict, warnings: List[str]) -> None:
    """
    Validate double-down frequency is reasonable for the rule set.

    Expected rates:
      - DOA (Double On Any): 9-14% of hands
      - D10 (Double on 10/11 only): 4-9% of hands

    Note: Counting strategies may double more frequently at favorable counts,
    but the effect is usually within the tolerance ranges.
    """
    summary = data.get("summary", {})
    doubles = summary.get("doubles", 0)

    handsTotal = data.get("hand_summary", {}).get("handsTotal", 0)
    if handsTotal == 0:
        return

    double_rate = doubles / handsTotal

    # Check rules to determine expected range
    rules = data.get("rules", {})
    doa = rules.get("doa", True)  # Default to DOA if not specified

    if doa:
        lower_bound, upper_bound = 0.0899, 0.1063  # DOA: 8.99%-10.63%
        rule_desc = "DOA (double on any)"
    else:
        lower_bound, upper_bound = 0.0631, 0.0717  # D10: 6.31%-7.17%
        rule_desc = "D10 (double on 10/11 only)"

    deviation_rules_by_state, _, _ = build_deviation_state_rules(data)
    if deviation_rules_by_state and deviation_actions_present(deviation_rules_by_state, {"double"}):
        if doa:
            lower_bound, upper_bound = 0.075, 0.125
        else:
            lower_bound, upper_bound = 0.040, 0.090
        rule_desc = f"{rule_desc} + deviations"

    if not (lower_bound <= double_rate <= upper_bound):
        code = "W4D" if "deviations" in rule_desc else "W4"
        warnings.append(
            f"{code}: double rate {double_rate:.2%} outside expected range "
            f"[{lower_bound:.0%}, {upper_bound:.0%}] for {rule_desc}"
        )


def validate_surrender_frequency(data: Dict, errors: List[str], warnings: List[str]) -> None:
    """
    Validate surrender frequency matches rules and strategy expectations.

    When LS disabled: surrender count must be exactly 0 (error if not)
    When LS enabled: surrender rate should be 0.5-7.0% (warning if outside)

    Expected rates with LS enabled:
      - Basic strategy: ~1-3% of hands
      - With counting/deviations: ~3-6% of hands (more surrenders at unfavorable counts)
    """
    rules = data.get("rules", {})
    ls_enabled = rules.get("ls", False)

    summary = data.get("summary", {})
    surrenders = summary.get("surrenders", 0)

    handsTotal = data.get("hand_summary", {}).get("handsTotal", 0)

    if not ls_enabled:
        # LS disabled: must have zero surrenders
        if surrenders > 0:
            errors.append(
                f"A15: late surrender disabled (ls=False) but {surrenders} surrenders recorded"
            )
    else:
        # LS enabled: check frequency is reasonable
        if handsTotal > 0:
            surr_rate = surrenders / handsTotal
            # Empirical range from 1B round simulations: 0.0434 - 0.0511 (4.34% - 5.11%)
            # 6D: 4.35% (44,685,875 / 1,027,950,577)
            # 8D: 4.34% (44,677,636 / 1,028,323,744)
            # Upper bound: aggressive surrender with counting/deviations (~5%)
            lower_bound, upper_bound = 0.0434, 0.0511

            # Widen band if deviations alter surrender actions
            deviation_rules_by_state, _, _ = build_deviation_state_rules(data)
            if deviation_rules_by_state:
                surrender_states = {
                    canonical_to_state_key("H15vT"),
                    canonical_to_state_key("H16v9"),
                    canonical_to_state_key("H16vT"),
                    canonical_to_state_key("H16vA"),
                }
                if any(state in deviation_rules_by_state for state in surrender_states):
                    lower_bound, upper_bound = 0.025, 0.055

            if not (lower_bound <= surr_rate <= upper_bound):
                warnings.append(
                    f"W5: surrender rate {surr_rate:.2%} outside typical range [{lower_bound:.2%}, {upper_bound:.2%}] "
                    f"(ls=True, surrenders={surrenders:,}, hands={handsTotal:,})"
                )


def validate_insurance_count_correlation(data: Dict, warnings: List[str]) -> None:
    """
    Validate insurance is taken at appropriate counts (counting systems only).

    For count-based systems, insurance should only be taken when the count is favorable.
    Expected rates vary by deck count due to card removal effects:
      - 1D: Insurance profitable at lower counts (15-25% take rate)
      - 2D: Intermediate behavior (10-18% take rate)
      - 6D/8D: Standard multi-deck (5-12% take rate)

    For non-counting strategies, insurance should never be taken (0%).

    Note: This validates that the simulator is correctly applying count-based
    insurance decisions, not whether insurance is a good bet in general.
    """
    counting = data.get("counting", {})
    system = counting.get("system", "")

    # Skip for non-counting strategies
    if "No Counting" in system or not system:
        counters = data.get("counters", {})
        insurance_taken = counters.get("insurance_taken", 0)

        # For non-counting, insurance should be 0
        if insurance_taken > 0:
            warnings.append(
                f"W6: no counting system but {insurance_taken} insurance bets taken"
            )
        return

    # For counting systems, check take rate is reasonable
    counters = data.get("counters", {})
    insurance_offered = counters.get("insurance_offered", 0)
    insurance_taken = counters.get("insurance_taken", 0)

    if insurance_offered == 0:
        return

    take_rate = insurance_taken / insurance_offered

    # Get deck count for deck-specific ranges
    rules = data.get("rules", {})
    decks = rules.get("decks", 6)

    # Check if counting system explicitly defines insurance rule
    # If rule is "never", expect 0% insurance (allow 0-1% for statistical noise)
    insurance_rule = counting.get("insurance", {})
    if insurance_rule.get("rule") == "never":
        expected_range = (0.0, 0.01)  # Allow 0-1% for statistical noise
        system_desc = f"{system} (never takes insurance per strategy definition)"

        if not (expected_range[0] <= take_rate <= expected_range[1]):
            warnings.append(
                f"W6: insurance take rate {take_rate:.2%} outside expected range "
                f"[{expected_range[0]:.0%}, {expected_range[1]:.0%}] for {system_desc}"
            )
        return

    # If we can derive expected take rate from insurance-conditional buckets, prefer that.
    rule = insurance_rule.get("rule")
    threshold = insurance_rule.get("threshold")
    if rule in ("tc>=", "rc>=") and isinstance(threshold, (int, float)):
        debug = data.get("debug", {}) or {}
        insurance_buckets = debug.get("insurance_buckets") or []
        meta = debug.get("insurance_buckets_meta") or {}
        if insurance_buckets and meta.get("countLabel"):
            count_label = meta.get("countLabel")
            # Map threshold to bucket labels
            if count_label == "TC" and rule.startswith("tc"):
                if threshold >= 3:
                    eligible_bins = {"3–4", "5–6", "7+"}
                elif threshold >= 1:
                    eligible_bins = {"1–2", "3–4", "5–6", "7+"}
                else:
                    eligible_bins = set(meta.get("countBins", []))
            elif count_label == "RC" and rule.startswith("rc"):
                if threshold >= 3:
                    eligible_bins = {"3–4", "5–6", "7+"}
                elif threshold >= 1:
                    eligible_bins = {"1–2", "3–4", "5–6", "7+"}
                else:
                    eligible_bins = set(meta.get("countBins", []))
            else:
                eligible_bins = set()

            total_opps = sum(b.get("opportunities", 0) for b in insurance_buckets)
            if eligible_bins and total_opps > 0:
                expected_take = sum(
                    b.get("opportunities", 0)
                    for b in insurance_buckets
                    if b.get("count_bin") in eligible_bins
                ) / total_opps

                se = (expected_take * (1 - expected_take) / insurance_offered) ** 0.5 if insurance_offered > 0 else 0
                tolerance = max(4.0 * se, 0.02)
                if abs(take_rate - expected_take) > tolerance:
                    warnings.append(
                        f"W6: insurance take rate {take_rate:.2%} outside expected range "
                        f"[{max(0.0, expected_take - tolerance):.0%}, {min(1.0, expected_take + tolerance):.0%}] "
                        f"(insurance-bucket-derived, {count_label}>= {threshold})"
                    )
                return

        # If insurance buckets are missing, skip W6 to avoid false positives
        return

    # Expected take rates based on counting system AND deck count (fallback)
    # Empirical data from 1B round simulations:
    # - 1D Hi-Lo: 11.31% insurance rate
    # - 6D Hi-Lo: 10.25% insurance rate
    #
    # For 1D: TC=RC, so threshold is RC>=3 (occurs at moderate frequency)
    # For multi-deck: TC=RC/decks_remaining, so TC>=3 requires higher RC (occurs less frequently)
    # Example: 6D at 75% pen (1.5 decks left): TC>=3 requires RC>=4.5 (less frequent than RC>=3)
    if "Hi-Lo" in system or "Hi-Opt" in system or "Halves" in system:
        if decks == 1:
            expected_range = (0.10, 0.13)  # 1D: 11.31% from 1B rounds (TC=RC, threshold RC>=3)
            system_desc = "balanced count system, 1D (TC=RC, so threshold RC>=3)"
        elif decks == 2:
            expected_range = (0.10, 0.18)  # 2D: Intermediate behavior
            system_desc = "balanced count system, 2D"
        else:
            expected_range = (0.09, 0.12)  # 6D/8D: 10.25% from 1B rounds (TC>=3 requires RC>=4.5+)
            system_desc = "balanced count system (TC>=+3 requires RC>=4.5+ in 6D)"
    elif "KO" in system or "REKO" in system or "Red Seven" in system:
        if decks == 1:
            expected_range = (0.12, 0.22)  # 1D: Unbalanced systems, lower threshold
            system_desc = "unbalanced count system, 1D"
        elif decks == 2:
            expected_range = (0.08, 0.15)  # 2D: Intermediate
            system_desc = "unbalanced count system, 2D"
        else:
            expected_range = (0.04, 0.10)  # 6D/8D: RC >= key+3
            system_desc = "unbalanced count system (RC >= pivot+3)"
    else:
        expected_range = (0.03, 0.25)  # Wide range for other/unknown systems (allow 1D)
        system_desc = "count system"

    if not (expected_range[0] <= take_rate <= expected_range[1]):
        warnings.append(
            f"W6: insurance take rate {take_rate:.2%} outside expected range "
            f"[{expected_range[0]:.0%}, {expected_range[1]:.0%}] for {system} ({system_desc})"
        )


def validate_ev_per_hand(data: Dict, warnings: List[str]) -> None:
    """
    Validate EV per hand is reasonable for strategy, rules, and betting pattern.

    Expected EV ranges:
      - Basic strategy (no counting): -0.70% to -0.35% (house edge)
      - Counting with bet spread: +0.2% to +2.0% (player advantage, varies by system)
      - Flat betting with counting: -0.5% to +0.5% (minimal advantage)
      - Progression strategies: SKIPPED (known losers, included for educational purposes)

    Note: Actual EV depends on rules (H17/S17, DAS, LS), penetration, and bet spread.
    These ranges are broad to accommodate different configurations.
    """
    # Skip EV validation for progression strategies
    # They're mathematically proven losers - that's their nature, not a bug
    if is_progression_strategy(data):
        return

    summary = data.get("summary", {})
    ev = summary.get("evPerHandUnits", 0)

    counting = data.get("counting", {})
    system = counting.get("system", "")
    rules = data.get("rules", {})
    decks = rules.get("decks", 6)

    manifest_id = (data.get("manifest", {}) or {}).get("manifest_id", "") or ""
    pen_pct = None
    if "pen=" in manifest_id:
        try:
            pen_pct = int(manifest_id.split("pen=")[1].split("_")[0])
        except Exception:
            pen_pct = None

    # Check if using bet spread (varying bet sizes)
    betting = data.get("betting", {})
    bet_histogram = betting.get("bet_units_histogram", {})
    unique_bet_sizes = len([v for v in bet_histogram.values() if v > 0])
    has_spread = unique_bet_sizes > 1

    baseline = get_ev_baseline(manifest_id)
    if baseline:
        expected_range = (baseline.get("ev_min", -1.0), baseline.get("ev_max", 1.0))
        label = f"baseline ({manifest_id})"
    # Determine expected EV range based on strategy
    if not baseline and ("No Counting" in system or not system):
        # Basic strategy, no counting
        # Expected house edge varies by rules:
        # - DOA (double on any): -0.35% to -0.70% (baseline)
        # - D10 (double on 10/11 only): -0.80% to -1.30% (worse, can't double soft hands)
        # Get DOA/D10 rule
        doa = rules.get("doa", True)

        if doa:
            # DOA: Standard house edge
            expected_range = (-0.010441, -0.002204)  # -1.0441% to -0.2204%
            label = "basic strategy (no counting, DOA)"
        else:
            # D10: Higher house edge (can't double soft hands like A,7 vs 3-6)
            expected_range = (-0.012474, -0.005778)  # -1.2474% to -0.5778%
            label = "basic strategy (no counting, D10)"
    elif not baseline and has_spread:
        # Counting with bet spread - ranges vary by deck count
        # 1D/2D have much higher advantage due to card removal effects
        if "Hi-Lo" in system or "Hi-Opt" in system or "Halves" in system:
            # Balanced systems typically stronger with good penetration
            if decks == 1:
                expected_range = (0.010, 0.070)  # +1.0% to +7.0% for 1D
                label = f"{system} with bet spread, 1D (strong advantage)"
            elif decks == 2:
                expected_range = (0.005, 0.040)  # +0.5% to +4.0% for 2D
                label = f"{system} with bet spread, 2D"
            else:
                lower_bound = 0.002
                if decks == 8 or (pen_pct is not None and pen_pct <= 70):
                    lower_bound = -0.005
                expected_range = (lower_bound, 0.022)  # +0.2% to +2.2% for 6D/8D
                label = f"{system} with bet spread"
        elif "KO" in system or "REKO" in system or "Red Seven" in system:
            # Unbalanced systems slightly weaker but still positive
            if decks == 1:
                expected_range = (0.008, 0.060)  # +0.8% to +6.0% for 1D
                label = f"{system} with bet spread, 1D"
            elif decks == 2:
                expected_range = (0.004, 0.035)  # +0.4% to +3.5% for 2D
                label = f"{system} with bet spread, 2D"
            else:
                expected_range = (0.001, 0.020)  # +0.1% to +2.0% for 6D/8D
                label = f"{system} with bet spread"
        else:
            # Other/unknown counting systems - wide range to accommodate 1D
            expected_range = (-0.001, 0.070)  # -0.1% to +7.0%
            label = f"{system} with bet spread"
    elif not baseline:
        # Flat betting with counting (no spread)
        # Counting helps but without bet spread, minimal advantage
        expected_range = (-0.007, 0.007)  # -0.7% to +0.7%
        label = f"{system} with flat betting"

    if not (expected_range[0] <= ev <= expected_range[1]):
        warnings.append(
            f"W7: EV per hand {ev:+.4%} outside expected range "
            f"[{expected_range[0]:+.2%}, {expected_range[1]:+.2%}] for {label}"
        )


def validate_hand_accounting(data: Dict, errors: List[str]) -> None:
    """
    Validate hand count arithmetic is consistent.

    Basic accounting check: handsTotal must equal handWins + handLosses + handPushes.
    This catches fundamental accounting bugs in the simulator.
    """
    hand_summary = data.get("hand_summary", {})

    total = hand_summary.get("handsTotal", 0)
    wins = hand_summary.get("handWins", 0)
    losses = hand_summary.get("handLosses", 0)
    pushes = hand_summary.get("handPushes", 0)

    if wins + losses + pushes != total:
        errors.append(
            f"A16: handsTotal {total:,} != wins {wins:,} + losses {losses:,} + pushes {pushes:,} "
            f"(sum = {wins + losses + pushes:,})"
        )


def validate_split_accounting(data: Dict, errors: List[str]) -> None:
    """
    Validate split hand accounting is consistent.

    Checks:
    1. split_hands = 2 × split_events (each split creates exactly 2 hands)
    2. rounds_with_split <= split_events (logical consistency)

    Note: Multiple splits in same round possible, so rounds_with_split ≤ split_events.
    """
    volume = data.get("volume", {})
    split_events = volume.get("split_events", 0)
    split_hands = volume.get("split_hands", 0)

    # Each split event creates exactly 2 hands
    if split_hands != 2 * split_events:
        errors.append(
            f"A17: split_hands {split_hands:,} != 2 × split_events {split_events:,} "
            f"(expected {2 * split_events:,})"
        )

    # Logical consistency: rounds with splits <= total split events
    round_level = data.get("round_level", {})
    rounds_with_split = round_level.get("rounds_with_split", 0)

    if rounds_with_split > split_events:
        errors.append(
            f"A17: rounds_with_split {rounds_with_split:,} > split_events {split_events:,}"
        )


def validate_insurance_profitability_by_count(data: Dict, warnings: List[str]) -> None:
    """
    Validate that insurance EV is appropriate for count levels where it's taken.

    For count-based strategies, insurance should only be taken at favorable counts
    where the theoretical EV is near breakeven or positive. This validates:
    1. Insurance taken at favorable counts has non-negative EV (within tolerance)
    2. Heavy insurance taking at unfavorable counts triggers warnings

    Theory: Insurance is profitable when P(dealer has 10 | dealer shows A) > 1/3.
    This occurs at:
    - Hi-Lo: TC ≥ +3 (balanced systems)
    - KO: RC ≥ key_count + 3 (unbalanced systems)

    Note: Uses existing simulator-calculated EV in debug.insurance_buckets.
    """
    debug = data.get("debug", {})
    insurance_buckets = debug.get("insurance_buckets", [])

    if not insurance_buckets:
        return

    # Get counting system to determine expected behavior
    counting = data.get("counting", {})
    system = counting.get("label", "")

    # For non-counting strategies, skip this validation
    if "No Counting" in system or not system:
        return

    # Aggregate by count bin
    from collections import defaultdict
    by_count = defaultdict(lambda: {
        'opportunities': 0, 'insured_events': 0, 'wins': 0,
        'bet_units': 0, 'payout_units': 0, 'net_units': 0
    })

    for bucket in insurance_buckets:
        cb = bucket['count_bin']
        by_count[cb]['opportunities'] += bucket['opportunities']
        by_count[cb]['insured_events'] += bucket['insured_events']
        by_count[cb]['wins'] += bucket['wins']
        by_count[cb]['bet_units'] += bucket['bet_units']
        by_count[cb]['payout_units'] += bucket['payout_units']
        # Net units = payout - bet (already in bet units)
        by_count[cb]['net_units'] += (bucket['payout_units'] - bucket['bet_units'])

    # Validate bins where insurance is heavily taken
    for count_bin, stats in by_count.items():
        if stats['insured_events'] < 100:  # Skip bins with low sample size
            continue

        take_rate = stats['insured_events'] / stats['opportunities'] if stats['opportunities'] > 0 else 0

        # If taking insurance heavily (>50% of opportunities)
        if take_rate > 0.50:
            # Calculate EV per insurance unit
            ev_per_unit = stats['net_units'] / stats['bet_units'] if stats['bet_units'] > 0 else 0

            # Insurance should be near breakeven or better at favorable counts
            # Allow for statistical variance: warn if EV < -0.10 (losing >10% per unit)
            if ev_per_unit < -0.10:
                warnings.append(
                    f"W10: insurance heavily taken (take_rate={take_rate:.1%}) at count_bin '{count_bin}' "
                    f"but EV per unit is {ev_per_unit:.4f} (< -0.10), "
                    f"suggesting insurance taken at unfavorable counts "
                    f"(n={stats['insured_events']:,}, wins={stats['wins']:,})"
                )


def validate_count_distribution_shape(data: Dict, warnings: List[str]) -> None:
    """
    Validate count distribution has reasonable shape for the counting system.

    Different counting systems have different expected distributions:
    - Balanced systems (Hi-Lo, Hi-Opt, Halves): Should center near 0
    - Unbalanced systems (KO, REKO, Red Seven): Should center near key count

    This validation checks basic statistical properties rather than chi-square test
    (which would require precise expected distributions for each system/penetration combo).

    Checks:
    1. Mean count is reasonable for system type
    2. Standard deviation is reasonable (not too flat, not too spiky)
    3. Distribution is continuous (no massive gaps)
    """
    count_histogram = data.get("count_histogram", {})

    if not count_histogram:
        return

    # Get counting system info
    counting = data.get("counting", {})
    system = counting.get("label", "")

    # Skip for no-counting strategies
    if "No Counting" in system or not system:
        return

    # Determine which dimension to analyze (RC or TC)
    # Prefer RC_per_deck for balanced systems if available, otherwise RC
    if "Hi-Lo" in system or "Hi-Opt" in system or "Halves" in system:
        # Balanced systems - prefer per-deck normalization
        count_data = count_histogram.get("RC_per_deck") or count_histogram.get("RC")
        dimension = "RC_per_deck" if "RC_per_deck" in count_histogram else "RC"
        system_type = "balanced"
    else:
        # Unbalanced systems - use running count
        count_data = count_histogram.get("RC")
        dimension = "RC"
        system_type = "unbalanced"

    if not count_data:
        return

    # Calculate statistics
    total_rounds = sum(count_data.values())
    if total_rounds == 0:
        return

    # Calculate mean
    sum_count_freq = sum(int(k) * v for k, v in count_data.items())
    mean_count = sum_count_freq / total_rounds

    # Calculate standard deviation
    sum_sq_deviation = sum((int(k) - mean_count) ** 2 * v for k, v in count_data.items())
    variance = sum_sq_deviation / total_rounds
    std_dev = variance ** 0.5

    # Validate mean for system type
    if system_type == "balanced":
        # Balanced systems should average near 0 (within ±2)
        if abs(mean_count) > 2.0:
            warnings.append(
                f"W11: balanced counting system '{system}' has mean {dimension}={mean_count:.2f}, "
                f"expected near 0 (within ±2.0)"
            )
    else:
        # Unbalanced systems (KO, REKO) drift positive
        # KO key count is typically +4, so mean should be in range [-2, +8]
        if mean_count < -3.0 or mean_count > 10.0:
            warnings.append(
                f"W11: unbalanced counting system '{system}' has mean {dimension}={mean_count:.2f}, "
                f"expected in range [-3, +10] for typical unbalanced systems"
            )

    # Validate standard deviation is reasonable
    # SD should be roughly 2-6 for typical 75% penetration
    if std_dev < 1.5:
        warnings.append(
            f"W11: count distribution has very low std dev ({std_dev:.2f}), "
            f"suggesting insufficient count variation or shallow penetration"
        )
    elif std_dev > 12.0:
        warnings.append(
            f"W11: count distribution has very high std dev ({std_dev:.2f}), "
            f"suggesting possible counting bug or extreme penetration"
        )


def validate_penetration_effects(data: Dict, warnings: List[str]) -> None:
    """
    Validate penetration depth effects on count distribution.

    Deeper penetration should lead to:
    1. Wider count swings (higher variance in final RC at shuffle)
    2. More extreme count values observed

    This uses shoe_summaries data to analyze per-shoe count behavior.
    """
    # Skip for non-counting strategies
    counting = data.get("counting", {})
    system = counting.get("label", "")
    if "No Counting" in system or not system:
        return

    shoe_summaries = data.get("shoe_summaries", [])

    if not shoe_summaries or len(shoe_summaries) < 100:
        return  # Need sufficient shoes for statistical analysis

    rules = data.get("rules", {})
    penetration = rules.get("penetration", 0.75)  # Default 75%

    # Calculate RC ranges per shoe (end - start)
    rc_ranges = [shoe['rc_end'] - shoe['rc_start'] for shoe in shoe_summaries if 'rc_end' in shoe and 'rc_start' in shoe]

    if not rc_ranges:
        return

    # Calculate statistics
    import statistics
    mean_range = statistics.mean(rc_ranges)
    stdev_range = statistics.stdev(rc_ranges) if len(rc_ranges) > 1 else 0

    # Expected range increases with penetration
    # At 50% penetration: expect mean range ~10-15
    # At 75% penetration: expect mean range ~15-25
    # At 83% penetration: expect mean range ~20-30

    # Calculate expected range based on penetration
    # Rough formula: mean_range ≈ 15 + (penetration - 0.75) * 40
    expected_min = 10 + (penetration - 0.75) * 30
    expected_max = 25 + (penetration - 0.75) * 50

    if mean_range < expected_min:
        warnings.append(
            f"W12: mean RC range per shoe ({mean_range:.1f}) is lower than expected "
            f"for {penetration*100:.0f}% penetration (expected ≥{expected_min:.1f}), "
            f"suggesting insufficient penetration or count compression"
        )
    elif mean_range > expected_max:
        warnings.append(
            f"W12: mean RC range per shoe ({mean_range:.1f}) is higher than expected "
            f"for {penetration*100:.0f}% penetration (expected ≤{expected_max:.1f}), "
            f"suggesting deeper-than-configured penetration or count inflation"
        )

    # Validate standard deviation is reasonable (should be ~20-40% of mean)
    if stdev_range > 0:
        cv = stdev_range / mean_range  # Coefficient of variation
        if cv < 0.15:
            warnings.append(
                f"W12: RC range std dev ({stdev_range:.1f}) is unusually low relative to mean ({mean_range:.1f}), "
                f"CV={cv:.2f} < 0.15, suggesting insufficient randomness in shuffle/penetration"
            )
        elif cv > 0.60:
            warnings.append(
                f"W12: RC range std dev ({stdev_range:.1f}) is unusually high relative to mean ({mean_range:.1f}), "
                f"CV={cv:.2f} > 0.60, suggesting excessive variance in penetration"
            )


def validate_split_hand_outcomes(data: Dict, errors: List[str], warnings: List[str]) -> None:
    """
    Item #17: Multi-Hand EV (splits + DAS) - Validate split hand outcome tracking.

    Checks:
    - Hands accounting: hand_wins + hand_losses + hand_pushes == split_hands_total
    - DAS hands: hands_doubled should be > 0 for favorable DAS situations (e.g., P88v6, P99v7)
    - EV sanity: net_units / split_hands_total should be within reasonable bounds
    """
    split_outcomes = data.get("split_hand_outcomes")
    if not split_outcomes:
        # Not an error - split hand outcomes are optional telemetry
        return

    rules = data.get("rules", {})
    das = rules.get("das", False)

    for situation, outcome in split_outcomes.items():
        split_events = outcome.get("split_events", 0)
        split_hands_total = outcome.get("split_hands_total", 0)
        hands_doubled = outcome.get("hands_doubled", 0)
        hand_wins = outcome.get("hand_wins", 0)
        hand_losses = outcome.get("hand_losses", 0)
        hand_pushes = outcome.get("hand_pushes", 0)
        net_units = outcome.get("net_units", 0)

        # Check 1: Hands accounting
        total_outcomes = hand_wins + hand_losses + hand_pushes
        if total_outcomes != split_hands_total:
            errors.append(
                f"E21: Split hand accounting mismatch for {situation}: "
                f"wins({hand_wins}) + losses({hand_losses}) + pushes({hand_pushes}) = {total_outcomes} "
                f"!= split_hands_total({split_hands_total})"
            )

        # Check 2: Split events should produce at least 2x hands (can be more with resplits)
        min_expected_hands = split_events * 2
        if split_hands_total < min_expected_hands:
            errors.append(
                f"E22: Split hands total too low for {situation}: "
                f"split_hands_total({split_hands_total}) < split_events({split_events}) * 2 = {min_expected_hands}"
            )
        # If significantly more hands than events * 2, it indicates resplits occurred (expected for 22, 33, 66, 77, 88, 99, AA)
        elif split_hands_total > min_expected_hands * 1.5 and split_events >= 20:
            resplit_situations = {"P22", "P33", "P66", "P77", "P88", "P99", "PAA"}
            situation_rank = situation[:3]  # e.g., "P88" from "P88v6"
            if situation_rank not in resplit_situations:
                warnings.append(
                    f"W15: Unexpected resplits for {situation}: "
                    f"split_hands_total({split_hands_total}) >> split_events({split_events}) * 2 = {min_expected_hands}"
                )

        # Check 3: Reasonable sample size for warnings
        if split_events < 10:
            continue  # Skip detailed checks for small samples

        # Check 4: DAS usage for favorable situations (only if DAS enabled)
        if das and split_events >= 20:
            # Favorable DAS situations: 88v2-7, 99v2-9, 33v2-7
            favorable_situations = {
                "P88v2", "P88v3", "P88v4", "P88v5", "P88v6", "P88v7",
                "P99v2", "P99v3", "P99v4", "P99v5", "P99v6", "P99v7", "P99v8", "P99v9",
                "P33v2", "P33v3", "P33v4", "P33v5", "P33v6", "P33v7",
            }
            if situation in favorable_situations and hands_doubled == 0:
                warnings.append(
                    f"W13: No DAS usage for {situation} despite {split_events} split events "
                    f"(DAS typically beneficial in this situation)"
                )

        # Check 5: EV per hand sanity
        if split_hands_total > 0:
            ev_per_hand = net_units / split_hands_total
            # Reasonable EV bounds: -3 to +3 units per hand
            # (most situations should be -1 to +1, but allow wider range for variance)
            if ev_per_hand < -3.0:
                warnings.append(
                    f"W14: Extreme negative EV for {situation}: {ev_per_hand:.2f} u/hand "
                    f"({net_units} units over {split_hands_total} hands)"
                )
            elif ev_per_hand > 3.0:
                warnings.append(
                    f"W14: Extreme positive EV for {situation}: {ev_per_hand:.2f} u/hand "
                    f"({net_units} units over {split_hands_total} hands)"
                )


def validate_risk_of_ruin(data: Dict, errors: List[str], warnings: List[str]) -> None:
    """
    V19: Validate Risk of Ruin calculation when bankroll is provided.

    Checks:
    - RoR is in valid range [0, 1]
    - RoR is present when positive EV + bankroll provided
    - RoR is null when negative EV
    """
    summary = data.get("summary", {})
    bankroll = summary.get("bankroll")

    if not bankroll or not isinstance(bankroll, dict):
        # No bankroll provided - skip RoR validation
        return

    ev_per_hand = summary.get("evPerHandUnits", 0)
    ror = bankroll.get("riskOfRuin")

    # If positive EV, RoR should exist
    if ev_per_hand > 0:
        if ror is None:
            warnings.append(
                f"W8: Positive EV ({ev_per_hand:+.6f}) but no Risk of Ruin calculated"
            )
            return

        # Validate RoR is in valid range
        if not (0.0 <= ror <= 1.0):
            errors.append(
                f"V19: Risk of Ruin {ror:.6f} out of valid range [0.0, 1.0]"
            )
    else:
        # Negative EV - RoR should be null or not present
        if ror is not None:
            warnings.append(
                f"W8: Negative EV ({ev_per_hand:+.6f}) but Risk of Ruin calculated ({ror:.6f})"
            )


def validate_bankroll_sizing(data: Dict, errors: List[str]) -> None:
    """
    V20: Validate bankroll sizing recommendations when bankroll is NOT provided.

    Checks:
    - Sizing recommendations exist when positive EV + no bankroll
    - Ordering: 1% RoR > 5% RoR > 10% RoR > 25% RoR
    - All values are positive integers
    """
    summary = data.get("summary", {})
    bankroll = summary.get("bankroll")
    sizing = summary.get("bankrollRecommendations")

    # Skip if bankroll was provided
    if bankroll:
        return

    ev_per_hand = summary.get("evPerHandUnits", 0)

    # If positive EV and no bankroll, sizing should exist
    if ev_per_hand > 0:
        if not sizing:
            # Not an error - just means calculations weren't done
            return

        if not isinstance(sizing, dict):
            errors.append("V20: bankrollRecommendations must be an object")
            return

        # Check all required fields exist
        required_keys = ["ror_1pct", "ror_5pct", "ror_10pct", "ror_25pct"]
        missing = [k for k in required_keys if k not in sizing]
        if missing:
            errors.append(f"V20: bankrollRecommendations missing keys: {', '.join(missing)}")
            return

        # Extract values
        ror_1 = sizing["ror_1pct"]
        ror_5 = sizing["ror_5pct"]
        ror_10 = sizing["ror_10pct"]
        ror_25 = sizing["ror_25pct"]

        # Check all are positive
        for key, val in sizing.items():
            if val <= 0:
                errors.append(f"V20: bankrollRecommendations[{key}] must be positive, got {val}")

        # Check ordering: lower RoR requires larger bankroll
        # 1% RoR (safest) > 5% RoR > 10% RoR > 25% RoR (riskiest)
        if ror_1 <= ror_5:
            errors.append(
                f"V20: Bankroll sizing ordering wrong: ror_1pct ({ror_1}) should be > ror_5pct ({ror_5})"
            )
        if ror_5 <= ror_10:
            errors.append(
                f"V20: Bankroll sizing ordering wrong: ror_5pct ({ror_5}) should be > ror_10pct ({ror_10})"
            )
        if ror_10 <= ror_25:
            errors.append(
                f"V20: Bankroll sizing ordering wrong: ror_10pct ({ror_10}) should be > ror_25pct ({ror_25})"
            )


def validate_per_bucket_sd(data: Dict, warnings: List[str]) -> None:
    """
    Validate per-bucket standard deviation values are reasonable.

    W16: Per-bucket SD validation

    Checks:
      1. SD must be positive (not zero, not negative)
      2. SD should scale with bet size (higher bets = higher SD)
      3. SD should be in plausible range (0.5 to 5.0 for typical bet spreads)

    Expected SD behavior:
      - Base SD per hand (flat betting) ≈ 1.10-1.18
      - SD scales linearly with bet size: SD(bet=N) ≈ N × base_SD
      - Example: 5-unit bet should have SD ≈ 5.5-5.9

    Note: This check only validates buckets with sufficient sample size (≥100 hands).
    """
    ev_by_bucket = data.get("evByBucket", [])

    if not ev_by_bucket:
        # If evByBucket is missing, skip validation
        return

    issues = []

    for bucket_data in ev_by_bucket:
        bucket = bucket_data.get("bucket")
        hands_total = bucket_data.get("handsTotal", 0)
        sd_per_hand = bucket_data.get("sdPerHandUnits")
        avg_bet = bucket_data.get("avgBetUnits", 1.0)

        # Only validate buckets with sufficient sample size
        if hands_total < 100:
            continue

        # Check 1: SD must exist
        if sd_per_hand is None:
            # Legacy results may not include per-bucket SD. Treat W16 as N/A.
            return

        # Check 2: SD must be positive
        if sd_per_hand <= 0:
            issues.append(f"bucket {bucket}: invalid SD={sd_per_hand:.4f} (must be positive)")
            continue

        # Check 3: SD should be in plausible range
        # Base SD is ~1.15, so with bet size, expected SD ≈ bet_size × 1.15
        # Allow generous bounds: 0.8 to 2.0 × bet_size
        expected_sd_min = avg_bet * 0.8
        expected_sd_max = avg_bet * 2.0

        if not (expected_sd_min <= sd_per_hand <= expected_sd_max):
            issues.append(
                f"bucket {bucket}: SD={sd_per_hand:.4f} outside plausible range "
                f"[{expected_sd_min:.2f}, {expected_sd_max:.2f}] for avg_bet={avg_bet:.2f} "
                f"(hands={hands_total})"
            )

    if issues:
        warnings.append(f"W16: Per-bucket SD validation issues: {'; '.join(issues)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify lite simulator accuracy telemetry invariants")
    parser.add_argument("result_json", help="Path to simulator output JSON")
    args = parser.parse_args()

    data = load_json(args.result_json)
    errors: List[str] = []
    warnings: List[str] = []

    validate_sd(data, errors)
    validate_dealer_upcards(data, errors)
    validate_dealer_upcard_distribution_full(data, warnings)
    validate_histograms(data, errors)
    validate_monotonicity(data, errors)
    validate_monotonicity_statistical(data, warnings)
    validate_decision_taps(data, errors)
    validate_first_decision_map(data, errors, warnings)
    validate_compositional_deviation_telemetry(data, warnings)
    validate_bet_trace(data, errors)
    validate_units_guard(data, errors)
    validate_blackjack_frequency(data, errors)
    validate_insurance_offered(data, errors)
    validate_pair_frequency(data, errors)
    validate_pair_rank_distribution(data, warnings)
    validate_dealer_upcard_when_pair(data, warnings)
    validate_win_loss_push_rates(data, errors, warnings)
    validate_double_frequency(data, warnings)
    validate_surrender_frequency(data, errors, warnings)
    validate_insurance_count_correlation(data, warnings)
    validate_ev_per_hand(data, warnings)
    validate_per_bucket_sd(data, warnings)
    validate_hand_accounting(data, errors)
    validate_split_accounting(data, errors)
    validate_split_depth_histogram(data, errors, warnings)
    validate_split_hand_outcomes(data, errors, warnings)
    validate_insurance_profitability_by_count(data, warnings)
    validate_count_distribution_shape(data, warnings)
    validate_penetration_effects(data, warnings)
    validate_risk_of_ruin(data, errors, warnings)
    validate_bankroll_sizing(data, errors)
    append_context_warnings(data, warnings)

    # Check if there are any A6/W9 monotonicity errors/warnings
    has_monotonicity_issues = any(("A6:" in item or "W9:" in item) for item in [*errors, *warnings])

    if errors:
        print("Telemetry verification failed:")
        for err in errors:
            print(f" - {err}")
        if warnings:
            print("Telemetry verification warnings:")
            for warn in warnings:
                print(f" - {warn}")

        # Add documentation pointer for monotonicity issues
        if has_monotonicity_issues:
            # Determine appropriate documentation based on counting system and deck count
            counting = data.get("counting", {})
            system = counting.get("system", "")
            rules = data.get("rules", {})
            decks = rules.get("decks", 6)

            # Check if Hi-Lo 6D (specific known issue)
            if "Hi-Lo" in system and decks == 6:
                print("\nℹ️  Note: A6/W9 monotonicity violations in 6D Hi-Lo games are a known, isolated")
                print("   phenomenon at TC 8→9. This has been validated with 5 billion hands across")
                print("   multiple seeds and is specific to 6-deck composition effects at extreme counts.")
                print("   Impact: 0.14% of hands, still 34.6% EV, negligible effect on long-term results.")
                print("   See the project validation notes.")
            # Check if unbalanced system (KO/REKO)
            elif "KO" in system or "REKO" in system or "Red Seven" in system:
                print("\nℹ️  Note: A6/W9 monotonicity violations are a known issue with unbalanced counting")
                print("   systems (KO/REKO) in multi-deck games. This occurs because unbalanced systems")
                print("   use running count without deck adjustment, causing overbetting at deep penetration.")
                print("   See the project validation notes.")
                print("   Section: 'KO High Count Monotonicity Violation & TKO Fix'")
            else:
                # Generic message for other systems
                print("\nℹ️  Note: Monotonicity violations may occur at extreme counts due to")
                print("   composition-dependent effects or system-specific characteristics.")
                print("   See the project validation notes.")

        return 1

    if warnings:
        print("Telemetry verification warnings:")
        for warn in warnings:
            print(f" - {warn}")

        # Add documentation pointer for monotonicity issues
        if has_monotonicity_issues:
            # Determine appropriate documentation based on counting system and deck count
            counting = data.get("counting", {})
            system = counting.get("system", "")
            rules = data.get("rules", {})
            decks = rules.get("decks", 6)

            # Check if Hi-Lo 6D (specific known issue)
            if "Hi-Lo" in system and decks == 6:
                print("\nℹ️  Note: A6/W9 monotonicity violations in 6D Hi-Lo games are a known, isolated")
                print("   phenomenon at TC 8→9. This has been validated with 5 billion hands across")
                print("   multiple seeds and is specific to 6-deck composition effects at extreme counts.")
                print("   Impact: 0.14% of hands, still 34.6% EV, negligible effect on long-term results.")
                print("   See the project validation notes.")
            # Check if unbalanced system (KO/REKO)
            elif "KO" in system or "REKO" in system or "Red Seven" in system:
                print("\nℹ️  Note: A6/W9 monotonicity violations are a known issue with unbalanced counting")
                print("   systems (KO/REKO) in multi-deck games. This occurs because unbalanced systems")
                print("   use running count without deck adjustment, causing overbetting at deep penetration.")
                print("   See the project validation notes.")
                print("   Section: 'KO High Count Monotonicity Violation & TKO Fix'")
            else:
                # Generic message for other systems
                print("\nℹ️  Note: Monotonicity violations may occur at extreme counts due to")
                print("   composition-dependent effects or system-specific characteristics.")
                print("   See the project validation notes.")

    print("Telemetry verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
