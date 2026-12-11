from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "integration" / "verify_accuracy_metrics.py"
)
SPEC = importlib.util.spec_from_file_location("verify_accuracy_metrics", MODULE_PATH)
VERIFY = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(VERIFY)


def strict_monotonicity_fixture() -> dict:
    return {
        "counting": {
            "system": "Synthetic Strict Count",
            "validation": {"ev_monotonicity": {"mode": "strict"}},
        },
        "evByBucket": [
            {"bucket": 2, "rounds": 100000, "evPerHandUnits": 0.05},
            {"bucket": 3, "rounds": 100000, "evPerHandUnits": 0.02},
        ],
        "ev_monotonicity": {
            "min_rounds_per_bin": 50000,
            "region_min_bin": 2,
        },
        "betting": {},
    }


def depth_stratified_fixture() -> dict:
    data = strict_monotonicity_fixture()
    data["counting"] = {
        "system": "Ace-Ten Front (synthetic)",
        "validation": {
            "ev_monotonicity": {
                "mode": "depth_stratified",
                "note": "Aggregate EV ordering requires penetration stratification.",
            }
        },
    }
    return data


def selective_sample_fixture() -> dict:
    return {
        "counting": {"system": "Selective sample"},
        "betting": {
            "wonging": {
                "rounds_played": 100,
                "total_rounds": 120,
                "rounds_sat_out": 20,
            }
        },
        "dealer_upcard_histogram": {"A": 20, "T": 40, "2": 40},
        "counters": {"blackjacks": 20},
        "round_level": {
            "rounds_total": 100,
            "initial_pairs_total": 20,
            "initial_pairs_by_rank": {"A": 10, "T": 10},
        },
        "rules": {"decks": 6},
    }


def test_strict_monotonicity_still_raises_a6() -> None:
    errors: list[str] = []
    VERIFY.validate_monotonicity(strict_monotonicity_fixture(), errors)
    assert errors and errors[0].startswith("A6:")


def test_depth_stratified_monotonicity_skips_a6_and_w9() -> None:
    errors: list[str] = []
    warnings: list[str] = []
    data = depth_stratified_fixture()
    VERIFY.validate_monotonicity(data, errors)
    VERIFY.validate_monotonicity_statistical(data, warnings)
    VERIFY.append_context_warnings(data, warnings)
    assert errors == []
    assert not any(item.startswith("W9:") for item in warnings)
    assert any(item.startswith("W21:") for item in warnings)


def test_selective_sample_skips_unconditional_distribution_errors() -> None:
    data = selective_sample_fixture()
    errors: list[str] = []
    warnings: list[str] = []
    VERIFY.validate_dealer_upcards(data, errors)
    VERIFY.validate_blackjack_frequency(data, errors)
    VERIFY.validate_pair_frequency(data, errors)
    VERIFY.validate_pair_rank_distribution(data, warnings)
    VERIFY.append_context_warnings(data, warnings)
    assert errors == []
    assert any(item.startswith("W20:") for item in warnings)


def test_build_deviation_state_rules_excludes_compositional_packs() -> None:
    data = {
        "deviation_stack_keys": ["rule_of_45", "dr_pepper"],
        "counting": {"bucket_name": "TC"},
        "count_histogram_meta": {"dimensions": ["TC"]},
        "count_histogram": {"TC": {"0": 1000}},
    }

    rules_by_state, bucket_kind, count_hist = VERIFY.build_deviation_state_rules(data)

    assert rules_by_state == {}
    assert bucket_kind is None
    assert count_hist is None


def test_compositional_deviation_telemetry_warns_when_missing() -> None:
    data = {
        "deviation_stack_keys": ["rule_of_45"],
        "counters": {"deviation_counters": {}},
    }
    warnings: list[str] = []

    VERIFY.validate_compositional_deviation_telemetry(data, warnings)

    assert any(item.startswith("W1C:") for item in warnings)


def test_compositional_deviation_telemetry_passes_when_present() -> None:
    data = {
        "deviation_stack_keys": ["rule_of_45", "dr_pepper"],
        "counters": {
            "deviation_counters": {
                "rule_of_45/H16_vT": 12,
                "dr_pepper/H12_v4": 4,
            }
        },
    }
    warnings: list[str] = []

    VERIFY.validate_compositional_deviation_telemetry(data, warnings)

    assert warnings == []
