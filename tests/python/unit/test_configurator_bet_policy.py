#!/usr/bin/env python3
"""Tests for manifest bet_policy emission with current configurator API."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_PYTHON = REPO_ROOT / "src" / "python"
sys.path.insert(0, str(SRC_PYTHON))

import configurator.configurator as configurator


def _base_opts() -> dict:
    return {
        "decks": 6,
        "dealer_hits_soft_17": True,
        "double_on_any_two": False,
        "double_after_split": False,
        "resplit_aces": True,
        "max_splits": 4,
        "surrender_allowed": True,
        "dealer_peek_mode": "A_or_T",
        "penetration_pct": 0.75,
        "unit_size": 1.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "burn_cards": 0,
        "tc_divisor_mode": "half_deck",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }


def _base_counting_doc() -> dict:
    return {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "starting_count_by_decks": {"6": 0},
        "card_values": {"A": -1, "T": -1, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
        "insurance": {"rule": "tc>=", "threshold": 3},
    }


def _base_provenance() -> dict:
    return {
        "counting_key": "hilo",
        "choice": {"kind": "strategy", "key": "flat_betting", "entry_policy": None, "deviations": None},
        "play_policy_source": "authored",
        "rules_code": "H17_D10_NDAS_RSA_mS4_LS_PEEK",
    }


def test_load_policies():
    """Test that load_policies function works and loads from the new policy directory"""
    policies = configurator.load_policies()

    # Should have some policies loaded
    assert isinstance(policies, dict)
    assert len(policies) > 0

    # Should have flat_betting
    assert "flat_betting" in policies
    flat_policy = policies["flat_betting"]
    assert flat_policy["mode"] == "flat"
    assert flat_policy["base_units"] == 1

    # Should have one_three_two_six
    assert "one_three_two_six" in policies
    progression_policy = policies["one_three_two_six"]
    assert progression_policy["mode"] == "progression"
    assert progression_policy["steps_units"] == [1, 3, 2, 6]


def test_build_manifest_emits_authored_bet_policy():
    """Test that building a manifest with a non-counting strategy emits authored bet_policy"""

    # Load policies and select flat betting
    policies = configurator.load_policies()
    selection = {"strategy": policies["flat_betting"]}
    manifest = configurator.build_manifest(
        _base_opts(),
        _base_counting_doc(),
        selection,
        play_policy_map={},
        provenance=_base_provenance(),
        deviations_key="",
    )

    # Check that bet_policy exists and is authored format
    assert "bet_policy" in manifest["policies"]
    bet_policy = manifest["policies"]["bet_policy"]

    # Should be authored format (has version, mode, etc)
    assert bet_policy["version"] == "v1"
    assert bet_policy["mode"] == "flat"
    assert bet_policy["key"] == "flat_betting"
    assert bet_policy["base_units"] == 1
    assert "table_limits" in bet_policy

    # Should NOT have betting_strategy
    assert "betting_strategy" not in manifest["policies"]


def test_build_manifest_prevents_mixing():
    """Test that mixing spreads and strategies raises an error"""
    spreads = configurator.load_spreads()
    policies = configurator.load_policies()

    # Mock selection with both spread and strategy
    selection = {"spread": next(iter(spreads.values())), "strategy": policies["flat_betting"]}

    with pytest.raises(ValueError, match="Cannot mix betting modes"):
        configurator.build_manifest(
            _base_opts(),
            _base_counting_doc(),
            selection,
            play_policy_map={},
            provenance=_base_provenance(),
            deviations_key="",
        )


def test_build_manifest_counting_still_works():
    """Test that counting spreads still work and emit count-based bet_policy"""
    # Select a canonical single-axis TC spread by key. Picking
    # next(iter(spreads)) is filesystem-enumeration-order dependent and can
    # land on a multi-axis spread, whose 1D bet_policy projection is empty
    # by design (see test_build_manifest_multi_axis_spread_uses_bvm).
    spreads = configurator.load_spreads()
    assert "hilo_1_to_12" in spreads
    spread_doc = spreads["hilo_1_to_12"]
    assert not configurator._spread_has_multi_axis_tier(spread_doc.get("tiers", []))
    selection = {"spread": spread_doc}

    manifest = configurator.build_manifest(
        _base_opts(),
        _base_counting_doc(),
        selection,
        play_policy_map={},
        provenance=_base_provenance(),
        deviations_key="",
    )

    # Check that bet_policy exists and is count-based format
    assert "bet_policy" in manifest["policies"]
    bet_policy = manifest["policies"]["bet_policy"]

    # Should be count-based format (has range keys like "-1000000..0")
    assert isinstance(bet_policy, dict)
    range_keys = [k for k in bet_policy.keys() if ".." in k]
    assert len(range_keys) > 0, f"Expected range keys in bet_policy, got: {list(bet_policy.keys())}"

    # Should NOT have betting_strategy
    assert "betting_strategy" not in manifest["policies"]


def test_build_manifest_multi_axis_spread_uses_bvm():
    """Multi-axis spreads emit an empty 1D bet_policy projection by design;
    the betting logic lives entirely in the bucket_spread BVM."""
    spreads = configurator.load_spreads()
    multi_axis_keys = sorted(
        k for k, v in spreads.items()
        if configurator._spread_has_multi_axis_tier(v.get("tiers", []))
    )
    if not multi_axis_keys:
        pytest.skip("no multi-axis spreads in data/rules/betting/spreads")
    spread_doc = spreads[multi_axis_keys[0]]

    manifest = configurator.build_manifest(
        _base_opts(),
        _base_counting_doc(),
        {"spread": spread_doc},
        play_policy_map={},
        provenance=_base_provenance(),
        deviations_key="",
    )

    # The legacy 1D projection cannot represent multi-axis tiers and is
    # intentionally empty (build_bet_policy_from_spread).
    assert manifest["policies"]["bet_policy"] == {}

    # The BVM carries the full betting logic.
    bvm = manifest["betting"]["policy_vm"]
    assert bvm["kind"] == "bucket_spread"
    assert len(bvm["bucket_spread"]["predicate_buckets"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
