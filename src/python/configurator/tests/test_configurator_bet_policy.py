#!/usr/bin/env python3
"""
Test configurator changes for bet_policy emission
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configurator import configurator


def make_opts():
    return {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": True,
        "max_splits": 4,
        "surrender_allowed": True,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 1.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "penetration_pct": 75.0,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }


def make_provenance():
    return {"counting_key": "hilo", "choice": {"kind": None, "key": None}}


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
    opts = make_opts()
    counting_doc = configurator.load_counting_defs()["hilo"]
    policies = configurator.load_policies()
    selection = {"strategy": policies["flat_betting"]}
    manifest = configurator.build_manifest(opts, counting_doc, selection, {}, make_provenance(), "")

    assert "bet_policy" in manifest["policies"]
    bet_policy = manifest["policies"]["bet_policy"]
    assert bet_policy["version"] == "v1"
    assert bet_policy["mode"] == "flat"
    assert bet_policy["key"] == "flat_betting"
    assert bet_policy["base_units"] == 1
    assert "table_limits" in bet_policy
    assert "betting_strategy" not in manifest["policies"]


def test_build_manifest_prevents_mixing():
    """Test that mixing spreads and strategies raises an error"""
    opts = make_opts()
    counting_doc = configurator.load_counting_defs()["hilo"]
    spreads = configurator.load_spreads()
    policies = configurator.load_policies()
    selection = {"spread": next(iter(spreads.values())), "strategy": policies["flat_betting"]}

    with pytest.raises(ValueError, match="Cannot mix betting modes"):
        configurator.build_manifest(opts, counting_doc, selection, {}, make_provenance(), "")


def test_build_manifest_counting_still_works():
    """Test that counting spreads still work and emit count-based bet_policy"""
    opts = make_opts()
    counting_doc = configurator.load_counting_defs()["hilo"]
    spreads = configurator.load_spreads()
    spread_key = next(iter(spreads.keys()))
    selection = {"spread": spreads[spread_key]}

    manifest = configurator.build_manifest(opts, counting_doc, selection, {}, make_provenance(), "")

    assert "bet_policy" in manifest["policies"]
    bet_policy = manifest["policies"]["bet_policy"]
    assert isinstance(bet_policy, dict)
    range_keys = [k for k in bet_policy.keys() if ".." in k]
    assert len(range_keys) > 0, f"Expected range keys in bet_policy, got: {list(bet_policy.keys())}"
    assert "betting_strategy" not in manifest["policies"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
