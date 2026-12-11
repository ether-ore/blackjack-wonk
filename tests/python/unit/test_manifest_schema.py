#!/usr/bin/env python3
"""
Test the manifest JSON schema validation, particularly the bet_policy field
and the validation rule preventing counting spread + bet_policy mixing.
"""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import validate, ValidationError

# Load the manifest schema
REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = REPO_ROOT / "src" / "python" / "configurator" / "schemas" / "manifest.v1.json"


def load_schema():
    with open(SCHEMA_PATH, "r") as f:
        return json.load(f)


def test_schema_loads():
    """Basic test that schema file loads correctly"""
    schema = load_schema()
    assert schema["title"] == "Blackjack Manifest (v1)"
    assert schema["type"] == "object"


# Test data - minimal valid manifest
VALID_BASE_MANIFEST = {
    "manifest_version": "2025-09-authoring",
    "generated_at": "2025-01-01T00:00:00Z",
    "environment": {
        "ruleset": {
            "decks": 6,
            "dealer_hits_soft_17": True,
            "double_on_any_two": False,
            "double_after_split": False,
            "resplit_aces": True,
            "max_splits": 1,
            "surrender_allowed": True,
            "dealer_peek_mode": "none",
            "penetration_pct": 0.5,
        },
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    },
    "counting": {
        "system": "Hi-Lo",
        "key": "hilo",
        "balanced": True,
        "uses_true_count": True,
        "card_values": {
            "A": -1,
            "K": -1,
            "Q": -1,
            "J": -1,
            "T": -1,
            "9": 0,
            "8": 0,
            "7": 0,
            "6": 1,
            "5": 1,
            "4": 1,
            "3": 1,
            "2": 1,
        },
        "key_count_by_decks": {},
        "starting_count": 0,
        "bucketing": {"name": "RC", "range": {"min": -40, "max": 40}},
        "insurance": {"rule": "rc>=", "threshold": 3},
        "uses_custom_tc_formula": False,
        "has_card_trackers": False,
    },
    "betting": {"unit_size": 1.0, "table_min_units": 1, "table_max_units": 100},
    "payouts": {"blackjack": 1.5, "normal": 1.0, "insurance": 2.0},
    "policies": {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {"0..0": 1},
        "insurance_policy": {},
    },
    "bucketing": {"name": "RC", "range": {"min": -40, "max": 40}},
    "presim": {"hand_value_table": [[0, 0]], "card_tag_array": [0]},
    "meta": {},
    "sim_hash": "test_sim_hash",
    "manifest_id": "test_manifest_id",
}


def test_valid_manifest_no_bet_policy():
    """Test that a basic manifest with required bet_policy validates"""
    schema = load_schema()
    validate(VALID_BASE_MANIFEST, schema)  # Should not raise


def test_valid_manifest_count_based_bet_policy():
    """Test manifest with count-based bet_policy (current system)"""
    schema = load_schema()
    manifest = VALID_BASE_MANIFEST.copy()
    manifest["policies"] = {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {"-1000000..0": 1, "1..1": 2, "2..2": 4, "3..3": 6, "4..1000000": 8},
        "insurance_policy": {},
    }
    validate(manifest, schema)  # Should not raise


def test_valid_manifest_authored_bet_policy_flat():
    """Test manifest with authored bet_policy (flat mode)"""
    schema = load_schema()
    manifest = VALID_BASE_MANIFEST.copy()
    manifest["policies"] = {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {
            "version": "v1",
            "mode": "flat",
            "name": "Flat Betting",
            "key": "flat_betting",
            "base_units": 1,
            "on_push": "no_change",
            "table_limits": {"min_units": 1, "max_units": 100},
        },
        "insurance_policy": {},
    }
    validate(manifest, schema)  # Should not raise


def test_invalid_prng_manifest_missing_shuffle_variant():
    """PRNG manifests must declare shuffle_prng_variant explicitly."""
    schema = load_schema()
    manifest = copy.deepcopy(VALID_BASE_MANIFEST)
    manifest["environment"]["random_source"] = {"type": "prng", "seed": 12345}
    with pytest.raises(ValidationError):
        validate(manifest, schema)


def test_valid_manifest_authored_bet_policy_progression():
    """Test manifest with authored bet_policy (progression mode)"""
    schema = load_schema()
    manifest = VALID_BASE_MANIFEST.copy()
    manifest["policies"] = {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {
            "version": "v1",
            "mode": "progression",
            "name": "1-3-2-6 Progression",
            "key": "one_three_two_six",
            "steps_units": [1, 3, 2, 6],
            "advance_on": "win",
            "reset_on_loss": True,
            "reset_on_series_complete": True,
            "on_push": "no_advance",
            "table_limits": {"min_units": 1, "max_units": 100},
        },
        "insurance_policy": {},
    }
    validate(manifest, schema)  # Should not raise


def test_valid_manifest_authored_bet_policy_state_machine():
    """Test manifest with authored bet_policy (state_machine mode)"""
    schema = load_schema()
    manifest = VALID_BASE_MANIFEST.copy()
    manifest["policies"] = {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {
            "version": "v1",
            "mode": "state_machine",
            "key": "clb_strategy",
            "name": "CLB Strategy",
            "on_push": "reset",
            "table_limits": {"min_units": 1, "max_units": 100},
            "rules": {
                "initial_state": "W1",
                "states": {
                    "W1": {"bet_multiplier": 1, "on_win": "W2", "on_loss": "L2"},
                    "L2": {"bet_multiplier": 2, "on_win": "W1", "on_loss": "L3"},
                    "L3": {"units": 3, "on_win": "W1", "on_loss": "W1"},
                },
                "track_total_loss": True,
                "reset_loss_on_win": True,
            },
        },
        "insurance_policy": {},
    }
    validate(manifest, schema)  # Should not raise


# Negative test cases


def test_invalid_authored_bet_policy_missing_steps():
    """Test that progression with empty steps_units fails"""
    schema = load_schema()
    manifest = VALID_BASE_MANIFEST.copy()
    manifest["policies"] = {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {
            "version": "v1",
            "mode": "progression",
            "name": "Bad Progression",
            "key": "bad_progression",
            "steps_units": [],  # Empty array should fail
            "advance_on": "win",
            "reset_on_loss": True,
            "reset_on_series_complete": True,
            "on_push": "no_advance",
            "table_limits": {"min_units": 1, "max_units": 100},
        },
        "insurance_policy": {},
    }
    with pytest.raises(ValidationError):
        validate(manifest, schema)


def test_invalid_authored_bet_policy_missing_initial_state():
    """Test that state_machine without initial_state fails"""
    schema = load_schema()
    manifest = VALID_BASE_MANIFEST.copy()
    manifest["policies"] = {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {
            "version": "v1",
            "mode": "state_machine",
            "key": "bad_state_machine",
            "name": "Bad State Machine",
            "on_push": "reset",
            "table_limits": {"min_units": 1, "max_units": 100},
            "rules": {
                # Missing initial_state
                "states": {"W1": {"bet_multiplier": 1, "on_win": "W1", "on_loss": "W1"}}
            },
        },
        "insurance_policy": {},
    }
    with pytest.raises(ValidationError):
        validate(manifest, schema)


def test_invalid_table_limits_min_greater_than_max():
    """Test that min_units > max_units fails"""
    schema = load_schema()
    manifest = VALID_BASE_MANIFEST.copy()
    manifest["policies"] = {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {
            "version": "v1",
            "mode": "flat",
            "name": "Bad Limits",
            "key": "bad_limits",
            "base_units": 1,
            "on_push": "no_change",
            "table_limits": {"min_units": 100, "max_units": 1},  # Greater than max
        },
        "insurance_policy": {},
    }
    # Note: JSON Schema can't validate this cross-field constraint,
    # but we should have it in our application validation
    # For now, this test documents the limitation
    validate(manifest, schema)  # This will pass, showing schema limitation


def test_invalid_mix_counting_and_authored_bet_policy():
    """Test that counting spread + authored bet_policy fails validation"""
    schema = load_schema()
    manifest = VALID_BASE_MANIFEST.copy()
    manifest["policies"] = {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "betting_strategy": {"some": "strategy"},  # Represents counting strategy
        "bet_policy": {
            "version": "v1",
            "mode": "flat",
            "name": "Flat Betting",
            "key": "flat_betting",
            "base_units": 1,
            "on_push": "no_change",
            "table_limits": {"min_units": 1, "max_units": 100},
        },
        "insurance_policy": {},
    }
    # This should fail - mixing counting + authored bet_policy
    with pytest.raises(ValidationError):
        validate(manifest, schema)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
