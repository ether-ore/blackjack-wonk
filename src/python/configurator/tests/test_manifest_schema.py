#!/usr/bin/env python3
"""
Validate the manifest JSON schema against the current manifest contract.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import ValidationError, validate

SCHEMA_PATH = Path(__file__).parent.parent / "schemas" / "manifest.v1.json"


def load_schema():
    with open(SCHEMA_PATH, "r") as f:
        return json.load(f)


def test_schema_loads():
    schema = load_schema()
    assert schema["title"] == "Blackjack Manifest (v1)"
    assert schema["type"] == "object"


VALID_BASE_MANIFEST = {
    "manifest_version": "2026-03-modern",
    "generated_at": "2026-03-23T00:00:00Z",
    "environment": {
        "ruleset": {
            "decks": 6,
            "dealer_hits_soft_17": False,
            "double_on_any_two": True,
            "double_after_split": True,
            "resplit_aces": True,
            "max_splits": 4,
            "surrender_allowed": True,
            "dealer_peek_mode": "A_or_T",
            "penetration_pct": 0.75,
            "burn_cards": 1,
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
        "insurance": {"rule": "index", "threshold": 3},
        "uses_custom_tc_formula": False,
        "has_card_trackers": False,
    },
    "betting": {"unit_size": 1.0, "table_min_units": 1, "table_max_units": 100},
    "payouts": {"blackjack": 1.5, "normal": 1.0, "insurance": 2.0},
    "policies": {
        "play_policy": {"H|5|D|2|C|0|F|base": "H"},
        "bet_policy": {"-1000000..0": 1, "1..1": 2, "2..2": 4, "3..1000000": 8},
        "insurance_policy": {"default": "never"},
    },
    "bucketing": {"name": "RC", "range": {"min": -40, "max": 40}},
    "presim": {"hand_value_table": [[4, 4], [21, 21]], "card_tag_array": [1, 0, -1]},
    "meta": {"manifest_kind": "test_fixture"},
    "sim_hash": "deadbeef",
    "manifest_id": "fixture-manifest",
}


def make_manifest():
    return copy.deepcopy(VALID_BASE_MANIFEST)


def test_valid_manifest_count_based_bet_policy():
    schema = load_schema()
    validate(make_manifest(), schema)


def test_invalid_manifest_missing_required_bet_policy():
    schema = load_schema()
    manifest = make_manifest()
    del manifest["policies"]["bet_policy"]
    with pytest.raises(ValidationError):
        validate(manifest, schema)


def test_valid_manifest_authored_bet_policy_flat():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "flat",
        "name": "Flat Betting",
        "key": "flat_betting",
        "base_units": 1,
        "on_push": "no_change",
        "table_limits": {"min_units": 1, "max_units": 100},
    }
    validate(manifest, schema)


def test_invalid_prng_manifest_missing_shuffle_variant():
    schema = load_schema()
    manifest = make_manifest()
    manifest["environment"]["random_source"] = {"type": "prng", "seed": 12345}
    with pytest.raises(ValidationError):
        validate(manifest, schema)


def test_valid_manifest_authored_bet_policy_progression_sequence():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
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
    }
    validate(manifest, schema)


def test_valid_manifest_authored_bet_policy_progression_martingale_variant():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "progression",
        "name": "Martingale",
        "key": "martingale",
        "base_units": 1,
        "multiplier_on_loss": 2.0,
        "max_steps": 12,
        "reset_on_win": True,
        "on_push": "repeat_last",
        "table_limits": {"min_units": 1, "max_units": 100},
    }
    validate(manifest, schema)


def test_valid_manifest_authored_bet_policy_progression_pct_variant():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "progression",
        "name": "Plus Fifty Percent",
        "key": "plus_fifty_percent",
        "base_units": 1,
        "increase_pct_on_win": 50,
        "cap_units": 100,
        "reset_on_loss": True,
        "on_push": "no_change",
        "rounding": "ceil_to_units",
        "table_limits": {"min_units": 1, "max_units": 100},
    }
    validate(manifest, schema)


def test_valid_manifest_authored_bet_policy_progression_labouchere_variant():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "progression",
        "name": "Labouchere",
        "key": "labouchere_strategy",
        "steps_units": [1, 2, 3, 4],
        "bet_rule": "first_plus_last",
        "on_win": "remove_first_and_last",
        "on_loss": "append_bet_to_end",
        "reset_when_sequence_empty": True,
        "max_sequence_length": 64,
        "unit_floor": 1,
        "rounding": "ceil_to_units",
        "table_limits": {"min_units": 1, "max_units": 100},
    }
    validate(manifest, schema)


def test_valid_manifest_authored_bet_policy_state_machine_with_parameters():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "state_machine",
        "key": "ace_five_wizofodds_1to32",
        "name": "Ace-Five Wizard of Odds 1-32",
        "description": "Count-based doubling strategy with a policy-local cap.",
        "source": "https://wizardofodds.com/games/blackjack/ace-five-count/",
        "compatible_strategy": "ace_five",
        "table_limits": {"min_units": 1, "max_units": 100},
        "rules": {
            "parameters": {"progression_cap_units": 32},
            "initial_state": "BETTING",
            "states": {
                "BETTING": {
                    "bet_multiplier": "wizofodds_doubler",
                    "on_win": "BETTING",
                    "on_loss": "BETTING",
                }
            },
            "special_calculations": {
                "wizofodds_doubler": {
                    "formula": "if(count <= 1, 1, min(previous_bet * 2 / betting_unit_size, progression_cap_units))",
                    "description": "Wizard of Odds Ace-Five doubling rule.",
                    "variables": {
                        "count": "current running count",
                        "progression_cap_units": "policy-local spread cap in units",
                    },
                }
            },
            "track_previous_bet": True,
            "count_based": True,
            "notes": ["Spread cap is a policy parameter, not the table max."],
        },
    }
    validate(manifest, schema)


def test_invalid_authored_bet_policy_missing_steps():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "progression",
        "name": "Bad Progression",
        "key": "bad_progression",
        "steps_units": [],
        "advance_on": "win",
        "reset_on_loss": True,
        "reset_on_series_complete": True,
        "on_push": "no_advance",
        "table_limits": {"min_units": 1, "max_units": 100},
    }
    with pytest.raises(ValidationError):
        validate(manifest, schema)


def test_invalid_authored_bet_policy_missing_initial_state():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "state_machine",
        "key": "bad_state_machine",
        "name": "Bad State Machine",
        "table_limits": {"min_units": 1, "max_units": 100},
        "rules": {
            "states": {"W1": {"bet_multiplier": 1, "on_win": "W1", "on_loss": "W1"}}
        },
    }
    with pytest.raises(ValidationError):
        validate(manifest, schema)


def test_invalid_table_limits_min_greater_than_max():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "flat",
        "name": "Bad Limits",
        "key": "bad_limits",
        "base_units": 1,
        "on_push": "no_change",
        "table_limits": {"min_units": 100, "max_units": 1},
    }
    validate(manifest, schema)


def test_invalid_mix_counting_and_authored_bet_policy():
    schema = load_schema()
    manifest = make_manifest()
    manifest["policies"]["betting_strategy"] = {"some": "strategy"}
    manifest["policies"]["bet_policy"] = {
        "version": "v1",
        "mode": "flat",
        "name": "Flat Betting",
        "key": "flat_betting",
        "base_units": 1,
        "on_push": "no_change",
        "table_limits": {"min_units": 1, "max_units": 100},
    }
    with pytest.raises(ValidationError):
        validate(manifest, schema)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
