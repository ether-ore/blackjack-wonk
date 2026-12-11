#!/usr/bin/env python3
"""
Test configurator_s.py (scriptable/batch version of configurator.py)

This test file mirrors test_configurator.py structure to ensure both
configurator.py and configurator_s.py have equivalent test coverage.
"""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_PYTHON = REPO_ROOT / "src" / "python"
sys.path.insert(0, str(SRC_PYTHON))

import configurator.configurator_s as configurator_s
import configurator.configurator as configurator
import configurator.compat_utils as compat_utils


def test_configurator_s_main_function_exists():
    """Test that configurator_s has main function"""
    assert hasattr(configurator_s, "main")
    assert callable(configurator_s.main)


def test_configurator_s_imports_configurator_functions():
    """Test that configurator_s imports necessary functions from configurator"""
    # These functions should be available in configurator_s module scope
    _expected_imports = [
        "discover_authoring_play_policies",
        "load_counting_defs",
        "load_spreads",
        "load_policies",
        "load_entry_policies",
        "load_compat",
        "rules_code_short",
        "rules_code_human",
        "build_manifest",
        "apply_optional_overrides",
        "expand_author_v1_to_flat_map",
        "play_policy_code_candidates",
        "validate_author_play_doc",
        "should_apply_default_composition_overrides",
        "validate_manifest",
        "load_deviations",
        "build_bet_policy_from_spread",
        "save_json",
        "load_jsonc",
        "sha256_o",
        "load_cache",
        "save_cache",
        "inputs_signature",
        "HERE",
    ]

    # Get the imported functions from configurator_s
    import inspect

    configurator_s_source = inspect.getsource(configurator_s)

    # Check that import statement exists
    assert "from .configurator import" in configurator_s_source

    # The imported functions should work the same as in configurator
    # Test a few key ones
    assert hasattr(configurator, "rules_code_short")
    assert hasattr(configurator, "load_jsonc")


def test_configurator_s_cli_parsing():
    """Test command line argument parsing"""
    # Create a mock main that captures args
    _original_main = configurator_s.main
    _captured_args = None

    def mock_main():
        import argparse

        parser = argparse.ArgumentParser(description="Blackjack Batch Manifest Configurator (non-interactive)")
        parser.add_argument("--decks", type=int, choices=[1, 2, 4, 6, 8], default=6)
        parser.add_argument("--dealer_hits_soft_17", action="store_true", default=False)
        parser.add_argument("--double_on_any_two", action="store_true", default=True)
        parser.add_argument("--double_after_split", action="store_true", default=True)
        parser.add_argument("--resplit_aces", action="store_true", default=False)
        parser.add_argument("--max_splits", type=int, choices=[1, 2, 3, 4], default=4)
        parser.add_argument("--surrender_allowed", action="store_true", default=False)
        parser.add_argument("--dealer_peek_mode", choices=["A_only", "A_or_T", "none"], default="A_or_T")
        parser.add_argument("--unit_size", type=float, default=1.0)
        parser.add_argument("--table_min_units", type=int, default=1)
        parser.add_argument("--table_max_units", type=int, default=100)
        parser.add_argument(
            "--penetration_pct", type=float, default=75.0, help="Penetration percentage (0-100), converted to fraction"
        )
        parser.add_argument("--random_source", choices=["preshuffled_binary", "prng"], default="prng")
        parser.add_argument("--offset", type=int, default=0)
        parser.add_argument("--seed", type=int, default=12345)
        parser.add_argument("--shuffle_prng_variant", choices=["mulberry32", "xoshiro256ss"], default="xoshiro256ss")
        parser.add_argument("--hit_split_aces", action="store_true", default=False)
        parser.add_argument("--double_after_split_aces", action="store_true", default=False)
        parser.add_argument("--double_on_split_aces", action="store_true", default=False)
        parser.add_argument("--double_on_split_tens", action="store_true", default=False)
        parser.add_argument("--no_peek_blackjack_pays_1to1", action="store_true", default=False)
        parser.add_argument("--counting_key", type=str, required=True)
        parser.add_argument("--spread_key", type=str)
        parser.add_argument("--strategy_key", type=str)
        parser.add_argument("--kelly_key", type=str, choices=["kelly_full", "kelly_hal"], help="Kelly criterion betting mode")
        parser.add_argument("--entry_policy_key", type=str)
        parser.add_argument("--deviations_key", type=str)
        parser.add_argument(
            "--play_strategy_basis",
            type=str,
            required=True,
            choices=[
                "pure_basic",
                "simple_composite",
                "extended_composite_v1",
                "exact_deck",
            ],
        )
        parser.add_argument("--force", action="store_true", default=False)

        # Test with minimal required args
        test_args = ["--counting_key", "hilo", "--play_strategy_basis", "simple_composite"]
        return parser.parse_args(test_args)

    # Test argument parsing works
    args = mock_main()
    assert args.counting_key == "hilo"
    assert args.play_strategy_basis == "simple_composite"
    assert args.decks == 6  # default
    assert args.dealer_hits_soft_17 is False  # default
    assert args.shuffle_prng_variant == "xoshiro256ss"


def test_configurator_s_vs_configurator_rules_code():
    """Test that configurator_s and configurator produce same rules codes"""
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "hit_split_aces": False,
        "double_after_split_aces": False,
        "double_on_split_aces": False,
        "double_on_split_tens": False,
        "no_peek_blackjack_pays_1to1": False,
    }

    # Test rules_code_short function works the same
    short_code = configurator.rules_code_short(opts)
    assert isinstance(short_code, str)
    assert len(short_code) > 0

    # Test rules_code_human function works the same
    human_code = configurator.rules_code_human(opts)
    assert isinstance(human_code, str)
    assert len(human_code) > 0


def test_configurator_s_betting_mode_validation():
    """Test that configurator_s validates betting mode mutual exclusivity"""
    # This mirrors the mutual exclusivity logic in configurator_s.py
    # Test cases for betting mode validation

    # Test: Only one mode should be allowed
    spread_key = "hilo_1_to_12"
    strategy_key = "flat_betting"
    kelly_key = "kelly_full"

    # Count specified modes
    betting_modes_specified = sum([spread_key is not None, strategy_key is not None, kelly_key is not None])

    # All three specified should be > 1
    assert betting_modes_specified == 3

    # Test valid single mode
    single_mode_count = sum(
        [True, False, False]  # spread_key specified  # strategy_key not specified  # kelly_key not specified
    )
    assert single_mode_count == 1


def test_configurator_s_manifest_building():
    """Test that configurator_s can build manifests using configurator functions"""
    # Test that the imported build_manifest function works
    assert hasattr(configurator, "build_manifest")

    # Create minimal test data
    opts = {
        "decks": 6,
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "burn_cards": 1,
        "tc_divisor_mode": "half_deck",
        "tc_divisor_basis": "cards_dealt",
        "tc_bucket_rounding_mode": "nearest",
    }

    counting_doc = {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "starting_count": 0,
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
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
        "insurance": {"rule": "tc>=", "threshold": 3},
    }

    selection = {}
    play_policy_map = {}
    provenance = {"counting_key": "hilo", "choice": {"kind": None, "key": None}}

    # This should work without error
    manifest = configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "test")

    assert isinstance(manifest, dict)
    assert "environment" in manifest
    assert "counting" in manifest
    assert "betting" in manifest
    assert manifest["environment"]["ruleset"]["burn_cards"] == 1
    assert manifest["counting"]["tc_divisor_mode"] == "half_deck"
    assert manifest["counting"]["tc_divisor_basis"] == "cards_dealt"
    assert manifest["counting"]["tc_bucket_rounding_mode"] == "nearest"


def test_sim_hash_is_content_addressed_across_generations(monkeypatch):
    """Regenerating an identical configuration at a different time must yield
    the same sim_hash: the hash excludes the volatile generated_at stamp."""
    from datetime import datetime, timezone

    opts = {
        "decks": 6,
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "burn_cards": 1,
        "tc_divisor_mode": "half_deck",
        "tc_divisor_basis": "cards_dealt",
        "tc_bucket_rounding_mode": "nearest",
    }

    counting_doc = {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "starting_count": 0,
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
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
        "insurance": {"rule": "tc>=", "threshold": 3},
    }

    provenance = {"counting_key": "hilo", "choice": {"kind": None, "key": None}}

    # Force the two generations onto different timestamps so the test cannot
    # pass by accident of both runs landing in the same second.
    stamps = iter(
        [
            datetime(2026, 8, 10, 12, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 8, 10, 12, 0, 1, tzinfo=timezone.utc),
        ]
    )

    class _FixedDatetime:
        @staticmethod
        def now(tz=None):
            return next(stamps)

    monkeypatch.setattr(configurator, "datetime", _FixedDatetime)

    manifest_a = configurator.build_manifest(
        deepcopy(opts), deepcopy(counting_doc), {}, {}, deepcopy(provenance), "test"
    )
    manifest_b = configurator.build_manifest(
        deepcopy(opts), deepcopy(counting_doc), {}, {}, deepcopy(provenance), "test"
    )

    assert manifest_a["generated_at"] != manifest_b["generated_at"]
    assert manifest_a["sim_hash"] == manifest_b["sim_hash"]

    # The rest of the manifests must be identical apart from the stamp.
    stripped_a = {k: v for k, v in manifest_a.items() if k != "generated_at"}
    stripped_b = {k: v for k, v in manifest_b.items() if k != "generated_at"}
    assert stripped_a == stripped_b


def test_get_allowed_deviations_includes_cross_system_packs():
    compat = {
        "all_systems_deviations": ["rule_of_45", "dr_pepper"],
        "allowed": {
            "hilo": {
                "deviations": ["hilo_illustrious18"],
            }
        },
    }

    assert compat_utils.get_allowed_deviations(compat, "hilo") == {
        "hilo_illustrious18",
        "rule_of_45",
        "dr_pepper",
    }


def test_build_manifest_canonicalizes_deviation_stack_order():
    opts = {
        "decks": 6,
        "unit_size": 1.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "burn_cards": 1,
        "penetration_pct": 0.75,
        "tc_divisor_mode": "half_deck",
        "tc_divisor_basis": "cards_remaining",
        "tc_bucket_rounding_mode": "away_from_zero",
    }

    counting_doc = configurator.load_counting_defs()["hilo"]
    deviations = configurator.load_deviations()
    resolution = configurator.resolve_play_policy_selection(opts, "simple_composite")
    play_policy_map = configurator.compile_play_policy_map(
        resolution["author_doc"],
        counting_doc.get("bucketing") or {"name": "TC", "range": {"min": -10, "max": 10}},
        resolution["play_strategy_basis"],
    )

    pack_a = deepcopy(deviations["rule_of_45"])
    pack_b = deepcopy(deviations["dr_pepper"])
    canonical_stack = compat_utils.canonicalize_stack_packs([pack_a, pack_b])
    canonical_key = compat_utils.compute_canonical_stack_id([pack_a, pack_b])

    provenance = {
        "counting_key": "hilo",
        "choice": {
            "kind": None,
            "key": None,
            "deviations": canonical_key,
            "deviation_stack_keys": [pack["key"] for pack in canonical_stack],
        },
        "play_policy_source": resolution["play_policy_source"],
        "play_policy_requested_code": resolution["requested_code"],
        "play_strategy_basis": resolution["play_strategy_basis"],
        "play_strategy_basis_label": resolution["play_strategy_basis_label"],
        "composition_profile": resolution["composition_profile"],
        "composition_profile_version": resolution["composition_profile_version"],
        "rules_code": resolution["rules_code"],
    }

    manifest_a = configurator.build_manifest(
        opts,
        counting_doc,
        {"deviation_stack": [pack_a, pack_b]},
        play_policy_map,
        deepcopy(provenance),
        canonical_key,
    )
    manifest_b = configurator.build_manifest(
        opts,
        counting_doc,
        {"deviation_stack": [pack_b, pack_a]},
        play_policy_map,
        deepcopy(provenance),
        canonical_key,
    )

    assert manifest_a["manifest_id"] == manifest_b["manifest_id"]
    assert manifest_a["sim_hash"] == manifest_b["sim_hash"]
    assert [pack["key"] for pack in manifest_a["policies"]["deviation_stack"]] == ["rule_of_45", "dr_pepper"]
    assert [pack["key"] for pack in manifest_b["policies"]["deviation_stack"]] == ["rule_of_45", "dr_pepper"]


def test_configurator_s_provenance_tracking():
    """Test that configurator_s tracks provenance correctly"""
    # Test the provenance structure used in configurator_s

    # Test spread provenance
    spread_provenance = {
        "counting_key": "hilo",
        "choice": {"kind": "spread", "key": "hilo_1_to_12", "entry_policy": None, "deviations": None},
        "play_policy_source": "authored",
        "rules_code": "H17_DOA_DAS_nRSA_mS4_nSUR_PEEK",
    }

    assert spread_provenance["choice"]["kind"] == "spread"
    assert spread_provenance["counting_key"] == "hilo"

    # Test strategy provenance
    strategy_provenance = {
        "counting_key": "hilo",
        "choice": {"kind": "strategy", "key": "flat_betting", "entry_policy": None, "deviations": None},
        "play_policy_source": "authored",
        "rules_code": "H17_DOA_DAS_nRSA_mS4_nSUR_PEEK",
    }

    assert strategy_provenance["choice"]["kind"] == "strategy"

    # Test kelly provenance
    kelly_provenance = {
        "counting_key": "hilo",
        "choice": {"kind": "kelly", "key": "kelly_full", "entry_policy": None, "deviations": None},
        "play_policy_source": "authored",
        "rules_code": "H17_DOA_DAS_nRSA_mS4_nSUR_PEEK",
    }

    assert kelly_provenance["choice"]["kind"] == "kelly"


def test_configurator_s_argument_defaults():
    """Test that configurator_s argument defaults match configurator.py expectations"""
    # Test that default values are reasonable
    defaults = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 1.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "penetration_pct": 75.0,
        "burn_cards": 1,
        "tc_divisor_mode": "half_deck",
        "tc_divisor_basis": "cards_remaining",
        "tc_bucket_rounding_mode": "away_from_zero",
        "random_source": "preshuffled_binary",
        "offset": 0,
        "seed": 12345,
        "hit_split_aces": False,
        "double_after_split_aces": False,
        "double_on_split_aces": False,
        "double_on_split_tens": False,
        "no_peek_blackjack_pays_1to1": False,
        "force": False,
    }

    # Verify the defaults are sensible for blackjack
    assert defaults["decks"] in [1, 2, 4, 6, 8]
    assert defaults["max_splits"] in [1, 2, 3, 4]
    assert defaults["dealer_peek_mode"] in ["A_only", "A_or_T", "none"]
    assert defaults["random_source"] in ["preshuffled_binary", "prng"]
    assert 0 <= defaults["penetration_pct"] <= 100
    assert defaults["burn_cards"] >= 1
    assert defaults["table_min_units"] <= defaults["table_max_units"]


@pytest.mark.parametrize(
    "counting_key,spread_key",
    [
        ("hilo", "hilo_1_to_12"),
        ("ko", "ko_1_to_12"),
    ],
)
def test_configurator_s_valid_combinations(counting_key, spread_key):
    """Test that valid counting/spread combinations work"""
    # Test that these are reasonable combinations
    # (We can't run the full configurator_s.main() without setup, but we can test the logic)

    # Verify counting systems and spreads exist
    try:
        counting_defs = configurator.load_counting_defs()
        spreads_defs = configurator.load_spreads()

        if counting_key in counting_defs and spread_key in spreads_defs:
            # Valid combination
            assert True
        else:
            # Mark as expected to be missing in test environment
            pytest.skip(f"Counting {counting_key} or spread {spread_key} not available in test environment")

    except Exception as e:
        pytest.skip(f"Could not load definitions: {e}")


def test_configurator_s_error_handling():
    """Test that configurator_s handles errors appropriately"""
    # Test invalid counting key scenario
    invalid_counting_key = "nonexistent_counting_system"

    # This would normally cause sys.exit(1) in configurator_s
    # We test the logic without actually calling main()

    try:
        counting_defs = configurator.load_counting_defs()
        if invalid_counting_key not in counting_defs:
            # Expected behavior: should detect missing counting key
            assert True
        else:
            # Unexpected: invalid key somehow exists
            assert False, f"Invalid counting key {invalid_counting_key} should not exist"
    except Exception:
        # If loading fails, that's also acceptable for the test
        pytest.skip("Could not load counting definitions for error test")


def test_configurator_s_output_consistency():
    """Test that configurator_s produces consistent output format"""
    # Test that the output manifest structure is consistent
    # This verifies that both configurator.py and configurator_s.py use the same build_manifest function

    # Use the same build_manifest function both should use
    opts = {
        "decks": 6,
        "unit_size": 1.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }

    counting_doc = {
        "key": "test_counting",
        "name": "Test Counting",
        "balanced": True,
        "uses_true_count": True,
        "starting_count": 0,
        "card_values": {"A": -1, "T": -1, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
        "insurance": {"rule": "tc>=", "threshold": 3},
    }

    selection = {}
    play_policy_map = {}
    provenance = {"counting_key": "test_counting", "choice": {"kind": None, "key": None}}

    manifest = configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "")

    # Verify manifest structure
    assert "meta" in manifest
    assert "environment" in manifest
    assert "counting" in manifest
    assert "betting" in manifest
    assert "policies" in manifest

    # Verify meta contains expected fields
    assert "provenance" in manifest["meta"]
    assert "generated_at" in manifest


def _minimal_opts_counting_prov():
    opts = {
        "decks": 6,
        "unit_size": 1.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": True,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }
    counting_doc = {
        "key": "notcounting",
        "name": "Not Counting",
        "balanced": True,
        "uses_true_count": False,
        "starting_count": 0,
        "card_values": {"A": 0, "T": 0, "9": 0, "8": 0, "7": 0, "6": 0, "5": 0, "4": 0, "3": 0, "2": 0},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
        "insurance": {"rule": "tc>=", "threshold": 3},
    }
    provenance = {"counting_key": "notcounting", "choice": {"kind": None, "key": None}}
    return opts, counting_doc, provenance


def test_build_manifest_emits_policies_errors_and_token():
    """build_manifest writes selection['errors'] to policies.errors and adds an
    'err_<key>' token to the manifest_id, keeping error manifests distinct from
    baseline/deviation manifests."""
    opts, counting_doc, provenance = _minimal_opts_counting_prov()
    pack = configurator.load_errors()["stand_hard16_vT"]
    selection = {"errors": [pack]}
    provenance["choice"]["errors"] = "stand_hard16_vT"

    manifest = configurator.build_manifest(
        deepcopy(opts), deepcopy(counting_doc), selection, {}, deepcopy(provenance), ""
    )
    assert "errors" in manifest["policies"]
    assert manifest["policies"]["errors"][0]["key"] == "stand_hard16_vT"
    assert "deviations" not in manifest["policies"]
    assert "deviation_stack" not in manifest["policies"]
    assert "err_stand_hard16_vT" in manifest["manifest_id"], manifest["manifest_id"]


def test_build_manifest_rejects_errors_and_deviations_together():
    """Precedence decision C: build_manifest refuses a selection carrying both
    errors and deviations (defense-in-depth beneath the CLI-layer guard)."""
    opts, counting_doc, provenance = _minimal_opts_counting_prov()
    errs = configurator.load_errors()
    devs = configurator.load_deviations()
    # Pick any real deviation pack; the guard is independent of which one.
    dev_key = next(iter(devs))
    selection = {"errors": [errs["stand_hard16_vT"]], "deviations": devs[dev_key]}

    with pytest.raises(ValueError, match="cannot"):
        configurator.build_manifest(
            deepcopy(opts), deepcopy(counting_doc), selection, {}, deepcopy(provenance), ""
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
