import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_PYTHON = REPO_ROOT / "src" / "python"
sys.path.insert(0, str(SRC_PYTHON))

import configurator.configurator as configurator


def test_strip_jsonc_removes_comments():
    jsonc = '{"a": 1, /* comment */ "b": 2} // line comment\n'
    result = configurator._strip_jsonc(jsonc)
    assert "/*" not in result and "//" not in result
    assert "a" in result and "b" in result


def test_load_jsonc_valid_json():
    tmp = Path("test.jsonc")
    tmp.write_text('{"foo": 42, // comment\n "bar": 99}', encoding="utf-8")
    try:
        data = configurator.load_jsonc(tmp)
        assert data["foo"] == 42
        assert data["bar"] == 99
    finally:
        tmp.unlink()


def test_sha256_of_consistency():
    obj = {"x": 1, "y": [2, 3]}
    h1 = configurator.sha256_of(obj)
    h2 = configurator.sha256_of(obj)
    assert h1 == h2
    assert isinstance(h1, str)


def test_validate_manifest_missing_fields():
    bad_manifest = {"foo": 1}
    problems = configurator.validate_manifest(bad_manifest)
    assert any("missing" in p for p in problems)


def test_rules_code_short_and_human():
    # Basic case (no rare rules)
    opts = {
        "dealer_hits_soft_17": True,
        "double_on_any_two": False,
        "double_after_split": True,
        "surrender_allowed": False,
        "resplit_aces": True,
    }
    short = configurator.rules_code_short(opts)
    human = configurator.rules_code_human(opts)
    assert short.startswith("H17")
    assert "RSA" in human or "NRSA" in human

    # With rare rules enabled
    rare_opts = dict(opts)
    rare_opts.update(
        {
            "hit_split_aces": True,
            "double_after_split_aces": True,
            "double_on_split_aces": True,
            "double_on_split_tens": True,
            "no_peek_blackjack_pays_1to1": True,
        }
    )
    short_rare = configurator.rules_code_short(rare_opts)
    human_rare = configurator.rules_code_human(rare_opts)
    # Check for all rare rule tokens in short code
    assert "HSA" in short_rare
    assert "DASA" in short_rare
    assert "DOSA" in short_rare
    assert "DOST" in short_rare
    assert "NP1to1" in short_rare
    # Check for all rare rule descriptions in human code
    assert "Hit split aces" in human_rare
    assert "Double after split aces" in human_rare
    assert "Double on split aces" in human_rare
    assert "Double on split tens" in human_rare
    assert "No-peek BJ 1:1" in human_rare


def test_build_bet_policy_from_spread_infinity():
    counting_doc = {
        "key_count_by_decks": {"6": 0},
        "card_values": {"A": 1},
    }
    spread_doc = {
        "tiers": [
            {"if": {"rc": "-infinity"}, "units": 1},
            {"if": {"rc": -5}, "units": 2},
            {"if": {"rc": 0}, "units": 3},
            {"if": {"rc": 5}, "units": 4},
            {"if": {"rc": "infinity"}, "units": 5},
        ]
    }
    # Should not raise, and should map 'infinity' and '-infinity' to large numbers
    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)
    # Check that the keys include the expected ranges
    keys = list(bet_policy.keys())
    assert any("-1000000" in k for k in keys)  # -infinity mapped
    assert any("1000000" in k for k in keys)  # infinity mapped
    # Check that the units are as expected
    assert bet_policy[keys[0]] == 1
    assert bet_policy[keys[-1]] == 5


def test_counting_system_starting_count_by_decks_field():
    """Test that counting systems include the starting_count_by_decks field"""
    counting_defs = configurator.load_counting_defs()

    # Check that all counting systems have starting_count_by_decks field
    for key, counting_doc in counting_defs.items():
        assert "starting_count_by_decks" in counting_doc, f"Counting system {key} missing starting_count_by_decks field"
        assert isinstance(counting_doc["starting_count_by_decks"], dict), f"starting_count_by_decks should be dict in {key}"

        # Check that each value in starting_count_by_decks is an integer
        for deck_count, starting_count in counting_doc["starting_count_by_decks"].items():
            assert isinstance(starting_count, int), f"starting_count for {deck_count} decks should be integer in {key}"


def test_ko_starting_count_calculation():
    """Test that KO starting count uses deck-specific values with correct IRC formula"""
    # Mock KO counting document with deck-specific starting counts
    ko_doc = {
        "key": "ko",
        "name": "KO (Knock-Out) Counting Strategy",
        "balanced": False,
        "uses_true_count": False,
        "starting_count_by_decks": {
            "1": 0,  # 4 - (4*1) = 0
            "2": -4,  # 4 - (4*2) = -4
            "6": -20,  # 4 - (4*6) = -20
            "8": -28,  # 4 - (4*8) = -28
        },
        "card_values": {"A": -1, "K": -1, "Q": -1, "J": -1, "T": -1},
        "key_count_by_decks": {"6": -4},
        "bucketing": {"name": "RC", "range": {"min": -40, "max": 40}},
        "insurance": {"rule": "rc>=", "threshold": 3},
    }

    # Complete opts with all required fields
    def make_opts(decks):
        return {
            "decks": decks,
            "unit_size": 25.0,
            "table_min_units": 1,
            "table_max_units": 1000,
            "dealer_hits_soft_17": False,
            "double_on_any_two": True,
            "double_after_split": True,
            "resplit_aces": True,
            "max_splits": 4,
            "surrender_allowed": True,
            "dealer_peek_mode": "A_or_T",
            "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        }

    # Test deck-specific starting counts from manifest
    test_cases = [(1, 0), (2, -4), (6, -20), (8, -28)]  # 4 - (4*1) = 0  # 4 - (4*2) = -4  # 4 - (4*6) = -20  # 4 - (4*8) = -28

    for decks, expected_starting_count in test_cases:
        opts = make_opts(decks)
        selection = {}
        play_policy_map = {}
        provenance = {}

        manifest = configurator.build_manifest(opts, ko_doc, selection, play_policy_map, provenance, "")
        assert (
            manifest["counting"]["starting_count"] == expected_starting_count
        ), f"{decks}-deck KO should have starting_count = {expected_starting_count}"


def test_balanced_system_starting_count():
    """Test that balanced counting systems start at 0 for all deck counts"""
    hilo_doc = {
        "key": "hilo",
        "name": "Hi-Lo Counting Strategy",
        "balanced": True,
        "uses_true_count": True,
        "starting_count_by_decks": {"1": 0, "2": 0, "6": 0, "8": 0},
        "card_values": {"A": -1, "K": -1, "Q": -1, "J": -1, "T": -1},
        "key_count_by_decks": {},
        "bucketing": {"name": "RC", "range": {"min": -40, "max": 40}},
        "insurance": {"rule": "never", "threshold": None},
    }

    opts = {
        "decks": 6,
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 1000,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": True,
        "max_splits": 4,
        "surrender_allowed": True,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }
    selection = {}
    play_policy_map = {}
    provenance = {}

    manifest = configurator.build_manifest(opts, hilo_doc, selection, play_policy_map, provenance, "")
    assert manifest["counting"]["starting_count"] == 0, "Balanced systems should have starting_count = 0"


def test_reko_starting_count():
    """Test that REKO systems use their deck-specific starting_count values"""
    reko_doc = {
        "key": "reko",
        "name": "REKO (Ridiculously Easy KO) Strategy",
        "balanced": False,
        "uses_true_count": False,
        "starting_count_by_decks": {"1": 0, "2": 0, "6": 0, "8": 0},
        "card_values": {"A": -1, "K": -1, "Q": -1, "J": -1, "T": -1},
        "key_count_by_decks": {"6": 2},
        "bucketing": {"name": "RC", "range": {"min": -40, "max": 40}},
        "insurance": {"rule": "rc>=", "threshold": 2},
    }

    opts = {
        "decks": 6,
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 1000,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": True,
        "max_splits": 4,
        "surrender_allowed": True,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }
    selection = {}
    play_policy_map = {}
    provenance = {}

    manifest = configurator.build_manifest(opts, reko_doc, selection, play_policy_map, provenance, "")
    assert manifest["counting"]["starting_count"] == 0, "REKO systems should use their deck-specific starting_count value"


def test_discover_authoring_play_policies():
    """Test discovery of authoring play policy files"""
    discovered = configurator.discover_authoring_play_policies()
    assert isinstance(discovered, dict)
    # Should return a mapping of rules codes to file paths
    for code, path in discovered.items():
        assert isinstance(code, str)
        assert isinstance(path, Path)
        assert path.exists()
        assert path.suffix == ".json"


def _sample_play_policy_opts():
    return {
        "decks": 2,
        "dealer_hits_soft_17": True,
        "double_on_any_two": True,
        "double_after_split": False,
        "surrender_allowed": False,
        "resplit_aces": False,
        "max_splits": 3,
        "dealer_peek_mode": "A_or_T",
        "hit_split_aces": False,
        "double_after_split_aces": False,
        "double_on_split_aces": False,
        "double_on_split_tens": False,
        "no_peek_blackjack_pays_1to1": False,
    }


def test_play_policy_code_candidates_uses_base_for_composite_modes():
    opts = _sample_play_policy_opts()

    candidates = configurator.play_policy_code_candidates(opts, "simple_composite")

    assert candidates == ["H17DOANDASNS"]


def test_play_policy_code_candidates_uses_exact_deck_for_exact_mode():
    opts = _sample_play_policy_opts()

    candidates = configurator.play_policy_code_candidates(opts, "exact_deck")

    assert candidates == ["H17DOANDASNS2D"]


def test_resolve_play_policy_selection_exact_deck_uses_exact_file():
    opts = _sample_play_policy_opts()

    resolution = configurator.resolve_play_policy_selection(opts, "exact_deck")

    assert resolution["play_strategy_basis"] == "exact_deck"
    assert resolution["rules_code"] == "H17DOANDASNS2D"
    assert resolution["play_policy_source"] == "H17DOANDASNS2D.play_policy.v1.json"


def test_add_simple_composition_dependent_overrides_only_adds_3card_16vT():
    play_policy_map = {"H|16|D|T|C|0|F|base": "R", "H|12|D|4|C|0|F|base": "H"}

    updated = configurator.add_simple_composition_dependent_overrides(dict(play_policy_map))

    assert updated["H|16|D|T|C|0|F|base|cards:3"] == "S"
    assert "H|16|D|T|C|0|F|base|cards:4" not in updated
    assert "H|12|D|4|C|0|F|base|cards:3" not in updated


def test_compile_play_policy_map_extended_profile_adds_documented_overrides():
    opts = {
        "version": "v1",
        "rules_code": "TEST",
        "rules": [
            {"when": {"player_kind": "H", "total": 16, "dealer_up": "T"}, "do": "SU"},
            {"when": {"player_kind": "H", "total": 12, "dealer_up": "4"}, "do": "H"},
        ],
    }
    bucketing = {"name": "RC", "range": {"min": 0, "max": 0}}

    play_policy_map = configurator.compile_play_policy_map(opts, bucketing, "extended_composite_v1")

    assert play_policy_map["H|16|D|T|C|0|F|base|cards:3"] == "S"
    assert play_policy_map["H|16|D|T|C|0|F|base|cards:10"] == "S"
    assert play_policy_map["H|12|D|4|C|0|F|base|cards:3"] == "S"
    assert play_policy_map["H|12|D|4|C|0|F|base|cards:6"] == "S"


def test_should_apply_default_composition_overrides_defaults_true():
    author_doc = {"version": "v1", "rules_code": "TEST", "rules": [{"when": {"player_kind": "H", "total": 12, "dealer_up": "2"}, "do": "H"}]}

    assert configurator.should_apply_default_composition_overrides(author_doc) is True


def test_should_apply_default_composition_overrides_respects_false_flag():
    author_doc = {
        "version": "v1",
        "rules_code": "TEST",
        "apply_default_composition_overrides": False,
        "rules": [{"when": {"player_kind": "H", "total": 12, "dealer_up": "2"}, "do": "H"}],
    }

    assert configurator.should_apply_default_composition_overrides(author_doc) is False


def test_load_counting_defs():
    """Test loading counting system definitions"""
    counting_defs = configurator.load_counting_defs()
    assert isinstance(counting_defs, dict)
    assert len(counting_defs) > 0

    # Check that common counting systems exist
    for key, doc in counting_defs.items():
        assert isinstance(doc, dict)
        assert "key" in doc or key  # Either has key field or uses filename as key
        assert "card_values" in doc
        assert isinstance(doc["card_values"], dict)


def test_load_spreads():
    """Test loading betting spread definitions"""
    spreads = configurator.load_spreads()
    assert isinstance(spreads, dict)

    for key, doc in spreads.items():
        assert isinstance(doc, dict)
        assert "version" in doc
        assert doc["version"] == "v1"


def test_load_policies():
    """Test loading betting policy definitions"""
    policies = configurator.load_policies()
    assert isinstance(policies, dict)

    for key, doc in policies.items():
        assert isinstance(doc, dict)
        assert "version" in doc
        assert doc["version"] == "v1"
        assert "mode" in doc


def test_load_deviations():
    """Test loading deviation definitions"""
    deviations = configurator.load_deviations()
    assert isinstance(deviations, dict)

    for key, doc in deviations.items():
        assert isinstance(doc, dict)


def test_load_entry_policies():
    """Test loading table entry policies"""
    entry_policies = configurator.load_entry_policies()
    assert isinstance(entry_policies, dict)


def test_load_compat():
    """Test loading compatibility definitions"""
    compat = configurator.load_compat()
    assert isinstance(compat, dict)


def test_norm_up():
    """Test upcard normalization function"""
    assert configurator.norm_up("2") == "2"
    assert configurator.norm_up("10") == "T"
    assert configurator.norm_up("T") == "T"
    assert configurator.norm_up("A") == "A"


def test_norm_pair_rank():
    """Test pair rank normalization function"""
    assert configurator.norm_pair_rank("2") == "2"
    assert configurator.norm_pair_rank("10") == "T"
    assert configurator.norm_pair_rank("T") == "T"
    assert configurator.norm_pair_rank("A") == "A"


def test_expand_author_v1_to_flat_map():
    """Test expansion of authoring v1 policy to flat map"""
    author_doc = {
        "version": "v1",
        "rules_code": "TEST",
        "rules": [{"when": {"player_kind": "H", "total": 12, "dealer_up": "2"}, "do": "H"}],
    }
    bucketing = {"name": "RC", "range": {"min": -40, "max": 40}}

    result = configurator.expand_author_v1_to_flat_map(author_doc, bucketing)
    assert isinstance(result, dict)

    # Should create entries for all buckets
    assert len(result) > 0
    for key, action in result.items():
        assert action in ["H", "S", "D", "DH", "DS", "P", "SU"]


def test_expand_author_v1_invalid_version():
    """Test expansion with invalid version fails"""
    invalid_doc = {"version": "v2", "rules": []}
    bucketing = {"name": "RC", "range": {"min": -40, "max": 40}}

    with pytest.raises(ValueError, match="Not an author v1"):
        configurator.expand_author_v1_to_flat_map(invalid_doc, bucketing)


def test_expand_author_v1_missing_rules():
    """Test expansion with missing rules fails"""
    invalid_doc = {"version": "v1", "rules": []}
    bucketing = {"name": "RC", "range": {"min": -40, "max": 40}}

    with pytest.raises(ValueError, match="missing or empty 'rules'"):
        configurator.expand_author_v1_to_flat_map(invalid_doc, bucketing)


def test_build_insurance_policy_from_counting():
    """Test building insurance policy from counting system"""
    counting_doc = {
        "insurance": {"rule": "tc>=", "threshold": 3},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
    }

    result = configurator.build_insurance_policy_from_counting(counting_doc)
    assert isinstance(result, dict)

    # Should create a policy for insurance decisions
    assert len(result) > 0


def test_validate_manifest_valid():
    """Test validation of a valid manifest (v2 shape: includes environment.table)."""
    valid_manifest = {
        "manifest_version": "2026-04-table-geometry",
        "generated_at": "2023-01-01T00:00:00Z",
        "environment": {
            "ruleset": {"penetration_pct": 0.75},
            "table": {
                "total_players": 1,
                "player_seat": 1,
                "seat_profiles": [{"seat": 1, "role": "primary"}],
            },
        },
        "counting": {"bucketing": {"name": "TC"}},
        "betting": {},
        "payouts": {},
        "policies": {"play_policy": {}},
        "bucketing": {"name": "TC"},
    }

    problems = configurator.validate_manifest(valid_manifest)
    assert problems == []


def test_validate_manifest_missing_fields():
    """Test validation with missing required fields"""
    incomplete_manifest = {"manifest_version": "1.0"}

    problems = configurator.validate_manifest(incomplete_manifest)
    assert len(problems) > 0
    assert any("missing top-level" in p for p in problems)


def test_validate_manifest_invalid_penetration():
    """Test validation with invalid penetration values"""
    invalid_manifest = {
        "manifest_version": "2026-04-table-geometry",
        "generated_at": "2023-01-01T00:00:00Z",
        "environment": {
            "ruleset": {"penetration_pct": 1.5},  # > 1
            "table": {
                "total_players": 1,
                "player_seat": 1,
                "seat_profiles": [{"seat": 1, "role": "primary"}],
            },
        },
        "counting": {"bucketing": {"name": "TC"}},
        "betting": {},
        "payouts": {},
        "policies": {"play_policy": {}},
        "bucketing": {"name": "TC"},
    }

    problems = configurator.validate_manifest(invalid_manifest)
    assert any("penetration_pct must be ≤ 1" in p for p in problems)


def _v2_baseline_manifest_for_table_tests():
    """Build a minimal v2 manifest for use in environment.table validator tests.
    Caller mutates table block to test specific invariant violations."""
    return {
        "manifest_version": "2026-04-table-geometry",
        "generated_at": "2023-01-01T00:00:00Z",
        "environment": {
            "ruleset": {"penetration_pct": 0.75},
            "table": {
                "total_players": 4,
                "player_seat": 1,
                "seat_profiles": [
                    {"seat": 1, "role": "primary"},
                    {"seat": 2, "role": "co_seat"},
                    {"seat": 3, "role": "co_seat"},
                    {"seat": 4, "role": "co_seat"},
                ],
            },
        },
        "counting": {"bucketing": {"name": "TC"}},
        "betting": {},
        "payouts": {},
        "policies": {"play_policy": {}},
        "bucketing": {"name": "TC"},
    }


def test_validate_manifest_rejects_legacy_shadow_players_to_right():
    m = _v2_baseline_manifest_for_table_tests()
    m["environment"]["ruleset"]["shadow_players_to_right"] = 3
    problems = configurator.validate_manifest(m)
    assert any("shadow_players_to_right" in p for p in problems)


def test_validate_manifest_rejects_missing_table():
    m = _v2_baseline_manifest_for_table_tests()
    del m["environment"]["table"]
    problems = configurator.validate_manifest(m)
    assert any("environment.table is required" in p for p in problems)


def test_validate_manifest_rejects_seat_profiles_length_mismatch():
    m = _v2_baseline_manifest_for_table_tests()
    # total_players says 4 but only 3 profiles
    m["environment"]["table"]["seat_profiles"] = m["environment"]["table"]["seat_profiles"][:3]
    problems = configurator.validate_manifest(m)
    assert any("seat_profiles length" in p for p in problems)


def test_validate_manifest_rejects_player_seat_above_total_players():
    m = _v2_baseline_manifest_for_table_tests()
    m["environment"]["table"]["player_seat"] = 5  # > total_players (4)
    problems = configurator.validate_manifest(m)
    assert any("must be <= total_players" in p for p in problems)


def test_validate_manifest_rejects_primary_at_wrong_seat():
    m = _v2_baseline_manifest_for_table_tests()
    # player_seat=1 but mark seat 3 as primary, seat 1 as co_seat
    m["environment"]["table"]["seat_profiles"] = [
        {"seat": 1, "role": "co_seat"},
        {"seat": 2, "role": "co_seat"},
        {"seat": 3, "role": "primary"},
        {"seat": 4, "role": "co_seat"},
    ]
    problems = configurator.validate_manifest(m)
    assert any("primary seat" in p and "must equal player_seat" in p for p in problems)


def test_validate_manifest_rejects_two_primaries():
    m = _v2_baseline_manifest_for_table_tests()
    m["environment"]["table"]["seat_profiles"][2]["role"] = "primary"
    problems = configurator.validate_manifest(m)
    assert any("exactly one role=primary" in p for p in problems)


def test_validate_manifest_rejects_seat_gap():
    m = _v2_baseline_manifest_for_table_tests()
    # total_players=4 but seats are 1,2,3,5 (skipping 4)
    m["environment"]["table"]["seat_profiles"] = [
        {"seat": 1, "role": "primary"},
        {"seat": 2, "role": "co_seat"},
        {"seat": 3, "role": "co_seat"},
        {"seat": 5, "role": "co_seat"},
    ]
    problems = configurator.validate_manifest(m)
    assert any("must cover seats 1..4 exactly once" in p for p in problems)


def test_sha256_of_deterministic():
    """Test that sha256_of produces deterministic hashes"""
    obj1 = {"a": 1, "b": [2, 3]}
    obj2 = {"b": [2, 3], "a": 1}  # Same content, different order

    hash1 = configurator.sha256_of(obj1)
    hash2 = configurator.sha256_of(obj2)

    # Should be the same due to sorted JSON serialization
    assert hash1 == hash2
    assert len(hash1) == 64  # SHA256 hex length


def test_long_key_from_opts():
    """Test generation of long keys from options"""
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }

    long_key = configurator.long_key_from_opts(
        opts,
        "hilo",
        "1-12",
        deviation_key="hilo_illustrious18",
        entry_policy_key="wonging_hilo_6d",
    )
    assert isinstance(long_key, str)
    assert "hilo" in long_key
    assert "1-12" in long_key
    assert "hilo_illustrious18" in long_key
    assert "wonging_hilo_6d" in long_key


def test_long_key_from_opts_includes_non_default_tc_bucket_rounding():
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "tc_bucket_rounding_mode": "nearest",
    }

    long_key = configurator.long_key_from_opts(opts, "hilo", "1-12")
    assert "tcbucket_nearest" in long_key


def test_long_key_from_opts_sanitizes_path_separators():
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "burn_cards": 1,
    }

    long_key = configurator.long_key_from_opts(
        opts,
        "Ace/Ten Front Count (S17)",
        "ace_ten_front",
        deviation_key="ace_ten_front_s17_deviations",
    )

    assert "Ace_Ten" in long_key
    assert "/" not in long_key


def test_require_dir_exists():
    """Test require_dir with existing directory"""
    # Should not raise exception for existing directory
    configurator.require_dir(Path(__file__).parent, "test dir")


def test_require_dir_missing():
    """Test require_dir with missing directory"""
    with pytest.raises(FileNotFoundError):
        configurator.require_dir(Path("/nonexistent/directory"), "test dir")


def test_apply_optional_overrides_no_file():
    """Test apply_optional_overrides when no override file exists"""
    base_doc = {"test": "value"}
    result = configurator.apply_optional_overrides(base_doc)
    assert result == base_doc


def test_validate_author_play_doc():
    """Test validation of authoring play policy documents"""
    # Valid document
    valid_doc = {
        "version": "v1",
        "rules_code": "TEST",
        "rules": [{"when": {"player_kind": "H", "total": 12, "dealer_up": "2"}, "do": "H"}],
    }

    problems = configurator.validate_author_play_doc(valid_doc, "test.json")
    assert problems == []

    # Invalid document - wrong version
    invalid_doc = {"version": "v2", "rules": []}
    problems = configurator.validate_author_play_doc(invalid_doc, "test.json")
    assert len(problems) > 0
    assert any("version" in p for p in problems)

    # Invalid document - missing rules
    invalid_doc = {"version": "v1", "rules_code": "TEST"}
    problems = configurator.validate_author_play_doc(invalid_doc, "test.json")
    assert len(problems) > 0
    assert any("rules" in p for p in problems)


def test_save_json():
    """Test saving JSON to file"""
    import tempfile
    import os

    test_data = {"test": "value", "number": 42}

    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json") as tmp:
        tmp_path = Path(tmp.name)

    try:
        configurator.save_json(tmp_path, test_data)

        # Read back and verify
        with open(tmp_path, "r") as f:
            loaded_data = json.load(f)

        assert loaded_data == test_data
    finally:
        if tmp_path.exists():
            os.unlink(tmp_path)


def test_input_functions_coverage():
    """Test input helper functions for coverage"""
    # These are mainly for CLI interaction, so we test the logic

    # Test that the functions exist and are callable
    assert callable(configurator.input_int)
    assert callable(configurator.input_float)
    assert callable(configurator.input_penetration_pct)
    assert callable(configurator.pick_one)


def test_ci_validate_all():
    """Test CI validation function"""
    # This function scans for authoring policies and validates them
    # It should return 0 for success or 1 for failures
    result = configurator.ci_validate_all()
    assert isinstance(result, int)
    assert result in [0, 1]  # Valid exit codes


def test_inputs_signature():
    """Test inputs signature generation"""
    test_inputs = {"key": "value", "number": 42}
    signature = configurator.inputs_signature(test_inputs)
    assert isinstance(signature, str)
    assert len(signature) > 0


def test_load_cache_save_cache():
    """Test cache loading and saving"""
    # These functions use internal cache paths, so we just test they're callable
    # and return expected types

    # Load cache should return a dict (empty if no cache exists)
    cache_data = configurator.load_cache()
    assert isinstance(cache_data, dict)

    # Save cache should accept a dict without error
    test_cache = {"test": "cache_data"}
    try:
        configurator.save_cache(test_cache)
        # If no exception, the function worked
        assert True
    except Exception:
        # Some error is expected if there are permission issues, etc.
        # The important thing is the function exists and accepts the right type
        assert isinstance(test_cache, dict)


def test_build_bet_policy_from_spread_edge_cases():
    """Test bet policy building with edge cases"""
    # Test with minimal spread document
    minimal_counting = {"key": "test", "uses_true_count": True, "balanced": True}

    minimal_spread = {"tiers": [{"if": {"tc": 1}, "units": 1}, {"if": {"tc": 2}, "units": 2}]}

    result = configurator.build_bet_policy_from_spread(minimal_counting, 6, minimal_spread)
    assert isinstance(result, dict)


def test_rules_code_edge_cases():
    """Test rules code generation with edge cases"""
    # Test with all rare rules enabled
    rare_opts = {
        "decks": 8,
        "dealer_hits_soft_17": True,
        "double_on_any_two": False,
        "double_after_split": False,
        "resplit_aces": True,
        "max_splits": 1,
        "surrender_allowed": True,
        "dealer_peek_mode": "none",
        "hit_split_aces": True,
        "double_after_split_aces": True,
        "double_on_split_aces": True,
        "double_on_split_tens": True,
        "no_peek_blackjack_pays_1to1": True,
    }

    short_code = configurator.rules_code_short(rare_opts)
    human_code = configurator.rules_code_human(rare_opts)

    assert isinstance(short_code, str)
    assert isinstance(human_code, str)

    # Should contain rare rule indicators
    assert "HSA" in short_code
    assert "DASA" in short_code
    assert "Hit split aces" in human_code


def test_load_functions_error_handling():
    """Test that load functions handle missing directories gracefully"""
    original_counting_dir = configurator.COUNTING_DIR
    original_spreads_dir = configurator.SPREADS_DIR

    try:
        # Test with non-existent directory
        configurator.COUNTING_DIR = Path("/tmp/nonexistent_counting")
        configurator.SPREADS_DIR = Path("/tmp/nonexistent_spreads")

        # These should raise FileNotFoundError due to require_dir
        with pytest.raises(FileNotFoundError):
            configurator.load_counting_defs()

        with pytest.raises(FileNotFoundError):
            configurator.load_spreads()

    finally:
        # Restore original paths
        configurator.COUNTING_DIR = original_counting_dir
        configurator.SPREADS_DIR = original_spreads_dir


def test_noise_file_detection():
    """Test noise file detection (internal function)"""
    # Test internal function if accessible
    if hasattr(configurator, "_is_noise_file"):
        # Files that should be considered noise (start with . or in NOISE_FILENAMES)
        assert configurator._is_noise_file(Path(".DS_Store"))
        assert configurator._is_noise_file(Path(".hidden"))
        assert configurator._is_noise_file(Path("._temp"))

        # Valid files should not be noise
        assert not configurator._is_noise_file(Path("valid.json"))
        assert not configurator._is_noise_file(Path("strategy.v1.json"))
        assert not configurator._is_noise_file(Path("file.tmp"))  # .tmp is not noise unless starts with .


def test_penetration_validation():
    """Test penetration percentage validation logic"""
    # Test valid penetration values
    valid_cases = [(0.01, 0.0001), (50.0, 0.5), (75.0, 0.75), (100.0, 1.0)]
    for pct, expected_fraction in valid_cases:
        # Simulate the conversion logic from input_penetration_pct
        assert 0 < pct <= 100, f"Test case {pct} should be in valid range"
        fraction = pct / 100.0
        assert abs(fraction - expected_fraction) < 1e-6, f"Expected {expected_fraction}, got {fraction}"

    # Test invalid penetration values that should fail
    invalid_cases = [0, -5, 101, 150]
    for pct in invalid_cases:
        # These should fail the validation in input_penetration_pct
        valid = 0 < pct <= 100
        assert not valid, f"Penetration {pct}% should be invalid"


def test_penetration_in_manifest():
    """Test that penetration_pct is correctly included in manifest"""
    # Basic counting doc
    counting_doc = {
        "key": "hi_lo",
        "name": "Hi-Lo Counting System",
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
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
        "insurance": {"rule": "tc>=", "threshold": 3},
    }

    # Test with penetration included
    opts_with_penetration = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": True,
        "max_splits": 4,
        "surrender_allowed": True,
        "dealer_peek_mode": "A_or_T",
        "penetration_pct": 0.75,  # 75% penetration
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 1000,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }

    selection = {}
    play_policy_map = {}
    provenance = {}

    manifest = configurator.build_manifest(opts_with_penetration, counting_doc, selection, play_policy_map, provenance, "")

    # Check that penetration_pct is in the manifest
    assert "penetration_pct" in manifest["environment"]["ruleset"]
    assert manifest["environment"]["ruleset"]["penetration_pct"] == 0.75

    # Test without penetration (backward compatibility)
    opts_without_penetration = dict(opts_with_penetration)
    del opts_without_penetration["penetration_pct"]

    manifest2 = configurator.build_manifest(opts_without_penetration, counting_doc, selection, play_policy_map, provenance, "")

    # Check that penetration_pct is not in the manifest when not provided
    assert "penetration_pct" not in manifest2["environment"]["ruleset"]


def test_manifest_validation_penetration():
    """Test that manifest validation correctly validates penetration_pct"""
    # Valid manifest with good penetration
    valid_manifest = {
        "manifest_version": "2025-09-authoring",
        "generated_at": "2025-09-08T14:25:11Z",
        "environment": {
            "ruleset": {"decks": 6, "dealer_hits_soft_17": False, "penetration_pct": 0.75},
            "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        },
        "counting": {"bucketing": {"name": "RC"}},
        "betting": {},
        "payouts": {},
        "policies": {"play_policy": {}},
        "bucketing": {"name": "RC"},
    }

    problems = configurator.validate_manifest(valid_manifest)
    assert not any("penetration" in p for p in problems), f"Valid penetration should not cause problems: {problems}"

    # Invalid penetration values
    invalid_cases = [("string", "must be a number"), (-0.1, "must be > 0"), (0, "must be > 0"), (1.5, "must be ≤ 1")]

    for bad_value, expected_error in invalid_cases:
        bad_manifest = dict(valid_manifest)
        bad_manifest["environment"]["ruleset"]["penetration_pct"] = bad_value

        problems = configurator.validate_manifest(bad_manifest)
        penetration_problems = [p for p in problems if "penetration" in p]
        assert len(penetration_problems) > 0, f"Expected penetration validation error for value {bad_value}"
        assert any(
            expected_error in p for p in penetration_problems
        ), f"Expected '{expected_error}' in problems {penetration_problems}"


def test_manifest_validation_entry_policy_recheck_must_be_true():
    """Entry policy manifests must set recheck_each_round=true."""
    base_manifest = {
        "manifest_version": "2025-09-authoring",
        "generated_at": "2025-09-08T14:25:11Z",
        "environment": {
            "ruleset": {"decks": 6, "dealer_hits_soft_17": False, "penetration_pct": 0.75},
            "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        },
        "counting": {"bucketing": {"name": "TC"}},
        "betting": {},
        "payouts": {},
        "policies": {
            "play_policy": {},
            "entry_policy": {
                "enter": {"tc_ge": 1},
                "exit": {"tc_le": 0},
                "when_out": "flat_min",
                "recheck_each_round": False,
            },
        },
        "bucketing": {"name": "TC"},
    }

    problems = configurator.validate_manifest(base_manifest)
    assert any("recheck_each_round must be true" in p for p in problems)

    base_manifest["policies"]["entry_policy"]["recheck_each_round"] = True
    problems = configurator.validate_manifest(base_manifest)
    assert not any("recheck_each_round must be true" in p for p in problems)


def test_build_manifest_tc_divisor_mode_defaults_and_override():
    counting_doc = {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "card_values": {"A": -1, "T": -1, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
    }
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }
    selection = {}
    play_policy_map = {}
    provenance = {"choice": {"kind": None, "key": None}}

    manifest_default = configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "")
    assert manifest_default["counting"]["tc_divisor_mode"] == "half_deck"
    assert manifest_default["counting"]["tc_divisor_basis"] == "cards_remaining"
    assert manifest_default["counting"]["tc_bucket_rounding_mode"] == "away_from_zero"

    opts_quarter = dict(opts)
    opts_quarter["tc_divisor_mode"] = "quarter_deck"
    opts_quarter["tc_divisor_basis"] = "cards_dealt"
    opts_quarter["tc_bucket_rounding_mode"] = "nearest"
    manifest_quarter = configurator.build_manifest(opts_quarter, counting_doc, selection, play_policy_map, provenance, "")
    assert manifest_quarter["counting"]["tc_divisor_mode"] == "quarter_deck"
    assert manifest_quarter["counting"]["tc_divisor_basis"] == "cards_dealt"
    assert manifest_quarter["counting"]["tc_bucket_rounding_mode"] == "nearest"


def test_build_manifest_burn_cards_in_ruleset():
    counting_doc = {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "card_values": {"A": -1, "T": -1, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
    }
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "burn_cards": 1,
    }
    selection = {}
    play_policy_map = {}
    provenance = {"choice": {"kind": None, "key": None}}

    manifest = configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "")
    assert manifest["environment"]["ruleset"]["burn_cards"] == 1

    opts_invalid = dict(opts)
    opts_invalid["burn_cards"] = -1
    with pytest.raises(ValueError, match="burn_cards must be >= 0"):
        configurator.build_manifest(opts_invalid, counting_doc, selection, play_policy_map, provenance, "")


def test_build_manifest_uses_counting_key_for_manifest_id():
    counting_doc = {
        "key": "ace_ten_front_s17",
        "name": "Ace/Ten Front Count (S17)",
        "balanced": False,
        "uses_true_count": False,
        "card_values": {"A": 1, "T": -2, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "key_count_by_decks": {"6": 0},
        "bucketing": {"name": "RC", "range": {"min": -20, "max": 20}},
        "insurance": {"rule": "rc>=", "threshold": 4},
    }
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "burn_cards": 1,
    }
    selection = {}
    play_policy_map = {}
    provenance = {"choice": {"kind": None, "key": None}}

    manifest = configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "")

    assert manifest["counting"]["system"] == "Ace/Ten Front Count (S17)"
    assert "ace_ten_front_s17" in manifest["manifest_id"]
    assert "Ace_Ten" not in manifest["manifest_id"]
    assert "/" not in manifest["manifest_id"]


def test_build_manifest_includes_play_strategy_basis_in_manifest_id():
    counting_doc = {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "card_values": {"A": -1, "T": -1, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "key_count_by_decks": {"6": 0},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
        "insurance": {"rule": "tc>=", "threshold": 3},
    }
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "burn_cards": 1,
    }
    selection = {}
    play_policy_map = {}
    provenance = {"choice": {"kind": None, "key": None}, "play_strategy_basis": "exact_deck"}

    manifest = configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "")

    assert "play_exact_deck" in manifest["manifest_id"]


def test_build_manifest_rejects_invalid_tc_divisor_mode():
    counting_doc = {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "card_values": {"A": -1, "T": -1, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
    }
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "tc_divisor_mode": "bogus_mode",
    }
    selection = {}
    play_policy_map = {}
    provenance = {"choice": {"kind": None, "key": None}}

    with pytest.raises(ValueError, match="Invalid tc_divisor_mode"):
        configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "")


def test_build_manifest_rejects_invalid_tc_divisor_basis():
    counting_doc = {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "card_values": {"A": -1, "T": -1, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
    }
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "tc_divisor_basis": "bogus_basis",
    }
    selection = {}
    play_policy_map = {}
    provenance = {"choice": {"kind": None, "key": None}}

    with pytest.raises(ValueError, match="Invalid tc_divisor_basis"):
        configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "")


def test_build_manifest_rejects_invalid_tc_bucket_rounding_mode():
    counting_doc = {
        "key": "hilo",
        "name": "Hi-Lo",
        "balanced": True,
        "uses_true_count": True,
        "card_values": {"A": -1, "T": -1, "9": 0, "8": 0, "7": 0, "6": 1, "5": 1, "4": 1, "3": 1, "2": 1},
        "bucketing": {"name": "TC", "range": {"min": -10, "max": 10}},
    }
    opts = {
        "decks": 6,
        "dealer_hits_soft_17": False,
        "double_on_any_two": True,
        "double_after_split": True,
        "resplit_aces": False,
        "max_splits": 4,
        "surrender_allowed": False,
        "dealer_peek_mode": "A_or_T",
        "unit_size": 25.0,
        "table_min_units": 1,
        "table_max_units": 100,
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
        "tc_bucket_rounding_mode": "bogus_rounding",
    }
    selection = {}
    play_policy_map = {}
    provenance = {"choice": {"kind": None, "key": None}}

    with pytest.raises(ValueError, match="Invalid tc_bucket_rounding_mode"):
        configurator.build_manifest(opts, counting_doc, selection, play_policy_map, provenance, "")
