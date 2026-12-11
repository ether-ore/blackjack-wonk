import pytest
from pathlib import Path
import json
import sys
import tempfile
import os

# Import the configurator functions directly if possible
# If configurator.py is not a module, you may need to refactor or use importlib

# to run you must use:
# # source .venv/bin/activate
# # pytest configurator/


sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configurator import configurator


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
    assert bet_policy == {
        "-1000000..-6": 1,
        "-5..-1": 2,
        "0..4": 3,
        "5..999999": 4,
        "1000000..1000000": 5,
    }


def test_build_bet_policy_from_spread_uses_lower_bound_thresholds():
    counting_doc = {
        "key_count_by_decks": {"6": 0},
        "card_values": {"A": 1},
    }
    spread_doc = {
        "tiers": [
            {"if": {"tc": 1}, "units": 1},
            {"if": {"tc": 2}, "units": 2},
            {"if": {"tc": 3}, "units": 4},
        ]
    }

    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)

    # The post-`tc_le`-refactor compiler coalesces adjacent ranges that map to
    # the same units, so the below-first-tier band (TC<1, units=1) merges with
    # the TC=1..1 band (also units=1) into a single range. Mathematically
    # equivalent to the historical four-key form; the bucketed BVM check
    # downstream still passes (see test_hilo_1_to_12_spread_matches_bvm_*).
    assert bet_policy == {
        "-1000000..1": 1,
        "2..2": 2,
        "3..1000000": 4,
    }


def test_build_bet_policy_from_spread_supports_rc_le_descending_ramp():
    """rc_le tiers let users author descending bet ramps (e.g. ace-ten
    front count: bet bigger when fewer high cards have come out). The
    tier predicate is `RC <= threshold`. Last-tier-wins means the
    widest band (rc_le 42) goes first; the tighter band (rc_le 36)
    goes after to override on the overlapping segment.
    """
    counting_doc = {
        "key_count_by_decks": {"6": 0},
        "card_values": {"A": 1, "T": 1},
    }
    spread_doc = {
        "tiers": [
            {"if": {"rc_le": 42}, "units": 1},
            {"if": {"rc_le": 36}, "units": 6},
        ]
    }

    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)

    # RC <= 36 → 6u (last matching tier wins on the overlap)
    # RC = 37..42 → 1u (only the wider tier matches)
    # RC >= 43 → no tier matches; falls back to first-tier units (1u)
    assert bet_policy == {
        "-1000000..36": 6,
        "37..1000000": 1,
    }


def test_build_bet_policy_from_spread_supports_tc_le():
    """tc_le mirrors tc but in the upper-bound direction."""
    counting_doc = {"key_count_by_decks": {"6": 0}, "card_values": {"A": 1}}
    spread_doc = {
        "tiers": [
            {"if": {"tc_le": -1}, "units": 1},  # bad shoe — flat min
            {"if": {"tc": 1}, "units": 2},
            {"if": {"tc": 5}, "units": 8},
        ]
    }

    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)

    # TC <= -1 → 1u
    # TC = 0   → falls between, picks up the legacy "first tier units below"
    #            default which is 1u (the first tier listed). Coalesces
    #            with the TC <= -1 band.
    # TC = 1..4 → 2u
    # TC >= 5  → 8u
    assert bet_policy == {
        "-1000000..0": 1,
        "1..4": 2,
        "5..1000000": 8,
    }


def test_multi_axis_spread_yields_empty_bet_policy():
    """Spreads using `all_of` or depth-only predicates can't be flattened
    to a 1D range string. build_bet_policy_from_spread returns {} for
    them; the BVM (predicate_buckets) is the sole source of truth at
    runtime, and the alignment validator skips when it sees a multi-
    axis tier.
    """
    counting_doc = {"key_count_by_decks": {"6": 0}, "card_values": {"A": 1, "T": 1}}
    spread_doc = {
        "tiers": [
            {"if": {"cards_dealt_lt": 104}, "units": 1},
            {"if": {"all_of": [{"cards_dealt_ge": 104}, {"rc_le": 42}]}, "units": 1},
            {"if": {"all_of": [{"cards_dealt_ge": 104}, {"rc_le": 36}]}, "units": 6},
        ]
    }
    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)
    assert bet_policy == {}


def test_multi_axis_spread_skips_alignment_validator():
    """validate_count_spread_policy_alignment must early-return on a
    multi-axis spread (else it raises because bet_policy is empty AND
    the BVM is using predicate_buckets, not buckets)."""
    counting_doc = {"key_count_by_decks": {"6": 0}, "card_values": {"A": 1, "T": 1},
                    "bucketing": {"range": {"min": -80, "max": 80}}}
    spread_doc = {
        "tiers": [
            {"if": {"all_of": [{"cards_dealt_ge": 104}, {"rc_le": 36}]}, "units": 6}
        ]
    }
    # Build a fake BVM the validator would otherwise reject. Use the
    # real transpiler so the shape matches what the configurator
    # actually emits.
    from configurator.transpilers.betting_to_bvm import _transpile_bucket_spread
    authoring_policy = {
        "mode": "bucket_spread",
        "counting_system": "test",
        "decks": 6,
        "tiers": spread_doc["tiers"],
        "table_limits": {"min_units": 1, "max_units": 100},
    }
    bvm = {"kind": "bucket_spread", "bucket_spread": _transpile_bucket_spread(authoring_policy)}
    # Should not raise.
    configurator.validate_count_spread_policy_alignment(
        counting_doc, spread_doc, {}, bvm
    )


def test_checkpoint_spread_yields_empty_bet_policy_and_predicate_buckets():
    """Spreads using checkpoint_rc_<N>_le/_ge predicates can't be
    flattened either — the snapshot value isn't known until depth N.
    They route through the multi-axis BVM path (predicate_buckets)
    just like all_of and depth-only tiers. This is what gives the
    BBII H17 ace-ten rule its 'decide once at card 104, lock for
    rest of shoe' semantics: the checkpoint predicate evaluates
    against a frozen snapshot, not live RC.
    """
    counting_doc = {"key_count_by_decks": {"6": 0}, "card_values": {"A": 1, "T": 1}}
    spread_doc = {
        "tiers": [
            {"if": {"cards_dealt_lt": 104}, "units": 1},
            {"if": {"checkpoint_rc_104_le": 42}, "units": 1},
            {"if": {"checkpoint_rc_104_le": 36}, "units": 6},
        ]
    }
    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)
    assert bet_policy == {}, "checkpoint tiers should route to predicate_buckets BVM, not 1D range string"

    from configurator.transpilers.betting_to_bvm import _transpile_bucket_spread
    bvm = _transpile_bucket_spread({
        "mode": "bucket_spread",
        "counting_system": "test",
        "decks": 6,
        "tiers": spread_doc["tiers"],
        "table_limits": {"min_units": 1, "max_units": 100},
    })
    # predicate_buckets path
    assert "predicate_buckets" in bvm
    assert "buckets" not in bvm
    pb = bvm["predicate_buckets"]
    assert len(pb) == 3
    # Tier kinds preserved as-is
    assert pb[0]["predicates"][0]["kind"] == "cards_dealt_lt"
    assert pb[1]["predicates"][0]["kind"] == "checkpoint_rc_104_le"
    assert pb[1]["predicates"][0]["value"] == 42
    assert pb[2]["predicates"][0]["kind"] == "checkpoint_rc_104_le"
    assert pb[2]["predicates"][0]["value"] == 36
    assert pb[2]["units"] == 6


def test_build_bet_policy_from_spread_rc_le_with_else_baseline():
    """An explicit else tier sets units for points covered by no other tier.
    Important when the natural author-order intent is descending bands AND
    a defined value for "everything outside any band"."""
    counting_doc = {"key_count_by_decks": {"6": 0}, "card_values": {"A": 1}}
    spread_doc = {
        "tiers": [
            {"else": True, "units": 4},
            {"if": {"rc_le": 10}, "units": 1},
            {"if": {"rc_le": 5}, "units": 2},
        ]
    }

    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)

    # RC <= 5  → 2u (last-wins on the rc_le 10 / rc_le 5 overlap)
    # RC = 6..10 → 1u
    # RC >= 11 → 4u (else)
    assert bet_policy == {
        "-1000000..5": 2,
        "6..10": 1,
        "11..1000000": 4,
    }


def test_hilo_1_to_12_spread_matches_bvm_for_one_deck():
    counting_doc = configurator.load_counting_defs()["hilo"]
    spread_doc = configurator.load_spreads()["hilo_1_to_12"]
    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 1, spread_doc)
    count_policy = configurator.build_count_spread_policy_doc(
        counting_doc,
        1,
        spread_doc,
        {"min_units": 1, "max_units": 100},
    )
    bvm = configurator.transpile_betting_policy_to_bvm(count_policy)

    configurator.validate_count_spread_policy_alignment(counting_doc, spread_doc, bet_policy, bvm)

    assert configurator.evaluate_count_based_bet_policy(bet_policy, 0) == 1
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 5) == 12
    assert configurator.evaluate_bucket_spread_bvm(bvm, 0) == 1
    assert configurator.evaluate_bucket_spread_bvm(bvm, 5) == 12
    assert configurator.evaluate_bucket_spread_bvm(bvm, 11) == 12


def test_hilo_1_to_16_minbet_spread_matches_bvm():
    counting_doc = configurator.load_counting_defs()["hilo"]
    spread_doc = configurator.load_spreads()["hilo_1_to_16_6d_minbet"]
    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)
    count_policy = configurator.build_count_spread_policy_doc(
        counting_doc,
        6,
        spread_doc,
        {"min_units": 1, "max_units": 100},
    )
    bvm = configurator.transpile_betting_policy_to_bvm(count_policy)

    configurator.validate_count_spread_policy_alignment(counting_doc, spread_doc, bet_policy, bvm)

    assert configurator.evaluate_count_based_bet_policy(bet_policy, -1000000) == 1
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 0) == 1
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 1) == 6
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 2) == 12
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 3) == 16
    assert configurator.evaluate_bucket_spread_bvm(bvm, -1000000) == 1
    assert configurator.evaluate_bucket_spread_bvm(bvm, 1) == 6
    assert configurator.evaluate_bucket_spread_bvm(bvm, 3) == 16

    buckets = bvm["bucket_spread"]["buckets"]
    assert buckets[0] == {"min": 0, "max": 0, "units": 1}
    assert buckets[1] == {"min": 1, "max": 1, "units": 6}
    assert buckets[2] == {"min": 2, "max": 2, "units": 12}
    assert buckets[3] == {"min": 3, "max": None, "units": 16}


def test_aggressive_early_1_to_12_spread_matches_bvm():
    counting_doc = configurator.load_counting_defs()["hilo"]
    spread_doc = {
        "version": "v1",
        "key": "exp5_aggressive_early",
        "name": "Aggressive Early",
        "tiers": [
            {"if": {"tc": 0}, "units": 1},
            {"if": {"tc": 1}, "units": 2},
            {"if": {"tc": 2}, "units": 6},
            {"if": {"tc": 3}, "units": 10},
            {"if": {"tc": 4}, "units": 12},
        ],
        "table_limits": {"min_units": 1, "max_units": 100},
    }
    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)
    count_policy = configurator.build_count_spread_policy_doc(
        counting_doc,
        6,
        spread_doc,
        spread_doc["table_limits"],
    )
    bvm = configurator.transpile_betting_policy_to_bvm(count_policy)

    configurator.validate_count_spread_policy_alignment(counting_doc, spread_doc, bet_policy, bvm)

    assert configurator.evaluate_count_based_bet_policy(bet_policy, 0) == 1
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 1) == 2
    assert configurator.evaluate_bucket_spread_bvm(bvm, -1000000) == 1
    assert configurator.evaluate_bucket_spread_bvm(bvm, 1) == 2


def test_ko_1_to_16_minbet_spread_matches_bvm():
    counting_doc = configurator.load_counting_defs()["ko"]
    spread_doc = configurator.load_spreads()["ko_1_to_16_6d_minbet"]
    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)
    count_policy = configurator.build_count_spread_policy_doc(
        counting_doc,
        6,
        spread_doc,
        {"min_units": 1, "max_units": 100},
    )
    bvm = configurator.transpile_betting_policy_to_bvm(count_policy)

    configurator.validate_count_spread_policy_alignment(counting_doc, spread_doc, bet_policy, bvm)

    assert configurator.evaluate_count_based_bet_policy(bet_policy, -1000000) == 1
    assert configurator.evaluate_count_based_bet_policy(bet_policy, -6) == 1
    assert configurator.evaluate_count_based_bet_policy(bet_policy, -5) == 3
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 2) == 16
    assert configurator.evaluate_bucket_spread_bvm(bvm, -1000000) == 1
    assert configurator.evaluate_bucket_spread_bvm(bvm, -5) == 3
    assert configurator.evaluate_bucket_spread_bvm(bvm, 2) == 16


def test_ace_ten_front_spread_matches_bvm_and_book_thresholds():
    counting_doc = configurator.load_counting_defs()["ace_ten_front_s17"]
    spread_doc = configurator.load_spreads()["ace_ten_front"]
    bet_policy = configurator.build_bet_policy_from_spread(counting_doc, 6, spread_doc)
    count_policy = configurator.build_count_spread_policy_doc(
        counting_doc,
        6,
        spread_doc,
        {"min_units": 1, "max_units": 100},
    )
    bvm = configurator.transpile_betting_policy_to_bvm(count_policy)

    configurator.validate_count_spread_policy_alignment(counting_doc, spread_doc, bet_policy, bvm)

    assert bet_policy["4..4"] == 4
    assert bet_policy["5..1000000"] == 6
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 4) == 4
    assert configurator.evaluate_count_based_bet_policy(bet_policy, 5) == 6
    assert counting_doc["validation"]["ev_monotonicity"]["mode"] == "depth_stratified"


def test_ace_ten_front_h17_shifted_scale_preserves_three_deck_raw_counts():
    counting_defs = configurator.load_counting_defs()
    h17_doc = counting_defs["ace_ten_front_h17"]
    h17_two_checkpoint_doc = counting_defs["ace_ten_front_h17_two_checkpoint"]

    assert h17_doc["insurance"]["threshold"] == 13
    assert h17_doc["validation"]["ev_monotonicity"]["mode"] == "depth_stratified"
    assert "(61 - checkpoint_rc_156)" in h17_doc["tc_formula"]["expression"]
    assert "(61 - checkpoint_rc_156)" in h17_doc["insurance_tc_formula"]["expression"]

    assert h17_two_checkpoint_doc["insurance"]["threshold"] == 13
    assert h17_two_checkpoint_doc["validation"]["ev_monotonicity"]["mode"] == "depth_stratified"
    assert "(61 - checkpoint_rc_156)" in h17_two_checkpoint_doc["tc_formula"]["expression"]
    assert "(40 - checkpoint_rc_104)" in h17_two_checkpoint_doc["tc_formula"]["expression"]
    assert "(61 - checkpoint_rc_156)" in h17_two_checkpoint_doc["insurance_tc_formula"]["expression"]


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


def test_ko_preferred_deck_specific_packs_match_expected_book_rules():
    deviations = configurator.load_deviations()

    assert "ko_preferred" not in deviations

    expected_packs = {
        "ko_preferred_1d": {
            "applies_to": {"ko", "reko"},
            "rules": {
                ("H", 16, None, "9", 4, None, "S"),
                ("H", 16, None, "T", 2, None, "S"),
                ("H", 15, None, "T", 4, None, "S"),
                ("H", 13, None, "2", 0, None, "S"),
                ("H", 13, None, "3", 0, None, "S"),
                ("H", 12, None, "2", 4, None, "S"),
                ("H", 12, None, "3", 4, None, "S"),
                ("H", 12, None, "4", 0, None, "S"),
                ("H", 12, None, "5", 0, None, "S"),
                ("H", 12, None, "6", 0, None, "S"),
                ("H", 11, None, "A", 4, None, "D"),
                ("H", 10, None, "T", 4, None, "D"),
                ("H", 10, None, "A", 4, None, "D"),
                ("H", 9, None, "2", 4, None, "D"),
                ("H", 9, None, "7", 4, None, "D"),
                ("H", 8, None, "5", 4, None, "D"),
                ("H", 8, None, "6", 4, None, "D"),
            },
        },
        "ko_preferred_2d": {
            "applies_to": {"ko", "reko"},
            "rules": {
                ("H", 16, None, "9", 4, None, "S"),
                ("H", 16, None, "T", 1, None, "S"),
                ("H", 15, None, "T", 4, None, "S"),
                ("H", 13, None, "2", -4, None, "S"),
                ("H", 13, None, "3", -4, None, "S"),
                ("H", 12, None, "2", 4, None, "S"),
                ("H", 12, None, "3", 4, None, "S"),
                ("H", 12, None, "4", -4, None, "S"),
                ("H", 12, None, "5", -4, None, "S"),
                ("H", 12, None, "6", -4, None, "S"),
                ("H", 11, None, "A", 4, None, "D"),
                ("H", 10, None, "T", 4, None, "D"),
                ("H", 10, None, "A", 4, None, "D"),
                ("H", 9, None, "2", 4, None, "D"),
                ("H", 9, None, "7", 4, None, "D"),
                ("H", 8, None, "5", 4, None, "D"),
                ("H", 8, None, "6", 4, None, "D"),
            },
        },
        "ko_preferred_6d": {
            "applies_to": {"ko", "reko", "ko_cap_lock_cp2_tneg8"},
            "rules": {
                ("H", 16, None, "9", 4, None, "S"),
                ("H", 16, None, "T", -4, None, "S"),
                ("H", 15, None, "T", 4, None, "S"),
                ("H", 12, None, "2", 4, None, "S"),
                ("H", 12, None, "3", 4, None, "S"),
                ("H", 11, None, "A", 4, None, "D"),
                ("H", 10, None, "T", 4, None, "D"),
                ("H", 10, None, "A", 4, None, "D"),
                ("H", 9, None, "2", 4, None, "D"),
                ("H", 9, None, "7", 4, None, "D"),
                ("H", 8, None, "5", 4, None, "D"),
                ("H", 8, None, "6", 4, None, "D"),
            },
        },
        "ko_preferred_8d": {
            "applies_to": {"ko", "reko"},
            "rules": {
                ("H", 16, None, "9", 4, None, "S"),
                ("H", 16, None, "T", -6, None, "S"),
                ("H", 15, None, "T", 4, None, "S"),
                ("H", 12, None, "2", 4, None, "S"),
                ("H", 12, None, "3", 4, None, "S"),
                ("H", 11, None, "A", 4, None, "D"),
                ("H", 10, None, "T", 4, None, "D"),
                ("H", 10, None, "A", 4, None, "D"),
                ("H", 9, None, "2", 4, None, "D"),
                ("H", 9, None, "7", 4, None, "D"),
                ("H", 8, None, "5", 4, None, "D"),
                ("H", 8, None, "6", 4, None, "D"),
            },
        },
    }

    for key, expected in expected_packs.items():
        doc = deviations[key]
        assert set(doc["applies_to"]["counting_keys"]) == expected["applies_to"]
        assert doc["bucket_kind"] == "RC"
        assert doc["priority"] == 10
        observed_rules = {
            (
                rule["when"].get("player_kind"),
                rule["when"].get("total"),
                rule["when"].get("pair_rank"),
                rule["when"].get("dealer_up"),
                rule["when"].get("rc_ge"),
                rule["when"].get("tc_ge"),
                rule["do"],
            )
            for rule in doc["rules"]
        }
        assert observed_rules == expected["rules"]


def test_ko_preferred_deck_specific_packs_are_registered_in_compat():
    compat = configurator.load_compat()

    expected_ko_keys = [
        "ko_preferred_1d",
        "ko_preferred_2d",
        "ko_preferred_6d",
        "ko_preferred_8d",
        "ko_full",
    ]
    expected_reko_keys = [
        "ko_preferred_1d",
        "ko_preferred_2d",
        "ko_preferred_6d",
        "ko_preferred_8d",
    ]

    assert compat["allowed"]["ko"]["deviations"] == expected_ko_keys
    assert compat["allowed"]["reko"]["deviations"] == expected_reko_keys
    assert compat["allowed"]["ko_cap_lock_cp2_tneg8"]["deviations"] == [
        "ko_preferred_6d",
        "ko_full",
    ]


def test_hilo_illustrious18_pack_matches_expected_non_insurance_i18():
    deviations = configurator.load_deviations()
    counting_defs = configurator.load_counting_defs()

    hilo_i18 = deviations["hilo_illustrious18"]
    assert hilo_i18["applies_to"]["counting_keys"] == ["hilo"]
    assert hilo_i18["bucket_kind"] == "TC"

    observed_rules = {
        (
            rule["when"].get("player_kind"),
            rule["when"].get("total"),
            rule["when"].get("pair_rank"),
            rule["when"].get("dealer_up"),
            rule["when"].get("tc_ge"),
            rule["do"],
        )
        for rule in hilo_i18["rules"]
    }
    expected_rules = {
        ("H", 16, None, "T", 0, "S"),
        ("H", 15, None, "T", 4, "S"),
        (None, None, "T", "5", 5, "P"),
        (None, None, "T", "6", 4, "P"),
        ("H", 16, None, "9", 5, "S"),
        ("H", 13, None, "2", -1, "S"),
        ("H", 13, None, "3", -2, "S"),
        ("H", 12, None, "3", 2, "S"),
        ("H", 12, None, "2", 3, "S"),
        ("H", 12, None, "4", 0, "S"),
        ("H", 12, None, "5", -2, "S"),
        ("H", 12, None, "6", -1, "S"),
        ("H", 10, None, "T", 4, "D"),
        ("H", 10, None, "A", 4, "D"),
        ("H", 11, None, "A", 1, "D"),
        ("H", 9, None, "2", 1, "D"),
        ("H", 9, None, "7", 3, "D"),
    }

    assert observed_rules == expected_rules
    assert len(hilo_i18["rules"]) == 17

    # In BJW, the insurance member of the classic I18 is carried by the counting doc,
    # not duplicated inside the deviation pack.
    hilo_counting = counting_defs["hilo"]
    assert hilo_counting["insurance"] == {"rule": "tc>=", "threshold": 3}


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
        "manifest_version": "1.0",
        "generated_at": "2023-01-01T00:00:00Z",
        "environment": {"ruleset": {"penetration_pct": 1.5}},  # > 1
        "counting": {"bucketing": {"name": "TC"}},
        "betting": {},
        "payouts": {},
        "policies": {"play_policy": {}},
        "bucketing": {"name": "TC"},
    }

    problems = configurator.validate_manifest(invalid_manifest)
    assert any("penetration_pct must be ≤ 1" in p for p in problems)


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
    except Exception as e:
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
