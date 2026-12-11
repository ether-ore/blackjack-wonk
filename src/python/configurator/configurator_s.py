#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch/Scriptable Manifest Configurator (non-interactive)

Usage:
  python3 configurator_s.py [OPTIONS]

All options correspond to the interactive prompts in configurator.py, with the same defaults.
"""
import argparse
import sys
from copy import deepcopy
from .configurator import (
    load_counting_defs,
    load_spreads,
    load_policies,
    load_entry_policies,
    load_compat,
    PLAY_STRATEGY_BASIS_DETAILS,
    rules_code_human,
    build_manifest,
    DEFAULT_PLAY_STRATEGY_BASIS,
    compile_play_policy_map,
    play_policy_code_candidates,
    play_strategy_basis_details,
    resolve_play_policy_selection,
    validate_manifest,
    load_deviations,
    load_errors,
    validate_error_pack,
    expand_error_pack_scope,
    build_bet_policy_from_spread,
    save_json,
    sha256_of,
    compute_sim_hash,
    load_cache,
    save_cache,
    inputs_signature,
    HERE,
    REPO_ROOT,
    load_output_paths_config,
    get_manifest_output_dir,
    determine_manifest_kind,
    DEFAULT_SHUFFLE_PRNG_VARIANT,
    SHUFFLE_PRNG_VARIANTS,
)
from pathlib import Path
from datetime import datetime
import json
from .compat_utils import (
    get_allowed_deviations,
    compute_canonical_stack_id,
    validate_stack_priorities,
    canonicalize_stack_packs,
)


def main():
    parser = argparse.ArgumentParser(
        description="Blackjack Batch Manifest Configurator (non-interactive)",
        epilog="""
EXAMPLES:
  # Generate 6-deck H17 DOA DAS LS Hi-Lo manifest
  python3 -m configurator.configurator_s --decks 6 --dealer_hits_soft_17 \\
    --double_on_any_two --double_after_split --surrender_allowed \\
    --dealer_peek_mode A_or_T --penetration_pct 75 \\
    --play_strategy_basis simple_composite \\
    --counting_key hilo --spread_key hilo_1_to_12_common \\
    --deviations_key hilo_illustrious18 --seed 12345

  # Generate 1-deck S17 DOA manifest with KO
  python3 -m configurator.configurator_s --decks 1 \\
    --double_on_any_two --dealer_peek_mode A_or_T --penetration_pct 70 \\
    --play_strategy_basis simple_composite \\
    --counting_key ko --spread_key ko_1_to_8_common_v2 \\
    --deviations_key ko_preferred --seed 12345

  # Force regeneration of existing manifest
  python3 -m configurator.configurator_s --decks 6 --counting_key hilo \\
    --play_strategy_basis simple_composite \\
    --spread_key hilo_1_to_12_common --force

For more information, see: docs/concepts/claude_code_first_look.md
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--decks", type=int, choices=[1, 2, 4, 6, 8], default=6,
                       help="Number of decks (default: 6)")
    parser.add_argument("--dealer_hits_soft_17", action="store_true", default=False,
                       help="Dealer hits soft 17 (H17), default is stand soft 17 (S17)")

    # Double on any two (DOA) vs D10 (double on 10/11 only)
    double_group = parser.add_mutually_exclusive_group()
    double_group.add_argument("--double_on_any_two", dest="double_on_any_two", action="store_true",
                             help="Allow doubling on any initial two cards (DOA, default)")
    double_group.add_argument("--no_double_on_any_two", dest="double_on_any_two", action="store_false",
                             help="Restrict doubling to 10/11 only (D10)")
    parser.set_defaults(double_on_any_two=True)  # Default to DOA

    das_group = parser.add_mutually_exclusive_group()
    das_group.add_argument("--double_after_split", dest="double_after_split", action="store_true",
                           help="Allow doubling after split (DAS, default)")
    das_group.add_argument("--no_double_after_split", dest="double_after_split", action="store_false",
                           help="Disallow doubling after split (NDAS)")
    parser.set_defaults(double_after_split=True)  # Default to DAS
    parser.add_argument("--resplit_aces", action="store_true", default=False,
                       help="Allow resplitting aces (RSA)")
    parser.add_argument("--max_splits", type=int, choices=[1, 2, 3, 4], default=4,
                       help="Maximum number of splits allowed (default: 4)")
    parser.add_argument("--blackjack_pays", type=float, choices=[1.5, 1.2], default=1.5,
                       help="Blackjack payout ratio: 1.5 = 3:2 (default), 1.2 = 6:5. "
                            "Non-default adds a BJ65 rules token to the manifest name.")
    parser.add_argument("--surrender_allowed", action="store_true", default=False,
                       help="Enable late surrender (LS)")
    parser.add_argument("--dealer_peek_mode", choices=["A_only", "A_or_T", "none"], default="A_or_T",
                       help="Dealer peek mode (default: A_or_T)")
    parser.add_argument("--unit_size", type=float, default=1.0)
    parser.add_argument("--table_min_units", type=int, default=1)
    parser.add_argument("--table_max_units", type=int, default=100)
    parser.add_argument(
        "--penetration_pct", type=float, default=75.0, help="Penetration percentage (0-100), converted to fraction"
    )
    parser.add_argument("--burn_cards", type=int, default=1,
                       help="Number of face-down burn cards removed at start of each shoe (default: 1)")
    parser.add_argument("--total-players", "--total_players", dest="total_players", type=int, default=1,
                       help="Total occupied seats at the table including the primary (1-7). Default 1 = heads-up. "
                            "Replaces the legacy --shadow_players_to_right. To replicate the old default of 3 "
                            "right-side basic-strategy co-seats at first-base, use --total-players 4 --player-seat 1.")
    parser.add_argument("--player-seat", "--player_seat", dest="player_seat", type=int, default=1,
                       help="The seat number (1-7) the primary player occupies, counted from first base. "
                            "Default 1 = first base. Must satisfy 1 <= player_seat <= total_players.")
    parser.add_argument(
        "--seat-policy",
        action="append",
        default=[],
        metavar="SEAT=KEY",
        help="Phase 2: assign a count-blind play policy to a non-primary co-seat. "
             "SEAT is a seat number (1..total_players, not equal to player_seat). KEY is "
             "either an authored seat-style file under data/rules/policy/seat_styles/ "
             "(e.g. dealer_mimic_h17, dealer_mimic_s17, never_bust) or one of the aliases "
             "basic_strategy / composition_dependent_basic / never_surrender (resolved at "
             "config time to the rule cell's existing per-cell policy). Co-seats with no "
             "explicit assignment default to basic_strategy. Repeatable; e.g. "
             "--seat-policy 2=dealer_mimic_h17 --seat-policy 4=never_bust",
    )
    parser.add_argument(
        "--seat-mistake-model",
        action="append",
        default=[],
        metavar="SEAT=KEY",
        help="Phase 3: assign a mistake-rate model to a non-primary co-seat. "
             "SEAT is a seat number (1..total_players, not equal to player_seat). KEY is "
             "an authored mistake-model file under data/rules/mistake_models/ "
             "(e.g. expert_co_seat_v1, casual_co_seat_v1, weak_co_seat_v1). Co-seats with "
             "no explicit assignment carry no mistake model and behave as if assigned "
             "expert_co_seat_v1 (zero rates). Repeatable; e.g. "
             "--seat-mistake-model 2=casual_co_seat_v1 --seat-mistake-model 4=weak_co_seat_v1",
    )
    parser.add_argument(
        "--tc_divisor_mode",
        choices=["full_deck", "half_deck", "quarter_deck", "continuous"],
        default="half_deck",
        help="True-count divisor rounding mode (default: half_deck)",
    )
    parser.add_argument(
        "--tc_divisor_basis",
        choices=["cards_remaining", "cards_dealt"],
        default="cards_remaining",
        help="True-count divisor basis (default: cards_remaining)",
    )
    parser.add_argument(
        "--tc_bucket_rounding_mode",
        choices=["away_from_zero", "nearest", "floor"],
        default="away_from_zero",
        help="True-count integer bucket rounding mode (default: away_from_zero)",
    )
    parser.add_argument("--observer_count", type=str, default=None,
                       help="Embed a passive observer counting spec (e.g. hilo) "
                            "into manifest.observer_count for "
                            "--enable-observer-count-telemetry runs (v9.1).")
    parser.add_argument("--random_source", choices=["preshuffled_binary", "prng"], default="prng",
                       help="Random source type (default: prng)")
    parser.add_argument("--offset", type=int, default=0,
                       help="Binary deck offset for parallel simulations")
    parser.add_argument("--seed", type=int, default=12345,
                       help="PRNG seed for reproducibility (default: 12345)")
    parser.add_argument(
        "--shuffle_prng_variant",
        choices=list(SHUFFLE_PRNG_VARIANTS),
        default=DEFAULT_SHUFFLE_PRNG_VARIANT,
        help=f"Shuffle PRNG variant for PRNG manifests (default: {DEFAULT_SHUFFLE_PRNG_VARIANT})",
    )
    parser.add_argument("--hit_split_aces", action="store_true", default=False,
                       help="Allow hitting split aces (rare rule)")
    parser.add_argument("--double_after_split_aces", action="store_true", default=False,
                       help="Allow doubling after split aces (rare rule)")
    parser.add_argument("--double_on_split_aces", action="store_true", default=False,
                       help="Allow doubling on split aces (rare rule)")
    parser.add_argument("--double_on_split_tens", action="store_true", default=False,
                       help="Allow doubling on split tens (rare rule)")
    parser.add_argument("--no_peek_blackjack_pays_1to1", action="store_true", default=False,
                       help="No-peek rule with 1:1 BJ payout (European style)")
    parser.add_argument("--counting_key", type=str, required=True,
                       help="Counting system (e.g., hilo, ko, reko, red_seven)")
    parser.add_argument("--spread_key", type=str,
                       help="Bet spread key (e.g., hilo_1_to_12_common)")
    parser.add_argument("--strategy_key", type=str,
                       help="Play strategy key (overrides auto-detection)")
    parser.add_argument("--kelly_key", type=str, choices=["kelly_full", "kelly_half", "kelly_full_ko", "kelly_half_ko"],
                       help="Kelly criterion betting mode")
    parser.add_argument("--entry_policy_key", type=str,
                       help="Entry/exit policy (e.g., wonging)")
    parser.add_argument("--wonging-other-players", type=int,
                       help="Number of other players at table when wonging sit-out (1-5)")
    parser.add_argument("--wonging-max-observed-rounds", type=int,
                       help="Max observed rounds (including sit-outs) before terminating")
    parser.add_argument("--deviations_key", type=str,
                       help="[Deprecated] Single deviations key. Use --deviation_keys instead.")
    parser.add_argument("--deviation_keys", type=str,
                       help="Comma-separated deviation pack keys (e.g., hilo_illustrious18,rule_of_45). "
                            "Multiple keys build a deviation_stack in the manifest.")
    parser.add_argument("--error_keys", type=str,
                       help="Comma-separated basic-strategy ERROR pack keys from data/rules/errors/ "
                            "(e.g., stand_hard16_vT). Builds policies.errors — deterministic WRONG "
                            "plays priced for their cost. MUTUALLY EXCLUSIVE with --deviation_keys/"
                            "--deviations_key (error/deviation precedence decision C).")
    parser.add_argument(
        "--play_strategy_basis",
        type=str,
        required=True,
        choices=sorted(PLAY_STRATEGY_BASIS_DETAILS.keys()),
        help=(
            "Play strategy basis: pure_basic, simple_composite, extended_composite_v1, or exact_deck. "
            "Required so manifest generation is explicit about the play-policy basis."
        ),
    )
    parser.add_argument(
        "--manifest_kind",
        type=str,
        help="Manifest kind label (e.g., play, forced_state, deviation_discovery). "
             "If omitted, forced_state manifests are auto-labeled; otherwise defaults to play.",
    )
    parser.add_argument("--force", action="store_true", default=False,
                       help="Force regeneration even if cached manifest exists")
    # Forced-state (optional, opt-in)
    parser.add_argument("--forced_state", action="store_true", default=False,
                       help="Enable forced-state sampling (opt-in)")
    parser.add_argument("--forced_count_min", type=float,
                       help="Forced-state count min (RC/TC bucket value)")
    parser.add_argument("--forced_count_max", type=float,
                       help="Forced-state count max (RC/TC bucket value)")
    parser.add_argument("--forced_count_name", choices=["RC", "TC", "RC_per_deck", "bucket"],
                       help="Forced-state count dimension (default: bucketing name)")
    parser.add_argument("--forced_decks_remaining_min", type=float,
                       help="Forced-state decks remaining min (default: 0)")
    parser.add_argument("--forced_decks_remaining_max", type=float,
                       help="Forced-state decks remaining max (default: decks)")
    parser.add_argument("--forced_accepted_hands", type=int, default=100000000,
                       help="Forced-state accepted hands target (default: 100,000,000)")
    parser.add_argument("--forced_max_rounds", type=int, default=10000000000,
                       help="Forced-state max rounds cap; 0 means no cap (default: 10,000,000,000)")
    args = parser.parse_args()

    if args.burn_cards < 0:
        print("[ERROR] --burn_cards must be >= 0.")
        sys.exit(1)

    if not (1 <= args.total_players <= 7):
        print(f"[ERROR] --total-players must be in 1..7 (got {args.total_players}).")
        sys.exit(1)
    if not (1 <= args.player_seat <= args.total_players):
        print(f"[ERROR] --player-seat must satisfy 1 <= player_seat <= total_players "
              f"(got player_seat={args.player_seat}, total_players={args.total_players}).")
        sys.exit(1)

    # Phase 2: parse --seat-policy SEAT=KEY entries into a {seat: key} dict.
    seat_policies: dict = {}
    for raw in (args.seat_policy or []):
        if "=" not in raw:
            print(f"[ERROR] --seat-policy must be SEAT=KEY (got {raw!r}).")
            sys.exit(1)
        seat_str, key = raw.split("=", 1)
        try:
            seat_num = int(seat_str)
        except ValueError:
            print(f"[ERROR] --seat-policy seat number must be an integer (got {seat_str!r}).")
            sys.exit(1)
        if not (1 <= seat_num <= args.total_players):
            print(f"[ERROR] --seat-policy seat={seat_num} is out of range for "
                  f"total_players={args.total_players}.")
            sys.exit(1)
        if seat_num == args.player_seat:
            print(f"[ERROR] --seat-policy may not target the primary seat "
                  f"(player_seat={args.player_seat}). The primary uses the manifest's "
                  f"top-level policies.play_policy.")
            sys.exit(1)
        if seat_num in seat_policies:
            print(f"[ERROR] --seat-policy seat={seat_num} specified more than once.")
            sys.exit(1)
        if not key:
            print(f"[ERROR] --seat-policy seat={seat_num} has empty KEY.")
            sys.exit(1)
        seat_policies[seat_num] = key

    # Phase 3: parse --seat-mistake-model SEAT=KEY entries into a {seat: key} dict.
    seat_mistakes: dict = {}
    for raw in (args.seat_mistake_model or []):
        if "=" not in raw:
            print(f"[ERROR] --seat-mistake-model must be SEAT=KEY (got {raw!r}).")
            sys.exit(1)
        seat_str, key = raw.split("=", 1)
        try:
            seat_num = int(seat_str)
        except ValueError:
            print(f"[ERROR] --seat-mistake-model seat number must be an integer (got {seat_str!r}).")
            sys.exit(1)
        if not (1 <= seat_num <= args.total_players):
            print(f"[ERROR] --seat-mistake-model seat={seat_num} is out of range for "
                  f"total_players={args.total_players}.")
            sys.exit(1)
        if seat_num == args.player_seat:
            print(f"[ERROR] --seat-mistake-model may not target the primary seat "
                  f"(player_seat={args.player_seat}). Primary mistake models are out of "
                  f"scope in v1; only co-seats can carry one.")
            sys.exit(1)
        if seat_num in seat_mistakes:
            print(f"[ERROR] --seat-mistake-model seat={seat_num} specified more than once.")
            sys.exit(1)
        if not key:
            print(f"[ERROR] --seat-mistake-model seat={seat_num} has empty KEY.")
            sys.exit(1)
        seat_mistakes[seat_num] = key

    # Build opts
    opts = {
        "decks": args.decks,
        "dealer_hits_soft_17": args.dealer_hits_soft_17,
        "double_on_any_two": args.double_on_any_two,
        "double_after_split": args.double_after_split,
        "resplit_aces": args.resplit_aces,
        "max_splits": args.max_splits,
        "blackjack_pays": args.blackjack_pays,
        "surrender_allowed": args.surrender_allowed,
        "dealer_peek_mode": args.dealer_peek_mode,
        "penetration_pct": args.penetration_pct / 100.0,  # Convert percentage to fraction
        "burn_cards": args.burn_cards,
        "total_players": args.total_players,
        "player_seat": args.player_seat,
        "seat_policies": seat_policies,
        "seat_mistakes": seat_mistakes,
        # Phase 2: surface play_strategy_basis in opts so the seat-style alias
        # resolver can match the primary's basis (the default "basic_strategy"
        # alias for co-seats follows the primary, preserving Phase 1 bit-identity).
        "play_strategy_basis": args.play_strategy_basis,
        "tc_divisor_mode": args.tc_divisor_mode,
        "tc_divisor_basis": args.tc_divisor_basis,
        "tc_bucket_rounding_mode": args.tc_bucket_rounding_mode,
        "table_min_units": args.table_min_units,
        "table_max_units": args.table_max_units,
        "unit_size": args.unit_size,
        "random_source": (
            {"type": args.random_source, "offset": args.offset}
            if args.random_source == "preshuffled_binary"
            else {
                "type": "prng",
                "seed": args.seed,
                "shuffle_prng_variant": args.shuffle_prng_variant,
            }
        ),
        "hit_split_aces": args.hit_split_aces,
        "double_after_split_aces": args.double_after_split_aces,
        "double_on_split_aces": args.double_on_split_aces,
        "double_on_split_tens": args.double_on_split_tens,
        "no_peek_blackjack_pays_1to1": args.no_peek_blackjack_pays_1to1,
    }

    if args.forced_state:
        if args.forced_count_min is None or args.forced_count_max is None:
            print("[ERROR] Forced-state requires --forced_count_min and --forced_count_max.")
            sys.exit(1)
        if args.forced_count_min > args.forced_count_max:
            print("[ERROR] Forced-state count min cannot exceed count max.")
            sys.exit(1)
        decks_remaining_min = 0.0 if args.forced_decks_remaining_min is None else args.forced_decks_remaining_min
        decks_remaining_max = float(args.decks) if args.forced_decks_remaining_max is None else args.forced_decks_remaining_max
        if decks_remaining_min < 0 or decks_remaining_max < 0 or decks_remaining_min > decks_remaining_max:
            print("[ERROR] Forced-state decks_remaining range is invalid.")
            sys.exit(1)
        opts["forced_state"] = {
            "enabled": True,
            "count_min": args.forced_count_min,
            "count_max": args.forced_count_max,
            "count_name": args.forced_count_name,
            "decks_remaining_min": decks_remaining_min,
            "decks_remaining_max": decks_remaining_max,
            "accepted_hands_target": int(args.forced_accepted_hands),
            "max_rounds": int(args.forced_max_rounds),
            "sample_time": "bet_decision",
        }

    # Load assets
    counting_defs = load_counting_defs()
    spreads_defs = load_spreads()
    strategies_defs = load_policies()
    entry_defs = load_entry_policies()
    deviations_defs = load_deviations()
    errors_defs = load_errors()
    compat = load_compat()

    # Counting doc
    if args.counting_key not in counting_defs:
        print(f"[ERROR] Counting key '{args.counting_key}' not found.")
        sys.exit(1)
    counting_doc = counting_defs[args.counting_key]

    # Compatibility allow-lists for selected counting system
    allowed = (compat.get("allowed") or {}).get(args.counting_key)
    if allowed is None:
        print(f"[WARN] No compat mapping for '{args.counting_key}'. Allowing all options.")
        allowed_spreads = set(spreads_defs.keys())
        allowed_strategies = set(strategies_defs.keys())
        allowed_betting_modes = {
            "flat",
            "progression",
            "martingale",
            "pct_progression",
            "labouchere",
            "state_machine",
            "clb",
            "kelly",
        }
        allowed_entry_policies = set(entry_defs.keys())
        allowed_deviations = set(deviations_defs.keys())
    else:
        allowed_spreads = set(allowed.get("count_tiered_spreads") or [])
        allowed_strategies = set(allowed.get("strategies") or [])
        allowed_betting_modes = set(allowed.get("betting_modes") or [])
        allowed_entry_policies = set(allowed.get("entry_policies") or [])
        allowed_deviations = get_allowed_deviations(compat, args.counting_key)

    # Selection with mutual exclusivity validation
    selection = {}
    selection_label = ""

    # Count how many betting modes are specified
    betting_modes_specified = sum([args.spread_key is not None, args.strategy_key is not None, args.kelly_key is not None])

    if betting_modes_specified > 1:
        modes = []
        if args.spread_key:
            modes.append("spread")
        if args.strategy_key:
            modes.append("strategy")
        if args.kelly_key:
            modes.append("kelly")
        print(
            f"[ERROR] Cannot mix betting modes. Choose exactly one of: spread, strategy, or kelly. Found: {', '.join(modes)}"
        )
        sys.exit(1)

    if args.spread_key:
        if args.spread_key not in spreads_defs:
            print(f"[ERROR] Spread key '{args.spread_key}' not found.")
            sys.exit(1)
        if args.spread_key not in allowed_spreads:
            print(
                f"[ERROR] Spread key '{args.spread_key}' is not compatible with counting system '{args.counting_key}'."
            )
            sys.exit(1)
        selection["spread"] = spreads_defs[args.spread_key]
        selection_label = args.spread_key
    elif args.strategy_key:
        if args.strategy_key not in strategies_defs:
            print(f"[ERROR] Strategy key '{args.strategy_key}' not found.")
            sys.exit(1)
        if args.strategy_key not in allowed_strategies:
            print(
                f"[ERROR] Strategy key '{args.strategy_key}' is not compatible with counting system '{args.counting_key}'."
            )
            sys.exit(1)
        selection["strategy"] = strategies_defs[args.strategy_key]
        selection_label = args.strategy_key
    elif args.kelly_key:
        # Load Kelly policy from file
        if args.kelly_key not in strategies_defs:
            print(f"[ERROR] Kelly policy '{args.kelly_key}' not found in policy files.")
            sys.exit(1)
        if "kelly" not in allowed_betting_modes:
            print(
                f"[ERROR] Kelly policy '{args.kelly_key}' is not compatible with counting system '{args.counting_key}'."
            )
            sys.exit(1)
        selection["kelly"] = strategies_defs[args.kelly_key]
        selection_label = args.kelly_key
    if args.entry_policy_key:
        if args.entry_policy_key not in entry_defs:
            print(f"[ERROR] Entry policy key '{args.entry_policy_key}' not found.")
            sys.exit(1)
        if args.entry_policy_key not in allowed_entry_policies:
            print(
                f"[ERROR] Entry policy key '{args.entry_policy_key}' is not compatible with counting system '{args.counting_key}'."
            )
            sys.exit(1)
        entry_doc = deepcopy(entry_defs[args.entry_policy_key])
        if entry_doc.get("when_out") == "sit_out":
            if args.wonging_other_players is not None:
                if not (1 <= args.wonging_other_players <= 5):
                    print("[ERROR] --wonging-other-players must be between 1 and 5.")
                    sys.exit(1)
                entry_doc.setdefault("shadow", {})
                entry_doc["shadow"]["player_count"] = args.wonging_other_players
            if args.wonging_max_observed_rounds is not None:
                if args.wonging_max_observed_rounds < 1:
                    print("[ERROR] --wonging-max-observed-rounds must be >= 1.")
                    sys.exit(1)
                entry_doc.setdefault("shadow", {})
                entry_doc["shadow"]["max_observed_rounds"] = args.wonging_max_observed_rounds
        selection["entry"] = entry_doc
    elif args.wonging_other_players is not None or args.wonging_max_observed_rounds is not None:
        print("[ERROR] Wonging overrides provided without --entry_policy_key.")
        sys.exit(1)
    # Resolve deviation keys — support both --deviation_keys (new) and --deviations_key (deprecated alias)
    _raw_deviation_keys: list[str] = []
    if args.deviation_keys:
        _raw_deviation_keys = [k.strip() for k in args.deviation_keys.split(",") if k.strip()]
    elif args.deviations_key:
        _raw_deviation_keys = [args.deviations_key.strip()]

    if _raw_deviation_keys:
        # Validate each key exists and is compatible with the counting system
        for dk in _raw_deviation_keys:
            if dk not in deviations_defs:
                print(f"[ERROR] Deviations key '{dk}' not found.")
                sys.exit(1)
            if dk not in allowed_deviations:
                print(
                    f"[ERROR] Deviations key '{dk}' is not compatible with counting system '{args.counting_key}'."
                )
                sys.exit(1)

        if len(_raw_deviation_keys) == 1:
            # Single pack — use legacy policies.deviations field
            selection["deviations"] = deviations_defs[_raw_deviation_keys[0]]
        else:
            # Multiple packs — build a deviation_stack with tie-ban check
            pack_list = [deviations_defs[dk] for dk in _raw_deviation_keys]
            try:
                validate_stack_priorities(pack_list)
            except ValueError as exc:
                print(f"[ERROR] {exc}")
                sys.exit(1)
            canonical_pack_list = canonicalize_stack_packs(pack_list)
            selection["deviation_stack"] = canonical_pack_list
            _raw_deviation_keys = [pack["key"] for pack in canonical_pack_list]

    # Resolve basic-strategy ERROR keys (policies.errors). Semantically distinct
    # from deviations; see the firewall note in the SPEC. Precedence decision C:
    # errors and deviations MUST NOT co-exist in one manifest — hard reject at
    # build time (Q4/Q-precedence owner decision), not warn-and-skip.
    _raw_error_keys: list[str] = []
    _canonical_err_key: str | None = None
    if args.error_keys:
        _raw_error_keys = [k.strip() for k in args.error_keys.split(",") if k.strip()]

    if _raw_error_keys:
        if _raw_deviation_keys:
            print(
                "[ERROR] --error_keys cannot be combined with --deviation_keys/"
                "--deviations_key. Basic-strategy errors and count-based deviations "
                "must be built in separate manifests (error/deviation precedence "
                "decision C)."
            )
            sys.exit(1)
        for ek in _raw_error_keys:
            if ek not in errors_defs:
                avail = ", ".join(sorted(errors_defs.keys())) or "(none found in data/rules/errors/)"
                print(f"[ERROR] Error key '{ek}' not found. Available: {avail}")
                sys.exit(1)
            _epacks = validate_error_pack(errors_defs[ek], f"errors/{ek}")
            if _epacks:
                print(f"[ERROR] Error pack '{ek}' failed schema validation:")
                for _p in _epacks:
                    print("  -", _p)
                sys.exit(1)
        # Deterministic order so the manifest_id / filename is stable regardless
        # of CLI argument order. Each pack is already a validated errors.v1 doc.
        # Lower pack-level card_count into rule-level when.hand_card_count* so it
        # is actually enforced by the engine (otherwise it is a silent no-op).
        _raw_error_keys = sorted(_raw_error_keys)
        selection["errors"] = [expand_error_pack_scope(errors_defs[ek]) for ek in _raw_error_keys]
        _canonical_err_key = "+".join(_raw_error_keys)

    # Play strategy basis / play policy
    try:
        play_resolution = resolve_play_policy_selection(opts, args.play_strategy_basis)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    if play_resolution.get("resolution_note"):
        print(f"[INFO] {play_resolution['resolution_note']}")

    short_code = play_resolution["rules_code"]
    author_doc = play_resolution["author_doc"]
    selected_play_source = play_resolution["play_policy_source"]
    bucketing = counting_doc.get("bucketing") or {"name": "RC", "range": {"min": -40, "max": 40}}
    play_policy_map = compile_play_policy_map(author_doc, bucketing, play_resolution["play_strategy_basis"])

    # Provenance
    betting_kind = None
    betting_key = None
    if args.spread_key:
        betting_kind = "spread"
        betting_key = args.spread_key
    elif args.strategy_key:
        betting_kind = "strategy"
        betting_key = args.strategy_key
    elif args.kelly_key:
        betting_kind = "kelly"
        betting_key = args.kelly_key

    # Compute canonical deviations key for provenance
    _canonical_dev_key: str | None = None
    if len(_raw_deviation_keys) == 1:
        _canonical_dev_key = _raw_deviation_keys[0]
    elif len(_raw_deviation_keys) > 1:
        _canonical_dev_key = compute_canonical_stack_id(
            [deviations_defs[dk] for dk in _raw_deviation_keys]
        )

    _choice_block: dict = {
        "kind": betting_kind,
        "key": betting_key,
        "entry_policy": args.entry_policy_key or None,
        "deviations": _canonical_dev_key,
    }
    if len(_raw_deviation_keys) > 1:
        _choice_block["deviation_stack_keys"] = _raw_deviation_keys
    if _canonical_err_key:
        # Basic-strategy ERROR provenance. Drives the 'err_<key>' filename token
        # in build_manifest via long_key_from_opts(error_key=...).
        _choice_block["errors"] = _canonical_err_key
        if len(_raw_error_keys) > 1:
            _choice_block["error_keys"] = _raw_error_keys

    provenance = {
        "counting_key": args.counting_key,
        "choice": _choice_block,
        "play_policy_source": selected_play_source,
        "play_policy_requested_code": play_resolution["requested_code"],
        "play_strategy_basis": play_resolution["play_strategy_basis"],
        "play_strategy_basis_label": play_resolution["play_strategy_basis_label"],
        "composition_profile": play_resolution["composition_profile"],
        "composition_profile_version": play_resolution["composition_profile_version"],
        "rules_code": short_code,
    }
    if play_resolution.get("resolution_note"):
        provenance["play_policy_resolution_note"] = play_resolution["resolution_note"]

    # Build manifest
    manifest_kind = determine_manifest_kind(opts, args.manifest_kind)
    manifest = build_manifest(
        opts,
        counting_doc,
        selection,
        play_policy_map,
        provenance,
        _canonical_dev_key or "",
        manifest_kind=manifest_kind,
    )
    if args.observer_count:
        if args.observer_count not in counting_defs:
            print(f"[ERROR] observer count key '{args.observer_count}' not found.")
            sys.exit(2)
        obs_doc = counting_defs[args.observer_count]
        manifest["observer_count"] = {
            "key": obs_doc["key"],
            "name": obs_doc.get("name"),
            "card_values": obs_doc["card_values"],
            "starting_count": (obs_doc.get("starting_count_by_decks") or {}).get(str(args.decks), 0),
            "balanced": bool(obs_doc.get("balanced", True)),
            "embedded_by": "--observer_count (v9.1 exposure observer; count-blind)",
        }
        manifest["manifest_id"] = manifest["manifest_id"] + f"_obs_{obs_doc['key']}"
        # observer_count is simulation-affecting and is attached after
        # build_manifest() already hashed. Recompute, or two manifests
        # differing only in their observer would carry the same sim_hash.
        manifest["sim_hash"] = compute_sim_hash(manifest)

    m_problems = validate_manifest(manifest)
    if m_problems:
        print("\n[ERROR] Manifest validation failed:")
        for p in m_problems:
            print("  -", p)
        sys.exit(3)

    # Caching and output (more granular cache key)
    cache = load_cache()
    # Add more fields to the cache key for granularity
    inputs_sig = inputs_signature(
        opts, counting_doc, selection, author_doc, bucketing, play_policy_map, provenance, manifest_kind
    )
    manifest_id = manifest["manifest_id"]
    cache_entry = cache.get(manifest_id)
    out_name = f"manifest_{manifest_id}.json"
    # Filesystem guard: heavily stacked arms (counting + spread + devs +
    # entry + rounding + observer tokens) can exceed the 255-byte filename
    # limit. Shorten the FILENAME with a content hash; the full
    # manifest_id stays intact inside the manifest and in the cache key.
    if len(out_name.encode()) > 240:
        import hashlib
        _digest = hashlib.sha256(manifest_id.encode()).hexdigest()[:16]
        out_name = f"manifest_{manifest_id[:170]}__h{_digest}.json"
    output_paths = load_output_paths_config()
    out_dir = get_manifest_output_dir(manifest_kind, output_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    if (not args.force) and cache_entry and cache_entry.get("inputs_sig") == inputs_sig:
        if out_path.exists():
            print(f"[SKIP] Inputs unchanged; manifest already up-to-date: {out_path.name}")
            print(f"sim_hash: {manifest['sim_hash']}")
            return
    save_json(out_path, manifest)
    cache[manifest_id] = {"inputs_sig": inputs_sig, "sim_hash": manifest["sim_hash"], "filename": out_path.name}
    save_cache(cache)
    print(f"\n=== Manifest generated ===")
    print(f"Rules: {rules_code_human(opts)} | Decks: {opts['decks']} | Peek: {opts['dealer_peek_mode']}")
    print(f"Counting: {counting_doc.get('key')} | Selection: {selection_label or 'none'}")
    print(
        f"Play policy: {play_resolution['play_strategy_basis_label']} -> "
        f"{play_resolution['play_policy_source']}"
    )
    print(f"Filename: {out_path.name}")
    print(f"sim_hash: {manifest['sim_hash']}")
    print("====================================\n")


if __name__ == "__main__":
    main()
