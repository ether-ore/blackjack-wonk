#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Betting Policy to BVM Transpiler

Converts validated authoring betting policies to runtime BVM (Betting VM) objects.
Each authoring policy family maps to a specific BVM kind with appropriate state and actions.
"""

import json
from typing import Dict, Any, List, Optional
from pathlib import Path


def _get_key_count_for_system(counting_system: str, decks: int) -> int:
    """
    Load the counting system definition and get the key count for the specified deck configuration.
    Returns the key count, or 0 as a fallback if system/deck combination isn't found.
    """
    try:
        # Construct path to counting system definition
        counting_dir = Path(__file__).parent.parent.parent.parent.parent / "data" / "rules" / "counting"
        counting_file = counting_dir / f"{counting_system}.v1.json"
        if not counting_file.exists():
            counting_file = counting_dir / f"{counting_system}.v2.json"

        if not counting_file.exists():
            print(f"Warning: Counting system file not found: {counting_file}")
            return 0

        with open(counting_file, "r") as f:
            counting_doc = json.load(f)

        # skip the key count if balanced counting system
        if counting_doc.get("balanced", True):
            return 0

        # Get key count for the specified deck count
        key_count_by_decks = counting_doc.get("key_count_by_decks", {})
        key_count = key_count_by_decks.get(str(decks))

        if key_count is None:
            print(f"Warning: No key count defined for {counting_system} with {decks} decks")
            return 0

        return key_count

    except Exception as e:
        print(f"Warning: Failed to load key count for {counting_system}: {e}")
        return 0


def _calculate_rc_bounds(counting_system: str, decks: int, remove_tens: bool = False) -> tuple[int, int, int]:
    """
    Calculate the theoretical running count bounds for any counting system and deck configuration.

    Returns:
        tuple: (rc_min, rc_max, rc_end) where:
        - rc_min: Minimum possible running count (sum of all negative card values)
        - rc_max: Maximum possible running count (sum of all positive card values)
        - rc_end: End-of-shoe running count (system unbalance = rc_max + rc_min)

    This works for all linear tag systems including color/suit-dependent ones like Red-7.
    """
    try:
        # Load counting system definition to get card values

        counting_dir = Path(__file__).parent.parent.parent.parent.parent / "data" / "rules" / "counting"
        counting_file = counting_dir / f"{counting_system}.v1.json"
        if not counting_file.exists():
            counting_file = counting_dir / f"{counting_system}.v2.json"

        if not counting_file.exists():
            print(f"Warning: Counting system file not found: {counting_file}")
            return (-999, 999, 0)  # Fallback bounds

        with open(counting_file, "r") as f:
            counting_doc = json.load(f)

        card_values = counting_doc.get("card_values", {})
        if not card_values:
            return (-999, 999, 0)  # Fallback

        # Generate all cards in the shoe
        shoe_cards = _make_shoe(decks, remove_tens)

        # Calculate tag value for each card in the shoe
        card_tags = []
        for rank, suit in shoe_cards:
            tag_value = _get_card_tag_value(rank, suit, card_values)
            card_tags.append(tag_value)

        # Calculate bounds using the mathematically correct formulas
        rc_max = sum(max(0, tag) for tag in card_tags)  # Sum of all positive values
        rc_min = sum(min(0, tag) for tag in card_tags)  # Sum of all negative values
        rc_end = rc_max + rc_min  # System unbalance (net effect)

        return (rc_min, rc_max, rc_end)

    except Exception as e:
        print(f"Warning: Failed to calculate RC bounds for {counting_system}: {e}")
        return (-999, 999, 0)  # Fallback bounds


def _make_shoe(decks: int, remove_tens: bool = False) -> list[tuple[str, str]]:
    """
    Generate all cards in a shoe for the given number of decks.

    Args:
        decks: Number of decks
        remove_tens: If True, remove 10-value cards (for Spanish 21, etc.)

    Returns:
        List of (rank, suit) tuples representing all cards in the shoe
    """
    ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
    suits = ["c", "d", "h", "s"]  # clubs, diamonds, hearts, spades

    cards = []
    for _ in range(decks):
        for rank in ranks:
            if remove_tens and rank == "T":
                continue  # Skip tens for Spanish 21
            for suit in suits:
                cards.append((rank, suit))

    return cards


def _get_card_tag_value(rank: str, suit: str, card_values: dict) -> int:
    """
    Get the tag value for a specific card, handling color/suit-dependent systems.

    Args:
        rank: Card rank (2-9, T, J, Q, K, A)
        suit: Card suit (c, d, h, s)
        card_values: Card values dictionary from counting system definition

    Returns:
        The tag value for this specific card
    """
    # Check for suit/color-specific tags first (e.g., Red-7 system)
    # Red suits: diamonds (d), hearts (h)
    is_red = suit in ["d", "h"]

    # Try color-specific key first (e.g., "7_red" for red sevens)
    if rank == "7" and is_red and "7_red" in card_values:
        return card_values["7_red"]
    elif rank == "7" and not is_red and "7_black" in card_values:
        return card_values["7_black"]

    # Try suit-specific key (e.g., "7d" for seven of diamonds)
    suit_specific_key = f"{rank}{suit}"
    if suit_specific_key in card_values:
        return card_values[suit_specific_key]

    # Try color-specific key (e.g., "7_red" or "7_black")
    color = "red" if is_red else "black"
    color_specific_key = f"{rank}_{color}"
    if color_specific_key in card_values:
        return card_values[color_specific_key]

    # Fall back to rank-only key (normal case)
    return card_values.get(rank, 0)


def _calculate_max_running_count(counting_system: str, decks: int) -> int:
    """
    Calculate the theoretical maximum running count (backward compatibility).

    This function is kept for backward compatibility but now uses the
    mathematically correct calculation.
    """
    rc_min, rc_max, rc_end = _calculate_rc_bounds(counting_system, decks)
    return rc_max


def transpile_betting_policy_to_bvm(
    authoring_policy: Dict[str, Any], global_betting_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Transpile a validated authoring betting policy to BVM format.

    Args:
        authoring_policy: Validated policy from betting_strategy.v1.json
        global_betting_config: Optional global betting config for table limits fallback

    Returns:
        BVM object conforming to betting_vm.v1.json
    """
    mode = authoring_policy.get("mode")

    # Handle legacy Kelly policies that might not have explicit mode
    if mode is None:
        key = authoring_policy.get("key", "")
        name = authoring_policy.get("name", "")

        # If key or name contains "kelly", assume it's a Kelly policy
        if "kelly" in key.lower() or "kelly" in name.lower():
            mode = "kelly_legacy"
        else:
            # Default to count_based for bucket spread policies with tiers
            if authoring_policy.get("tiers"):
                mode = "count_based"
            else:
                # Try to infer from other fields
                if "base_units" in authoring_policy:
                    mode = "flat"
                elif "steps_units" in authoring_policy:
                    mode = "progression"
                elif "rules" in authoring_policy:
                    mode = "state_machine"
                else:
                    mode = "unknown"

    # Base BVM structure
    bvm = {
        "bvm_version": "1.0",
        "kind": _map_mode_to_kind(mode),
        "table_limits": _extract_table_limits(authoring_policy, global_betting_config),
    }

    # Add optional fields if present
    if rounding := _extract_rounding(authoring_policy):
        bvm["rounding"] = rounding

    if on_push := _map_on_push(authoring_policy):
        bvm["on_push"] = on_push

    if defaults := _extract_defaults(authoring_policy):
        bvm["defaults"] = defaults

    # Add mode-specific structure
    if mode == "flat":
        bvm["flat"] = _transpile_flat(authoring_policy)
    elif mode in ["progression", "martingale", "pct_progression", "labouchere"]:
        bvm["progression"] = _transpile_progression(authoring_policy, mode)
    elif mode in ["state_machine", "clb"]:
        bvm["state_machine"] = _transpile_state_machine(authoring_policy)
    elif mode == "kelly":
        bvm["bucket_spread"] = _transpile_kelly(authoring_policy)
    else:
        # Bucket spread for legacy kelly policies - placeholder implementation
        bvm["bucket_spread"] = _transpile_bucket_spread(authoring_policy)

    return bvm


def _map_mode_to_kind(mode: str) -> str:
    """Map authoring mode to BVM kind"""
    if mode == "flat":
        return "flat"
    elif mode in ["progression", "martingale", "pct_progression", "labouchere"]:
        return "progression"
    elif mode in ["state_machine", "clb"]:
        return "state_machine"
    else:
        # Kelly/count-based policies
        return "bucket_spread"


def _extract_table_limits(policy: Dict[str, Any], global_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Extract table limits from policy or fallback to global config"""
    if "table_limits" in policy:
        return {"min_units": policy["table_limits"]["min_units"], "max_units": policy["table_limits"]["max_units"]}
    elif global_config and "table_limits" in global_config:
        return {
            "min_units": global_config["table_limits"]["min_units"],
            "max_units": global_config["table_limits"]["max_units"],
        }
    else:
        # Default fallback
        return {"min_units": 1, "max_units": 100}


def _extract_rounding(policy: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract and normalize rounding configuration"""

    def _normalize_mode(mode_value: Any) -> str:
        """Map authored rounding values to supported BVM rounding modes."""
        aliases = {
            "floor_to_units": "floor",
            "ceil_to_units": "ceil",
            "nearest_unit": "nearest",
        }
        allowed_modes = {"floor", "ceil", "nearest"}

        if isinstance(mode_value, str):
            normalized = aliases.get(mode_value, mode_value.lower())
            if normalized in allowed_modes:
                return normalized

        # Fallback to floor for unsupported or missing values
        return "floor"

    def _normalize_step_units(step_value: Any) -> int:
        try:
            step_units = int(step_value)
            if step_units > 0:
                return step_units
        except (TypeError, ValueError):
            pass
        return 1

    rounding_config = policy.get("rounding")

    if rounding_config is None:
        return {"mode": "floor", "step_units": 1}

    if isinstance(rounding_config, str):
        return {"mode": _normalize_mode(rounding_config), "step_units": 1}

    if isinstance(rounding_config, dict):
        mode = _normalize_mode(rounding_config.get("mode"))
        step_units = _normalize_step_units(rounding_config.get("step_units", 1))
        return {"mode": mode, "step_units": step_units}

    # Unknown type, fall back to default
    return {"mode": "floor", "step_units": 1}


def _map_on_push(policy: Dict[str, Any]) -> str:
    """Map authoring on_push to BVM format"""
    on_push = policy.get("on_push", "repeat_last")

    # Normalize various authoring formats to BVM format
    if on_push in ["repeat_last", "repeat"]:
        return "repeat_last"
    elif on_push == "no_change":
        return "no_change"
    elif on_push in ["count_as_win", "treat_as_win"]:
        return "treat_as_win"
    elif on_push in ["count_as_loss", "treat_as_loss"]:
        return "treat_as_loss"
    else:
        return "repeat_last"


def _extract_defaults(policy: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract default values for the BVM"""
    defaults = {}

    if "base_units" in policy:
        defaults["base_units"] = policy["base_units"]
    if "unit_floor" in policy:
        defaults["unit_floor"] = policy["unit_floor"]
    if "cap_units" in policy:
        defaults["unit_cap"] = policy["cap_units"]
    if policy.get("mode") in ["state_machine", "clb"]:
        rules = policy.get("rules") or {}
        parameters = rules.get("parameters") or {}
        if "progression_cap_units" in parameters:
            defaults["unit_cap"] = parameters["progression_cap_units"]

    return defaults if defaults else None


def _transpile_flat(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Transpile flat betting policy"""
    return {"units": policy["base_units"]}


def _transpile_progression(policy: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Transpile progression-based policies (martingale, labouchere, etc.)"""
    # Detect the actual progression type based on fields present
    if "multiplier_on_loss" in policy and "max_steps" in policy:
        return _transpile_martingale(policy)
    elif "bet_rule" in policy and policy.get("bet_rule") == "first_plus_last":
        return _transpile_labouchere(policy)
    elif "steps_units" in policy and "advance_on" in policy:
        return _transpile_sequence_progression(policy)
    elif "increase_pct_on_win" in policy and "cap_units" in policy:
        return _transpile_pct_progression(policy)
    else:
        raise ValueError(f"Unsupported progression policy fields: {list(policy.keys())}")


def _transpile_martingale(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Transpile Martingale policy to BVM progression"""
    base_units = policy["base_units"]
    multiplier = policy["multiplier_on_loss"]
    max_steps = policy["max_steps"]
    reset_on_win = policy["reset_on_win"]

    state = {"base_units": base_units, "prev_bet": 0, "current_step": 0}

    # Pre-round: compute next bet based on current step
    pre_round = [
        {"assign": {"var": "next_units", "expr": {"var": "base_units"}}},
        {"round_units": {"var": "next_units", "mode": "floor", "step_units": 1}},
        {"clamp_units": {"var": "next_units", "min_units": base_units}},
    ]

    # Transitions
    transitions = {
        "on_win": (
            [
                {"assign": {"var": "prev_bet", "expr": {"literal": 0}}},
                {"assign": {"var": "current_step", "expr": {"literal": 0}}},
            ]
            if reset_on_win
            else [{"assign": {"var": "prev_bet", "expr": {"var": "next_units"}}}]
        ),
        "on_loss": [{"assign": {"var": "prev_bet", "expr": {"var": "next_units"}}}, {"advance_step": {"by": 1}}],
    }

    # Handle push based on policy
    on_push = policy.get("on_push", "repeat_last")
    if on_push == "repeat_last":
        transitions["on_push"] = []  # No state change
    elif on_push == "no_change":
        transitions["on_push"] = []
    elif on_push == "reset":
        transitions["on_push"] = [
            {"assign": {"var": "prev_bet", "expr": {"literal": 0}}},
            {"assign": {"var": "current_step", "expr": {"literal": 0}}},
        ]

    return {"state": state, "pre_round": pre_round, "transitions": transitions}


def _transpile_labouchere(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Transpile Labouchere policy to BVM progression"""
    sequence_units = policy["steps_units"]  # Labouchere uses steps_units in the actual files
    max_length = policy["max_sequence_length"]
    unit_floor = policy.get("unit_floor", 1)

    state = {
        "sequence": sequence_units[:],  # Copy the initial sequence
        "max_sequence_length": max_length,
        "base_units": unit_floor,
    }

    # Store original sequence in defaults for reset
    defaults_with_original = {"original_sequence": sequence_units[:]}

    # Pre-round: calculate bet from first + last of sequence
    pre_round = [
        {"assign": {"var": "next_units", "expr": {"first_plus_last": {"seq": "sequence"}}}},
        {"round_units": {"var": "next_units", "mode": _extract_rounding(policy)["mode"], "step_units": 1}},
        {"clamp_units": {"var": "next_units", "min_units": unit_floor}},
    ]

    # Transitions
    transitions = {
        "on_win": [{"remove_first": {"seq": "sequence", "count": 1}}, {"remove_last": {"seq": "sequence", "count": 1}}],
        "on_loss": [
            {"append": {"seq": "sequence", "expr": {"var": "next_units"}}},
            # Truncate if too long
        ],
    }

    # Add sequence reset logic if configured
    if policy.get("reset_when_sequence_empty", True):
        # This would need to be handled in the BVM interpreter
        pass

    return {"state": state, "pre_round": pre_round, "transitions": transitions}


def _transpile_sequence_progression(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Transpile sequence progression (1-3-2-6, 1-to-6, etc.)"""
    steps_units = policy["steps_units"]
    advance_on = policy["advance_on"]
    reset_on_loss = policy["reset_on_loss"]
    reset_on_series_complete = policy["reset_on_series_complete"]

    state = {"sequence": steps_units[:], "current_step": 0}

    # Pre-round: get current step from sequence
    pre_round = [
        {"assign": {"var": "next_units", "expr": {"array_index": {"array": "sequence", "index": {"var": "current_step"}}}}},
        {"round_units": {"var": "next_units", "mode": "floor", "step_units": 1}},
        {"clamp_units": {"var": "next_units"}},
    ]

    # Transitions based on advance_on
    transitions = {}

    if advance_on == "win":
        win_actions = [{"advance_step": {"by": 1}}]
        # Add reset when sequence is complete if configured
        if reset_on_series_complete:
            win_actions.append({"reset_if_sequence_complete": {"sequence": "sequence", "step_var": "current_step"}})
        transitions["on_win"] = win_actions
        transitions["on_loss"] = [{"reset": {"vars": ["current_step"]}}] if reset_on_loss else []
    elif advance_on == "loss":
        transitions["on_win"] = [{"reset": {"vars": ["current_step"]}}] if reset_on_loss else []
        loss_actions = [{"advance_step": {"by": 1}}]
        # Add reset when sequence is complete if configured
        if reset_on_series_complete:
            loss_actions.append({"reset_if_sequence_complete": {"sequence": "sequence", "step_var": "current_step"}})
        transitions["on_loss"] = loss_actions

    # Handle push behavior
    on_push = policy.get("on_push", "no_advance")
    if on_push == "no_advance":
        transitions["on_push"] = []  # No change to current_step
    elif on_push == "advance":
        transitions["on_push"] = [{"advance_step": {"by": 1}}]
    elif on_push == "reset":
        transitions["on_push"] = [{"reset": {"vars": ["current_step"]}}]

    return {"state": state, "pre_round": pre_round, "transitions": transitions}


def _transpile_pct_progression(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Transpile percentage progression (Plus-50%, etc.)"""
    base_units = policy["base_units"]
    increase_pct = policy["increase_pct_on_win"]
    cap_units = policy["cap_units"]
    reset_on_loss = policy["reset_on_loss"]
    rounding = _extract_rounding(policy)

    state = {"base_units": base_units, "prev_bet": 0}

    # Pre-round: calculate next bet
    pre_round = [
        {"assign": {"var": "next_units", "expr": {"percent": {"of": {"var": "prev_bet"}, "pct": 100 + increase_pct}}}},
        # {"round_units": {"var": "next_units", "mode": "floor", "step_units": 1}},
        {"round_units": {"var": "next_units", "mode": rounding["mode"], "step_units": rounding.get("step_units", 1)}},
        {"clamp_units": {"var": "next_units", "min_units": base_units, "max_units": cap_units}},
    ]

    # Transitions
    transitions = {
        "on_win": [{"assign": {"var": "prev_bet", "expr": {"var": "next_units"}}}],
        "on_loss": [{"assign": {"var": "prev_bet", "expr": {"literal": 0}}}] if reset_on_loss else [],
    }

    # Handle push
    on_push = policy.get("on_push", "no_change")
    if on_push == "no_change":
        transitions["on_push"] = []

    return {"state": state, "pre_round": pre_round, "transitions": transitions}


def _transpile_state_machine(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Transpile state machine policies into generic BVM state machines."""
    rules = policy["rules"]
    initial_state = rules["initial_state"]
    states = rules["states"]
    special_calculations = rules.get("special_calculations", {})

    bvm_states = {}

    for state_name, state_config in states.items():
        if "units" in state_config:
            bet_units_expr = {"literal": state_config["units"]}
        else:
            bet_multiplier = state_config["bet_multiplier"]
            if isinstance(bet_multiplier, (int, float)):
                bet_units_expr = {"mul": [{"literal": bet_multiplier}, {"var": "base_units"}]}
            elif isinstance(bet_multiplier, str):
                calc = special_calculations.get(bet_multiplier)
                formula = calc.get("formula") if isinstance(calc, dict) else None
                if not formula:
                    raise ValueError(
                        f"State machine bet_multiplier '{bet_multiplier}' in state '{state_name}' "
                        "does not map to a special_calculations formula"
                    )
                bet_units_expr = {"formula": {"expression": formula}}
            else:
                raise ValueError(
                    f"Unsupported state machine bet spec in state '{state_name}': {bet_multiplier!r}"
                )

        bvm_states[state_name] = {
            "bet_units": bet_units_expr,
            "transitions": {"win": state_config["on_win"], "loss": state_config["on_loss"]},
        }

        # Unified-research-engine (2026-11): pass optional per-state play-permission
        # gate and on_outcome action list straight through into the BVM state.
        # Both are opt-in; states without them transpile exactly as before.
        if "play" in state_config:
            bvm_states[state_name]["play_permissions"] = state_config["play"]
        if "on_outcome" in state_config:
            bvm_states[state_name]["on_outcome"] = state_config["on_outcome"]

        # Add entry/exit actions for loss tracking if needed
        if rules.get("track_total_loss", False):
            bvm_states[state_name]["on_entry"] = (
                [
                    # Track loss on loss states
                    {
                        "assign": {
                            "var": "total_loss_units",
                            "expr": {"sum": [{"var": "total_loss_units"}, {"var": "next_units"}]},
                        }
                    }
                ]
                if state_name.startswith("L")
                else []
            )

            if rules.get("reset_loss_on_win", False) and state_name == "W1":
                bvm_states[state_name]["on_entry"] = [{"assign": {"var": "total_loss_units", "expr": {"literal": 0}}}]

    return {"initial": initial_state, "states": bvm_states}


def _transpile_kelly(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Transpile Kelly betting policy to bucket spread with Kelly mode enabled"""
    fraction = policy.get("fraction")
    if fraction is None:
        fraction = policy.get("fractional_kelly", 1.0)

    # Extract Kelly parameters from the policy using the expected BVM format
    edge_slope = policy.get("edge_slope", 0.005)

    kelly_params = {
        "fraction": fraction,
        "fractional_kelly": fraction,  # Legacy alias for older runtimes
        "edge_per_tc": edge_slope,  # New naming used by modern runtimes
        "edge_slope": edge_slope,  # Preserve legacy field for backward compatibility
        "base_variance": policy.get("variance_base", 1.3),
        "variance_tc_multiplier": policy.get("variance_tc_multiplier", 0.02),
    }

    # Add edge table if present
    if "edge_table" in policy:
        kelly_params["edge_table"] = policy["edge_table"]

    # Add edge cap if present
    if "edge_cap" in policy:
        kelly_params["edge_cap"] = policy["edge_cap"]

    # Add optional bankroll scale
    if "bankroll_scale" in policy:
        kelly_params["bankroll_scale"] = policy["bankroll_scale"]

    # Allow policies to explicitly specify which count variable their edge
    # table expects. Default to true count for backwards compatibility.
    input_var = policy.get("kelly_input_var", "true_count")
    if input_var not in ("true_count", "running_count"):
        input_var = "true_count"

    return {
        "input_var": input_var,
        "kelly_mode": True,
        "kelly_params": kelly_params,
        "buckets": [{"min": None, "max": None, "units": 1}],  # Fallback only
        "out_of_range": {"below": 1, "above": 1},
    }


_UPPER_BOUND_KEYS = ("tc_le", "rc_le", "rc_from_key_le")
_LOWER_BOUND_KEYS = ("tc", "rc", "rc_from_key")
_DEPTH_PREDICATE_KEYS = (
    "cards_dealt_ge", "cards_dealt_lt",
    "decks_dealt_ge", "decks_dealt_lt",
)
_CHECKPOINT_PREDICATE_KEYS = (
    "checkpoint_rc_78_ge",  "checkpoint_rc_78_le",
    "checkpoint_rc_104_ge", "checkpoint_rc_104_le",
    "checkpoint_rc_156_ge", "checkpoint_rc_156_le",
    "checkpoint_rc_208_ge", "checkpoint_rc_208_le",
)


def _tier_uses_upper_bound(tier: Dict[str, Any]) -> bool:
    """True if this tier's `if` predicate uses a `_le` (upper-bound) key."""
    cond = tier.get("if") or {}
    return any(k in cond for k in _UPPER_BOUND_KEYS)


def _tier_uses_multi_axis(tier: Dict[str, Any]) -> bool:
    """True if this tier needs the multi-axis (predicate_buckets)
    BVM path — i.e. it uses an `all_of` predicate, a single-key depth
    predicate (cards_dealt_*, decks_dealt_*), or a checkpoint
    predicate (checkpoint_rc_*).
    """
    cond = tier.get("if") or {}
    if "all_of" in cond:
        return True
    if any(k in cond for k in _DEPTH_PREDICATE_KEYS):
        return True
    return any(k in cond for k in _CHECKPOINT_PREDICATE_KEYS)


# Sentinels for "interval reaches as far as the count can go". Match the
# COUNT_POLICY_MIN/MAX values used by the configurator's range compiler so
# both halves of the system agree on what "infinity" means in practice.
_BUCKET_MIN_INT = -1_000_000
_BUCKET_MAX_INT = 1_000_000


def _transpile_bucket_spread_last_wins(
    policy: Dict[str, Any],
    tiers: List[Dict[str, Any]],
    counting_system: str,
    decks: int,
) -> Dict[str, Any]:
    """Compile bet-spread tiers using last-tier-wins semantics.

    Used when at least one tier uses a `_le` (upper-bound) predicate. Each
    tier becomes an explicit (lo, hi, units) interval; we sweep break-points
    and pick the LAST interval covering each segment.

    All-RC and all-TC spreads are supported; mixing is rare and the input_var
    is derived from whichever axis the first non-else tier uses.
    """
    key_count = _get_key_count_for_system(counting_system, decks)

    # Each (lo, hi, units, axis) where axis is 'tc' or 'rc'. Tiers preserve
    # their author order; the sweep below honors last-match-wins.
    intervals: List[tuple] = []
    else_units: Optional[int] = None
    axis: Optional[str] = None  # 'tc' | 'rc'

    for tier in tiers:
        if tier.get("else"):
            else_units = int(tier.get("units", 1))
            continue
        cond = tier.get("if") or {}
        units = int(tier.get("units", 1))
        if "tc" in cond:
            v = _normalize_count_value(cond["tc"])
            intervals.append((v, _BUCKET_MAX_INT, units, "tc"))
            axis = axis or "tc"
        elif "tc_le" in cond:
            v = _normalize_count_value(cond["tc_le"])
            intervals.append((_BUCKET_MIN_INT, v, units, "tc"))
            axis = axis or "tc"
        elif "rc" in cond:
            v = _normalize_count_value(cond["rc"])
            intervals.append((v, _BUCKET_MAX_INT, units, "rc"))
            axis = axis or "rc"
        elif "rc_le" in cond:
            v = _normalize_count_value(cond["rc_le"])
            intervals.append((_BUCKET_MIN_INT, v, units, "rc"))
            axis = axis or "rc"
        elif "rc_from_key" in cond:
            v = _resolve_rc_from_key(key_count, cond["rc_from_key"])
            intervals.append((v, _BUCKET_MAX_INT, units, "rc"))
            axis = axis or "rc"
        elif "rc_from_key_le" in cond:
            v = _resolve_rc_from_key(key_count, cond["rc_from_key_le"])
            intervals.append((_BUCKET_MIN_INT, v, units, "rc"))
            axis = axis or "rc"

    if not intervals:
        return {
            "input_var": "true_count" if axis != "rc" else "running_count",
            "buckets": [{"min": None, "max": None, "units": else_units or 1}],
            "out_of_range": {"below": else_units or 1, "above": else_units or 1},
        }

    if else_units is None:
        # Legacy default: below-the-lowest-tier inherits the FIRST tier's units.
        else_units = intervals[0][2]

    # Break-point sweep over the integer line. Same algorithm as the
    # configurator's _compile_intervals_last_wins; produces a sequence of
    # contiguous buckets that, taken together, cover [_BUCKET_MIN_INT,
    # _BUCKET_MAX_INT] with the correct last-match units everywhere.
    breaks = {_BUCKET_MIN_INT, _BUCKET_MAX_INT + 1}
    for lo, hi, _, _ in intervals:
        breaks.add(lo)
        breaks.add(hi + 1)
    sorted_breaks = sorted(b for b in breaks
                           if _BUCKET_MIN_INT <= b <= _BUCKET_MAX_INT + 1)

    raw_buckets: List[Dict[str, Any]] = []
    for i in range(len(sorted_breaks) - 1):
        lo = sorted_breaks[i]
        hi = sorted_breaks[i + 1] - 1
        if lo > hi:
            continue
        units = else_units
        for ilo, ihi, iu, _ in reversed(intervals):
            if ilo <= lo and hi <= ihi:
                units = iu
                break
        # Coalesce with previous bucket if same units.
        if raw_buckets and raw_buckets[-1]["units"] == units \
                and raw_buckets[-1]["max"] + 1 == lo:
            raw_buckets[-1]["max"] = hi
        else:
            raw_buckets.append({"min": lo, "max": hi, "units": units})

    # Convert sentinels to None at the outermost edges so consumers don't
    # have to special-case the bucket range. The runtime treats min=None
    # as "−∞" and max=None as "+∞".
    if raw_buckets:
        if raw_buckets[0]["min"] == _BUCKET_MIN_INT:
            raw_buckets[0]["min"] = None
        if raw_buckets[-1]["max"] == _BUCKET_MAX_INT:
            raw_buckets[-1]["max"] = None

    input_var = "running_count" if axis == "rc" else "true_count"
    out_of_range = {
        "below": raw_buckets[0]["units"] if raw_buckets else else_units,
        "above": raw_buckets[-1]["units"] if raw_buckets else else_units,
    }
    result = {"input_var": input_var, "buckets": raw_buckets,
              "out_of_range": out_of_range}
    if "depth_adjustment" in policy:
        result["depth_adjustment"] = policy["depth_adjustment"]
    return result


def _normalize_count_value(value: Any) -> int:
    """Normalize a literal threshold value to int. Handles 'infinity' /
    '-infinity' string sentinels."""
    if isinstance(value, str):
        token = value.lower()
        if token == "infinity":
            return _BUCKET_MAX_INT
        if token == "-infinity":
            return _BUCKET_MIN_INT
    return int(value)


def _resolve_rc_from_key(key_count: int, offset: Any) -> int:
    """Resolve an `rc_from_key[_le]` value into an absolute RC threshold."""
    if isinstance(offset, str):
        token = offset.lower()
        if token == "infinity":
            return _BUCKET_MAX_INT
        if token == "-infinity":
            return _BUCKET_MIN_INT
    return key_count + int(offset)


def _transpile_bucket_spread_multi_axis(
    policy: Dict[str, Any],
    tiers: List[Dict[str, Any]],
    counting_system: str,
    decks: int,
) -> Dict[str, Any]:
    """Compile bet-spread tiers using `predicate_buckets` (multi-axis
    path). Used when at least one tier carries an `all_of` predicate
    or a single-key depth predicate (cards_dealt_*, decks_dealt_*).

    Each tier becomes one bucket in `bucket_spread.predicate_buckets`,
    a list of `{predicates: [...], units: N}` entries. At runtime the
    BVM evaluator walks the list, AND-checks every predicate against
    the BVMContext (running_count, true_count, cards_dealt, decks_played),
    and returns the units of the LAST matching tier — same last-wins
    semantics as the single-axis path.

    `else: true` tiers map to `out_of_range.below` so points covered by
    no tier still get a defined unit count.
    """
    key_count = _get_key_count_for_system(counting_system, decks)

    predicate_buckets: List[Dict[str, Any]] = []
    else_units: Optional[int] = None

    for tier in tiers:
        if tier.get("else"):
            else_units = int(tier.get("units", 1))
            continue
        cond = tier.get("if") or {}
        units = int(tier.get("units", 1))

        # Build a list of normalized {kind, value} predicate dicts.
        # `all_of` flattens to multiple entries; a single-key cond
        # becomes one entry.
        predicates: List[Dict[str, Any]] = []
        if "all_of" in cond:
            for sub in cond["all_of"]:
                predicates.append(_normalize_predicate(sub, key_count))
        else:
            predicates.append(_normalize_predicate(cond, key_count))

        predicate_buckets.append({
            "predicates": predicates,
            "units": units,
        })

    fallback = else_units if else_units is not None else (
        predicate_buckets[0]["units"] if predicate_buckets else 1
    )
    return {
        # input_var is informational only on the multi-axis path —
        # the runtime evaluates against multiple context fields, not
        # one. Set to "true_count" by convention so display traces
        # have a sensible default.
        "input_var": "true_count",
        "predicate_buckets": predicate_buckets,
        "out_of_range": {"below": fallback, "above": fallback},
    }


def _normalize_predicate(cond: Dict[str, Any], key_count: int) -> Dict[str, Any]:
    """Normalize a single-key predicate dict into a {kind, value}
    record the BVM evaluator can consume directly.

    `kind` is one of: tc_ge, tc_le, rc_ge, rc_le, cards_dealt_ge,
    cards_dealt_lt, decks_dealt_ge, decks_dealt_lt. `value` is the
    threshold (int for count axes, number for decks_dealt_*).

    `rc_from_key` and `rc_from_key_le` resolve to absolute RC at
    transpile time using the system's key_count, then emit as
    `rc_ge`/`rc_le` so the runtime needs no lookup.

    The schema enforces single-key cond shape, but we tolerate dict
    inputs with multiple keys defensively (first match wins).
    """
    if "tc" in cond:
        return {"kind": "tc_ge", "value": _normalize_count_value(cond["tc"])}
    if "tc_le" in cond:
        return {"kind": "tc_le", "value": _normalize_count_value(cond["tc_le"])}
    if "rc" in cond:
        return {"kind": "rc_ge", "value": _normalize_count_value(cond["rc"])}
    if "rc_le" in cond:
        return {"kind": "rc_le", "value": _normalize_count_value(cond["rc_le"])}
    if "rc_from_key" in cond:
        return {
            "kind": "rc_ge",
            "value": _resolve_rc_from_key(key_count, cond["rc_from_key"]),
        }
    if "rc_from_key_le" in cond:
        return {
            "kind": "rc_le",
            "value": _resolve_rc_from_key(key_count, cond["rc_from_key_le"]),
        }
    if "cards_dealt_ge" in cond:
        return {"kind": "cards_dealt_ge", "value": int(cond["cards_dealt_ge"])}
    if "cards_dealt_lt" in cond:
        return {"kind": "cards_dealt_lt", "value": int(cond["cards_dealt_lt"])}
    if "decks_dealt_ge" in cond:
        return {"kind": "decks_dealt_ge", "value": float(cond["decks_dealt_ge"])}
    if "decks_dealt_lt" in cond:
        return {"kind": "decks_dealt_lt", "value": float(cond["decks_dealt_lt"])}
    # Checkpoint predicates pass through with the same kind name —
    # the runtime evaluator reads context.checkpoint_rc_<N> directly.
    for k in _CHECKPOINT_PREDICATE_KEYS:
        if k in cond:
            return {"kind": k, "value": int(cond[k])}
    raise ValueError(f"Unrecognized tier predicate: {cond!r}")


def _transpile_bucket_spread(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Transpile Kelly/count-based policies to bucket spread.

    Tier predicates (mirrors bet_spread.v1 schema):
      Lower-bound (>= threshold): tc, rc, rc_from_key
      Upper-bound (<= threshold): tc_le, rc_le, rc_from_key_le
      else: tier matches when no other tier does

    Multiple tiers may match a single count value. Last-tier-wins ordering
    matches the configurator's `build_bet_policy_from_spread` semantics.
    """
    tiers = policy.get("tiers", [])
    counting_system = policy.get("counting_system", "unknown")
    decks = policy.get("decks", 6)
    mode = policy.get("mode", "unknown")
    has_depth_adjustment = "depth_adjustment" in policy
    # Depth-adjusted running-count policies produce fractional effective counts,
    # so adjacent buckets must be continuous rather than integer-stepped.
    running_count_step = 0.000001 if has_depth_adjustment else 1

    # Check if this is a Kelly policy
    is_kelly_policy = mode.startswith("kelly")

    # Load the counting system definition to get the correct key count
    key_count = _get_key_count_for_system(counting_system, decks)

    # Calculate the theoretical maximum running count for this deck configuration
    max_possible_count = _calculate_max_running_count(counting_system, decks)

    # If this is a Kelly policy, return Kelly-enabled bucket spread
    if is_kelly_policy:
        fraction = policy.get("fraction")
        if fraction is None:
            fraction = policy.get("fractional_kelly", 0.25)  # Default to quarter Kelly for legacy

        edge_slope = policy.get("edge_slope", 0.005)

        kelly_params = {
            "fraction": fraction,
            "fractional_kelly": fraction,  # Legacy alias for older runtimes
            "edge_per_tc": edge_slope,  # New naming used by modern runtimes
            "edge_slope": edge_slope,  # Preserve legacy field for backward compatibility
            "base_variance": policy.get("variance_base", 1.3),
            "variance_tc_multiplier": policy.get("variance_tc_multiplier", 0.02),
        }

        # Add edge table if present
        if "edge_table" in policy:
            kelly_params["edge_table"] = policy["edge_table"]

        # Add edge cap if present
        if "edge_cap" in policy:
            kelly_params["edge_cap"] = policy["edge_cap"]

        # Add optional bankroll scale
        if "bankroll_scale" in policy:
            kelly_params["bankroll_scale"] = policy["bankroll_scale"]

        return {
            "input_var": "true_count",
            "kelly_mode": True,
            "kelly_params": kelly_params,
            "buckets": [{"min": None, "max": None, "units": 1}],  # Fallback only
            "out_of_range": {"below": 1, "above": 1},
        }

    # If no tiers provided, return single bucket fallback
    if not tiers:
        return {
            "input_var": "true_count",
            "buckets": [{"min": None, "max": None, "units": 1}],
            "out_of_range": {"below": 1, "above": 1},
        }

    # If any tier uses an `all_of` predicate or a depth-only predicate
    # (cards_dealt_*, decks_dealt_*), the spread needs the multi-axis
    # path. Each tier becomes a `predicate_buckets` entry that lists its
    # constraints; the BVM evaluator at runtime AND-checks all predicates
    # against the live BVMContext (running_count, true_count, cards_dealt,
    # decks_played). Last-tier-wins semantics, same as the upper-bound
    # path below.
    if any(_tier_uses_multi_axis(t) for t in tiers):
        return _transpile_bucket_spread_multi_axis(
            policy, tiers, counting_system, decks
        )

    # If any tier uses a `_le` (upper-bound) predicate, route through the
    # last-wins compiler. The legacy compiler below assumes ascending tier
    # order with implicit "next-tier-min minus one" max boundaries, which
    # doesn't model overlapping/descending intervals. Newer ramps that
    # author bands or descending bets need explicit min/max per bucket.
    if any(_tier_uses_upper_bound(t) for t in tiers):
        return _transpile_bucket_spread_last_wins(
            policy, tiers, counting_system, decks
        )

    # Convert tiers to bucket format (existing logic)
    buckets = []
    input_var = "true_count"  # Default to true count

    # Check if we need to add a negative/zero TC bucket for Hi-Lo style spreads
    has_negative_tc_tier = False
    has_else_tier = False
    first_positive_tc = None
    min_units = 1  # Default minimum units

    # Scan tiers to understand the structure
    for tier in tiers:
        if tier.get("else"):
            has_else_tier = True
            continue
        condition = tier.get("if", {})
        if "tc" in condition and condition["tc"] <= 0:
            has_negative_tc_tier = True
        elif "tc" in condition and (first_positive_tc is None or condition["tc"] < first_positive_tc):
            first_positive_tc = condition["tc"]
            min_units = tier.get("units", 1)  # Use the first tier's units as baseline

    # If we have positive TC tiers but no negative TC tier or explicit else tier,
    # synthesize the baseline negative/zero bucket.
    if first_positive_tc is not None and not has_negative_tc_tier and not has_else_tier:
        buckets.append(
            {
                "min": None,  # Cover everything below the first positive tier
                "max": first_positive_tc - 1,
                "units": min_units,  # Use minimum bet for negative/zero counts
                "tier_index": -1,  # Mark as auto-generated
                "rc_offset": None,
            }
        )
        input_var = "true_count"

    # First pass: create basic buckets
    for i, tier in enumerate(tiers):
        condition = tier.get("if", {})
        units = tier.get("units", 1)

        # Determine the range for this bucket
        bucket_min = None
        bucket_max = None

        # Check for "else" tier (catch-all for remaining ranges)
        if tier.get("else"):
            # This is an "else" tier - it should cover the uncovered range
            # For now, mark it as "else" and handle it in post-processing
            bucket_min = "else"
            bucket_max = "else"
            input_var = "true_count"  # Default for else tiers
        elif "tc" in condition:
            # True count condition
            tc_value = condition["tc"]
            bucket_min = tc_value
            # Set max to the next tier's minimum, or None for the last tier
            if i + 1 < len(tiers):
                next_condition = tiers[i + 1].get("if", {})
                if "tc" in next_condition:
                    # Count-based TC spreads operate on integer decision buckets.
                    # Keep BVM ranges aligned to those integer thresholds.
                    bucket_max = next_condition["tc"] - 1
            input_var = "true_count"

        elif "rc" in condition:
            # Running count condition
            rc_value = condition["rc"]
            if isinstance(rc_value, str) and rc_value.lower() == "infinity":
                rc_value = 999  # Large number for infinity
            elif isinstance(rc_value, str) and rc_value.lower() == "-infinity":
                rc_value = -999  # Large negative number
            else:
                rc_value = int(rc_value)

            bucket_min = rc_value
            # Set max to the next tier's minimum, or None for the last tier
            if i + 1 < len(tiers):
                next_condition = tiers[i + 1].get("if", {})
                if "rc" in next_condition:
                    next_rc = next_condition["rc"]
                    if isinstance(next_rc, str) and next_rc.lower() == "infinity":
                        next_rc = 999
                    elif isinstance(next_rc, str) and next_rc.lower() == "-infinity":
                        next_rc = -999
                    else:
                        next_rc = int(next_rc)
                    bucket_max = next_rc - running_count_step  # Keep RC buckets continuous
            input_var = "running_count"

        elif "rc_from_key" in condition:
            # Running count from key (KO style)
            rc_offset = condition["rc_from_key"]
            if isinstance(rc_offset, str) and rc_offset.lower() == "infinity":
                # For infinity tier, we'll calculate the min later
                bucket_min = None  # To be set in post-processing
            else:
                # Use the actual key count for this counting system and deck configuration
                bucket_min = key_count + int(rc_offset)

            # Set max to the next tier's minimum, or None for the last tier
            if i + 1 < len(tiers):
                next_condition = tiers[i + 1].get("if", {})
                if "rc_from_key" in next_condition:
                    next_offset = next_condition["rc_from_key"]
                    if isinstance(next_offset, str) and next_offset.lower() == "infinity":
                        # Current bucket should extend up to where infinity starts
                        bucket_max = None  # Will be set in post-processing
                    else:
                        next_rc = key_count + int(next_offset)
                        bucket_max = next_rc - running_count_step
            input_var = "running_count"

        buckets.append(
            {
                "min": bucket_min,
                "max": bucket_max,
                "units": units,
                "tier_index": i,
                "rc_offset": rc_offset if "rc_from_key" in condition else None,
            }
        )

    # Second pass: fix infinity tier connections and apply realistic maximum counts
    for i, bucket in enumerate(buckets):
        if bucket["rc_offset"] == "infinity":
            # This is the infinity tier
            if i > 0:
                prev_bucket = buckets[i - 1]
                # Find where the previous bucket should end
                if prev_bucket["max"] is not None:
                    # Previous bucket has a defined max, infinity starts after that
                    proposed_min = prev_bucket["max"] + running_count_step

                    # Check if the proposed minimum is realistic
                    if proposed_min <= max_possible_count:
                        bucket["min"] = proposed_min
                        bucket["max"] = max_possible_count
                    else:
                        # The previous bucket already extends beyond the theoretical maximum
                        # Adjust the previous bucket to end at a reasonable point
                        # and make the infinity bucket cover the high end
                        reasonable_split = (prev_bucket["min"] + max_possible_count) // 2
                        prev_bucket["max"] = reasonable_split
                        bucket["min"] = reasonable_split + running_count_step
                        bucket["max"] = max_possible_count
                else:
                    # Previous bucket went to infinity, need to assign a reasonable boundary
                    # Use the tier's rc_offset to calculate where it should start
                    prev_tiers = tiers[:i]  # All tiers before the infinity tier
                    if len(prev_tiers) > 0:
                        last_tier = prev_tiers[-1]
                        last_rc_offset = last_tier.get("if", {}).get("rc_from_key")
                        if last_rc_offset is not None and last_rc_offset != "infinity":
                            # Set infinity to start a reasonable distance after the last explicit tier
                            last_rc = key_count + int(last_rc_offset)
                            proposed_min = last_rc + 3  # Start 3 RC points after the last tier

                            if proposed_min <= max_possible_count:
                                bucket["min"] = proposed_min
                                bucket["max"] = max_possible_count
                                prev_bucket["max"] = proposed_min - running_count_step  # Ensure no gap or overlap
                            else:
                                # Even the calculated position is beyond theoretical max
                                # Set infinity to cover the theoretical max range
                                bucket["min"] = max_possible_count
                                bucket["max"] = max_possible_count
                                prev_bucket["max"] = max_possible_count - running_count_step
                        else:
                            bucket["min"] = max_possible_count
                            bucket["max"] = max_possible_count
                    else:
                        bucket["min"] = max_possible_count
                        bucket["max"] = max_possible_count
            else:
                # First tier is infinity (unusual)
                bucket["min"] = key_count  # Start from key count
                bucket["max"] = max_possible_count

    # Third pass: handle "else" tiers by computing the uncovered range
    for i, bucket in enumerate(buckets):
        if bucket["min"] == "else" and bucket["max"] == "else":
            # This is an "else" tier - determine what range it should cover
            covered_ranges = []

            # Collect all explicitly covered ranges from non-else buckets
            for other_bucket in buckets:
                if other_bucket["min"] != "else" and other_bucket["max"] != "else":
                    if other_bucket["min"] is not None and other_bucket["max"] is not None:
                        covered_ranges.append((other_bucket["min"], other_bucket["max"]))
                    elif other_bucket["min"] is not None:
                        # Open-ended bucket (min to infinity)
                        covered_ranges.append((other_bucket["min"], float("inf")))

            # Find the gap that the "else" tier should fill
            # For Hi-Lo 1-to-12 with tiers at TC 1,2,3,4, the "else" should cover TC < 1
            if covered_ranges:
                # Sort by minimum value
                covered_ranges.sort(key=lambda x: x[0])
                min_covered = min(r[0] for r in covered_ranges)

                # The "else" tier should cover everything below the lowest explicit tier
                bucket["min"] = None  # From negative infinity
                bucket["max"] = min_covered - 1
            else:
                # No other ranges defined, "else" covers everything
                bucket["min"] = None
                bucket["max"] = None

    # Clean up temporary fields
    for bucket in buckets:
        bucket.pop("tier_index", None)
        bucket.pop("rc_offset", None)

    # Handle out of range cases. `below` must match the table minimum bet (which for
    # spreads whose min_units > 1, e.g. BJA Ch 10 PA-Practical where unit redefinition
    # makes min_units = 2, was previously hardcoded to 1 and caused a range/BVM mismatch
    # during compile-time consistency validation).
    table_limits = policy.get("table_limits") or {}
    below_default = int(table_limits.get("min_units", 1))
    out_of_range = {
        "below": below_default,
        "above": buckets[-1]["units"] if buckets else below_default,  # Use highest bet above range
    }

    # Build result
    result = {"input_var": input_var, "buckets": buckets, "out_of_range": out_of_range}

    # Pass through depth_adjustment if present (TKO warm line support)
    if "depth_adjustment" in policy:
        result["depth_adjustment"] = policy["depth_adjustment"]

    return result


def validate_bvm_against_schema(bvm: Dict[str, Any], schema_path: Path) -> bool:
    """Validate the generated BVM against the schema"""
    import jsonschema

    with open(schema_path, "r") as f:
        schema = json.load(f)

    try:
        jsonschema.validate(bvm, schema)
        return True
    except jsonschema.ValidationError as e:
        print(f"BVM validation error: {e}")
        return False


# Example usage and testing
if __name__ == "__main__":
    # Test with a simple flat policy
    test_flat = {
        "version": "v1",
        "mode": "flat",
        "name": "Test Flat",
        "key": "test_flat",
        "base_units": 5,
        "on_push": "no_change",
        "table_limits": {"min_units": 1, "max_units": 100},
    }

    bvm = transpile_betting_policy_to_bvm(test_flat)
    print("Generated BVM:")
    print(json.dumps(bvm, indent=2))
