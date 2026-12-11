#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Authoring-Only Manifest Configurator (JSONC-tolerant) — with Validation, Caching, and CI mode

Adds:
  • Validation of authoring play policies (*.play_policy.v1.json)
  • Validation of generated manifests (key presence + shape checks)
  • Deterministic rule ordering & JSON writing
  • Top-level "bucketing" (also preserved under counting.bucketing)
  • Compatibility provenance in manifest.meta
  • Input hashing & write-caching (skip identical outputs unless --force)
  • CI-friendly validation mode: `--ci-validate` to fail fast on schema issues
  • CI report now cross-checks compat.v1.json against on-disk spreads/strategies/deviations/entry policies
    and prints an end-of-run summary.

Usage:
  # Interactive manifest builder
  python3 configurator.py

  # CI-style validation of authoring files (no prompts, no manifest)
  python3 configurator.py --ci-validate

  # Force re-writing manifests even if cache matches
  python3 configurator.py --force
"""

import argparse
import json
import hashlib
import math
import re
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy
import sys
import os

# Import the BVM transpiler
from .transpilers.betting_to_bvm import transpile_betting_policy_to_bvm
from .compat_utils import canonicalize_stack_packs

# --------------------------------------------------------------------------------------
# Repo-relative paths
# --------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent  # src/python/configurator -> repository root
RULES_DIR = REPO_ROOT / "data" / "rules"
COUNTING_DIR = RULES_DIR / "counting"
SPREADS_DIR = RULES_DIR / "betting" / "spreads"
POLICY_DIR = RULES_DIR / "betting" / "policy"
DEVIATIONS_DIR = RULES_DIR / "deviations"
ERRORS_DIR = RULES_DIR / "errors"
ENTRY_DIR = RULES_DIR / "table_entry"
SEAT_STYLES_DIR = RULES_DIR / "policy" / "seat_styles"
MISTAKE_MODELS_DIR = RULES_DIR / "mistake_models"
COMPAT_PATH = RULES_DIR / "compat.v1.json"
OUTPUT_PATHS_DEFAULT = REPO_ROOT / "data" / "config" / "output_paths.json"

# Optional overrides for play policy authoring (same schema), merged before expansion:
OPTIONAL_OVERRIDES = HERE / "policy_overrides.play_policy.v1.json"

# Cache file for last inputs hash -> manifest filename
# CACHE_PATH = REPO_ROOT / ".manifest_cache.json"
CACHE_PATH = HERE / ".manifest_cache.json"
NOISE_FILENAMES = {".DS_Store"}

# JSON Schema files used to validate authored play policies. Loaded lazily
# the first time _get_*_schema_validator() is called, then cached for the
# rest of the process. Validation runs on every policy load (primary and
# seat-style) so authoring drift fails at config time rather than at
# simulator runtime. See _validate_with_schema below.
SCHEMAS_DIR = HERE / "schemas"
PLAY_POLICY_AUTHOR_SCHEMA_PATH = SCHEMAS_DIR / "play_policy_author.v1.json"
PLAY_POLICY_SEAT_STYLE_SCHEMA_PATH = SCHEMAS_DIR / "play_policy_seat_style.v1.json"
ERRORS_SCHEMA_PATH = SCHEMAS_DIR / "errors.v1.json"
_PLAY_POLICY_AUTHOR_VALIDATOR = None
_PLAY_POLICY_SEAT_STYLE_VALIDATOR = None
_ERRORS_VALIDATOR = None
COUNT_POLICY_MIN = -(10**6)
COUNT_POLICY_MAX = 10**6
RARE_PLAY_POLICY_FLAGS = (
    "hit_split_aces",
    "double_after_split_aces",
    "double_on_split_aces",
    "double_on_split_tens",
    "no_peek_blackjack_pays_1to1",
)

DEFAULT_PLAY_STRATEGY_BASIS = "simple_composite"
DEFAULT_SHUFFLE_PRNG_VARIANT = "xoshiro256ss"
SHUFFLE_PRNG_VARIANTS = ("mulberry32", "xoshiro256ss")
PLAY_STRATEGY_BASIS_DETAILS = {
    "pure_basic": {
        "label": "Pure Basic Strategy",
        "description": "Use the base authored basic-strategy table with no composition overrides.",
        "composition_profile": "none",
        "composition_profile_version": None,
    },
    "simple_composite": {
        "label": "Simple Composite Basic Strategy",
        "description": "Pure basic strategy plus the single 3-card 16 vs T stand override.",
        "composition_profile": "simple_3card16vT",
        "composition_profile_version": "v1",
    },
    "extended_composite_v1": {
        "label": "Extended Composite Basic Strategy v1",
        "description": "Base basic strategy plus the current curated composition-override profile.",
        "composition_profile": "extended_composite",
        "composition_profile_version": "v1",
    },
    "exact_deck": {
        "label": "Exact-Deck Basic Strategy",
        "description": "Use the authored deck-specific play policy for the selected rules and deck count.",
        "composition_profile": "exact_deck_authored",
        "composition_profile_version": "v1",
    },
}
PLAY_STRATEGY_BASIS_ALIASES = {
    "pure": "pure_basic",
    "pure_basic_strategy": "pure_basic",
    "simple": "simple_composite",
    "simple_composite_basic_strategy": "simple_composite",
    "extended": "extended_composite_v1",
    "extended_composite": "extended_composite_v1",
    "extended_composite_basic_strategy": "extended_composite_v1",
    "extended_composite_basic_strategy_v1": "extended_composite_v1",
    "complete_composite": "extended_composite_v1",
    "complete_composite_basic_strategy": "extended_composite_v1",
    "exact": "exact_deck",
    "exact_deck_basic_strategy": "exact_deck",
    "complete_basic": "exact_deck",
    "complete_basic_strategy": "exact_deck",
}


def load_output_paths_config() -> dict:
    cfg_path = Path(os.environ.get("OUTPUT_PATHS_CONFIG", OUTPUT_PATHS_DEFAULT))
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing output paths config at {cfg_path}. "
            f"Create {OUTPUT_PATHS_DEFAULT} or set OUTPUT_PATHS_CONFIG."
        )
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def resolve_output_dir(rel_or_abs_path: str) -> Path:
    raw = Path(rel_or_abs_path)
    return raw if raw.is_absolute() else (REPO_ROOT / raw)


def get_manifest_output_dir(manifest_kind: str, output_paths: dict) -> Path:
    manifests = output_paths.get("manifests", {})
    out = manifests.get(manifest_kind)
    if not out:
        raise KeyError(
            f"manifest_kind '{manifest_kind}' not found in output paths config (manifests)."
        )
    return resolve_output_dir(out)


def determine_manifest_kind(opts: dict, explicit_kind=None) -> str:
    if explicit_kind:
        return explicit_kind
    forced_state = opts.get("forced_state")
    if forced_state and forced_state.get("enabled"):
        return "forced_state"
    return "play"


def _is_noise_file(p: Path) -> bool:
    name = p.name
    return name.startswith("._") or name in NOISE_FILENAMES or name.startswith(".")


def normalize_play_strategy_basis(value) -> str:
    if value in (None, ""):
        return DEFAULT_PLAY_STRATEGY_BASIS
    token = re.sub(r"_+", "_", str(value).strip().lower().replace("-", "_").replace(" ", "_"))
    token = PLAY_STRATEGY_BASIS_ALIASES.get(token, token)
    if token not in PLAY_STRATEGY_BASIS_DETAILS:
        valid = ", ".join(sorted(PLAY_STRATEGY_BASIS_DETAILS))
        raise ValueError(f"Unknown play strategy basis '{value}'. Expected one of: {valid}")
    return token


def play_strategy_basis_details(value=None) -> dict:
    basis = normalize_play_strategy_basis(value)
    meta = deepcopy(PLAY_STRATEGY_BASIS_DETAILS[basis])
    meta["key"] = basis
    return meta


def play_strategy_basis_menu() -> list[tuple[str, dict]]:
    return [(meta["label"], {"key": key, **meta}) for key, meta in PLAY_STRATEGY_BASIS_DETAILS.items()]


# --------------------------------------------------------------------------------------
# JSON / JSONC helpers
# --------------------------------------------------------------------------------------
def _strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments outside strings; strip trailing commas before } or ]"""
    out = []
    i = 0
    n = len(text)
    in_str = False
    str_quote = ""
    in_line_comment = False
    in_block_comment = False
    escape = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append(ch)
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == str_quote:
                in_str = False
            i += 1
            continue

        if ch == '"' or ch == "'":
            in_str = True
            str_quote = ch
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue

        out.append(ch)
        i += 1

    s = "".join(out)
    out2 = []
    i = 0
    n = len(s)
    in_str = False
    str_quote = ""
    escape = False

    while i < n:
        ch = s[i]
        if in_str:
            out2.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == str_quote:
                in_str = False
            i += 1
            continue

        if ch == '"' or ch == "'":
            in_str = True
            str_quote = ch
            out2.append(ch)
            i += 1
            continue

        if ch in ("}", "]"):
            j = len(out2) - 1
            while j >= 0 and out2[j].isspace():
                j -= 1
            if j >= 0 and out2[j] == ",":
                out2.pop(j)
        out2.append(ch)
        i += 1

    return "".join(out2)


def load_jsonc(path: Path):
    raw = path.read_text(encoding="utf-8-sig")
    cleaned = _strip_jsonc(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        ctx = cleaned[max(0, e.pos - 60): e.pos + 60].replace("\n", "\\n")
        raise ValueError(f"JSONC parse error in {path.name} at char {e.pos}: {e.msg}\n…{ctx}…") from e


def save_json(p: Path, obj: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def sha256_of(obj) -> str:
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


# Fields excluded from sim_hash. `generated_at` is a wall-clock stamp;
# `sim_hash` cannot hash itself; `manifest_id` is a derived label, not
# configuration. Everything else is simulation-affecting input.
SIM_HASH_EXCLUDED_FIELDS = ("generated_at", "sim_hash", "manifest_id")


def compute_sim_hash(manifest: dict) -> str:
    """Content hash of a manifest's simulation-affecting fields.

    Call this AFTER every simulation-affecting field is attached. Callers
    that add fields post-build (e.g. configurator_s attaching
    `observer_count`) must recompute, or the hash silently fails to cover
    them: two manifests differing only in that field would hash alike.

    Excluding a fixed field set — rather than relying on which keys happen
    to exist when the hash is taken — is what makes the digest reproducible
    from a finished manifest on disk.
    """
    return sha256_of({k: v for k, v in manifest.items()
                      if k not in SIM_HASH_EXCLUDED_FIELDS})


# --------------------------------------------------------------------------------------
# Console helpers
# --------------------------------------------------------------------------------------
def pick_one(title: str, options: list, default_idx: int = 0) -> int:
    print(f"\n{title}")
    for i, o in enumerate(options, 1):
        print(f"  [{i}] {o}")
    while True:
        raw = input(f"Select # [{default_idx+1}]: ").strip()
        if not raw:
            return default_idx
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return idx
        print("Invalid selection, try again.")


def input_int(prompt: str, default: int) -> int:
    while True:
        s = input(f"{prompt} [{default}]: ").strip()
        if not s:
            return default
        try:
            return int(s)
        except Exception:
            print("Enter an integer.")


def input_float(prompt: str, default: float) -> float:
    while True:
        s = input(f"{prompt} [{default}]: ").strip()
        if not s:
            return default
        try:
            return float(s)
        except Exception:
            print("Enter a number.")


def input_penetration_pct(prompt: str, default: float) -> float:
    """Input penetration as percentage (0-100), convert to fraction (0,1]"""
    while True:
        s = input(f"{prompt} [{default}]: ").strip()
        if not s:
            pct = default
        else:
            try:
                pct = float(s)
            except Exception:
                print("Enter a number.")
                continue

        if pct <= 0:
            print("Penetration must be > 0%.")
            continue
        if pct > 100:
            print("Penetration must be ≤ 100%.")
            continue

        return pct / 100.0  # Convert to fraction


# --------------------------------------------------------------------------------------
# Rules-code helpers
# --------------------------------------------------------------------------------------
def rules_code_short(opts):
    s17 = "H17" if opts["dealer_hits_soft_17"] else "S17"
    doa = "DOA" if opts["double_on_any_two"] else "D10"
    das = "DAS" if opts["double_after_split"] else "NDAS"
    ls = "LS" if opts["surrender_allowed"] else "NS"
    # Rare rule tokens (short)
    rare = []
    if opts.get("hit_split_aces"):
        rare.append("HSA")
    if opts.get("double_after_split_aces"):
        rare.append("DASA")
    if opts.get("double_on_split_aces"):
        rare.append("DOSA")
    if opts.get("double_on_split_tens"):
        rare.append("DOST")
    if opts.get("no_peek_blackjack_pays_1to1"):
        rare.append("NP1to1")
    if opts.get("blackjack_pays", 1.5) != 1.5:
        # 1.2 -> BJ65 (6:5); other ratios spelled out (e.g. BJ1x0)
        bj = opts["blackjack_pays"]
        rare.append("BJ65" if bj == 1.2 else f"BJ{str(bj).replace('.', 'x')}")
    return f"{s17}{doa}{das}{ls}" + ("-" + "-".join(rare) if rare else "")


def rules_code_human(opts):
    s17 = "H17" if opts["dealer_hits_soft_17"] else "S17"
    doa = "DOA" if opts["double_on_any_two"] else "D10"
    das = "DAS" if opts["double_after_split"] else "NDAS"
    ls = "LS" if opts["surrender_allowed"] else "NS"
    rsa = "RSA" if opts["resplit_aces"] else "NRSA"
    rare = []
    if opts.get("hit_split_aces"):
        rare.append("Hit split aces")
    if opts.get("double_after_split_aces"):
        rare.append("Double after split aces")
    if opts.get("double_on_split_aces"):
        rare.append("Double on split aces")
    if opts.get("double_on_split_tens"):
        rare.append("Double on split tens")
    if opts.get("no_peek_blackjack_pays_1to1"):
        rare.append("No-peek BJ 1:1")
    if opts.get("blackjack_pays", 1.5) != 1.5:
        rare.append("BJ pays 6:5" if opts["blackjack_pays"] == 1.2
                    else f"BJ pays {opts['blackjack_pays']}")
    rare_str = (" | " + " | ".join(rare)) if rare else ""
    return f"{s17} {doa} {das} {ls} {rsa}{rare_str}"


def long_key_from_opts(opts, counting_name, selection_label, deviation_key=None, entry_policy_key=None, play_strategy_key=None, table=None, error_key=None):
    peek = opts["dealer_peek_mode"]
    penetration = opts.get("penetration_pct")

    # Only use the short key for counting_name (no spaces or parens)
    def short_key(name):
        # Remove anything after first space or '('
        token = re.split(r"[ (]", str(name))[0]
        # Convert '+' (deviation stack separator) to a placeholder, strip other special chars,
        # then restore the double-underscore boundary so stack IDs remain distinguishable.
        STACK_SEP = "\x00"  # non-printable placeholder safe from regex char class
        token = token.replace("+", STACK_SEP)
        token = re.sub(r"[^A-Za-z0-9._=\-\x00]+", "_", token)
        token = re.sub(r"_+", "_", token)
        token = token.replace(STACK_SEP, "__")
        token = token.strip("_")
        return token or "unknown"

    parts = [
        f"{opts['decks']}D",
        "H17" if opts["dealer_hits_soft_17"] else "S17",
        "DOA" if opts["double_on_any_two"] else "D10",
        "DAS" if opts["double_after_split"] else "NDAS",
        "RSA" if opts["resplit_aces"] else "NRSA",
        "LS" if opts["surrender_allowed"] else "NS",
        *(["BJ65" if opts["blackjack_pays"] == 1.2
           else f"BJ{str(opts['blackjack_pays']).replace('.', 'x')}"]
          if opts.get("blackjack_pays", 1.5) != 1.5 else []),
        f"peek={peek}",
        f"pen={int(penetration*100)}" if penetration is not None else "Default75",
        short_key(counting_name),
        short_key(selection_label),
    ]

    burn_cards = int(opts.get("burn_cards", 0) or 0)
    if burn_cards > 0:
        parts.append(f"burn{burn_cards}")

    tc_divisor_mode = str(opts.get("tc_divisor_mode", "half_deck") or "half_deck")
    parts.append(f"tcdiv_{short_key(tc_divisor_mode)}")
    tc_divisor_basis = str(opts.get("tc_divisor_basis", "cards_remaining") or "cards_remaining")
    if tc_divisor_basis != "cards_remaining":
        parts.append(f"tcbasis_{short_key(tc_divisor_basis)}")
    tc_bucket_rounding_mode = str(opts.get("tc_bucket_rounding_mode", "away_from_zero") or "away_from_zero")
    if tc_bucket_rounding_mode != "away_from_zero":
        parts.append(f"tcbucket_{short_key(tc_bucket_rounding_mode)}")

    # Add deviation key if present
    if deviation_key:
        parts.append(short_key(deviation_key))
    # Add basic-strategy ERROR key if present (distinct 'err_' prefix so an
    # error manifest never collides with a baseline or a deviation manifest).
    if error_key:
        parts.append("err_" + short_key(error_key))
    # Add entry policy key if present
    if entry_policy_key:
        parts.append(short_key(entry_policy_key))
    if play_strategy_key:
        parts.append(f"play_{short_key(play_strategy_key)}")
    # Rare rule tokens
    if opts.get("hit_split_aces"):
        parts.append("HSA")
    if opts.get("double_after_split_aces"):
        parts.append("DASA")
    if opts.get("double_on_split_aces"):
        parts.append("DOSA")
    if opts.get("double_on_split_tens"):
        parts.append("DOST")
    if opts.get("no_peek_blackjack_pays_1to1"):
        parts.append("NP1to1")

    # Table-geometry token. Heads-up tables (the historical default)
    # produce no token here, so heads-up manifests keep the filenames
    # they had before this change — backward compatible with v1+v2 of
    # the real-world-sessions experiment and with every prior BJW
    # experiment that never set environment.table.
    #
    # Multi-seat tables encode total_players plus a deterministic stack
    # of co-seat policy keys in primary-then-ascending-seat order, so
    # two manifests with identical primary configs but different
    # table-size or co-seat assignments produce distinct filenames.
    # This is what fixes the v3 multi-seat filename collision that
    # previously forced the runner to copy each manifest to a per-cell
    # location before pointing the simulator at it.
    if table is not None:
        try:
            total_players = int(table.get("total_players") or 1)
        except (TypeError, ValueError):
            total_players = 1
        player_seat = table.get("player_seat") or 1
        if total_players > 1:
            # Abbreviation table for co-seat policy keys. Keeps the
            # seats-token short enough that 4-seat permutations don't
            # blow past the 255-byte filename limit on macOS/ext4.
            # A 4-seat permutation of three full-length keys
            # ("composition_dependent_basic" × 3 = 84 chars + separators
            # + the rest of the filename) exceeds 255 bytes.
            #
            # The abbreviations are deterministic and distinct; same
            # abbreviation always maps to the same key. The manifest
            # itself still carries the full play_policy_key value in
            # environment.table.seat_profiles, so consumers reading the
            # manifest see the full key. Only the filename uses the
            # abbreviation.
            POLICY_ABBREVIATIONS = {
                "basic_strategy":               "BS",
                "pure_basic":                   "PB",
                "composition_dependent_basic":  "CC",
                "never_surrender":              "NS",
                "pure_basic_never_surrender":   "PBNS",
                "never_bust":                   "NB",
                "dealer_mimic_s17":             "DMS17",
                "dealer_mimic_h17":             "DMH17",
            }
            seats_token = f"seats{total_players}"
            if player_seat != 1:
                seats_token += f"_pseat{int(player_seat)}"
            co_seat_keys: list[str] = []
            for prof in table.get("seat_profiles") or []:
                if prof.get("role") == "co_seat":
                    key = str(prof.get("play_policy_key") or "default")
                    abbr = POLICY_ABBREVIATIONS.get(key)
                    if abbr is not None:
                        co_seat_keys.append(abbr)
                    else:
                        # Unknown policy: fall back to short_key on the
                        # full key so we still get a deterministic token,
                        # even if it's longer.
                        co_seat_keys.append(short_key(key))
            if co_seat_keys:
                # Use "+" as the in-stack separator. short_key already
                # converts "+" to "__" when sanitizing, so the token
                # survives the rest of the pipeline as a single
                # underscore-delimited string with __ between policies.
                seats_token += "_" + "+".join(co_seat_keys)
            parts.append(short_key(seats_token))

    rs = opts["random_source"]
    if rs["type"] == "preshuffled_binary":
        parts.append(f"offset{int(rs.get('offset', 0))}")
    else:
        rs_variant = str(rs.get("shuffle_prng_variant") or DEFAULT_SHUFFLE_PRNG_VARIANT)
        parts.append(f"shuffle_{short_key(rs_variant)}")
        parts.append(f"seed{int(rs.get('seed', 0))}")

    forced_state = opts.get("forced_state")
    if forced_state and forced_state.get("enabled"):
        def _fmt_float(val):
            try:
                if float(val).is_integer():
                    return str(int(val))
            except Exception:
                pass
            s = f"{float(val):.3f}".rstrip("0").rstrip(".")
            return s.replace(".", "p")

        count_name = forced_state.get("count_name") or "count"
        count_min = forced_state.get("count_min")
        count_max = forced_state.get("count_max")
        dr_min = forced_state.get("decks_remaining_min")
        dr_max = forced_state.get("decks_remaining_max")
        accepted = forced_state.get("accepted_hands_target")
        max_rounds = forced_state.get("max_rounds")

        if count_min is not None and count_max is not None:
            parts.append(f"FSTATE_{count_name}{_fmt_float(count_min)}to{_fmt_float(count_max)}")
        if dr_min is not None and dr_max is not None:
            parts.append(f"DREM{_fmt_float(dr_min)}to{_fmt_float(dr_max)}")
        if accepted is not None:
            parts.append(f"A{int(accepted)}")
        if max_rounds is not None:
            parts.append(f"MR{int(max_rounds)}")

    return "_".join(parts)


# --------------------------------------------------------------------------------------
# Discovery of authoring assets
# --------------------------------------------------------------------------------------
def require_dir(path: Path, label: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing {label} at {path}")


def discover_authoring_play_policies():
    """Scan repo for *.play_policy.v1.json and map rules codes."""
    found = {}
    for p in RULES_DIR.rglob("*.play_policy.v1.json"):
        if _is_noise_file(p):
            continue
        stem = p.stem
        if stem.endswith(".play_policy.v1"):
            stem = stem[: -len(".play_policy.v1")]
        code = stem.upper()
        if re.match(r"^[SH]17[A-Z0-9]+$", code):
            found.setdefault(code, p)
    return found


def play_policy_code_candidates(opts: dict, play_strategy_basis=None) -> list[str]:
    basis = normalize_play_strategy_basis(play_strategy_basis)
    base_code = rules_code_short(opts)
    if basis == "exact_deck":
        decks = opts.get("decks")
        if not isinstance(decks, int) or decks <= 0:
            raise ValueError(f"Exact-deck play strategy basis requires a positive deck count, got {decks!r}")
        return [f"{base_code}{decks}D"]
    return [base_code]


def strip_play_policy_rare_rule_flags(opts: dict) -> dict:
    base_opts = dict(opts)
    for key in RARE_PLAY_POLICY_FLAGS:
        base_opts[key] = False
    # Payout ratio never selects a different play policy (basic strategy
    # is payout-invariant); neutralize so the BJ65 token doesn't leak
    # into policy lookup.
    base_opts["blackjack_pays"] = 1.5
    return base_opts


def resolve_play_policy_selection(opts: dict, play_strategy_basis=None) -> dict:
    basis_meta = play_strategy_basis_details(play_strategy_basis)
    discovered_map = discover_authoring_play_policies()
    requested_candidates = play_policy_code_candidates(opts, basis_meta["key"])
    requested_code = requested_candidates[0]
    resolved_code = next((code for code in requested_candidates if code in discovered_map), None)
    resolution_note = None

    if resolved_code is None:
        fallback_opts = strip_play_policy_rare_rule_flags(opts)
        fallback_candidates = play_policy_code_candidates(fallback_opts, basis_meta["key"])
        resolved_code = next((code for code in fallback_candidates if code in discovered_map), None)
        if resolved_code is None:
            basis_label = basis_meta["label"]
            raise FileNotFoundError(
                f"No authoring play_policy found for {basis_label}: requested={requested_candidates}, "
                f"rare-rule fallback={fallback_candidates}."
            )
        resolution_note = (
            f"No authoring play_policy found for {requested_candidates[0]}; "
            f"using rare-rule fallback {resolved_code}."
        )

    play_policy_path = discovered_map[resolved_code]
    author_doc = load_jsonc(play_policy_path)
    probs = validate_author_play_doc(author_doc, play_policy_path.name)
    if probs:
        joined = "; ".join(probs)
        raise ValueError(f"Authoring play policy validation failed for {play_policy_path.name}: {joined}")
    author_doc = apply_optional_overrides(author_doc)

    return {
        "requested_code": requested_code,
        "rules_code": resolved_code,
        "play_policy_path": play_policy_path,
        "play_policy_source": play_policy_path.name,
        "author_doc": author_doc,
        "play_strategy_basis": basis_meta["key"],
        "play_strategy_basis_label": basis_meta["label"],
        "composition_profile": basis_meta["composition_profile"],
        "composition_profile_version": basis_meta["composition_profile_version"],
        "resolution_note": resolution_note,
    }


def load_counting_defs():
    require_dir(COUNTING_DIR, "counting dir")
    defs = {}
    # Load both v1 and v2 counting systems
    for pattern in ["*.v1.json", "*.v2.json"]:
        for p in COUNTING_DIR.glob(pattern):
            if _is_noise_file(p):
                continue
            doc = load_jsonc(p)
            key = doc.get("key") or p.stem
            defs[key] = doc
    if not defs:
        raise RuntimeError("No counting definitions found.")
    return defs


def load_spreads():
    require_dir(SPREADS_DIR, "spreads dir")
    defs = {}
    # Scan both root directory and subdirectories for spread files
    for p in SPREADS_DIR.glob("**/*.v1.json"):
        if _is_noise_file(p):
            continue
        doc = load_jsonc(p)
        key = doc.get("key") or p.stem
        defs[key] = doc
    return defs


def load_policies():
    require_dir(POLICY_DIR, "policy dir")
    defs = {}
    for p in POLICY_DIR.glob("*.v1.json"):
        if _is_noise_file(p):
            continue
        doc = load_jsonc(p)
        key = doc.get("key") or p.stem
        defs[key] = doc
    return defs


def load_deviations():
    require_dir(DEVIATIONS_DIR, "deviations dir")
    defs = {}
    for p in DEVIATIONS_DIR.rglob("*.v1.json"):
        if _is_noise_file(p):
            continue
        doc = load_jsonc(p)
        key = doc.get("key") or p.stem
        defs[key] = doc
    return defs


def load_errors():
    # Basic-strategy ERROR packs (errors.v1). Semantically distinct from
    # deviations (a deviation is a correct, +EV count-based index play; an error
    # is a deterministic WRONG play priced for its cost). They reuse the override
    # runtime under the covers but live in their own directory, their own
    # manifest field (policies.errors), and their own telemetry counters.
    if not ERRORS_DIR.exists():
        return {}
    defs = {}
    for p in ERRORS_DIR.rglob("*.v1.json"):
        if _is_noise_file(p):
            continue
        doc = load_jsonc(p)
        key = doc.get("key") or p.stem
        defs[key] = doc
    return defs


def load_entry_policies():
    require_dir(ENTRY_DIR, "entry dir")
    defs = {}
    for p in ENTRY_DIR.glob("*.v1.json"):
        if _is_noise_file(p):
            continue
        doc = load_jsonc(p)
        key = doc.get("key") or p.stem
        defs[key] = doc
    return defs


def load_compat():
    if not COMPAT_PATH.exists():
        raise FileNotFoundError(f"Missing compatibility map at {COMPAT_PATH}")
    return load_jsonc(COMPAT_PATH)


# --------------------------------------------------------------------------------------
# Authoring play-policy expansion
# --------------------------------------------------------------------------------------
ALLOWED_ACTIONS = {"H", "S", "D", "DH", "DS", "P", "SU"}
UPCARDS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "A"]


def norm_up(u: str) -> str:
    u = u.strip().upper()
    return "T" if u in {"10", "T", "J", "Q", "K"} else u


def norm_pair_rank(r: str) -> str:
    r = r.strip().upper()
    if r in {"11", "10", "T", "J", "Q", "K"}:
        return "T"
    return r


def expand_author_v1_to_flat_map(author_doc: dict, bucketing: dict) -> dict:
    """
    author_doc: {"version":"v1","rules_code":"...","rules":[{"when":...,"do":"..."}, ...]}
    bucketing: e.g., {"name":"RC","range":{"min":-40,"max":40}}
    """
    if not isinstance(author_doc, dict) or author_doc.get("version") != "v1":
        raise ValueError("Not an author v1 play_policy document.")
    rules = author_doc.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError("Author v1: missing or empty 'rules'.")

    b = bucketing or {"name": "RC", "range": {"min": -40, "max": 40}}
    rmin = int(b.get("range", {}).get("min", -40))
    rmax = int(b.get("range", {}).get("max", 40))
    buckets = range(rmin, rmax + 1)

    out = {}
    for idx, r in enumerate(rules, 1):
        act = r.get("do", "").strip().upper()
        if act not in ALLOWED_ACTIONS:
            raise ValueError(f"Author v1 rule #{idx}: invalid action '{act}'")

        w = r.get("when", {})
        if "player_kind" in w and "total" in w and "dealer_up" in w:
            kind = w["player_kind"].strip().upper()
            if kind not in {"H", "S"}:
                raise ValueError(f"Author v1 rule #{idx}: player_kind must be H or S.")
            total = int(w["total"])
            up = norm_up(str(w["dealer_up"]))
            if up not in UPCARDS:
                raise ValueError(
                    f"Author v1 rule #{idx}: dealer_up '{w['dealer_up']}' "
                    f"normalized to '{up}' not in {UPCARDS}.")
            for c in buckets:
                key = f"{kind}|{total}|D|{up}|C|{c}|F|base"
                out[key] = act

        elif "pair_rank" in w and "dealer_up" in w:
            rank = norm_pair_rank(str(w["pair_rank"]))
            if rank not in {"A", "2", "3", "4", "5", "6", "7", "8", "9", "T"}:
                raise ValueError(f"Author v1 rule #{idx}: invalid pair_rank '{w['pair_rank']}'")
            up = norm_up(str(w["dealer_up"]))
            if up not in UPCARDS:
                raise ValueError(
                    f"Author v1 rule #{idx}: dealer_up '{w['dealer_up']}' "
                    f"normalized to '{up}' not in {UPCARDS}.")
            for c in buckets:
                key = f"P|{rank}|D|{up}|C|{c}|F|base"
                out[key] = act

        else:
            raise ValueError(f"Author v1 rule #{idx}: unrecognized 'when' shape {w!r}")

    if not out:
        raise ValueError("Author v1 expanded to empty map (unexpected).")
    return out


def _extract_play_policy_buckets(play_policy_map: dict) -> list[int]:
    buckets = set()
    for key in play_policy_map:
        parts = key.split("|")
        for i, part in enumerate(parts[:-1]):
            if part == "C":
                try:
                    buckets.add(int(parts[i + 1]))
                except Exception:
                    pass
                break
    return sorted(buckets)


def _add_play_policy_override(
    play_policy_map: dict, buckets: list[int], hand_kind: str, hand_value: str, dealer_up: str, num_cards: int, action: str
) -> None:
    for bucket in buckets:
        key = f"{hand_kind}|{hand_value}|D|{dealer_up}|C|{bucket}|F|base|cards:{num_cards}"
        play_policy_map[key] = action


def add_simple_composition_dependent_overrides(play_policy_map: dict) -> dict:
    """
    Add the minimal composite-basic override set.

    Current profile:
    - 3-card hard 16 vs T -> Stand
    """
    buckets = _extract_play_policy_buckets(play_policy_map)
    if not buckets:
        return play_policy_map
    _add_play_policy_override(play_policy_map, buckets, "H", "16", "T", 3, "S")
    return play_policy_map


def add_extended_composition_dependent_overrides_v1(play_policy_map: dict) -> dict:
    """
    Add the current curated composition-dependent override set.

    These are checked before regular total-dependent keys in the simulator.
    """
    buckets = _extract_play_policy_buckets(play_policy_map)
    if not buckets:
        return play_policy_map

    # 3-card and higher hard 16 vs high dealer cards: Stand instead of Surrender/Hit.
    for num_cards in [3, 4, 5, 6, 7, 8, 9, 10]:
        _add_play_policy_override(play_policy_map, buckets, "H", "16", "T", num_cards, "S")
        _add_play_policy_override(play_policy_map, buckets, "H", "16", "9", num_cards, "S")
        _add_play_policy_override(play_policy_map, buckets, "H", "16", "A", num_cards, "S")

    # 3-card hard 12 vs 4/5/6: Stand instead of basic strategy.
    for num_cards in [3, 4, 5, 6]:
        _add_play_policy_override(play_policy_map, buckets, "H", "12", "4", num_cards, "S")
        _add_play_policy_override(play_policy_map, buckets, "H", "12", "5", num_cards, "S")
        _add_play_policy_override(play_policy_map, buckets, "H", "12", "6", num_cards, "S")

    return play_policy_map


def add_composition_dependent_overrides(play_policy_map: dict) -> dict:
    """Backward-compatible alias for the current extended composite profile."""
    return add_extended_composition_dependent_overrides_v1(play_policy_map)


def apply_optional_overrides(base_doc: dict) -> dict:
    """Optional: merge another authoring doc (same schema) before expansion."""
    if not OPTIONAL_OVERRIDES.exists():
        return base_doc
    try:
        ovr = load_jsonc(OPTIONAL_OVERRIDES)
        if ovr.get("version") == "v1" and isinstance(ovr.get("rules"), list):
            merged = deepcopy(base_doc)
            merged.setdefault("rules", [])
            merged["rules"].extend(ovr["rules"])
            return merged
    except Exception as e:
        print(f"[WARN] Failed reading overrides: {e}")
    return base_doc


def should_apply_default_composition_overrides(author_doc: dict) -> bool:
    return bool(author_doc.get("apply_default_composition_overrides", True))


def compile_play_policy_map(author_doc: dict, bucketing: dict, play_strategy_basis=None) -> dict:
    basis = normalize_play_strategy_basis(play_strategy_basis)
    play_policy_map = expand_author_v1_to_flat_map(author_doc, bucketing)
    if basis == "simple_composite":
        return add_simple_composition_dependent_overrides(play_policy_map)
    if basis == "extended_composite_v1":
        return add_extended_composition_dependent_overrides_v1(play_policy_map)
    if basis == "pure_basic":
        return play_policy_map
    if basis == "exact_deck":
        return play_policy_map
    if should_apply_default_composition_overrides(author_doc):
        return add_extended_composition_dependent_overrides_v1(play_policy_map)
    return play_policy_map


# --------------------------------------------------------------------------------------
# Phase 2: per-seat play policies for non-primary co-seats
# --------------------------------------------------------------------------------------
# Aliased seat-style keys (no separate file under data/rules/policy/seat_styles/).
# Each alias resolves to an existing play-policy file by deriving the file from
# the rule cell. The configurator embeds the resolved play_policy decision map
# into each co_seat profile, plus a play_policy_meta block declaring count_blind.
ALIASED_SEAT_STYLE_KEYS = {
    "basic_strategy",
    "composition_dependent_basic",
    "never_surrender",
    "pure_basic",
    "pure_basic_never_surrender",
}


def _seat_style_path(key: str) -> Path:
    return SEAT_STYLES_DIR / f"{key}.play_policy.v1.json"


def discover_authored_seat_styles() -> dict[str, Path]:
    """Scan data/rules/policy/seat_styles/ for *.play_policy.v1.json files.
    Returns {style_key: path} where style_key is the filename stem (e.g.
    'dealer_mimic_h17')."""
    found: dict[str, Path] = {}
    if not SEAT_STYLES_DIR.exists():
        return found
    for p in SEAT_STYLES_DIR.rglob("*.play_policy.v1.json"):
        if _is_noise_file(p):
            continue
        stem = p.stem
        if stem.endswith(".play_policy.v1"):
            stem = stem[: -len(".play_policy.v1")]
        found[stem] = p
    return found


def _resolve_alias_seat_style(
    alias_key: str,
    opts: dict,
) -> tuple[dict, str, str]:
    """Resolve an aliased seat-style key (basic_strategy /
    composition_dependent_basic / never_surrender) to an authored play-policy
    document. Returns (author_doc, source_label, basis).

    - basic_strategy: matches the primary's play_strategy_basis. This makes
      the default co-seat play match what the legacy pre-Phase-2 simulator did
      when primary used (e.g.) simple_composite — preserving the Phase 1
      bit-identity gate at all-basic seats. WARNING: because this alias is a
      chameleon (it copies the primary), it is NOT a fixed strategy and is
      unsuitable for experiments that need a co-seat playing a specific,
      primary-independent policy. Use pure_basic (or
      composition_dependent_basic) for that. See the July 2026 seat-matrix
      BS-semantics correction in CLAUDE.md.
    - pure_basic: explicit pure_basic (totals-only basic strategy, hits
      3-card 16 vs T), regardless of what primary uses.
    - composition_dependent_basic: explicit simple_composite, regardless of
      what primary uses.
    - never_surrender: same rule cell as primary but with surrender_allowed=False.
      Falls back to basic_strategy semantics when the rule cell has no surrender
      anyway. WARNING: like basic_strategy, this alias is a chameleon (its
      basis follows the primary). For a fixed, primary-independent
      no-surrender co-seat use pure_basic_never_surrender.
    - pure_basic_never_surrender: explicit pure_basic with
      surrender_allowed=False, regardless of what primary uses.
    """
    if alias_key == "basic_strategy":
        sub_basis = opts.get("play_strategy_basis") or "pure_basic"
        sub_opts = dict(opts)
    elif alias_key == "pure_basic":
        sub_basis = "pure_basic"
        sub_opts = dict(opts)
    elif alias_key == "composition_dependent_basic":
        sub_basis = "simple_composite"
        sub_opts = dict(opts)
    elif alias_key == "never_surrender":
        sub_basis = opts.get("play_strategy_basis") or "pure_basic"
        sub_opts = dict(opts)
        sub_opts["surrender_allowed"] = False
    elif alias_key == "pure_basic_never_surrender":
        sub_basis = "pure_basic"
        sub_opts = dict(opts)
        sub_opts["surrender_allowed"] = False
    else:  # pragma: no cover
        raise ValueError(f"Unknown aliased seat-style key: {alias_key!r}")
    sel = resolve_play_policy_selection(sub_opts, sub_basis)
    return sel["author_doc"], f"alias→{sel['play_policy_source']}", sub_basis


def resolve_seat_style_policy(
    seat_style_key: str,
    opts: dict,
    bucketing: dict,
) -> dict:
    """Resolve a seat-style key (CLI --seat-policy SEAT=KEY) to a manifest-ready
    payload for a single co_seat profile. Returns a dict with:
        {
          "play_policy_key": str,   # the key as supplied by the user (or default)
          "play_policy": dict,      # flat decision map, ready for the simulator
          "play_policy_meta": {key, name, count_blind: True, source, description?}
        }

    Authored keys (e.g. 'dealer_mimic_h17') resolve to files under
    SEAT_STYLES_DIR. Aliased keys resolve via _resolve_alias_seat_style to the
    rule cell's existing per-cell play-policy file. count_blind=True is
    enforced for authored files (must be a top-level field in the doc) and
    asserted true for aliases (the existing per-cell basic policies don't read
    count, so they are count-blind by construction).
    """
    if not isinstance(seat_style_key, str) or not seat_style_key:
        raise ValueError(f"seat_style_key must be a non-empty string; got {seat_style_key!r}")

    if seat_style_key in ALIASED_SEAT_STYLE_KEYS:
        author_doc, source_label, alias_basis = _resolve_alias_seat_style(seat_style_key, opts)
        meta = {
            "key": seat_style_key,
            "name": {
                "basic_strategy": "Basic Strategy (alias)",
                "pure_basic": "Pure Basic Strategy (alias)",
                "composition_dependent_basic": "Composition-Dependent Basic (alias)",
                "never_surrender": "Never Surrender (alias)",
                "pure_basic_never_surrender": "Pure Basic, Never Surrender (alias)",
            }[seat_style_key],
            "count_blind": True,
            "source": source_label,
        }
    else:
        alias_basis = None
        # Authored seat-style file
        path = _seat_style_path(seat_style_key)
        if not path.exists():
            authored = sorted(discover_authored_seat_styles().keys())
            raise FileNotFoundError(
                f"Unknown seat-style key {seat_style_key!r}. "
                f"Authored styles: {authored}. "
                f"Aliased styles: {sorted(ALIASED_SEAT_STYLE_KEYS)}."
            )
        author_doc = load_jsonc(path)
        # Schema-validate against play_policy_seat_style.v1.json (NOT the
        # primary author schema — seat-style files have additional required
        # fields and a wider rules_code regex). The schema enforces
        # count_blind: true, so the previous explicit Python check was
        # removed; any future shape change shows up here as a single
        # validation error instead of needing a code edit.
        probs = validate_seat_style_play_doc(author_doc, path.name)
        if probs:
            joined = "; ".join(probs)
            raise ValueError(
                f"Seat-style policy {path.name} failed schema validation: {joined}"
            )
        meta = {
            "key": seat_style_key,
            "name": author_doc.get("name", seat_style_key),
            "count_blind": True,
            "source": author_doc.get("source", path.name),
        }
        if author_doc.get("description"):
            meta["description"] = author_doc["description"]

    # Materialize the flat decision map. For authored seat-style files
    # (alias_basis is None), use pure_basic so we don't apply composition
    # overrides on top of an already-explicit authored policy. For aliased
    # styles, use the basis the alias resolved to (typically the primary's
    # basis for `basic_strategy` / `never_surrender`, always simple_composite
    # for `composition_dependent_basic`).
    seat_compile_basis = alias_basis if alias_basis else "pure_basic"
    seat_play_map = compile_play_policy_map(author_doc, bucketing, play_strategy_basis=seat_compile_basis)

    return {
        "play_policy_key": seat_style_key,
        "play_policy": seat_play_map,
        "play_policy_meta": meta,
    }


# --------------------------------------------------------------------------------------
# Phase 3: per-seat mistake models for non-primary co-seats.
# --------------------------------------------------------------------------------------
MISTAKE_MODEL_REQUIRED_CLASS_KEYS = {
    "hard_hit_stand", "soft_hit_stand", "hard_double", "soft_double",
    "pair_split", "surrender", "insurance",
}


def _mistake_model_path(key: str) -> Path:
    return MISTAKE_MODELS_DIR / f"{key}.json"


def discover_authored_mistake_models() -> dict[str, Path]:
    """Return a {key: Path} map of authored mistake-model files."""
    out: dict[str, Path] = {}
    if not MISTAKE_MODELS_DIR.exists():
        return out
    for p in MISTAKE_MODELS_DIR.glob("*.json"):
        if p.name in NOISE_FILENAMES:
            continue
        key = p.stem
        out[key] = p
    return out


def _validate_mistake_model_doc(doc: dict, source_label: str) -> None:
    """Validate a deserialized mistake-model document. Raises ValueError on
    any shape violation. Mirrors validateMistakeModelShape in
    src/typescript/simulator_lite/src/mistake_model.ts and the JSON Schema
    at src/python/configurator/schemas/mistake_model.v1.json."""
    if doc.get("version") != "v1":
        raise ValueError(f"Mistake model {source_label}: version must be 'v1' (got {doc.get('version')!r})")
    if not isinstance(doc.get("key"), str) or not doc["key"]:
        raise ValueError(f"Mistake model {source_label}: key must be a non-empty string")
    if doc.get("mode") != "error_rates_by_class":
        raise ValueError(f"Mistake model {source_label}: mode must be 'error_rates_by_class' in v1 (got {doc.get('mode')!r})")
    er = doc.get("error_rates")
    if not isinstance(er, dict):
        raise ValueError(f"Mistake model {source_label}: error_rates must be an object")
    missing = MISTAKE_MODEL_REQUIRED_CLASS_KEYS - set(er.keys())
    extra = set(er.keys()) - MISTAKE_MODEL_REQUIRED_CLASS_KEYS
    if missing:
        raise ValueError(f"Mistake model {source_label}: error_rates is missing keys {sorted(missing)}")
    if extra:
        raise ValueError(f"Mistake model {source_label}: error_rates has unknown keys {sorted(extra)}")
    for k in MISTAKE_MODEL_REQUIRED_CLASS_KEYS:
        v = er[k]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not (0 <= float(v) <= 1):
            raise ValueError(f"Mistake model {source_label}: error_rates.{k} must be a number in [0, 1] (got {v!r})")


def resolve_seat_mistake_model(mistake_model_key: str) -> dict:
    """Resolve a mistake-model key (CLI --seat-mistake-model SEAT=KEY) to a
    manifest-ready payload for a single co_seat profile. Returns a dict with:
        {
          "mistake_model_key": str,        # the key as supplied by the user
          "mistake_model": dict,           # the resolved instance, embedded in manifest
          "mistake_model_meta": {key, mode, name?, source}
        }

    Looks up the key under data/rules/mistake_models/<key>.json and validates
    the loaded document against the v1 shape. Raises FileNotFoundError if the
    key has no authored file and ValueError on shape failures.
    """
    if not isinstance(mistake_model_key, str) or not mistake_model_key:
        raise ValueError(f"mistake_model_key must be a non-empty string; got {mistake_model_key!r}")
    path = _mistake_model_path(mistake_model_key)
    if not path.exists():
        authored = sorted(discover_authored_mistake_models().keys())
        raise FileNotFoundError(
            f"Unknown mistake_model key {mistake_model_key!r}. "
            f"Authored mistake models: {authored}. "
            f"Looked in {MISTAKE_MODELS_DIR}."
        )
    doc = load_jsonc(path)
    _validate_mistake_model_doc(doc, source_label=path.name)
    # Embed the validated document directly. We deep-copy so accidental
    # downstream mutation can't corrupt other manifests in the same run.
    embedded = deepcopy(doc)
    meta = {
        "key": doc["key"],
        "mode": doc["mode"],
        "source": path.name,
    }
    if doc.get("name"):
        meta["name"] = doc["name"]
    if doc.get("description"):
        meta["description"] = doc["description"]
    return {
        "mistake_model_key": mistake_model_key,
        "mistake_model": embedded,
        "mistake_model_meta": meta,
    }


# --------------------------------------------------------------------------------------
# Betting compilation
# --------------------------------------------------------------------------------------
def _normalize_count_threshold(value) -> int:
    if isinstance(value, str):
        token = value.lower()
        if token == "infinity":
            return COUNT_POLICY_MAX
        if token == "-infinity":
            return COUNT_POLICY_MIN
    return int(value)


def _resolve_rc_from_key_threshold(key_val: int, offset) -> int:
    if isinstance(offset, str):
        token = offset.lower()
        if token == "infinity":
            return COUNT_POLICY_MAX
        if token == "-infinity":
            return COUNT_POLICY_MIN
    return key_val + int(offset)


def _compile_threshold_ranges(cuts, below_override=None):
    """
    Compile tier cuts (list of (threshold, units)) into contiguous integer range keys.

    `below_override`: if provided, use this value for the "below first cut" bucket
    instead of repeating the first explicit tier's units. This is how `{"else": ...}`
    tiers are honored when combined with explicit TC/RC cuts.
    """
    if not cuts:
        return {}

    normalized = {}
    for cut, units in cuts:
        normalized[int(cut)] = int(units)

    ordered_cuts = sorted(normalized.items(), key=lambda item: item[0])
    out = {}
    first_cut, first_units = ordered_cuts[0]
    if first_cut > COUNT_POLICY_MIN:
        fill_units = int(below_override) if below_override is not None else first_units
        out[f"{COUNT_POLICY_MIN}..{first_cut - 1}"] = fill_units

    for idx, (cut, units) in enumerate(ordered_cuts):
        lo = max(COUNT_POLICY_MIN, cut)
        if idx + 1 < len(ordered_cuts):
            hi = min(COUNT_POLICY_MAX, ordered_cuts[idx + 1][0] - 1)
        else:
            hi = COUNT_POLICY_MAX
        if lo > hi:
            continue
        out[f"{lo}..{hi}"] = units

    return out


def build_count_spread_policy_doc(counting_doc: dict, decks: int, spread_doc: dict, table_limits: dict) -> dict:
    policy = {
        "version": "v1",
        "mode": "bucket_spread",
        "key": spread_doc.get("key", "count_spread"),
        "name": spread_doc.get("name", "Count-based spread"),
        "tiers": spread_doc.get("tiers", []),
        "counting_system": counting_doc.get("key", "unknown"),
        "decks": decks,
        "table_limits": dict(table_limits),
    }
    if "depth_adjustment" in spread_doc:
        policy["depth_adjustment"] = spread_doc["depth_adjustment"]
    return policy


def evaluate_count_based_bet_policy(bet_policy: dict, bucket_value: int) -> int:
    for range_key, units in bet_policy.items():
        lo_str, hi_str = range_key.split("..")
        lo = int(lo_str)
        hi = int(hi_str)
        if lo <= bucket_value <= hi:
            return int(units)
    raise ValueError(f"Count-based bet policy unmatched for bucket {bucket_value}")


def evaluate_bucket_spread_bvm(bvm: dict, bucket_value: int) -> int:
    bucket_spread = (bvm or {}).get("bucket_spread") or {}
    buckets = bucket_spread.get("buckets", [])
    finite_mins = []
    finite_maxs = []

    for bucket in buckets:
        lo = bucket.get("min")
        hi = bucket.get("max")
        if lo is not None:
            finite_mins.append(lo)
        if hi is not None:
            finite_maxs.append(hi)
        if (lo is None or bucket_value >= lo) and (hi is None or bucket_value <= hi):
            return int(bucket["units"])

    out_of_range = bucket_spread.get("out_of_range", {})
    if finite_mins and bucket_value < min(finite_mins) and out_of_range.get("below") is not None:
        return int(out_of_range["below"])
    if finite_maxs and bucket_value > max(finite_maxs) and out_of_range.get("above") is not None:
        return int(out_of_range["above"])
    raise ValueError(f"BVM bucket spread unmatched for bucket {bucket_value}")


def validate_count_spread_policy_alignment(counting_doc: dict, spread_doc: dict, bet_policy: dict, bvm: dict) -> None:
    if spread_doc.get("depth_adjustment"):
        return
    # Multi-axis spreads (depth-gated or all_of-using) skip alignment:
    # the legacy 1D bet_policy projection is empty for them by design,
    # and the BVM handles them via predicate_buckets at runtime.
    if _spread_has_multi_axis_tier(spread_doc.get("tiers", [])):
        return
    if (bvm or {}).get("kind") != "bucket_spread":
        raise ValueError("Count-tiered spread did not transpile to a bucket_spread BVM")

    sample_values = []
    bucketing_range = (counting_doc.get("bucketing") or {}).get("range") or {}
    if bucketing_range.get("min") is not None:
        sample_values.append(int(bucketing_range["min"]))
    if bucketing_range.get("max") is not None:
        sample_values.append(int(bucketing_range["max"]))

    for range_key in bet_policy.keys():
        lo_str, hi_str = range_key.split("..")
        sample_values.extend([int(lo_str), int(hi_str)])

    bucket_spread = (bvm.get("bucket_spread") or {})
    for bucket in bucket_spread.get("buckets", []):
        if bucket.get("min") is not None:
            sample_values.append(math.floor(bucket["min"]))
        if bucket.get("max") is not None:
            sample_values.append(math.ceil(bucket["max"]))

    sample_min = max(COUNT_POLICY_MIN, min(sample_values, default=-20) - 2)
    sample_max = min(COUNT_POLICY_MAX, max(sample_values, default=20) + 2)

    mismatches = []
    for bucket_value in range(sample_min, sample_max + 1):
        range_units = evaluate_count_based_bet_policy(bet_policy, bucket_value)
        bvm_units = evaluate_bucket_spread_bvm(bvm, bucket_value)
        if range_units != bvm_units:
            mismatches.append((bucket_value, range_units, bvm_units))
            if len(mismatches) >= 5:
                break

    if mismatches:
        details = ", ".join(f"{bucket}: range={range_units}, bvm={bvm_units}" for bucket, range_units, bvm_units in mismatches)
        raise ValueError(f"Count spread/BVM mismatch for '{spread_doc.get('key', 'unknown_spread')}': {details}")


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


def _spread_has_multi_axis_tier(tiers: list) -> bool:
    """True if any tier uses an `all_of` predicate, a depth-only
    predicate (cards_dealt_*, decks_dealt_*), or a checkpoint
    predicate (checkpoint_rc_*). These can't be flattened into a 1D
    range string; we let the BVM evaluator handle them at runtime
    instead.
    """
    for t in tiers:
        cond = t.get("if") or {}
        if "all_of" in cond:
            return True
        if any(k in cond for k in _DEPTH_PREDICATE_KEYS):
            return True
        if any(k in cond for k in _CHECKPOINT_PREDICATE_KEYS):
            return True
    return False


def build_bet_policy_from_spread(counting_doc: dict, decks: int, spread_doc: dict) -> dict:
    """
    Compile 'tiers' into contiguous RC/TC numeric ranges → units.

    Supported tier predicates:
      Lower-bound (count >= threshold):
        - {"tc": N}            count is TC, match when TC >= N
        - {"rc": N}            count is RC, match when RC >= N
        - {"rc_from_key": K}   count is RC, match when RC >= key_count_for_decks + K
      Upper-bound (count <= threshold):
        - {"tc_le": N}              match when TC <= N
        - {"rc_le": N}              match when RC <= N
        - {"rc_from_key_le": K}     match when RC <= key + K
      Else:
        - {"else": true}       baseline tier; matches when no other tier does

    Semantics: tiers are evaluated in order. The LAST tier whose predicate matches a
    given count wins. This subsumes the historical "ascending TC ramp" idiom (later
    tiers naturally have higher thresholds and override earlier ones when both match)
    and lets users author descending ramps and bands.

    The compiled output is a dict mapping "lo..hi" range strings to units, exactly
    as before. Range keys are emitted by axis: TC tiers compile to TC ranges, RC
    tiers (including rc_from_key) to RC ranges. Mixing TC and RC tiers in one
    spread is allowed but produces two non-overlapping range sets in the output.
    """
    tiers = spread_doc.get("tiers", [])
    if not tiers:
        return {"-999..999": 1}

    # Multi-axis tiers (all_of, or single-key depth predicates) can't be
    # represented as a 1D range string keyed on one count axis. Spreads
    # using them are evaluated entirely by the BVM at runtime; we emit
    # an empty bet_policy here and the alignment validator skips them
    # (see validate_count_spread_policy_alignment). The simulator's
    # bucket_spread evaluator gets full BVMContext anyway, so depth-
    # gated and multi-axis tiers work end-to-end without help from the
    # legacy 1D bet_policy projection.
    if _spread_has_multi_axis_tier(tiers):
        return {}

    key_by_decks = counting_doc.get("key_count_by_decks") or {}
    key_val = int(key_by_decks.get(str(decks), 0))

    # Normalize each tier to (axis, lo, hi, units, is_else). axis ∈ {"tc","rc",None}
    # (None for the else-baseline tier). lo/hi are inclusive bounds.
    tc_intervals = []   # list of (lo, hi, units) in author order
    rc_intervals = []
    else_units = None
    for t in tiers:
        if t.get("else"):
            else_units = int(t.get("units", 1))
            continue
        cond = t.get("if", {})
        units = int(t.get("units", 1))
        if "tc" in cond:
            v = _normalize_count_threshold(cond["tc"])
            tc_intervals.append((v, COUNT_POLICY_MAX, units))
        elif "tc_le" in cond:
            v = _normalize_count_threshold(cond["tc_le"])
            tc_intervals.append((COUNT_POLICY_MIN, v, units))
        elif "rc" in cond:
            v = _normalize_count_threshold(cond["rc"])
            rc_intervals.append((v, COUNT_POLICY_MAX, units))
        elif "rc_le" in cond:
            v = _normalize_count_threshold(cond["rc_le"])
            rc_intervals.append((COUNT_POLICY_MIN, v, units))
        elif "rc_from_key" in cond:
            v = _resolve_rc_from_key_threshold(key_val, cond["rc_from_key"])
            rc_intervals.append((v, COUNT_POLICY_MAX, units))
        elif "rc_from_key_le" in cond:
            v = _resolve_rc_from_key_threshold(key_val, cond["rc_from_key_le"])
            rc_intervals.append((COUNT_POLICY_MIN, v, units))

    bet_policy = {}
    if tc_intervals:
        bet_policy.update(_compile_intervals_last_wins(tc_intervals, else_units=else_units))
    if rc_intervals:
        bet_policy.update(_compile_intervals_last_wins(rc_intervals, else_units=else_units))
    return bet_policy


def _compile_intervals_last_wins(intervals, else_units=None):
    """
    Compile a list of (lo, hi, units) intervals (inclusive bounds, in author order)
    into contiguous integer range keys, applying last-match-wins semantics.

    Algorithm: sweep across the integer line from COUNT_POLICY_MIN to COUNT_POLICY_MAX,
    asking at each point "what's the LAST interval that contains this point?" Then
    coalesce adjacent points with the same answer.

    `else_units`: units for points covered by NO interval. Defaults to the units of
    the first interval (preserves legacy behavior for ascending-ramp authoring).
    """
    if not intervals:
        return {}

    if else_units is None:
        # Legacy default: below-the-lowest-tier inherits the FIRST interval's units.
        # Applies to ascending ramps written as a sequence of {tc:N} tiers.
        else_units = intervals[0][2]

    # Find all "break points" — places where the active interval might change.
    # These are the lo and hi+1 of every interval, plus the global min/max.
    breaks = {COUNT_POLICY_MIN, COUNT_POLICY_MAX + 1}
    for lo, hi, _ in intervals:
        breaks.add(lo)
        breaks.add(hi + 1)
    sorted_breaks = sorted(b for b in breaks if COUNT_POLICY_MIN <= b <= COUNT_POLICY_MAX + 1)

    # For each contiguous segment [breaks[i], breaks[i+1]-1], find which interval
    # is the last one that contains it.
    out = {}
    for i in range(len(sorted_breaks) - 1):
        lo = sorted_breaks[i]
        hi = sorted_breaks[i + 1] - 1
        if lo > hi:
            continue
        # Check intervals in REVERSE order so we get the last match.
        units = else_units
        for ilo, ihi, iu in reversed(intervals):
            if ilo <= lo and hi <= ihi:
                units = iu
                break
        # Coalesce with the previous range key if same units.
        key_lo = lo
        key_hi = hi
        # Try to merge with the immediately-preceding key in `out`.
        if out:
            last_key = next(reversed(out))
            last_units = out[last_key]
            llo_str, lhi_str = last_key.split("..")
            llo, lhi = int(llo_str), int(lhi_str)
            if last_units == units and lhi + 1 == key_lo:
                del out[last_key]
                key_lo = llo
        out[f"{key_lo}..{key_hi}"] = units
    return out


# --------------------------------------------------------------------------------------
# Insurance + environment
# --------------------------------------------------------------------------------------
def build_insurance_policy_from_counting(counting_doc: dict):
    """
    counting_doc["insurance"] = { "rule": "tc>="|"rc>="|"always|"never", "threshold": int|null }
    """
    ins = counting_doc.get("insurance", {}) or {}
    rule = (ins.get("rule") or "never").lower()
    thr = ins.get("threshold")
    pol = {}
    if rule == "tc>=" and thr is not None:
        pol[f"dealer_upcard:A:TC>={int(thr)}"] = "take"
    elif rule == "rc>=" and thr is not None:
        pol[f"dealer_upcard:A:RC>={int(thr)}"] = "take"
    elif rule == "always":
        pol["dealer_upcard:A:ALWAYS"] = "take"
    else:
        pol["dealer_upcard:A:NEVER"] = "take"
    return pol


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------
def _get_play_policy_author_validator():
    """Lazily load + cache the JSON Schema validator for primary play
    policies (data/rules/policy/*.play_policy.v1.json). Imports jsonschema
    only when first called so configurator startup stays fast for callers
    that never hit policy loading."""
    global _PLAY_POLICY_AUTHOR_VALIDATOR
    if _PLAY_POLICY_AUTHOR_VALIDATOR is not None:
        return _PLAY_POLICY_AUTHOR_VALIDATOR
    import jsonschema  # local import — keeps top-level import surface small
    schema = json.loads(PLAY_POLICY_AUTHOR_SCHEMA_PATH.read_text(encoding="utf-8"))
    _PLAY_POLICY_AUTHOR_VALIDATOR = jsonschema.Draft202012Validator(schema)
    return _PLAY_POLICY_AUTHOR_VALIDATOR


def _get_play_policy_seat_style_validator():
    """Lazily load + cache the JSON Schema validator for seat-style play
    policies (data/rules/policy/seat_styles/*.play_policy.v1.json)."""
    global _PLAY_POLICY_SEAT_STYLE_VALIDATOR
    if _PLAY_POLICY_SEAT_STYLE_VALIDATOR is not None:
        return _PLAY_POLICY_SEAT_STYLE_VALIDATOR
    import jsonschema
    schema = json.loads(PLAY_POLICY_SEAT_STYLE_SCHEMA_PATH.read_text(encoding="utf-8"))
    _PLAY_POLICY_SEAT_STYLE_VALIDATOR = jsonschema.Draft202012Validator(schema)
    return _PLAY_POLICY_SEAT_STYLE_VALIDATOR


def _format_schema_errors(validator, doc: dict, fname: str, max_errors: int = 10) -> list[str]:
    """Run a Draft 2020-12 validator against `doc` and return human-readable
    error strings (path + message). Empty list = clean. Truncated to
    `max_errors` so output stays bounded for documents with many issues.
    Replaces the per-rule string-building of the legacy
    validate_author_play_doc; the schema is the source of truth now."""
    errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    out = []
    for err in errors[:max_errors]:
        path = "/".join(str(p) for p in err.absolute_path) or "<root>"
        out.append(f"{fname}@{path}: {err.message}")
    if len(errors) > max_errors:
        out.append(f"{fname}: ...{len(errors) - max_errors} more error(s) suppressed")
    return out


def validate_author_play_doc(doc: dict, fname: str):
    """Validate a primary play-policy document against
    src/python/configurator/schemas/play_policy_author.v1.json.

    Returns a list of human-readable problem strings (empty = clean).
    Same signature as the legacy hand-rolled validator so existing
    callers (the manifest-build path, ci_validate_all, and downstream
    tests) need no changes.

    The schema is now the source of truth for what a primary policy
    file may contain. Authoring drift fails here, at config time,
    rather than at simulator runtime."""
    if not isinstance(doc, dict):
        return ["root is not an object"]
    return _format_schema_errors(_get_play_policy_author_validator(), doc, fname)


def validate_seat_style_play_doc(doc: dict, fname: str):
    """Validate a seat-style play-policy document against
    src/python/configurator/schemas/play_policy_seat_style.v1.json.

    The seat-style schema is a strict superset of the primary author
    schema with additional metadata fields (name, description,
    count_blind, source) and a wider rules_code regex (^[A-Z0-9_]+$
    instead of ^[A-Z0-9]+$) to allow underscore-separated identifiers
    like SEAT_STYLE_DEALER_MIMIC_H17. count_blind: true is required —
    Phase 2 only assigns count-blind play policies to non-primary
    co-seats."""
    if not isinstance(doc, dict):
        return ["root is not an object"]
    return _format_schema_errors(_get_play_policy_seat_style_validator(), doc, fname)


def _get_errors_validator():
    """Lazily load + cache the JSON Schema validator for basic-strategy error
    packs (data/rules/errors/*.v1.json), schemas/errors.v1.json."""
    global _ERRORS_VALIDATOR
    if _ERRORS_VALIDATOR is not None:
        return _ERRORS_VALIDATOR
    import jsonschema
    schema = json.loads(ERRORS_SCHEMA_PATH.read_text(encoding="utf-8"))
    _ERRORS_VALIDATOR = jsonschema.Draft202012Validator(schema)
    return _ERRORS_VALIDATOR


def validate_error_pack(doc: dict, fname: str):
    """Validate a basic-strategy ERROR pack against
    src/python/configurator/schemas/errors.v1.json.

    Returns a list of human-readable problem strings (empty = clean).
    Unlike deviation packs (trusted at load), error packs are a new path and
    are schema-validated at config time so an authoring mistake fails here, not
    at simulator runtime. Also checks the cross-field invariant the schema
    cannot express: every rule's `do` must resolve to the pack's wrong_action
    (DH/DS resolve to D)."""
    if not isinstance(doc, dict):
        return ["root is not an object"]
    problems = _format_schema_errors(_get_errors_validator(), doc, fname)
    # Cross-field: each rule's forced action must be the declared wrong_action.
    # DH (double-else-hit) and DS (double-else-stand) are a double at heart, so
    # they satisfy wrong_action 'D'. This keeps wrong_action an honest summary
    # of the pack for the report/validation, not a field that can drift.
    wa = doc.get("wrong_action")
    if wa:
        _resolves = {"DH": "D", "DS": "D"}
        for i, rule in enumerate(doc.get("rules") or []):
            do = rule.get("do") if isinstance(rule, dict) else None
            if do is None:
                continue
            if _resolves.get(do, do) != wa:
                problems.append(
                    f"{fname}@rules/{i}/do: forced action '{do}' does not resolve "
                    f"to the pack's wrong_action '{wa}'"
                )
    return problems


def expand_error_pack_scope(doc: dict) -> dict:
    """Return a copy of an error pack with its pack-level `card_count` lowered
    into each rule's `when.hand_card_count*`, which is the filter the SIMULATOR
    actually consults. Without this, pack-level `card_count` is inert at runtime
    (the engine reads only `when.hand_card_count`/`_ge`/`_le`), so e.g. a
    `card_count: "3+"` pack would silently fire on two-card hands too and
    misprice the error.

    Mapping: "2" -> hand_card_count: 2; "3+" -> hand_card_count_ge: 3;
    "any"/absent -> no change. A rule that already states ANY explicit
    `hand_card_count*` wins (rule-level beats pack-level, per SPEC section 5),
    so this never overrides a deliberate per-rule count. `pair_scope` and
    `hand_origin` need no lowering: the engine already honors them at both pack
    and rule level (compileDeviationRule / checkDeviationsRaw)."""
    cc = doc.get("card_count")
    cc = str(cc) if cc is not None else None
    if cc in (None, "any"):
        return doc
    import copy
    out = copy.deepcopy(doc)
    for rule in out.get("rules") or []:
        if not isinstance(rule, dict):
            continue
        when = rule.setdefault("when", {})
        if not isinstance(when, dict):
            continue
        # Respect an explicit rule-level count of any kind.
        if ("hand_card_count" in when or "hand_card_count_ge" in when
                or "hand_card_count_le" in when):
            continue
        if cc == "2":
            when["hand_card_count"] = 2
        elif cc == "3+":
            when["hand_card_count_ge"] = 3
    return out


def validate_manifest(doc: dict):
    problems = []
    req_top = [
        "manifest_version", "generated_at", "environment", "counting",
        "betting", "payouts", "policies", "bucketing"
    ]
    for k in req_top:
        if k not in doc:
            problems.append(f'missing top-level "{k}"')

    # Validate environment.ruleset.penetration_pct
    env = doc.get("environment", {})
    ruleset = env.get("ruleset", {})
    if "penetration_pct" in ruleset:
        penetration = ruleset["penetration_pct"]
        if not isinstance(penetration, (int, float)):
            problems.append("environment.ruleset.penetration_pct must be a number")
        elif penetration <= 0:
            problems.append("environment.ruleset.penetration_pct must be > 0")
        elif penetration > 1:
            problems.append("environment.ruleset.penetration_pct must be ≤ 1")

    # v2: shadow_players_to_right must not appear (removed in favor of environment.table)
    if "shadow_players_to_right" in ruleset:
        problems.append("environment.ruleset.shadow_players_to_right is removed in v2; "
                        "use environment.table with total_players/player_seat instead")

    # v2: validate environment.table cross-field invariants. Pure JSON Schema can express
    # the field shapes (see manifest.v2.json) but not these consistency rules.
    table = env.get("table")
    if not isinstance(table, dict):
        problems.append("environment.table is required (v2)")
    else:
        total_players = table.get("total_players")
        player_seat = table.get("player_seat")
        seat_profiles = table.get("seat_profiles")
        if not isinstance(total_players, int) or not (1 <= total_players <= 7):
            problems.append("environment.table.total_players must be int in 1..7")
        if not isinstance(player_seat, int) or not (1 <= player_seat <= 7):
            problems.append("environment.table.player_seat must be int in 1..7")
        if isinstance(total_players, int) and isinstance(player_seat, int) \
                and 1 <= total_players <= 7 and not (1 <= player_seat <= total_players):
            problems.append(f"environment.table.player_seat ({player_seat}) must be <= total_players ({total_players})")
        if not isinstance(seat_profiles, list):
            problems.append("environment.table.seat_profiles must be a list")
        elif isinstance(total_players, int) and 1 <= total_players <= 7:
            if len(seat_profiles) != total_players:
                problems.append(f"environment.table.seat_profiles length ({len(seat_profiles)}) "
                                f"must equal total_players ({total_players})")
            seats_seen = []
            primary_count = 0
            primary_seat_in_profiles = None
            for i, p in enumerate(seat_profiles):
                if not isinstance(p, dict):
                    problems.append(f"environment.table.seat_profiles[{i}] must be an object")
                    continue
                seat_num = p.get("seat")
                role = p.get("role")
                if not isinstance(seat_num, int):
                    problems.append(f"environment.table.seat_profiles[{i}].seat must be an int")
                else:
                    seats_seen.append(seat_num)
                if role not in ("primary", "co_seat"):
                    problems.append(f"environment.table.seat_profiles[{i}].role must be 'primary' or 'co_seat'")
                if role == "primary":
                    primary_count += 1
                    primary_seat_in_profiles = seat_num
            if seats_seen and len(seats_seen) == total_players:
                expected = set(range(1, total_players + 1))
                actual = set(seats_seen)
                if expected != actual:
                    problems.append(f"environment.table.seat_profiles must cover seats 1..{total_players} exactly once "
                                    f"(missing: {sorted(expected - actual)}, extras: {sorted(actual - expected)})")
                if len(actual) != len(seats_seen):
                    problems.append("environment.table.seat_profiles must list each seat exactly once")
            if primary_count != 1:
                problems.append(f"environment.table.seat_profiles must contain exactly one role=primary "
                                f"(found {primary_count})")
            elif isinstance(player_seat, int) and primary_seat_in_profiles is not None \
                    and primary_seat_in_profiles != player_seat:
                problems.append(f"environment.table primary seat ({primary_seat_in_profiles}) "
                                f"must equal player_seat ({player_seat})")

    pol = doc.get("policies", {})
    if "play_policy" not in pol:
        problems.append("policies.play_policy missing")
    entry_policy = pol.get("entry_policy")
    if entry_policy:
        for field in ["enter", "exit", "when_out", "recheck_each_round"]:
            if field not in entry_policy:
                problems.append(f"policies.entry_policy missing '{field}'")
        if "recheck_each_round" in entry_policy and entry_policy.get("recheck_each_round") is not True:
            problems.append("policies.entry_policy.recheck_each_round must be true")
        when_out = entry_policy.get("when_out")
        if when_out == "sit_out":
            shadow = entry_policy.get("shadow")
            if not shadow:
                problems.append("policies.entry_policy.shadow missing for sit_out")
            else:
                player_count = shadow.get("player_count")
                strategy = shadow.get("strategy")
                if not isinstance(player_count, int) or not (1 <= player_count <= 5):
                    problems.append("policies.entry_policy.shadow.player_count must be int in range 1-5")
                if strategy != "basic_strategy":
                    problems.append("policies.entry_policy.shadow.strategy must be basic_strategy")
    buck_top = doc.get("bucketing")
    buck_cnt = (doc.get("counting") or {}).get("bucketing")
    if not buck_top:
        problems.append("top-level bucketing missing")
    if not buck_cnt:
        problems.append("counting.bucketing missing")
    return problems


def _compat_disk_report():
    """
    Return dict with lists of missing keys referenced in compat but not present on disk.
    """
    missing = {"spreads": [], "strategies": [], "deviations": [], "entry_policies": []}
    try:
        compat = load_compat()
    except Exception as e:
        return {"error": f"{e}", **missing}

    # load on-disk keys
    spreads = set(load_spreads().keys()) if SPREADS_DIR.exists() else set()
    strats = set(load_policies().keys()) if POLICY_DIR.exists() else set()
    devs = set(load_deviations().keys()) if DEVIATIONS_DIR.exists() else set()
    entry = set(load_entry_policies().keys()) if ENTRY_DIR.exists() else set()

    allowed = compat.get("allowed") or {}
    # Collect all referenced keys across systems
    ref_spreads, ref_strats, ref_devs, ref_entry = set(), set(), set(), set()
    for _sys, blk in allowed.items():
        ref_spreads.update(blk.get("count_tiered_spreads") or [])
        ref_strats.update(blk.get("strategies") or [])
        # deviations can be array or dict; normalize
        dev_blk = blk.get("deviations") or []
        if isinstance(dev_blk, dict):
            for lst in dev_blk.values():
                if isinstance(lst, list):
                    ref_devs.update(lst)
        elif isinstance(dev_blk, list):
            ref_devs.update(dev_blk)
        ref_entry.update(blk.get("entry_policies") or [])

    missing["spreads"] = sorted(list(ref_spreads - spreads))
    missing["strategies"] = sorted(list(ref_strats - strats))
    missing["deviations"] = sorted(list(ref_devs - devs))
    missing["entry_policies"] = sorted(list(ref_entry - entry))
    return missing


def ci_validate_all() -> int:
    """
    CI-friendly: validate all authoring play policies and cross-check compat vs disk.
    Prints a summary and returns exit code (0 = ok/warnings only, 1 = failures).
    """
    print("=== Blackjack Manifest Configurator (Authoring-Only, JSONC) ===")

    found = discover_authoring_play_policies()
    if not found:
        print("[WARN] No *.play_policy.v1.json files found.")
    failures = 0
    oks = 0

    for code, path in sorted(found.items()):
        try:
            doc = load_jsonc(path)
        except Exception as e:
            print(f"[FAIL] {path.name}: JSONC error: {e}")
            failures += 1
            continue
        probs = validate_author_play_doc(doc, path.name)
        if probs:
            print(f"[FAIL] {path.name}:")
            for p in probs:
                print("  -", p)
            failures += 1
        else:
            print(f"[OK]   {path.name}")
            oks += 1

    # compat vs disk cross-check (warnings)
    compat_report = _compat_disk_report()
    if "error" in compat_report and compat_report["error"]:
        print(f"[WARN] Could not load compat map: {compat_report['error']}")
    else:
        if compat_report["spreads"]:
            print("[WARN] Spreads referenced in compat but missing on disk:",
                  ", ".join(compat_report["spreads"]))
        if compat_report["strategies"]:
            print("[WARN] Strategies referenced in compat but missing on disk:",
                  ", ".join(compat_report["strategies"]))
        if compat_report["deviations"]:
            print("[WARN] Deviations referenced in compat but missing on disk:",
                  ", ".join(compat_report["deviations"]))
        if compat_report["entry_policies"]:
            print(
                "[WARN] Entry policies referenced in compat but missing on disk:",
                ", ".join(compat_report["entry_policies"])
            )

    # print summary block
    print("\n=== CI VALIDATION SUMMARY ===")
    print(f"Play policies: {oks} OK, {failures} FAIL")
    if not ("error" in compat_report and compat_report["error"]):
        any_warn = any(compat_report[k] for k in ("spreads", "strategies", "deviations", "entry_policies"))
        print("Compat cross-check:", "WARNINGS" if any_warn else "OK")
    else:
        print("Compat cross-check: SKIPPED (no compat map)")

    # non-zero only on hard validation failures
    return 1 if failures else 0


# --------------------------------------------------------------------------------------
# PreSim: Card Tag Array Preprocessing
# --------------------------------------------------------------------------------------
def build_card_tag_array(counting_doc):
    """
    Pre-compute card counting tags for all 52 cards.
    Returns a flat array indexed by (rank_idx * 4 + suit_idx).

    Handles suit-aware systems like Red Seven (red 7s vs black 7s).
    For normal systems, suit doesn't matter (all 4 suits have same tag).

    Performance optimization: Eliminates object property lookups for counting.
    Called 2-4 billion times per billion rounds - highest ROI optimization.
    """
    ranks = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']
    suits = ['S', 'H', 'D', 'C']  # Spades, Hearts, Diamonds, Clubs
    card_values = counting_doc.get('card_values', {})

    # Check if this is Red Seven (has '7_red' defined)
    is_red_seven = '7_red' in card_values

    # Flat array: 52 entries (13 ranks × 4 suits)
    # Index = rank_idx * 4 + suit_idx
    # suit_idx: 0=Spades, 1=Hearts, 2=Diamonds, 3=Clubs
    tags = []

    for rank in ranks:
        for suit in suits:
            # Normalize face cards to 'T' for lookup
            tag_key = 'T' if rank in ('J', 'Q', 'K') else rank

            # Special handling for Red Seven
            if rank == '7' and is_red_seven:
                is_red = suit in ('H', 'D')  # Hearts and Diamonds are red
                tag = card_values.get('7_red' if is_red else '7', 0)
            else:
                tag = card_values.get(tag_key, 0)

            tags.append(tag)

    return tags


# --------------------------------------------------------------------------------------
# PreSim: Hand Value Table Preprocessing
# --------------------------------------------------------------------------------------
def build_hand_value_table():
    """
    Pre-compute all two-card hand values for fast array lookup.
    Returns a flat array indexed by (r1_idx * 13 + r2_idx).

    Performance optimization: Eliminates parseInt() and ace adjustment for ~90% of hands.
    Uses array indexing instead of object lookups for maximum speed.
    Inspired by Wattenberger's PreSim concept (Modern Blackjack).
    """
    ranks = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']
    # Flat array: 169 entries (13 ranks × 13 ranks)
    # Index = r1_idx * 13 + r2_idx
    # Each entry: [total, soft (1=true, 0=false)]
    table = []

    for r1 in ranks:
        for r2 in ranks:
            # Calculate hand value using same logic as simulator
            cards = [r1, r2]
            total = 0
            aces = 0

            for rank in cards:
                if rank == 'A':
                    total += 11
                    aces += 1
                elif rank in ('T', 'J', 'Q', 'K'):
                    total += 10
                else:
                    total += int(rank)

            # Adjust for aces
            while total > 21 and aces > 0:
                total -= 10
                aces -= 1

            # Store as [total, soft] for compact representation
            table.append([total, 1 if aces > 0 else 0])

    return table


def transpile_tc_formula_to_js(tc_formula: dict) -> dict:
    """
    Transpile a TC formula expression to executable JavaScript code.

    Input: tc_formula dict with "type": "expression" and "expression": "..."
    Output: Same dict with added "javascript" field containing executable JS code

    The transpilation is straightforward since our expression syntax uses the same
    operators as JavaScript. We just need to wrap variable access in vars.{name}.
    """
    if tc_formula.get("type") != "expression":
        return tc_formula

    expression = tc_formula.get("expression", "")
    if not expression:
        return tc_formula

    # Known variable names that should be prefixed with "vars."
    variables = [
        "running_count", "decks_played", "decks_remaining", "total_decks",
        "cards_dealt", "high_cards", "low_cards", "aces",
        "checkpoint_rc_78", "checkpoint_rc_104", "checkpoint_rc_156", "checkpoint_rc_208"
    ]

    # Sort by length descending to avoid replacing substrings
    # (e.g., "decks_played" before "decks")
    variables.sort(key=len, reverse=True)

    # Transpile: replace each variable with vars.variable
    js_expression = expression
    for var in variables:
        # Use word boundaries to avoid replacing parts of other identifiers
        import re
        pattern = r'\b' + re.escape(var) + r'\b'
        replacement = f'vars.{var}'
        js_expression = re.sub(pattern, replacement, js_expression)

    # Create the result with original expression preserved
    result = tc_formula.copy()
    result["javascript"] = f"return {js_expression};"

    return result


def compute_counting_performance_flags(counting_doc: dict) -> dict:
    """
    Compute performance flags for simulator optimization.

    Returns dict with:
        - uses_custom_tc_formula (bool): True if custom TC formula is used
        - has_card_trackers (bool): True if card trackers are defined

    These flags allow the simulator to skip custom logic for standard systems.
    """
    flags = {
        "uses_custom_tc_formula": False,
        "has_card_trackers": False
    }

    # Check if custom TC formula is used
    if "tc_formula" in counting_doc:
        tc = counting_doc["tc_formula"]
        formula_type = tc.get("type")

        if formula_type == "expression":
            # Custom expression always requires custom TC computation
            flags["uses_custom_tc_formula"] = True
        elif formula_type == "predefined":
            # Predefined formula that ISN'T "standard" requires custom computation
            predefined_type = tc.get("predefined", "standard")
            if predefined_type != "standard":
                flags["uses_custom_tc_formula"] = True

    # Check if card trackers are defined
    if "card_trackers" in counting_doc and counting_doc["card_trackers"]:
        flags["has_card_trackers"] = True

    return flags


# --------------------------------------------------------------------------------------
# Manifest builder  (TOP-LEVEL 'bucketing' restored)
# --------------------------------------------------------------------------------------
def build_manifest(opts, counting_doc, selection, play_policy_map, provenance: dict, deviations_key, manifest_kind=None):
    # Counting core
    bucketing = counting_doc.get("bucketing") or {"name": "RC", "range": {"min": -40, "max": 40}}

    card_values = counting_doc.get("card_values")
    if not isinstance(card_values, dict):
        raise ValueError("Counting doc missing card_values.")

    # Get the starting count from the deck-specific configuration
    def get_starting_count(counting_doc: dict, decks: int) -> int:
        """Get the Initial Running Count (IRC) for a counting system based on deck count."""
        starting_count_by_decks = counting_doc.get("starting_count_by_decks", {})
        deck_key = str(decks)

        if deck_key in starting_count_by_decks:
            return starting_count_by_decks[deck_key]

        # Fallback: if the specific deck count isn't defined, use 0 (balanced system default)
        return 0

    actual_starting_count = get_starting_count(counting_doc, opts["decks"])

    # Compute performance flags (v2 feature)
    perf_flags = compute_counting_performance_flags(counting_doc)

    tc_divisor_mode = str(opts.get("tc_divisor_mode", "half_deck") or "half_deck")
    if tc_divisor_mode not in {"full_deck", "half_deck", "quarter_deck", "continuous"}:
        raise ValueError(
            f"Invalid tc_divisor_mode '{tc_divisor_mode}'. "
            "Expected one of: full_deck, half_deck, quarter_deck, continuous"
        )
    tc_divisor_basis = str(opts.get("tc_divisor_basis", "cards_remaining") or "cards_remaining")
    if tc_divisor_basis not in {"cards_remaining", "cards_dealt"}:
        raise ValueError(
            f"Invalid tc_divisor_basis '{tc_divisor_basis}'. "
            "Expected one of: cards_remaining, cards_dealt"
        )
    tc_bucket_rounding_mode = str(opts.get("tc_bucket_rounding_mode", "away_from_zero") or "away_from_zero")
    if tc_bucket_rounding_mode not in {"away_from_zero", "nearest", "floor"}:
        raise ValueError(
            f"Invalid tc_bucket_rounding_mode '{tc_bucket_rounding_mode}'. "
            "Expected one of: away_from_zero, nearest, floor"
        )

    counting_cfg = {
        "system": counting_doc.get("name") or counting_doc.get("key"),
        "key": counting_doc.get("key"),
        "balanced": bool(counting_doc.get("balanced", False)),
        "uses_true_count": bool(counting_doc.get("uses_true_count", False)),
        "card_values": card_values,
        "key_count_by_decks": counting_doc.get("key_count_by_decks", {}),
        "starting_count": actual_starting_count,
        "bucketing": bucketing,  # keep inside counting…
        "insurance": counting_doc.get("insurance"),
        "tc_divisor_mode": tc_divisor_mode,
        "tc_divisor_basis": tc_divisor_basis,
        "tc_bucket_rounding_mode": tc_bucket_rounding_mode,
        # Performance flags (v2) - added by configurator for simulator optimization
        "uses_custom_tc_formula": perf_flags["uses_custom_tc_formula"],
        "has_card_trackers": perf_flags["has_card_trackers"],
    }
    if "validation" in counting_doc:
        counting_cfg["validation"] = deepcopy(counting_doc["validation"])

    # Add v2-specific fields if present (card_trackers, tc_formula)
    if "card_trackers" in counting_doc:
        counting_cfg["card_trackers"] = counting_doc["card_trackers"]
    if "tc_formula" in counting_doc:
        # Transpile expression to JavaScript for performance
        tc_formula = counting_doc["tc_formula"]
        if tc_formula.get("type") == "expression":
            counting_cfg["tc_formula"] = transpile_tc_formula_to_js(tc_formula)
        else:
            counting_cfg["tc_formula"] = tc_formula
    if "insurance_tc_formula" in counting_doc:
        ins_formula = counting_doc["insurance_tc_formula"]
        if ins_formula.get("type") == "expression":
            counting_cfg["insurance_tc_formula"] = transpile_tc_formula_to_js(ins_formula)
        else:
            counting_cfg["insurance_tc_formula"] = ins_formula

    # Insurance
    insurance_policy = build_insurance_policy_from_counting(counting_doc)

    # Payouts & betting envelope
    payouts = {"blackjack": float(opts.get("blackjack_pays", 1.5)),
               "normal": 1.0, "insurance": 2.0}
    betting = {
        "unit_size": float(opts["unit_size"]),
        "table_min_units": int(opts["table_min_units"]),
        "table_max_units": int(opts["table_max_units"]),
    }

    # Table rules
    ruleset = {
        "decks": int(opts["decks"]),
        "dealer_hits_soft_17": bool(opts["dealer_hits_soft_17"]),
        "double_on_any_two": bool(opts["double_on_any_two"]),
        "double_after_split": bool(opts["double_after_split"]),
        "resplit_aces": bool(opts["resplit_aces"]),
        "max_splits": int(opts["max_splits"]),
        "surrender_allowed": bool(opts["surrender_allowed"]),
        "dealer_peek_mode": opts["dealer_peek_mode"],
        "burn_cards": int(opts.get("burn_cards", 0) or 0),
        # Rare rules (only include if True for back-compat)
        **({"hit_split_aces": True} if opts.get("hit_split_aces") else {}),
        **({"double_after_split_aces": True} if opts.get("double_after_split_aces") else {}),
        **({"double_on_split_aces": True} if opts.get("double_on_split_aces") else {}),
        **({"double_on_split_tens": True} if opts.get("double_on_split_tens") else {}),
        **({"no_peek_blackjack_pays_1to1": True} if opts.get("no_peek_blackjack_pays_1to1") else {}),
    }

    if ruleset["burn_cards"] < 0:
        raise ValueError("burn_cards must be >= 0")

    # Add penetration if provided (new field, optional for back-compat)
    if "penetration_pct" in opts:
        ruleset["penetration_pct"] = float(opts["penetration_pct"])

    # Random source
    rs = dict(opts["random_source"])
    if rs["type"] == "preshuffled_binary":
        rs = {"type": "preshuffled_binary", "offset": int(rs.get("offset", 0))}
    else:
        variant = str(rs.get("shuffle_prng_variant") or "").strip()
        if variant not in SHUFFLE_PRNG_VARIANTS:
            raise ValueError(
                "PRNG manifests must set random_source.shuffle_prng_variant "
                f"to one of: {', '.join(SHUFFLE_PRNG_VARIANTS)}"
            )
        rs = {
            "type": "prng",
            "seed": int(rs.get("seed", 0)),
            "shuffle_prng_variant": variant,
        }

    # Policies
    policies = {"play_policy": play_policy_map, "insurance_policy": insurance_policy}

    selection_label = ""

    # Validation: enforce mutual exclusivity between spread, strategy, and Kelly
    has_spread = selection.get("spread") is not None
    has_strategy = selection.get("strategy") is not None
    has_kelly = selection.get("kelly") is not None

    betting_modes_selected = sum([has_spread, has_strategy, has_kelly])
    if betting_modes_selected > 1:
        modes = []
        if has_spread:
            modes.append("spread")
        if has_strategy:
            modes.append("strategy")
        if has_kelly:
            modes.append("kelly")
        raise ValueError(
            f"Cannot mix betting modes. Choose exactly one of: spread, strategy, or kelly. Found: {', '.join(modes)}"
        )

    if betting_modes_selected == 0:
        print("[INFO] No betting mode selected; using fallback flat betting.")
        # Create a fallback flat betting policy
        fallback_policy = {
            "version": "v1",
            "mode": "flat",
            "name": "Fallback Flat Betting",
            "key": "fallback_flat",
            "base_units": 1,
            "on_push": "no_change",
            "table_limits": {"min_units": betting["table_min_units"], "max_units": betting["table_max_units"]},
        }
        policies["bet_policy"] = fallback_policy
        selection_label = "fallback_flat"

        # Generate BVM for fallback policy
        try:
            bvm = transpile_betting_policy_to_bvm(fallback_policy)
            betting["policy_vm"] = bvm
            betting["policy_source"] = {"key": "fallback_flat", "path": "dynamic_fallback_policy"}
        except Exception as e:
            print(f"Warning: Failed to transpile fallback policy to BVM: {e}")

    if selection.get("spread"):
        spread_doc = selection["spread"]
        policies["bet_policy"] = build_bet_policy_from_spread(counting_doc, opts["decks"], spread_doc)
        selection_label = spread_doc.get("key") or spread_doc.get("name", "spread")

        count_policy = build_count_spread_policy_doc(
            counting_doc,
            opts["decks"],
            spread_doc,
            {"min_units": betting["table_min_units"], "max_units": betting["table_max_units"]},
        )
        # A spread may declare the TC bucket rounding mode it was calibrated
        # against. CVCX-derived ramps are binned on FLOORED true counts, so
        # building them with the configurator default (away_from_zero)
        # escalates every tier early -- a live TC of 1.6 fires the bucket-2
        # bet. That shifts money to lower true counts, costs edge, and is
        # invisible in the result: the run completes clean and simply
        # measures a different betting schedule than the one named.
        #
        # This was previously a prose-only convention in the spread file's
        # notes plus a post-hoc gate in the v9.1 analyzer, i.e. enforced
        # only AFTER a billion rounds of compute. Enforced here at build.
        required_rounding = spread_doc.get("requires_tc_bucket_rounding_mode")
        if required_rounding:
            actual_rounding = str(opts.get("tc_bucket_rounding_mode") or "away_from_zero")
            if actual_rounding != required_rounding:
                raise ValueError(
                    f"Spread '{spread_doc.get('key', selection_label)}' requires "
                    f"tc_bucket_rounding_mode='{required_rounding}' but the manifest is being "
                    f"built with '{actual_rounding}'. Rebuild with "
                    f"--tc_bucket_rounding_mode {required_rounding}."
                )

        try:
            bvm = transpile_betting_policy_to_bvm(count_policy)
            validate_count_spread_policy_alignment(counting_doc, spread_doc, policies["bet_policy"], bvm)
        except Exception as e:
            raise ValueError(f"Failed to compile count spread '{selection_label}' consistently: {e}") from e

        betting["policy_vm"] = bvm
        betting["policy_source"] = {
            "key": spread_doc.get("key", "unknown"),
            "path": str((SPREADS_DIR / f"{spread_doc.get('key', 'unknown')}.v1.json").relative_to(REPO_ROOT)),
            "spread_definition": spread_doc,
        }

    if selection.get("strategy"):
        strat_doc = selection["strategy"]
        # Emit the authored bet policy object directly into bet_policy
        # Ensure authored bet policies have table_limits field for simulator compatibility
        if "table_limits" not in strat_doc:
            strat_doc = deepcopy(strat_doc)  # Don't modify the original
            strat_doc["table_limits"] = {
                "min_units": betting["table_min_units"],
                "max_units": betting["table_max_units"]
            }
        policies["bet_policy"] = strat_doc
        selection_label = strat_doc.get("key") or strat_doc.get("name", "strategy")

        # Generate BVM for the betting policy
        try:
            bvm = transpile_betting_policy_to_bvm(
                strat_doc, {
                    "table_limits": {
                        "min_units": betting["table_min_units"],
                        "max_units": betting["table_max_units"]
                    }
                }
            )
            betting["policy_vm"] = bvm
            betting["policy_source"] = {
                "key": strat_doc.get("key", "unknown"),
                "path": str((POLICY_DIR / f"{strat_doc.get('key', 'unknown')}.v1.json").relative_to(REPO_ROOT)),
            }
        except Exception as e:
            print(f"Warning: Failed to transpile betting policy to BVM: {e}")
            # Continue without BVM for now

    if selection.get("kelly"):
        kelly_doc = selection["kelly"]
        # Ensure Kelly policy has table_limits field for simulator compatibility
        if "table_limits" not in kelly_doc:
            kelly_doc = deepcopy(kelly_doc)  # Don't modify the original
            kelly_doc["table_limits"] = {
                "min_units": betting["table_min_units"],
                "max_units": betting["table_max_units"]
            }
        policies["bet_policy"] = kelly_doc
        selection_label = kelly_doc.get("key") or kelly_doc.get("name", "kelly")

        # Generate BVM for the Kelly betting policy
        try:
            bvm = transpile_betting_policy_to_bvm(
                kelly_doc, {
                    "table_limits": {
                        "min_units": betting["table_min_units"],
                        "max_units": betting["table_max_units"]
                    }
                }
            )
            betting["policy_vm"] = bvm
            betting["policy_source"] = {
                "key": kelly_doc.get("key", "unknown"),
                "path": "dynamic_kelly_policy",  # Kelly policies are generated dynamically
            }
        except Exception as e:
            print(f"Warning: Failed to transpile Kelly policy to BVM: {e}")
            # Continue without BVM for now

    if selection.get("entry"):
        entry_doc = selection["entry"]
        policies["entry_policy"] = entry_doc
    if selection.get("deviation_stack"):
        # Multi-pack stack — passed through as-is; simulator reads policies.deviation_stack.
        policies["deviation_stack"] = canonicalize_stack_packs(selection["deviation_stack"])
    elif selection.get("deviations"):
        # Single-pack legacy field — passed through as-is; runner interprets them.
        policies["deviations"] = selection["deviations"]

    if selection.get("errors"):
        # Basic-strategy ERROR packs (errors.v1). Precedence decision C: errors
        # and deviations MUST NOT co-exist in one manifest (the ambiguity of
        # "which override wins when both match the same hand" is deferred to the
        # future counting-errors SPEC, where a mixed stack is actually designed).
        # Reject here as defense-in-depth so no caller can build an ambiguous
        # manifest, independent of the CLI-layer guard.
        if "deviations" in policies or "deviation_stack" in policies:
            raise ValueError(
                "policies.errors and policies.deviations/deviation_stack cannot "
                "co-exist (error/deviation precedence decision C). Build errors "
                "and deviations in separate manifests."
            )
        policies["errors"] = selection["errors"]

    # PreSim optimizations
    hand_value_table = build_hand_value_table()
    card_tag_array = build_card_tag_array(counting_doc)

    resolved_manifest_kind = determine_manifest_kind(opts, manifest_kind)
    meta_flags = {}
    if policies.get("entry_policy"):
        entry_key = policies.get("entry_policy", {}).get("key")
        meta_flags = {
            "wonging": True,
            "entry_policy_key": entry_key,
        }
    # Build environment.table block (v2). total_players defaults to 1 (heads-up),
    # player_seat to 1 (first base) so existing callers that don't pass these keys
    # produce a heads-up manifest without further edits.
    total_players = int(opts.get("total_players", 1) or 1)
    player_seat = int(opts.get("player_seat", 1) or 1)
    if not (1 <= total_players <= 7):
        raise ValueError(f"total_players must be in 1..7, got {total_players}")
    if not (1 <= player_seat <= total_players):
        raise ValueError(f"player_seat must satisfy 1 <= player_seat <= total_players, "
                         f"got player_seat={player_seat}, total_players={total_players}")
    seat_profiles = [
        {"seat": s, "role": "primary" if s == player_seat else "co_seat"}
        for s in range(1, total_players + 1)
    ]
    # Phase 2: per-seat play policies for non-primary co-seats. opts.seat_policies
    # is a {seat: key} mapping populated by the CLI (--seat-policy SEAT=KEY).
    # Co-seats not explicitly assigned default to "basic_strategy" (alias).
    # The primary seat must NOT have an entry; the schema enforces this and
    # we double-check here.
    seat_policies_in: dict[int, str] = dict(opts.get("seat_policies") or {})
    if seat_policies_in:
        for seat_num in seat_policies_in:
            if not (1 <= seat_num <= total_players):
                raise ValueError(
                    f"--seat-policy seat={seat_num} is out of range for "
                    f"total_players={total_players}."
                )
            if seat_num == player_seat:
                raise ValueError(
                    f"--seat-policy may not target the primary seat (player_seat={player_seat}). "
                    f"The primary uses the manifest's top-level policies.play_policy."
                )
    # Phase 3: per-seat mistake models for non-primary co-seats. opts.seat_mistakes
    # is a {seat: key} mapping populated by the CLI (--seat-mistake-model SEAT=KEY).
    # Co-seats with no explicit assignment have no mistake model attached
    # (equivalent to the expert_co_seat_v1 zero-rate baseline). The primary
    # seat must NOT have an entry — the schema rejects mistake_model_key on
    # primary, and we double-check here for early failure.
    seat_mistakes_in: dict[int, str] = dict(opts.get("seat_mistakes") or {})
    if seat_mistakes_in:
        for seat_num in seat_mistakes_in:
            if not (1 <= seat_num <= total_players):
                raise ValueError(
                    f"--seat-mistake-model seat={seat_num} is out of range for "
                    f"total_players={total_players}."
                )
            if seat_num == player_seat:
                raise ValueError(
                    f"--seat-mistake-model may not target the primary seat (player_seat={player_seat}). "
                    f"Primary mistake models are out of scope in v1; only co-seats can carry one."
                )
    if total_players > 1:
        for prof in seat_profiles:
            if prof["role"] != "co_seat":
                continue
            seat_num = prof["seat"]
            seat_style_key = seat_policies_in.get(seat_num, "basic_strategy")
            seat_payload = resolve_seat_style_policy(
                seat_style_key,
                opts,
                bucketing=bucketing,
            )
            prof["play_policy_key"] = seat_payload["play_policy_key"]
            prof["play_policy"] = seat_payload["play_policy"]
            prof["play_policy_meta"] = seat_payload["play_policy_meta"]
            # Phase 3: attach the resolved mistake model if assigned.
            mistake_key = seat_mistakes_in.get(seat_num)
            if mistake_key:
                mistake_payload = resolve_seat_mistake_model(mistake_key)
                prof["mistake_model_key"] = mistake_payload["mistake_model_key"]
                prof["mistake_model"] = mistake_payload["mistake_model"]
                prof["mistake_model_meta"] = mistake_payload["mistake_model_meta"]
    table = {
        "total_players": total_players,
        "player_seat": player_seat,
        "seat_profiles": seat_profiles,
    }

    manifest = {
        "manifest_version": "2026-04-table-geometry",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "environment": {"ruleset": ruleset, "random_source": rs, "table": table},
        "counting": counting_cfg,
        "betting": betting,
        "payouts": payouts,
        "policies": policies,
        # top-level bucketing (simulator expects it)
        "bucketing": bucketing,
        "meta": {
            "notes": rules_code_human(opts),
            "provenance": provenance,
            "manifest_kind": resolved_manifest_kind,
            **({"flags": meta_flags} if meta_flags else {}),
        },  # what we chose + file keys
        # Performance optimization: PreSim tables
        "presim": {
            "hand_value_table": hand_value_table,
            "card_tag_array": card_tag_array
        }
    }

    # Optional forced-state sampling config (opt-in)
    if opts.get("forced_state"):
        manifest["forced_state"] = opts["forced_state"]

    # Content-addressed: exclude the volatile generated_at stamp so identical
    # configurations hash identically across generations. (sim_hash itself is
    # not yet in the dict, so it is naturally excluded.)
    manifest["sim_hash"] = compute_sim_hash(manifest)

    counting_name = counting_cfg.get("key") or counting_cfg["system"]
    deviation_key = provenance.get("choice", {}).get("deviations")
    entry_policy_key = provenance.get("choice", {}).get("entry_policy")
    play_strategy_key = provenance.get("play_strategy_basis")
    error_key = provenance.get("choice", {}).get("errors")
    manifest["manifest_id"] = long_key_from_opts(
        opts, counting_name, selection_label or "no-spread-or-strategy",
        deviation_key, entry_policy_key, play_strategy_key, table=table,
        error_key=error_key,
    )
    return manifest


# --------------------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------------------
def load_cache():
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache: dict):
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def inputs_signature(*objs) -> str:
    blob = json.dumps(objs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------------------
# Interactive flow with compatibility enforcement
# --------------------------------------------------------------------------------------
def run_interactive(args):
    print("\n=== Blackjack Manifest Configurator (Authoring-Only, JSONC) ===")

    # Optional CI validate only
    if args.ci_validate:
        rc = ci_validate_all()
        sys.exit(rc)

    # Load repos (JSONC)
    discover_authoring_play_policies()  # noqa: F841
    counting_defs = load_counting_defs()
    spreads_defs = load_spreads()
    strategies_defs = load_policies()
    entry_defs = load_entry_policies()
    compat = load_compat()

    # --- Table rules ---
    decks_choices = ["1", "2", "4", "6", "8"]
    decks = int(decks_choices[pick_one("Number of decks", decks_choices, default_idx=3)])  # default 6

    dhs17 = ["S17 (stand on soft 17)", "H17 (hit soft 17)"]
    dealer_hits_soft_17 = pick_one("Dealer rule", dhs17, default_idx=0) == 1

    doa_choices = ["DOA (double on any two)", "D10 (double 10/11 only)"]
    double_on_any_two = pick_one("Double rule", doa_choices, default_idx=0) == 0

    das_choices = ["DAS (double after split allowed)", "NDAS (double after split NOT allowed)"]
    double_after_split = pick_one("Double After Split (DAS)", das_choices, default_idx=0) == 0

    rsa_choices = ["RSA (resplit aces allowed)", "NRSA (resplit aces NOT allowed)"]
    resplit_aces = pick_one("Resplit Aces (RSA)", rsa_choices, default_idx=1) == 0

    ms_choices = ["1", "2", "3", "4"]
    max_splits = int(ms_choices[pick_one("Max splits (per original hand)", ms_choices, default_idx=3)])

    ls_choices = ["NS (no surrender)", "LS (late surrender)"]
    surrender_allowed = pick_one("Surrender", ls_choices, default_idx=0) == 1

    peek_choices = ["A_only", "A_or_T", "none"]
    dealer_peek_mode = peek_choices[pick_one("Dealer peek mode", peek_choices, default_idx=1)]

    unit_size = input_float("Unit size", 1.0)
    table_min_units = input_int("Table min (units)", 1)
    table_max_units = input_int("Table max (units)", 100)

    penetration_pct = input_penetration_pct("Penetration (%)", 75.0)
    burn_cards = input_int("Burn cards per shoe", 1)

    rs_choices = ["preshuffled_binary (offset)", "prng (seed)"]
    rix = pick_one("Random source", rs_choices, default_idx=1)
    if rix == 0:
        offset = input_int("Preshuffled offset", 0)
        random_source = {"type": "preshuffled_binary", "offset": offset}
    else:
        seed = input_int("PRNG seed", 12345)
        random_source = {
            "type": "prng",
            "seed": seed,
            "shuffle_prng_variant": DEFAULT_SHUFFLE_PRNG_VARIANT,
        }

    # --- Rare rule toggles ---
    def input_bool(prompt: str, default: bool) -> bool:
        while True:
            s = input(f"{prompt} [{'Y' if default else 'N'}]: ").strip().lower()
            if not s:
                return default
            if s in ("y", "yes", "1"):
                return True
            if s in ("n", "no", "0"):
                return False
            print("Enter Y or N.")

    hit_split_aces = input_bool("Allow hitting split aces? (rare rule)", False)
    double_after_split_aces = input_bool("Allow double after split aces? (rare rule)", False)
    double_on_split_aces = input_bool("Allow double on split aces? (rare rule)", False)
    double_on_split_tens = input_bool("Allow double on split tens? (rare rule)", False)
    no_peek_blackjack_pays_1to1 = input_bool("No-peek: Blackjack pays 1:1 if dealer has BJ? (rare rule)", False)

    # --- Build opts ---
    opts = {
        "decks": decks,
        "dealer_hits_soft_17": dealer_hits_soft_17,
        "double_on_any_two": double_on_any_two,
        "double_after_split": double_after_split,
        "resplit_aces": resplit_aces,
        "max_splits": max_splits,
        "surrender_allowed": surrender_allowed,
        "dealer_peek_mode": dealer_peek_mode,
        "penetration_pct": penetration_pct,
        "burn_cards": burn_cards,
        "table_min_units": table_min_units,
        "table_max_units": table_max_units,
        "unit_size": unit_size,
        "random_source": random_source,
        # Rare rules
        "hit_split_aces": hit_split_aces,
        "double_after_split_aces": double_after_split_aces,
        "double_on_split_aces": double_on_split_aces,
        "double_on_split_tens": double_on_split_tens,
        "no_peek_blackjack_pays_1to1": no_peek_blackjack_pays_1to1,
    }

    # --- Counting selection ---
    counting_keys = sorted(counting_defs.keys())
    ck_idx = pick_one("Counting system", counting_keys, default_idx=0)
    counting_key = counting_keys[ck_idx]
    counting_doc = counting_defs[counting_key]

    # --- Compatibility ---
    allowed = (compat.get("allowed") or {}).get(counting_key)
    defaults = (compat.get("defaults") or {}).get(counting_key, {})

    if allowed is None:
        print(f"[WARN] No compat mapping for '{counting_key}'. Allowing all options.")
        allowed_spreads = sorted(spreads_defs.keys())
        allowed_strategies = sorted(strategies_defs.keys())
        allowed_betting_modes = [
            "flat", "progression", "martingale", "pct_progression",
            "labouchere", "state_machine", "clb"
        ]
        allowed_entry = sorted(entry_defs.keys())
        allowed_deviations = []  # none by default
        def_spread = None
        def_strategy = None
        def_entry = None
        def_deviation = None
    else:
        allowed_spreads = sorted((allowed.get("count_tiered_spreads") or []))
        allowed_strategies = sorted((allowed.get("strategies") or []))
        allowed_betting_modes = sorted((allowed.get("betting_modes") or []))
        allowed_entry = sorted((allowed.get("entry_policies") or []))
        # deviations can be list or dict; show all as a flat menu
        dev_blk = allowed.get("deviations") or []
        if isinstance(dev_blk, dict):
            # take union of all lists
            s = set()
            for lst in dev_blk.values():
                if isinstance(lst, list):
                    s.update(lst)
            allowed_deviations = sorted(s)
        else:
            allowed_deviations = sorted(dev_blk)

        def_spread = defaults.get("spread")
        def_strategy = defaults.get("strategy")
        def_entry = defaults.get("entry_policy")
        def_deviation = defaults.get("deviations_key")  # optional default

    # Only present items that actually exist on disk
    allowed_spreads = [k for k in allowed_spreads if k in spreads_defs]
    allowed_strategies = [k for k in allowed_strategies if k in strategies_defs]
    allowed_entry = [k for k in allowed_entry if k in entry_defs]

    # --- Spread OR Strategy OR Kelly (mutually exclusive) ---
    choices = []

    # Add count-tiered spreads (traditional bet spreads)
    if allowed_spreads:
        for k in allowed_spreads:
            choices.append(("spread", k))

    # Add legacy authored strategies (non-Kelly)
    if allowed_strategies:
        for k in allowed_strategies:
            choices.append(("strategy", k))

    # Add Kelly betting modes if supported by this counting system
    if "kelly" in allowed_betting_modes:
        # Select Kelly policy based on counting system
        # KO uses its own Kelly policies with different bankroll_scale
        if counting_key == "ko":
            choices.append(("kelly", "kelly_full_ko"))  # Full Kelly for KO
            choices.append(("kelly", "kelly_half_ko"))  # Half Kelly for KO
        else:
            # Default to Hi-Lo Kelly policies for balanced systems
            choices.append(("kelly", "kelly_full"))  # Full Kelly (fraction=1.0)
            choices.append(("kelly", "kelly_half"))  # Half Kelly (fraction=0.5)

    if not choices:
        print("[INFO] No betting mode allowed for this counting system; proceeding without.")
        selection_kind = None
        selection_key = None
    else:
        default_choice = 0
        if def_spread and ("spread", def_spread) in choices:
            default_choice = choices.index(("spread", def_spread))
        elif def_strategy and ("strategy", def_strategy) in choices:
            default_choice = choices.index(("strategy", def_strategy))
        # Kelly doesn't have a default in compat rules (new feature)

        menu = []
        for k, v in choices:
            if k == "kelly":
                if v == "kelly_full":
                    menu.append("KELLY: Full Kelly (1.0)")
                elif v == "kelly_half":
                    menu.append("KELLY: Half Kelly (0.5)")
                elif v == "kelly_full_ko":
                    menu.append("KELLY: Full Kelly for KO (1.0)")
                elif v == "kelly_half_ko":
                    menu.append("KELLY: Half Kelly for KO (0.5)")
                else:
                    menu.append(f"KELLY: {v}")
            else:
                menu.append(f"{k.upper()}: {v}")

        sel_idx = pick_one("Choose betting mode (spread OR strategy OR kelly)", menu, default_idx=default_choice)
        selection_kind, selection_key = choices[sel_idx]

    # Optional entry policy (wonging)
    entry_choice = None
    entry_doc_selected = None
    if allowed_entry:
        entry_menu = ["(none)"] + allowed_entry
        default_idx = 0
        if def_entry and def_entry in allowed_entry:
            default_idx = 1 + allowed_entry.index(def_entry)
        ei = pick_one("Entry policy (optional)", entry_menu, default_idx=default_idx)
        entry_choice = None if ei == 0 else allowed_entry[ei - 1]
        if entry_choice:
            entry_doc_selected = deepcopy(entry_defs[entry_choice])
            if entry_doc_selected.get("when_out") == "sit_out":
                # Only ask for shadow player count when sitting out
                default_players = int(entry_doc_selected.get("shadow", {}).get("player_count", 1))
                while True:
                    other_players = input_int("How many other players at the table? (1-5)", default_players)
                    if 1 <= other_players <= 5:
                        break
                    print("Enter a value between 1 and 5.")
                if "shadow" not in entry_doc_selected:
                    entry_doc_selected["shadow"] = {"strategy": "basic_strategy"}
                entry_doc_selected["shadow"]["player_count"] = other_players
                cap_raw = input("Max observed rounds before stop? (blank for none): ").strip()
                if cap_raw:
                    try:
                        cap_val = int(cap_raw)
                    except Exception:
                        print("Enter an integer for max observed rounds.")
                        sys.exit(1)
                    if cap_val < 1:
                        print("Max observed rounds must be >= 1.")
                        sys.exit(1)
                    entry_doc_selected["shadow"]["max_observed_rounds"] = cap_val

    # Optional deviations (flat menu; runner will interpret details)
    deviations_defs = {}
    if DEVIATIONS_DIR.exists():
        for p in DEVIATIONS_DIR.glob("**/*.v1.json"):
            d = load_jsonc(p)
            k = d.get("key") or p.stem
            deviations_defs[k] = d
    deviations_choice_key = None
    if allowed_deviations:
        dev_menu = ["(none)"] + allowed_deviations
        default_idx = 0
        if def_deviation and def_deviation in allowed_deviations:
            default_idx = 1 + allowed_deviations.index(def_deviation)
        di = pick_one("Deviations set (optional)", dev_menu, default_idx=default_idx)
        deviations_choice_key = None if di == 0 else allowed_deviations[di - 1]
        if deviations_choice_key and deviations_choice_key not in deviations_defs:
            print(f"[WARN] Deviations '{deviations_choice_key}' referenced but not found on disk; ignoring.")
            deviations_choice_key = None

    # --- Play strategy basis ---
    play_basis_menu = [f"{label}  —  {meta['description']}" for label, meta in play_strategy_basis_menu()]
    play_basis_idx = pick_one("Choose play strategy basis", play_basis_menu, default_idx=1)
    play_basis = list(PLAY_STRATEGY_BASIS_DETAILS.keys())[play_basis_idx]

    # Bucketing window from counting doc
    bucketing = counting_doc.get("bucketing") or {"name": "RC", "range": {"min": -40, "max": 40}}

    # SINGLE DECK FIX: For single-deck games, always use RC instead of TC (interactive mode)
    if opts["decks"] == 1 and bucketing.get("name") == "TC":
        print("[INFO] Single-deck game detected: Using RC bucketing instead of TC to prevent count inflation at shallow penetration.")
        bucketing = {"name": "RC", "range": bucketing.get("range", {"min": -40, "max": 40})}

    play_resolution = resolve_play_policy_selection(opts, play_basis)
    if play_resolution.get("resolution_note"):
        print(f"[INFO] {play_resolution['resolution_note']}")
    print(
        f"Resolved play strategy basis: {play_resolution['play_strategy_basis_label']} "
        f"-> {play_resolution['play_policy_source']}"
    )
    short_code = play_resolution["rules_code"]
    selected_play_source = play_resolution["play_policy_source"]
    author_doc = play_resolution["author_doc"]
    play_policy_map = compile_play_policy_map(author_doc, bucketing, play_basis)

    # Build selection bundle
    selection = {}
    if selection_kind == "spread":
        selection["spread"] = spreads_defs[selection_key]
    elif selection_kind == "strategy":
        selection["strategy"] = strategies_defs[selection_key]
    elif selection_kind == "kelly":
        # Load Kelly policy from file
        if selection_key not in strategies_defs:
            raise ValueError(f"Kelly policy '{selection_key}' not found in policy files.")
        selection["kelly"] = strategies_defs[selection_key]
    if entry_choice:
        selection["entry"] = entry_doc_selected or entry_defs[entry_choice]
    if deviations_choice_key:
        selection["deviations"] = deviations_defs[deviations_choice_key]

    # Provenance block for manifest.meta
    provenance = {
        "counting_key": counting_key,
        "choice": {
            "kind": selection_kind or None,
            "key": selection_key or None,
            "entry_policy": entry_choice or None,
            "deviations": deviations_choice_key or None,
        },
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

    # --- Build manifest ---
    manifest_kind = determine_manifest_kind(opts, args.manifest_kind)
    manifest = build_manifest(
        opts,
        counting_doc,
        selection,
        play_policy_map,
        provenance,
        deviations_choice_key or "",
        manifest_kind=manifest_kind,
    )

    # Validate manifest shape
    m_problems = validate_manifest(manifest)
    if m_problems:
        print("\n[ERROR] Manifest validation failed:")
        for p in m_problems:
            print("  -", p)
        sys.exit(3)

    # Caching: compute inputs signature (more granular, matching configurator_s.py)
    cache = load_cache()
    inputs_sig = inputs_signature(
        opts, counting_doc, selection, author_doc, bucketing, play_policy_map, provenance, manifest_kind
    )
    manifest_id = manifest["manifest_id"]
    cache_entry = cache.get(manifest_id)

    out_name = f"manifest_{manifest_id}.json"
    output_paths = load_output_paths_config()
    out_dir = get_manifest_output_dir(manifest_kind, output_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name

    if (not args.force) and cache_entry and cache_entry.get("inputs_sig") == inputs_sig:
        # If on disk and same sim_hash, skip writing
        if out_path.exists():
            print(f"\n[SKIP] Inputs unchanged; manifest already up-to-date: {out_path.name}")
            print(f"sim_hash: {manifest['sim_hash']}")
            return
        # Else, fall through to write a fresh copy

    save_json(out_path, manifest)

    # Update cache (add more fields for traceability)
    cache[manifest_id] = {
        "inputs_sig": inputs_sig, "sim_hash": manifest["sim_hash"], "filename": out_path.name
    }
    save_cache(cache)

    print("\n=== Manifest generated ===")
    print(
        f"Rules: {rules_code_human(opts)} | Decks: {opts['decks']} | Peek: {opts['dealer_peek_mode']}"
    )
    spread_or_strategy = (
        selection.get('spread', {}) or selection.get('strategy', {}) or {}
    ).get('key', 'none')
    print(
        f"Counting: {counting_doc.get('key')} | Selection: {spread_or_strategy} | "
        f"Entry: {(entry_choice or 'none')} | Deviations: {(deviations_choice_key or 'none')}"
    )
    print("Play policy: authoring v1 expanded")
    print(f"Filename: {out_path.name}")
    print(f"sim_hash: {manifest['sim_hash']}")
    print("====================================\n")


# --------------------------------------------------------------------------------------
# Entrypoint
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Blackjack Authoring Configurator")
    parser.add_argument("--ci-validate", action="store_true", help="Validate authoring play policies and exit")
    parser.add_argument("--force", action="store_true", help="Force writing manifest even if inputs unchanged")
    parser.add_argument(
        "--manifest_kind",
        type=str,
        help="Manifest kind label (e.g., play, forced_state, deviation_discovery). "
             "If omitted, forced_state manifests are auto-labeled; otherwise defaults to play.",
    )
    args = parser.parse_args()
    run_interactive(args)


if __name__ == "__main__":
    main()
