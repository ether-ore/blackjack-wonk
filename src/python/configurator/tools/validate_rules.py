#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/validate_rules.py

Validate authoring files against JSON Schemas and run light lints.
Also (optionally) compile play policies, writing compiled artifacts.

Usage:
  python tools/validate_rules.py                 # validate only
  python tools/validate_rules.py --compile      # validate + compile play policies
  python tools/validate_rules.py --compile --bucket-min -40 --bucket-max 40
"""
from __future__ import annotations

import json, sys, argparse
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
SCHEMAS = ROOT / "src" / "python" / "configurator" / "schemas"
RULES = ROOT / "data" / "rules"
CNT_DIR = RULES / "counting"
BET_DIR = RULES / "betting" / "spread"
POL_DIR = RULES / "betting" / "policy"

# Optional jsonschema
try:
    import jsonschema
except Exception:
    jsonschema = None

# Import compiler for policy compilation
sys.path.insert(0, str(TOOLS_DIR.resolve()))
try:
    import compile_rules as compiler
except Exception as e:
    print(f"[validate] warning: could not import compile_rules: {e}", file=sys.stderr)
    compiler = None


def load_json(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_with_schema(doc, schema_file) -> list[str]:
    if not jsonschema:
        return [f"(schema skipped: jsonschema not installed)"]
    schema = load_json(SCHEMAS / schema_file)
    try:
        jsonschema.validate(instance=doc, schema=schema)
        return []
    except jsonschema.ValidationError as e:
        at = "/".join(map(str, e.path)) if e.path is not None else ""
        return [f"{e.message} @ {at}"]


# ---------- Lints ----------
def lint_counting(doc) -> list[str]:
    errs = []
    kv = doc.get("key_count_by_decks", {})
    if not isinstance(kv, dict):
        errs.append("key_count_by_decks must be an object.")
    rng = doc.get("bucketing", {}).get("range", {})
    if isinstance(rng, dict) and "min" in rng and "max" in rng:
        if rng["min"] > rng["max"]:
            errs.append("bucketing.range: min > max")
    return errs


def lint_bet_spread(doc) -> list[str]:
    errs = []
    tiers = doc.get("tiers", [])
    if not tiers:
        errs.append("tiers must be non-empty")
    # Optional: ensure units are non-decreasing by tier order
    last_u = None
    for i, t in enumerate(tiers, 1):
        u = t.get("units", 0)
        if last_u is not None and isinstance(u, (int, float)) and u < last_u:
            errs.append(f"tiers[{i}] units decreased ({u} < {last_u})")
        last_u = u
    return errs


def lint_strategy(doc) -> list[str]:
    errs = []
    mode = doc.get("mode")

    # Common: table_limits sanity if present
    tl = doc.get("table_limits")
    if isinstance(tl, dict):
        mn, mx = tl.get("min_units"), tl.get("max_units")
        if isinstance(mn, int) and isinstance(mx, int) and mn > mx:
            errs.append("table_limits: min_units > max_units")

    if mode == "flat":
        if doc.get("base_units", 0) < 1:
            errs.append("flat.base_units must be >= 1")

    elif mode == "progression":
        if "steps_units" in doc and "advance_on" in doc:
            steps = doc.get("steps_units", [])
            if not steps:
                errs.append("progression.steps_units must be non-empty")
            if any((not isinstance(s, int) or s < 1) for s in steps):
                errs.append("progression.steps_units must be positive integers")
        elif "multiplier_on_loss" in doc:
            if doc.get("base_units", 0) < 1:
                errs.append("progression.martingale.base_units must be >= 1")
            mul = doc.get("multiplier_on_loss")
            if not isinstance(mul, (int, float)) or mul <= 1:
                errs.append("progression.martingale.multiplier_on_loss must be > 1")
            if doc.get("max_steps", 0) < 1:
                errs.append("progression.martingale.max_steps must be >= 1")
        elif "increase_pct_on_win" in doc:
            if doc.get("base_units", 0) < 1:
                errs.append("progression.pct.base_units must be >= 1")
            if doc.get("increase_pct_on_win", -1) < 0:
                errs.append("progression.pct.increase_pct_on_win must be >= 0")
            cap = doc.get("cap_units", 0)
            if cap < 1:
                errs.append("progression.pct.cap_units must be >= 1")
        elif "bet_rule" in doc:
            seq = doc.get("steps_units", [])
            if not seq:
                errs.append("progression.labouchere.steps_units must be non-empty")
            if any((not isinstance(s, int) or s < 1) for s in seq):
                errs.append("progression.labouchere.steps_units must be positive integers")
            if doc.get("max_sequence_length", 0) < 1:
                errs.append("progression.labouchere.max_sequence_length must be >= 1")
            if doc.get("unit_floor", 0) < 1:
                errs.append("progression.labouchere.unit_floor must be >= 1")
        else:
            errs.append("progression strategy shape is not recognized")

    elif mode in ("state_machine", "clb"):
        rules = doc.get("rules", {})
        states = rules.get("states", {}) if isinstance(rules, dict) else {}
        init = rules.get("initial_state")
        if not states:
            errs.append(f"{mode}.rules.states must be a non-empty object")
            return errs
        if not isinstance(init, str) or init not in states:
            errs.append(f"{mode}.rules.initial_state must name an existing state")
        # transitions refer to valid states; string bet_multipliers either number or in special_calculations
        specials = (rules.get("special_calculations") or {}).keys()
        for s_name, s_val in states.items():
            for key in ("on_win", "on_loss"):
                nxt = s_val.get(key)
                if not isinstance(nxt, str) or nxt not in states:
                    errs.append(f"{mode}.rules.states.{s_name}.{key} must reference an existing state")
            bm = s_val.get("bet_multiplier")
            if isinstance(bm, str) and bm not in specials:
                errs.append(f"{mode}.rules.states.{s_name}.bet_multiplier '{bm}' not defined in special_calculations")
            if isinstance(bm, (int, float)) and bm <= 0:
                errs.append(f"{mode}.rules.states.{s_name}.bet_multiplier must be > 0")
    elif mode == "kelly":
        fraction = doc.get("fraction")
        if not isinstance(fraction, (int, float)) or fraction < 0 or fraction > 1:
            errs.append("kelly.fraction must be between 0 and 1")
    else:
        errs.append(f"Unknown strategy mode '{mode}'")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate authoring JSONs; optional compile play policies.")
    ap.add_argument("--compile", action="store_true", help="also compile play policies → rules/compiled/policy")
    ap.add_argument("--bucket-min", type=int, default=-40)
    ap.add_argument("--bucket-max", type=int, default=40)
    args = ap.parse_args(argv)

    total_errs = 0

    # Counting
    for p in sorted(CNT_DIR.glob("*.json")):
        doc = load_json(p)
        errs = []
        schema_file = f"counting.{doc.get('version', 'v1')}.json"
        errs += validate_with_schema(doc, schema_file)
        errs += lint_counting(doc)
        if errs:
            print(f"[counting] ✗ {p.name}")
            for e in errs:
                print(f"  - {e}")
            total_errs += 1
        else:
            print(f"[counting] ✓ {p.name}")

    # Bet spreads
    for p in sorted(BET_DIR.glob("*.json")):
        doc = load_json(p)
        errs = []
        errs += validate_with_schema(doc, "bet_spread.v1.json")
        errs += lint_bet_spread(doc)
        if errs:
            print(f"[bet-spread] ✗ {p.name}")
            for e in errs:
                print(f"  - {e}")
            total_errs += 1
        else:
            print(f"[bet-spread] ✓ {p.name}")

    # Betting strategies (NEW)
    if POL_DIR.exists():
        for p in sorted(POL_DIR.glob("*.json")):
            doc = load_json(p)
            errs = []
            errs += validate_with_schema(doc, "betting_strategy.v1.json")
            errs += lint_strategy(doc)
            if errs:
                print(f"[strategy] ✗ {p.name}")
                for e in errs:
                    print(f"  - {e}")
                total_errs += 1
            else:
                print(f"[strategy] ✓ {p.name}")
    else:
        print(f"[policy] (skipped: {POL_DIR} not found)")

    # Policies
    compiled_ok = 0
    for p in sorted(POL_DIR.glob("*.author.json")):
        doc = load_json(p)
        errs = []
        errs += validate_with_schema(doc, "play_policy_author.v1.json")

        # light lints for policy authoring
        def lint_policy(d):
            e = []
            for section in ("rules", "overrides"):
                for i, r in enumerate(d.get(section, [])):
                    act = r.get("do")
                    when = r.get("when", {})
                    if act in {"P", "SU"}:
                        hl = when.get("hand_len")
                        if hl is not None and hl != 2:
                            e.append(f"{section}[{i}] {act}: hand_len should be 2 or omitted.")
                        if act == "P" and "pair_rank" not in when:
                            e.append(f"{section}[{i}] P: missing pair_rank.")
            return e

        errs += lint_policy(doc)

        if errs:
            print(f"[policy] ✗ {p.name}")
            for e in errs:
                print(f"  - {e}")
            total_errs += 1
            continue
        print(f"[policy] ✓ {p.name}")
        # Optional compile
        if args.compile:
            if not compiler:
                print("  (compile skipped: compile_rules not importable)")
            else:
                try:
                    comp = compiler.compile_author_policy(doc, args.bucket_min, args.bucket_max)
                    out = ROOT / "rules" / "compiled" / "policy" / f"{comp['rules_code']}.v1.compiled.json"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with out.open("w", encoding="utf-8") as f:
                        json.dump(comp, f, ensure_ascii=False, indent=2)
                    print(f"  → compiled: rules/compiled/policy/{out.name}")
                    compiled_ok += 1
                except Exception as e:
                    print(f"  compile error: {e}")
                    total_errs += 1

    if total_errs == 0:
        print("[validate] All good.")
    else:
        print(f"[validate] Completed with {total_errs} file group(s) reporting errors.")
    return 0 if total_errs == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
