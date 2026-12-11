#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/compile_rules.py

Compile authoring files → compiled artifacts.

- Reads authoring play policies from:      ./rules/policy/*.author.json
- (Optionally) validates against schemas in ./schemas/*.json (if jsonschema installed)
- Compiles each policy into:
    ./rules/compiled/policy/<rules_code>.v1.compiled.json

Compilation outputs:
- flat map for core actions (H,S,D,DH,DS):  "H|12|D|4|C|6|F|base" : "S"
- nested map for inspection: by_bucket → kind → total → upcard
- extended sections (P, SU) resolved as explicit contexts (kept separate so
  a runner that ignores splits/surrender can still use the flat/nested core map)

Usage:
  python tools/compile_rules.py
  python tools/compile_rules.py --bucket-min -40 --bucket-max 40

No external deps required; schema validation is optional (jsonschema if present).
"""
from __future__ import annotations

import json, sys, argparse
from pathlib import Path
from datetime import datetime, timezone

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent
SCHEMAS = ROOT / "schemas"
RULES = ROOT / "rules"
POL_AUTH = RULES / "policy"
POL_OUT = RULES / "compiled" / "policy"
POL_OUT.mkdir(parents=True, exist_ok=True)

# ---------- Optional jsonschema ----------
try:
    import jsonschema
except Exception:
    jsonschema = None

# ---------- Domains ----------
UPC_BASIS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "A"]
HARD_TOTALS = list(range(4, 22))  # 4..21
SOFT_TOTALS = list(range(13, 21))  # A2..A9 => 13..20

ALLOWED_ACTIONS = {"H", "S", "D", "DH", "DS", "P", "SU"}


# ---------- Utils ----------
def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def validate_schema(doc: dict, schema_file: str):
    if not jsonschema:
        return  # skip if library not present
    schema = load_json(SCHEMAS / schema_file)
    jsonschema.validate(instance=doc, schema=schema)


def ensure_bool(x):
    return bool(x)


def expand_cond_numset(spec, domain):
    """spec → set(domain values)"""
    if spec is None:
        return set(domain)
    if isinstance(spec, int):
        return {spec} if spec in domain else set()
    if isinstance(spec, dict):
        if "in" in spec:
            return set([v for v in spec["in"] if v in domain])
        if "range" in spec and isinstance(spec["range"], list) and len(spec["range"]) == 2:
            lo, hi = spec["range"]
            return set([v for v in domain if lo <= v <= hi])
    return set()


def expand_cond_upcard(spec):
    if spec is None:
        return set(UPC_BASIS)
    if isinstance(spec, str):
        return {spec} if spec in UPC_BASIS else set()
    if isinstance(spec, dict) and "in" in spec:
        return set([u for u in spec["in"] if u in UPC_BASIS])
    return set()


def expand_cond_bucket(spec, bucket_min, bucket_max):
    domain = set(range(bucket_min, bucket_max + 1))
    if spec is None:
        return domain
    out = set()
    if "in" in spec and isinstance(spec["in"], list):
        out |= set([b for b in spec["in"] if isinstance(b, int) and bucket_min <= b <= bucket_max])
    ge = spec.get("ge", None)
    le = spec.get("le", None)
    if isinstance(ge, int):
        out |= set(range(max(bucket_min, ge), bucket_max + 1))
    if isinstance(le, int):
        out |= set(range(bucket_min, min(bucket_max, le) + 1))
    return out if out else set()


def match_requires_two_cards(action: str) -> bool:
    return action in {"D", "DH", "DS", "SU", "P"}


# ---------- Compiler core ----------
def compile_author_policy(author_doc: dict, bucket_min: int, bucket_max: int) -> dict:
    """Return compiled structure with flat/nested core + extended (P,SU)."""
    # Schema validation (optional)
    validate_schema(author_doc, "play_policy_author.v1.json")

    rules_code = author_doc["rules_code"]
    defaults_action = author_doc.get("defaults", {}).get("action", "H")
    rules = author_doc.get("rules", [])
    overrides = author_doc.get("overrides", [])

    # Seed grid with defaults for core actions only
    # by_bucket[b][kind][total][upcard] = action
    by_bucket = {}
    for b in range(bucket_min, bucket_max + 1):
        by_bucket[str(b)] = {"H": {}, "S": {}}
        for total in HARD_TOTALS:
            by_bucket[str(b)]["H"][str(total)] = {u: defaults_action for u in UPC_BASIS}
        for total in SOFT_TOTALS:
            by_bucket[str(b)]["S"][str(total)] = {u: defaults_action for u in UPC_BASIS}

    # Extended collections
    extended_su = []  # list of dict contexts where SU applies
    extended_p = []  # list of dict contexts where P applies

    def apply_rule(rule, is_override: bool):
        cond = rule.get("when", {})
        act = rule.get("do")
        if act not in ALLOWED_ACTIONS:
            return

        # Domains
        bucket_set = expand_cond_bucket(cond.get("bucket"), bucket_min, bucket_max)
        kind_set = (
            {"H", "S"}
            if cond.get("player_kind") is None
            else {cond["player_kind"]} if cond["player_kind"] in {"H", "S"} else set()
        )
        up_set = expand_cond_upcard(cond.get("dealer_up"))

        # hand_len gate (required for D/SU/P)
        hand_len = cond.get("hand_len", None)
        if match_requires_two_cards(act):
            if hand_len is not None and hand_len != 2:
                return  # illegal by authoring intent
            hand_len = 2  # enforce two-card context for these actions

        # Pair rank (for P)
        pair_rank = cond.get("pair_rank", None)
        if act == "P" and (
            pair_rank is None or pair_rank not in {"A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K"}
        ):
            return  # ignore malformed split rule

        # Totals domain by kind
        if cond.get("player_kind") == "S":
            tot_set = expand_cond_numset(cond.get("total"), SOFT_TOTALS)
        elif cond.get("player_kind") == "H":
            tot_set = expand_cond_numset(cond.get("total"), HARD_TOTALS)
        else:
            # If unspecified, union both (support rules that don't fix hard/soft)
            tot_set_H = expand_cond_numset(cond.get("total"), HARD_TOTALS)
            tot_set_S = expand_cond_numset(cond.get("total"), SOFT_TOTALS)
            # Apply to each kind separately below
            pass

        # Route by action type
        if act in {"P", "SU"}:
            # Record explicit contexts; do not touch core grid
            for b in bucket_set:
                if act == "SU":
                    # Surrender keyed by player_kind + total + upcard (two-card implied)
                    if cond.get("player_kind") is None:
                        # Apply to both kinds (rare, but allow)
                        for k, dom in [("H", HARD_TOTALS), ("S", SOFT_TOTALS)]:
                            tset = expand_cond_numset(cond.get("total"), dom)
                            for t in tset:
                                for u in up_set:
                                    extended_su.append({"bucket": b, "player_kind": k, "total": t, "dealer_up": u})
                    else:
                        dom = HARD_TOTALS if cond.get("player_kind") == "H" else SOFT_TOTALS
                        tset = expand_cond_numset(cond.get("total"), dom)
                        for t in tset:
                            for u in up_set:
                                extended_su.append(
                                    {"bucket": b, "player_kind": cond.get("player_kind"), "total": t, "dealer_up": u}
                                )
                else:  # P
                    for u in up_set:
                        extended_p.append({"bucket": b, "pair_rank": pair_rank, "dealer_up": u})
            return

        # Core actions (H,S,D,DH,DS) → write into grid
        for b in bucket_set:
            kinds_to_apply = kind_set if kind_set else {"H", "S"}
            for k in kinds_to_apply:
                dom = HARD_TOTALS if k == "H" else SOFT_TOTALS
                tset = expand_cond_numset(cond.get("total"), dom)
                if not tset:
                    continue
                for t in tset:
                    cell = by_bucket[str(b)][k][str(t)]
                    if not cell:
                        continue
                    # Apply to selected upcards
                    for u in up_set:
                        # rules: first-match wins; overrides: last-match wins
                        if is_override:
                            cell[u] = act
                        else:
                            # only set if still at default
                            # (if author wants different priority, they can split rules or use overrides)
                            if cell[u] == defaults_action:
                                cell[u] = act

    # Apply ordered rules, then overrides
    for r in rules:
        apply_rule(r, is_override=False)
    for r in overrides:
        apply_rule(r, is_override=True)

    # Build flat core map
    flat = {}
    for b, kd in by_bucket.items():
        for k, td in kd.items():
            for t, ud in td.items():
                for u, act in ud.items():
                    flat[f"{k}|{t}|D|{u}|C|{b}|F|base"] = act

    compiled = {
        "schema_version": "v1-compiled",
        "rules_code": rules_code,
        "compiled_at": now_iso(),
        "domain": {
            "bucket_min": bucket_min,
            "bucket_max": bucket_max,
            "upcards": UPC_BASIS,
            "hard_totals": [min(HARD_TOTALS), max(HARD_TOTALS)],
            "soft_totals": [min(SOFT_TOTALS), max(SOFT_TOTALS)],
        },
        "flat": flat,
        "nested": {"by_bucket": by_bucket},
        "extended": {"surrender": extended_su, "splits": extended_p},
    }
    return compiled


# ---------- CLI ----------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Compile authoring play policies → compiled artifacts.")
    ap.add_argument("--bucket-min", type=int, default=-40, help="inclusive bucket minimum")
    ap.add_argument("--bucket-max", type=int, default=40, help="inclusive bucket maximum")
    args = ap.parse_args(argv)

    authors = sorted(POL_AUTH.glob("*.author.json"))
    if not authors:
        print(f"[compile] No authoring files found in {POL_AUTH}")
        return 0

    ok = 0
    for src in authors:
        try:
            doc = load_json(src)
            compiled = compile_author_policy(doc, args.bucket_min, args.bucket_max)
            out = POL_OUT / f"{compiled['rules_code']}.v1.compiled.json"
            save_json(out, compiled)
            print(f"[compile] ✓ {src.name} → {out.relative_to(ROOT)}")
            ok += 1
        except Exception as e:
            print(f"[compile] ✗ {src.name}: {e}", file=sys.stderr)
    print(f"[compile] Done. Compiled {ok}/{len(authors)} policies.")
    return 0 if ok == len(authors) else 1


if __name__ == "__main__":
    raise SystemExit(main())
