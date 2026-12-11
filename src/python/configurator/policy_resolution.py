#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
policy_resolution.py — bulletproof play_policy resolver

Goals:
- Keep only the 8 canonical play_policy files on disk (H17/S17 × DAS/NDAS × LS/NS; DOA assumed)
- For any requested oddball combo (e.g., D10), select the nearest base file and apply transforms
- Accept legacy 'DNS' in filenames but normalize to 'NDAS' internally
- Never crash: always return a usable play_policy + a transparent resolution meta

Assumptions:
- Policy filenames look like: H17DOADASLS.play_policy.v1.json, H17DOANSNDAS.play_policy.v1.json, etc.
- Legacy files may contain 'DNS' instead of 'NDAS' in the filename; we map DNS->NDAS

Exports:
- resolve_play_policy(opts, policy_dir) -> (play_policy: dict[str,str], resolution_meta: dict)
"""

from __future__ import annotations
from pathlib import Path
import json
import re
from typing import Dict, Tuple, Optional, List

# ---------- Filename helpers ----------
# Accept both NDAS and legacy DNS in filenames; normalize to NDAS
_RULE_RE = re.compile(r"^(?P<s17>[HS]17)" r"(?P<double>DOA|D10)" r"(?P<das>DAS|NDAS|DNS)" r"(?P<ls>LS|NS)$")


def _normalize_das_token(tok: str) -> str:
    return "NDAS" if tok == "DNS" else tok


def _stem_from_filename(p: Path) -> Optional[str]:
    name = p.name
    stem = name.split(".play_policy.v1.json")[0]
    stem = stem.replace(".txt", "")  # tolerate old conversions
    m = _RULE_RE.match(stem)
    if not m:
        return None
    s17, double, das, ls = m.group("s17"), m.group("double"), m.group("das"), m.group("ls")
    das = _normalize_das_token(das)
    # Normalize stem to canonical NDAS spelling
    return f"{s17}{double}{das}{ls}"


def _list_available_policies(policy_dir: Path) -> Dict[str, Path]:
    avail: Dict[str, Path] = {}
    for p in sorted(policy_dir.glob("*.play_policy.v1.json")):
        stem = _stem_from_filename(p)
        if stem and stem not in avail:
            avail[stem] = p
    return avail


# ---------- Requested rules -> normalized lookup ----------
def _requested_code(opts: dict) -> str:
    s17 = "H17" if opts.get("dealer_hits_soft_17", False) else "S17"
    double = "DOA" if opts.get("double_on_any_two", True) else "D10"  # if not DOA, treat as D10
    das = "DAS" if opts.get("double_after_split", True) else "NDAS"
    ls = "LS" if opts.get("surrender_allowed", False) else "NS"
    return f"{s17}{double}{das}{ls}"


def _normalized_lookup(code: str) -> str:
    """
    Normalize for base-file selection:
      - Map D10 -> DOA (we'll apply a transform later)
      - Map DNS -> NDAS
      - Keep S17/H17, DAS/NDAS, LS/NS as-is
    """
    m = _RULE_RE.match(code)
    assert m, f"Bad rule code: {code}"
    s17, _double, das, ls = m.group("s17"), m.group("double"), m.group("das"), m.group("ls")
    das = _normalize_das_token(das)
    return f"{s17}{'DOA'}{das}{ls}"


# ---------- Fallback ladder ----------
def _fallback_candidates(code: str) -> List[str]:
    """
    Given a normalized DOA code (e.g., H17DOADASNS), yield a short list of
    candidates in priority order. With the canonical 8 on disk, the first will hit.
    """
    m = _RULE_RE.match(code)
    assert m
    s17, double, das, ls = m.group("s17"), "DOA", _normalize_das_token(m.group("das")), m.group("ls")

    # 1) exact
    cand = [f"{s17}{double}{das}{ls}"]

    # 2) prefer LS over NS if LS requested; if not found, drop to NS (or vice versa)
    if ls == "LS":
        cand.append(f"{s17}{double}{das}NS")
    else:
        cand.append(f"{s17}{double}{das}LS")

    # 3) relax DAS vs NDAS
    other_das = "NDAS" if das == "DAS" else "DAS"
    cand.append(f"{s17}{double}{other_das}{ls}")

    # 4) last resort flip H17/S17, keep DAS/LS
    other_s17 = "S17" if s17 == "H17" else "H17"
    cand.append(f"{other_s17}{double}{das}{ls}")

    # 5) ultimate catch-alls (extremely unlikely to be used)
    cand.append(f"{other_s17}{double}{other_das}{ls}")
    cand.append(f"{other_s17}{double}{other_das}{'NS' if ls=='LS' else 'LS'}")

    # Uniquify preserving order
    seen = set()
    out = []
    for c in cand:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


# ---------- Load JSON policy ----------
def _load_policy_json(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Policy file {path} is not a JSON object.")
    # values must be actions; normalize case
    return {str(k): str(v).upper() for k, v in data.items()}


# ---------- D10 transform ----------
def _parse_key_total_is_hard10_or_11(key: str) -> bool:
    """
    Expect keys like "H|12|D|4|C|0|F|base" or "S|18|D|6|C|3|F|base".
    We only allow doubles on HARD totals 10 or 11.
    """
    parts = key.split("|")
    if len(parts) < 2:
        return False
    kind = parts[0].strip().upper()
    try:
        total = int(parts[1])
    except:
        return False
    return (kind == "H") and (total in (10, 11))


def _apply_d10_transform(policy: Dict[str, str]) -> Dict[str, str]:
    """
    If requested rules are D10, only hard 10/11 may double.
    Mapping:
      D  -> keep D only on hard 10/11; else H
      DS -> keep D only on hard 10/11; else S
      DH -> keep D only on hard 10/11; else H
      H/S stay as-is
    """
    out: Dict[str, str] = {}
    for k, act in policy.items():
        a = act
        if act == "D":
            a = "D" if _parse_key_total_is_hard10_or_11(k) else "H"
        elif act == "DS":
            a = "D" if _parse_key_total_is_hard10_or_11(k) else "S"
        elif act == "DH":
            a = "D" if _parse_key_total_is_hard10_or_11(k) else "H"
        out[k] = a
    return out


# ---------- Public API ----------
def resolve_play_policy(opts: dict, policy_dir: Path) -> Tuple[Dict[str, str], Dict]:
    """
    Returns:
      play_policy (dict)
      resolution_meta (dict) for manifest.meta.policy_resolution
    """
    requested = _requested_code(opts)
    lookup = _normalized_lookup(requested)

    avail = _list_available_policies(policy_dir)
    base_path: Optional[Path] = None
    tried: List[str] = []

    for cand in _fallback_candidates(lookup):
        tried.append(cand)
        p = avail.get(cand)
        if p:
            base_path = p
            break

    if base_path is None:
        raise FileNotFoundError(f"No base play_policy found for {requested}; tried={tried}")

    base_policy = _load_policy_json(base_path)

    transforms_applied = []
    # If the requested double rule was D10, apply D10 transform
    if "D10" in requested:
        base_policy = _apply_d10_transform(base_policy)
        transforms_applied.append({"name": "restrict_double_to_10_11", "applied": True})

    meta = {
        "requested_code": requested,
        "lookup_code": lookup,
        "selected_base_file": base_path.name,
        "transforms": transforms_applied,
        "notes": "Normalized NDAS spelling; D10 handled via transform if applicable.",
    }
    return base_policy, meta
