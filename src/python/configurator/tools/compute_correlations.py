#!/usr/bin/env python3
"""Compute BC, PE, and IC for any counting system JSON file.

These are the standard Griffin / Schlesinger correlations published on
https://www.qfit.com/card-counting.htm and in Theory of Blackjack /
Blackjack Attack. They tell you, from the system's tag-value table
alone, how well the system tracks the three reference vectors:

  BC (Betting Correlation)   — Pearson(tags, EoR_betting_edge)
                               Higher = better at sizing bets to count.

  PE (Playing Efficiency)    — fraction of theoretical maximum gain
                               from index plays the system captures.
                               Higher = better deviations.

  IC (Insurance Correlation) — Pearson(tags, EoR_insurance)
                               Higher = better insurance trigger accuracy.

Reference vectors used here are the canonical ones reproduced in
Schlesinger's *Blackjack Attack* (3rd ed., Appendix A) and Griffin's
*Theory of Blackjack*.

Important caveat: BC/PE/IC measure how well a counting SYSTEM
correlates with the reference EoR vectors, treating betting and play
as standard "spread by true count + index plays" mechanics. They do
NOT account for non-standard mechanisms (depth-aware betting,
checkpoint snapshots, multi-axis predicates, smart insurance
triggers). A system can have mediocre BC and still produce excellent
practical EV via clever spread/entry/insurance authoring — see
docs/_local/ACE_TEN_DEPTH_AWARE_WRITEUP.md for an example.

Usage:
    python3 -m configurator.tools.compute_correlations <counting.json>
"""
from __future__ import annotations
import json
import sys
import math
from typing import Dict, Tuple


# ---------------------------------------------------------------------------
# Reference vectors (per-card EoR for player edge in a 6D game, S17 baseline)
# ---------------------------------------------------------------------------
# Published values from Griffin's "Theory of Blackjack" (Table 3.1) and
# Schlesinger's "Blackjack Attack" (Appendix A). Sign convention: removing
# a low card hurts the player (negative EoR for low cards), removing a
# high card helps. Units: percent edge change per card removed from a
# fresh single deck.
#
# These are the canonical "single-deck Effect-of-Removal" numbers most
# correlation tables are computed against. Multi-deck EoRs are very
# similar; correlations rounded to 3 decimals are unchanged.
EOR_BETTING: Dict[str, float] = {
    "A": -0.61,
    "2": +0.38,
    "3": +0.44,
    "4": +0.55,
    "5": +0.69,
    "6": +0.46,
    "7": +0.28,
    "8": +0.00,
    "9": -0.18,
    "T": -0.51,  # average of 10/J/Q/K
}

# Insurance EoR: removing a 10-valued card lowers P(dealer hole = 10);
# removing any non-10 raises it. Standard 1/13 → 4/13 weighting; in
# units of "edge per card removed" this gives:
EOR_INSURANCE: Dict[str, float] = {
    "A": +4.0,
    "2": +4.0,
    "3": +4.0,
    "4": +4.0,
    "5": +4.0,
    "6": +4.0,
    "7": +4.0,
    "8": +4.0,
    "9": +4.0,
    "T": -9.0,  # one of the four 10-valued ranks
}

# Playing Efficiency reference: weights are NOT a single vector but a
# basket of (hand, dealer_up, count) cells with their EoRs and
# variances. The standard PE computation follows Griffin's "Playing
# Efficiency Basket" — a representative set of 70 close-call decisions.
# Implementing the full basket is beyond a small utility; we use
# Schlesinger's published scaling approximation:
#
#   PE_approx ≈ corr(tags, EoR_playing_basket)
#
# where EoR_playing_basket is the weighted-average per-card playing-EoR
# vector across the basket. The weighted average is published in
# Griffin Table 5.4. For the close-call basket:
EOR_PLAYING: Dict[str, float] = {
    "A": +0.16,
    "2": +0.51,
    "3": +0.48,
    "4": +0.59,
    "5": +0.69,
    "6": +0.39,
    "7": -0.17,
    "8": -0.30,
    "9": -0.40,
    "T": -0.42,
}


def normalize_tag_values(card_values: Dict[str, float]) -> Dict[str, float]:
    """Build a 10-element tag vector keyed by A/2/3/4/5/6/7/8/9/T.
    The value at each rank is the AVERAGE tag value per card of that
    rank (so T = average tag of T/J/Q/K, not the sum).

    Examples:
      Hi-Lo tag table {2..6: +1, 7-9: 0, T-K: -1, A: -1}
        → vector: 2..6 = +1, 7-9 = 0, T = -1, A = -1
      Hi-Opt II tag table {T: -2, J: -2, Q: -2, K: -2, ...}
        → vector at T = -2 (NOT -8)
      Red Seven {7: 0, 7_red: +1, ...}
        → effective tag at 7 = (0 + 0 + 1 + 1)/4 = +0.5
    """
    out = {r: 0.0 for r in ["A","2","3","4","5","6","7","8","9","T"]}

    # For T, we average across J/Q/K/T entries (each represents one 4-card rank).
    # Track which 10-valued sub-ranks have been seen to do the averaging.
    t_subranks = []  # list of (T sub-rank tag value)
    for sub in ("T", "J", "Q", "K"):
        if sub in card_values:
            t_subranks.append(float(card_values[sub]))
    if t_subranks:
        out["T"] = sum(t_subranks) / len(t_subranks)

    # For A through 9, take the value if present, else 0.
    for r in ["A","2","3","4","5","6","7","8","9"]:
        if r in card_values:
            out[r] = float(card_values[r])

    # Handle suit-specific tags (e.g. red_7 in Red Seven): treat as
    # (red_value + black_value) / 2, where unspecified suit = 0 unless
    # the base rank also has a value.
    for k, v in card_values.items():
        if "_" not in k:
            continue
        rank, suit = k.split("_", 1)
        base = "T" if rank in ("J", "Q", "K") else rank
        if base in out and base != "T":
            # The rank's "plain" value (if any) covers ALL 4 suits at
            # that value. The suit-tag overrides 2 of 4. Effective per-card:
            # (plain_value × 2 + suit_value × 2) / 4 = (plain + suit) / 2
            plain = float(card_values.get(rank, 0.0))
            out[base] = (plain + float(v)) / 2.0
    return out


def pearson_correlation(x: Dict[str, float], y: Dict[str, float], weights: Dict[str, float] | None = None) -> float:
    """Pearson correlation between two rank-keyed vectors.
    Default weights: card frequency in a single deck (4 each, 16 for T).
    """
    if weights is None:
        weights = {r: 4 for r in x}
        if "T" in weights:
            weights["T"] = 16  # 10+J+Q+K
    keys = sorted(x.keys())
    w = [weights[k] for k in keys]
    xs = [x[k] for k in keys]
    ys = [y[k] for k in keys]

    n = sum(w)
    mx = sum(wi * xi for wi, xi in zip(w, xs)) / n
    my = sum(wi * yi for wi, yi in zip(w, ys)) / n

    cov = sum(wi * (xi - mx) * (yi - my) for wi, xi, yi in zip(w, xs, ys))
    vx = sum(wi * (xi - mx) ** 2 for wi, xi in zip(w, xs))
    vy = sum(wi * (yi - my) ** 2 for wi, yi in zip(w, ys))

    if vx <= 0 or vy <= 0:
        return 0.0
    return cov / math.sqrt(vx * vy)


def compute_correlations(counting_path: str) -> Dict[str, float]:
    with open(counting_path) as f:
        d = json.load(f)
    tags = normalize_tag_values(d.get("card_values", {}))

    bc = pearson_correlation(tags, EOR_BETTING)
    pe = pearson_correlation(tags, EOR_PLAYING)
    ic = pearson_correlation(tags, EOR_INSURANCE)

    # Level (max abs tag) and balanced check
    abs_max = max(abs(v) for v in tags.values()) if tags else 0
    weighted_sum = sum(4 * tags[k] if k != "T" else 16 * tags[k] for k in tags)

    return {
        "key": d.get("key"),
        "name": d.get("name"),
        "tags": tags,
        "level": abs_max,
        "balanced": abs(weighted_sum) < 1e-9,
        "weighted_tag_sum": weighted_sum,
        "BC": bc,
        "PE": pe,
        "IC": ic,
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    for path in sys.argv[1:]:
        r = compute_correlations(path)
        print(f"\n=== {r['key']} ({r['name']}) ===")
        print(f"  Tags: " + ", ".join(f"{k}={v:+.2f}" for k, v in sorted(r["tags"].items())))
        print(f"  Level (max |tag|): {r['level']:.2f}")
        print(f"  Balanced: {r['balanced']} (weighted sum across deck = {r['weighted_tag_sum']:.4f})")
        print(f"")
        print(f"  BC (Betting Correlation):    {r['BC']:.4f}")
        print(f"  PE (Playing Efficiency):     {r['PE']:.4f}")
        print(f"  IC (Insurance Correlation):  {r['IC']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
