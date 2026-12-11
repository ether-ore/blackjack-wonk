#!/usr/bin/env python3
"""
Smoke-test BVM integration through the configurator manifest builder.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configurator import configurator


def make_opts():
    return {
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
        "random_source": {"type": "prng", "seed": 12345, "shuffle_prng_variant": "xoshiro256ss"},
    }


def test_build_manifest_emits_bvm_for_authored_strategy():
    opts = make_opts()
    counting_doc = configurator.load_counting_defs()["notcounting"]
    strategy_doc = configurator.load_policies()["flat_betting"]

    manifest = configurator.build_manifest(
        opts,
        counting_doc,
        {"strategy": strategy_doc},
        {},
        {"counting_key": "notcounting", "choice": {"kind": "strategy", "key": "flat_betting"}},
        "",
    )

    assert "betting" in manifest
    assert "policy_vm" in manifest["betting"]
    assert manifest["betting"]["policy_vm"]["kind"] == "flat"
    assert manifest["betting"]["policy_source"]["key"] == "flat_betting"
    assert manifest["policies"]["bet_policy"]["mode"] == "flat"
