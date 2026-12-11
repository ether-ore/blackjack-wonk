#!/usr/bin/env python3
"""
Regression tests for bucket-spread transpilation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configurator import configurator
from configurator.transpilers.betting_to_bvm import transpile_betting_policy_to_bvm


def load_spread(spread_name):
    return configurator.load_spreads()[spread_name]


def test_hilo_spread():
    spread = load_spread("hilo_1_to_12")
    policy = {
        "version": "v1",
        "mode": "count_based",
        "key": "hilo_1_to_12_test",
        "counting_system": "hilo",
        "decks": 6,
        "tiers": spread["tiers"],
        "table_limits": spread["table_limits"],
    }

    bvm = transpile_betting_policy_to_bvm(policy)
    buckets = bvm["bucket_spread"]["buckets"]

    negative_bucket = next((b for b in buckets if b["units"] == 1 and b["min"] is None and b["max"] == 0), None)
    assert negative_bucket is not None, "No negative TC bucket found"
    assert negative_bucket["units"] == 1

    high_tc_bucket = next((b for b in buckets if b["units"] == 12 and b["min"] == 5), None)
    assert high_tc_bucket is not None, "No high TC bucket with 12 units found"


def test_ko_spread():
    spread = load_spread("ko_1_to_12")
    policy = {
        "version": "v1",
        "mode": "count_based",
        "key": "ko_1_to_12_test",
        "counting_system": "ko",
        "decks": 6,
        "tiers": spread["tiers"],
        "table_limits": spread["table_limits"],
    }

    bvm = transpile_betting_policy_to_bvm(policy)
    buckets = bvm["bucket_spread"]["buckets"]

    assert bvm["kind"] == "bucket_spread"
    assert bvm["bucket_spread"]["input_var"] == "running_count"
    assert len(buckets) > 0
    assert all("units" in bucket for bucket in buckets)


def test_kelly_policies():
    kelly_full_policy = {
        "version": "v1",
        "mode": "kelly",
        "key": "kelly_full_test",
        "fraction": 1.0,
        "edge_slope": 0.005,
        "variance_base": 1.3,
        "variance_tc_multiplier": 0.02,
    }

    bvm = transpile_betting_policy_to_bvm(kelly_full_policy)
    kelly_params = bvm["bucket_spread"]["kelly_params"]

    assert bvm["bucket_spread"]["kelly_mode"] is True
    assert kelly_params["fraction"] == 1.0
    assert kelly_params["fractional_kelly"] == 1.0
    assert kelly_params["edge_per_tc"] == 0.005
    assert kelly_params["edge_slope"] == 0.005
    assert kelly_params["base_variance"] == 1.3
