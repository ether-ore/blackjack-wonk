#!/usr/bin/env python3
"""
Test script to verify Hi-Lo and KO spread fixes for bucket generation
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_PYTHON = REPO_ROOT / "src" / "python"
sys.path.insert(0, str(SRC_PYTHON))

from configurator.transpilers.betting_to_bvm import transpile_betting_policy_to_bvm  # noqa: E402


def load_spread(spread_name):
    """Load a betting spread from the rules directory"""
    spread_file = REPO_ROOT / "data" / "rules" / "betting" / "spreads" / f"{spread_name}.v1.json"
    import configurator.configurator as configurator
    return configurator.load_jsonc(spread_file)


def test_hilo_spread():
    """Test Hi-Lo 1-12 spread transpilation"""
    print("Testing Hi-Lo 1-12 spread...")

    spread = load_spread("hilo_1_to_12")

    # Create a count-based policy using the spread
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

    print(f"BVM kind: {bvm['kind']}")
    print(f"Input var: {bvm['bucket_spread']['input_var']}")
    print(f"Number of buckets: {len(bvm['bucket_spread']['buckets'])}")

    # Check the buckets
    buckets = bvm["bucket_spread"]["buckets"]
    print("\nBucket mapping:")
    for i, bucket in enumerate(buckets):
        print(f"  Bucket {i}: TC {bucket['min']} to {bucket['max']} -> {bucket['units']} units")

    # Verify the fix: the low/open bucket should cover TC 0 with 1 unit.
    negative_bucket = next(
        (
            b
            for b in buckets
            if (b["min"] is None or b["min"] <= 0) and (b["max"] is None or b["max"] >= 0) and b["units"] == 1
        ),
        None,
    )
    assert negative_bucket is not None, "No low TC bucket covering zero found"
    print(
        f"\n✅ Found low TC bucket: TC {negative_bucket['min']} to {negative_bucket['max']} -> {negative_bucket['units']} units"
    )

    # Verify the else clause maps to high TCs (should be 12 units).
    high_tc_bucket = next((b for b in buckets if b["units"] == 12 and b["max"] is None), None)
    assert high_tc_bucket is not None, "No high TC bucket with 12 units found"
    print(
        f"✅ Found high TC bucket (else clause): TC {high_tc_bucket['min']} to {high_tc_bucket['max']} -> {high_tc_bucket['units']} units"
    )


def test_ko_spread():
    """Test KO 1-12 spread transpilation"""
    print("\nTesting KO 1-12 spread...")

    spread = load_spread("ko_1_to_12")

    # Create a count-based policy using the spread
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

    print(f"BVM kind: {bvm['kind']}")
    print(f"Input var: {bvm['bucket_spread']['input_var']}")
    print(f"Number of buckets: {len(bvm['bucket_spread']['buckets'])}")

    # Check the buckets
    buckets = bvm["bucket_spread"]["buckets"]
    print("\nBucket mapping:")
    for i, bucket in enumerate(buckets):
        if "rc_offset" in bucket:
            print(f"  Bucket {i}: RC_offset {bucket['rc_offset']} -> {bucket['units']} units")
        else:
            print(f"  Bucket {i}: min={bucket.get('min')} max={bucket.get('max')} -> {bucket['units']} units")

    assert len(buckets) > 0


def test_kelly_policies():
    """Test Kelly policy transpilation"""
    print("\nTesting Kelly policies...")

    # Test full Kelly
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

    print(f"Kelly BVM kind: {bvm['kind']}")
    print(f"Kelly mode enabled: {bvm['bucket_spread']['kelly_mode']}")

    kelly_params = bvm["bucket_spread"]["kelly_params"]
    print(f"Fraction: {kelly_params['fraction']}")
    print(f"Fractional Kelly: {kelly_params['fractional_kelly']}")
    print(f"Edge per TC: {kelly_params['edge_per_tc']}")
    print(f"Edge slope: {kelly_params['edge_slope']}")
    print(f"Base variance: {kelly_params['base_variance']}")

    # Verify the Kelly parameters are correct
    assert kelly_params["fraction"] == 1.0, f"Expected fraction=1.0, got {kelly_params['fraction']}"
    assert kelly_params["fractional_kelly"] == 1.0, f"Expected fractional_kelly=1.0, got {kelly_params['fractional_kelly']}"
    assert kelly_params["edge_per_tc"] == 0.005, f"Expected edge_per_tc=0.005, got {kelly_params['edge_per_tc']}"
    assert kelly_params["edge_slope"] == 0.005, f"Expected edge_slope=0.005, got {kelly_params['edge_slope']}"
    assert kelly_params["base_variance"] == 1.3, f"Expected base_variance=1.3, got {kelly_params['base_variance']}"

    print("✅ Kelly parameters match expected values")

def main():
    """Run all tests"""
    print("🧪 Testing bucket spread transpiler fixes...")

    try:
        test_hilo_spread()
        test_ko_spread()
        test_kelly_policies()
        print("\n🎉 All tests passed! Bucket spread transpiler fixes are working correctly.")
    except Exception as e:
        print(f"\n❌ Test failed with exception: {e}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
