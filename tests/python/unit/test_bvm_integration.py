#!/usr/bin/env python3
"""
Quick test to verify BVM integration in configurator
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_PYTHON = REPO_ROOT / "src" / "python"
sys.path.insert(0, str(SRC_PYTHON))

from configurator.configurator import build_manifest

# Test basic options to generate a manifest with flat betting
opts = {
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

# Test with flat betting strategy
selection = {
    "counting": "notcounting",
    "strategy": "flat_betting",  # Key that should exist
    "play_policy": "S17DOADASNS",  # Basic play policy
}

try:
    manifest = build_manifest(opts, selection)

    # Check if BVM was added
    if "betting" in manifest and "policy_vm" in manifest["betting"]:
        print("✅ BVM successfully generated!")
        print(f"BVM kind: {manifest['betting']['policy_vm']['kind']}")
        print(f"Policy source: {manifest['betting'].get('policy_source', {})}")

        # Save the manifest for inspection
        output_path = Path("data/manifests/generated/test_manifest_with_bvm.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(manifest, f, indent=2)
        print(f"📄 Full manifest saved to {output_path}")
    else:
        print("❌ BVM not found in manifest")
        print("Available betting fields:", list(manifest.get("betting", {}).keys()))

except Exception as e:
    print(f"❌ Error generating manifest: {e}")
    import traceback

    traceback.print_exc()
