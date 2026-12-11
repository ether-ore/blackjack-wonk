#!/usr/bin/env python3
"""
Integration tests for bet_policy implementation.
Tests that Flat vs 1-3-2-6 vs CLB produce divergent outcomes under the same seed.

Manifests are generated through the configurator (the current manifest.v2 path),
not hand-built: the engine rejects pre-v2 manifests at startup, and the project
requires every manifest to come from the configurator with --force.
"""

import subprocess
import json
import os
import tempfile
from pathlib import Path
import uuid

REPO_ROOT = Path(__file__).resolve().parents[3]

# Test constants
SEED = 12345
ROUNDS = 2000  # Enough rounds to see meaningful differences

# The three bet policies under test, as configurator --strategy_key values. Each
# produces a distinct betting pattern under the same seed and game, which is what
# the assertions below check.
BET_POLICY_STRATEGY_KEYS = {
    "flat": "flat_betting",
    "progression": "one_three_two_six",
    "clb": "clb_strategy",
}

# Fixed game for every arm (so only the bet policy varies). Count-blind, flat game
# parameters chosen to match the historical fixture this test replaced.
GAME_ARGS = [
    "--decks", "6",
    "--dealer_hits_soft_17",
    "--surrender_allowed",
    "--resplit_aces",
    "--dealer_peek_mode", "A_or_T",
    "--penetration_pct", "50",
    "--counting_key", "notcounting",
    "--play_strategy_basis", "simple_composite",
    "--seed", str(SEED),
    "--force",
]


def build_manifest(policy_id):
    """Generate a manifest for one bet policy through the configurator (manifest.v2).

    policy_id is one of the keys in BET_POLICY_STRATEGY_KEYS (flat/progression/clb).
    Returns the absolute path to the generated manifest under
    data/manifests/generated/.
    """
    strategy_key = BET_POLICY_STRATEGY_KEYS[policy_id]
    cmd = [
        "python3", "-m", "configurator.configurator_s",
        *GAME_ARGS,
        "--strategy_key", strategy_key,
    ]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src" / "python")}
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"configurator failed for {policy_id}:\n{proc.stdout}\n{proc.stderr}")
    for line in proc.stdout.splitlines():
        if line.strip().startswith("Filename:"):
            name = line.split("Filename:", 1)[1].strip()
            return REPO_ROOT / "data" / "manifests" / "generated" / name
    raise RuntimeError(f"no manifest filename in configurator output for {policy_id}:\n{proc.stdout}")


def run_simulation(manifest_path, rounds=ROUNDS):
    """Run the lite simulator with the given manifest path."""
    with tempfile.TemporaryDirectory(prefix="bjw-bet-policy-") as temp_dir:
        result_path = Path(temp_dir) / f"result_{uuid.uuid4().hex}.json"

        simulator_path = REPO_ROOT / "src" / "typescript" / "simulator_lite" / "dist" / "index.js"
        if not simulator_path.exists():
            raise FileNotFoundError(f"Simulator not found at {simulator_path}. Run 'npm run build' first.")

        result = subprocess.run(
            ["node", str(simulator_path), "--manifest", str(manifest_path),
             "--rounds", str(rounds), "--workers", "8", "--out", str(result_path)],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Simulator failed: {result.stderr}")

        return json.loads(result_path.read_text())


def test_bet_policies_produce_different_outcomes():
    """Test that different bet policies produce divergent outcomes under the same seed."""
    print(f"Running {ROUNDS} rounds with seed {SEED}...")

    # Run simulations
    flat_result = run_simulation(build_manifest("flat"))
    progression_result = run_simulation(build_manifest("progression"))
    clb_result = run_simulation(build_manifest("clb"))

    # Extract key metrics
    def extract_metrics(result):
        betting = result["betting"]
        return {
            "avgBetUnits": betting["avgBetUnits"],
            "totalBetUnits": betting["totalBetUnits"],
            "bet_units_histogram": betting["bet_units_histogram"],
            "sumNetUnits": result["summary"]["sumNetUnits"],
            "policy_mode": betting.get("policy", {}).get("mode", "count_based"),
        }

    flat_metrics = extract_metrics(flat_result)
    progression_metrics = extract_metrics(progression_result)
    clb_metrics = extract_metrics(clb_result)

    print("Results:")
    print(
        f"Flat:        avgBet={flat_metrics['avgBetUnits']:.2f}, "
        f"totalBet={flat_metrics['totalBetUnits']}, net={flat_metrics['sumNetUnits']:.1f}"
    )
    print(
        f"Progression: avgBet={progression_metrics['avgBetUnits']:.2f}, "
        f"totalBet={progression_metrics['totalBetUnits']}, net={progression_metrics['sumNetUnits']:.1f}"
    )
    print(
        f"CLB:         avgBet={clb_metrics['avgBetUnits']:.2f}, "
        f"totalBet={clb_metrics['totalBetUnits']}, net={clb_metrics['sumNetUnits']:.1f}"
    )

    # Assertions: Different policies should produce different outcomes

    # 1. Average bet units should be different
    assert (
        flat_metrics["avgBetUnits"] != progression_metrics["avgBetUnits"]
    ), "Flat and progression should have different average bet units"
    assert flat_metrics["avgBetUnits"] != clb_metrics["avgBetUnits"], \
        "Flat and CLB should have different average bet units"
    assert (
        progression_metrics["avgBetUnits"] != clb_metrics["avgBetUnits"]
    ), "Progression and CLB should have different average bet units"

    # 2. Total bet units should be different
    assert flat_metrics["totalBetUnits"] != progression_metrics["totalBetUnits"], \
        "Flat and progression should have different total bet units"
    assert flat_metrics["totalBetUnits"] != clb_metrics["totalBetUnits"], "Flat and CLB should have different total bet units"

    # 3. Bet histograms should be different
    assert (
        flat_metrics["bet_units_histogram"] != progression_metrics["bet_units_histogram"]
    ), "Flat and progression should have different bet histograms"
    assert (
        flat_metrics["bet_units_histogram"] != clb_metrics["bet_units_histogram"]
    ), "Flat and CLB should have different bet histograms"

    # 4. Policy modes should be reported correctly
    assert flat_metrics["policy_mode"] == "flat"
    assert progression_metrics["policy_mode"] == "progression"
    assert clb_metrics["policy_mode"] == "state_machine"

    # 5. Flat betting should have all units at 1
    flat_histogram = flat_metrics["bet_units_histogram"]
    assert len(flat_histogram) == 1 and "1" in flat_histogram, "Flat betting should only bet 1 unit"
    assert flat_histogram["1"] == ROUNDS, "Flat betting should bet 1 unit in all rounds"

    # 6. Progression should have multiple bet sizes (1, 3, 2, 6)
    progression_histogram = progression_metrics["bet_units_histogram"]
    assert "1" in progression_histogram, "Progression should have 1-unit bets"
    assert "3" in progression_histogram, "Progression should have 3-unit bets"
    # Note: May not have all steps depending on win/loss sequence

    print("✅ All tests passed! Different bet policies produce divergent outcomes.")


def generate_golden_sequences():
    """Generate golden file sequences for the first 30 rounds."""
    print("Generating golden sequences for first 30 rounds...")

    # Custom simulator run that captures bet sequence
    def get_bet_sequence(manifest, rounds=30):
        """Get the bet sequence from a simulation."""
        result = run_simulation(manifest, rounds)
        histogram = result["betting"]["bet_units_histogram"]

        # For now, we'll use the histogram to verify, but ideally we'd want
        # the actual sequence. This is a simplified version.
        return histogram

    flat_seq = get_bet_sequence(build_manifest("flat"), 30)
    progression_seq = get_bet_sequence(build_manifest("progression"), 30)
    clb_seq = get_bet_sequence(build_manifest("clb"), 30)

    golden_data = {
        "seed": SEED, "rounds": 30,
        "sequences": {"flat": flat_seq, "progression": progression_seq, "clb": clb_seq}
    }

    # Save golden file
    golden_file = Path(__file__).parent / "golden_bet_sequences.json"
    with open(golden_file, "w") as f:
        json.dump(golden_data, f, indent=2)

    print(f"✅ Golden sequences saved to {golden_file}")
    return golden_data


def test_golden_sequences():
    """Test that current sequences match golden file."""
    golden_file = Path(__file__).parent / "golden_bet_sequences.json"

    if not golden_file.exists():
        raise FileNotFoundError(f"Golden file not found: {golden_file}. Run with --generate-golden to create it.")

    with open(golden_file) as f:
        golden_data = json.load(f)

    print("Testing against golden sequences...")

    # Run current simulations
    current_flat = get_bet_sequence(build_manifest("flat"), 30)
    current_progression = get_bet_sequence(build_manifest("progression"), 30)
    current_clb = get_bet_sequence(build_manifest("clb"), 30)

    # Compare against golden
    assert current_flat == golden_data["sequences"]["flat"], "Flat betting sequence doesn't match golden file"
    assert current_progression == golden_data["sequences"]["progression"], "Progression sequence doesn't match golden file"
    assert current_clb == golden_data["sequences"]["clb"], "CLB sequence doesn't match golden file"

    print("✅ All sequences match golden file!")


def get_bet_sequence(manifest, rounds):
    """Helper function for golden sequence testing."""
    result = run_simulation(manifest, rounds)
    return result["betting"]["bet_units_histogram"]


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--generate-golden":
        generate_golden_sequences()
    elif len(sys.argv) > 1 and sys.argv[1] == "--test-golden":
        test_golden_sequences()
    else:
        test_bet_policies_produce_different_outcomes()
