#!/usr/bin/env python3
"""
Comprehensive test for Hi-Lo and KO manifests with both Kelly and count-based betting.

This test runs long multi-worker simulations only when RUN_LONG_SIM_TESTS=1.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_DIR = REPO_ROOT / "data" / "manifests" / "generated"
RESULTS_DIR = REPO_ROOT / "data" / "results"
SIMULATOR_PATH = REPO_ROOT / "src" / "typescript" / "simulator_lite" / "dist" / "index.js"


def _require_long_sim_config() -> tuple[int, int]:
    rounds = int(os.getenv("SIM_ROUNDS", "100000000"))
    workers = int(os.getenv("SIM_WORKERS", "8"))

    if rounds < 100_000_000:
        raise ValueError("SIM_ROUNDS must be >= 100000000")
    if workers < 2:
        raise ValueError("SIM_WORKERS must be >= 2 for multi-worker runs")

    return rounds, workers


def _generate_manifest(args: list[str], label: str) -> Path:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src" / "python")

    cmd = [
        sys.executable,
        "-m",
        "configurator.configurator_s",
        *args,
        "--force",
    ]

    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Configurator failed for {label}:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )

    filename = None
    for line in result.stdout.splitlines():
        if line.startswith("Filename: "):
            filename = line.split("Filename: ", 1)[1].strip()
            break

    if not filename:
        raise RuntimeError(f"Configurator did not report output filename for {label}")

    return MANIFEST_DIR / filename


def create_hilo_count_manifest() -> Path:
    return _generate_manifest(
        [
            "--decks", "6",
            "--double_on_any_two",
            "--double_after_split",
            "--dealer_peek_mode", "A_or_T",
            "--penetration_pct", "75",
            "--counting_key", "hilo",
            "--spread_key", "hilo_1_to_12_common",
            "--seed", "12345",
        ],
        "Hi-Lo Count-Based",
    )


def create_hilo_kelly_manifest() -> Path:
    return _generate_manifest(
        [
            "--decks", "6",
            "--double_on_any_two",
            "--double_after_split",
            "--dealer_peek_mode", "A_or_T",
            "--penetration_pct", "75",
            "--counting_key", "hilo",
            "--kelly_key", "kelly_half",
            "--seed", "12345",
        ],
        "Hi-Lo Kelly",
    )


def create_ko_count_manifest() -> Path:
    return _generate_manifest(
        [
            "--decks", "6",
            "--double_on_any_two",
            "--double_after_split",
            "--dealer_peek_mode", "A_or_T",
            "--penetration_pct", "75",
            "--counting_key", "ko",
            "--spread_key", "ko_1_to_12_common",
            "--seed", "12345",
        ],
        "KO Count-Based",
    )


def create_ko_kelly_manifest() -> Path:
    return _generate_manifest(
        [
            "--decks", "6",
            "--double_on_any_two",
            "--double_after_split",
            "--dealer_peek_mode", "A_or_T",
            "--penetration_pct", "75",
            "--counting_key", "ko",
            "--kelly_key", "kelly_half_ko",
            "--seed", "12345",
        ],
        "KO Kelly",
    )


def run_simulation_with_manifest(manifest_path: Path, rounds: int, workers: int) -> dict:
    if not SIMULATOR_PATH.exists():
        raise FileNotFoundError(f"Simulator not found at {SIMULATOR_PATH}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"test_{manifest_path.stem}_{rounds}_w{workers}.json"

    cmd = [
        "node",
        str(SIMULATOR_PATH),
        "--manifest",
        str(manifest_path),
        "--rounds",
        str(rounds),
        "--workers",
        str(workers),
        "--out",
        str(result_path),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Simulator failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")

    with result_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_manifest(name: str, manifest_path: Path, rounds: int, workers: int) -> bool:
    print(f"\nTesting {name}...")

    try:
        result = run_simulation_with_manifest(manifest_path, rounds=rounds, workers=workers)

        betting = result["betting"]
        summary = result["summary"]

        print("Simulation completed successfully")
        print(f"Average bet units: {betting['avgBetUnits']:.2f}")
        print(f"Total bet units: {betting['totalBetUnits']}")
        print(f"Net units: {summary['sumNetUnits']:.1f}")
        print(f"Policy mode: {betting.get('policy', {}).get('mode', 'count_based')}")

        histogram = betting["bet_units_histogram"]
        max_bet_units = max(int(k) for k in histogram.keys())
        min_bet_units = min(int(k) for k in histogram.keys())

        print(f"Bet range: {min_bet_units} to {max_bet_units} units")
        print(f"Bet histogram: {histogram}")

        if "hilo" in name.lower() and "count" in name.lower():
            if "12" in histogram and int(histogram["12"]) > 200:
                print(f"Warning: Many high bets ({histogram['12']} at 12 units) - check for inverted betting")
            else:
                print("Betting pattern looks reasonable")

        return True

    except Exception as e:
        print(f"Failed: {e}")
        return False


def main() -> bool:
    print("Testing manifests for Hi-Lo and KO (Kelly + count-based)")

    if os.getenv("RUN_LONG_SIM_TESTS") != "1":
        print("SKIP: set RUN_LONG_SIM_TESTS=1 to run 100M+ round multi-worker simulations")
        return True

    rounds, workers = _require_long_sim_config()

    manifests = {
        "Hi-Lo Count-Based": create_hilo_count_manifest(),
        "Hi-Lo Kelly": create_hilo_kelly_manifest(),
        "KO Count-Based": create_ko_count_manifest(),
        "KO Kelly": create_ko_kelly_manifest(),
    }

    passed = 0
    total = len(manifests)

    for name, manifest_path in manifests.items():
        if run_manifest(name, manifest_path, rounds=rounds, workers=workers):
            passed += 1

    print("\nTEST SUMMARY")
    print(f"Passed: {passed}/{total}")

    if passed == total:
        print("All manifest tests passed")
        return True

    print(f"{total - passed} manifest test(s) failed")
    return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
