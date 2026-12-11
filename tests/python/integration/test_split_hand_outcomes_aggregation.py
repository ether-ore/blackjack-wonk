#!/usr/bin/env python3
"""
Regression test — split_hand_outcomes multi-worker aggregation.

Before 2026-08-10 the top-level `split_hand_outcomes` table had no entry in
AGGREGATION_RULES (src/typescript/simulator_lite/src/index.ts), so a
--workers N result silently carried only worker 0's table (1/N scale) while
counters.split_events was correctly summed across workers.

Asserts, on a small PRNG-mode run:
  1. Internal identity, exact, in both single- and 2-worker results:
       sum over situations of (split_hands_total - split_events)
         == counters.split_events
     (each split event turns 1 hand into 2, so extra hands == events;
     resplits land in the same situation bucket and preserve the identity)
  2. The 2-worker merged table equals the elementwise sum of the two
     per-worker tables, reconstructed exactly by two single-worker runs:
     worker i of a 2-worker run over R rounds with base seed S is
     bit-identical to a single-worker run of R/2 rounds with seed S+i
     (integer fields exact; net_units within float tolerance).

Run from the worktree root:
  PYTHONPATH=src/python python3 -m pytest tests/python/integration/test_split_hand_outcomes_aggregation.py -v
"""

import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_BIN = REPO_ROOT / "src" / "typescript" / "simulator_lite" / "dist" / "index.js"
MANIFEST = (
    REPO_ROOT
    / "data"
    / "validation"
    / "phase2_baseline"
    / "seat_policy_fixtures"
    / "v2_headsup.json"
)

SEED = 424242
ROUNDS = 200_000  # even, so a 2-worker run splits into exactly ROUNDS/2 each

INT_FIELDS = [
    "split_events",
    "split_hands_total",
    "hands_doubled",
    "hand_wins",
    "hand_losses",
    "hand_pushes",
]


def _run_sim(out: Path, rounds: int, seed: int, workers: int) -> dict:
    cmd = [
        "node", str(SIM_BIN),
        "--manifest", str(MANIFEST),
        "--rounds", str(rounds),
        "--seed", str(seed),
        "--workers", str(workers),
        "--out", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    if not SIM_BIN.exists():
        pytest.skip(f"Simulator dist not built: {SIM_BIN}")
    tmp = tmp_path_factory.mktemp("split_agg")
    return {
        "single": _run_sim(tmp / "single.json", ROUNDS, SEED, workers=1),
        "multi": _run_sim(tmp / "multi.json", ROUNDS, SEED, workers=2),
        "w0": _run_sim(tmp / "w0.json", ROUNDS // 2, SEED, workers=1),
        "w1": _run_sim(tmp / "w1.json", ROUNDS // 2, SEED + 1, workers=1),
    }


def _split_identity_gap(result: dict) -> tuple[int, int]:
    table = result["split_hand_outcomes"]
    extra_hands = sum(
        sit["split_hands_total"] - sit["split_events"] for sit in table.values()
    )
    return extra_hands, result["counters"]["split_events"]


def test_split_identity_single_worker(results):
    extra_hands, split_events = _split_identity_gap(results["single"])
    assert split_events > 0, "fixture run produced no splits; test is vacuous"
    assert extra_hands == split_events


def test_split_identity_multi_worker(results):
    """The regression: pre-fix, the merged table was worker 0's alone, so the
    per-situation sum was ~1/2 of the (correctly summed) global counter."""
    extra_hands, split_events = _split_identity_gap(results["multi"])
    assert split_events > 0, "fixture run produced no splits; test is vacuous"
    assert extra_hands == split_events


def test_multi_worker_table_equals_per_worker_sum(results):
    multi = results["multi"]["split_hand_outcomes"]
    w0 = results["w0"]["split_hand_outcomes"]
    w1 = results["w1"]["split_hand_outcomes"]

    assert set(multi.keys()) == set(w0.keys()) | set(w1.keys())

    mismatches = []
    for situation, merged in multi.items():
        a = w0.get(situation, {})
        b = w1.get(situation, {})
        for field in INT_FIELDS:
            expected = a.get(field, 0) + b.get(field, 0)
            if merged[field] != expected:
                mismatches.append(
                    f"{situation}.{field}: merged={merged[field]} expected={expected}"
                )
        expected_net = a.get("net_units", 0) + b.get("net_units", 0)
        if abs(merged["net_units"] - expected_net) > 1e-9:
            mismatches.append(
                f"{situation}.net_units: merged={merged['net_units']} expected={expected_net}"
            )
    assert mismatches == [], "\n".join(mismatches)


def test_multi_worker_counters_match_per_worker_sum(results):
    """Sanity anchor: the global counter itself is the per-worker sum, so the
    per-worker reconstruction runs really are the two halves of the 2-worker run."""
    merged = results["multi"]["counters"]["split_events"]
    reconstructed = (
        results["w0"]["counters"]["split_events"]
        + results["w1"]["counters"]["split_events"]
    )
    assert merged == reconstructed
