#!/usr/bin/env python3
"""
Regression test: insurance telemetry multi-worker aggregation.

Before 2026-12-05 the two DERIVED insurance telemetry blocks,
`debug.insurance_qa` and `debug.insuranceStats`, had no entry in
AGGREGATION_RULES (src/typescript/simulator_lite/src/index.ts). The parallel
aggregator seeds its merged object from worker 0 and then only overwrites
fields that have an explicit rule; `counters.insurance_*` were summed
correctly, but both debug blocks silently retained WORKER 0's values (~1/N of
the run). That gave a drifting `effective_p` / `insuranceWinRate` and, worse,
an absolute `insuranceNetUnits` off by roughly the worker count.

The fix (recomputeInsuranceTelemetry in index.ts) recomputes both blocks from
the summed counters after the merge, using the same formulas the simulator
uses at emit time. Single-worker runs bypass the aggregator entirely (index.js
runs simulator.js directly for --workers 1), so this is a correction only in
the multi-worker case.

Asserts, on a small Hi-Lo PRNG-mode run where insurance fires above the count
threshold:
  1. In BOTH single- and 2-worker results, each derived block is internally
     consistent with the run's own counters (the emit-time formulas):
       insurance_qa.effective_p   == (payout_units/2)/bet_units
       insurance_qa.net_units     == 1.5*payout_units - bet_units
       insuranceStats.insuranceWinRate == wins/taken
       insuranceStats.insuranceNetUnits == 1.5*payout_units - bet_units
       (plus the raw bet_units/wins/payout_units/taken counts match counters)
  2. THE REGRESSION: in the 2-worker result those derived fields reflect the
     WHOLE run (equal to the summed counters), not worker 0's ~1/2 share. This
     is the assertion that fails against the pre-fix engine.
  3. Anchor: the 2-worker counters are the elementwise sum of the two
     single-worker halves (seed S, S+1), confirming the merge sums counters
     correctly and the reconstruction halves are the real two workers.

NOTE: effective_p is deliberately NOT asserted equal to wins/taken. They are
different quantities: effective_p = (payout/2)/bet is STAKE-WEIGHTED, wins/taken
is UNWEIGHTED. Under a bet spread (insure more at high count) they legitimately
differ; both are correct. Do not "fix" that gap.

Run from the worktree root:
  PYTHONPATH=src/python python3 -m pytest tests/python/integration/test_insurance_telemetry_aggregation.py -v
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
ROUNDS = 2_000_000  # even, so a 2-worker run splits into exactly ROUNDS/2 each

# Fields of each derived block and the counters they must reproduce.
CTR = ("insurance_bet_units", "insurance_payout_units", "insurance_wins", "insurance_taken")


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
    tmp = tmp_path_factory.mktemp("ins_agg")
    return {
        "single": _run_sim(tmp / "single.json", ROUNDS, SEED, workers=1),
        "multi": _run_sim(tmp / "multi.json", ROUNDS, SEED, workers=2),
        "w0": _run_sim(tmp / "w0.json", ROUNDS // 2, SEED, workers=1),
        "w1": _run_sim(tmp / "w1.json", ROUNDS // 2, SEED + 1, workers=1),
    }


def _ins(result: dict):
    c = result["counters"]
    return (
        c["insurance_bet_units"],
        c["insurance_payout_units"],
        c["insurance_wins"],
        c["insurance_taken"],
    )


def _assert_blocks_match_counters(result: dict, label: str) -> None:
    bet, payout, wins, taken = _ins(result)
    assert taken > 0, f"{label}: fixture produced no insurance bets; test is vacuous"

    net = 1.5 * payout - bet
    eff_p = (payout / 2) / bet if bet > 0 else 0.0

    qa = result["debug"]["insurance_qa"]
    st = result["debug"]["insuranceStats"]

    # Raw counts: both blocks must carry the FULL-run counters.
    assert qa["bet_units"] == bet, f"{label}: qa.bet_units={qa['bet_units']} vs counters {bet}"
    assert qa["wins"] == wins, f"{label}: qa.wins={qa['wins']} vs counters {wins}"
    assert qa["payout_units"] == payout, f"{label}: qa.payout_units={qa['payout_units']} vs counters {payout}"
    assert st["insuranceBetCount"] == taken, f"{label}: stats.insuranceBetCount={st['insuranceBetCount']} vs counters {taken}"
    assert st["insuranceWinCount"] == wins, f"{label}: stats.insuranceWinCount={st['insuranceWinCount']} vs counters {wins}"

    # Derived ratios/net: exactly the emit-time formulas, on the full run.
    assert abs(qa["net_units"] - net) < 1e-9, f"{label}: qa.net_units={qa['net_units']} vs {net}"
    assert abs(qa["stake_on_wins"] - payout / 2) < 1e-9
    assert abs(qa["effective_p"] - eff_p) < 1e-12, f"{label}: qa.effective_p={qa['effective_p']} vs {eff_p}"
    assert abs(qa["expected_ev_per_unit_at_p"] - (3 * eff_p - 1)) < 1e-12
    assert abs(st["insuranceNetUnits"] - net) < 1e-9, f"{label}: stats.insuranceNetUnits={st['insuranceNetUnits']} vs {net}"
    assert abs(st["insuranceWinRate"] - (wins / taken)) < 1e-12
    assert abs(st["grossPayoutRate"] - (payout / bet)) < 1e-12


def test_derived_blocks_single_worker(results):
    _assert_blocks_match_counters(results["single"], "single")


def test_derived_blocks_multi_worker(results):
    """The regression: pre-fix these derived fields were worker 0's ~1/2 share,
    not the summed-counters full run (net_units off by ~2x)."""
    _assert_blocks_match_counters(results["multi"], "multi")


def test_multi_worker_counters_are_per_worker_sum(results):
    """Anchor: the summed counters really are the two halves of the 2-worker
    run (seed S and S+1), so the derived-block check above is a full-run check."""
    m = _ins(results["multi"])
    recon = tuple(a + b for a, b in zip(_ins(results["w0"]), _ins(results["w1"])))
    assert m == recon, f"merged counters {m} != per-worker sum {recon}"
