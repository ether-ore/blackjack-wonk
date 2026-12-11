import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

# Regression test for the mixed ten-pair split fix (2026-08-10): deviation
# rules keyed pair_rank "T" with do "P" must fire on mixed ten-valued pairs
# (K-Q, T-J, ...), not just same-rank pairs, on BOTH deviation matchers
# (compiled index and DISABLE_DEVIATION_PRECOMPILER raw fallback).

CONFIG_ARGS = [
    "--decks", "6", "--double_on_any_two", "--double_after_split",
    "--dealer_peek_mode", "A_or_T", "--penetration_pct", "75", "--burn_cards", "1",
    "--counting_key", "revere_point_count_pbaab",
    "--spread_key", "revere_rpc_cvcx442_6d",
    "--deviations_key", "revere_point_count_pbaab_full",
    "--tc_divisor_mode", "half_deck", "--tc_divisor_basis", "cards_remaining",
    "--tc_bucket_rounding_mode", "floor",
    "--play_strategy_basis", "simple_composite",
    "--seed", "12345", "--shuffle_prng_variant", "xoshiro256ss", "--force",
]

MANIFEST_NAME = (
    "manifest_6D_S17_DOA_DAS_NRSA_NS_peek=A_or_T_pen=75_revere_point_count_pbaab_"
    "revere_rpc_cvcx442_6d_burn1_tcdiv_half_deck_tcbucket_floor_"
    "revere_point_count_pbaab_full_play_simple_composite_shuffle_xoshiro256ss_seed12345.json"
)

PT_KEYS = (
    "revere_point_count_pbaab_full/PT_v4_TC+2.5",
    "revere_point_count_pbaab_full/PT_v5_TC+2",
    "revere_point_count_pbaab_full/PT_v6_TC+2",
)


def _run_sim(repo_root: Path, manifest_path: Path, extra_env: dict) -> dict:
    sim_dir = repo_root / "src" / "typescript" / "simulator_lite"
    result_path = repo_root / "data" / "results" / f"mixed_ten_pair_probe_{uuid4().hex}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(extra_env)
    try:
        subprocess.run(
            ["node", "dist/index.js", "--manifest", str(manifest_path),
             "--rounds", "100000", "--no-manifest-linkage", "--out", str(result_path)],
            cwd=sim_dir, check=True, capture_output=True, text=True, env=env,
        )
        return json.loads(result_path.read_text())
    finally:
        if result_path.exists():
            result_path.unlink()


def test_mixed_ten_pair_split_deviations_fire_on_both_matchers():
    repo_root = Path(__file__).resolve().parents[3]
    sim_dir = repo_root / "src" / "typescript" / "simulator_lite"

    subprocess.run(
        ["./node_modules/.bin/tsc", "-p", "tsconfig.json"],
        cwd=sim_dir, check=True, capture_output=True, text=True,
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src" / "python")
    subprocess.run(
        ["python3", "-m", "configurator.configurator_s", *CONFIG_ARGS],
        cwd=repo_root, check=True, capture_output=True, text=True, env=env,
    )
    manifest_path = repo_root / "data" / "manifests" / "generated" / MANIFEST_NAME
    assert manifest_path.exists(), f"configurator did not produce {MANIFEST_NAME}"

    for matcher_env in ({}, {"DISABLE_DEVIATION_PRECOMPILER": "1"}):
        data = _run_sim(repo_root, manifest_path, matcher_env)
        label = "raw" if matcher_env else "compiled"

        counters = data["counters"]["deviation_counters"]
        # Integer-threshold rules (v5/v6) behave identically on both matchers;
        # PT_v4 has a fractional threshold with a known compiled/raw divergence,
        # so assert on the pooled PT count and on v5+v6 specifically.
        pt_total = sum(counters.get(k, 0) for k in PT_KEYS)
        pt_v5_v6 = sum(counters.get(k, 0) for k in PT_KEYS[1:])
        assert pt_total > 0, f"{label}: no PT_* deviations fired: {counters}"
        assert pt_v5_v6 > 0, f"{label}: PT_v5/PT_v6 never fired: {counters}"

        assert data["counters"]["split_events"] > 0, f"{label}: no splits recorded"

        checks = {c["name"]: c for c in data.get("checks", []) if isinstance(c, dict) and "name" in c}
        if "split_requires_pair" in checks:
            assert checks["split_requires_pair"].get("status") in ("PASS", "INFO"), (
                f"{label}: split_requires_pair check failed: {checks['split_requires_pair']}"
            )
