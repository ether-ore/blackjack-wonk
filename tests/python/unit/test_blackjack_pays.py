"""--blackjack_pays flag: payout block, filename token, policy invariance.

v7c config-layer change (2026-07-28). The payout ratio must reach
manifest.payouts.blackjack, stamp a BJ65 filename token when non-default,
and never change play-policy resolution (basic strategy is
payout-invariant).
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GEN = REPO / "data" / "manifests" / "generated"
TEST_SEED = "999111"

BASE = [
    sys.executable, "-m", "configurator.configurator_s",
    "--decks", "6", "--dealer_peek_mode", "A_or_T",
    "--penetration_pct", "75", "--burn_cards", "0", "--max_splits", "4",
    "--play_strategy_basis", "simple_composite",
    "--counting_key", "hilo", "--spread_key", "hilo_1_to_12",
    "--tc_divisor_mode", "half_deck", "--tc_divisor_basis",
    "cards_remaining", "--double_on_any_two", "--double_after_split",
    "--surrender_allowed", "--force", "--seed", TEST_SEED,
]


def _build(extra):
    env = {"PYTHONPATH": str(REPO / "src" / "python")}
    import os
    env = {**os.environ, **env}
    r = subprocess.run(BASE + extra, cwd=REPO, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    line = next(l for l in r.stdout.splitlines() if "Filename:" in l)
    return GEN / line.split("Filename:", 1)[1].strip()


def test_default_is_three_two_no_token():
    p = _build([])
    try:
        m = json.loads(p.read_text())
        assert m["payouts"]["blackjack"] == 1.5
        assert "BJ65" not in p.name
    finally:
        p.unlink(missing_ok=True)


def test_six_five_payout_token_and_policy_invariance():
    p32 = _build([])
    p65 = _build(["--blackjack_pays", "1.2"])
    try:
        m32 = json.loads(p32.read_text())
        m65 = json.loads(p65.read_text())
        assert m65["payouts"]["blackjack"] == 1.2
        assert "BJ65" in p65.name and p65.name != p32.name
        # play policy resolution is payout-invariant
        assert m65["policies"]["play_policy"] == m32["policies"]["play_policy"]
        # only payouts (+ provenance fields) differ
        assert m65["environment"]["ruleset"] == m32["environment"]["ruleset"]
    finally:
        p32.unlink(missing_ok=True)
        p65.unlink(missing_ok=True)
