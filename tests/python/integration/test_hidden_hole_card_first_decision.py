import json
import subprocess
from pathlib import Path
from uuid import uuid4


def test_first_decision_ignores_hidden_dealer_hole_card():
    repo_root = Path(__file__).resolve().parents[3]
    sim_dir = repo_root / "src" / "typescript" / "simulator_lite"
    manifest_path = repo_root / "tests" / "fixtures" / "support" / "manifests" / "hidden_hole_card_first_decision_manifest.json"
    result_path = repo_root / "data" / "results" / f"hidden_hole_card_probe_{uuid4().hex}.json"

    result_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(
            ["./node_modules/.bin/tsc", "-p", "tsconfig.json"],
            cwd=sim_dir,
            check=True,
            capture_output=True,
            text=True,
        )

        subprocess.run(
            ["node", "dist/index.js", "--manifest", str(manifest_path), "--rounds", "1",
             "--no-manifest-linkage", "--out", str(result_path)],
            cwd=sim_dir,
            check=True,
            capture_output=True,
            text=True,
        )

        data = json.loads(result_path.read_text())
        # Round-robin deal off binary_6D.bin shoe 0: player 6,3 (hard 9),
        # dealer up J, hole card 7 — the only counted rank in this fixture.
        # Visible RC is 0, so the authored policy hits; the H9-vs-T stand
        # deviation (rc_ge 1) can only fire if the hole card leaks into the
        # count before the first decision.
        first_decision = data["actions_by_state_upcard_first"]["H9vT"]

        assert first_decision["hit"] == 1
        assert first_decision["stand"] == 0
        assert first_decision["double"] == 0
        assert data["counters"]["deviations_applied"] == 0
    finally:
        if result_path.exists():
            result_path.unlink()
