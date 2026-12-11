"""Unit tests for the basic-strategy ERROR-pack schema + validator.

Covers:
- schemas/errors.v1.json exists and parses as Draft 2020-12.
- Every shipping error pack under data/rules/errors/*.v1.json validates clean.
- The validator rejects the load-bearing negative cases: missing wrong_action,
  missing rules, bad `do` enum, extra top-level field (additionalProperties
  false), and the cross-field invariant (a rule `do` that does not resolve to
  the pack's wrong_action).
- DH/DS resolve to wrong_action 'D' (so a double-family error validates).
- load_errors() discovers the shipping pack(s) by key.

Run with:
  PYTHONPATH=src/python pytest tests/python/unit/test_errors_schema.py -v
"""

from __future__ import annotations

import copy
import glob
import json
from pathlib import Path

import pytest

from configurator.configurator import (
    ERRORS_SCHEMA_PATH,
    ERRORS_DIR,
    load_errors,
    validate_error_pack,
    expand_error_pack_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ERRORS_GLOB = str(REPO_ROOT / "data" / "rules" / "errors" / "**" / "*.v1.json")


def _shipping_error_files():
    return [p for p in glob.glob(ERRORS_GLOB, recursive=True) if " 2." not in p]


# ---------- schema file ----------

def test_errors_schema_exists_and_parses():
    assert ERRORS_SCHEMA_PATH.exists(), f"errors schema not found at {ERRORS_SCHEMA_PATH}"
    schema = json.loads(ERRORS_SCHEMA_PATH.read_text())
    assert schema.get("$schema", "").startswith("https://json-schema.org/draft/2020-12")
    assert schema.get("additionalProperties") is False
    for req in ("version", "key", "name", "wrong_action", "coverage_axes", "rules"):
        assert req in schema["required"]


# ---------- shipping packs validate clean ----------

def test_at_least_one_error_pack_ships():
    files = _shipping_error_files()
    assert files, "expected at least one error pack under data/rules/errors/"


@pytest.mark.parametrize("path", _shipping_error_files())
def test_shipping_error_pack_validates(path):
    doc = json.loads(Path(path).read_text())
    problems = validate_error_pack(doc, Path(path).name)
    assert problems == [], f"{path} failed schema validation: {problems}"


def test_load_errors_discovers_b0_pack():
    defs = load_errors()
    assert "stand_hard16_vT" in defs, (
        f"expected stand_hard16_vT in load_errors(); got {sorted(defs)}"
    )
    assert defs["stand_hard16_vT"]["wrong_action"] == "S"


# ---------- negative cases ----------

@pytest.fixture
def valid_pack():
    return {
        "version": "v1",
        "key": "probe",
        "name": "probe error",
        "pair_scope": "exclude_pairs",
        "hand_origin": "original_only",
        "card_count": "any",
        "wrong_action": "S",
        "coverage_axes": ["s17h17"],
        "rules": [{"when": {"player_kind": "H", "total": 16, "dealer_up": "T"}, "do": "S"}],
    }


def test_valid_pack_is_clean(valid_pack):
    assert validate_error_pack(valid_pack, "probe") == []


def test_missing_wrong_action_rejected(valid_pack):
    d = copy.deepcopy(valid_pack)
    del d["wrong_action"]
    assert validate_error_pack(d, "probe"), "missing wrong_action must be rejected"


def test_missing_rules_rejected(valid_pack):
    d = copy.deepcopy(valid_pack)
    del d["rules"]
    assert validate_error_pack(d, "probe"), "missing rules must be rejected"


def test_bad_do_enum_rejected(valid_pack):
    d = copy.deepcopy(valid_pack)
    d["rules"][0]["do"] = "X"
    assert validate_error_pack(d, "probe"), "unknown action code must be rejected"


def test_extra_top_level_field_rejected(valid_pack):
    d = copy.deepcopy(valid_pack)
    d["surprise"] = True
    assert validate_error_pack(d, "probe"), "additionalProperties:false must reject extras"


def test_wrong_action_mismatch_rejected(valid_pack):
    # Pack says wrong_action S, but the rule forces H -> cross-field invariant.
    d = copy.deepcopy(valid_pack)
    d["rules"][0]["do"] = "H"
    problems = validate_error_pack(d, "probe")
    assert any("does not resolve to the pack's wrong_action" in p for p in problems), (
        f"expected a wrong_action-mismatch problem, got {problems}"
    )


def test_card_count_lowered_into_rule_when(valid_pack):
    # card_count is inert at runtime unless lowered into when.hand_card_count*;
    # expand_error_pack_scope does that lowering.
    import copy
    two = copy.deepcopy(valid_pack); two["card_count"] = "2"
    out = expand_error_pack_scope(two)
    assert out["rules"][0]["when"]["hand_card_count"] == 2

    three = copy.deepcopy(valid_pack); three["card_count"] = "3+"
    out = expand_error_pack_scope(three)
    assert out["rules"][0]["when"]["hand_card_count_ge"] == 3

    any_cc = copy.deepcopy(valid_pack); any_cc["card_count"] = "any"
    out = expand_error_pack_scope(any_cc)
    w = out["rules"][0]["when"]
    assert "hand_card_count" not in w and "hand_card_count_ge" not in w

    absent = copy.deepcopy(valid_pack); absent.pop("card_count", None)
    out = expand_error_pack_scope(absent)
    w = out["rules"][0]["when"]
    assert "hand_card_count" not in w and "hand_card_count_ge" not in w


def test_card_count_does_not_override_explicit_rule_count(valid_pack):
    # Rule-level explicit count wins over pack-level card_count.
    import copy
    d = copy.deepcopy(valid_pack); d["card_count"] = "3+"
    d["rules"][0]["when"]["hand_card_count"] = 2
    out = expand_error_pack_scope(d)
    w = out["rules"][0]["when"]
    assert w["hand_card_count"] == 2
    assert "hand_card_count_ge" not in w


def test_expand_does_not_mutate_input(valid_pack):
    import copy
    d = copy.deepcopy(valid_pack); d["card_count"] = "3+"
    before = copy.deepcopy(d)
    expand_error_pack_scope(d)
    assert d == before, "expand_error_pack_scope must not mutate its input"


def test_schema_accepts_rule_level_hand_origin_and_pair_scope(valid_pack):
    # The engine honors when.hand_origin / when.pair_scope (rule-level override);
    # the schema must accept them in a rule's when.
    import copy
    d = copy.deepcopy(valid_pack)
    d["rules"][0]["when"]["hand_origin"] = "any"
    d["rules"][0]["when"]["pair_scope"] = "include_pairs"
    assert validate_error_pack(d, "probe") == []


def test_dh_resolves_to_double_wrong_action():
    # A double-family error: wrong_action D, rule do DH (double-else-hit).
    d = {
        "version": "v1",
        "key": "double_probe",
        "name": "double probe",
        "wrong_action": "D",
        "coverage_axes": ["doa"],
        "rules": [{"when": {"player_kind": "H", "total": 9, "dealer_up": "3"}, "do": "DH"}],
    }
    assert validate_error_pack(d, "double_probe") == [], (
        "DH should resolve to wrong_action D"
    )
