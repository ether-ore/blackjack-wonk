"""Unit tests for the play-policy schema validators.

Covers:
- play_policy_author.v1.json correctly accepts every shipping primary
  policy file (data/rules/policy/*.play_policy.v1.json).
- play_policy_seat_style.v1.json correctly accepts every shipping
  seat-style file (data/rules/policy/seat_styles/*.play_policy.v1.json).
- The seat-style schema rejects the load-bearing negative cases:
  missing count_blind, count_blind: false, lowercase rules_code,
  hyphen in rules_code, and extra top-level fields.
- The primary schema continues to reject those same kinds of breakage.
- The Python wrapper functions (validate_author_play_doc /
  validate_seat_style_play_doc) return empty lists for clean docs and
  list-of-strings for failures — matching the contract callers rely on.
- End-to-end: resolve_seat_style_policy rejects a tampered seat-style
  document, proving the schema validator is wired into the configurator's
  manifest-build path.

Run with:
  PYTHONPATH=src/python pytest tests/python/unit/test_play_policy_schemas.py -v
"""

from __future__ import annotations

import copy
import glob
import json
from pathlib import Path

import pytest

from configurator.configurator import (
    PLAY_POLICY_AUTHOR_SCHEMA_PATH,
    PLAY_POLICY_SEAT_STYLE_SCHEMA_PATH,
    SEAT_STYLES_DIR,
    _get_play_policy_author_validator,
    _get_play_policy_seat_style_validator,
    resolve_seat_style_policy,
    validate_author_play_doc,
    validate_seat_style_play_doc,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
PRIMARY_POLICY_GLOB = str(REPO_ROOT / "data" / "rules" / "policy" / "*.play_policy.v1.json")
SEAT_STYLE_POLICY_GLOB = str(REPO_ROOT / "data" / "rules" / "policy" / "seat_styles" / "*.play_policy.v1.json")


# ---------- schema files exist and parse ----------

def test_primary_schema_file_exists_and_parses():
    assert PLAY_POLICY_AUTHOR_SCHEMA_PATH.exists(), (
        f"primary author schema not found at {PLAY_POLICY_AUTHOR_SCHEMA_PATH}"
    )
    schema = json.loads(PLAY_POLICY_AUTHOR_SCHEMA_PATH.read_text())
    assert schema.get("$schema", "").startswith("https://json-schema.org/draft/2020-12")
    assert "rules_code" in schema["properties"]


def test_seat_style_schema_file_exists_and_parses():
    assert PLAY_POLICY_SEAT_STYLE_SCHEMA_PATH.exists(), (
        f"seat-style schema not found at {PLAY_POLICY_SEAT_STYLE_SCHEMA_PATH}"
    )
    schema = json.loads(PLAY_POLICY_SEAT_STYLE_SCHEMA_PATH.read_text())
    assert schema.get("$schema", "").startswith("https://json-schema.org/draft/2020-12")
    # Strict superset: required adds count_blind on top of the author schema
    assert "count_blind" in schema["required"]
    # The required const is True, expressing the Phase 2 rule directly
    assert schema["properties"]["count_blind"] == {"const": True}


# ---------- validators are cached singletons ----------

def test_validators_are_cached():
    """Lazily-built validators should be returned by reference on second call."""
    a1 = _get_play_policy_author_validator()
    a2 = _get_play_policy_author_validator()
    assert a1 is a2

    s1 = _get_play_policy_seat_style_validator()
    s2 = _get_play_policy_seat_style_validator()
    assert s1 is s2

    # And the two validators are distinct objects
    assert a1 is not s1


# ---------- shipping primary files all validate ----------

def test_all_shipping_primary_policies_validate_under_author_schema():
    """Every data/rules/policy/*.play_policy.v1.json file must pass the
    primary author schema. If a future authoring change breaks one of
    them, this test catches it before runtime."""
    paths = sorted(glob.glob(PRIMARY_POLICY_GLOB))
    assert paths, "no primary play policies discovered (sanity)"
    for path in paths:
        doc = json.loads(Path(path).read_text())
        problems = validate_author_play_doc(doc, Path(path).name)
        assert problems == [], (
            f"primary policy {path} unexpectedly failed schema validation: {problems}"
        )


# ---------- shipping seat-style files all validate ----------

def test_all_shipping_seat_style_policies_validate_under_seat_style_schema():
    paths = sorted(glob.glob(SEAT_STYLE_POLICY_GLOB))
    assert paths, "no seat-style play policies discovered (sanity)"
    for path in paths:
        doc = json.loads(Path(path).read_text())
        problems = validate_seat_style_play_doc(doc, Path(path).name)
        assert problems == [], (
            f"seat-style policy {path} unexpectedly failed schema validation: {problems}"
        )


# ---------- seat-style files must NOT validate under the primary schema ----------

def test_seat_style_files_rejected_by_primary_schema():
    """Seat-style files have additional fields (count_blind, name, etc.)
    and underscore-bearing rules_code values. They MUST be rejected by
    the primary schema — otherwise the strict-superset contract would be
    a lie and a misnamed file could slip through to the wrong loader."""
    paths = sorted(glob.glob(SEAT_STYLE_POLICY_GLOB))
    assert paths
    for path in paths:
        doc = json.loads(Path(path).read_text())
        problems = validate_author_play_doc(doc, Path(path).name)
        assert problems, (
            f"seat-style policy {path} unexpectedly passed the primary schema; "
            f"the strict-superset contract is broken"
        )


# ---------- positive minimal example ----------

MINIMAL_VALID_PRIMARY = {
    "version": "v1",
    "rules_code": "TESTPRIMARY",
    "rules": [
        {"do": "H", "when": {"player_kind": "H", "total": 5, "dealer_up": "2"}}
    ],
}

MINIMAL_VALID_SEAT_STYLE = {
    "version": "v1",
    "rules_code": "SEAT_STYLE_TEST",
    "count_blind": True,
    "rules": [
        {"do": "H", "when": {"player_kind": "H", "total": 5, "dealer_up": "2"}}
    ],
}


def test_minimal_primary_example_passes():
    assert validate_author_play_doc(MINIMAL_VALID_PRIMARY, "minimal_primary") == []


def test_minimal_seat_style_example_passes():
    assert validate_seat_style_play_doc(MINIMAL_VALID_SEAT_STYLE, "minimal_seat_style") == []


# ---------- seat-style negative cases ----------

@pytest.mark.parametrize(
    "label,mutation,expected_substring",
    [
        ("missing count_blind",
         lambda d: d.pop("count_blind"),
         "count_blind"),
        ("count_blind: false",
         lambda d: d.update(count_blind=False),
         "True"),
        ("count_blind: 'true' (string)",
         lambda d: d.update(count_blind="true"),
         "True"),
        ("lowercase rules_code",
         lambda d: d.update(rules_code="lower_case"),
         "rules_code"),
        ("hyphen in rules_code",
         lambda d: d.update(rules_code="BAD-CODE"),
         "rules_code"),
        ("space in rules_code",
         lambda d: d.update(rules_code="HAS SPACE"),
         "rules_code"),
        ("unknown top-level field",
         lambda d: d.update(unexpected_field=1),
         "unexpected_field"),
        ("invalid action in rule",
         lambda d: d["rules"].__setitem__(0, {"do": "X", "when": {"player_kind": "H", "total": 5, "dealer_up": "2"}}),
         "X"),
        ("invalid player_kind",
         lambda d: d["rules"].__setitem__(0, {"do": "H", "when": {"player_kind": "Q", "total": 5, "dealer_up": "2"}}),
         "Q"),
        ("invalid dealer_up",
         lambda d: d["rules"].__setitem__(0, {"do": "H", "when": {"player_kind": "H", "total": 5, "dealer_up": "Z"}}),
         "Z"),
        ("rule missing 'when'",
         lambda d: d["rules"].__setitem__(0, {"do": "H"}),
         "when"),
        ("rule missing 'do'",
         lambda d: d["rules"].__setitem__(0, {"when": {"player_kind": "H", "total": 5, "dealer_up": "2"}}),
         "do"),
    ],
)
def test_seat_style_schema_rejects_negative_cases(label, mutation, expected_substring):
    doc = copy.deepcopy(MINIMAL_VALID_SEAT_STYLE)
    mutation(doc)
    problems = validate_seat_style_play_doc(doc, label)
    assert problems, f"expected validation failure for {label}, got none"
    joined = " ".join(problems)
    # The substring may appear in the error message OR in a path component;
    # checking lowercase comparison covers both — schema-error prose is verbose.
    assert expected_substring.lower() in joined.lower() or any(
        expected_substring in p for p in problems
    ), f"for {label}: expected '{expected_substring}' somewhere in {problems!r}"


# ---------- primary schema negative cases ----------

@pytest.mark.parametrize(
    "label,mutation,expected_substring",
    [
        ("missing rules_code",
         lambda d: d.pop("rules_code"),
         "rules_code"),
        ("missing version",
         lambda d: d.pop("version"),
         "version"),
        ("version v0",
         lambda d: d.update(version="v0"),
         "v1"),
        ("lowercase rules_code",
         lambda d: d.update(rules_code="lower"),
         "rules_code"),
        ("rules_code with underscore (NOT allowed for primary)",
         lambda d: d.update(rules_code="HAS_UNDERSCORE"),
         "rules_code"),
        ("count_blind set on primary (extra field)",
         lambda d: d.update(count_blind=True),
         "count_blind"),
        ("name set on primary (extra field)",
         lambda d: d.update(name="should not be allowed"),
         "name"),
        ("empty rules array",
         lambda d: d.update(rules=[]),
         "rules"),
    ],
)
def test_primary_schema_rejects_negative_cases(label, mutation, expected_substring):
    doc = copy.deepcopy(MINIMAL_VALID_PRIMARY)
    mutation(doc)
    problems = validate_author_play_doc(doc, label)
    assert problems, f"expected primary-schema validation failure for {label}, got none"
    joined = " ".join(problems)
    assert expected_substring.lower() in joined.lower() or any(
        expected_substring in p for p in problems
    ), f"for {label}: expected '{expected_substring}' somewhere in {problems!r}"


# ---------- Python wrapper contract ----------

def test_wrappers_return_empty_list_for_clean_docs():
    assert validate_author_play_doc(MINIMAL_VALID_PRIMARY, "x") == []
    assert validate_seat_style_play_doc(MINIMAL_VALID_SEAT_STYLE, "x") == []


def test_wrappers_return_list_of_strings_for_failures():
    bad_primary = copy.deepcopy(MINIMAL_VALID_PRIMARY)
    bad_primary.pop("rules_code")
    out = validate_author_play_doc(bad_primary, "bad")
    assert isinstance(out, list)
    assert all(isinstance(p, str) for p in out)
    assert out  # not empty

    bad_seat = copy.deepcopy(MINIMAL_VALID_SEAT_STYLE)
    bad_seat.pop("count_blind")
    out2 = validate_seat_style_play_doc(bad_seat, "bad_seat")
    assert isinstance(out2, list)
    assert all(isinstance(p, str) for p in out2)
    assert out2


def test_wrappers_handle_non_dict_root():
    assert validate_author_play_doc("a string, not a dict", "x") == ["root is not an object"]
    assert validate_seat_style_play_doc(["a list, not a dict"], "x") == ["root is not an object"]
    assert validate_author_play_doc(None, "x") == ["root is not an object"]


# ---------- end-to-end: configurator wiring catches a tampered seat-style file ----------

def test_resolve_seat_style_policy_rejects_tampered_file(tmp_path, monkeypatch):
    """If a seat-style file on disk has count_blind: false, the
    configurator's seat-policy resolver must refuse to embed it. This is
    the integration check that the schema validator is wired into the
    manifest-build path, not just available as a function."""
    # Author a tampered seat-style file. We can't write into the repo's
    # data dir, but we CAN monkey-patch SEAT_STYLES_DIR to point at our
    # tmp dir. resolve_seat_style_policy reads via _seat_style_path
    # which uses the module-level constant.
    bad_dir = tmp_path / "seat_styles"
    bad_dir.mkdir()
    tampered = {
        "version": "v1",
        "rules_code": "SEAT_STYLE_TAMPERED",
        "name": "Tampered",
        "count_blind": False,  # the violation
        "rules": [
            {"do": "H", "when": {"player_kind": "H", "total": 5, "dealer_up": "2"}}
        ],
    }
    bad_path = bad_dir / "tampered.play_policy.v1.json"
    bad_path.write_text(json.dumps(tampered))

    # Patch the module constant + helpers that look there.
    import configurator.configurator as cfg_mod
    monkeypatch.setattr(cfg_mod, "SEAT_STYLES_DIR", bad_dir)
    monkeypatch.setattr(
        cfg_mod,
        "_seat_style_path",
        lambda key: bad_dir / f"{key}.play_policy.v1.json",
    )
    monkeypatch.setattr(
        cfg_mod,
        "discover_authored_seat_styles",
        lambda: {"tampered": bad_path},
    )

    opts = {"play_strategy_basis": "simple_composite"}
    bucketing = {"name": "RC", "range": {"min": -10, "max": 10}}
    with pytest.raises(ValueError) as excinfo:
        resolve_seat_style_policy("tampered", opts, bucketing=bucketing)
    msg = str(excinfo.value)
    assert "tampered.play_policy.v1.json" in msg
    assert "schema validation" in msg or "count_blind" in msg.lower()
