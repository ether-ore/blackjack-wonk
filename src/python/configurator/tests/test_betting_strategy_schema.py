#!/usr/bin/env python3
"""
Validate betting strategy authoring files against the current schema and lints.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).parent.parent / "schemas" / "betting_strategy.v1.json"
POLICY_DIR = Path(__file__).resolve().parents[4] / "data" / "rules" / "betting" / "policy"
VALIDATE_RULES_PATH = Path(__file__).parent.parent / "tools" / "validate_rules.py"


def load_validate_rules_module():
    spec = importlib.util.spec_from_file_location("validate_rules", VALIDATE_RULES_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def load_schema():
    with open(SCHEMA_PATH, "r") as f:
        return json.load(f)


def iter_policy_docs():
    for path in sorted(POLICY_DIR.glob("*.json")):
        with open(path, "r") as f:
            yield path, json.load(f)


def test_all_betting_policy_files_validate_against_schema():
    validator = Draft202012Validator(load_schema())
    failures = []

    for path, doc in iter_policy_docs():
        errors = sorted(validator.iter_errors(doc), key=lambda err: list(err.absolute_path))
        if errors:
            failures.append(
                (
                    path.name,
                    [
                        (
                            ".".join(map(str, err.absolute_path)) or "<root>",
                            err.message,
                        )
                        for err in errors
                    ],
                )
            )

    assert not failures, failures


def test_all_betting_policy_files_pass_light_lints():
    validate_rules = load_validate_rules_module()
    failures = []

    for path, doc in iter_policy_docs():
        errors = validate_rules.lint_strategy(doc)
        if errors:
            failures.append((path.name, errors))

    assert not failures, failures
