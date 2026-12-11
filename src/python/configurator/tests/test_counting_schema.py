#!/usr/bin/env python3
"""
Validate counting authoring files against their versioned schemas and lints.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from jsonschema import Draft202012Validator

TESTS_DIR = Path(__file__).parent
SCHEMA_DIR = TESTS_DIR.parent / "schemas"
COUNTING_DIR = Path(__file__).resolve().parents[4] / "data" / "rules" / "counting"
VALIDATE_RULES_PATH = TESTS_DIR.parent / "tools" / "validate_rules.py"


def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def load_validate_rules_module():
    spec = importlib.util.spec_from_file_location("validate_rules", VALIDATE_RULES_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def iter_counting_docs():
    for path in sorted(COUNTING_DIR.glob("*.json")):
        yield path, load_json(path)


def test_all_counting_files_validate_against_versioned_schema():
    schema_cache = {}
    failures = []

    for path, doc in iter_counting_docs():
        version = doc.get("version", "v1")
        schema = schema_cache.get(version)
        if schema is None:
            schema = load_json(SCHEMA_DIR / f"counting.{version}.json")
            schema_cache[version] = schema
        validator = Draft202012Validator(schema)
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


def test_all_counting_files_pass_light_lints():
    validate_rules = load_validate_rules_module()
    failures = []

    for path, doc in iter_counting_docs():
        errors = validate_rules.lint_counting(doc)
        if errors:
            failures.append((path.name, errors))

    assert not failures, failures
