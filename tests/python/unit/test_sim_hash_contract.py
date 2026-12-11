"""sim_hash must be a reproducible content hash of simulation-affecting fields.

Regression coverage for a defect found 2026-08-11: 52 of 55 committed
manifests carried a sim_hash that was not reproducible from the manifest on
disk, and `observer_count` was written to manifests but never hashed. Nothing
tested the hash's contract, so both went unnoticed.

The three properties below are what downstream provenance gates rely on --
notably the v9.1 exposure analyzer, which asserts
`result.sim_hash == committed_manifest.sim_hash` to prove a run used the
pinned artifact.
"""
import copy

from configurator.configurator import (
    SIM_HASH_EXCLUDED_FIELDS,
    compute_sim_hash,
)


def _manifest():
    return {
        "manifest_version": "2026-04-table-geometry",
        "generated_at": "2026-08-11T00:00:00Z",
        "environment": {"ruleset": {"decks": 6, "dealer_hits_soft_17": False}},
        "counting": {"key": "zen_count"},
        "betting": {"policy": {"key": "zen_cvcx442_6d"}},
        "policies": {"play_policy": {"cells": {"H16": "S"}}},
        "manifest_id": "some_long_derived_label",
        "sim_hash": "stale value that must not feed the digest",
    }


def test_hash_is_reproducible_from_a_finished_manifest():
    """The digest must recompute from the manifest as written to disk.

    This is the property the analyzer gate depends on. It failed before the
    fix because the hash was taken mid-build, over whichever keys happened
    to exist at that moment.
    """
    m = _manifest()
    m["sim_hash"] = compute_sim_hash(m)
    assert compute_sim_hash(m) == m["sim_hash"]


def test_excluded_fields_do_not_affect_the_hash():
    """generated_at, sim_hash and manifest_id are not configuration."""
    a = _manifest()
    digest = compute_sim_hash(a)

    b = copy.deepcopy(a)
    b["generated_at"] = "2099-01-01T00:00:00Z"
    b["manifest_id"] = "a_completely_different_label"
    b["sim_hash"] = "0" * 64
    assert compute_sim_hash(b) == digest

    # ...and the exclusion set is the documented one.
    assert set(SIM_HASH_EXCLUDED_FIELDS) == {
        "generated_at",
        "sim_hash",
        "manifest_id",
    }


def test_observer_count_changes_the_hash():
    """observer_count selects the exposure observer and is simulation-affecting.

    It is attached by configurator_s AFTER build_manifest() computes the
    hash, so that call site must recompute. Before the fix, two manifests
    differing only in their observer hashed identically.
    """
    base = _manifest()
    base_digest = compute_sim_hash(base)

    with_obs = copy.deepcopy(base)
    with_obs["observer_count"] = {"key": "hilo", "balanced": True}
    assert compute_sim_hash(with_obs) != base_digest

    other_obs = copy.deepcopy(base)
    other_obs["observer_count"] = {"key": "ko", "balanced": False}
    assert compute_sim_hash(other_obs) != compute_sim_hash(with_obs)


def test_simulation_affecting_changes_are_covered():
    """A change to any real config field must move the digest."""
    base = _manifest()
    base_digest = compute_sim_hash(base)

    for path, value in (
        (("environment", "ruleset", "decks"), 8),
        (("environment", "ruleset", "dealer_hits_soft_17"), True),
        (("counting", "key"), "hilo"),
        (("betting", "policy", "key"), "flat_1u"),
        (("policies", "play_policy", "cells", "H16"), "H"),
    ):
        m = copy.deepcopy(base)
        node = m
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
        assert compute_sim_hash(m) != base_digest, f"{path} did not move the digest"


def test_hash_recomputes_from_disk_bytes_via_json_round_trip():
    """The digest must survive a JSON write/read round trip.

    Regression coverage for the defect diagnosed 2026-09-06: the simulator's
    post-run linkage writer used to JSON.parse/stringify the whole manifest
    back in place, which (a) attached meta.last_result_* fields and (b)
    retyped Python's integral floats (unit_size 1.0 -> 1), so the on-disk
    file no longer reproduced its embedded sim_hash. The writer now uses a
    sidecar and never touches the manifest; this test pins the read-from-disk
    property for the Python side of the contract.
    """
    import json

    m = _manifest()
    # Integral floats are exactly the values the old JS rewrite retyped.
    m["betting"]["unit_size"] = 1.0
    m["payouts"] = {"normal": 1.0, "insurance": 2.0}
    m["sim_hash"] = compute_sim_hash(m)

    reloaded = json.loads(json.dumps(m, ensure_ascii=False))
    assert compute_sim_hash(reloaded) == m["sim_hash"]


def test_meta_is_covered_so_in_place_linkage_would_break_the_contract():
    """meta is deliberately NOT excluded from the digest.

    Post-run bookkeeping (last_result_*) must live in the .lastrun.json
    sidecar, never in the manifest: writing it into meta changes the digest,
    which is exactly the loud failure we want if an in-place writer ever
    comes back.
    """
    base = _manifest()
    base["meta"] = {"provenance": {"counting_key": "zen_count"}}
    digest = compute_sim_hash(base)

    mutated = copy.deepcopy(base)
    mutated["meta"]["last_result_path"] = "data/results/whatever.json"
    assert compute_sim_hash(mutated) != digest
