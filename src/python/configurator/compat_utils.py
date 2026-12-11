"""
compat_utils.py — Shared helpers for reading deviation allowlists from compat.v1.json.

This is the sole reader contract for allowed-deviations logic. All code that needs
to know which deviation keys are valid for a given counting system must call
get_allowed_deviations() rather than reading compat directly.
"""


def get_allowed_deviations(compat: dict, counting_key: str) -> set:
    """Return the set of deviation keys allowed for the given counting system.

    Merges:
      - the per-system 'deviations' list from compat['allowed'][counting_key]
      - the top-level 'all_systems_deviations' list (packs valid for any system,
        e.g. compositional/unconditional packs like rule_of_45, dr_pepper)

    Handles both list and dict shapes of the per-system deviations field
    (compat.v1.json has historically supported both forms).
    """
    allowed: set = set()

    # Per-system deviations
    system_block = (compat.get("allowed") or {}).get(counting_key) or {}
    dev_block = system_block.get("deviations") or []
    if isinstance(dev_block, dict):
        for v in dev_block.values():
            if isinstance(v, list):
                allowed.update(v)
    elif isinstance(dev_block, list):
        allowed.update(dev_block)

    # Cross-system deviations (compositional / unconditional packs)
    all_systems = compat.get("all_systems_deviations") or []
    if isinstance(all_systems, list):
        allowed.update(all_systems)

    return allowed


def compute_canonical_stack_id(pack_list: list) -> str:
    """Return the canonical stack ID for a list of deviation pack dicts.

    Packs are sorted by priority ascending (the evaluation order).
    Keys are joined with '+'.  Single-pack case returns the key alone (no '+').
    """
    sorted_packs = canonicalize_stack_packs(pack_list)
    return "+".join(p["key"] for p in sorted_packs)


def canonicalize_stack_packs(pack_list: list) -> list:
    """Return packs sorted into canonical evaluation order.

    This must be used before persisting `policies.deviation_stack` or
    `deviation_stack_keys` so manifest content, sim_hash, and manifest_id all
    describe the same stack ordering.
    """
    return sorted(pack_list, key=lambda p: (p.get("priority") or 0))


def validate_stack_priorities(pack_list: list) -> None:
    """Raise ValueError if any two packs in the list share the same priority."""
    seen: dict = {}
    for pack in pack_list:
        pri = pack.get("priority") or 0
        key = pack.get("key", "<unknown>")
        if pri in seen:
            raise ValueError(
                f"Deviation stack has duplicate priority {pri}: "
                f"'{seen[pri]}' and '{key}'. All packs must have distinct priorities."
            )
        seen[pri] = key
