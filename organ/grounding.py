"""Shared grounding predicates for copy gate, hybrid repair and contract.

One implementation of the typo/edit-distance tolerance is used everywhere a
proposed value is compared with the user's own words. Keeping these rules in
one module stops the copy gate and hybrid slot repair from accepting different
spellings of the same value.
"""

from __future__ import annotations


def edit_distance(a, b):
    """Levenshtein distance, two-row dynamic programming."""
    a = str(a).lower()
    b = str(b).lower()
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_within(a, b, k):
    """True when ``a`` and ``b`` are within ``k`` edit operations."""
    a = str(a).lower()
    b = str(b).lower()
    if a == b:
        return True
    if abs(len(a) - len(b)) > k:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        if min(cur) > k:
            return False
        prev = cur
    return prev[-1] <= k


def swap_within(a, b):
    """True for one adjacent transposition (``waht`` <-> ``what``)."""
    a = str(a).lower()
    b = str(b).lower()
    if len(a) != len(b):
        return False
    return any(a[:i] + a[i + 1] + a[i] + a[i + 2:] == b
               for i in range(len(a) - 1))


def close_within(a, b, k=None):
    """Typo tolerance shared by the gate and the contract.

    Digits and numeric-looking tokens are never repair candidates: changing a
    digit invents a different quantity, time or date. Alpha tokens may differ
    by an adjacent transposition or by ``k`` edits (1, or 2 for long words).
    """
    a = str(a).lower()
    b = str(b).lower()
    if a == b:
        return True
    if any(ch.isdigit() for ch in a) or any(ch.isdigit() for ch in b):
        return False
    if swap_within(a, b):
        return True
    if k is None:
        k = 2 if len(a) >= 6 else 1
    return edit_within(a, b, k)


def value_passes_gate(value, slot_kind, low, toks):
    """Would the copy gate accept this proposed slot value as written?

    This is the hybrid repair's membership test and must stay in step with
    ``ToolCtl._copy_ok``: a verbatim substring passes, digit slots require
    verbatim digits, and alpha words get the shared typo tolerance.
    """
    value = str(value).lower()
    if slot_kind == "digits":
        return value in toks
    if value in low:
        return True
    reach = 2 if len(value) >= 6 else 1
    return any(close_within(value, t, reach) for t in toks)
