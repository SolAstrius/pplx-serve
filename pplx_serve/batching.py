# SPDX-License-Identifier: Apache-2.0
"""How work is cut into GPU turns: one turn cannot be interrupted, so none may be long."""

from __future__ import annotations

from collections.abc import Sequence


def plan_batches(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Indices in batches, longest first, each under `max_tokens` padded tokens; an item longer than
    the budget goes alone."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out: list[list[int]] = []
    i = 0
    while i < len(order):
        take = max(1, max_tokens // max(lengths[order[i]], 1))
        out.append(order[i : i + take])
        i += take
    return out


def turns(texts: Sequence[str], max_count: int, max_chars: int) -> list[list[str]]:
    """The texts in turns of at most `max_count` texts and `max_chars` characters, one at least."""
    out: list[list[str]] = []
    size = 0
    for t in texts:
        if not out or len(out[-1]) >= max_count or size + len(t) > max_chars:
            out.append([])
            size = 0
        out[-1].append(t)
        size += len(t)
    return out
