"""Byte-range ownership used by logical and physical memory dependency passes."""
from __future__ import annotations

from typing import Sequence


def subtract_access_interval(
    accesses: Sequence[tuple[int, int, str]], start: int, end: int,
) -> list[tuple[int, int, str]]:
    """Replace only covered bytes; a small write does not retire a whole tile."""
    result = []
    for old_start, old_end, owner in accesses:
        if old_end <= start or end <= old_start:
            result.append((old_start, old_end, owner))
            continue
        if old_start < start:
            result.append((old_start, start, owner))
        if end < old_end:
            result.append((end, old_end, owner))
    return result
