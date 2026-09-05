"""Choose aligned base-address phases for independent L1 read streams.

Bank = (byte_address // 8) % banks. This is a placement heuristic, not a
promise of conflict-free execution: runtime offsets and stalls still matter.
It never changes tensor layout, instruction alignment or buffer lifetimes.
"""

from __future__ import annotations

from math import gcd
from typing import Iterable, Mapping


def bank_phase(address: int, banks: int) -> int:
    return (address // 8) % banks


def placement_cost(address: int, peers: Iterable[tuple[int, int]], banks: int) -> int:
    phase = bank_phase(address, banks)
    return sum(weight for other, weight in peers if bank_phase(other, banks) == phase)


def choose_address(start: int, size: int, alignment: int, limit: int,
                   peers: Iterable[tuple[int, int]], banks: int) -> int:
    """Search one interleave period, falling back to the tightest legal fit."""
    first = (start + alignment - 1) & ~(alignment - 1)
    peers = tuple(peers)
    candidates = [first + step * alignment
                  for step in range(banks * 8 // gcd(alignment, banks * 8))
                  if first + step * alignment + size <= limit]
    return min(candidates, key=lambda address: (placement_cost(address, peers, banks), address),
               default=first)


def independent_read_weight(left: set[str], right: set[str]) -> int:
    # A single ordinary engine cannot issue two separate tasks concurrently.
    return sum(a != b for a in left for b in right)


def reader_engines(tasks: Iterable[object]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for task in tasks:
        if task.opcode == "DIRECT_GEMM":
            continue  # Its fixed A panel already reads every bank.
        for name in task.reads:
            result.setdefault(name, set()).add(task.engine)
    return result


def peers_for(name: str, addresses: Mapping[str, int],
              readers: Mapping[str, set[str]]) -> list[tuple[int, int]]:
    mine = readers.get(name, set())
    return [(address, weight) for other, address in addresses.items()
            if other != name
            and (weight := independent_read_weight(mine, readers.get(other, set())))]
