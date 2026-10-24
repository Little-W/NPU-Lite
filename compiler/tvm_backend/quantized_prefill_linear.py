"""Bounded prefill Linear planning for the existing group-scaled Matrix ABI.

This is a Linear fragment, not a replacement for causal attention or a complete
prefill program. All rows retain independent dynamic-A8 and final output scales.
Weights/profile are transferred once per fragment and consumed by every row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from compiler.tvm_backend.awq_w4a8_lowering import build_mqr4_v2_tiled_document
from compiler.tvm_backend.quantization_contract import QuantizationContractError


@dataclass(frozen=True)
class PrefillLinearPlan:
    rows: int
    panel_tiles: int
    allocations: dict[str, tuple[int, int]]
    document: dict[str, Any]
    traffic: dict[str, int]


def _bound_event_epochs(document: dict[str, Any], name: str) -> None:
    """Recycle events at sparse ordered joins, retaining overlap within epochs.

    The ISA has 255 event IDs. A wide projection must not consume a distinct
    hardware event for every command in the whole Linear. An ordered rearm
    drains older tasks before recycling IDs, so dependencies into older epochs
    can then be removed without allowing a buffer to be reused prematurely.
    """
    operations = document["operations"]
    if len(operations) <= 192:
        return
    result: list[dict[str, Any]] = []
    previous_events = 0
    for epoch, start in enumerate(range(0, len(operations), 192)):
        chunk = operations[start:start + 192]
        if epoch:
            result.append({
                "name": f"{name}_event_epoch_{epoch}", "engine": "control",
                "opcode": "EVENT_REARM_RANGE" if previous_events else "GLOBAL_FENCE",
                "flags": {"ordered": True},
                **({"signal_event": previous_events - 1} if previous_events else {}),
            })
        names = {op["name"] for op in chunk}
        for op in chunk:
            op["depends_on"] = [dep for dep in op.get("depends_on", []) if dep in names]
        needed = {dep for op in chunk for dep in op["depends_on"]}
        producers = [op for op in chunk if op["name"] in needed]
        for event, op in enumerate(producers):
            op["signal_event"] = event
        previous_events = len(producers)
        result.extend(chunk)
    document["operations"] = result


def plan_quantized_prefill_linear(
    *, name: str, k: int, n: int, token_rows: int,
    ddr: Mapping[str, int], l1_bytes: int = 2 << 20,
    scratch_base: int = 0x10000, max_rows: int = 4,
    max_panel_tiles: int = 16,
) -> PrefillLinearPlan:
    """Choose a batch and two disjoint prefetch banks from actual free space.

    Callers advance by ``plan.rows`` and handle the remaining rows with another
    fragment. The v4 quantized controller admits at most four rows; the ordinary
    Direct array has a separate, wider M/K plane mapping. The current group ABI
    keeps its scratch in the first MiB even on a 2 MiB target. Do not imply that
    this fragment alone enables a layer-major full-model prefill entry.
    """
    integers = (k, n, token_rows, l1_bytes, scratch_base, max_rows, max_panel_tiles)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in integers):
        raise QuantizationContractError("prefill dimensions and capacity must be integers")
    if not 256 <= k <= 4864 or k % 128 or n <= 0 or token_rows <= 0:
        raise QuantizationContractError("prefill requires K=256..4864/group-128 and positive N/rows")
    if not 1 <= max_rows <= 4 or not 1 <= max_panel_tiles <= 16:
        raise QuantizationContractError("prefill row/panel limits exceed the existing Matrix ABI")
    if l1_bytes <= 0 or scratch_base < 0 or scratch_base % 64:
        raise QuantizationContractError("prefill scratch base must be nonnegative and 64-byte aligned")
    keys = ("source", "weight", "profile", "state", "output", "descriptor", "wide", "shift")
    if set(ddr) != set(keys):
        raise QuantizationContractError("prefill DDR mapping must contain " + ", ".join(keys))
    if any(isinstance(ddr[key], bool) or not isinstance(ddr[key], int)
           or ddr[key] < 0 or ddr[key] >= 1 << 40 or ddr[key] % 64 for key in keys):
        raise QuantizationContractError("prefill DDR addresses must be aligned 40-bit byte addresses")
    groups, tiles = k // 128, (n + 15) // 16
    # Profile v3 stores a shared packed header plus pairs of four-byte entries.
    profile_tile_bytes = 64 + groups * 16 * 4
    for rows in range(min(token_rows, max_rows), 0, -1):
        if rows > 1 and n % 8:
            continue
        for panel_tiles in range(min(tiles, max_panel_tiles), 0, -1):
            sizes = {
                "source": k * 4 * rows, "codes": k * rows,
                "state": 64 * rows, "wide": n * 8 * rows,
                "shifts": n * rows, "summaries": tiles * 32 * rows,
                "output_scale": 4 * rows, "output": 128,
                "final_output": n * 2 * rows,
                "weight": panel_tiles * groups * 1024,
                "weight_alt": panel_tiles * groups * 1024,
                "profile": panel_tiles * profile_tile_bytes,
                "profile_alt": panel_tiles * profile_tile_bytes,
            }
            cursor = scratch_base
            allocations: dict[str, tuple[int, int]] = {}
            for key, size in sizes.items():
                cursor = (cursor + 63) & -64
                allocations[key] = (cursor, size)
                cursor += size
            if cursor > min(l1_bytes, 1 << 20):
                continue
            arguments = {key + "_ddr": int(ddr[key]) for key in keys
                         if key not in {"wide", "shift"}}
            arguments.update(wide_spill_ddr=int(ddr["wide"]),
                             shift_spill_ddr=int(ddr["shift"]))
            arguments.update({key + "_l1": addr for key, (addr, _) in allocations.items()
                              if key not in {"weight_alt", "profile_alt"}})
            arguments.update(weight_l1_alt=allocations["weight_alt"][0],
                             profile_l1_alt=allocations["profile_alt"][0])
            document = build_mqr4_v2_tiled_document(
                name=name, k=k, n=n, batch_rows=rows,
                panel_batch_tiles=panel_tiles, profile_entry_bytes=4, **arguments)
            # DMA AREF is a selector plus 24-bit offset, whereas descriptors
            # carry their full address. Expose the bases that the driver must
            # program; never silently truncate a physical DDR address.
            windows: set[int] = set()
            for op in document["operations"]:
                if op["engine"] != "dma":
                    continue
                for field in ("src0", "dst"):
                    tensor = document["tensors"][op["fields"]["common"][field]]
                    if tensor["space"] != "ddr":
                        continue
                    address = int(tensor["addr"])
                    end = address + int(op["fields"]["dma"]["count"]) - 1
                    if end >= 1 << 40 or address >> 24 != end >> 24:
                        raise QuantizationContractError("prefill DMA crosses its 24-bit GADDR window")
                    if address >> 24:
                        windows.add(address & ~0xffffff)
            if len(windows) > 5:
                raise QuantizationContractError("prefill fragment needs more than five GADDR bases")
            document["target"]["gaddr_bases"] = dict(zip(
                ("input", "output", "weight", "kv", "work"), sorted(windows)))
            _bound_event_epochs(document, name)
            static_bytes = groups * tiles * 1024 + sum(
                64 + groups * ((min(16, n - tile * 16) + 1) // 2) * 8
                for tile in range(tiles))
            return PrefillLinearPlan(rows, panel_tiles, allocations, document, {
                "shared_weight_profile_bytes": static_bytes,
                "independent_weight_profile_bytes": rows * static_bytes,
                "saved_weight_profile_bytes": (rows - 1) * static_bytes,
                "source_state_bytes": rows * (k * 4 + 64),
                "output_bytes": rows * n * 2,
                "l1_end": cursor,
            })
    raise QuantizationContractError("prefill Linear scratch does not fit available L1")
