"""Add a reusable, drained prefix entry without duplicating a model program."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class ProgramEntrypointError(ValueError):
    pass


def insert_prefill_barrier(
    operations: Sequence[Mapping[str, Any]], *, before_operation: str,
    scope: str = "prefill",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Insert zero-window restore/FENCE, then restore the full graph's state.

    A program launch drains its tasks, but does not reset scheduler address
    windows. A valid prefix must therefore leave the same zero-window state
    as a complete invocation. Full execution restores the original boundary
    state after the FENCE and continues unchanged. Guarded window writes are
    unknown until a later unconditional write proves a value. CONTEXT_LOOP
    executes at least once (zero valid tokens faults in RTL), so an unguarded
    constant window write in its body also proves the value after the loop.
    No tensor operations, parameter values or dynamic context are specialized.
    """
    names = [str(op.get("name", "")) for op in operations]
    if names.count(before_operation) != 1:
        raise ProgramEntrypointError("entry boundary must identify one operation")
    boundary = names.index(before_operation)
    if boundary == 0 or any(name.startswith(scope + ".") for name in names):
        raise ProgramEntrypointError("empty or already annotated prefix")
    windows: dict[str, int | None] = {"weight": 0, "kv": 0}
    loop_depth = 0
    guard_ends: list[int] = []
    for index, op in enumerate(operations[:boundary]):
        guard_ends = [end for end in guard_ends if end > index]
        if str(op.get("engine", "")).lower() != "control":
            continue
        code = str(op.get("opcode", "")).upper()
        fields = op.get("fields", {}).get("control", {})
        if code == "CONTEXT_LOOP_BEGIN":
            if loop_depth:
                raise ProgramEntrypointError("nested context loops are unsupported")
            loop_depth += 1
        elif code == "CONTEXT_LOOP_END":
            loop_depth -= 1
            if loop_depth < 0:
                raise ProgramEntrypointError("unmatched context loop end")
        elif code == "CONTEXT_GUARD":
            count = fields.get("skip_commands")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ProgramEntrypointError("invalid guard span at entry boundary")
            guard_ends.append(index + 1 + count)
        elif code in ("SET_WEIGHT_WINDOW", "SET_KV_WINDOW"):
            selector = "weight" if code == "SET_WEIGHT_WINDOW" else "kv"
            value = fields.get(selector + "_window", 0)
            limit = 15 if selector == "weight" else 255
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= limit:
                raise ProgramEntrypointError("invalid address window")
            windows[selector] = None if guard_ends else value
    if loop_depth or any(end > boundary for end in guard_ends):
        raise ProgramEntrypointError("entry boundary cuts a context loop or guard")
    if any(value is None for value in windows.values()):
        raise ProgramEntrypointError("entry boundary has a conditional address window")

    def control(name: str, opcode: str, fields: dict) -> dict:
        return dict(name=scope + "." + name, engine="control", opcode=opcode,
                    fields={"control": fields}, flags={"ordered": True})

    footer = [
        control("weight_zero", "SET_WEIGHT_WINDOW", {"weight_window": 0}),
        control("kv_zero", "SET_KV_WINDOW", {"kv_window": 0}),
        control("end", "GLOBAL_FENCE", {"engine_mask": 15}),
    ]
    continuation = [
        control(selector + "_continue", "SET_" + selector.upper() + "_WINDOW",
                {selector + "_window": value})
        for selector, value in windows.items() if value != 0
    ]
    result = [dict(op) for op in operations[:boundary]] + footer + continuation + [
        dict(op) for op in operations[boundary:]]
    return result, dict(
        prefill_command_count=boundary + len(footer),
        prefill_last_operation=scope + ".end", full_boundary=before_operation,
        inserted_commands=len(footer) + len(continuation),
        full_boundary_windows=windows, prefix_exit_windows={"weight": 0, "kv": 0},
        completion="all_engine_global_fence", shared_program=True,
    )
