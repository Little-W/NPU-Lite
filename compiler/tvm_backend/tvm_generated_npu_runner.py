#!/usr/bin/env python3
"""Emit model-specific NPU execution C without the generic TVM runtime."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import model_artifacts
import npu_assembler


ARENA_ALIGNMENT = 256
REGION_COUNT = 6
MAX_STATIC_PROGRAM_COMMANDS = (1 << 32) - 1


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _requires_host_synchronization(result: Any) -> bool:
    execution = list(result.runtime["batch_execution"])
    return any(
        bool(metadata.get("contains_event_rearm", False))
        or (
            index + 1 < len(execution)
            and (
                bool(metadata.get("host_sync_after", False))
                or bool(
                    execution[index + 1].get("host_sync_before", False)
                )
            )
        )
        for index, metadata in enumerate(execution)
    )


def _requires_unsupported_program_synchronization(result: Any) -> bool:
    execution = list(result.runtime["batch_execution"])
    for index, metadata in enumerate(execution[:-1]):
        following = execution[index + 1]
        if not (
            bool(metadata.get("host_sync_after", False))
            or bool(following.get("host_sync_before", False))
        ):
            continue
        if not (
            bool(metadata.get("contains_event_rearm", False))
            or bool(following.get("contains_event_rearm", False))
        ):
            return True
    return False


def _uses_static_program(result: Any) -> bool:
    command_count = len(result.command_image) // 16
    return (
        0 < command_count <= MAX_STATIC_PROGRAM_COMMANDS
        and not _requires_unsupported_program_synchronization(result)
    )


def _replay_rearm_events(result: Any) -> tuple[int, ...]:
    """Return events left terminal after one complete program execution.

    Inline commands carry only an event ID.  The scheduler resolves the
    current generation when each command is accepted, so replaying an
    unchanged command image is legal after every terminal event has been
    rearmed.  An EVENT_REARM already present in the model leaves its target
    free; a later producer of the same ID makes it terminal again.
    """

    terminal: dict[int, bool] = {}
    rearm_opcode = npu_assembler.OPCODES["control"]["EVENT_REARM"]
    for operation in result.assembled_operations:
        event_id = int(operation.signal_event)
        if event_id == npu_assembler.EVENT_NONE:
            continue
        terminal[event_id] = not (
            operation.engine == "control"
            and int(operation.engine_opcode) == rearm_opcode
        )
    return tuple(sorted(event_id for event_id, live in terminal.items() if live))


def _replay_rearm_command_source(
    event_ids: Sequence[int],
    prefix: str,
) -> tuple[str, str, str]:
    """Build a static event-rearm epilogue and its generated C invocation."""

    if not event_ids:
        return "", "", ""
    records: list[str] = []
    for command_id, event_id in enumerate(event_ids):
        encoded = npu_assembler.encode_command128(
            payload=0,
            command_id=command_id,
            opcode=npu_assembler.OPCODE_FIELDS[("control", "EVENT_REARM")],
            dtype=npu_assembler.DTYPE_CODES["int8"],
            flags=0,
            timeout_class=0,
            wait0=npu_assembler.EVENT_NONE,
            wait1=npu_assembler.EVENT_NONE,
            signal=event_id,
        )
        low = int.from_bytes(encoded[:8], "little")
        high = int.from_bytes(encoded[8:], "little")
        records.append(
            "    { .lo = UINT64_C(0x%016x), "
            ".hi = UINT64_C(0x%016x) }," % (low, high)
        )
    declaration = (
        f"static const npu_drv_cmd128_t {prefix}_replay_rearm_commands"
        f"[{len(event_ids)}u] = {{\n"
        + "\n".join(records)
        + "\n};\n\n"
    )
    helper = f"""\
static int {prefix}_rearm_for_replay(
    const npu_generated_model_platform_t *platform)
{{
    npu_drv_cmd128_t commands[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_result_t responses[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_batch_result_t summary;
    uint32_t command_offset = 0u;

    while (command_offset < {len(event_ids)}u) {{
        uint32_t burst_count = {len(event_ids)}u - command_offset;
        uint32_t index;
        int result;

        if (burst_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {{
            burst_count = NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS;
        }}
        for (index = 0u; index < burst_count; index++) {{
            commands[index] =
                {prefix}_replay_rearm_commands[command_offset + index];
            if (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT) {{
                commands[index].hi |=
                    (uint64_t)(NPU_DRV_HEADER_IRQ_SUCCESS |
                               NPU_DRV_HEADER_IRQ_ERROR) << 20u;
            }}
        }}
        result = npu_drv_submit_batch(
            platform->driver, commands, burst_count, responses, &summary);
        if (result != NPU_DRV_OK) {{
            return result;
        }}
        for (index = 0u; index < burst_count; index++) {{
            result = {prefix}_wait_and_ack(
                platform, (uint16_t)(command_offset + index));
            if (result != NPU_DRV_OK) {{
                return result;
            }}
        }}
        command_offset += burst_count;
    }}
    return NPU_DRV_OK;
}}

"""
    invocation = f"""\
    result = {prefix}_rearm_for_replay(platform);
    if (result != NPU_DRV_OK) {{
        goto cleanup;
    }}"""
    return declaration, helper, invocation


def _generated_arena_layout(
    result: Any,
    *,
    external_weights: bool = False,
) -> tuple[tuple[int, ...], int | None, int]:
    """Return region offsets, optional command offset, and arena bytes."""

    model_artifacts.validate_model_global_addresses(result)
    region_bytes = [0] * REGION_COUNT
    for region in result.runtime["ddr_regions"].values():
        region_bytes[int(region["selector"])] = int(region["bytes"])
    offsets = [0] * REGION_COUNT
    cursor = 0
    weight_selector = int(result.runtime["constant_base_select"])
    for selector in range(1, REGION_COUNT):
        if external_weights and selector == weight_selector:
            continue
        cursor = _align_up(cursor, ARENA_ALIGNMENT)
        offsets[selector] = cursor
        cursor += _align_up(max(1, region_bytes[selector]), ARENA_ALIGNMENT)
    program_offset = None
    if _uses_static_program(result):
        program_offset = _align_up(cursor, ARENA_ALIGNMENT)
        cursor = program_offset + _align_up(
            len(result.command_image), ARENA_ALIGNMENT
        )
    return tuple(offsets), program_offset, cursor


def generated_arena_layout(
    result: Any,
    *,
    external_weights: bool = False,
) -> tuple[tuple[int, ...], int]:
    """Return fixed region offsets and required bytes for one NPU segment."""

    offsets, _program_offset, arena_bytes = _generated_arena_layout(
        result, external_weights=external_weights
    )
    return offsets, arena_bytes


def generated_replay_rearm_event_count(result: Any) -> int:
    """Return the number of event IDs rearmed after each persistent run."""

    return len(_replay_rearm_events(result))


def _pointer(offsets: Sequence[int], selector: int, offset: int) -> str:
    return f"arena_cpu + {offsets[selector] + offset}u"


def _direct_prepare_rows(
    panels: Sequence[Mapping[str, Any]],
    offsets: Sequence[int],
) -> str:
    rows: list[str] = []
    for index, panel in enumerate(panels):
        source_selector = int(panel["source_base_select"])
        packed_selector = int(panel["packed_a_base_select"])
        source_offset = int(panel["source_region_offset"])
        packed_offset = int(panel["packed_a_region_offset"])
        source_bytes = int(panel["source_bytes"])
        packed_bytes = int(panel["packed_a_bytes"])
        dtype = str(panel["dtype"])
        compact = bool(panel.get("compact_a", False))
        aliases_source = (
            compact
            and source_selector == packed_selector
            and source_offset == packed_offset
            and source_bytes == packed_bytes
        )
        if aliases_source:
            continue
        stride = (
            (int(panel["k"]) + 1) // 2
            if dtype == "int4"
            else int(panel["k"]) * {"int8": 1, "int16": 2}[dtype]
        )
        pack_function = (
            "npu_direct_panel_pack_compact_a"
            if compact
            else "npu_direct_panel_pack_a"
        )
        rows.append(
            f"    const npu_direct_panel_shape_t direct_shape_{index} = {{\n"
            f"        {int(panel['m'])}u, {int(panel['n'])}u, "
            f"{int(panel['k'])}u, "
            f"(npu_drv_dtype_t){npu_assembler.DTYPE_CODES[dtype]}u, "
            f"{int(bool(panel.get('b_int4', False)))}u\n"
            "    };\n"
            f"    result = {pack_function}(\n"
            f"        {_pointer(offsets, packed_selector, packed_offset)},\n"
            f"        {packed_bytes}u,\n"
            f"        {_pointer(offsets, source_selector, source_offset)},\n"
            f"        {source_bytes}u, {stride}u, &direct_shape_{index});\n"
            "    if (result != NPU_DRV_OK) {\n"
            "        return result;\n"
            "    }"
        )
    return "\n".join(rows)


def _direct_restore_rows(
    panels: Sequence[Mapping[str, Any]],
    offsets: Sequence[int],
) -> str:
    rows: list[str] = []
    for index, panel in enumerate(panels):
        packed_selector = int(panel["packed_c_base_select"])
        destination_selector = int(panel["destination_base_select"])
        packed_offset = int(panel["packed_c_region_offset"])
        destination_offset = int(panel["destination_region_offset"])
        packed_bytes = int(panel["packed_c_bytes"])
        destination_bytes = int(panel["destination_bytes"])
        output_dtype = str(panel.get("output_dtype", "int32"))
        output_element_bytes = {"int8": 1, "int16": 2, "int32": 4}[
            output_dtype
        ]
        rows.append(
            f"    const npu_direct_panel_shape_t restore_shape_{index} = {{\n"
            f"        {int(panel['m'])}u, {int(panel['n'])}u, "
            f"{int(panel['k'])}u, "
            f"(npu_drv_dtype_t){npu_assembler.DTYPE_CODES[str(panel['dtype'])]}u, 0u\n"
            "    };\n"
            "    result = npu_drv_sync_for_cpu(\n"
            f"        platform->driver, {_pointer(offsets, packed_selector, packed_offset)},\n"
            f"        {packed_bytes}u);\n"
            "    if (result != NPU_DRV_OK) {\n"
            "        goto cleanup;\n"
            "    }\n"
            "    result = npu_direct_panel_unpack_c(\n"
            f"        {_pointer(offsets, destination_selector, destination_offset)},\n"
            f"        {destination_bytes}u, "
            f"{int(panel['n']) * output_element_bytes}u,\n"
            f"        {_pointer(offsets, packed_selector, packed_offset)},\n"
            f"        {packed_bytes}u, "
            f"(npu_drv_dtype_t){npu_assembler.DTYPE_CODES[output_dtype]}u,\n"
            f"        &restore_shape_{index});\n"
            "    if (result != NPU_DRV_OK) {\n"
            "        goto cleanup;\n"
            "    }"
        )
    return "\n".join(rows)


def _device_sync_rows(
    inputs: Sequence[Mapping[str, Any]],
    panels: Sequence[Mapping[str, Any]],
    offsets: Sequence[int],
) -> str:
    """Synchronize only token-varying device inputs.

    Constants, command images, work buffers, and persistent state are made
    visible once by the generated init function.  Re-synchronizing the whole
    arena for every token would turn a cache-maintenance hook into a full-model
    memory walk on non-coherent targets.
    """

    ranges: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()

    def add(selector: int, offset: int, byte_count: int) -> None:
        key = (selector, offset, byte_count)
        if key not in seen:
            seen.add(key)
            ranges.append(key)

    for binding in inputs:
        add(
            int(binding["base_select"]),
            int(binding["region_offset"]),
            int(binding["bytes"]),
        )
    for panel in panels:
        source_key = (
            int(panel["source_base_select"]),
            int(panel["source_region_offset"]),
            int(panel["source_bytes"]),
        )
        packed_key = (
            int(panel["packed_a_base_select"]),
            int(panel["packed_a_region_offset"]),
            int(panel["packed_a_bytes"]),
        )
        if packed_key != source_key:
            add(*packed_key)

    rows = []
    for selector, offset, byte_count in ranges:
        rows.append(
            "    result = npu_drv_sync_for_device(\n"
            f"        platform->driver, {_pointer(offsets, selector, offset)},\n"
            f"        {byte_count}u);\n"
            "    if (result != NPU_DRV_OK) {\n"
            "        goto cleanup;\n"
            "    }"
        )
    return "\n".join(rows)


def _output_is_direct(
    binding: Mapping[str, Any],
    panels: Sequence[Mapping[str, Any]],
) -> bool:
    return any(
        int(binding["base_select"]) == int(panel["destination_base_select"])
        and int(binding["region_offset"])
        == int(panel["destination_region_offset"])
        and int(binding["bytes"]) == int(panel["destination_bytes"])
        for panel in panels
    )


def _execution_rows(result: Any, prefix: str, command_count: int) -> str:
    batches = list(result.runtime["batches"])
    execution = list(result.runtime["batch_execution"])
    if _requires_host_synchronization(result):
        rows: list[str] = []
        command_offset = 0
        id_offset = 0
        for batch, _metadata in zip(batches, execution):
            count = len(batch)
            rows.append(
                f"    result = {prefix}_submit(platform, {command_offset}u, "
                f"{count}u);\n"
                "    if (result != NPU_DRV_OK) {\n"
                "        goto cleanup;\n"
                "    }"
            )
            for command_index in range(count):
                rows.append(
                    f"    result = {prefix}_wait_and_ack(\n"
                    f"        platform, {prefix}_command_ids["
                    f"{id_offset + command_index}u]);\n"
                    "    if (result != NPU_DRV_OK) {\n"
                    "        goto cleanup;\n"
                    "    }"
                )
            command_offset += count
            id_offset += count
        return "\n".join(rows)
    initial = min(
        command_count,
        int(result.runtime["task_entries"]),
    )
    return f"""\
    result = {prefix}_submit_range(platform, 0u, {initial}u);
    if (result != NPU_DRV_OK) {{
        goto cleanup;
    }}
    next_command = {initial}u;
    for (command_index = 0u;
         command_index < {command_count}u;
         command_index++) {{
        result = {prefix}_wait_and_ack(
            platform, {prefix}_command_ids[command_index]);
        if (result != NPU_DRV_OK) {{
            goto cleanup;
        }}
        if (next_command < {command_count}u) {{
            result = {prefix}_submit(platform, next_command, 1u);
            if (result != NPU_DRV_OK) {{
                goto cleanup;
            }}
            next_command++;
        }}
    }}"""


def build_generated_npu_source(
    stem: str,
    result: Any,
    entry_symbol: str,
    *,
    external_weights: bool = False,
) -> bytes:
    """Generate one fixed NPU segment that calls only the thin C driver."""

    package_stem = model_artifacts.c_package_stem(stem)
    package_symbol = model_artifacts.c_identifier(package_stem)
    prefix = model_artifacts.c_identifier(f"{stem}_generated")
    offsets, program_offset, arena_bytes = _generated_arena_layout(
        result, external_weights=external_weights
    )
    regions = [0] * REGION_COUNT
    for region in result.runtime["ddr_regions"].values():
        regions[int(region["selector"])] = int(region["bytes"])
    panels = list(result.runtime.get("direct_panels", []))
    inputs = list(result.runtime["inputs"])
    outputs = list(result.runtime["outputs"])
    commands = len(result.command_image) // 16
    command_ids = [
        int(command_id)
        for batch in result.runtime["batches"]
        for command_id in batch
    ]
    if len(command_ids) != commands:
        raise ValueError("generated runner command IDs do not cover commands")
    ids_source = ", ".join(f"{value}u" for value in command_ids)
    input_rows = []
    for index, binding in enumerate(inputs):
        selector = int(binding["base_select"])
        offset = int(binding["region_offset"])
        byte_count = int(binding["bytes"])
        input_rows.append(
            f"    if (inputs[{index}u] == NULL) {{\n"
            "        return NPU_DRV_EINVAL;\n"
            "    }\n"
            f"    result = {prefix}_copy_memory(\n"
            f"        platform, {_pointer(offsets, selector, offset)},\n"
            f"        inputs[{index}u], {byte_count}u);\n"
            "    if (result != NPU_DRV_OK) {\n"
            "        return result;\n"
            "    }"
        )
    output_validation = "\n".join(
        f"    if (outputs[{index}u] == NULL) {{\n"
        "        return NPU_DRV_EINVAL;\n"
        "    }"
        for index, _binding in enumerate(outputs)
    )
    output_rows = []
    for index, binding in enumerate(outputs):
        selector = int(binding["base_select"])
        offset = int(binding["region_offset"])
        byte_count = int(binding["bytes"])
        sync = ""
        if not _output_is_direct(binding, panels):
            sync = (
                "    result = npu_drv_sync_for_cpu(\n"
                f"        platform->driver, {_pointer(offsets, selector, offset)},\n"
                f"        {byte_count}u);\n"
                "    if (result != NPU_DRV_OK) {\n"
                "        goto cleanup;\n"
                "    }\n"
            )
        output_rows.append(
            sync
            + f"    result = {prefix}_copy_memory(\n"
            f"        platform, outputs[{index}u],\n"
            f"        {_pointer(offsets, selector, offset)}, {byte_count}u);\n"
            "    if (result != NPU_DRV_OK) {\n"
            "        goto cleanup;\n"
            "    }"
        )
    weight_selector = int(result.runtime["constant_base_select"])
    address_bases = ", ".join(
        "UINT64_C(0)"
        if selector == 0
        else (
            "platform->weight_region_physical_address"
            if external_weights and selector == weight_selector
            else f"arena_physical + {offsets[selector]}u"
        )
        for selector in range(REGION_COUNT)
    )
    region_sizes = ", ".join(f"{value}u" for value in regions)
    weight_bytes = len(result.constant_image)
    weight_copy = ""
    if weight_bytes and not external_weights:
        weight_offset = int(result.runtime["constant_region_offset"])
        weight_copy = (
            f"    result = {prefix}_copy_memory(\n"
            f"        platform, {_pointer(offsets, weight_selector, weight_offset)},\n"
            f"        {package_symbol}_weights, {weight_bytes}u);\n"
            "    if (result != NPU_DRV_OK) {\n"
            f"        return {prefix}_shutdown(session, result);\n"
            "    }"
        )
    direct_prepare = _direct_prepare_rows(panels, offsets)
    direct_restore = _direct_restore_rows(panels, offsets)
    device_sync = _device_sync_rows(inputs, panels, offsets)
    legacy_execute = _execution_rows(result, prefix, commands)
    replay_event_ids = _replay_rearm_events(result)
    (
        replay_rearm_declaration,
        replay_rearm_helper,
        replay_rearm_invocation,
    ) = _replay_rearm_command_source(replay_event_ids, prefix)
    use_static_program = program_offset is not None
    program_copy = ""
    program_wait_helper = ""
    program_execute = ""
    program_mode_validation = (
        "platform->program_mode > NPU_GENERATED_PROGRAM_SEQUENCER"
    )
    if use_static_program:
        program_copy = f"""\
    if (platform->program_mode == NPU_GENERATED_PROGRAM_SEQUENCER) {{
        result = {prefix}_copy_memory(
            platform, arena_cpu + {program_offset}u,
            {package_symbol}_commands, {commands * 16}u);
        if (result != NPU_DRV_OK) {{
            return {prefix}_shutdown(session, result);
        }}
    }}"""
        program_wait_helper = f"""\
static int {prefix}_wait_program(
    const npu_generated_model_platform_t *platform)
{{
    npu_drv_program_status_t status;
    uint32_t poll_limit = platform->task_poll_limit == 0u
        ? NPU_GENERATED_DEFAULT_POLL_LIMIT : platform->task_poll_limit;
    uint32_t poll;
    int result;

    if (platform->wait_mode == NPU_GENERATED_WAIT_POLL) {{
        return npu_drv_program_wait(
            platform->driver, poll_limit, &status);
    }}
    for (poll = 0u; poll < poll_limit; poll++) {{
        result = npu_drv_program_wait(platform->driver, 1u, &status);
        if (result != NPU_DRV_ETIMEOUT) {{
            int ack_result = npu_drv_irq_ack(
                platform->driver, NPU_DRV_IRQ_ALL);
            return result == NPU_DRV_OK ? ack_result : result;
        }}
        if (platform->wait_for_interrupt(
                platform->interrupt_context,
                NPU_DRV_PROGRAM_COMPLETION_ID) != 0) {{
            return NPU_DRV_EIO;
        }}
        result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {{
            return result;
        }}
    }}
    result = npu_drv_program_wait(platform->driver, 1u, &status);
    if (result == NPU_DRV_OK) {{
        result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
    }}
    return result;
}}

"""
        program_execute = f"""\
    if (platform->program_mode == NPU_GENERATED_PROGRAM_SEQUENCER) {{
        result = npu_drv_program_launch(
            platform->driver,
            arena_physical + {program_offset}u,
            {commands}u);
        if (result != NPU_DRV_OK) {{
            goto cleanup;
        }}
        result = {prefix}_wait_program(platform);
        if (result != NPU_DRV_OK) {{
            goto cleanup;
        }}
    }} else {{
{legacy_execute}
        {{
            uint64_t fence_result;
            result = npu_drv_fence(
                platform->driver,
                platform->fence_max_cycles == 0u
                    ? NPU_GENERATED_DEFAULT_FENCE_CYCLES
                    : platform->fence_max_cycles,
                &fence_result);
        }}
        if (result != NPU_DRV_OK) {{
            goto cleanup;
        }}
    }}"""
    else:
        program_execute = f"""\
{legacy_execute}
    {{
        uint64_t fence_result;
        result = npu_drv_fence(
            platform->driver,
            platform->fence_max_cycles == 0u
                ? NPU_GENERATED_DEFAULT_FENCE_CYCLES
                : platform->fence_max_cycles,
            &fence_result);
    }}
    if (result != NPU_DRV_OK) {{
        goto cleanup;
    }}"""
    input_source = "\n".join(input_rows)
    output_source = "\n".join(output_rows)
    if external_weights and not weight_bytes:
        raise ValueError("resident-weight generation requires model weights")
    weight_region_bytes = regions[weight_selector]
    weight_validation = ""
    axi_base = "arena_physical"
    axi_limit = f"arena_physical + {arena_bytes - 8}u"
    if external_weights:
        weight_validation = f"""\
        platform->weight_region_bytes < {weight_region_bytes}u ||
        (platform->weight_region_physical_address & {ARENA_ALIGNMENT - 1}u) != 0u ||
        platform->weight_region_physical_address > NPU_DRV_PHYS_ADDR_MASK ||
        {weight_region_bytes - 1}u > NPU_DRV_PHYS_ADDR_MASK -
            platform->weight_region_physical_address ||
"""
        axi_base = (
            "(platform->weight_region_physical_address < arena_physical "
            "? platform->weight_region_physical_address : arena_physical)"
        )
        axi_limit = (
            f"(platform->weight_region_physical_address + {weight_region_bytes - 8}u "
            f"> arena_physical + {arena_bytes - 8}u "
            f"? platform->weight_region_physical_address + {weight_region_bytes - 8}u "
            f": arena_physical + {arena_bytes - 8}u)"
        )
    content = f"""\
#include "{package_stem}.h"
#include <npu_direct_panel.h>
#include <npu_generated_model.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>
_Static_assert(
    sizeof({package_symbol}_cmd128_t) == NPU_DRV_CMD128_BYTES,
    "generated command record must be 16 bytes");

static const uint16_t {prefix}_command_ids[{max(1, len(command_ids))}u] = {{
    {ids_source if ids_source else '0u'}
}};

{replay_rearm_declaration}static int {prefix}_copy_memory(
    const npu_generated_model_platform_t *platform,
    void *destination,
    const void *source,
    size_t bytes)
{{
    if (platform->copy_memory == NULL ||
        platform->copy_memory(
            platform->memory_context, destination, source, bytes) != 0) {{
        return NPU_DRV_EIO;
    }}
    return NPU_DRV_OK;
}}

static int {prefix}_fill_memory(
    const npu_generated_model_platform_t *platform,
    void *destination,
    uint8_t value,
    size_t bytes)
{{
    if (platform->fill_memory == NULL ||
        platform->fill_memory(
            platform->memory_context, destination, value, bytes) != 0) {{
        return NPU_DRV_EIO;
    }}
    return NPU_DRV_OK;
}}

static int {prefix}_clear_addresses(npu_driver_t *driver)
{{
    static const uint32_t registers[] = {{
        NPU_DRV_REG_M_AXI_ADDR_BASE,
        NPU_DRV_REG_INPUT_BASE, NPU_DRV_REG_WEIGHT_BASE,
        NPU_DRV_REG_WORK_BASE, NPU_DRV_REG_OUTPUT_BASE,
        NPU_DRV_REG_KV_BASE, NPU_DRV_REG_M_AXI_ADDR_LIMIT
    }};
    uint32_t index;
    int result = NPU_DRV_OK;

    for (index = 0u;
         index < sizeof(registers) / sizeof(registers[0]);
         index++) {{
        if (npu_drv_set_base(driver, registers[index], 0u) != NPU_DRV_OK) {{
            result = NPU_DRV_EIO;
        }}
    }}
    return result;
}}

{program_wait_helper}static int {prefix}_wait_and_ack(
    const npu_generated_model_platform_t *platform,
    uint16_t command_id)
{{
    npu_drv_task_status_t status;
    uint32_t poll_limit = platform->task_poll_limit == 0u
        ? NPU_GENERATED_DEFAULT_POLL_LIMIT : platform->task_poll_limit;
    uint32_t poll;
    int result;

    if (platform->wait_mode == NPU_GENERATED_WAIT_POLL) {{
        result = npu_drv_wait_task(
            platform->driver, command_id, poll_limit, &status);
        if (result != NPU_DRV_OK) {{
            return result;
        }}
    }} else {{
        for (poll = 0u; poll < poll_limit; poll++) {{
            result = npu_drv_query_status(
                platform->driver, command_id, &status);
            if (result != NPU_DRV_OK) {{
                return result;
            }}
            if (status.state == NPU_DRV_TASK_TERMINAL) {{
                result = npu_drv_irq_ack(
                    platform->driver, NPU_DRV_IRQ_ALL);
                if (result != NPU_DRV_OK) {{
                    return result;
                }}
                break;
            }}
            if (platform->wait_for_interrupt(
                    platform->interrupt_context, command_id) != 0) {{
                return NPU_DRV_EIO;
            }}
            result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
            if (result != NPU_DRV_OK) {{
                return result;
            }}
        }}
        if (poll == poll_limit) {{
            return NPU_DRV_ETIMEOUT;
        }}
    }}
    result = npu_drv_ack_task_wait(
        platform->driver, command_id, poll_limit);
    if (result != NPU_DRV_OK) {{
        return result;
    }}
    return status.status == 0u ? NPU_DRV_OK : NPU_DRV_EDEVICE;
}}

static int {prefix}_submit(
    const npu_generated_model_platform_t *platform,
    uint32_t command_offset,
    uint32_t command_count)
{{
    npu_drv_cmd128_t commands[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_result_t responses[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_batch_result_t summary;
    uint32_t index;

    if (command_count == 0u ||
        command_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS ||
        command_offset > {commands}u - command_count) {{
        return NPU_DRV_EINVAL;
    }}
    for (index = 0u; index < command_count; index++) {{
        commands[index].lo =
            {package_symbol}_commands[command_offset + index].low;
        commands[index].hi =
            {package_symbol}_commands[command_offset + index].high;
        if (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT) {{
            commands[index].hi |=
                (uint64_t)(NPU_DRV_HEADER_IRQ_SUCCESS |
                           NPU_DRV_HEADER_IRQ_ERROR) << 20u;
        }}
    }}
    return npu_drv_submit_batch(
        platform->driver, commands, command_count, responses, &summary);
}}

static int {prefix}_submit_range(
    const npu_generated_model_platform_t *platform,
    uint32_t command_offset,
    uint32_t command_count)
{{
    while (command_count != 0u) {{
        uint32_t burst_count = command_count;
        int result;

        if (burst_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {{
            burst_count = NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS;
        }}
        result = {prefix}_submit(
            platform, command_offset, burst_count);
        if (result != NPU_DRV_OK) {{
            return result;
        }}
        command_offset += burst_count;
        command_count -= burst_count;
    }}
    return NPU_DRV_OK;
}}

{replay_rearm_helper}static int {prefix}_shutdown(
    npu_generated_model_session_t *session,
    int result)
{{
    const npu_generated_model_platform_t *platform;

    if (session == NULL) {{
        return result == NPU_DRV_OK ? NPU_DRV_EINVAL : result;
    }}
    platform = session->platform;
    if (platform == NULL || platform->driver == NULL) {{
        (void)memset(session, 0, sizeof(*session));
        return result == NPU_DRV_OK ? NPU_DRV_EINVAL : result;
    }}
    if (session->core_started != 0u) {{
        int cleanup_result = npu_drv_stop(platform->driver);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {{
            result = cleanup_result;
        }}
    }}
    if (session->irq_enabled != 0u) {{
        int cleanup_result = npu_drv_irq_enable(platform->driver, 0u);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {{
            result = cleanup_result;
        }}
    }}
    if (result != NPU_DRV_OK) {{
        (void)npu_drv_soft_reset(platform->driver);
        (void)npu_drv_fault_clear(platform->driver);
    }}
    if (session->addresses_configured != 0u) {{
        int cleanup_result = {prefix}_clear_addresses(platform->driver);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {{
            result = cleanup_result;
        }}
    }}
    (void)memset(session, 0, sizeof(*session));
    return result;
}}

int32_t {entry_symbol}_deinit(npu_generated_model_session_t *session)
{{
    if (session == NULL || session->initialized == 0u) {{
        return NPU_DRV_EINVAL;
    }}
    return {prefix}_shutdown(session, NPU_DRV_OK);
}}

int32_t {entry_symbol}_init(
    npu_generated_model_session_t *session,
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t supplied_arena_bytes)
{{
    npu_drv_global_address_config_t address_config = {{
        {{{address_bases}}},
        {{{region_sizes}}},
        {axi_base},
        {axi_limit}
    }};
    int result;

    if (session == NULL || session->platform != NULL ||
        session->arena_cpu != NULL || session->arena_physical != 0u ||
        session->arena_bytes != 0u || session->initialized != 0u ||
        session->core_started != 0u || session->irq_enabled != 0u ||
        session->addresses_configured != 0u || session->wait_mode != 0u ||
        session->program_mode != 0u || session->reserved[0] != 0u ||
        session->reserved[1] != 0u || platform == NULL ||
        platform->driver == NULL || platform->copy_memory == NULL ||
        platform->fill_memory == NULL || arena_cpu == NULL ||
        supplied_arena_bytes < {arena_bytes}u ||
        ((uintptr_t)arena_cpu & {ARENA_ALIGNMENT - 1}u) != 0u ||
        (arena_physical & {ARENA_ALIGNMENT - 1}u) != 0u ||
        arena_physical > NPU_DRV_PHYS_ADDR_MASK ||
        {arena_bytes - 1}u > NPU_DRV_PHYS_ADDR_MASK - arena_physical ||
{weight_validation}        platform->wait_mode > NPU_GENERATED_WAIT_INTERRUPT ||
        {program_mode_validation} ||
        platform->reserved[0] != 0u || platform->reserved[1] != 0u ||
        platform->reserved[2] != 0u || platform->reserved[3] != 0u ||
        platform->reserved[4] != 0u || platform->reserved[5] != 0u ||
        (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT &&
         platform->wait_for_interrupt == NULL)) {{
        return NPU_DRV_EINVAL;
    }}
    session->platform = platform;
    session->arena_cpu = arena_cpu;
    session->arena_physical = arena_physical;
    session->arena_bytes = supplied_arena_bytes;
    session->wait_mode = platform->wait_mode;
    session->program_mode = platform->program_mode;
    result = {prefix}_fill_memory(
        platform, arena_cpu, UINT8_C(0), {arena_bytes}u);
    if (result != NPU_DRV_OK) {{
        return {prefix}_shutdown(session, result);
    }}
{weight_copy}
{program_copy}
    result = npu_drv_sync_for_device(
        platform->driver, arena_cpu, {arena_bytes}u);
    if (result != NPU_DRV_OK) {{
        return {prefix}_shutdown(session, result);
    }}
    result = npu_drv_soft_reset_wait(
        platform->driver,
        platform->task_poll_limit == 0u
            ? NPU_GENERATED_DEFAULT_POLL_LIMIT
            : platform->task_poll_limit);
    if (result != NPU_DRV_OK) {{
        return {prefix}_shutdown(session, result);
    }}
    result = npu_drv_configure_global_addresses(
        platform->driver, &address_config);
    if (result != NPU_DRV_OK) {{
        return {prefix}_shutdown(session, result);
    }}
    session->addresses_configured = 1u;
    if (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT) {{
        result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {{
            return {prefix}_shutdown(session, result);
        }}
        result = npu_drv_irq_enable(platform->driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {{
            return {prefix}_shutdown(session, result);
        }}
        session->irq_enabled = 1u;
    }}
    result = npu_drv_start(platform->driver);
    if (result != NPU_DRV_OK) {{
        return {prefix}_shutdown(session, result);
    }}
    session->core_started = 1u;
    session->initialized = 1u;
    return NPU_DRV_OK;
}}

int32_t {entry_symbol}_run_token(
    npu_generated_model_session_t *session,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count)
{{
    const npu_generated_model_platform_t *platform;
    uint8_t *arena_cpu;
    uint64_t arena_physical;
    uint32_t command_index = 0u;
    uint32_t next_command = 0u;
    int result = NPU_DRV_OK;

    (void)command_index;
    (void)next_command;

    if (session == NULL || session->initialized == 0u ||
        session->platform == NULL || session->arena_cpu == NULL ||
        session->core_started == 0u ||
        session->addresses_configured == 0u ||
        session->wait_mode != session->platform->wait_mode ||
        session->program_mode != session->platform->program_mode ||
        inputs == NULL || outputs == NULL ||
        input_count != {len(inputs)}u || output_count != {len(outputs)}u) {{
        return NPU_DRV_EINVAL;
    }}
    platform = session->platform;
    arena_cpu = session->arena_cpu;
    arena_physical = session->arena_physical;
{output_validation}
{input_source}
{direct_prepare}
{device_sync}
{program_execute}
{replay_rearm_invocation}
{direct_restore}
{output_source}

cleanup:
    if (result != NPU_DRV_OK) {{
        return {prefix}_shutdown(session, result);
    }}
    return NPU_DRV_OK;
}}

int32_t {entry_symbol}(
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t supplied_arena_bytes,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count)
{{
    npu_generated_model_session_t session = {{0}};
    int result = {entry_symbol}_init(
        &session, platform, arena_cpu, arena_physical,
        supplied_arena_bytes);

    if (result == NPU_DRV_OK) {{
        result = {entry_symbol}_run_token(
            &session, inputs, input_count, outputs, output_count);
    }}
    if (session.initialized != 0u) {{
        int cleanup_result = {entry_symbol}_deinit(&session);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {{
            result = cleanup_result;
        }}
    }}
    return result;
}}
"""
    return content.encode("ascii")


__all__ = [
    "ARENA_ALIGNMENT",
    "build_generated_npu_source",
    "generated_arena_layout",
    "generated_replay_rearm_event_count",
]
