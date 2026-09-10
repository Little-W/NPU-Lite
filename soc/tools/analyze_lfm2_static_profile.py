#!/usr/bin/env python3
"""Validate and summarize one completed LFM2 static-decode SoC profile log.

The Verilator harness emits one ``STAGE_DONE`` record for each compiler stage
and a terminal ``FULL_PASS`` record only after the complete static program and
the bare-metal UART token marker have both occurred.  This tool keeps the
evidence check separate from performance presentation: a timeout, a partial
run, a missing stage, or a missing UART marker is rejected rather than turned
into a seemingly complete timing report.

The SoC performance harness enables the behavioural DDR timing model.  The
generated report identifies this as a bank/row/burst timing simulation rather
than a measured board-level DDR result.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


STAGE_PREFIX = "VERILATOR_SOC_LFM2_STATIC_STAGE_DONE"
FULL_PASS_PREFIX = "VERILATOR_SOC_LFM2_STATIC_FULL_PASS"
UART_PASS_MARKER = "SOC_LFM2_STATIC_DECODE_PASS tokens=1"
RAW_TOKEN_PREFIX = "SOC_LFM2_STATIC_DECODE_TOKEN last_token_id="
FAILURE_MARKERS = (
    "VERILATOR_SOC_LFM2_STATIC_SMOKE_FAIL",
    "VERILATOR_SOC_LFM2_STATIC_SMOKE_TIMEOUT",
    "VERILATOR_SOC_LFM2_STATIC_SMOKE_SETUP_FAIL",
    "SOC_LFM2_DECODE_FAIL",
)
RESET_RELEASE_CYCLE = 100


class LFM2ProfileError(ValueError):
    """Raised when a log cannot prove a full first-token profile."""


@dataclass(frozen=True)
class CompletedProfile:
    """Validated terminal record and its ordered stage retirement records."""

    source: Path
    full_pass: Mapping[str, Any]
    stages: tuple[Mapping[str, Any], ...]
    uart_line: str
    raw_token_id: int | None


def _parse_value(value: str) -> int | float | str:
    try:
        return int(value, 0)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def parse_record(line: str, prefix: str) -> dict[str, int | float | str]:
    """Parse whitespace-delimited ``key=value`` fields following *prefix*."""

    position = line.find(prefix)
    if position < 0:
        return {}
    fields: dict[str, int | float | str] = {}
    for key, value in re.findall(
        r"([A-Za-z][A-Za-z0-9_]*)=([^\s]+)", line[position + len(prefix):]
    ):
        fields[key] = _parse_value(value)
    return fields


def _integer(record: Mapping[str, Any], key: str, default: int = 0) -> int:
    value = record.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise LFM2ProfileError(f"{key} must be an integer")
    return value


def _nonnegative(record: Mapping[str, Any], key: str, default: int = 0) -> int:
    value = _integer(record, key, default)
    if value < 0:
        raise LFM2ProfileError(f"{key} must be nonnegative")
    return value


def _uart_pass_records(text: str) -> list[str]:
    """Extract one UART PASS record from each physical transcript line.

    The bare-metal UART is decoded at bit level while the harness writes its
    own terminal ``FULL_PASS`` record immediately after observing the PASS
    substring.  Consequently the end of a UART line may be adjacent to the
    terminal record, and some Verilator schedules present the same PASS
    substring twice without a newline.  Treat a contiguous run at the start
    of one physical line as one UART observation, but retain rejection of a
    marker embedded in arbitrary host text or repeated on separate lines.
    """

    records: list[str] = []
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate.startswith(UART_PASS_MARKER):
            continue
        offset = 0
        while candidate.startswith(UART_PASS_MARKER, offset):
            offset += len(UART_PASS_MARKER)
        suffix = candidate[offset:]
        terminal_index = suffix.find(FULL_PASS_PREFIX)
        if terminal_index >= 0:
            suffix = suffix[:terminal_index]
        if suffix and not re.fullmatch(r"\s+\S.*", suffix):
            continue
        records.append(UART_PASS_MARKER + suffix)
    return records


def load_completed_profile(log_path: Path) -> CompletedProfile:
    """Load *log_path* and reject evidence short of one complete first token."""

    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise LFM2ProfileError(f"cannot read log: {error}") from error
    stages = tuple(
        record
        for line in text.splitlines()
        if (record := parse_record(line, STAGE_PREFIX))
    )
    full_passes = [
        record
        for line in text.splitlines()
        if (record := parse_record(line, FULL_PASS_PREFIX))
    ]
    if any(marker in text for marker in FAILURE_MARKERS):
        raise LFM2ProfileError("log contains a failure or timeout marker")
    if len(full_passes) != 1:
        if not full_passes:
            raise LFM2ProfileError("log has no VERILATOR_SOC_LFM2_STATIC_FULL_PASS")
        raise LFM2ProfileError("log has more than one full-pass record")
    uart_lines = _uart_pass_records(text)
    if len(uart_lines) != 1:
        raise LFM2ProfileError(f"log has no UART marker: {UART_PASS_MARKER}")
    raw_token_ids = [
        int(match.group(1))
        for match in re.finditer(
            re.escape(RAW_TOKEN_PREFIX)
            + r"([0-9]+)(?=\s|"
            + re.escape(UART_PASS_MARKER)
            + r"|"
            + re.escape(FULL_PASS_PREFIX)
            + r"|$)",
            text,
        )
    ]
    if len(raw_token_ids) > 1:
        raise LFM2ProfileError("log has more than one raw token ID record")
    profile = CompletedProfile(
        log_path,
        full_passes[-1],
        stages,
        uart_lines[0],
        raw_token_ids[0] if raw_token_ids else None,
    )
    _validate(profile)
    return profile


def _validate(profile: CompletedProfile) -> None:
    full_pass = profile.full_pass
    command_count = _nonnegative(full_pass, "token_program_commands")
    if command_count <= 0:
        raise LFM2ProfileError("token_program_commands must be positive")
    if _nonnegative(full_pass, "completed") != command_count:
        raise LFM2ProfileError("terminal completed count does not match command count")
    if _nonnegative(full_pass, "submitted") != command_count:
        raise LFM2ProfileError("terminal submitted count does not match command count")
    if _nonnegative(full_pass, "token_command_completed") != command_count:
        raise LFM2ProfileError(
            "token profile completed count does not match command count"
        )
    if _nonnegative(full_pass, "token_profile_started") != 1:
        raise LFM2ProfileError("terminal record has no started token profile")
    task_done_sum = _nonnegative(full_pass, "token_control_completed")
    for engine in ("dma", "matrix", "vector", "complex"):
        start = _nonnegative(full_pass, f"token_{engine}_start")
        done = _nonnegative(full_pass, f"token_{engine}_task_done")
        if start != done:
            raise LFM2ProfileError(
                f"token {engine} task start/done counts do not match"
            )
        task_done_sum += done
    if task_done_sum != command_count:
        raise LFM2ProfileError(
            "token completed commands do not equal control plus engine completions"
        )
    if _nonnegative(full_pass, "stage_profile_enabled") != 1:
        raise LFM2ProfileError("terminal record has no enabled stage profile")
    expected_stages = _nonnegative(full_pass, "stage_profile_count")
    if len(profile.stages) != expected_stages:
        raise LFM2ProfileError(
            f"stage record count {len(profile.stages)} does not match {expected_stages}"
        )
    if not profile.stages:
        raise LFM2ProfileError("stage profile has no stage records")
    previous_completed = 0
    for index, stage in enumerate(profile.stages):
        if not isinstance(stage.get("stage"), str) or not stage["stage"]:
            raise LFM2ProfileError(f"stage[{index}] has no stage name")
        completed = _nonnegative(stage, "completed")
        stage_commands = _nonnegative(stage, "stage_command_count")
        if completed <= previous_completed:
            raise LFM2ProfileError(f"stage[{index}] completion boundary is unordered")
        if completed - previous_completed != stage_commands:
            raise LFM2ProfileError(f"stage[{index}] command boundary is inconsistent")
        if _nonnegative(stage, "stage_profile_started") != 1:
            raise LFM2ProfileError(f"stage[{index}] profile did not start")
        previous_completed = completed
    if previous_completed != command_count:
        raise LFM2ProfileError("final stage boundary does not match command count")
    for unmapped_key in ("unmapped_ddr_read_bytes", "unmapped_ddr_write_bytes"):
        if _nonnegative(full_pass, unmapped_key) != 0:
            raise LFM2ProfileError(f"terminal record reports {unmapped_key}")


def _percent(value: int, total: int) -> str:
    return f"{100.0 * value / total:.2f}%" if total else "0.00%"


def _cycles_ms(cycles: int) -> str:
    return f"{cycles / 100_000.0:.3f}"


def _safe_difference(left: int, right: int) -> int:
    return max(0, left - right)


def _value(record: Mapping[str, Any], key: str) -> int:
    return _nonnegative(record, key)


def render_markdown(profile: CompletedProfile) -> str:
    """Return a self-contained Markdown report for a validated full profile."""

    full = profile.full_pass
    token_cycles = _value(full, "token_cycles")
    program_cycles = _value(full, "decode_program_cycles")
    if token_cycles <= 0 or program_cycles <= 0:
        raise LFM2ProfileError("terminal record has no completed token timing")
    commands = _value(full, "token_program_commands")
    npu_active = _value(full, "token_npu_core_active")
    engine_active = _value(full, "token_any_engine_active")
    pe_issues = _value(full, "token_matrix_pe_issue") + _value(
        full, "token_vector_pe_issue"
    )
    pe_denominator = pe_issues + _value(full, "token_pe_idle")
    matrix_active = _value(full, "token_matrix_active")
    vector_active = _value(full, "token_vector_active")
    complex_active = _value(full, "token_complex_active")
    dma_active = _value(full, "token_dma_active")
    axi_read_bytes = _value(full, "token_axi_read_bytes")
    axi_write_bytes = _value(full, "token_axi_write_bytes")
    state_init_cycle = _value(full, "state_init_done_cycle")
    uart_cycle = _value(full, "uart_token_pass_cycle")
    reset_to_state_init = _safe_difference(state_init_cycle, RESET_RELEASE_CYCLE)
    reset_to_uart = _safe_difference(uart_cycle, RESET_RELEASE_CYCLE)
    program_token_per_second = 100_000_000.0 / program_cycles
    lines = [
        "# LFM2 static-decode SoC 首 Token 性能报告",
        "",
        f"- 原始日志：`{profile.source}`",
        "- 完成证据：`VERILATOR_SOC_LFM2_STATIC_FULL_PASS` 与 UART 完整行 "
        f"`{profile.uart_line}` 均已出现。",
        f"- Token 静态程序：{commands:,} 条命令；终端 completed={_value(full, 'completed'):,}。",
        "- 计时口径：100 MHz RTL 调度时间线；SoC harness 启用 "
        "`DDR_SIM_ENABLE_TIMING=1`，使用 8 bank、8192-byte row、"
        "tRCD/tCL/tRP=6、tCCD=1 的行为级模型；结果仍不是板级 DDR 实测。",
        "",
        "## 完整首 Token 时间线",
        "",
        "| 区间 | Cycle | 100 MHz 时间（ms） |",
        "| --- | ---: | ---: |",
        f"| reset release → state-init 完成 | {reset_to_state_init:,} | {_cycles_ms(reset_to_state_init)} |",
        f"| state-init 完成 → decode launch | {_value(full, 'init_to_decode_launch_cycles'):,} | {_cycles_ms(_value(full, 'init_to_decode_launch_cycles'))} |",
        f"| decode launch → 首条提交 | {_value(full, 'decode_launch_to_first_submit_cycles'):,} | {_cycles_ms(_value(full, 'decode_launch_to_first_submit_cycles'))} |",
        f"| token program launch → program done | {program_cycles:,} | {_cycles_ms(program_cycles)} |",
        f"| program done → UART token | {_value(full, 'decode_done_to_uart_cycles'):,} | {_cycles_ms(_value(full, 'decode_done_to_uart_cycles'))} |",
        f"| token profile launch → UART token | {token_cycles:,} | {_cycles_ms(token_cycles)} |",
        f"| reset release → 用户看到首 token | {reset_to_uart:,} | {_cycles_ms(reset_to_uart)} |",
        "",
        "程序阶段的 100 MHz 等效吞吐为 "
        f"**{program_token_per_second:.6f} token/s**；相对 2 token/s 的 50,000,000-cycle "
        f"目标差额为 **{50_000_000 - program_cycles:,} cycle**。这仅是 DDR timing disabled 下的 RTL 调度比较口径。",
        "",
        "## Token 级占用与流量",
        "",
        "Engine active 允许重叠，不能相加为总时间；`any_engine_active` 是并集。"
        " `NPU control/queue` 为 NPU active 减去该并集，`CPU/other` 为 token timeline 减去 NPU active。",
        "",
        "| 指标 | Cycle / 数值 | 占 token timeline |",
        "| --- | ---: | ---: |",
        f"| NPU core active | {npu_active:,} | {_percent(npu_active, token_cycles)} |",
        f"| 任一 engine active（并集） | {engine_active:,} | {_percent(engine_active, token_cycles)} |",
        f"| NPU control/queue | {_safe_difference(npu_active, engine_active):,} | {_percent(_safe_difference(npu_active, engine_active), token_cycles)} |",
        f"| CPU/other | {_safe_difference(token_cycles, npu_active):,} | {_percent(_safe_difference(token_cycles, npu_active), token_cycles)} |",
        f"| DMA active | {dma_active:,} | {_percent(dma_active, token_cycles)} |",
        f"| Matrix active | {matrix_active:,} | {_percent(matrix_active, token_cycles)} |",
        f"| Vector active | {vector_active:,} | {_percent(vector_active, token_cycles)} |",
        f"| Complex active | {complex_active:,} | {_percent(complex_active, token_cycles)} |",
        f"| MIF active | {_value(full, 'token_mif_active'):,} | {_percent(_value(full, 'token_mif_active'), token_cycles)} |",
        f"| AXI read / write | {axi_read_bytes:,} B / {axi_write_bytes:,} B | — |",
        f"| CPU retired instructions | {_value(full, 'token_cpu_minstret'):,} | — |",
        f"| PE issue port active | {pe_issues:,} | {_percent(pe_issues, pe_denominator)} of issue-or-idle |",
        f"| Matrix two-inflight | {_value(full, 'token_matrix_two_inflight'):,} | {_percent(_value(full, 'token_matrix_two_inflight'), token_cycles)} |",
        "",
        "`mif_inter_request_idle`、`mif_r_gaps` 保留在逐 stage 表中作原始事务诊断，"
        "不与 token cycle 相除；它们不是互斥的 engine 状态时间。",
        "",
        "## 按编译器 Stage 的退休时间线",
        "",
        "Stage 由累计 completed-command 边界切分。每行是相邻退休边界之间的 wall-time delta，"
        "不是各 engine 独占时间；接受到下一 stage 的任务可与该窗口并行。",
        "",
        "| Stage | 类型 | 命令 | Cycle | 100 MHz（ms） | Program 占比 | DMA | Matrix | Complex | Engine 并集 | AXI read | PE issue |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if profile.raw_token_id is None:
        lines.insert(
            4,
            "- 原始 token ID：该旧固件未打印；本报告只能证明 tokenizer 输出和 token 数。",
        )
    else:
        lines.insert(4, f"- UART 原始 token ID：{profile.raw_token_id}。")
    for stage in profile.stages:
        cycles = _value(stage, "stage_cycles")
        stage_pe_issues = _value(stage, "stage_matrix_pe_issue") + _value(
            stage, "stage_vector_pe_issue"
        )
        lines.append(
            "| {name} | {kind} | {commands:,} | {cycles:,} | {milliseconds} | {share} | "
            "{dma:,} | {matrix:,} | {complex:,} | {any_engine:,} | "
            "{read_bytes:,} B | {pe_issues:,} |".format(
                name=stage["stage"],
                kind=stage.get("kind", ""),
                commands=_value(stage, "stage_command_count"),
                cycles=cycles,
                milliseconds=_cycles_ms(cycles),
                share=_percent(cycles, program_cycles),
                dma=_value(stage, "stage_dma_active"),
                matrix=_value(stage, "stage_matrix_active"),
                complex=_value(stage, "stage_complex_active"),
                any_engine=_value(stage, "stage_any_engine_active"),
                read_bytes=_value(stage, "stage_axi_read_bytes"),
                pe_issues=stage_pe_issues,
            )
        )
    stage_cycles = sum(_value(stage, "stage_cycles") for stage in profile.stages)
    grouped: dict[str, tuple[int, int, int]] = {}
    for stage in profile.stages:
        kind = str(stage.get("kind", ""))
        old_cycles, old_commands, old_count = grouped.get(kind, (0, 0, 0))
        grouped[kind] = (
            old_cycles + _value(stage, "stage_cycles"),
            old_commands + _value(stage, "stage_command_count"),
            old_count + 1,
        )
    lines.extend(
        [
            "",
            "## 按 Stage 类型聚合",
            "",
            "| 类型 | Stage 数 | 命令 | Cycle | 100 MHz（ms） | Program 占比 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for kind, (cycles, command_total, count) in sorted(
        grouped.items(), key=lambda item: -item[1][0]
    ):
        lines.append(
            f"| {kind} | {count} | {command_total:,} | {cycles:,} | "
            f"{_cycles_ms(cycles)} | {_percent(cycles, program_cycles)} |"
        )
    lines.extend(
        [
            f"| stage retirement windows 合计 | {len(profile.stages)} | {commands:,} | "
            f"{stage_cycles:,} | {_cycles_ms(stage_cycles)} | "
            f"{_percent(stage_cycles, program_cycles)} |",
            f"| program tail drain（program - stage windows） | — | — | "
            f"{_safe_difference(program_cycles, stage_cycles):,} | "
            f"{_cycles_ms(_safe_difference(program_cycles, stage_cycles))} | "
            f"{_percent(_safe_difference(program_cycles, stage_cycles), program_cycles)} |",
            "",
            "## 原始 MIF 诊断总量",
            "",
            "| 指标 | 数值 |",
            "| --- | ---: |",
            f"| MIF R beat | {_value(full, 'token_mif_r_beats'):,} |",
            f"| MIF R-gap counter | {_value(full, 'token_mif_r_gaps'):,} |",
            f"| MIF inter-request-idle counter | {_value(full, 'token_mif_inter_request_idle'):,} |",
            f"| AXI read beat | {_value(full, 'token_axi_read_beats'):,} |",
            f"| AXI write beat | {_value(full, 'token_axi_write_beats'):,} |",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="completed full-token harness log")
    parser.add_argument(
        "--output", type=Path, help="write Markdown report here instead of stdout"
    )
    parser.add_argument(
        "--expected-token",
        type=int,
        help="require one UART raw token ID matching this expected argmax",
    )
    return parser.parse_args()


def main() -> int:
    arguments = _parse_arguments()
    try:
        profile = load_completed_profile(arguments.log)
        if arguments.expected_token is not None:
            if profile.raw_token_id is None:
                raise LFM2ProfileError("log has no UART raw token ID record")
            if profile.raw_token_id != arguments.expected_token:
                raise LFM2ProfileError(
                    "UART raw token ID does not match expected value "
                    f"{arguments.expected_token}"
                )
        report = render_markdown(profile)
    except LFM2ProfileError as error:
        print(f"analyze_lfm2_static_profile: {error}")
        return 2
    if arguments.output is None:
        print(report)
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
