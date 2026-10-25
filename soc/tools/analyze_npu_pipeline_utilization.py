#!/usr/bin/env python3
"""从 SoC 累计遥测生成可复核的流水、并行与有效带宽分析。仅处理周期计数，不推断 token/s。"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path

FIELDS = re.compile(r"\b([a-zA-Z][a-zA-Z0-9_]*)=(0x[0-9a-fA-F]+|[0-9]+)(?=\s|$)")


def snapshots(path: Path):
    with path.open(errors="replace") as stream:
        for line in stream:
            if "_PROGRESS " not in line or "sim_cycles=" not in line:
                continue
            values = {key: int(value, 16 if value.startswith('0x') else 10)
                      for key, value in FIELDS.findall(line)}
            if "matrix_active" in values:
                yield values


def analyze(end: dict[str, int], begin: dict[str, int] | None = None,
            *, clock_hz: int = 200_000_000, bus_bits: int = 256) -> dict:
    if bus_bits not in (64, 128, 256) or clock_hz <= 0:
        raise ValueError("bus_bits must be 64/128/256; clock_hz must be positive")
    start = begin or {}
    cycles = end['sim_cycles'] - start.get('sim_cycles', 0)
    if cycles <= 0:
        raise ValueError("observation interval must contain positive cycles")
    def delta(key):
        if key not in end:
            return None
        value = end[key] - start.get(key, 0)
        if value < 0:
            raise ValueError(f"counter reset or mixed runs: {key}")
        return value
    def fraction(key):
        n = delta(key)
        return None if n is None else n / cycles
    def ratio(numerator, denominator):
        a, b = delta(numerator), delta(denominator)
        return None if a is None or not b else a / b
    engines = {name: fraction(name) for name in
               ('dma_active', 'matrix_active', 'complex_active', 'npu_any_active')}
    overlap = {
        'matrix_complex_fraction': fraction('matrix_complex_overlap_cycles'),
        'complex_busy_overlapped_fraction': ratio('matrix_complex_overlap_cycles', 'complex_active'),
        'matrix_busy_overlapped_fraction': ratio('matrix_complex_overlap_cycles', 'matrix_active'),
        'dma_matrix_fraction': fraction('dma_matrix_overlap_cycles'),
        'read_write_fraction': fraction('soc_ddr_read_write_overlap_cycles'),
    }
    stages = {key: fraction(key) for key in (
        'group_requant_accum_cycles', 'group_requant_reduce_cycles',
        'group_requant_final_cycles', 'group_requant_profile_cycles',
        'group_requant_activation_cycles', 'group_requant_direct_wait_cycles',
        'group_requant_accum_epilogue_cycles', 'group_requant_final_datapath_cycles',
        'complex_dynamic_a8', 'complex_fp32_scale', 'complex_online_softmax_pv',
        'complex_requant', 'complex_fp32_mul_scale_opcode')}
    # 原生宽 DMA 绕过旧 MIF 观察点，必须选实际 DDR/AXI 握手拍。
    read_key = 'soc_ddr_read_beats' if 'soc_ddr_read_beats' in end else 'axi_read_beats'
    write_key = 'soc_ddr_write_beats' if 'soc_ddr_write_beats' in end else 'axi_write_beats'
    read, write = delta(read_key), delta(write_key)
    bandwidth = {
        'beat_bytes': bus_bits // 8,
        'reference_bytes_per_second_per_direction': clock_hz * (bus_bits // 8),
        'read_beat_fraction': None if read is None else read / cycles,
        'write_beat_fraction': None if write is None else write / cycles,
        'read_bytes_per_second': None if read is None else read / cycles * clock_hz * (bus_bits // 8),
        'write_bytes_per_second': None if write is None else write / cycles * clock_hz * (bus_bits // 8),
        'counter_sources': [read_key, write_key],
    }
    # contract 1 是外层任务结束时读取/复用 Direct 局部计数，不能计算真实全程 PE 利用率。
    pe = {'contract': end.get('matrix_perf_contract', 1), 'reliable': False}
    if pe['contract'] == 2 and (begin is None or begin.get('matrix_perf_contract') == 2):
        pe.update(reliable=True,
                  active_slots_per_window=ratio('matrix_active_pe_slots', 'matrix_available_pe_slots'),
                  active_step_fraction=fraction('matrix_active_step_cycles'),
                  compute_window_fraction=fraction('matrix_compute_window_cycles'))
    return {
        'schema': 'transformer_npu.pipeline_utilization.v1',
        'start_cycles': start.get('sim_cycles', 0), 'end_cycles': end['sim_cycles'],
        'observation_cycles': cycles, 'clock_hz': clock_hz,
        'engine_busy_fraction': engines, 'overlap': overlap,
        'stage_fraction_of_total': stages, 'bandwidth': bandwidth, 'pe': pe,
        'l1_stall_fraction': {key: fraction(key) for key in
                              ('dma_l1_stalls', 'matrix_l1_stalls', 'complex_l1_stalls')},
        'notes': [
            'Engine busy includes waiting and control; it is not MAC occupancy.',
            'Stage counters overlap; do not add these fractions.',
            'Read/write rates are separate AXI directions; DDR channels share physical timing/bandwidth.',
            'Old MIF idle counters omit native DMA and cannot represent DDR bus idle.',
            'No token/s is inferred from partial prefill telemetry.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--clock-hz', type=int, default=200_000_000)
    parser.add_argument('--bus-bits', type=int, default=256)
    parser.add_argument('--delta', action='store_true', help='分析第一、最后一条 progress 之间的区间')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    first = last = None
    for entry in snapshots(args.log):
        if first is None:
            first = entry
        last = entry
    if last is None:
        parser.error('no SoC progress snapshots found')
    report = analyze(last, first if args.delta else None, clock_hz=args.clock_hz, bus_bits=args.bus_bits)
    result = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end='')


if __name__ == '__main__':
    main()
