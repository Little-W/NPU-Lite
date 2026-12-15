#!/usr/bin/env python3
"""Screen the real compiler IR in seconds; optional short RTL cost-log calibration."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from compiler.traditional.npu_task_cost import parse_cost_trace, parse_dma_segment_trace, parse_dma_transpose_trace, FEATURE_KEY_VERSION
from compiler.tvm_backend.npu_schedule_screen import screen_document, screen_prefill_document


def main():
    analysis_start = time.perf_counter()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--document', type=Path, required=True)
    p.add_argument('--cost-log', type=Path, action='append', default=[])
    p.add_argument('--fallback-cost-log', type=Path, action='append', default=[],
                   help='isolated RTL costs for shapes absent in the SoC calibration')
    p.add_argument('--dma-segment-cost-log', type=Path, action='append', default=[],
                   help='completed real-bank PACK/SPLIT microbench, missing SoC shapes only')
    p.add_argument('--dma-transpose-cost-log', type=Path, action='append', default=[],
                   help='completed real-bank transpose microbench, missing SoC shapes only')
    p.add_argument('--cost-profile', type=Path)
    p.add_argument('--write-cost-profile', type=Path)
    p.add_argument('--calibration-manifest', type=Path)
    p.add_argument('--context-tokens', type=int, default=1, help='actual history, not reserved KV capacity')
    p.add_argument('--clock-hz', type=int, default=200_000_000)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--issue-cycles', type=int, default=4)
    p.add_argument('--group-service-cycles', type=int, help='override calibration reference; an unimplemented hardware scenario')
    p.add_argument('--target', type=float, default=10.)
    p.add_argument('--ddr-bytes-per-cycle', type=int, default=32)
    p.add_argument('--matrix-l1-data-bits', type=int, default=256,
                   help='physical Matrix L1 return width; must match the service profile')
    p.add_argument('--l1-banks', type=int, default=16)
    p.add_argument('--complex-native-fma', action=argparse.BooleanOptionalAction,
                   default=False, help='short native FP16/FP32 input path; must match measured costs')
    p.add_argument('--ddr-efficiency', type=float, default=0.8)
    p.add_argument('--cpu-tail-cycles', type=int, default=50000)
    p.add_argument('--uart-baud', type=int, default=115200)
    p.add_argument('--text-bytes-per-token', type=float, default=8.)
    p.add_argument('--optimize', action='store_true')
    p.add_argument('--prefill-tokens', type=int, default=0, help='optional prompt token count to estimate TTFT with prefill_command_count LM Head skipping')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--write-document', type=Path)
    a = p.parse_args()
    if a.clock_hz <= 0 or a.target <= 0:
        p.error('clock and target must be positive')
    if a.write_document and not a.optimize:
        p.error('--write-document requires --optimize')
    if a.matrix_l1_data_bits not in (256, 512, 1024, 2048, 4096) or a.l1_banks not in (4, 8, 16, 32, 64):
        p.error('unsupported Matrix L1 width or bank count')
    raw = a.document.read_bytes()
    observations = {}
    provenance = {}
    fallback_shapes = []
    if a.cost_profile:
        profile = json.loads(a.cost_profile.read_text())
        if profile.get('schema') != 'transformer_npu.task_service_profile.v1':
            p.error('unsupported cost-profile schema')
        if profile.get('feature_key_version') != FEATURE_KEY_VERSION:
            p.error('cost-profile shape key version differs; rebuild from the raw task trace')
        provenance = profile.get('provenance', {})
        fallback_shapes = profile.get('unit_only_shapes', [])
        for record in profile['records']:
            if not record['cycles'] or any(not isinstance(n, int) or n < 1 for n in record['cycles']):
                p.error('profile contains invalid service cycles')
            observations[tuple(record['features'])] = record['cycles']
    for log in a.cost_log:
        for key, values in parse_cost_trace(log.read_text(errors='replace')).items():
            observations.setdefault(key, []).extend(values)
    for log in a.fallback_cost_log:
        for key, values in parse_cost_trace(log.read_text(errors='replace')).items():
            # Isolated PV tests cover explicit mode/dtype/valid-row semantics.
            # Other Complex routes still need additional numeric/broadcast
            # discriminators before an isolated test can fill a SoC shape.
            if key[:2] != ('complex', 0x90):
                continue
            if key not in observations:
                observations[key] = values
                fallback_shapes.append(key)
    for log in a.dma_segment_cost_log:
        for key, values in parse_dma_segment_trace(log.read_text(errors='replace')).items():
            if key not in observations:
                observations[key] = values
                fallback_shapes.append(key)
    for log in a.dma_transpose_cost_log:
        for key, values in parse_dma_transpose_trace(log.read_text(errors='replace')).items():
            if key not in observations:
                observations[key] = values
                fallback_shapes.append(key)
    if a.calibration_manifest:
        manifest = json.loads(a.calibration_manifest.read_text())
        if not manifest.get('source_files_stable_through_build'):
            p.error('calibration build did not prove source stability')
        provenance = {k: manifest[k] for k in ('clock_hz', 'ddr_timing',
            'matrix_physical_pes', 'complex_online_pv_lanes', 'npu_axi_bits',
            'system_axi_bits', 'binary_sha256', 'simulation_threads')}
        provenance['manifest_sha256'] = hashlib.sha256(a.calibration_manifest.read_bytes()).hexdigest()
        provenance['rtl_features'] = {k: manifest[k] for k in (
            'dma_segment_pipeline', 'matrix_natural_width_decode',
            'matrix_early_half', 'complex_registered_row_boundary',
            'dma_transpose_pipeline') if k in manifest}
        for key in ('matrix_l1_data_bits', 'l1_banks', 'complex_native_fma',
                    'group_service_reference_cycles'):
            if key in manifest:
                provenance[key] = manifest[key]
        if 'group_service_reference_cycles' not in provenance and a.matrix_l1_data_bits == 256:
            provenance['group_service_reference_cycles'] = 54 if manifest.get('matrix_early_half') else 55
    if provenance and (provenance.get('matrix_physical_pes') != 128 or
            provenance.get('matrix_l1_data_bits', 256) != a.matrix_l1_data_bits or
            provenance.get('l1_banks', 16) != a.l1_banks or
            provenance.get('complex_native_fma', False) != a.complex_native_fma or
            provenance.get('complex_online_pv_lanes') != 8 or
            provenance.get('npu_axi_bits') != a.ddr_bytes_per_cycle*8 or
            provenance.get('clock_hz') != a.clock_hz):
        p.error('cost profile hardware/clock differs from this screening configuration')
    if not provenance and (a.matrix_l1_data_bits != 256 or a.l1_banks != 16):
        p.error('new L1 geometry requires a matching measured cost profile')
    if not provenance and a.complex_native_fma:
        p.error('native FMA requires a matching measured cost profile')
    if a.matrix_l1_data_bits != 256 and 'group_service_reference_cycles' not in provenance:
        p.error('wide L1 profile requires a measured group service reference')
    group_reference = provenance.get('group_service_reference_cycles', 55)
    if isinstance(group_reference, bool) or not isinstance(group_reference, int) or group_reference < 1:
        p.error('invalid measured group service reference')
    document_obj = json.loads(raw)
    report, candidate = screen_document(document_obj, context_tokens=a.context_tokens,
        observations=observations, clock_hz=a.clock_hz, window=a.window,
        issue_cycles=a.issue_cycles, group_cycles=group_reference if a.group_service_cycles is None else a.group_service_cycles,
        calibration_group_cycles=group_reference,
        target_token_per_s=a.target, optimize=a.optimize,
        ddr_bytes_per_cycle=a.ddr_bytes_per_cycle, ddr_efficiency=a.ddr_efficiency,
        cpu_tail_cycles=a.cpu_tail_cycles, uart_baud=a.uart_baud,
        text_bytes_per_token=a.text_bytes_per_token)
    if a.prefill_tokens > 0:
        report['prefill_ttft'] = screen_prefill_document(
            document_obj, prefill_tokens=a.prefill_tokens, observations=observations,
            clock_hz=a.clock_hz, window=a.window, issue_cycles=a.issue_cycles,
            group_cycles=group_reference if a.group_service_cycles is None else a.group_service_cycles,
            calibration_group_cycles=group_reference, target_token_per_s=a.target,
            optimize=a.optimize, ddr_bytes_per_cycle=a.ddr_bytes_per_cycle,
            ddr_efficiency=a.ddr_efficiency, cpu_tail_cycles=a.cpu_tail_cycles,
            uart_baud=a.uart_baud, text_bytes_per_token=a.text_bytes_per_token,
        )
    report['input_document'] = str(a.document)
    report['l1_geometry'] = dict(matrix_read_data_bits=a.matrix_l1_data_bits,
        banks=a.l1_banks, peak_read_bytes_per_cycle=min(a.matrix_l1_data_bits//8, a.l1_banks*8))
    report['complex_native_fma'] = a.complex_native_fma
    report['input_sha256'] = hashlib.sha256(raw).hexdigest()
    report['cost_logs'] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in a.cost_log}
    report['fallback_cost_logs'] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in a.fallback_cost_log}
    report['dma_segment_cost_logs'] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in a.dma_segment_cost_log}
    report['dma_transpose_cost_logs'] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in a.dma_transpose_cost_log}
    report['unit_only_calibrated_shapes'] = fallback_shapes
    report['calibration_provenance'] = provenance
    report['analysis_wall_seconds'] = time.perf_counter()-analysis_start
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    if a.write_cost_profile:
        a.write_cost_profile.write_text(json.dumps(dict(
            schema='transformer_npu.task_service_profile.v1', provenance=provenance,
            feature_key_version=FEATURE_KEY_VERSION,
            records=[dict(features=k, cycles=v) for k, v in sorted(observations.items(), key=lambda x: str(x[0]))],
            unit_only_shapes=fallback_shapes), ensure_ascii=False, indent=2)+'\n')
    if a.write_document:
        if not report['event_contract_audit']['deployable_event_contract']:
            p.error('candidate has estimator-only cross-engine edges; report saved, deployment IR refused')
        a.write_document.write_text(json.dumps(candidate, ensure_ascii=False)+'\n')
    print(json.dumps(dict(output=str(a.output), estimated_token_per_s={k:v['estimated_token_per_s']
          for k,v in report['bounds'].items()}, moved=report['reordered_operations'],
          current_program_token_per_s={k:v['estimated_token_per_s'] for k,v in report['current_program_bounds'].items()},
          candidate_deployable=report['event_contract_audit']['deployable_event_contract'],
          analysis_wall_seconds=report['analysis_wall_seconds'],
          hardware_target_verified=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
