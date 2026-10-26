#!/usr/bin/env python3
"""Derive Matrix/PV service deadlines from real IR; never certify a hardware speedup."""
import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from compiler.traditional.npu_task_cost import CostModel, FEATURE_KEY_VERSION
from compiler.traditional.npu_window_schedule import dependency_graph
from compiler.tvm_backend.npu_schedule_screen import build_tasks, expand_context, traffic_floor, event_contract_audit
from compiler.tvm_backend.npu_stage_budget import evaluate_stage_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--document', type=Path, required=True, help='already scheduled IR')
    parser.add_argument('--cost-profile', type=Path, required=True)
    parser.add_argument('--context-tokens', type=int, default=1024)
    parser.add_argument('--target', type=float, default=10.)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    profile = json.loads(args.cost_profile.read_text())
    if (profile.get('schema') != 'transformer_npu.task_service_profile.v1'
            or profile.get('feature_key_version') != FEATURE_KEY_VERSION):
        parser.error('cost profile contract mismatch')
    provenance = profile['provenance']
    clock = int(provenance['clock_hz'])
    bus_bytes = int(provenance['npu_axi_bits'])//8
    observed = {tuple(r['features']): r['cycles'] for r in profile['records']}
    reference = int(provenance.get('group_service_reference_cycles', 55))
    document = json.loads(args.document.read_text())
    model = CostModel(observed, bound='high', group_cycles=reference, calibration_group_cycles=reference)
    audit = event_contract_audit(document, build_tasks(document, model))
    if not audit['deployable_event_contract']:
        parser.error('input IR has unencoded cross-engine dependencies')
    expanded = expand_context(document, args.context_tokens)
    tasks = build_tasks(expanded, model, for_reorder=False)
    graph = dependency_graph(tasks)
    traffic = traffic_floor(expanded, bytes_per_cycle=bus_bytes, efficiency=.8)
    # Same conservative text-complete tail as estimate_npu_token; not measured.
    tail = 50_000+ceil(8*10*clock/115200)
    trials = []
    for matrix, pv in ((1., 1.), (.8, 1.), (.6, 1.), (.5, 1.),
                       (.6, .5), (.5, .5), (.5, .25), (.4, .25), (.4, .125)):
        trials.append(evaluate_stage_budget(tasks, expanded['operations'],
            matrix_fraction=matrix, pv_fraction=pv, graph=graph, window=args.window,
            clock_hz=clock, target_token_per_s=args.target,
            ddr_cycles=traffic['estimated_cycles'], output_tail_cycles=tail))
    report = dict(schema='transformer_npu.stage_budget.v1', budget_only=True,
        context_tokens=args.context_tokens, clock_hz=clock, target_token_per_s=args.target,
        target_cycles=int(clock/args.target), calibration_bound='high',
        input_sha256=hashlib.sha256(args.document.read_bytes()).hexdigest(),
        cost_profile_sha256=hashlib.sha256(args.cost_profile.read_bytes()).hexdigest(),
        calibration_provenance=provenance, event_contract_audit=audit,
        ddr_traffic=traffic, assumed_output_tail_cycles=tail,
        trials=trials, hardware_target_verified=False, semantic_acceptance=False,
        notes=['Inverse service budgets, not predicted gains from increasing PE/lane counts.',
               'Whole Matrix/PV task budgets include memory, feedback, setup and completion.',
               'Existing dependency graph, eight-slot admission and DDR traffic are preserved.',
               'Missing shapes retain the existing analytical high-cost screening assumption.',
               'New RTL must meet each shape deadline under arbitration before ordinary estimates can use it.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    for trial in trials:
        print(trial['required_whole_task_fractions'], trial['conditional_token_per_s'],
              'conditional_budget_only', flush=True)


if __name__ == '__main__':
    main()
