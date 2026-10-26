"""Invert a token deadline into whole-task service budgets, not hardware claims.

Keep the actual IR, finite window, dependencies, traffic and output tail. This
is sensitivity analysis: a half Matrix budget requires half the *whole task*
latency, including L1/profile/control, not merely twice the peak MAC count.
"""
from dataclasses import replace
from math import ceil

from compiler.traditional.npu_window_schedule import simulate_window


def evaluate_stage_budget(tasks, operations, *, matrix_fraction=1., pv_fraction=1.,
                          graph=None, window=8, issue_cycles=4, clock_hz=200_000_000,
                          target_token_per_s=10., ddr_cycles=0, output_tail_cycles=0):
    if (not 0 < matrix_fraction <= 1 or not 0 < pv_fraction <= 1
            or clock_hz <= 0 or target_token_per_s <= 0
            or ddr_cycles < 0 or output_tail_cycles < 0 or len(tasks) != len(operations)):
        raise ValueError('invalid stage budget')
    budgeted = []
    for task, op in zip(tasks, operations):
        factor = (matrix_fraction if op['engine'] == 'matrix' else
                  pv_fraction if op['engine'] == 'complex'
                  and op['opcode'] == 'ONLINE_SOFTMAX_PV' else 1.)
        budgeted.append(replace(task, cycles=max(1, ceil(task.cycles*factor))))
    result = simulate_window(budgeted, window=window, issue_cycles=issue_cycles, _graph=graph)
    result.pop('intervals')
    result['graph_budget_cycles'] = result.pop('estimated_cycles')
    result['token_budget_cycles'] = max(result['graph_budget_cycles'], ddr_cycles)+output_tail_cycles
    result['conditional_token_per_s'] = clock_hz/result['token_budget_cycles']
    result['budget_model_within_target'] = result['token_budget_cycles'] <= clock_hz/target_token_per_s
    result['required_whole_task_fractions'] = dict(matrix=matrix_fraction, online_pv=pv_fraction)
    result.update(budget_only=True, hardware_projection=True, hardware_target_verified=False,
                  semantic_acceptance=False, estimated_target_is_realized=False)
    return result
