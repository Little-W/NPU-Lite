from copy import deepcopy
import unittest

from compiler.traditional.npu_window_schedule import ScheduleTask
from compiler.tvm_backend.npu_stage_budget import evaluate_stage_budget


class StageBudgetTests(unittest.TestCase):
    def test_deadline_is_conditional_and_keeps_dependencies_and_source(self):
        tasks = [ScheduleTask('m', 'matrix', 100), ScheduleTask('p', 'complex', 80, ('m',)),
                 ScheduleTask('tail', 'complex', 20, ('p',))]
        operations = [dict(engine='matrix', opcode='DIRECT_GEMM'),
                      dict(engine='complex', opcode='ONLINE_SOFTMAX_PV'),
                      dict(engine='complex', opcode='REQUANTIZE')]
        before = deepcopy((tasks, operations))
        slow = evaluate_stage_budget(tasks, operations, clock_hz=1000, target_token_per_s=10)
        plan = evaluate_stage_budget(tasks, operations, matrix_fraction=.4, pv_fraction=.25,
                                     clock_hz=1000, target_token_per_s=10)
        self.assertEqual((tasks, operations), before)
        self.assertFalse(slow['budget_model_within_target'])
        self.assertTrue(plan['budget_model_within_target'])
        self.assertEqual(plan['engine_service_cycles'], dict(matrix=40, complex=40))
        self.assertFalse(plan['hardware_target_verified'])
        self.assertFalse(plan['estimated_target_is_realized'])
        self.assertTrue(plan['budget_only'])

    def test_ddr_floor_and_output_tail_cannot_be_scaled_away(self):
        tasks = [ScheduleTask('m', 'matrix', 100)]
        operations = [dict(engine='matrix', opcode='DIRECT_GEMM')]
        plan = evaluate_stage_budget(tasks, operations, matrix_fraction=.01,
            clock_hz=1000, target_token_per_s=10, ddr_cycles=120, output_tail_cycles=10)
        self.assertEqual(plan['token_budget_cycles'], 130)
        self.assertFalse(plan['budget_model_within_target'])
        with self.assertRaises(ValueError):
            evaluate_stage_budget(tasks, operations, matrix_fraction=0)


if __name__ == '__main__':
    unittest.main()
