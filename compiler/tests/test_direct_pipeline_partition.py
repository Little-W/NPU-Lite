"""Partition correctness: transport alignment and early complete-tile consumers."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'traditional'))
from direct_pipeline_partition import (
    compact_elementwise_tile_elements, direct_weight_prefetch_ranges,
    matrix_complex_row_tile,
)
import npu_model_compiler as compiler
import integer_requant


class DirectPipelinePartitionTests(unittest.TestCase):
    def test_row_pipeline_aligns_complete_reduction_rows(self):
        self.assertEqual(matrix_complex_row_tile(16, 16, 8, 8), 16)
        self.assertEqual(matrix_complex_row_tile(32, 64, 8, 16), 4)
        self.assertEqual(matrix_complex_row_tile(16, 8, 8, 8), 32)
        for k in (8, 16, 32, 48, 64):
            for n in (8, 16, 32, 48, 64):
                for source in (8, 16, 32):
                    for output in (8, 16, 32):
                        tile = matrix_complex_row_tile(k, n, source, output)
                        self.assertEqual(tile * k * source % 512, 0)
                        self.assertEqual(tile * n * output % 512, 0)
                        self.assertLessEqual(tile, 32)
        # No silent byte/nibble padding when a required quantum is too large.
        self.assertEqual(matrix_complex_row_tile(1, 1, 4, 4), 32)

    def test_prefetch_ranges_cover_each_byte_once_and_amortize_small_transfers(self):
        self.assertEqual(direct_weight_prefetch_ranges(8192, 256, 8), ((0, 8192),))
        for panel in (1024, 7168, 35840):
            total = 17 * panel - 32
            ranges = direct_weight_prefetch_ranges(total, panel, 8)
            self.assertEqual(sum(count for _, count in ranges), total)
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][0] + ranges[-1][1], total)
            for (start, count), (next_start, _) in zip(ranges, ranges[1:]):
                self.assertEqual(start + count, next_start)
                self.assertEqual(start % 64, 0)
                self.assertEqual(start % panel, 0)

    def test_panel_consumers_wait_for_only_their_required_weight_load(self):
        params = integer_requant.prepare_qrequant_parameters(0.00390625, 0.015625, 0, 'int8')
        document = {
            'schema_version': 1, 'model': {'name': 'direct_weight_window'},
            'inputs': [{'name': 'x', 'shape': [1, 896], 'dtype': 'int8'}],
            'constants': [
                {'name': 'w', 'shape': [896, 256], 'dtype': 'int4', 'data': [1] * (896 * 256)},
                {'name': 'params', 'shape': [16], 'dtype': 'int32', 'data': list(params.words())},
            ],
            'operators': [
                {'name': 'matrix', 'type': 'MatMul', 'inputs': ['x', 'w'], 'outputs': ['acc'],
                 'attributes': {'output_dtype': 'int32'}},
                {'name': 'rq', 'type': 'Requantize', 'inputs': ['acc'], 'outputs': ['y'],
                 'attributes': {'output_dtype': 'int8', 'quant_params': 'params'}},
            ], 'outputs': ['y'],
        }
        result = compiler.compile_model_document(document, compiler.TargetConfig())
        tasks = result.tasks
        loads = [t for t in tasks if t.planning.get('direct_panel_prefetch')]
        matrices = [t for t in tasks if t.opcode == 'DIRECT_GEMM']
        self.assertEqual(len(loads), 4)
        positions = {t.name: i for i, t in enumerate(tasks)}
        self.assertLess(positions[matrices[0].name], positions[loads[-1].name])
        dependencies = compiler.task_dependencies(tasks, result.tensors)
        def ancestors(name):
            pending = list(dependencies[name]); visited = set()
            while pending:
                dep = pending.pop()
                if dep not in visited:
                    visited.add(dep); pending.extend(dependencies[dep])
            return visited
        for matrix in matrices:
            self.assertTrue(matrix.read_spans)
            required = ancestors(matrix.name)
            b_name, b_start, b_count = matrix.read_spans[1]
            for load in loads:
                name, start, count = load.write_spans[0]
                if name == b_name and b_start < start + count and start < b_start + b_count:
                    self.assertIn(load.name, required)
            self.assertNotIn(loads[-1].name, ancestors(matrices[0].name))

    def test_packed_and_wide_outputs_keep_both_endpoints_aligned(self):
        for source in (4, 8, 16, 32):
            for output in (4, 8, 16, 32):
                for window in (1, 8, 16, 32):
                    tile = compact_elementwise_tile_elements(source, output, window)
                    self.assertLessEqual(tile, 256)
                    self.assertEqual(tile % 16, 0)
                    self.assertEqual((tile * source) % 512, 0)
                    self.assertEqual((tile * output) % 512, 0)
        self.assertLess(compact_elementwise_tile_elements(32, 8, 8), 256)

    def test_compiler_admits_complete_output_tiles_before_remaining_matrix(self):
        params = integer_requant.prepare_qrequant_parameters(0.00390625, 0.015625, 0, 'int8')
        document = {
            'schema_version': 1, 'model': {'name': 'compact_consumer_window'},
            'inputs': [{'name': 'x', 'shape': [1, 32], 'dtype': 'int8'}],
            'constants': [
                {'name': 'w', 'shape': [32, 512], 'dtype': 'int4', 'data': [1] * (32 * 512)},
                {'name': 'params', 'shape': [16], 'dtype': 'int32', 'data': list(params.words())},
            ],
            'operators': [
                {'name': 'matrix', 'type': 'MatMul', 'inputs': ['x', 'w'], 'outputs': ['acc'],
                 'attributes': {'output_dtype': 'int32'}},
                {'name': 'rq', 'type': 'Requantize', 'inputs': ['acc'], 'outputs': ['y'],
                 'attributes': {'output_dtype': 'int8', 'quant_params': 'params'}},
            ], 'outputs': ['y'],
        }
        result = compiler.compile_model_document(document, compiler.TargetConfig(task_entries=8))
        compute = [op for op in result.runtime['operations'] if op['engine'] in ('matrix', 'complex')]
        first_consumer = next(i for i, op in enumerate(compute) if op['engine'] == 'complex')
        last_producer = max(i for i, op in enumerate(compute) if op['engine'] == 'matrix')
        self.assertLess(first_consumer, last_producer)
        consumers = [task for task in result.tasks if task.engine == 'complex']
        self.assertEqual(sum(task.descriptor['complex']['length'] for task in consumers), 512)
        self.assertGreater(len(consumers), 2)
        for task in consumers:
            common = task.descriptor['common']
            self.assertEqual(common['src0']['addr'] % 64, 0)
            self.assertEqual(common['dst']['addr'] % 64, 0)
            self.assertTrue(task.read_spans)
            self.assertTrue(task.write_spans)


if __name__ == '__main__':
    unittest.main()
