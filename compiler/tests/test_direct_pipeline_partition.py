"""Partition correctness: transport alignment and early complete-tile consumers."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'traditional'))
from direct_pipeline_partition import compact_elementwise_tile_elements
import npu_model_compiler as compiler
import integer_requant


class DirectPipelinePartitionTests(unittest.TestCase):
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
