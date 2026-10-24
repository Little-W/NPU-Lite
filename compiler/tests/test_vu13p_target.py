from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'traditional'))
import npu_model_compiler as compiler


class Vu13pTargetTests(unittest.TestCase):
    def test_compiler_geometry_matches_physical_array(self) -> None:
        document = {
            'schema_version': 1, 'model': {'name': 'upper_l1'},
            'inputs': [{'name': 'x', 'shape': [1, 128], 'dtype': 'int8'}],
            'constants': [{'name': 'w', 'shape': [128, 16],
                           'dtype': 'int4', 'data': [1] * 2048}],
            'operators': [{'name': 'projection', 'type': 'MatMul',
                           'inputs': ['x', 'w'], 'outputs': ['y'],
                           'attributes': {'output_dtype': 'int32'}}],
            'outputs': ['y'],
        }
        for pe in (4, 8, 16, 128):
            with self.subTest(physical_pes=pe):
                target = compiler.TargetConfig(matrix_physical_pes=pe)
                result = compiler.compile_model_document(document, target=target)
                matrices = [task for task in result.tasks if task.opcode == 'DIRECT_GEMM']
                self.assertTrue(matrices)
                for task in matrices:
                    self.assertLess(task.descriptor['common']['src0']['addr'], 2 << 20)
                    self.assertEqual(task.planning['physical_pe_count'], pe)
                    self.assertEqual(task.planning['active_pe_count'], pe)
                    self.assertEqual(task.planning['base_multiplier_count'], pe * 8)
                    self.assertEqual(task.planning['logical_macs_per_cycle'], pe * 8)

    def test_shared_array_handles_prefill_rows_and_tails(self) -> None:
        for rows in (2, 3, 4, 8, 16, 17):
            with self.subTest(rows=rows):
                document = {
                    'schema_version': 1, 'model': {'name': 'prefill'},
                    'inputs': [{'name': 'x', 'shape': [rows, 128], 'dtype': 'int8'}],
                    'constants': [{'name': 'w', 'shape': [128, 16],
                                   'dtype': 'int4', 'data': [1] * 2048}],
                    'operators': [{'name': 'projection', 'type': 'MatMul',
                                   'inputs': ['x', 'w'], 'outputs': ['y'],
                                   'attributes': {'output_dtype': 'int32'}}],
                    'outputs': ['y'],
                }
                result = compiler.compile_model_document(
                    document, target=compiler.TargetConfig(matrix_physical_pes=128))
                matrices = [t for t in result.tasks if t.opcode == 'DIRECT_GEMM']
                self.assertEqual(len(matrices), (rows + 15) // 16)
                for task in matrices:
                    self.assertEqual(task.planning['active_pe_count'], 128)
                    self.assertEqual(task.planning['logical_macs_per_cycle'], 1024)
                    self.assertLessEqual(task.planning['m'], 16)

    def test_aref_uses_high_address_and_lref_rejects_truncation(self) -> None:
        tensor = {'addr': 0x180000, 'space': 'l1', 'dtype': 'int8'}
        self.assertEqual(compiler.npu_assembler.encode_aref(tensor, {}, 'high'), 0x180000)
        with self.assertRaises(compiler.npu_assembler.CompileError):
            compiler.npu_assembler.encode_lref(tensor, 6, 14, 'compact')

    def test_rejects_unsupported_physical_configuration(self) -> None:
        for pe in (0, 12, 32, True):
            with self.assertRaises(compiler.ModelCompileError):
                compiler.validate_target(compiler.TargetConfig(matrix_physical_pes=pe))
        with self.assertRaises(compiler.ModelCompileError):
            compiler.validate_target(compiler.TargetConfig(l1_bytes=4 << 20))

    def test_raw_assembler_rejects_int4_activation(self) -> None:
        # Bypass the model compiler: even hand-authored commands must not
        # advertise an arithmetic mode absent from RTL and CModel.
        common = {
            'src0': {'addr': 0, 'space': 'l1', 'dtype': 'int4'},
            'src1': {'addr': 0x100, 'space': 'l1', 'dtype': 'int4'},
            'dst': {'addr': 0x200, 'space': 'l1', 'dtype': 'int32'},
        }
        with self.assertRaisesRegex(compiler.npu_assembler.CompileError, 'input A'):
            compiler.npu_assembler.encode_matrix_payload(
                'DIRECT_GEMM', common, {'m': 1, 'n': 16, 'k': 16}, {}, 'raw')


if __name__ == '__main__':
    unittest.main()
