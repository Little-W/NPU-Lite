"""A wider wire must not silently inherit narrow-port service measurements."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from compiler.traditional.npu_task_cost import FEATURE_KEY_VERSION

ROOT = Path(__file__).resolve().parents[2]


class L1ProfileGeometryTests(unittest.TestCase):
    def run_estimator(self, *, geometry=None, profile=True, extra=()):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            document = dict(schema_version=1, tensors={}, operations=[dict(
                name='fill', engine='dma', opcode='FILL', fields=dict(
                    common=dict(dst=dict(addr=0x1000, space='l1', dtype='int8')),
                    dma=dict(count=8, fill_value=0)))])
            (d/'ir.json').write_text(json.dumps(document))
            args = [sys.executable, str(ROOT/'soc/tools/estimate_npu_token.py'),
                    '--document', str(d/'ir.json'), '--output', str(d/'out.json'), *extra]
            if profile:
                provenance = dict(matrix_physical_pes=128, complex_online_pv_lanes=8,
                                  npu_axi_bits=256, clock_hz=200_000_000)
                provenance.update(geometry or {})
                (d/'profile.json').write_text(json.dumps(dict(
                    schema='transformer_npu.task_service_profile.v1', records=[],
                    feature_key_version=FEATURE_KEY_VERSION, provenance=provenance)))
                args.extend(['--cost-profile', str(d/'profile.json')])
            p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
            result = json.loads((d/'out.json').read_text()) if (d/'out.json').exists() else None
            return p, result

    def test_legacy_profile_is_explicitly_256_bits_16_banks(self):
        p, report = self.run_estimator()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(report['l1_geometry']['matrix_read_data_bits'], 256)
        self.assertEqual(report['l1_geometry']['banks'], 16)

    def test_old_costs_cannot_certify_the_new_wide_target(self):
        p, report = self.run_estimator(extra=['--matrix-l1-data-bits', '4096', '--l1-banks', '64'])
        self.assertEqual(p.returncode, 2)
        self.assertIn('hardware/clock differs', p.stderr)
        self.assertIsNone(report)

    def test_explicit_matching_geometry_is_reported(self):
        p, report = self.run_estimator(geometry=dict(matrix_l1_data_bits=4096, l1_banks=64,
            group_service_reference_cycles=20),
            extra=['--matrix-l1-data-bits', '4096', '--l1-banks', '64'])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(report['l1_geometry']['peak_read_bytes_per_cycle'], 512)

    def test_wide_target_without_measurements_is_rejected(self):
        p, _ = self.run_estimator(profile=False, extra=['--matrix-l1-data-bits', '4096', '--l1-banks', '64'])
        self.assertEqual(p.returncode, 2)
        self.assertIn('requires a matching measured cost profile', p.stderr)

    def test_native_input_cannot_inherit_old_fma_costs(self):
        p, report = self.run_estimator(extra=['--complex-native-fma'])
        self.assertEqual(p.returncode, 2)
        self.assertIn('hardware/clock differs', p.stderr)
        self.assertIsNone(report)

    def test_matching_native_fma_is_reported(self):
        p, report = self.run_estimator(geometry=dict(complex_native_fma=True),
            extra=['--complex-native-fma'])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(report['complex_native_fma'])

    def test_wide_geometry_does_not_inherit_old_55_cycle_group(self):
        p, report = self.run_estimator(geometry=dict(matrix_l1_data_bits=4096, l1_banks=64),
            extra=['--matrix-l1-data-bits', '4096', '--l1-banks', '64'])
        self.assertEqual(p.returncode, 2)
        self.assertIn('measured group service reference', p.stderr)
        self.assertIsNone(report)
