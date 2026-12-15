import tempfile
import unittest
from pathlib import Path
from analyze_npu_pipeline_utilization import analyze, snapshots, analyze_pe_activity


class PipelineUtilizationTest(unittest.TestCase):
    def test_bus_uses_native_axi_not_old_mux(self):
        result = analyze(dict(sim_cycles=1000, matrix_active=700, complex_active=120,
                              matrix_complex_overlap_cycles=40, axi_read_beats=240,
                              axi_write_beats=1, mif_r_beats=2, mif_no_request_idle=998))
        self.assertEqual(result['bandwidth']['read_beat_fraction'], 0.24)
        self.assertEqual(result['bandwidth']['read_bytes_per_second'], 1_536_000_000)
        self.assertAlmostEqual(result['overlap']['complex_busy_overlapped_fraction'], 1/3)
        self.assertFalse(result['pe']['reliable'])

    def test_interval_and_pe_contract(self):
        start=dict(sim_cycles=100, matrix_perf_contract=2, matrix_active=50,
                   matrix_active_pe_slots=20, matrix_available_pe_slots=40,
                   matrix_compute_window_cycles=10, matrix_active_step_cycles=8)
        end=dict(sim_cycles=300, matrix_perf_contract=2, matrix_active=150,
                 matrix_active_pe_slots=116, matrix_available_pe_slots=168,
                 matrix_compute_window_cycles=26, matrix_active_step_cycles=22)
        result=analyze(end,start)
        self.assertEqual(result['engine_busy_fraction']['matrix_active'],0.5)
        self.assertEqual(result['pe']['active_slots_per_window'],0.75)
        self.assertEqual(result['pe']['active_step_fraction'],0.07)
        self.assertTrue(result['pe']['reliable'])
        self.assertFalse(result['pe']['window_includes_operand_fifo_gaps'])
        end['matrix_perf_contract']=1
        self.assertFalse(analyze(end,start)['pe']['reliable'])

    def test_mode_activity_separates_spatial_and_time(self):
        sample=dict(cycles=1000,pe_count=128,window_cycles=30,physical_cycles=20,
                    active_slots=1440,group_steps=10,group_slots=1280,
                    legacy_i16_steps=10,legacy_i16_slots=160)
        result=analyze_pe_activity(sample)
        self.assertEqual(result['modes']['group']['spatial_fraction'],1.0)
        self.assertEqual(result['modes']['legacy_i16']['spatial_fraction'],0.125)
        self.assertEqual(result['spatial_fraction'],0.5625)
        self.assertEqual(result['window_fraction'],0.375)
        self.assertEqual(result['total_time_fraction'],0.01125)
        sample['active_slots']+=1
        with self.assertRaises(ValueError):analyze_pe_activity(sample)

    def test_contract_three_retains_gap_measurement(self):
        result=analyze(dict(sim_cycles=100,matrix_perf_contract=3,matrix_active_pe_slots=2048,
                            matrix_available_pe_slots=3200,matrix_active_step_cycles=16,
                            matrix_compute_window_cycles=25))
        self.assertTrue(result['pe']['reliable'])
        self.assertTrue(result['pe']['window_includes_operand_fifo_gaps'])
        self.assertEqual(result['pe']['active_slots_per_window'],0.64)

    def test_counter_reset_and_invalid_configuration(self):
        with self.assertRaises(ValueError):
            analyze(dict(sim_cycles=200,matrix_active=10),dict(sim_cycles=100,matrix_active=20))
        for bits in (0,32,512):
            with self.assertRaises(ValueError):
                analyze(dict(sim_cycles=100),bus_bits=bits)

    def test_streaming_parser_ignores_uart_and_hex(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'run.log'
            p.write_text('UART sim_cycles=3 matrix_active=1\n'
                         'VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=100 matrix_active=70 pc=0x8000\n')
            result=list(snapshots(p))
            self.assertEqual(len(result),1)
            self.assertEqual(result[0]['pc'],32768)


    def test_bubbles_report_idle_and_matrix_complex_both_idle(self):
        result = analyze(dict(
            sim_cycles=1000, matrix_active=600, complex_active=150,
            matrix_complex_overlap_cycles=50, npu_any_active=820,
        ))
        self.assertAlmostEqual(result['bubbles']['all_engines_idle_fraction'], 0.18)
        self.assertAlmostEqual(result['bubbles']['matrix_complex_both_idle_fraction'], 0.30)


if __name__=='__main__':
    unittest.main()
