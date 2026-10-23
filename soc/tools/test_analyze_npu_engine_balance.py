"""Check the denominators and rejection of misleading live-run conclusions."""
import unittest

from analyze_npu_engine_balance import audit, measure, interval_measure


def snapshot(**overrides):
    return dict(sim_cycles=100, dma_active=80, matrix_active=70,
                complex_active=40, matrix_complex_overlap_cycles=20,
                soc_ddr_read_beats=25, soc_ddr_write_beats=10,
                matrix_active_pe_slots=80, matrix_available_pe_slots=100,
                **overrides)


class EngineBalanceTest(unittest.TestCase):
    def test_interval_subtracts_activity_but_not_pc(self):
        start = snapshot()
        end = {k: v * 2 for k, v in start.items()}
        start["pc"], end["pc"] = 1000, 800
        result = interval_measure(start, end, axi_width=256, clock_mhz=200)
        self.assertEqual(result["measurement"]["sim_cycles"], 100)
        self.assertEqual(result["measurement"]["engine_residency_fraction"]["matrix"], .7)
        self.assertEqual(result["start_sim_cycle"], 100)
        self.assertEqual(result["end_sim_cycle"], 200)

    def test_interval_rejects_missing_or_reset_counter(self):
        start = snapshot()
        end = {k: v * 2 for k, v in start.items()}
        del end["soc_ddr_read_beats"]
        with self.assertRaises(ValueError):
            interval_measure(start, end, axi_width=256, clock_mhz=200)
        end["soc_ddr_read_beats"] = 24
        with self.assertRaises(ValueError):
            interval_measure(start, end, axi_width=256, clock_mhz=200)

    def test_audit_interval_requires_exact_sample_endpoints(self):
        start = snapshot()
        end = {k: v * 2 for k, v in start.items()}
        log = "".join("_PROGRESS " + " ".join(f"{k}={v}" for k, v in s.items()) + "\n"
                      for s in (start, end))
        result = audit(log, axi_width=256, clock_mhz=200, start_cycle=100)
        self.assertEqual(result["interval"]["measurement"]["sim_cycles"], 100)
        self.assertEqual(result["generated_token_records"], 0)
        self.assertFalse(result["acceptance_complete"])
        for kwargs in (dict(start_cycle=101), dict(end_cycle=200),
                       dict(start_cycle=200, end_cycle=100)):
            with self.assertRaises(ValueError):
                audit(log, axi_width=256, clock_mhz=200, **kwargs)

    def test_overlap_is_not_a_serial_stack(self):
        result = measure(snapshot(), axi_width=256, clock_mhz=200)
        self.assertEqual(sum(result["matrix_complex_partition_cycles"].values()), 100)
        self.assertEqual(result["matrix_complex_partition_cycles"], dict(
            matrix_without_complex=50, complex_without_matrix=20,
            matrix_and_complex=20, neither_matrix_nor_complex=10))
        self.assertEqual(result["engine_residency_fraction"]["dma"], 0.8)

    def test_wide_bus_changes_bytes_not_occupancy(self):
        wide = measure(snapshot(), axi_width=256, clock_mhz=200)["ddr"]
        narrow = measure(snapshot(), axi_width=64, clock_mhz=200)["ddr"]
        self.assertEqual(wide["read_beat_occupancy"], narrow["read_beat_occupancy"])
        self.assertEqual(wide["read_allocated_bus_bytes"], 4 * narrow["read_allocated_bus_bytes"])
        self.assertEqual(wide["read_allocated_GB_per_s"], 1.6)

    def test_l1_copy_residency_is_not_ddr_traffic(self):
        result = measure(snapshot(dma_l1_l1_copy_active_cycles=40),
                         axi_width=256, clock_mhz=200)
        copies = result["dma_internal"]
        self.assertEqual(copies["l1_copy_fraction_of_total"], 0.4)
        self.assertEqual(copies["l1_copy_fraction_of_dma_residency"], 0.5)
        self.assertEqual(result["ddr"]["read_beat_occupancy"], 0.25)
        with self.assertRaises(ValueError):
            measure(snapshot(dma_l1_l1_copy_active_cycles=101),
                    axi_width=256, clock_mhz=200)

    def test_invalid_overlap_and_counter_reset_are_rejected(self):
        bad = snapshot()
        bad["matrix_complex_overlap_cycles"] = 41
        with self.assertRaises(ValueError):
            measure(bad, axi_width=256, clock_mhz=200)
        line = "_PROGRESS " + " ".join(f"{k}={v}" for k, v in snapshot().items())
        with self.assertRaises(ValueError):
            audit(line + "\n" + line + "\n", axi_width=256, clock_mhz=200)

    def test_partially_written_live_snapshot_is_ignored(self):
        line = "_PROGRESS " + " ".join(f"{k}={v}" for k, v in snapshot().items())
        result = audit(line + "\n_PROGRESS sim_cycles=200", axi_width=256, clock_mhz=200)
        self.assertEqual(result["cumulative"]["sim_cycles"], 100)

    def test_live_prefill_is_not_reported_as_a_token(self):
        line = "_PROGRESS " + " ".join(f"{k}={v}" for k, v in snapshot().items())
        text = line + "\nSOC_QWEN25_CHAT_INPUT_READY index=2\n" * 2
        result = audit(text, axi_width=256, clock_mhz=200)
        self.assertFalse(result["acceptance_complete"])
        self.assertEqual(result["completed_uart_turns"], [])
        self.assertEqual(result["generated_token_records"], 0)
        self.assertEqual(len(result["input_boundaries_bracketed_not_exact"]), 1)

    def test_mirrored_tokens_and_turns_count_once(self):
        line = "_PROGRESS " + " ".join(f"{k}={v}" for k, v in snapshot().items())
        token = "SOC_QWEN25_CHAT_TOKEN turn=1 index=0 token=108386 program_cycles=50\n"
        turn = "SOC_QWEN25_CHAT_TURN_END turn=1 generated_tokens=1 wall_cycles=100\n"
        result = audit(line + "\n" + token * 2 + turn * 2, axi_width=256, clock_mhz=200)
        self.assertEqual(result["generated_token_records"], 1)
        self.assertEqual(len(result["completed_uart_turns"]), 1)
        self.assertEqual(result["completed_uart_turns"][0]["uart_turn_token_per_s"], 2_000_000)


if __name__ == "__main__":
    unittest.main()
