import unittest

from soc.tools.analyze_qwen25_chat_cycles import analyze


class ChatCyclesTest(unittest.TestCase):
    def test_visible_utf8_and_decode_only_counters(self):
        rows = ["VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=1 dma_active=0\n"]
        for index, (at, raw) in enumerate([(100, "e6"), (200, "82a8"),
                                         (1200, "e5a5bd"), (2200, "21"), (2300, "")]):
            rows.append(f"SOC_QWEN25_CHAT_TOKEN turn=1 index={index} token={index} uart_text=1 "
                        f"text_bytes={len(raw)//2} text_hex={raw} text_complete_cycle={at}\n")
            rows.append(f"VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles={at} dma_active={at//2} "
                        f"soc_ddr_read_bytes={at*8} soc_ddr_write_bytes=0\n")
        rows.append("SOC_QWEN25_CHAT_TURN_END turn=1 generated_tokens=5\n")
        result = analyze(rows, clock_hz=2000, target_tps=4)
        turn = result["turns"]["1"]
        self.assertEqual(turn["text"], "您好!")
        self.assertEqual(turn["decode_token_s"], 2.)
        self.assertEqual(turn["counter_window_cycles"], 2000)
        self.assertEqual(turn["counter_deltas"]["dma_active"], 1000)
        self.assertEqual(turn["required_cycle_reduction"], .5)
        self.assertEqual(turn["ddr_payload_utilization"], .25)
        self.assertEqual(result["errors"], [])

    def test_truncated_turn_is_an_error_not_a_success(self):
        result = analyze([
            "SOC_QWEN25_CHAT_TOKEN turn=1 index=0 token=1 uart_text=1 text_bytes=1 text_hex=41 text_complete_cycle=1\n",
            "SOC_QWEN25_CHAT_TURN_END turn=1 generated_tokens=2\n"])
        self.assertTrue(result["errors"])


if __name__ == "__main__":
    unittest.main()
