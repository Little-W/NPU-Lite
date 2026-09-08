from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "traditional"))

import lfm2_decode_budget


MODEL = (
    ROOT.parent
    / ".work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
)


@unittest.skipUnless(MODEL.exists(), "local LFM2.5 GGUF is unavailable")
class LFM2DecodeBudgetTests(unittest.TestCase):
    def test_checked_model_budget(self) -> None:
        report = lfm2_decode_budget.build_budget(MODEL)
        self.assertEqual(
            report["model"]["sha256"],
            "3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d",
        )
        total = report["linear_total"]
        self.assertEqual(total["mac"], 354_418_688)
        self.assertEqual(total["matrix_commands"], 19_072)
        self.assertEqual(total["reduce_commands"], 26_240)
        self.assertEqual(total["matrix_groups"], 3_293_184)
        self.assertEqual(total["partial_rows"], 823_296)
        self.assertEqual(total["reduce_elements"], 13_172_736)
        self.assertEqual(total["matrix_cycles_current"], 18_207_872)
        self.assertEqual(total["matrix_cycles_reuse_a"], 14_895_962)
        self.assertEqual(total["reduce_cycles_current"], 38_747_392)
        self.assertEqual(total["a_current_beats"], 3_293_184)
        self.assertEqual(total["a_fill_beats"], 19_200)
        self.assertEqual(total["a_fill_tasks"], 109)
        self.assertEqual(total["a_reuse_tasks"], 18_963)
        self.assertEqual(report["direct_fixed_bytes"], 263_715_840)
        self.assertEqual(report["native_fixed_bytes"], 216_923_136)
        self.assertEqual(report["linear_program_commands_min"], 83_456)
        self.assertEqual(report["linear_program_bytes_min"], 1_335_296)
        shortconv_math = report["shortconv"]
        self.assertEqual(shortconv_math["gate_multiplications"], 20_480)
        self.assertEqual(shortconv_math["depthwise_mac"], 30_720)
        self.assertEqual(shortconv_math["total_product_terms"], 51_200)
        self.assertEqual(
            shortconv_math["resident_state_bytes_int32"], 122_880
        )
        self.assertEqual(
            shortconv_math["state_append_bytes_per_token_int32"], 40_960
        )
        self.assertEqual(
            shortconv_math["candidate_known_rtl_cycles"], 155_560
        )
        self.assertEqual(
            shortconv_math["mapping_status"],
            "core_emitted_cmodel_verified_model_integration_pending",
        )
        self.assertEqual(shortconv_math["generated_core_commands_per_layer"], 93)
        self.assertEqual(
            shortconv_math["generated_core_cmodel_cycles_per_layer"], 20_454
        )
        self.assertEqual(
            shortconv_math["generated_core_cmodel_cycles_per_token"], 204_540
        )
        self.assertEqual(
            shortconv_math["generated_core_budget_headroom_cycles"], 95_460
        )
        shortconv = report["layers"]["0"]
        self.assertEqual(shortconv["kind"], "shortconv")
        self.assertEqual(shortconv["direct_fixed_bytes"], 11_489_280)
        self.assertEqual(shortconv["native_fixed_bytes"], 10_342_400)
        attention = report["layers"]["2"]
        self.assertEqual(attention["kind"], "attention")
        self.assertEqual(attention["direct_fixed_bytes"], 10_822_144)
        self.assertEqual(attention["native_fixed_bytes"], 9_740_800)

    def test_context_budgets_include_kv_append_and_embedding(self) -> None:
        report = lfm2_decode_budget.build_budget(MODEL)
        context_4096 = report["contexts"]["4096"]
        self.assertEqual(
            context_4096["direct_system_bytes_min"], 290_223_944
        )
        self.assertEqual(
            context_4096["native_system_bytes_min"], 243_431_240
        )
        self.assertEqual(
            context_4096["direct_ddr_cycles_at_80pct"], 45_347_492
        )
        self.assertEqual(
            context_4096["native_ddr_cycles_at_80pct"], 38_036_132
        )
        projection = context_4096["design_projection"]
        self.assertEqual(projection["tail_cycles"], 2_400_000)
        self.assertEqual(
            projection["direct_reduce_0p5_cycles"], 47_747_492
        )
        self.assertEqual(
            projection["native_reduce_0p5_cycles"], 40_436_132
        )
        self.assertEqual(
            projection["native_reduce_0p4_cycles"], 42_320_292
        )
        self.assertEqual(
            projection["lm_head_0p4_dependency_penalty"], 1_884_160
        )
        attention = context_4096["attention"]
        self.assertEqual(attention["mac"], 50_331_648)
        self.assertEqual(attention["ideal_issue_cycles"], 786_432)
        self.assertEqual(attention["current_no_stall_cycles"], 1_185_792)


if __name__ == "__main__":
    unittest.main()
