from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import integer_requant
import lfm2_final_token
import lfm2_gguf
import lfm2_static_frontend
import npu_assembler


REPOSITORY = ROOT.parent
# Main-tree tests use ``<repo>/.work``.  Parallel worktrees live beneath that
# directory, so they share the parent work directory instead of duplicating a
# 300+ MiB checkpoint.  A worktree may itself contain an empty ``.work``.
_WORK_CANDIDATES = (REPOSITORY / ".work", REPOSITORY.parent)
SHARED_WORK = next(
    (
        candidate
        for candidate in _WORK_CANDIDATES
        if (candidate / "models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf").exists()
    ),
    _WORK_CANDIDATES[0],
)
MODEL = SHARED_WORK / "models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
CALIBRATION = SHARED_WORK / "lfm2_export_20260909/lfm2.calibration.json"


def _q6_constant_block(value: int) -> bytes:
    """Encode one native Q6_K block whose 256 codes all equal ``value``."""

    if value < -32 or value > 31:
        raise ValueError("Q6 code is outside signed six-bit range")
    code = value + 32
    result = bytearray(210)
    for half in range(2):
        ql_base = half * 64
        qh_base = half * 32
        for index in range(32):
            result[ql_base + index] = (code & 0xF) | ((code & 0xF) << 4)
            result[ql_base + index + 32] = (code & 0xF) | ((code & 0xF) << 4)
            result[qh_base + 128 + index] = (
                ((code >> 4) & 0x3)
                | (((code >> 4) & 0x3) << 2)
                | (((code >> 4) & 0x3) << 4)
                | (((code >> 4) & 0x3) << 6)
            )
    result[192:208] = bytes([1] * 16)
    struct.pack_into("<e", result, 208, 1.0)
    return bytes(result)


def _toy_final_token_plan(vocabulary: int = 16) -> tuple[dict, bytes]:
    hidden = 256
    if vocabulary < 16 or vocabulary % 16:
        raise ValueError("toy vocabulary must be a positive multiple of sixteen")
    tensor = lfm2_gguf.GGUFTensor(
        "token_embd.weight",
        (hidden, vocabulary),
        lfm2_gguf.GGML_TYPE_Q6_K,
        0,
        vocabulary * 210,
    )
    linear = lfm2_static_frontend._linear_plan(tensor)
    weight_start = 0x400
    scale_start = weight_start + int(linear["packed_weight_bytes"])
    for index, segment in enumerate(linear["segments"]):
        next_weight = (
            int(linear["segments"][index + 1]["weight_byte_offset"])
            if index + 1 < len(linear["segments"])
            else int(linear["packed_weight_bytes"])
        )
        next_scale = (
            int(linear["segments"][index + 1]["scale_byte_offset"])
            if index + 1 < len(linear["segments"])
            else int(linear["packed_scale_bytes"])
        )
        segment.update(
            {
                "weight_window": 0,
                "scale_window": 0,
                "weight_window_byte_offset": (
                    weight_start + int(segment["weight_byte_offset"])
                ),
                "scale_window_byte_offset": (
                    scale_start + int(segment["scale_byte_offset"])
                ),
                "weight_bytes": next_weight - int(segment["weight_byte_offset"]),
                "scale_bytes": next_scale - int(segment["scale_byte_offset"]),
            }
        )
    linear["activation_scale"] = 1.0
    raw_q6 = b"".join(
        _q6_constant_block((column % 31) + 1)
        for column in range(vocabulary)
    )
    return (
        {
            "model": {"hidden": hidden, "vocab": vocabulary, "layers": 1},
            "capability_gates": {
                "activation_calibration_bound": True,
                "static_rmsnorm_parameter_layout_available": True,
            },
            "calibration": {
                "activation_scales": {
                    "layer_0_ffn_residual": 1.0,
                    "final_norm": 0.5,
                },
                "linear_input_scales": {"token_embd.weight": 1.0},
            },
            "rmsnorm_static_parameters": {
                "entries": {
                    "final_norm": {
                        "gamma_codes_bytes": hidden,
                        "qnorm_bytes": 64,
                        "weight_window": 0,
                        "gamma_codes_window_byte_offset": 0,
                        "qnorm_window_byte_offset": 0x100,
                        "allocation_end": 0x140,
                        "gamma_tensor": "token_embd_norm.weight",
                        "gamma_scale": 1.0,
                        "epsilon": 1.0e-5,
                    }
                }
            },
            "external_constants": [
                {
                    "name": "token_embd_norm.weight",
                    "export_byte_offset": 0,
                },
                {
                    "name": "token_embd.weight",
                    "export_byte_offset": weight_start,
                },
            ],
            "totals": {
                "external_weight_image_bytes": (
                    scale_start + int(linear["packed_scale_bytes"])
                )
            },
            "linear_plans": {"token_embd.weight": linear},
        },
        raw_q6,
    )


class LFM2FinalTokenTests(unittest.TestCase):
    def test_toy_final_norm_q6_lm_head_argmax_runs_in_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        plan, raw_q6 = _toy_final_token_plan()
        document = lfm2_final_token.build_final_token_kernel_document(plan)
        operations, command_image = npu_assembler.compile_document(document)
        self.assertEqual(
            [operation["opcode"] for operation in document["operations"]].count("NORM"),
            1,
        )
        self.assertEqual(
            [operation["opcode"] for operation in document["operations"]].count("SPLIT"),
            1,
        )
        self.assertEqual(
            [operation["opcode"] for operation in document["operations"]].count("DIRECT_GEMM"),
            1,
        )
        self.assertEqual(
            [operation["opcode"] for operation in document["operations"]].count("ARGMAX"),
            1,
        )
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 4)
        self.assertEqual(
            document["metadata"]["runtime_cpu_scalar_result_bytes_per_token"],
            4,
        )
        self.assertEqual(
            document["metadata"]["runtime_cpu_large_tensor_bytes_per_token"],
            0,
        )
        self.assertFalse(document["metadata"]["runtime_cpu_vector_math"])
        self.assertEqual(len(document["metadata"]["static_weight_patches"]), 1)
        self.assertTrue(
            all(operation["flags"].get("ordered", False) for operation in document["operations"])
        )

        packed = lfm2_gguf.pack_q6_k_direct_w6a8(raw_q6, 256, 16)
        qnorm = integer_requant.prepare_qnorm_parameters(
            1.0, 0, 1.0, 0, 1.0, 0, "int8", epsilon=1.0e-5
        ).pack()
        weight_image = bytearray(0x1800)
        weight_image[0:256] = bytes([1] * 256)
        weight_image[0x100:0x140] = qnorm
        weight_image[0x400:0x1400] = packed.weight_bytes
        weight_image[0x1400:0x1800] = packed.scale_bytes
        lfm2_final_token.apply_final_token_static_weight_patches(
            document, weight_image
        )

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), "build/libnpu_cmodel.a"],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            command_path = directory / "final.cmd128"
            weight_path = directory / "weight.bin"
            residual_path = directory / "residual.bin"
            runner = directory / "final_token_runner"
            command_path.write_bytes(command_image)
            weight_path.write_bytes(weight_image)
            residual_path.write_bytes(bytes([1] * 256))
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                    "-fexcess-precision=standard",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_final_token_cmodel_runner.c"),
                    str(cmodel_library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner), str(command_path), str(weight_path), str(residual_path), "15"],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn("LFM2 final token tail: token=15", completed.stdout)
        self.assertIn("cycles=", completed.stdout)

    def test_q6_ping_pong_prefix_preserves_logits_and_overlaps_dma(self) -> None:
        """A two-bank prefix overlaps safe Q6 panel transfers and compute."""

        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        plan, raw_q6 = _toy_final_token_plan(vocabulary=64)
        serial_document = lfm2_final_token.build_final_token_kernel_document(plan)
        pipeline_document = lfm2_final_token.build_final_token_kernel_document(
            plan,
            lm_head_pipeline_segment_count=4,
            lm_head_pipeline_weight_l1_addrs=(0x70000, 0x76000),
            lm_head_pipeline_partial_l1_addrs=(0x74000, 0x7A000),
            lm_head_pipeline_scale_l1_addrs=(0x75000, 0x7B000),
        )
        rearmed_document = lfm2_final_token.build_final_token_kernel_document(
            plan,
            lm_head_pipeline_segment_count=4,
            lm_head_pipeline_weight_l1_addrs=(0x70000, 0x76000),
            lm_head_pipeline_partial_l1_addrs=(0x74000, 0x7A000),
            lm_head_pipeline_scale_l1_addrs=(0x75000, 0x7B000),
            lm_head_pipeline_event_group_segments=2,
        )
        preloaded_document = lfm2_final_token.build_final_token_kernel_document(
            plan,
            lm_head_pipeline_segment_count=4,
            lm_head_pipeline_weight_l1_addrs=(0x70000, 0x76000),
            lm_head_pipeline_partial_l1_addrs=(0x74000, 0x7A000),
            lm_head_pipeline_scale_l1_addrs=(0x75000, 0x7B000),
            lm_head_pipeline_scale_preload=True,
        )
        preloaded_rearmed_document = (
            lfm2_final_token.build_final_token_kernel_document(
                plan,
                lm_head_pipeline_segment_count=4,
                lm_head_pipeline_weight_l1_addrs=(0x70000, 0x76000),
                lm_head_pipeline_partial_l1_addrs=(0x74000, 0x7A000),
                lm_head_pipeline_scale_l1_addrs=(0x75000, 0x7B000),
                lm_head_pipeline_event_group_segments=2,
                lm_head_pipeline_scale_preload=True,
            )
        )
        serial_operations, serial_image = npu_assembler.compile_document(
            serial_document
        )
        pipeline_operations, pipeline_image = npu_assembler.compile_document(
            pipeline_document
        )
        rearmed_operations, rearmed_image = npu_assembler.compile_document(
            rearmed_document
        )
        preloaded_operations, preloaded_image = npu_assembler.compile_document(
            preloaded_document
        )
        preloaded_rearmed_operations, preloaded_rearmed_image = (
            npu_assembler.compile_document(preloaded_rearmed_document)
        )
        self.assertEqual(len(serial_operations), len(pipeline_operations))
        self.assertEqual(len(serial_image), len(pipeline_image))
        self.assertEqual(
            pipeline_document["metadata"]["lm_head_pipeline_dependency_event_count"],
            14,
        )
        self.assertEqual(
            sum(
                operation.signal_event != npu_assembler.EVENT_NONE
                for operation in pipeline_operations
            ),
            14,
        )
        self.assertGreater(
            sum(
                operation.wait_events
                != (npu_assembler.EVENT_NONE, npu_assembler.EVENT_NONE)
                for operation in pipeline_operations
            ),
            0,
        )
        self.assertTrue(
            all(
                not operation.get("flags", {}).get("ordered", False)
                for operation in pipeline_document["operations"]
                if operation.get("depends_on")
            )
        )
        reduction_destinations = [
            int(operation["fields"]["common"]["dst"]["addr"])
            for operation in pipeline_document["operations"]
            if operation["opcode"] == "FP32_REDUCE_MAC"
        ]
        self.assertEqual(
            reduction_destinations,
            [0x68000, 0x68040, 0x68080, 0x680C0],
        )
        self.assertEqual(len(reduction_destinations), len(set(reduction_destinations)))
        self.assertEqual(
            rearmed_document["metadata"]["lm_head_pipeline_dependency_event_count"],
            6,
        )
        self.assertEqual(
            rearmed_document["metadata"]["lm_head_pipeline_event_rearm_command_count"],
            12,
        )
        self.assertEqual(
            sum(
                operation["opcode"] == "EVENT_REARM"
                for operation in rearmed_document["operations"]
            ),
            12,
        )
        self.assertEqual(
            sum(
                operation.signal_event != npu_assembler.EVENT_NONE
                for operation in rearmed_operations
            ),
            24,
        )
        self.assertTrue(
            preloaded_document["metadata"]["lm_head_pipeline_scale_preload"]
        )
        self.assertEqual(
            preloaded_document["metadata"]["lm_head_pipeline_dependency_event_count"],
            10,
        )
        self.assertEqual(
            sum(
                operation.signal_event != npu_assembler.EVENT_NONE
                for operation in preloaded_operations
            ),
            10,
        )
        self.assertEqual(
            preloaded_rearmed_document["metadata"]["lm_head_pipeline_dependency_event_count"],
            4,
        )
        self.assertEqual(
            preloaded_rearmed_document["metadata"]["lm_head_pipeline_event_rearm_command_count"],
            8,
        )
        self.assertEqual(
            sum(
                operation["opcode"] == "EVENT_REARM"
                for operation in preloaded_rearmed_document["operations"]
            ),
            8,
        )
        self.assertEqual(
            sum(
                operation.signal_event != npu_assembler.EVENT_NONE
                for operation in preloaded_rearmed_operations
            ),
            16,
        )

        linear = plan["linear_plans"]["token_embd.weight"]
        packed = lfm2_gguf.pack_q6_k_direct_w6a8(raw_q6, 256, 64)
        weight_start = int(plan["external_constants"][1]["export_byte_offset"])
        scale_start = weight_start + len(packed.weight_bytes)
        qnorm = integer_requant.prepare_qnorm_parameters(
            1.0, 0, 1.0, 0, 1.0, 0, "int8", epsilon=1.0e-5
        ).pack()
        base_weight_image = bytearray(
            int(plan["totals"]["external_weight_image_bytes"])
        )
        base_weight_image[0:256] = bytes([1] * 256)
        base_weight_image[0x100:0x140] = qnorm
        base_weight_image[weight_start : weight_start + len(packed.weight_bytes)] = (
            packed.weight_bytes
        )
        base_weight_image[scale_start : scale_start + len(packed.scale_bytes)] = (
            packed.scale_bytes
        )
        self.assertEqual(len(packed.weight_bytes), int(linear["packed_weight_bytes"]))
        self.assertEqual(len(packed.scale_bytes), int(linear["packed_scale_bytes"]))

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), "build/libnpu_cmodel.a"],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            runner = directory / "final_token_runner"
            weight_path = directory / "weight.bin"
            residual_path = directory / "residual.bin"
            weight_path.write_bytes(base_weight_image)
            residual_path.write_bytes(bytes([1] * 256))
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                    "-fexcess-precision=standard",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_final_token_cmodel_runner.c"),
                    str(cmodel_library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            def run_variant(
                name: str, document: dict, image: bytes
            ) -> tuple[int, str, bytes]:
                command_path = directory / f"{name}.cmd128"
                logits_path = directory / f"{name}.logits"
                command_path.write_bytes(image)
                weight_image = bytearray(base_weight_image)
                lfm2_final_token.apply_final_token_static_weight_patches(
                    document, weight_image
                )
                weight_path.write_bytes(weight_image)
                completed = subprocess.run(
                    [
                        str(runner),
                        str(command_path),
                        str(weight_path),
                        str(residual_path),
                        "30",
                        str(logits_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                cycle_text = completed.stdout.split("cycles=", 1)[1].split()[0]
                return int(cycle_text), completed.stdout, logits_path.read_bytes()

            serial_cycles, serial_stdout, serial_logits = run_variant(
                "serial", serial_document, serial_image
            )
            pipeline_cycles, pipeline_stdout, pipeline_logits = run_variant(
                "pipeline", pipeline_document, pipeline_image
            )
            rearmed_cycles, rearmed_stdout, rearmed_logits = run_variant(
                "rearmed", rearmed_document, rearmed_image
            )
            preloaded_cycles, preloaded_stdout, preloaded_logits = run_variant(
                "preloaded", preloaded_document, preloaded_image
            )
            (
                preloaded_rearmed_cycles,
                preloaded_rearmed_stdout,
                preloaded_rearmed_logits,
            ) = run_variant(
                "preloaded_rearmed",
                preloaded_rearmed_document,
                preloaded_rearmed_image,
            )

        self.assertIn("token=30", serial_stdout)
        self.assertIn("token=30", pipeline_stdout)
        self.assertIn("token=30", rearmed_stdout)
        self.assertIn("token=30", preloaded_stdout)
        self.assertIn("token=30", preloaded_rearmed_stdout)
        # The optional runner dump spans the historic standalone tail range;
        # the ping-pong workspaces deliberately live after the short toy
        # logits.  Compare every actual vocabulary result, not scratch bytes
        # which are expected to differ once prefetch is enabled.
        logits_bytes = int(plan["model"]["vocab"]) * 4
        self.assertEqual(pipeline_logits[:logits_bytes], serial_logits[:logits_bytes])
        self.assertEqual(rearmed_logits[:logits_bytes], serial_logits[:logits_bytes])
        self.assertEqual(preloaded_logits[:logits_bytes], serial_logits[:logits_bytes])
        self.assertEqual(
            preloaded_rearmed_logits[:logits_bytes], serial_logits[:logits_bytes]
        )
        self.assertIn("dma_compute_overlap=", pipeline_stdout)
        self.assertIn("matrix_complex_overlap=", pipeline_stdout)
        def counter(stdout: str, name: str) -> int:
            return int(stdout.split(f"{name}=", 1)[1].split()[0])

        self.assertEqual(
            counter(serial_stdout, "dma_read_bytes"),
            counter(pipeline_stdout, "dma_read_bytes"),
        )
        self.assertEqual(
            counter(serial_stdout, "dma_read_bytes"),
            counter(rearmed_stdout, "dma_read_bytes"),
        )
        self.assertEqual(
            counter(serial_stdout, "dma_read_bytes"),
            counter(preloaded_stdout, "dma_read_bytes"),
        )
        self.assertEqual(
            counter(serial_stdout, "dma_read_bytes"),
            counter(preloaded_rearmed_stdout, "dma_read_bytes"),
        )
        self.assertEqual(
            counter(serial_stdout, "dma_active"),
            counter(pipeline_stdout, "dma_active"),
        )
        self.assertEqual(counter(serial_stdout, "dma_compute_overlap"), 0)
        self.assertGreater(counter(pipeline_stdout, "dma_compute_overlap"), 0)
        self.assertGreater(counter(rearmed_stdout, "dma_compute_overlap"), 0)
        self.assertGreater(counter(preloaded_stdout, "dma_compute_overlap"), 0)
        self.assertGreater(
            counter(preloaded_rearmed_stdout, "dma_compute_overlap"), 0
        )
        self.assertLess(pipeline_cycles, serial_cycles)
        self.assertGreater(rearmed_cycles, 0)
        self.assertGreater(preloaded_cycles, 0)
        self.assertGreater(preloaded_rearmed_cycles, 0)

    @unittest.skipUnless(
        MODEL.exists() and CALIBRATION.exists(),
        "local LFM2.5 GGUF/calibration is unavailable",
    )
    def test_real_lfm_tail_assembles_with_static_q6_and_argmax(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        document = lfm2_final_token.build_final_token_kernel_document(plan)
        operations, image = npu_assembler.compile_document(document)
        matrix = [operation for operation in document["operations"] if operation["opcode"] == "DIRECT_GEMM"]
        argmax = [operation for operation in document["operations"] if operation["opcode"] == "ARGMAX"]
        self.assertEqual(len(matrix), 4096)
        self.assertEqual(len(argmax), 256)
        self.assertTrue(all(item["fields"]["matrix"]["b_q6"] for item in matrix))
        self.assertEqual(argmax[0]["fields"]["complex"]["slice_role"], "reduce0_partial")
        self.assertEqual(argmax[-1]["fields"]["complex"]["slice_role"], "reduce0_final")
        self.assertTrue(all(item["fields"]["complex"]["fp32_input"] for item in argmax))
        self.assertEqual(document["metadata"]["compact_a_dma_command_count"], 4)
        self.assertEqual(document["metadata"]["argmax_command_count"], 256)
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 4)
        self.assertFalse(document["metadata"]["runtime_cpu_vector_math"])
        self.assertEqual(len(image), len(operations) * 16)


if __name__ == "__main__":
    unittest.main()
