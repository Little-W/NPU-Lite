from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import npu_model_compiler
import tvm_generated_npu_runner
import tvm_relax_backend


def tensor(
    name: str,
    shape: list[int],
    dtype: str,
    *,
    scale: float | None = None,
) -> dict:
    result = {"name": name, "shape": shape, "dtype": dtype}
    if scale is not None:
        result["scale"] = scale
    return result


def external_function(
    *,
    inputs: list[dict],
    constants: list[dict],
    nodes: list[dict],
    outputs: list[str | dict],
    tensors: list[dict] | None = None,
    symbol: str = "fused_transformer_block",
) -> dict:
    result = {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": symbol,
        },
        "inputs": inputs,
        "constants": constants,
        "nodes": nodes,
        "outputs": outputs,
    }
    if tensors is not None:
        result["tensors"] = tensors
    return result


def matmul_add_relu_description(dtype: str = "int8") -> dict:
    return external_function(
        symbol=f"fused_projection_{dtype}",
        inputs=[tensor("x", [2, 4], dtype, scale=0.015625)],
        constants=[
            {
                **tensor("weight", [4, 3], dtype, scale=0.015625),
                "data": [
                    1,
                    0,
                    -1,
                    0,
                    1,
                    0,
                    -1,
                    0,
                    1,
                    1,
                    -1,
                    0,
                ],
            },
            {
                **tensor("bias", [3], dtype, scale=0.015625),
                "data": [1, -2, 3],
            },
        ],
        nodes=[
            {
                "name": "projection",
                "composite": "transformer_npu.matmul",
                "op": "relax.matmul",
                "inputs": ["x", "weight"],
                "outputs": [
                    tensor(
                        "projected",
                        [2, 3],
                        dtype,
                        scale=0.015625,
                    )
                ],
                "attrs": {"out_dtype": dtype, "output_shift": 0},
            },
            {
                "name": "bias_add",
                "composite": "transformer_npu.add",
                "op": "relax.add",
                "inputs": ["projected", "bias"],
                "outputs": [
                    tensor(
                        "biased",
                        [2, 3],
                        dtype,
                        scale=0.015625,
                    )
                ],
                "attrs": {"scale": 0.015625},
            },
            {
                "name": "activation",
                "composite": "transformer_npu.relu",
                "op": "relax.nn.relu",
                "inputs": ["biased"],
                "outputs": [
                    tensor(
                        "output",
                        [2, 3],
                        dtype,
                        scale=0.015625,
                    )
                ],
            },
        ],
        outputs=["output"],
    )


class TvmRelaxBackendTests(unittest.TestCase):
    def test_shortconv_state_reduce_and_fp32_requantize_compile(self) -> None:
        float_words = {
            1.0: 0x3F800000,
            2.0: 0x40000000,
            -1.0: -0x40800000,
        }
        scales = [
            float_words[value]
            for value in (1.0, 2.0, -1.0)
            for _ in range(16)
        ]
        description = external_function(
            symbol="lfm2_shortconv_core",
            inputs=[
                tensor("state", [1, 3, 16], "int32"),
                tensor("new_values", [1, 16], "int32"),
            ],
            constants=[
                {
                    **tensor("conv_scales", [1, 3, 16], "int32"),
                    "data": scales,
                }
            ],
            nodes=[
                {
                    "name": "update_state",
                    "op": "transformer_npu.shortconv_state_update",
                    "inputs": ["state", "new_values"],
                    "outputs": [tensor("next_state", [1, 3, 16], "int32")],
                },
                {
                    "name": "depthwise_conv",
                    "op": "transformer_npu.fp32_reduce_mac",
                    "inputs": ["next_state", "conv_scales"],
                    "outputs": [tensor("conv_fp32", [1, 16], "int32")],
                },
                {
                    "name": "quantize_conv",
                    "op": "transformer_npu.fp32_requantize",
                    "inputs": ["conv_fp32"],
                    "outputs": [tensor("conv_int8", [1, 16], "int8")],
                    "attrs": {
                        "output_scale": 1.0,
                        "output_zero_point": 0,
                    },
                },
            ],
            outputs=["next_state", "conv_fp32", "conv_int8"],
        )

        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        self.assertEqual(
            [operator["type"] for operator in document["operators"]],
            ["ShortConvStateUpdate", "FP32ReduceMac", "FP32Requantize"],
        )
        qparams = next(
            constant
            for constant in document["constants"]
            if constant["name"].startswith("__qfp32_requant_params_")
        )
        self.assertEqual(qparams["data"][0], 0x31524651)

        result = tvm_relax_backend.compile_relax_function(description)
        state_copies = [
            task
            for task in result.tasks
            if task.high_level_node == "update_state"
            and task.opcode == "COPY_1D"
        ]
        self.assertEqual(len(state_copies), 3)
        reductions = [
            task
            for task in result.tasks
            if task.high_level_node == "depthwise_conv"
            and task.opcode == "FP32_REDUCE_MAC"
        ]
        self.assertEqual(len(reductions), 1)
        requant = next(
            task
            for task in result.tasks
            if task.high_level_node == "quantize_conv"
        )
        self.assertEqual(requant.opcode, "FP32_REQUANTIZE")

    def test_static_program_supports_event_rearm_and_command_id_wrap(
        self,
    ) -> None:
        result = types.SimpleNamespace(
            command_image=bytes(1025 * 16),
            runtime={
                "batch_execution": [
                    {
                        "host_sync_before": False,
                        "host_sync_after": True,
                        "contains_event_rearm": False,
                    },
                    {
                        "host_sync_before": True,
                        "host_sync_after": True,
                        "contains_event_rearm": True,
                    },
                    {
                        "host_sync_before": True,
                        "host_sync_after": True,
                        "contains_event_rearm": False,
                    },
                ],
            },
        )

        self.assertTrue(tvm_generated_npu_runner._uses_static_program(result))
        self.assertTrue(
            tvm_generated_npu_runner._requires_host_synchronization(result)
        )
        self.assertFalse(
            tvm_generated_npu_runner
            ._requires_unsupported_program_synchronization(result)
        )

    def test_static_program_rejects_unimplemented_host_sync_boundary(
        self,
    ) -> None:
        result = types.SimpleNamespace(
            command_image=bytes(16),
            runtime={
                "batch_execution": [
                    {
                        "host_sync_before": False,
                        "host_sync_after": True,
                        "contains_event_rearm": False,
                    },
                    {
                        "host_sync_before": True,
                        "host_sync_after": True,
                        "contains_event_rearm": False,
                    },
                ],
            },
        )

        self.assertFalse(tvm_generated_npu_runner._uses_static_program(result))

    def test_generated_runner_prefills_all_scheduler_slots(self) -> None:
        result = types.SimpleNamespace(
            runtime={
                "task_entries": 16,
                "batches": [
                    list(range(8)),
                    list(range(8, 16)),
                    list(range(16, 18)),
                ],
                "batch_execution": [
                    {
                        "host_sync_before": False,
                        "host_sync_after": False,
                        "contains_event_rearm": False,
                    },
                    {
                        "host_sync_before": False,
                        "host_sync_after": False,
                        "contains_event_rearm": False,
                    },
                    {
                        "host_sync_before": False,
                        "host_sync_after": True,
                        "contains_event_rearm": False,
                    },
                ],
            }
        )

        source = tvm_generated_npu_runner._execution_rows(
            result, "test_model", 18
        )

        self.assertIn(
            "test_model_submit_range(platform, 0u, 16u)", source
        )
        self.assertIn("next_command = 16u", source)
        self.assertNotIn("test_model_submit(platform, 0u, 8u)", source)

    def test_matmul_add_relu_becomes_existing_model_document(self) -> None:
        description = matmul_add_relu_description()
        document = tvm_relax_backend.relax_function_to_model_document(
            description,
            source_name="partition.json",
        )

        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(document["model"]["name"], "fused_projection_int8")
        self.assertEqual(
            document["frontend"]["codegen"],
            "transformer_npu",
        )
        self.assertEqual(
            document["frontend"]["composites"],
            [
                "transformer_npu.matmul",
                "transformer_npu.add",
                "transformer_npu.relu",
            ],
        )
        self.assertEqual(
            [item["type"] for item in document["operators"]],
            ["MatMul", "Add", "ReLU"],
        )
        self.assertNotIn("nodes", document)
        self.assertNotIn("composite", document["operators"][0])

        result = npu_model_compiler.compile_model_document(
            document,
            npu_model_compiler.TargetConfig(),
        )
        self.assertEqual(result.tensors["output"].shape, (2, 3))
        self.assertEqual(result.tensors["output"].dtype, "int8")
        opcodes = {task.opcode for task in result.tasks}
        self.assertIn("GEMM", opcodes)
        self.assertIn("ADD", opcodes)
        self.assertIn("RELU", opcodes)
        add_task = next(task for task in result.tasks if task.opcode == "ADD")
        self.assertEqual(
            add_task.descriptor["vector"]["overflow_mode"],
            "saturate",
        )
        add_command = next(
            item for item in result.assembled_operations if item.engine == "vector"
        )
        self.assertEqual(add_command.payload & 0x3, 0)

    def test_int16_matmul_add_relu_compiles(self) -> None:
        result = tvm_relax_backend.compile_relax_function(
            matmul_add_relu_description("int16")
        )
        self.assertEqual(result.tensors["x"].dtype, "int16")
        self.assertEqual(result.tensors["weight"].dtype, "int16")
        self.assertEqual(result.tensors["output"].dtype, "int16")
        self.assertTrue(result.command_image)
        self.assertTrue(result.constant_image)

    def test_take_lowers_to_ddr_resident_int4_gather(self) -> None:
        description = external_function(
            symbol="embedding_lookup_int4",
            inputs=[tensor("token_ids", [2], "int32")],
            constants=[
                {
                    **tensor("embedding", [4, 8], "int4"),
                    "data": [(index % 16) - 8 for index in range(32)],
                }
            ],
            nodes=[
                {
                    "name": "lookup",
                    "op": "relax.take",
                    "inputs": ["embedding", "token_ids"],
                    "outputs": [tensor("hidden", [2, 8], "int4")],
                    "attrs": {"axis": 0},
                }
            ],
            outputs=["hidden"],
        )

        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        self.assertEqual(document["operators"][0]["type"], "Gather")
        self.assertEqual(
            document["operators"][0]["attributes"],
            {"axis": 0, "batch_dims": 0},
        )

        result = tvm_relax_backend.compile_relax_function(description)
        gather = next(task for task in result.tasks if task.name == "lookup")
        self.assertEqual((gather.engine, gather.opcode), ("dma", "GATHER_ND"))
        self.assertEqual(gather.descriptor["dma"]["block_count"], 2)
        self.assertEqual(gather.descriptor["dma"]["block_bytes"], 4)
        self.assertEqual(gather.descriptor["common"]["src0"]["space"], "ddr")
        self.assertEqual(gather.descriptor["common"]["src0"]["dtype"], "int4")
        self.assertIsNone(result.tensors["embedding"].l1_addr)
        self.assertEqual(
            result.tensors["embedding"].storage_id,
            "constant-ddr:embedding",
        )
        self.assertFalse(
            any(
                task.name.startswith("__load_constant_")
                and "embedding" in task.writes
                for task in result.tasks
            )
        )
        command = next(
            operation
            for operation in result.assembled_operations
            if operation.name == "lookup"
        )
        self.assertEqual(command.opcode, 11)
        self.assertEqual(command.engine_opcode, 0x28)

    def test_argmax_lowers_to_sliced_complex_reduction(self) -> None:
        description = external_function(
            symbol="vocab_argmax",
            inputs=[tensor("logits", [1, 600], "int8")],
            constants=[],
            nodes=[
                {
                    "name": "select_token",
                    "op": "relax.argmax",
                    "inputs": ["logits"],
                    "outputs": [tensor("token_id", [1], "int32")],
                    "attrs": {
                        "axis": -1,
                        "keepdims": False,
                        "select_last_index": False,
                    },
                }
            ],
            outputs=["token_id"],
        )

        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        self.assertEqual(document["operators"][0]["type"], "ArgMax")
        result = tvm_relax_backend.compile_relax_function(description)
        reductions = [
            operation
            for operation in result.assembled_operations
            if operation.engine_opcode == 0x8D
        ]
        self.assertEqual(len(reductions), 3)
        self.assertEqual(
            [(operation.payload >> 14) & 0x7 for operation in reductions],
            [1, 1, 2],
        )
        self.assertEqual(result.tensors["token_id"].shape, (1,))

    def test_gather_survives_finite_l1_streaming(self) -> None:
        constants = []
        nodes = []
        outputs = []
        for index in range(3):
            table_name = f"table{index}"
            output_name = f"out{index}"
            constants.append(
                {
                    **tensor(table_name, [1, 4000], "int8"),
                    "data": [index] * 4000,
                }
            )
            nodes.append(
                {
                    "name": f"gather{index}",
                    "op": "relax.take",
                    "inputs": [table_name, "indices"],
                    "outputs": [tensor(output_name, [100, 4000], "int8")],
                    "attrs": {"axis": 0},
                }
            )
            outputs.append(output_name)
        description = external_function(
            symbol="streamed_gathers",
            inputs=[tensor("indices", [100], "int32")],
            constants=constants,
            nodes=nodes,
            outputs=outputs,
        )

        result = tvm_relax_backend.compile_relax_function(
            description, npu_model_compiler.TargetConfig(l1_bytes=1024 * 1024)
        )
        self.assertEqual(
            result.runtime["memory_schedule"]["mode"],
            "working_set_streaming",
        )
        gathers = [task for task in result.tasks if task.opcode == "GATHER_ND"]
        self.assertEqual(len(gathers), 3)
        for task in gathers:
            self.assertEqual(task.descriptor["common"]["src0"]["space"], "ddr")
            self.assertEqual(task.descriptor["common"]["aux0"]["space"], "l1")
            self.assertEqual(task.descriptor["common"]["dst"]["space"], "l1")
        self.assertEqual(
            result.runtime["memory_schedule"]["load_task_count"],
            1,
        )

    def test_matrix_to_complex_is_tiled_and_admitted_as_a_pipeline(self) -> None:
        rows = 64
        width = 16
        description = external_function(
            symbol="fused_matrix_silu_pipeline",
            inputs=[tensor("x", [rows, width], "int8")],
            constants=[
                {
                    **tensor("weight", [width, width], "int8"),
                    "data": [1] * (width * width),
                }
            ],
            nodes=[
                {
                    "name": "projection",
                    "composite": "transformer_npu.matmul",
                    "op": "relax.matmul",
                    "inputs": ["x", "weight"],
                    "outputs": [tensor("hidden", [rows, width], "int8")],
                    "attrs": {"out_dtype": "int8", "output_shift": 4},
                },
                {
                    "name": "activation",
                    "composite": "transformer_npu.silu",
                    "op": "relax.nn.silu",
                    "inputs": ["hidden"],
                    "outputs": [tensor("y", [rows, width], "int8")],
                },
            ],
            outputs=["y"],
        )

        result = tvm_relax_backend.compile_relax_function(description)
        pipeline = [
            operation
            for operation in result.assembled_operations
            if operation.engine in ("matrix", "complex")
        ]
        self.assertEqual(
            [operation.engine for operation in pipeline],
            ["matrix", "complex"] * 4,
        )
        for index in range(0, len(pipeline), 2):
            matrix, complex_op = pipeline[index:index + 2]
            self.assertIn(matrix.signal_event, complex_op.wait_events)
            if index + 2 < len(pipeline):
                self.assertNotIn(pipeline[index + 2].signal_event, complex_op.wait_events)
        self.assertEqual(
            result.runtime["instruction_schedule"]["policy"],
            "dependency_ready_engine_interleave",
        )
        self.assertEqual(
            result.runtime["instruction_schedule"]
            ["matrix_complex_dependency_edges"],
            4,
        )

    def test_int4_external_tensor_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "int8 or int16",
        ):
            tvm_relax_backend.compile_relax_function(
                matmul_add_relu_description("int4")
            )

    def test_w4a8_matmul_reaches_direct_hardware(self) -> None:
        description = external_function(
            inputs=[tensor("x", [16, 16], "int8")],
            constants=[{**tensor("w", [16, 16], "int4"),
                        "data": [i % 15 - 7 for i in range(256)]}],
            nodes=[{"name": "projection", "op": "relax.matmul",
                    "inputs": ["x", "w"],
                    "outputs": [tensor("y", [16, 16], "int32")],
                    "attrs": {"out_dtype": "int32"}}],
            outputs=["y"],
        )
        result = tvm_relax_backend.compile_relax_function(description)
        matrices = [task for task in result.tasks if task.opcode == "DIRECT_GEMM"]
        self.assertTrue(matrices)
        self.assertTrue(all(task.planning["w4a8"] for task in matrices))
        self.assertTrue(all(panel["b_int4"] for panel in result.runtime["direct_panels"]))
        description["inputs"][0]["dtype"] = "int16"
        with self.assertRaisesRegex(tvm_relax_backend.RelaxBackendError, "supported pairs"):
            tvm_relax_backend.compile_relax_function(description)

    def test_rank3_matmul_is_flattened_for_existing_compiler(self) -> None:
        description = external_function(
            symbol="fused_rank3_projection",
            inputs=[tensor("x", [2, 2, 3], "int8")],
            constants=[
                {
                    **tensor("weight", [3, 4], "int8"),
                    "data": [
                        1,
                        2,
                        -1,
                        0,
                        0,
                        -1,
                        1,
                        2,
                        2,
                        0,
                        1,
                        -1,
                    ],
                }
            ],
            nodes=[
                {
                    "name": "projection",
                    "composite": "transformer_npu.matmul",
                    "op": "relax.matmul",
                    "inputs": ["x", "weight"],
                    "outputs": [tensor("output", [2, 2, 4], "int32")],
                    "attrs": {"out_dtype": "int32"},
                }
            ],
            outputs=[tensor("output", [2, 2, 4], "int32")],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        self.assertEqual(document["inputs"][0]["shape"], [4, 3])
        output = next(
            item for item in document["tensors"] if item["name"] == "output"
        )
        self.assertEqual(output["shape"], [4, 4])

        result = tvm_relax_backend.compile_relax_function(description)
        self.assertEqual(result.tensors["x"].shape, (4, 3))
        self.assertEqual(result.tensors["output"].shape, (4, 4))
        self.assertEqual(result.tensors["output"].dtype, "int32")

    def test_int16_tanh_and_sigmoid_scales_are_preserved(self) -> None:
        description = external_function(
            symbol="fused_recurrent_activation",
            inputs=[tensor("x", [2, 8], "int16", scale=0.015625)],
            constants=[],
            nodes=[
                {
                    "name": "gate_tanh",
                    "composite": "transformer_npu.tanh",
                    "op": "relax.tanh",
                    "inputs": ["x"],
                    "outputs": [
                        tensor(
                            "tanh_out",
                            [2, 8],
                            "int16",
                            scale=0.015625,
                        )
                    ],
                },
                {
                    "name": "gate_sigmoid",
                    "composite": "transformer_npu.sigmoid",
                    "op": "relax.sigmoid",
                    "inputs": ["tanh_out"],
                    "outputs": [
                        tensor(
                            "output",
                            [2, 8],
                            "int16",
                            scale=0.015625,
                        )
                    ],
                    "attrs": {
                        "clip_min": -8.0,
                        "clip_max": 8.0,
                    },
                },
            ],
            outputs=["output"],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        first, second = document["operators"]
        self.assertEqual(first["attributes"]["input_scale"], 0.015625)
        self.assertEqual(first["attributes"]["output_scale"], 0.015625)
        self.assertEqual(second["attributes"]["input_scale"], 0.015625)
        self.assertEqual(second["attributes"]["output_scale"], 0.015625)

        result = tvm_relax_backend.compile_relax_function(description)
        activations = [
            task
            for task in result.tasks
            if task.opcode == "ACT"
        ]
        self.assertEqual(
            [task.descriptor["complex"]["function"] for task in activations],
            ["tanh", "sigmoid"],
        )
        self.assertTrue(
            all(
                task.descriptor["complex"]["src0_scale"] == 0.015625
                for task in activations
            )
        )

    def test_complex_math_family_lowers_to_npu_tasks(self) -> None:
        description = external_function(
            symbol="fused_complex_math_family",
            inputs=[tensor("x", [2, 8], "int8", scale=0.015625)],
            constants=[
                {
                    **tensor("gamma", [8], "int8", scale=0.015625),
                    "data": [1] * 8,
                },
                {
                    **tensor("beta", [8], "int8", scale=0.015625),
                    "data": [0] * 8,
                },
            ],
            nodes=[
                {
                    "name": "softmax",
                    "composite": "transformer_npu.softmax",
                    "op": "relax.nn.softmax",
                    "inputs": ["x"],
                    "outputs": [
                        tensor("softmax_out", [2, 8], "int8", scale=0.015625)
                    ],
                },
                {
                    "name": "gelu",
                    "composite": "transformer_npu.gelu",
                    "op": "relax.nn.gelu",
                    "inputs": ["softmax_out"],
                    "outputs": [
                        tensor("gelu_out", [2, 8], "int8", scale=0.015625)
                    ],
                },
                {
                    "name": "silu",
                    "composite": "transformer_npu.silu",
                    "op": "relax.nn.silu",
                    "inputs": ["gelu_out"],
                    "outputs": [
                        tensor("silu_out", [2, 8], "int8", scale=0.015625)
                    ],
                },
                {
                    "name": "layernorm",
                    "composite": "transformer_npu.layernorm",
                    "op": "relax.nn.layer_norm",
                    "inputs": ["silu_out", "gamma", "beta"],
                    "outputs": [
                        tensor(
                            "layernorm_out",
                            [2, 8],
                            "int8",
                            scale=0.015625,
                        )
                    ],
                    "attrs": {"axes": [-1], "epsilon": 1.0e-5},
                },
                {
                    "name": "rmsnorm",
                    "composite": "transformer_npu.rmsnorm",
                    "op": "relax.nn.rms_norm",
                    "inputs": ["layernorm_out", "gamma"],
                    "outputs": [
                        tensor("output", [2, 8], "int8", scale=0.015625)
                    ],
                    "attrs": {"axes": [-1], "epsilon": 1.0e-5},
                },
            ],
            outputs=["output"],
        )
        result = tvm_relax_backend.compile_relax_function(description)
        tasks = {
            task.name: task
            for task in result.tasks
            if task.name
            in {"softmax", "gelu", "silu", "layernorm", "rmsnorm"}
        }
        self.assertEqual(
            [tasks[name].opcode for name in (
                "softmax", "gelu", "silu", "layernorm", "rmsnorm"
            )],
            ["SOFTMAX", "ACT", "ACT", "NORM", "NORM"],
        )
        self.assertEqual(
            tasks["rmsnorm"].descriptor["complex"]["function"],
            "rmsnorm",
        )
        self.assertEqual(
            [
                item.name
                for item in result.assembled_operations
                if item.name
                in {"softmax", "gelu", "silu", "layernorm", "rmsnorm"}
            ],
            ["softmax", "gelu", "silu", "layernorm", "rmsnorm"],
        )

    def test_rmsnorm_rejects_nonconstant_gamma(self) -> None:
        description = external_function(
            inputs=[
                tensor("x", [2, 8], "int8"),
                tensor("gamma", [8], "int8"),
            ],
            constants=[],
            nodes=[
                {
                    "name": "rmsnorm",
                    "op": "relax.nn.rms_norm",
                    "inputs": ["x", "gamma"],
                    "outputs": [tensor("output", [2, 8], "int8")],
                }
            ],
            outputs=["output"],
        )
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "normalization gamma must be a serialized constant",
        ):
            tvm_relax_backend.compile_relax_function(description)

    def test_widening_mul_emits_vector_mul_with_int32_output(self) -> None:
        for dtype, source_stride in (("int8", 1), ("int16", 2)):
            with self.subTest(dtype=dtype):
                description = external_function(
                    symbol=f"fused_mul_{dtype}",
                    inputs=[
                        tensor("left", [2, 8], dtype),
                        tensor("right", [2, 8], dtype),
                    ],
                    constants=[],
                    nodes=[
                        {
                            "name": "product",
                            "composite": "transformer_npu.mul",
                            "op": "relax.multiply",
                            "inputs": ["left", "right"],
                            "outputs": [
                                tensor("output", [2, 8], "int32")
                            ],
                            "attrs": {"out_dtype": "int32"},
                        }
                    ],
                    outputs=["output"],
                )
                result = tvm_relax_backend.compile_relax_function(description)
                task = next(
                    item for item in result.tasks if item.name == "product"
                )
                self.assertEqual(task.engine, "vector")
                self.assertEqual(task.opcode, "MUL")
                self.assertEqual(result.tensors["output"].dtype, "int32")
                self.assertEqual(
                    task.descriptor["vector"][
                        "src0_elem_stride_bytes"
                    ],
                    source_stride,
                )
                self.assertEqual(
                    task.descriptor["vector"]["dst_elem_stride_bytes"],
                    4,
                )
                assembled = next(
                    item
                    for item in result.assembled_operations
                    if item.name == "product"
                )
                self.assertEqual(assembled.engine, "vector")
                self.assertEqual(assembled.opcode, 18)
                self.assertEqual(assembled.engine_opcode, 0x62)

    def test_mul_rejects_non_int32_output(self) -> None:
        description = external_function(
            inputs=[
                tensor("left", [1, 8], "int8"),
                tensor("right", [1, 8], "int8"),
            ],
            constants=[],
            nodes=[
                {
                    "name": "bad_product",
                    "composite": "transformer_npu.mul",
                    "inputs": ["left", "right"],
                    "outputs": [tensor("output", [1, 8], "int8")],
                }
            ],
            outputs=["output"],
        )
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "Mul output must use int32",
        ):
            tvm_relax_backend.relax_function_to_model_document(description)

    def test_named_tensor_declarations_can_describe_node_outputs(self) -> None:
        description = external_function(
            inputs=[tensor("x", [1, 8], "int8")],
            constants=[],
            tensors=[tensor("output", [1, 8], "int8")],
            nodes=[
                {
                    "name": "activation",
                    "composite": "transformer_npu.relu",
                    "inputs": ["x"],
                    "outputs": ["output"],
                }
            ],
            outputs=["output"],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        self.assertEqual(document["operators"][0]["outputs"], ["output"])
        result = npu_model_compiler.compile_model_document(
            document,
            npu_model_compiler.TargetConfig(),
        )
        self.assertIn("output", result.tensors)

    def test_artifact_writer_reuses_c_model_package(self) -> None:
        description = matmul_add_relu_description()
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "relax_graph.json"
            input_path.write_text(
                json.dumps(description),
                encoding="utf-8",
            )
            files, result = tvm_relax_backend.output_artifacts(
                input_path,
                npu_model_compiler.TargetConfig(),
                True,
            )

        self.assertIn("relax_graph_model.h", files)
        self.assertIn("relax_graph_model.c", files)
        self.assertIn("relax_graph.model.json", files)
        self.assertIn("relax_graph.npuasm.json", files)
        self.assertIn("relax_graph.cmd.bin", files)
        self.assertIn("relax_graph.const.bin", files)
        source = files["relax_graph_model.c"].decode("ascii")
        self.assertIn("relax_graph_model_commands", source)
        self.assertIn("relax_graph_model_weights", source)
        self.assertIn("relax_graph_model_config", source)
        normalized = json.loads(
            files["relax_graph.model.json"].decode("utf-8")
        )
        self.assertEqual(
            [item["type"] for item in normalized["operators"]],
            ["MatMul", "Add", "ReLU"],
        )
        self.assertEqual(
            result.runtime["frontend"]["codegen"],
            "transformer_npu",
        )

    def test_codegen_target_options_support_array_aliases(self) -> None:
        self.assertTrue(
            tvm_relax_backend.target_from_codegen_options(
                None
            ).direct_array_enable
        )
        target = tvm_relax_backend.target_from_codegen_options(
            {
                "array_rows": 16,
                "array_cols": 16,
                "l1_bytes": 1 << 19,
            }
        )
        self.assertEqual(target.base_mul_rows, 16)
        self.assertEqual(target.base_mul_cols, 16)
        self.assertEqual(target.l1_bytes, 1 << 19)

        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "conflicts with options.array_rows",
        ):
            tvm_relax_backend.target_from_codegen_options(
                {"array_rows": 16, "base_mul_rows": 8}
            )
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "unsupported option\\(s\\): unknown_target_field",
        ):
            tvm_relax_backend.target_from_codegen_options(
                {"unknown_target_field": 1}
            )

    def test_artifact_callback_is_stable_and_writes_joint_c_sources(
        self,
    ) -> None:
        description = matmul_add_relu_description()
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_dir,
                emit_raw=True,
                embed_artifacts=False,
            )
            first = callback(
                description,
                {"array_rows": 16, "array_cols": 16},
            )
            second = callback(
                description,
                {"array_rows": 16, "array_cols": 16},
            )

            self.assertEqual(first, second)
            self.assertEqual(first["c_source"], "")
            key = first["artifact_key"]
            package = f"{key}_model"
            expected = {
                f"{key}.relax.json",
                f"{package}.h",
                f"{package}.c",
                f"{key}.tvm_entry.c",
                f"{key}.generated_entry.c",
                f"{key}.model.json",
                f"{key}.npuasm.json",
                f"{key}.cmd.bin",
                f"{key}.const.bin",
                f"{key}.runtime.json",
                f"{key}.manifest.json",
            }
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                expected,
            )
            entry_source = (
                output_dir / f"{key}.tvm_entry.c"
            ).read_text(encoding="ascii")
            generated_entry_source = (
                output_dir / f"{key}.generated_entry.c"
            ).read_text(encoding="ascii")
            model_source = (
                output_dir / f"{package}.c"
            ).read_text(encoding="ascii")
            self.assertIn(f'#include "{package}.h"', entry_source)
            self.assertIn(
                "#include <npu_tvm_runtime.h>",
                entry_source,
            )
            self.assertIn("npu_tvm_runtime_invoke", entry_source)
            self.assertIn(
                f"{first['entry_symbol']}_with_weights",
                entry_source,
            )
            self.assertEqual(
                first["generated_entry_symbol"],
                f"{key}_generated_entry",
            )
            self.assertEqual(
                first["generated_init_symbol"],
                f"{key}_generated_entry_init",
            )
            self.assertEqual(
                first["generated_run_token_symbol"],
                f"{key}_generated_entry_run_token",
            )
            self.assertEqual(
                first["generated_deinit_symbol"],
                f"{key}_generated_entry_deinit",
            )
            self.assertGreater(first["generated_workspace_bytes"], 0)
            self.assertGreater(first["replay_rearm_event_count"], 0)
            self.assertIn("npu_drv_program_launch", generated_entry_source)
            self.assertIn("npu_drv_program_wait", generated_entry_source)
            self.assertIn(
                "NPU_DRV_PROGRAM_COMPLETION_ID", generated_entry_source
            )
            self.assertIn("npu_drv_submit_batch", generated_entry_source)
            self.assertIn("_submit_range(", generated_entry_source)
            self.assertIn("npu_drv_wait_task", generated_entry_source)
            self.assertIn("wait_for_interrupt", generated_entry_source)
            self.assertIn(
                f"{key}_generated_entry_init(", generated_entry_source
            )
            self.assertIn(
                f"{key}_generated_entry_run_token(",
                generated_entry_source,
            )
            self.assertIn(
                f"{key}_generated_entry_deinit(", generated_entry_source
            )
            self.assertIn("_rearm_for_replay(", generated_entry_source)
            self.assertNotIn(
                "npu_tvm_runtime_invoke", generated_entry_source
            )
            self.assertNotIn(
                "npu_tvm_runtime.h", generated_entry_source
            )
            self.assertNotIn(
                f"const {package}_cmd128_t {package}_commands",
                entry_source,
            )
            self.assertIn(
                f"const {package}_cmd128_t {package}_commands",
                model_source,
            )
            manifest = json.loads(
                (
                    output_dir / f"{key}.manifest.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["command_count"], first["command_count"])
            self.assertEqual(manifest["weight_bytes"], first["weight_bytes"])
            self.assertEqual(
                manifest["generated_entry"],
                {
                    "symbol": first["generated_entry_symbol"],
                    "init_symbol": first["generated_init_symbol"],
                    "run_token_symbol": first[
                        "generated_run_token_symbol"
                    ],
                    "deinit_symbol": first["generated_deinit_symbol"],
                    "workspace_bytes": first["generated_workspace_bytes"],
                    "persistent_session": True,
                    "replay_rearm_event_count": first[
                        "replay_rearm_event_count"
                    ],
                },
            )

            compiler = shutil.which("cc")
            if compiler is not None:
                for source_name in (
                    f"{package}.c",
                    f"{key}.tvm_entry.c",
                    f"{key}.generated_entry.c",
                ):
                    subprocess.run(
                        [
                            compiler,
                            "-std=c11",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            f"-I{output_dir}",
                            f"-I{ROOT.parent / 'driver' / 'include'}",
                            "-c",
                            str(output_dir / source_name),
                            "-o",
                            str(output_dir / f"{source_name}.o"),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )

    def test_external_weights_are_raw_and_excluded_from_workspace(self) -> None:
        description = matmul_add_relu_description()
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            embedded_dir = output_dir / "embedded"
            external_dir = output_dir / "external"
            embedded = tvm_relax_backend.make_artifact_callback(
                artifact_dir=embedded_dir,
                embed_artifacts=False,
            )(description, {})
            external = tvm_relax_backend.make_artifact_callback(
                artifact_dir=external_dir,
                embed_artifacts=False,
                external_weights=True,
            )(description, {})
            key = external["artifact_key"]
            package = f"{key}_model"
            model_source = (external_dir / f"{package}.c").read_text(
                encoding="ascii"
            )
            model_header = (external_dir / f"{package}.h").read_text(
                encoding="ascii"
            )
            generated_source = (
                external_dir / f"{key}.generated_entry.c"
            ).read_text(encoding="ascii")
            manifest = json.loads(
                (external_dir / f"{key}.manifest.json").read_text()
            )
            raw_weights = (external_dir / f"{key}.const.bin").read_bytes()

            self.assertEqual(
                external["weight_storage"], "external_ddr_resident"
            )
            self.assertEqual(len(raw_weights), external["weight_bytes"])
            self.assertLess(
                external["generated_workspace_bytes"],
                embedded["generated_workspace_bytes"],
            )
            self.assertNotIn(
                f"const uint8_t {package}_weights[", model_source
            )
            self.assertNotIn(
                f"extern const uint8_t {package}_weights[", model_header
            )
            self.assertIn(
                f"#define {package.upper()}_WEIGHTS_EMBEDDED 0u", model_header
            )
            self.assertNotIn(f"{package}_weights", generated_source)
            self.assertIn(
                "platform->weight_region_physical_address", generated_source
            )
            self.assertEqual(
                manifest["generated_entry"]["weight_storage"],
                "external_ddr_resident",
            )
            self.assertEqual(
                manifest["generated_entry"]["weight_artifact"],
                f"{key}.const.bin",
            )

            compiler = shutil.which("cc")
            if compiler is not None:
                for source_name in (
                    f"{package}.c",
                    f"{key}.tvm_entry.c",
                    f"{key}.generated_entry.c",
                ):
                    subprocess.run(
                        [
                            compiler,
                            "-std=c11",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            f"-I{external_dir}",
                            f"-I{ROOT.parent / 'driver' / 'include'}",
                            "-c",
                            str(external_dir / source_name),
                            "-o",
                            str(external_dir / f"{source_name}.o"),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )

    def test_callback_translation_unit_compiles_as_cpp(self) -> None:
        compiler = shutil.which("g++")
        if compiler is None:
            self.skipTest("g++ is not available")
        runtime_source = r"""
NPU_TVM_EXTERN_C int32_t npu_tvm_runtime_invoke(
    const npu_tvm_runtime_model_t *model,
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs)
{
    (void)model;
    (void)inputs;
    (void)num_inputs;
    (void)outputs;
    (void)num_outputs;
    return 0;
}
"""
        artifact = tvm_relax_backend.make_artifact_callback(
            runtime_c_source=runtime_source
        )(
            matmul_add_relu_description(),
            {"array_rows": 16, "array_cols": 16},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            include = root / "include" / "dlpack"
            include.mkdir(parents=True)
            (include / "dlpack.h").write_text(
                """
#ifndef TEST_DLPACK_H
#define TEST_DLPACK_H
#include <stdint.h>
typedef struct {
    void *data;
    uint64_t byte_offset;
} DLTensor;
#endif
""",
                encoding="ascii",
            )
            source = root / "generated.cc"
            source.write_text(artifact["c_source"], encoding="ascii")
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{root / 'include'}",
                    "-c",
                    str(source),
                    "-o",
                    str(root / "generated.o"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

    def test_runtime_scalar_uses_scalar_broadcast(self) -> None:
        description = external_function(
            inputs=[
                tensor("matrix", [2, 4], "int8"),
                tensor("runtime_scalar", [1], "int8"),
            ],
            constants=[],
            nodes=[
                {
                    "name": "add_scalar",
                    "composite": "transformer_npu.add",
                    "inputs": ["matrix", "runtime_scalar"],
                    "outputs": [tensor("output", [2, 4], "int8")],
                }
            ],
            outputs=["output"],
        )
        result = tvm_relax_backend.compile_relax_function(description)
        task = next(item for item in result.tasks if item.name == "add_scalar")
        self.assertEqual(task.descriptor["vector"]["broadcast1"], "scalar")
        self.assertEqual(
            task.descriptor["vector"]["src1_row_stride_bytes"],
            0,
        )

    def test_wraparound_add_request_is_encoded(self) -> None:
        description = matmul_add_relu_description()
        description["nodes"][1]["attrs"] = {"saturate_enable": False}
        result = tvm_relax_backend.compile_relax_function(description)
        task = next(item for item in result.tasks if item.opcode == "ADD")
        self.assertEqual(task.descriptor["vector"]["overflow_mode"], "wrap")
        add_command = next(
            item for item in result.assembled_operations if item.engine == "vector"
        )
        self.assertEqual(add_command.payload & 0x3, 2)

    def test_qdq_add_uses_fixed_point_complex_command(self) -> None:
        description = external_function(
            symbol="fused_qdq_add",
            inputs=[
                tensor("left", [2, 4], "int8"),
                tensor("bias", [4], "int8"),
            ],
            constants=[],
            nodes=[
                {
                    "name": "qadd",
                    "composite": "transformer_npu.qadd",
                    "op": "relax.add",
                    "inputs": ["left", "bias"],
                    "outputs": [tensor("output", [2, 4], "int8")],
                    "attrs": {
                        "input0_scale": 0.5,
                        "input0_zero_point": 3,
                        "input1_scale": 0.25,
                        "input1_zero_point": 1,
                        "output_scale": 1.0,
                        "output_zero_point": 0,
                        "activation_min": 0,
                        "activation_max": 6,
                    },
                }
            ],
            outputs=["output"],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        parameters = next(
            item
            for item in document["constants"]
            if item["name"].startswith("__qadd_params_")
        )
        self.assertEqual(parameters["shape"], [16])
        self.assertEqual(parameters["dtype"], "int32")
        self.assertEqual(parameters["data"][0], 0x31444151)
        self.assertEqual(parameters["data"][1:4], [-3, -1, 0])
        self.assertEqual(parameters["data"][10:13], [20, 0, 6])

        result = tvm_relax_backend.compile_relax_function(description)
        task = next(item for item in result.tasks if item.name == "qadd")
        self.assertEqual(task.engine, "complex")
        self.assertEqual(task.opcode, "ADD_RESCALE")
        self.assertEqual(task.descriptor["complex"]["src1_broadcast"], "feature")
        command = next(
            item
            for item in result.assembled_operations
            if item.engine == "complex"
        )
        self.assertEqual(command.payload & 1, 1)

    def test_qdq_add_rejects_incomplete_numeric_parameters(self) -> None:
        description = external_function(
            symbol="invalid_qdq_add",
            inputs=[
                tensor("left", [4], "int8"),
                tensor("right", [4], "int8"),
            ],
            constants=[],
            nodes=[
                {
                    "name": "qadd",
                    "composite": "transformer_npu.qadd",
                    "inputs": ["left", "right"],
                    "outputs": [tensor("output", [4], "int8")],
                    "attrs": {"input0_scale": 0.5},
                }
            ],
            outputs=["output"],
        )
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "integer rescaled Add is missing",
        ):
            tvm_relax_backend.compile_relax_function(description)

    def test_qdq_mul_uses_tflite_fixed_point_complex_command(self) -> None:
        description = external_function(
            symbol="fused_qdq_mul",
            inputs=[
                tensor("left", [2, 4], "int8"),
                tensor("scale", [1], "int8"),
            ],
            constants=[],
            nodes=[
                {
                    "name": "qmul",
                    "composite": "transformer_npu.qmul",
                    "op": "relax.multiply",
                    "inputs": ["left", "scale"],
                    "outputs": [tensor("output", [2, 4], "int8")],
                    "attrs": {
                        "input0_scale": 0.3,
                        "input0_zero_point": -3,
                        "input1_scale": 0.25,
                        "input1_zero_point": 5,
                        "output_scale": 0.05,
                        "output_zero_point": -7,
                        "activation_min": -100,
                        "activation_max": 100,
                    },
                }
            ],
            outputs=["output"],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        parameters = next(
            item
            for item in document["constants"]
            if item["name"].startswith("__qmul_params_")
        )
        self.assertEqual(parameters["data"][:8], [
            0x314C4D51,
            3,
            -5,
            -7,
            1610612736,
            1,
            -100,
            100,
        ])

        result = tvm_relax_backend.compile_relax_function(description)
        task = next(item for item in result.tasks if item.name == "qmul")
        self.assertEqual(task.engine, "complex")
        self.assertEqual(task.opcode, "MUL_RESCALE")
        self.assertEqual(task.descriptor["complex"]["src1_broadcast"], "scalar")
        command = next(
            item
            for item in result.assembled_operations
            if item.engine == "complex"
        )
        self.assertEqual(command.opcode, 36)
        self.assertEqual(command.payload & 1, 1)

    def test_qdq_matmul_uses_int32_accumulator_and_requantize(self) -> None:
        description = external_function(
            symbol="fused_qdq_matmul",
            inputs=[tensor("left", [2, 4], "int8")],
            constants=[
                {
                    **tensor("weight", [4, 3], "int8"),
                    "data": [1, 2, 3, 4, -5, 6, 7, 8, 9, -10, 11, 12],
                }
            ],
            nodes=[
                {
                    "name": "accumulator",
                    "composite": "transformer_npu.matmul",
                    "op": "relax.matmul",
                    "inputs": ["left", "weight"],
                    "outputs": [tensor("accumulator", [2, 3], "int32")],
                    "attrs": {"out_dtype": "int32"},
                },
                {
                    "name": "output",
                    "composite": "transformer_npu.qrequant",
                    "op": "transformer_npu.requantize",
                    "inputs": ["accumulator"],
                    "outputs": [tensor("output", [2, 3], "int8")],
                    "attrs": {
                        "accumulator_scale": 0.01,
                        "output_scale": 0.04,
                        "output_zero_point": -3,
                        "activation_min": -64,
                        "activation_max": 63,
                    },
                },
            ],
            outputs=["output"],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        parameters = next(
            item
            for item in document["constants"]
            if item["name"].startswith("__qrequant_params_")
        )
        self.assertEqual(
            parameters["data"][:6],
            [0x31515251, -3, 1 << 30, -1, -64, 63],
        )

        result = tvm_relax_backend.compile_relax_function(description)
        matrix = next(item for item in result.tasks if item.name == "accumulator")
        requant = next(item for item in result.tasks if item.name == "output")
        self.assertEqual(matrix.engine, "matrix")
        self.assertEqual(requant.engine, "complex")
        self.assertEqual(requant.opcode, "REQUANTIZE")
        command = next(
            item
            for item in result.assembled_operations
            if item.engine == "complex"
        )
        self.assertEqual(command.opcode, 37)
        self.assertEqual(command.command[10] & 0x3, 2)
        self.assertEqual(command.payload & 1, 1)

    def test_qdq_sigmoid_uses_quantized_complex_activation(self) -> None:
        description = external_function(
            symbol="fused_qdq_sigmoid",
            inputs=[tensor("source", [2, 4], "int8")],
            constants=[],
            nodes=[
                {
                    "name": "qsigmoid",
                    "composite": "transformer_npu.qsigmoid",
                    "op": "relax.sigmoid",
                    "inputs": ["source"],
                    "outputs": [tensor("output", [2, 4], "int8")],
                    "attrs": {
                        "input_scale": 0.3,
                        "input_zero_point": -7,
                        "output_scale": 1.0 / 256.0,
                        "output_zero_point": -128,
                        "clip_min": -8.0,
                        "clip_max": 8.0,
                    },
                }
            ],
            outputs=["output"],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        parameters = next(
            item
            for item in document["constants"]
            if item["name"].startswith("__qact_params_")
        )
        self.assertEqual(parameters["shape"], [16])
        self.assertEqual(parameters["dtype"], "int32")
        self.assertEqual(parameters["data"][0], 0x31544151)
        self.assertEqual(parameters["data"][3:5], [-7, -128])

        result = tvm_relax_backend.compile_relax_function(description)
        task = next(item for item in result.tasks if item.name == "qsigmoid")
        self.assertEqual(task.engine, "complex")
        self.assertEqual(task.opcode, "ACT")
        self.assertEqual(task.descriptor["common"]["scale_mode"], "none")
        self.assertIn("quant_params", task.descriptor["common"])
        command = next(
            item
            for item in result.assembled_operations
            if item.engine == "complex"
        )
        self.assertEqual(command.payload & 0x7, 1)

    def test_qdq_softmax_uses_quantized_complex_parameters(self) -> None:
        description = external_function(
            symbol="fused_qdq_softmax",
            inputs=[tensor("source", [2, 4], "int8")],
            constants=[],
            nodes=[
                {
                    "name": "qsoftmax",
                    "composite": "transformer_npu.qsoftmax",
                    "op": "relax.nn.softmax",
                    "inputs": ["source"],
                    "outputs": [tensor("output", [2, 4], "int8")],
                    "attrs": {
                        "axis": -1,
                        "input_scale": 0.3,
                        "input_zero_point": -7,
                        "output_scale": 1.0 / 256.0,
                        "output_zero_point": -128,
                    },
                }
            ],
            outputs=["output"],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        parameters = next(
            item
            for item in document["constants"]
            if item["name"].startswith("__qsoftmax_params_")
        )
        self.assertEqual(parameters["shape"], [16])
        self.assertEqual(parameters["dtype"], "int32")
        self.assertEqual(parameters["data"][0], 0x314D5351)
        self.assertEqual(parameters["data"][3:5], [-7, -128])

        result = tvm_relax_backend.compile_relax_function(description)
        task = next(item for item in result.tasks if item.name == "qsoftmax")
        self.assertEqual(task.engine, "complex")
        self.assertEqual(task.opcode, "SOFTMAX")
        self.assertEqual(task.descriptor["common"]["scale_mode"], "none")
        self.assertIn("quant_params", task.descriptor["common"])
        command = next(
            item
            for item in result.assembled_operations
            if item.engine == "complex"
        )
        self.assertEqual(command.payload & 0x7, 1)

    def test_qdq_layernorm_uses_quantized_complex_parameters(self) -> None:
        description = external_function(
            symbol="fused_qdq_layernorm",
            inputs=[tensor("source", [2, 4], "int8")],
            constants=[
                {**tensor("gamma", [4], "int8"), "data": [4, 4, 4, 4]},
                {**tensor("beta", [4], "int8"), "data": [-2, -2, -2, -2]},
            ],
            nodes=[
                {
                    "name": "qlayernorm",
                    "composite": "transformer_npu.qlayernorm",
                    "op": "relax.nn.layer_norm",
                    "inputs": ["source", "gamma", "beta"],
                    "outputs": [tensor("output", [2, 4], "int8")],
                    "attrs": {
                        "axes": [-1],
                        "epsilon": 2.5e-5,
                        "center": True,
                        "scale": True,
                        "input_scale": 0.3,
                        "input_zero_point": -7,
                        "gamma_scale": 0.02,
                        "gamma_zero_point": 3,
                        "beta_scale": 0.01,
                        "beta_zero_point": -2,
                        "output_scale": 0.04,
                        "output_zero_point": -5,
                    },
                }
            ],
            outputs=["output"],
        )
        document = tvm_relax_backend.relax_function_to_model_document(
            description
        )
        parameters = next(
            item
            for item in document["constants"]
            if item["name"].startswith("__qnorm_params_")
        )
        self.assertEqual(parameters["shape"], [16])
        self.assertEqual(parameters["dtype"], "int32")
        self.assertEqual(parameters["data"][0], 0x314D4E51)
        self.assertEqual(parameters["data"][6:10], [-7, 3, -2, -5])

        result = tvm_relax_backend.compile_relax_function(description)
        task = next(item for item in result.tasks if item.name == "qlayernorm")
        self.assertEqual(task.engine, "complex")
        self.assertEqual(task.opcode, "NORM")
        self.assertEqual(task.descriptor["common"]["scale_mode"], "none")
        self.assertIn("quant_params", task.descriptor["common"])
        command = next(
            item
            for item in result.assembled_operations
            if item.engine == "complex"
        )
        self.assertEqual(command.payload & 0x3, 1)

    def test_wrong_codegen_is_rejected(self) -> None:
        description = matmul_add_relu_description()
        description["attrs"]["Codegen"] = "llvm"
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "must be 'transformer_npu'",
        ):
            tvm_relax_backend.relax_function_to_model_document(description)

    def test_composite_namespace_is_checked(self) -> None:
        description = matmul_add_relu_description()
        description["nodes"][0]["composite"] = "other.matmul"
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "transformer_npu\\.\\* namespace",
        ):
            tvm_relax_backend.relax_function_to_model_document(description)

    def test_unsupported_call_reports_node_and_supported_calls(self) -> None:
        description = external_function(
            inputs=[tensor("x", [1, 8], "int8")],
            constants=[],
            nodes=[
                {
                    "name": "unsupported_exp",
                    "op": "relax.exp",
                    "inputs": ["x"],
                    "outputs": [tensor("output", [1, 8], "int8")],
                }
            ],
            outputs=["output"],
        )
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "nodes\\[0\\]\\.op: unsupported call 'relax.exp'",
        ) as context:
            tvm_relax_backend.relax_function_to_model_document(description)
        self.assertIn("transformer_npu.matmul", str(context.exception))
        self.assertIn("transformer_npu.sigmoid", str(context.exception))

    def test_dynamic_shape_is_rejected_before_model_compile(self) -> None:
        description = matmul_add_relu_description()
        description["inputs"][0]["shape"] = [2, -1]
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "inputs\\[0\\]\\.shape\\[1\\]: must be at least 1",
        ):
            tvm_relax_backend.relax_function_to_model_document(description)

    def test_unknown_node_attribute_is_not_silently_ignored(self) -> None:
        description = matmul_add_relu_description()
        description["nodes"][2]["attrs"] = {"axis": 1}
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "unsupported attribute\\(s\\): axis",
        ):
            tvm_relax_backend.relax_function_to_model_document(description)

    def test_activation_scale_must_fit_instruction_field(self) -> None:
        description = external_function(
            inputs=[tensor("x", [1, 8], "int8")],
            constants=[],
            nodes=[
                {
                    "name": "activation",
                    "composite": "transformer_npu.tanh",
                    "inputs": ["x"],
                    "outputs": [tensor("output", [1, 8], "int8")],
                    "attrs": {"input_scale": 0.1},
                }
            ],
            outputs=["output"],
        )
        with self.assertRaisesRegex(
            tvm_relax_backend.RelaxBackendError,
            "input_scale: must equal 2\\^e with e in -8\\.\\.7",
        ):
            tvm_relax_backend.relax_function_to_model_document(description)


if __name__ == "__main__":
    unittest.main()
