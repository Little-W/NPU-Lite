from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRADITIONAL = ROOT / "traditional"
sys.path.insert(0, str(TRADITIONAL))

import npu_assembler
import l1_memory_scheduler
import npu_model_compiler as compiler
import model_artifacts
from frontends import options_from_namespace


def add_model(dtype: str = "int8", columns: int = 4) -> dict:
    return {
        "schema_version": 1,
        "model": {"name": f"add_{dtype}"},
        "inputs": [
            {"name": "x", "shape": [2, columns], "dtype": dtype}
        ],
        "constants": [
            {
                "name": "bias",
                "shape": [2, columns],
                "dtype": dtype,
                "data": [1] * (2 * columns),
            }
        ],
        "operators": [
            {
                "name": "sum",
                "type": "Add",
                "inputs": ["x", "bias"],
                "outputs": ["y"],
            }
        ],
        "outputs": ["y"],
    }


def identity(width: int) -> list[int]:
    return [
        1 if row == column else 0
        for row in range(width)
        for column in range(width)
    ]


def attention_model(tokens: int = 4, width: int = 8) -> dict:
    constants = [
        {
            "name": name,
            "shape": [width, width],
            "dtype": "int8",
            "data": identity(width),
        }
        for name in ("wq", "wk", "wv", "wo")
    ]
    return {
        "schema_version": 1,
        "model": {"name": "attention"},
        "inputs": [
            {"name": "x", "shape": [tokens, width], "dtype": "int8"}
        ],
        "constants": constants,
        "operators": [
            {
                "name": "attention",
                "type": "MultiHeadAttention",
                "inputs": ["x", "wq", "wk", "wv", "wo"],
                "outputs": ["y"],
                "attributes": {"num_heads": 2},
            }
        ],
        "outputs": ["y"],
    }


def int16_matmul_model() -> dict:
    return {
        "schema_version": 1,
        "model": {"name": "int16_matmul"},
        "inputs": [
            {"name": "x", "shape": [1, 2], "dtype": "int16"}
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [2, 1],
                "dtype": "int16",
                "data": [-32768, 0x1234],
            }
        ],
        "operators": [
            {
                "name": "projection",
                "type": "MatMul",
                "inputs": ["x", "weight"],
                "outputs": ["y"],
            }
        ],
        "outputs": ["y"],
    }


def blocked_matmul_model() -> dict:
    rows = 256
    reduction = 64
    columns = 256
    return {
        "schema_version": 1,
        "model": {"name": "blocked_matmul"},
        "inputs": [
            {
                "name": "x",
                "shape": [rows, reduction],
                "dtype": "int8",
            }
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [reduction, columns],
                "dtype": "int8",
                "data": [
                    1 if column % reduction == row else 0
                    for row in range(reduction)
                    for column in range(columns)
                ],
            }
        ],
        "operators": [
            {
                "name": "projection",
                "type": "MatMul",
                "inputs": ["x", "weight"],
                "outputs": ["y"],
                "attributes": {
                    "block_m": 64,
                    "block_n": 64,
                    "block_k": 64,
                },
            }
        ],
        "outputs": ["y"],
    }


def cmodel_blocked_matmul_model() -> dict:
    rows = 64
    reduction = 16
    columns = 64
    return {
        "schema_version": 1,
        "model": {"name": "array_target_matmul"},
        "inputs": [
            {
                "name": "x",
                "shape": [rows, reduction],
                "dtype": "int8",
            }
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [reduction, columns],
                "dtype": "int8",
                "data": [
                    (
                        2
                        if row == column % reduction
                        else (
                            -1
                            if row == (column + 5) % reduction
                            else 0
                        )
                    )
                    for row in range(reduction)
                    for column in range(columns)
                ],
            }
        ],
        "operators": [
            {
                "name": "projection",
                "type": "MatMul",
                "inputs": ["x", "weight"],
                "outputs": ["y"],
                "attributes": {
                    "block_m": 16,
                    "block_n": 16,
                    "block_k": 16,
                },
            }
        ],
        "outputs": ["y"],
    }


def finite_l1_transformer_model(
    *,
    tokens: int = 4,
    width: int = 64,
    ffn_width: int = 320,
) -> dict:
    constants = [
        {
            "name": name,
            "shape": [width, width],
            "dtype": "int8",
            "data": identity(width),
        }
        for name in ("wq", "wk", "wv", "wo")
    ]
    constants.extend(
        [
            {
                "name": "w1",
                "shape": [width, ffn_width],
                "dtype": "int8",
                "data": [
                    1 if row == column else 0
                    for row in range(width)
                    for column in range(ffn_width)
                ],
            },
            {
                "name": "w2",
                "shape": [ffn_width, width],
                "dtype": "int8",
                "data": [
                    1 if row == column else 0
                    for row in range(ffn_width)
                    for column in range(width)
                ],
            },
        ]
    )
    return {
        "schema_version": 1,
        "model": {"name": "finite_l1_transformer"},
        "inputs": [
            {"name": "x", "shape": [tokens, width], "dtype": "int8"}
        ],
        "constants": constants,
        "operators": [
            {
                "name": "attention",
                "type": "MultiHeadAttention",
                "inputs": ["x", "wq", "wk", "wv", "wo"],
                "outputs": ["attention_output"],
                "attributes": {"num_heads": 4},
            },
            {
                "name": "ffn_up",
                "type": "MatMul",
                "inputs": ["attention_output", "w1"],
                "outputs": ["ffn_hidden"],
            },
            {
                "name": "ffn_activation",
                "type": "GELU",
                "inputs": ["ffn_hidden"],
                "outputs": ["ffn_activated"],
            },
            {
                "name": "ffn_down",
                "type": "MatMul",
                "inputs": ["ffn_activated", "w2"],
                "outputs": ["y"],
            },
        ],
        "outputs": ["y"],
    }


def finite_l1_chunked_activation_model() -> dict:
    return {
        "schema_version": 1,
        "model": {"name": "segment_activation"},
        "inputs": [
            {"name": "x", "shape": [64, 256], "dtype": "int8"}
        ],
        "constants": [],
        "operators": [
            {
                "name": "gelu",
                "type": "GELU",
                "inputs": ["x"],
                "outputs": ["y"],
            }
        ],
        "outputs": ["y"],
    }


class TaskDependencyReductionTests(unittest.TestCase):
    @staticmethod
    def task(
        name: str,
        *,
        reads: tuple[str, ...] = (),
        writes: tuple[str, ...] = (),
        extra_after: tuple[str, ...] = (),
    ) -> compiler.VirtualTask:
        return compiler.VirtualTask(
            name=name,
            engine="control",
            opcode="WAIT",
            reads=reads,
            writes=writes,
            descriptor={},
            extra_after=extra_after,
        )

    def reduce(
        self,
        tasks: list[compiler.VirtualTask],
        tensors: dict[str, compiler.TensorInfo] | None = None,
    ) -> dict[str, tuple[str, ...]]:
        values = compiler.task_dependencies(tasks, tensors or {})
        return compiler.remove_redundant_task_dependencies(tasks, values)

    def test_diamond_dependency_drops_common_predecessor(self) -> None:
        tasks = [
            self.task("root"),
            self.task("left", extra_after=("root",)),
            self.task("right", extra_after=("root",)),
            self.task(
                "join",
                extra_after=("root", "left", "right"),
            ),
        ]

        reduced = self.reduce(tasks)

        self.assertEqual(reduced["left"], ("root",))
        self.assertEqual(reduced["right"], ("root",))
        self.assertEqual(reduced["join"], ("left", "right"))

    def test_independent_dependencies_are_retained(self) -> None:
        tasks = [
            self.task("first"),
            self.task("second"),
            self.task(
                "consumer",
                extra_after=("first", "second"),
            ),
        ]

        reduced = self.reduce(tasks)

        self.assertEqual(reduced["consumer"], ("first", "second"))

    def test_extra_after_dependency_can_be_removed(self) -> None:
        tensor = compiler.TensorInfo(
            name="value",
            shape=(1,),
            dtype="int8",
            kind="activation",
        )
        tasks = [
            self.task("producer", writes=("value",)),
            self.task(
                "reader",
                reads=("value",),
            ),
            self.task(
                "consumer",
                extra_after=("producer", "reader"),
            ),
        ]

        reduced = self.reduce(tasks, {"value": tensor})

        self.assertEqual(reduced["reader"], ("producer",))
        self.assertEqual(reduced["consumer"], ("reader",))

    def test_retained_order_is_deterministic(self) -> None:
        tasks = [
            self.task("root"),
            self.task("left", extra_after=("root",)),
            self.task("right", extra_after=("root",)),
            self.task("independent"),
            self.task(
                "consumer",
                extra_after=(
                    "right",
                    "root",
                    "independent",
                    "left",
                ),
            ),
        ]

        observed = {
            self.reduce(tasks)["consumer"]
            for _ in range(32)
        }

        self.assertEqual(
            observed,
            {("right", "independent", "left")},
        )

    def test_disjoint_tensor_spans_form_independent_dependencies(self) -> None:
        tensor = compiler.TensorInfo(
            name="value",
            shape=(256,),
            dtype="int8",
            kind="activation",
            storage_bytes=256,
            l1_addr=0x1000,
            storage_id="value",
        )
        tasks = [
            replace(
                self.task("matrix_0", writes=("value",)),
                engine="matrix",
                write_spans=(("value", 0, 128),),
            ),
            replace(
                self.task("matrix_1", writes=("value",)),
                engine="matrix",
                write_spans=(("value", 128, 128),),
            ),
            replace(
                self.task("complex_0", reads=("value",)),
                engine="complex",
                read_spans=(("value", 0, 128),),
            ),
            replace(
                self.task("complex_1", reads=("value",)),
                engine="complex",
                read_spans=(("value", 128, 128),),
            ),
        ]

        dependencies = compiler.task_dependencies(tasks, {"value": tensor})
        ordered = compiler.schedule_parallel_admission(tasks, dependencies)

        self.assertEqual(dependencies["matrix_1"], ())
        self.assertEqual(dependencies["complex_0"], ("matrix_0",))
        self.assertEqual(dependencies["complex_1"], ("matrix_1",))
        self.assertEqual(
            [task.name for task in ordered],
            ["matrix_0", "complex_0", "matrix_1", "complex_1"],
        )

    def test_complex_slice_group_is_atomic_in_admission_order(self) -> None:
        producer = replace(self.task("producer"), engine="matrix")
        slice0 = replace(
            self.task("slice0", extra_after=("producer",)),
            engine="complex",
            planning={"complex_slice_group": "wide_norm"},
        )
        slice1 = replace(
            self.task("slice1", extra_after=("slice0",)),
            engine="complex",
            planning={"complex_slice_group": "wide_norm"},
        )
        other_matrix = replace(self.task("other_matrix"), engine="matrix")
        other_complex = replace(
            self.task("other_complex", extra_after=("other_matrix",)),
            engine="complex",
        )
        tasks = [producer, slice0, slice1, other_matrix, other_complex]
        dependencies = {
            task.name: task.extra_after
            for task in tasks
        }

        ordered = compiler.schedule_parallel_admission(tasks, dependencies)

        names = [task.name for task in ordered]
        self.assertEqual(names[:3], ["producer", "slice0", "slice1"])
        self.assertEqual(names[3:], ["other_matrix", "other_complex"])

    def test_ready_prefetch_precedes_blocked_output_store(self) -> None:
        load0 = replace(
            self.task("load0"),
            engine="dma",
            planning={
                "runtime_load_chain": True,
                "prefetch_first_compute_use": 0,
            },
        )
        load1 = replace(
            self.task("load1", extra_after=("load0",)),
            engine="dma",
            planning={
                "runtime_load_chain": True,
                "prefetch_first_compute_use": 1,
            },
        )
        matrix0 = replace(
            self.task("matrix0", extra_after=("load0",)),
            engine="matrix",
        )
        matrix1 = replace(
            self.task("matrix1", extra_after=("load1",)),
            engine="matrix",
        )
        store0 = replace(
            self.task("store0", extra_after=("matrix0",)),
            engine="dma",
        )
        tasks = [load0, load1, matrix0, matrix1, store0]
        dependencies = {
            task.name: task.extra_after
            for task in tasks
        }

        ordered = compiler.schedule_parallel_admission(tasks, dependencies)

        self.assertEqual(
            [task.name for task in ordered],
            ["load0", "matrix0", "load1", "matrix1", "store0"],
        )

    def test_wide_dependency_join_releases_events_during_admission(self) -> None:
        producers = [self.task(f"producer_{index}") for index in range(300)]
        consumer = self.task(
            "consumer",
            extra_after=tuple(task.name for task in producers),
        )

        low_ir, scheduled = compiler.build_low_ir(
            {},
            [*producers, consumer],
            compiler.TargetConfig(),
            tasks_are_inline=True,
        )

        names = [task.name for task in scheduled]
        self.assertEqual(
            sum(name.startswith("__event_join_") for name in names),
            298,
        )
        self.assertLess(names.index("__event_join_0"), names.index("producer_2"))
        consumer_operation = next(
            operation
            for operation in low_ir["operations"]
            if operation["name"] == "consumer"
        )
        self.assertEqual(len(consumer_operation["wait_events"]), 2)


class EndToEndCompilerTests(unittest.TestCase):
    def test_packed_int4_matrix_staging_uses_dma_byte_views(self) -> None:
        source = compiler.TensorInfo(
            "source", (4, 16), "int4", "input",
            storage_bytes=32, l1_addr=0x1000,
            ddr_region="input", ddr_offset=0,
        )
        stage = compiler.TensorInfo(
            "stage", (4, 16), "int4", "internal",
            storage_bytes=32, l1_addr=0x1100,
        )
        tasks = compiler._matrix_row_transfer_tasks(
            "stage_a",
            source,
            stage,
            source_byte_offset=0,
            destination_byte_offset=0,
            rows=4,
            row_elements=16,
            source_row_bytes=8,
            destination_row_bytes=8,
            pack=True,
            high_level_node="projection",
        )
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].opcode, "PACK")
        self.assertEqual(tasks[0].descriptor["common"]["src0"]["dtype"], "int8")
        self.assertEqual(tasks[0].descriptor["common"]["dst"]["dtype"], "int8")

        resident = {
            "stage": l1_memory_scheduler.ResidentAllocation(
                l1_memory_scheduler.LogicalSegment(
                    "stage", 0, 32, "int4", "linear"
                ),
                0x1200,
                0,
                0,
            )
        }
        rewritten, _uses_l1 = (
            l1_memory_scheduler._rewrite_dma_for_working_set(
                tasks[0],
                {"source": source, "stage": stage},
                resident,
                previous=None,
                ordered_serial=False,
            )
        )
        self.assertEqual(
            rewritten.descriptor["common"]["src0"]["dtype"], "int8"
        )
        self.assertEqual(
            rewritten.descriptor["common"]["dst"]["dtype"], "int8"
        )

    def test_default_target_matches_l1_and_array_hardware_defaults(
        self,
    ) -> None:
        target = compiler.TargetConfig()
        self.assertEqual(target.l1_bytes, 1024 * 1024)
        self.assertEqual(target.l1_banks, 16)
        self.assertEqual(target.base_mul_rows, 16)
        self.assertEqual(target.base_mul_cols, 16)
        self.assertEqual(target.task_entries, 8)

    def test_ordinary_gemm_planning_uses_scalar_shared_mac_path(
        self,
    ) -> None:
        configurations = (
            (8, 8, 4),
            (8, 16, 8),
            (16, 8, 8),
            (16, 16, 16),
        )
        for base_rows, base_cols, group_count in configurations:
            with self.subTest(
                base_rows=base_rows,
                base_cols=base_cols,
            ):
                target = compiler.TargetConfig(
                    base_mul_rows=base_rows,
                    base_mul_cols=base_cols,
                )
                document = int16_matmul_model()
                document["inputs"][0]["shape"] = [2, 2]
                result = compiler.compile_model_document(
                    document, target
                )
                runtime_operation = next(
                    operation
                    for operation in result.runtime["operations"]
                    if operation["name"] == "projection"
                )
                planning = runtime_operation["planning"]
                self.assertEqual(
                    planning["element_method"],
                    "scalar_shared_mac",
                )
                self.assertEqual(
                    planning["selection_reason"],
                    "ordinary_gemm_uses_scalar_shared_mac",
                )
                self.assertEqual(
                    planning["base_multiplier_count"],
                    16,
                )

                low_operation = next(
                    operation
                    for operation in result.low_ir["operations"]
                    if operation["name"] == "projection"
                )
                self.assertEqual(low_operation["planning"], planning)
                self.assertEqual(
                    result.low_ir["target"]["arithmetic_group_count"],
                    group_count,
                )

    def test_matrix_complex_chunks_are_admitted_as_a_pipeline(self) -> None:
        rows = 64
        width = 16
        document = {
            "schema_version": 1,
            "model": {"name": "matrix_complex_pipeline"},
            "inputs": [
                {"name": "x", "shape": [rows, width], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [width, width],
                    "dtype": "int8",
                    "data": [1] * (width * width),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["hidden"],
                    "attributes": {
                        "output_dtype": "int8",
                        "output_shift": 4,
                    },
                },
                {
                    "name": "activation",
                    "type": "SiLU",
                    "inputs": ["hidden"],
                    "outputs": ["y"],
                },
            ],
            "outputs": ["y"],
        }

        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        pipeline = [
            operation
            for operation in result.assembled_operations
            if operation.engine in ("matrix", "complex")
        ]

        self.assertEqual(
            [operation.engine for operation in pipeline],
            ["matrix", "complex"] * 4,
        )
        first_matrix, first_complex, second_matrix, second_complex = pipeline[:4]
        self.assertIn(first_matrix.signal_event, first_complex.wait_events)
        self.assertNotIn(second_matrix.signal_event, first_complex.wait_events)
        self.assertIn(second_matrix.signal_event, second_complex.wait_events)
        matrix_runtime = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertEqual(
            [operation["planning"]["pipeline_row_tile"]
             for operation in matrix_runtime],
            [16, 16, 16, 16],
        )
        self.assertEqual(
            {operation["planning"]["pipeline_storage"]
             for operation in matrix_runtime},
            {"l1_resident"},
        )
        schedule = result.runtime["instruction_schedule"]
        self.assertEqual(
            schedule["policy"], "dependency_ready_engine_interleave"
        )
        self.assertEqual(schedule["matrix_complex_dependency_edges"], 4)
        self.assertGreaterEqual(schedule["adjacent_cross_engine_pairs"], 2)

    def test_fp32_sum_uses_static_sliced_reduction_commands(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "fp32_sum_slices"},
            "inputs": [
                {"name": "x", "shape": [1, 600], "dtype": "int32"}
            ],
            "operators": [
                {
                    "name": "sum",
                    "type": "FP32Sum",
                    "inputs": ["x"],
                    "outputs": ["y"],
                    "attributes": {"axis": -1},
                }
            ],
            "outputs": ["y"],
        }

        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        reductions = [
            operation
            for operation in result.assembled_operations
            if operation.engine_opcode == 0x8A
        ]
        self.assertEqual(len(reductions), 3)
        self.assertEqual(
            [(operation.payload >> 14) & 0x7 for operation in reductions],
            [1, 1, 2],
        )
        self.assertEqual(
            [((operation.payload >> 19) & 0xFF) + 1
             for operation in reductions],
            [256, 256, 88],
        )
        self.assertIn(reductions[0].signal_event, reductions[1].wait_events)
        self.assertIn(reductions[1].signal_event, reductions[2].wait_events)
        self.assertEqual(result.tensors["y"].shape, (1, 1))

        document["inputs"][0]["dtype"] = "int16"
        wide_result = compiler.compile_model_document(document, compiler.TargetConfig())
        wide_reductions = [op for op in wide_result.assembled_operations if op.engine_opcode == 0x8A]
        self.assertEqual(wide_result.tensors["y"].dtype, "int32")
        self.assertEqual([((op.payload >> 13) & 1) for op in wide_reductions], [1, 1, 1])
        self.assertEqual([((op.payload >> 14) & 7) for op in wide_reductions], [1, 1, 2])

        document["inputs"][0]["shape"] = [2, 16]
        with self.assertRaisesRegex(
            compiler.ModelCompileError, "FP32Sum supports one row"
        ):
            compiler.compile_model_document(document, compiler.TargetConfig())

    def test_argmax_uses_static_sliced_reduction_commands(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "argmax_slices"},
            "inputs": [
                {"name": "logits", "shape": [1, 600], "dtype": "int8"}
            ],
            "operators": [
                {
                    "name": "token",
                    "type": "ArgMax",
                    "inputs": ["logits"],
                    "outputs": ["token_id"],
                    "attributes": {"axis": -1},
                }
            ],
            "outputs": ["token_id"],
        }

        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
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
        self.assertEqual(
            [((operation.payload >> 19) & 0xFF) + 1
             for operation in reductions],
            [256, 256, 88],
        )
        self.assertIn(reductions[0].signal_event, reductions[1].wait_events)
        self.assertIn(reductions[1].signal_event, reductions[2].wait_events)
        self.assertEqual(result.tensors["token_id"].shape, (1,))
        self.assertEqual(result.tensors["token_id"].dtype, "int32")

        document["inputs"][0]["dtype"] = "int32"
        document["operators"][0]["attributes"]["fp32_input"] = True
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        reductions = [
            operation
            for operation in result.assembled_operations
            if operation.engine_opcode == 0x8D
        ]
        self.assertEqual(len(reductions), 3)
        self.assertTrue(all((operation.payload >> 13) & 1
                            for operation in reductions))

    def test_aligned_int32_matmul_automatically_uses_direct_array(
        self,
    ) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "automatic_direct_matmul"},
            "inputs": [
                {"name": "x", "shape": [16, 64], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [64, 16],
                    "dtype": "int8",
                    "data": [1] * (64 * 16),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {"output_dtype": "int32"},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        matrix_operations = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertEqual(len(matrix_operations), 1)
        self.assertEqual(matrix_operations[0]["opcode"], "DIRECT_GEMM")
        self.assertEqual(
            matrix_operations[0]["planning"]["selection_reason"],
            "aligned_integer_gemm_uses_compact_direct_array",
        )
        self.assertEqual(len(result.runtime["direct_panels"]), 1)
        self.assertIsNone(result.tensors["x"].l1_addr)
        self.assertIsNone(result.tensors["y"].l1_addr)

        finite_l1 = compiler.compile_model_document(
            document,
            compiler.TargetConfig(l1_bytes=0x2000),
        )
        self.assertNotIn("memory_schedule", finite_l1.runtime)
        self.assertTrue(
            all(
                operation["opcode"] == "DIRECT_GEMM"
                for operation in finite_l1.runtime["operations"]
                if operation["engine"] == "matrix"
            )
        )

        scalar = compiler.compile_model_document(
            document,
            compiler.TargetConfig(direct_array_enable=False),
        )
        scalar_matrix_operations = [
            operation
            for operation in scalar.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertTrue(scalar_matrix_operations)
        self.assertTrue(
            all(
                operation["opcode"] != "DIRECT_GEMM"
                and operation["planning"]["element_method"]
                == "scalar_shared_mac"
                for operation in scalar_matrix_operations
            )
        )

    def test_w4a8_direct_matmul_packs_weights_and_splits_large_k(
        self,
    ) -> None:
        m, k, n = 2, 4608, 16
        document = {
            "schema_version": 1,
            "model": {"name": "w4a8_direct_matmul"},
            "inputs": [
                {"name": "x", "shape": [m, k], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [k, n],
                    "dtype": "int4",
                    "data": [((index * 5) & 15) - 8 for index in range(k * n)],
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {"output_dtype": "int32"},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        matrix_operations = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertEqual(
            [operation["planning"]["k"] for operation in matrix_operations],
            [4096, 512],
        )
        self.assertEqual(
            [operation["planning"]["accumulate_c"] for operation in matrix_operations],
            [False, True],
        )
        self.assertTrue(all(
            operation["planning"]["w4a8"]
            and operation["planning"]["dtype"] == "int8"
            and operation["planning"]["weight_dtype"] == "int4"
            and operation["planning"]["logical_macs_per_cycle"] == 32
            for operation in matrix_operations
        ))
        assembled = [
            operation
            for operation in result.assembled_operations
            if operation.engine == "matrix"
        ]
        self.assertTrue(all((operation.payload >> 3) & 1 for operation in assembled))
        packed_weight = result.tensors["__direct_projection_b"]
        self.assertEqual(packed_weight.dtype, "int4")
        self.assertEqual(packed_weight.layout, "direct_panel_b_w4a8")
        self.assertEqual(packed_weight.storage_bytes, k * n // 2)
        panel = result.runtime["direct_panels"][0]
        self.assertEqual(panel["weight_dtype"], "int4")
        self.assertTrue(panel["b_int4"])
        self.assertEqual(panel["packed_a_bytes"], m * k)

    def test_decode_m1_and_tail_columns_use_padded_direct_array(
        self,
    ) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "decode_m1_direct_matmul"},
            "inputs": [
                {"name": "x", "shape": [1, 19], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [19, 17],
                    "dtype": "int8",
                    "data": [1] * (19 * 17),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {"output_dtype": "int32"},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        matrix_operations = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertEqual(len(matrix_operations), 2)
        self.assertTrue(
            all(
                operation["opcode"] == "DIRECT_GEMM"
                for operation in matrix_operations
            )
        )
        self.assertTrue(
            all(
                operation["planning"]["selection_reason"]
                == "decode_m1_uses_compact_direct_array"
                for operation in matrix_operations
            )
        )
        self.assertEqual(
            [
                operation["planning"]["logical_n"]
                for operation in matrix_operations
            ],
            [16, 1],
        )
        panel = result.runtime["direct_panels"][0]
        self.assertEqual(panel["m"], 1)
        self.assertEqual(panel["n"], 17)
        self.assertEqual(panel["packed_a_bytes"], 40)
        self.assertTrue(panel["compact_a"])
        self.assertEqual(panel["packed_c_bytes"], 2048)

    def test_decode_m1_int4_uses_device_only_compact_panels(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "decode_m1_int4_compact_a"},
            "inputs": [
                {"name": "x", "shape": [1, 32], "dtype": "int4"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [32, 17],
                    "dtype": "int4",
                    "data": [1] * (32 * 17),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {"output_dtype": "int32"},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        matrix_operations = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertEqual(len(matrix_operations), 2)
        self.assertTrue(all(
            operation["planning"]["selection_reason"]
            == "decode_m1_int4_uses_compact_a"
            for operation in matrix_operations
        ))
        self.assertTrue(all(
            operation["planning"]["compact_a"]
            and operation["planning"]["compact_c"]
            and operation["planning"]["logical_macs_per_cycle"] == 64
            for operation in matrix_operations
        ))
        self.assertEqual(result.runtime["direct_panels"], [])
        compact = result.tensors["__direct_projection_a"]
        self.assertEqual(compact.layout, "direct_compact_a")
        self.assertEqual(compact.storage_bytes, 16)
        self.assertEqual(compact.ddr_region, result.tensors["x"].ddr_region)
        self.assertEqual(compact.ddr_offset, result.tensors["x"].ddr_offset)
        compact_c = result.tensors["__direct_projection_c"]
        self.assertEqual(compact_c.layout, "direct_compact_c")
        self.assertEqual(compact_c.storage_bytes, 128)
        self.assertIsNone(compact_c.ddr_region)
        self.assertIsNone(compact_c.ddr_offset)
        self.assertIsNotNone(result.tensors["y"].l1_addr)
        linearize = [
            operation
            for operation in result.runtime["operations"]
            if operation["name"] == "__direct_linearize_projection_c"
        ]
        self.assertEqual(len(linearize), 1)
        self.assertEqual(
            linearize[0]["planning"]["layout_conversion"],
            "direct_compact_c_to_linear",
        )

    def test_direct_only_io_does_not_limit_qwen_column_reuse(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "qwen_wide_direct_matmul"},
            "inputs": [
                {"name": "x", "shape": [32, 3072], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [3072, 256],
                    "dtype": "int8",
                    "data": [1] * (3072 * 256),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {"output_dtype": "int32"},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        self.assertEqual(len(result.runtime["direct_panels"]), 1)
        self.assertTrue(
            all(
                operation["opcode"] == "DIRECT_GEMM"
                for operation in result.runtime["operations"]
                if operation["engine"] == "matrix"
            )
        )
        self.assertIsNone(result.tensors["x"].l1_addr)
        self.assertIsNone(result.tensors["y"].l1_addr)

    def test_int16_mn_tails_use_compact_direct_array(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "int16_tail_direct_matmul"},
            "inputs": [
                {"name": "x", "shape": [17, 3], "dtype": "int16"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [3, 19],
                    "dtype": "int16",
                    "data": [1] * (3 * 19),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {"output_dtype": "int32"},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        matrix_operations = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertEqual(len(matrix_operations), 4)
        self.assertTrue(
            all(
                operation["opcode"] == "DIRECT_GEMM"
                for operation in matrix_operations
            )
        )
        self.assertEqual(
            [
                (
                    operation["planning"]["logical_m"],
                    operation["planning"]["logical_n"],
                )
                for operation in matrix_operations
            ],
            [(16, 16), (1, 16), (16, 3), (1, 3)],
        )
        panel = result.runtime["direct_panels"][0]
        self.assertEqual(panel["packed_a_bytes"], 152)
        self.assertTrue(panel["compact_a"])
        self.assertEqual(panel["packed_c_bytes"], 4096)

    def test_large_matrix_working_group_spans_task_table_waves(
        self,
    ) -> None:
        expected_shapes = {
            (8, 8): (4, 4, 16, 8, 2),
            (8, 16): (4, 4, 16, 8, 2),
            (16, 16): (4, 4, 16, 8, 2),
        }
        observed_task_counts: set[int] = set()
        for array_shape, expected in expected_shapes.items():
            with self.subTest(array_shape=array_shape):
                result = compiler.compile_model_document(
                    blocked_matmul_model(),
                    compiler.TargetConfig(
                        base_mul_rows=array_shape[0],
                        base_mul_cols=array_shape[1],
                    ),
                )
                products = [
                    task
                    for task in result.tasks
                    if task.name.startswith("projection_product_")
                ]
                self.assertEqual(len(products), 16)
                planning = products[0].planning
                self.assertEqual(
                    (
                        planning["group_rows"],
                        planning["group_columns"],
                        planning["staged_output_block_count"],
                        planning["task_table_entries"],
                        planning["task_table_issue_waves"],
                    ),
                    expected,
                )
                for row in range(4):
                    for column in range(4):
                        self.assertEqual(
                            sum(
                                f"_r{row}_w{column}_" in task.name
                                for task in products
                            ),
                            1,
                        )
                observed_task_counts.add(len(result.tasks))
        self.assertEqual(len(observed_task_counts), 1)

    def test_array_shapes_run_same_blocked_matmul_in_cmodel(
        self,
    ) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [
                make,
                "-C",
                str(cmodel),
                "build/libnpu_cmodel.a",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        expected_group_shapes = {
            (8, 8): (4, 4),
            (8, 16): (4, 4),
            (16, 16): (4, 4),
        }
        observed_task_counts: set[int] = set()
        observed_group_shapes: set[tuple[int, int]] = set()
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            for array_shape, expected_group_shape in (
                expected_group_shapes.items()
            ):
                with self.subTest(array_shape=array_shape):
                    result = compiler.compile_model_document(
                        cmodel_blocked_matmul_model(),
                        compiler.TargetConfig(
                            base_mul_rows=array_shape[0],
                            base_mul_cols=array_shape[1],
                        ),
                    )
                    products = [
                        task
                        for task in result.tasks
                        if task.name.startswith(
                            "projection_product_"
                        )
                    ]
                    self.assertEqual(len(products), 16)
                    group_shape = (
                        products[0].planning["group_rows"],
                        products[0].planning["group_columns"],
                    )
                    self.assertEqual(
                        group_shape,
                        expected_group_shape,
                    )
                    observed_group_shapes.add(group_shape)
                    observed_task_counts.add(len(result.tasks))

                    shape_directory = base / (
                        f"{array_shape[0]}x{array_shape[1]}"
                    )
                    shape_directory.mkdir()
                    (shape_directory / "array_model.h").write_bytes(
                        model_artifacts.build_model_c_header(
                            "array", result
                        )
                    )
                    (shape_directory / "array_model.c").write_bytes(
                        model_artifacts.build_model_c_source(
                            "array", result
                        )
                    )
                    runner = (
                        shape_directory
                        / "array_target_cmodel_runner"
                    )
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
                            f"-DEXPECT_BASE_ROWS={array_shape[0]}u",
                            f"-DEXPECT_BASE_COLS={array_shape[1]}u",
                            "-I",
                            str(cmodel / "include"),
                            "-I",
                            str(shape_directory),
                            str(
                                ROOT
                                / "tests"
                                / "array_target_cmodel_runner.c"
                            ),
                            str(shape_directory / "array_model.c"),
                            str(cmodel_library),
                            "-lm",
                            "-o",
                            str(runner),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    subprocess.run(
                        [str(runner)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
        self.assertEqual(len(observed_group_shapes), 1)
        self.assertEqual(len(observed_task_counts), 1)

    def test_target_base_array_size_validation(self) -> None:
        for fields, message in (
            ({"base_mul_rows": 0}, "base_mul_rows"),
            ({"base_mul_cols": 6}, "base_mul_cols"),
            (
                {"base_mul_rows": 4, "base_mul_cols": 4},
                "arithmetic_group_count",
            ),
            (
                {"base_mul_rows": 12, "base_mul_cols": 12},
                "arithmetic_group_count",
            ),
            (
                {"base_mul_rows": 16, "base_mul_cols": 32},
                "arithmetic_group_count",
            ),
        ):
            with self.subTest(fields=fields):
                with self.assertRaisesRegex(
                    compiler.ModelCompileError, message
                ):
                    compiler.compile_model_document(
                        int16_matmul_model(),
                        compiler.TargetConfig(**fields),
                    )

    def test_target_l1_bank_validation(self) -> None:
        for fields, message in (
            ({"l1_banks": 0}, "l1_banks"),
            ({"l1_banks": 3}, "l1_banks"),
            (
                {"l1_bytes": 0x1018, "l1_banks": 2},
                "l1_banks",
            ),
            ({"l1_bytes": (1024 * 1024) + 8}, "l1_bytes"),
        ):
            with self.subTest(fields=fields):
                with self.assertRaisesRegex(
                    compiler.ModelCompileError, message
                ):
                    compiler.compile_model_document(
                        int16_matmul_model(),
                        compiler.TargetConfig(**fields),
                    )

    def test_matrix_b_tile_size_must_match_hardware(self) -> None:
        for fields, message in (
            ({"kt": 8}, "target.kt"),
            ({"nt": 16}, "target.nt"),
        ):
            with self.subTest(fields=fields):
                with self.assertRaisesRegex(
                    compiler.ModelCompileError, message
                ):
                    compiler.compile_model_document(
                        int16_matmul_model(),
                        compiler.TargetConfig(**fields),
                    )

    def test_task_table_size_must_match_runtime_limit(self) -> None:
        with self.assertRaisesRegex(
            compiler.ModelCompileError, "target.task_entries"
        ):
            compiler.compile_model_document(
                int16_matmul_model(),
                compiler.TargetConfig(task_entries=33),
            )

    def test_matrix_group_choice_follows_operand_reuse(self) -> None:
        target = compiler.TargetConfig()
        operator = compiler.OperatorInfo(
            name="projection",
            op_type="MatMul",
            inputs=(),
            outputs=(),
            attributes={},
            source_index=0,
        )

        def choose(m: int, n: int) -> tuple[tuple[int, int], str]:
            plan = compiler.matrix_outer_product.build_matrix_schedule(
                m,
                n,
                64,
                block_m=64,
                block_n=64,
                block_k=64,
                mt=8,
                nt=8,
                kt=16,
            )
            allocator = compiler.AddressAllocator(
                0,
                256 * 1024,
                "matrix grouping test",
            )
            shape = compiler._choose_matrix_group_shape(
                operator,
                plan,
                "int8",
                "int8",
                "int8",
                target,
                allocator,
            )
            policy = compiler._matrix_group_policy(
                plan,
                "int8",
                "int8",
                target,
                row_slots=shape[0],
                column_slots=shape[1],
            )
            return shape, policy

        self.assertEqual(
            choose(512, 64),
            ((8, 1), "weight_stationary_blocks"),
        )
        self.assertEqual(
            choose(64, 512),
            ((1, 8), "input_stationary_blocks"),
        )
        self.assertEqual(
            choose(256, 256),
            ((4, 4), "balanced_block_reuse"),
        )

    def test_int16_cli_frontend_and_artifact_encoding(self) -> None:
        arguments = model_artifacts.parse_args(
            [
                "model.onnx",
                "--output-dir",
                "out",
                "--model-dtype",
                "int16",
                "--fraction-bits",
                "8",
            ]
        )
        options = options_from_namespace(arguments)
        self.assertEqual(options.dtype, "int16")
        self.assertEqual(options.fraction_bits, 8)
        self.assertEqual(options.scale, 1.0 / 256.0)
        int4_arguments = model_artifacts.parse_args(
            [
                "model.onnx",
                "--output-dir",
                "out",
                "--model-dtype",
                "int4",
                "--fraction-bits",
                "2",
            ]
        )
        self.assertEqual(options_from_namespace(int4_arguments).dtype, "int4")

        result = compiler.compile_model_document(
            int16_matmul_model(), compiler.TargetConfig()
        )
        self.assertEqual(
            compiler.pack_integer_values(
                [-32768, -1, 0, 32767], "int16"
            ),
            b"\x00\x80\xff\xff\x00\x00\xff\x7f",
        )
        self.assertEqual(result.tensors["x"].storage_bytes, 4)
        self.assertEqual(result.tensors["y"].storage_bytes, 2)
        weight = result.tensors["weight"]
        weight_offset = (
            weight.ddr_offset -
            result.runtime["constant_region_offset"]
        )
        self.assertEqual(
            result.constant_image[weight_offset : weight_offset + 2],
            b"\x00\x80",
        )
        self.assertEqual(
            result.constant_image[weight_offset + 16 : weight_offset + 18],
            b"\x34\x12",
        )
        projection = next(
            item
            for item in result.assembled_operations
            if item.name == "projection"
        )
        _low, high = struct.unpack("<QQ", projection.command)
        self.assertEqual((high >> 16) & 0x3, 3)
        self.assertEqual((projection.payload >> 5) & 0x3, 3)
        self.assertEqual(projection.payload & 0x1F, 0)
        package = model_artifacts.build_model_c_source(
            "int16_matmul", result
        ).decode("ascii")
        self.assertIn("4u, 3u", package)
        self.assertIn(
            "NPU_MODEL_ALIGN(16) NPU_MODEL_DMA_COMMAND "
            "const int16_matmul_model_cmd128_t "
            "int16_matmul_model_commands",
            package,
        )

    def test_high_level_add_reaches_cmd128(self) -> None:
        result = compiler.compile_model_document(
            add_model(), compiler.TargetConfig()
        )
        self.assertEqual(
            len(result.command_image),
            len(result.assembled_operations) * 16,
        )
        names = [item.name for item in result.assembled_operations]
        self.assertEqual(names[0], "__load_input_x")
        self.assertTrue(
            any(name.startswith("__load_constant_") for name in names)
        )
        self.assertEqual(names[-1], "__store_output_y")
        self.assertIn("sum", names)
        self.assertEqual(result.runtime["command_bits"], 128)
        self.assertEqual(result.runtime["inputs"][0]["name"], "x")
        self.assertEqual(result.runtime["outputs"][0]["name"], "y")

    def test_wide_vector_operation_is_split_by_row_and_feature(self) -> None:
        result = compiler.compile_model_document(
            add_model(columns=48), compiler.TargetConfig()
        )
        chunks = [
            item
            for item in result.assembled_operations
            if item.name.startswith("sum__rows_")
        ]
        self.assertEqual(
            [item.name for item in chunks],
            [
                "sum__rows_0_1__features_0_32",
                "sum__rows_0_1__features_32_16",
                "sum__rows_1_1__features_0_32",
                "sum__rows_1_1__features_32_16",
            ],
        )
        self.assertEqual(
            [((item.payload >> 11) & 0x1F) + 1 for item in chunks],
            [1, 1, 1, 1],
        )
        self.assertEqual(
            [((item.payload >> 6) & 0x1F) + 1 for item in chunks],
            [32, 16, 32, 16],
        )
        x_base = result.tensors["x"].l1_addr
        self.assertIsNotNone(x_base)
        self.assertEqual(
            [((item.payload >> 64) & 0xFFFF) << 4 for item in chunks],
            [
                x_base,
                x_base + 32,
                x_base + 48,
                x_base + 80,
            ],
        )
        for predecessor, current in zip(chunks, chunks[1:]):
            self.assertIn(predecessor.signal_event, current.wait_events)
        self.assertFalse(
            any(
                item.name.startswith("__event_join_")
                for item in result.assembled_operations
            )
        )

    def test_matrix_m_axis_over_64_uses_grouped_stages(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "matrix_rows"},
            "inputs": [
                {"name": "x", "shape": [65, 16], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [16, 8],
                    "dtype": "int8",
                    "data": [1] * (16 * 8),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        chunks = [
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("projection_product_")
        ]
        self.assertEqual(len(chunks), 2)
        self.assertEqual(
            [((item.payload >> 20) & 0x3F) + 1 for item in chunks],
            [64, 1],
        )
        self.assertEqual(
            [((item.payload >> 14) & 0x3F) + 1 for item in chunks],
            [8, 8],
        )
        self.assertEqual(
            [((item.payload >> 8) & 0x3F) + 1 for item in chunks],
            [16, 16],
        )
        runtime_products = [
            operation
            for operation in result.runtime["operations"]
            if operation["name"].startswith("projection_product_")
        ]
        self.assertEqual(
            runtime_products[0]["planning"]["element_method"],
            "scalar_shared_mac",
        )
        self.assertEqual(
            runtime_products[0]["planning"]["selection_reason"],
            "ordinary_gemm_uses_scalar_shared_mac",
        )
        self.assertEqual(
            runtime_products[1]["planning"]["element_method"],
            "scalar_shared_mac",
        )
        self.assertEqual(
            runtime_products[1]["planning"]["selection_reason"],
            "decode_m1_uses_shared_mac",
        )
        task_by_name = {task.name: task for task in result.tasks}
        products = [task_by_name[item.name] for item in chunks]
        self.assertEqual(
            [((item.payload >> 66) & 0x3FFF) << 6 for item in chunks],
            [
                task.descriptor["common"]["src0"]["addr"]
                for task in products
            ],
        )
        self.assertEqual(
            [((item.payload >> 38) & 0x3FFF) << 6 for item in chunks],
            [
                task.descriptor["common"]["dst"]["addr"]
                for task in products
            ],
        )
        self.assertEqual(
            len(
                {
                    (item.payload >> 52) & 0x3FFF
                    for item in chunks
                }
            ),
            1,
        )
        first_a = task_by_name["projection_stage_a_g0_r0_k0"]
        second_a = task_by_name["projection_stage_a_g0_r1_k0"]
        self.assertEqual(
            first_a.descriptor["common"]["src0"]["base_select"],
            "input",
        )
        self.assertEqual(
            second_a.descriptor["common"]["src0"]["addr"],
            first_a.descriptor["common"]["src0"]["addr"] + 64 * 16,
        )
        first_store = task_by_name["projection_store_c_g0_r0_w0"]
        second_store = task_by_name["projection_store_c_g0_r1_w0"]
        self.assertEqual(
            first_store.descriptor["common"]["dst"]["base_select"],
            "output",
        )
        self.assertEqual(
            second_store.descriptor["common"]["dst"]["addr"],
            first_store.descriptor["common"]["dst"]["addr"] + 64 * 8,
        )

    def test_matrix_n_axis_over_64_uses_staged_output_blocks(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "wide_matrix"},
            "inputs": [{"name": "x", "shape": [1, 8], "dtype": "int8"}],
            "constants": [
                {
                    "name": "weight",
                    "shape": [8, 65],
                    "dtype": "int8",
                    "data": [1] * (8 * 65),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        products = [
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("projection_product_")
        ]
        self.assertEqual(len(products), 2)
        self.assertEqual(
            [((item.payload >> 14) & 0x3F) + 1 for item in products],
            [64, 1],
        )
        self.assertEqual(
            [((item.payload >> 8) & 0x3F) + 1 for item in products],
            [8, 8],
        )
        self.assertTrue(
            all(
                item.engine_opcode
                == npu_assembler.OPCODES["matrix"]["GEMM"]
                for item in products
            )
        )
        stores = [
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("projection_store_c_")
        ]
        self.assertEqual(len(stores), 2)

    def test_matrix_k_axis_over_64_uses_zero_and_accum(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "deep_matrix"},
            "inputs": [
                {"name": "x", "shape": [2, 65], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [65, 16],
                    "dtype": "int8",
                    "data": [1] * (65 * 16),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        products = [
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("projection_product_")
        ]
        self.assertEqual(len(products), 2)
        self.assertEqual(
            [item.engine_opcode for item in products],
            [
                npu_assembler.OPCODES["matrix"]["GEMM_ACCUM_HOLD"],
                npu_assembler.OPCODES["matrix"]["GEMM_ACCUM"],
            ],
        )
        self.assertEqual(
            [((item.payload >> 8) & 0x3F) + 1 for item in products],
            [64, 1],
        )
        self.assertEqual(
            len(
                [
                    operation
                    for operation in result.assembled_operations
                    if operation.engine_opcode
                    == npu_assembler.OPCODES["matrix"]["GEMM_ZERO"]
                ]
            ),
            1,
        )
        self.assertEqual(
            len(
                [
                    operation
                    for operation in result.assembled_operations
                    if operation.engine_opcode
                    == npu_assembler.OPCODES["matrix"][
                        "GEMM_ZERO_LOCAL"
                    ]
                ]
            ),
            1,
        )
        accumulator_refs = {
            (item.payload >> 38) & 0x3FFF for item in products
        }
        self.assertEqual(len(accumulator_refs), 1)
        self.assertTrue(
            any(
                operation.name.startswith("projection_rescale_")
                for operation in result.assembled_operations
            )
        )

    def test_matrix_k_blocks_cover_int8_and_int16(self) -> None:
        for dtype in ("int8", "int16"):
            with self.subTest(dtype=dtype):
                document = {
                    "schema_version": 1,
                    "model": {"name": f"deep_matrix_{dtype}"},
                    "inputs": [
                        {
                            "name": "x",
                            "shape": [2, 65],
                            "dtype": dtype,
                        }
                    ],
                    "constants": [
                        {
                            "name": "weight",
                            "shape": [65, 16],
                            "dtype": dtype,
                            "data": [1] * (65 * 16),
                        }
                    ],
                    "operators": [
                        {
                            "name": "projection",
                            "type": "MatMul",
                            "inputs": ["x", "weight"],
                            "outputs": ["y"],
                        }
                    ],
                    "outputs": ["y"],
                }
                result = compiler.compile_model_document(
                    document, compiler.TargetConfig()
                )
                products = [
                    operation
                    for operation in result.assembled_operations
                    if operation.name.startswith("projection_product_")
                ]
                self.assertEqual(len(products), 2)
                self.assertEqual(
                    [operation.engine_opcode for operation in products],
                    [
                        npu_assembler.OPCODES["matrix"][
                            "GEMM_ACCUM_HOLD"
                        ],
                        npu_assembler.OPCODES["matrix"]["GEMM_ACCUM"],
                    ],
                )
                self.assertEqual(
                    sum(
                        operation.engine_opcode
                        == npu_assembler.OPCODES["matrix"][
                            "GEMM_ZERO_LOCAL"
                        ]
                        for operation in result.assembled_operations
                    ),
                    1,
                )
                runtime_products = [
                    operation
                    for operation in result.runtime["operations"]
                    if operation["name"].startswith(
                        "projection_product_"
                    )
                ]
                self.assertEqual(len(runtime_products), 2)
                for operation in runtime_products:
                    planning = operation["planning"]
                    self.assertEqual(
                        planning["element_method"],
                        "scalar_shared_mac",
                    )
                    self.assertEqual(
                        planning["source_dtype"], dtype
                    )
                    self.assertEqual(
                        planning["weight_dtype"], dtype
                    )
                    self.assertEqual(
                        planning["selection_reason"],
                        "ordinary_gemm_uses_scalar_shared_mac",
                    )

    def test_local_psum_accepts_odd_n_for_all_matrix_dtypes(
        self,
    ) -> None:
        for dtype in ("int8", "int16"):
            with self.subTest(dtype=dtype):
                document = {
                    "schema_version": 1,
                    "model": {"name": f"odd_n_{dtype}"},
                    "inputs": [
                        {
                            "name": "x",
                            "shape": [2, 65],
                            "dtype": dtype,
                        }
                    ],
                    "constants": [
                        {
                            "name": "weight",
                            "shape": [65, 5],
                            "dtype": dtype,
                            "data": [1] * (65 * 5),
                        }
                    ],
                    "operators": [
                        {
                            "name": "projection",
                            "type": "MatMul",
                            "inputs": ["x", "weight"],
                            "outputs": ["y"],
                        }
                    ],
                    "outputs": ["y"],
                }
                result = compiler.compile_model_document(
                    document, compiler.TargetConfig()
                )
                matrix_tasks = [
                    task for task in result.tasks
                    if task.engine == "matrix"
                ]
                products = [
                    task for task in matrix_tasks
                    if task.name.startswith("projection_product_")
                ]
                self.assertEqual(
                    [task.opcode for task in products],
                    ["GEMM_ACCUM_HOLD", "GEMM_ACCUM"],
                )
                local_zero = [
                    task for task in matrix_tasks
                    if task.opcode == "GEMM_ZERO_LOCAL"
                ]
                self.assertEqual(len(local_zero), 1)
                self.assertEqual(
                    local_zero[0].descriptor["matrix"]["n"], 5
                )
                self.assertEqual(
                    {
                        task.descriptor["common"]["dst"]["addr"]
                        for task in local_zero + products
                    },
                    {
                        local_zero[0].descriptor["common"]["dst"]["addr"]
                    },
                )

    def test_matrix_k_blocks_reject_unavailable_large_output_shift(
        self,
    ) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "deep_matrix_shift"},
            "inputs": [
                {"name": "x", "shape": [2, 65], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [65, 16],
                    "dtype": "int8",
                    "data": [1] * (65 * 16),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {"output_shift": 9},
                }
            ],
            "outputs": ["y"],
        }
        with self.assertRaisesRegex(
            compiler.ModelCompileError,
            "supports output_shift in 0..8",
        ):
            compiler.compile_model_document(
                document, compiler.TargetConfig()
            )

    def test_matrix_k_blocks_can_store_int32_without_rescale(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "deep_matrix_int32"},
            "inputs": [
                {"name": "x", "shape": [2, 65], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [65, 16],
                    "dtype": "int8",
                    "data": [1] * (65 * 16),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {"output_dtype": "int32"},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        self.assertEqual(result.tensors["y"].dtype, "int32")
        self.assertFalse(
            any(
                operation.name.startswith("projection_rescale_")
                for operation in result.assembled_operations
            )
        )
        matrix_operations = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertEqual(len(matrix_operations), 1)
        self.assertEqual(matrix_operations[0]["opcode"], "DIRECT_GEMM")
        self.assertEqual(
            matrix_operations[0]["planning"]["logical_m"], 2
        )

    def test_explicit_matrix_blocks_enable_grouped_products(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "explicit_blocks"},
            "inputs": [
                {"name": "x", "shape": [16, 32], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "weight",
                    "shape": [32, 16],
                    "dtype": "int8",
                    "data": [1] * (32 * 16),
                }
            ],
            "operators": [
                {
                    "name": "projection",
                    "type": "MatMul",
                    "inputs": ["x", "weight"],
                    "outputs": ["y"],
                    "attributes": {
                        "block_m": 8,
                        "block_n": 8,
                        "block_k": 16,
                        "block_group_rows": 2,
                        "block_group_columns": 2,
                    },
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        products = [
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("projection_product_")
        ]
        self.assertEqual(len(products), 8)
        self.assertTrue(
            all(
                operation.engine_opcode
                == npu_assembler.OPCODES["matrix"]["GEMM_ACCUM"]
                for operation in products
            )
        )
        a_loads = [
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("projection_stage_a_")
        ]
        b_loads = [
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("projection_stage_b_")
        ]
        self.assertEqual(len(a_loads), 4)
        self.assertEqual(len(b_loads), 4)
        self.assertTrue(
            any(
                operation.name.startswith("__event_join_")
                for operation in result.assembled_operations
            )
        )
        product_runtime = [
            operation
            for operation in result.runtime["operations"]
            if operation["name"].startswith("projection_product_")
        ]
        self.assertEqual(len(product_runtime), 8)
        self.assertTrue(
            all(
                operation["planning"]["block_method"]
                == "block_outer_product"
                and operation["planning"]["group_policy"]
                == "balanced_block_reuse"
                and operation["planning"]["group_rows"] == 2
                and operation["planning"]["group_columns"] == 2
                and operation["planning"]["element_method"]
                == "scalar_shared_mac"
                and operation["planning"]["selection_reason"]
                == "ordinary_gemm_uses_scalar_shared_mac"
                for operation in product_runtime
            )
        )

    def test_complex_rows_and_elementwise_features_are_split(self) -> None:
        softmax_document = {
            "schema_version": 1,
            "model": {"name": "softmax_rows"},
            "inputs": [
                {"name": "x", "shape": [70, 16], "dtype": "int8"}
            ],
            "constants": [],
            "operators": [
                {
                    "name": "softmax",
                    "type": "Softmax",
                    "inputs": ["x"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        softmax_result = compiler.compile_model_document(
            softmax_document, compiler.TargetConfig()
        )
        softmax_chunks = [
            operation
            for operation in softmax_result.assembled_operations
            if operation.name.startswith("softmax__rows_")
        ]
        self.assertEqual(len(softmax_chunks), 3)
        self.assertEqual(
            [((item.payload >> 27) & 0x1F) + 1 for item in softmax_chunks],
            [32, 32, 6],
        )
        source_base = softmax_result.tensors["x"].l1_addr
        self.assertEqual(
            [((item.payload >> 64) & 0xFFFF) << 4 for item in softmax_chunks],
            [source_base, source_base + 32 * 16, source_base + 64 * 16],
        )

        activation_document = {
            "schema_version": 1,
            "model": {"name": "wide_activation"},
            "inputs": [
                {"name": "x", "shape": [1, 300], "dtype": "int8"}
            ],
            "constants": [],
            "operators": [
                {
                    "name": "gelu",
                    "type": "GELU",
                    "inputs": ["x"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        activation_result = compiler.compile_model_document(
            activation_document, compiler.TargetConfig()
        )
        activation_chunks = [
            operation
            for operation in activation_result.assembled_operations
            if operation.name.startswith("gelu__rows_")
        ]
        self.assertEqual(
            [((item.payload >> 19) & 0xFF) + 1 for item in activation_chunks],
            [256, 44],
        )

    def test_fp32_mac_split_offsets_all_three_streams(self) -> None:
        shape = (2, 300)
        storage_bytes = shape[0] * shape[1] * 4
        bases = {
            "matrix_accum": 0x1000,
            "weight_scale": 0x3000,
            "fp32_accum": 0x5000,
        }
        tensors = {
            name: compiler.TensorInfo(
                name=name,
                shape=shape,
                dtype="int32",
                kind="internal",
                storage_bytes=storage_bytes,
                l1_addr=base,
            )
            for name, base in bases.items()
        }

        def reference(name: str) -> dict:
            return {
                "addr": bases[name],
                "space": "l1",
                "dtype": "int32",
                "region_bytes": storage_bytes,
            }

        task = compiler.VirtualTask(
            name="dequant_accumulate",
            engine="complex",
            opcode="FP32_MAC",
            reads=("matrix_accum", "weight_scale", "fp32_accum"),
            writes=("fp32_accum",),
            descriptor={
                "common": {
                    "src0": reference("matrix_accum"),
                    "src1": reference("weight_scale"),
                    "dst": reference("fp32_accum"),
                },
                "complex": {
                    "rows": shape[0],
                    "length": shape[1],
                    "valid_length": shape[1],
                    "src0_i32": True,
                },
            },
        )
        chunks = compiler.expand_inline_complex_task(task, tensors)
        self.assertEqual(len(chunks), 4)
        offsets = [0, 256 * 4, 300 * 4, (300 + 256) * 4]
        stream_tensors = {
            "src0": "matrix_accum",
            "src1": "weight_scale",
            "dst": "fp32_accum",
        }
        for stream in ("src0", "src1", "dst"):
            self.assertEqual(
                [
                    chunk.descriptor["common"][stream]["addr"]
                    for chunk in chunks
                ],
                [bases[stream_tensors[stream]] + offset for offset in offsets],
            )
        self.assertEqual(
            [chunk.descriptor["complex"]["length"] for chunk in chunks],
            [256, 44, 256, 44],
        )
        self.assertTrue(
            all(chunk.descriptor["complex"]["src0_i32"] for chunk in chunks)
        )

    def test_softmax_feature_length_over_256_is_rejected(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "wide_softmax"},
            "inputs": [
                {"name": "x", "shape": [1, 257], "dtype": "int8"}
            ],
            "constants": [],
            "operators": [
                {
                    "name": "softmax",
                    "type": "Softmax",
                    "inputs": ["x"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        with self.assertRaisesRegex(
            compiler.ModelCompileError,
            "requires compile-time quantization parameters",
        ):
            compiler.compile_model_document(
                document, compiler.TargetConfig()
            )

    def test_wide_quantized_softmax_uses_static_three_phase_slices(self) -> None:
        width = 600
        document = {
            "schema_version": 1,
            "model": {"name": "wide_quantized_softmax"},
            "inputs": [
                {"name": "x", "shape": [1, width], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "qparams",
                    "shape": [16],
                    "dtype": "int32",
                    "data": [
                        0x314D5351,
                        0x3F800000,
                        0x3C000000,
                        0,
                        0,
                    ] + [0] * 11,
                }
            ],
            "operators": [
                {
                    "name": "softmax",
                    "type": "Softmax",
                    "inputs": ["x"],
                    "outputs": ["y"],
                    "attributes": {"quant_params": "qparams"},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        slices = [
            operation
            for operation in result.assembled_operations
            if operation.engine_opcode == 0x81
        ]
        self.assertEqual(len(slices), 9)
        self.assertEqual(
            [(operation.payload >> 1) & 0x7 for operation in slices],
            [1, 1, 2, 3, 3, 4, 5, 5, 6],
        )
        self.assertEqual(
            [((operation.payload >> 19) & 0xFF) + 1 for operation in slices],
            [256, 256, 88] * 3,
        )
        for previous, current in zip(slices, slices[1:]):
            self.assertIn(previous.signal_event, current.wait_events)
        self.assertEqual(
            [
                operation.planning["complex_slice_phase"]
                for operation in result.tasks
                if operation.opcode == "SOFTMAX"
            ],
            ["reduce0"] * 3 + ["reduce1"] * 3 + ["output"] * 3,
        )

    def test_wide_quantized_rmsnorm_uses_static_two_phase_slices(self) -> None:
        width = 1024
        document = {
            "schema_version": 1,
            "model": {"name": "wide_quantized_rmsnorm"},
            "inputs": [
                {"name": "x", "shape": [1, width], "dtype": "int16"}
            ],
            "constants": [
                {
                    "name": "gamma",
                    "shape": [width],
                    "dtype": "int16",
                    "data": [1] * width,
                },
                {
                    "name": "qparams",
                    "shape": [16],
                    "dtype": "int32",
                    "data": [
                        0x314D4E51,
                        0x3F800000,
                        0x3F800000,
                        0,
                        0x3E800000,
                        0x358637BD,
                    ] + [0] * 10,
                },
            ],
            "operators": [
                {
                    "name": "norm",
                    "type": "RMSNorm",
                    "inputs": ["x", "gamma"],
                    "outputs": ["y"],
                    "attributes": {
                        "epsilon": 1.0e-6,
                        "quant_params": "qparams",
                    },
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        slices = [
            operation
            for operation in result.assembled_operations
            if operation.engine_opcode == 0x82
        ]
        self.assertEqual(len(slices), 8)
        self.assertEqual(
            [(operation.payload >> 1) & 0x7 for operation in slices],
            [1, 1, 1, 2, 5, 5, 5, 6],
        )
        self.assertEqual(
            [((operation.payload >> 19) & 0xFF) + 1 for operation in slices],
            [256] * 8,
        )
        source_base = result.tensors["x"].l1_addr
        gamma_base = result.tensors["gamma"].l1_addr
        self.assertEqual(
            [((operation.payload >> 64) & 0xFFFF) << 4 for operation in slices],
            [source_base + offset for offset in (0, 512, 1024, 1536)] * 2,
        )
        self.assertEqual(
            [((operation.payload >> 48) & 0xFFFF) << 4 for operation in slices],
            [gamma_base + offset for offset in (0, 512, 1024, 1536)] * 2,
        )

    def test_rope_high_level_operator_splits_rows_and_offsets_coefficients(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "rope_rows"},
            "inputs": [
                {"name": "x", "shape": [40, 128], "dtype": "int16"}
            ],
            "constants": [
                {
                    "name": "coefficients",
                    "shape": [40, 128],
                    "dtype": "int16",
                    "data": [0] * (40 * 128),
                }
            ],
            "operators": [
                {
                    "name": "rope",
                    "type": "RoPE",
                    "inputs": ["x", "coefficients"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        operations = [
            operation
            for operation in result.assembled_operations
            if operation.engine_opcode == 0x83
        ]
        self.assertEqual(len(operations), 2)
        source_base = result.tensors["x"].l1_addr
        coefficient_base = result.tensors["coefficients"].l1_addr
        self.assertEqual(
            [((item.payload >> 64) & 0xFFFF) << 4 for item in operations],
            [source_base, source_base + 32 * 128 * 2],
        )
        self.assertEqual(
            [((item.payload >> 48) & 0xFFFF) << 4 for item in operations],
            [coefficient_base, coefficient_base + 32 * 128 * 2],
        )

    def test_attention_48_tokens_splits_complex_rows(self) -> None:
        result = compiler.compile_model_document(
            attention_model(tokens=48, width=8),
            compiler.TargetConfig(),
        )
        softmax_chunks = [
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("attention_softmax__rows_")
        ]
        self.assertEqual(len(softmax_chunks), 6)
        self.assertEqual(
            [((item.payload >> 27) & 0x1F) + 1 for item in softmax_chunks],
            [16] * 6,
        )
        self.assertEqual(
            [((item.payload >> 19) & 0xFF) + 1 for item in softmax_chunks],
            [48] * 6,
        )

    def test_attention_is_expanded_without_device_fields_in_source(self) -> None:
        document = attention_model()
        source_text = json.dumps(document)
        for forbidden in (
            "descriptor",
            "command_id",
            "wait_events",
            "signal_event",
            '"engine"',
            '"opcode"',
            '"addr"',
        ):
            self.assertNotIn(forbidden, source_text)
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        names = [item.name for item in result.assembled_operations]
        self.assertIn("attention_q_projection", names)
        self.assertIn("attention_qk", names)
        self.assertIn("attention_softmax", names)
        self.assertIn("attention_attention_value", names)
        self.assertIn("attention_output_projection", names)
        self.assertLessEqual(
            sum(name.startswith("__event_join_") for name in names),
            1,
        )

    def test_attention_initializes_and_populates_matrix_b_tiles(self) -> None:
        tokens = 10
        width = 36
        heads = 2
        head_width = width // heads
        target = compiler.TargetConfig()
        result = compiler.compile_model_document(
            attention_model(tokens=tokens, width=width),
            target,
        )
        operation_list = result.low_ir["operations"]
        operations = {
            operation["name"]: operation for operation in operation_list
        }
        k_tiles = result.tensors["__attention_k_tiles"]
        v_tiles = result.tensors["__attention_v_tiles"]

        for kind, tensor in (("k", k_tiles), ("v", v_tiles)):
            fill = operations[f"attention_fill_{kind}_tiles"]
            self.assertEqual(fill["opcode"], "FILL")
            self.assertEqual(
                fill["fields"]["dma"]["shape"],
                [tensor.storage_bytes],
            )
            self.assertEqual(fill["fields"]["dma"]["fill_value"], 0)

        self.assertEqual(
            operations["attention_transpose_k_head_0"]["fields"]["common"][
                "dst"
            ]["addr"],
            result.tensors["__attention_k_transposed"].l1_addr,
        )
        self.assertEqual(
            operations["attention_qk"]["fields"]["common"]["src1"],
            "__attention_k_tiles",
        )
        self.assertEqual(
            operations["attention_attention_value"]["fields"]["common"][
                "src1"
            ],
            "__attention_v_tiles",
        )

        k_values = tuple(
            ((row * width + column) * 5 + 3) % 101 - 50
            for row in range(tokens)
            for column in range(width)
        )
        v_values = tuple(
            ((row * width + column) * 7 + 11) % 103 - 51
            for row in range(tokens)
            for column in range(width)
        )

        def reference_address(value: object) -> int:
            if isinstance(value, str):
                address = result.tensors[value].l1_addr
            else:
                self.assertIsInstance(value, dict)
                address = value["addr"]
            self.assertIsNotNone(address)
            return int(address)

        def execute_tile_setup(initial_byte: int) -> tuple[bytes, bytes]:
            memory = bytearray([initial_byte] * target.l1_bytes)
            for name, values in (
                ("__attention_k", k_values),
                ("__attention_v", v_values),
            ):
                address = result.tensors[name].l1_addr
                self.assertIsNotNone(address)
                memory[int(address) : int(address) + len(values)] = bytes(
                    value & 0xFF for value in values
                )

            for operation in operation_list:
                name = operation["name"]
                if name in (
                    "attention_fill_k_tiles",
                    "attention_fill_v_tiles",
                ):
                    fields = operation["fields"]
                    destination = reference_address(fields["common"]["dst"])
                    count = math.prod(fields["dma"]["shape"])
                    memory[destination : destination + count] = bytes(count)
                    continue
                if not name.startswith(
                    (
                        "attention_pack_k_head_",
                        "attention_transpose_k_head_",
                        "attention_pack_k_tile_",
                        "attention_split_k_tile_",
                        "attention_pack_v_head_",
                        "attention_pack_v_tile_",
                        "attention_split_v_tile_",
                    )
                ):
                    continue

                fields = operation["fields"]
                common = fields["common"]
                source = reference_address(common["src0"])
                destination = reference_address(common["dst"])
                dma = fields["dma"]
                if operation["opcode"] == "TRANSPOSE_2D":
                    rows, columns = dma["shape"]
                    for row in range(rows):
                        for column in range(columns):
                            memory[destination + column * rows + row] = (
                                memory[source + row * columns + column]
                            )
                    continue

                segment_count = dma["segment_count"]
                segment_bytes = dma["segment_bytes"]
                segment_stride = dma["segment_stride"]
                for segment in range(segment_count):
                    if operation["opcode"] == "PACK":
                        source_offset = segment * segment_stride
                        destination_offset = segment * segment_bytes
                    else:
                        self.assertEqual(operation["opcode"], "SPLIT")
                        source_offset = segment * segment_bytes
                        destination_offset = segment * segment_stride
                    memory[
                        destination + destination_offset :
                        destination + destination_offset + segment_bytes
                    ] = memory[
                        source + source_offset :
                        source + source_offset + segment_bytes
                    ]

            return (
                bytes(
                    memory[
                        int(k_tiles.l1_addr) :
                        int(k_tiles.l1_addr) + k_tiles.storage_bytes
                    ]
                ),
                bytes(
                    memory[
                        int(v_tiles.l1_addr) :
                        int(v_tiles.l1_addr) + v_tiles.storage_bytes
                    ]
                ),
            )

        actual_k, actual_v = execute_tile_setup(0xA5)
        self.assertEqual(
            (actual_k, actual_v),
            execute_tile_setup(0x5A),
        )

        k_head_bytes = compiler.tiled_matrix_bytes(
            head_width, tokens, "int8", target
        )
        v_head_bytes = compiler.tiled_matrix_bytes(
            tokens, head_width, "int8", target
        )
        for head in range(heads):
            expected_k = compiler.pack_matrix_b_values(
                tuple(
                    k_values[
                        token * width + head * head_width + feature
                    ]
                    for feature in range(head_width)
                    for token in range(tokens)
                ),
                head_width,
                tokens,
                "int8",
                target,
            )
            expected_v = compiler.pack_matrix_b_values(
                tuple(
                    v_values[
                        token * width + head * head_width + feature
                    ]
                    for token in range(tokens)
                    for feature in range(head_width)
                ),
                tokens,
                head_width,
                "int8",
                target,
            )
            self.assertEqual(
                actual_k[
                    head * k_head_bytes : (head + 1) * k_head_bytes
                ],
                expected_k,
            )
            self.assertEqual(
                actual_v[
                    head * v_head_bytes : (head + 1) * v_head_bytes
                ],
                expected_v,
            )

    def test_attention_non_power_of_two_scale_is_folded_into_q_and_k(
        self,
    ) -> None:
        document = attention_model(width=16)
        document["constants"][0]["data"] = [
            64 if row == column else 0
            for row in range(16)
            for column in range(16)
        ]
        document["constants"][1]["data"] = list(
            document["constants"][0]["data"]
        )
        attributes = document["operators"][0]["attributes"]
        attributes.update(
            {
                "projection_shift": 5,
                "score_shift": 5,
                "value_shift": 5,
                "output_shift": 5,
                "score_scale": 1.0 / math.sqrt(8.0),
            }
        )
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        operations = {
            operation["name"]: operation
            for operation in result.low_ir["operations"]
        }
        self.assertFalse(
            any("score_scale_" in name for name in operations)
        )
        softmax = operations["attention_softmax"]
        hardware_scale = softmax["fields"]["complex"]["src0_scale"]
        self.assertEqual(hardware_scale, 0.5)
        _, query_scale, key_scale = compiler.attention_score_scale_plan(
            attributes["score_scale"],
            "int8",
            "test.score_scale",
            query_values=document["constants"][0]["data"],
            key_values=document["constants"][1]["data"],
            width=16,
            heads=2,
            query_dtype="int8",
            key_dtype="int8",
        )
        self.assertIsNotNone(query_scale)
        self.assertIsNotNone(key_scale)
        self.assertAlmostEqual(
            query_scale * key_scale,
            attributes["score_scale"] / hardware_scale,
        )
        expected_query = compiler.scale_integer_values(
            document["constants"][0]["data"], query_scale, "int8"
        )
        expected_key = compiler.scale_integer_values(
            document["constants"][1]["data"], key_scale, "int8"
        )
        packed_query = compiler.pack_matrix_b_values(
            expected_query,
            16,
            16,
            "int8",
            compiler.TargetConfig(),
        )
        query = result.tensors["wq"]
        query_offset = (
            query.ddr_offset -
            result.runtime["constant_region_offset"]
        )
        self.assertEqual(
            result.constant_image[
                query_offset : query_offset + len(packed_query)
            ],
            packed_query,
        )
        packed_key = compiler.pack_matrix_b_values(
            expected_key,
            16,
            16,
            "int8",
            compiler.TargetConfig(),
        )
        key = result.tensors["wk"]
        key_offset = (
            key.ddr_offset -
            result.runtime["constant_region_offset"]
        )
        self.assertEqual(
            result.constant_image[
                key_offset : key_offset + len(packed_key)
            ],
            packed_key,
        )

    def test_conv2d_reaches_im2col_and_gemm_only(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "conv"},
            "inputs": [
                {"name": "x", "shape": [1, 3, 3, 2], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": "kernel",
                    "shape": [2, 2, 2, 3],
                    "dtype": "int8",
                    "data": [1] * 24,
                }
            ],
            "operators": [
                {
                    "name": "conv",
                    "type": "Conv2D",
                    "inputs": ["x", "kernel"],
                    "outputs": ["y"],
                    "attributes": {
                        "padding": "SAME",
                        "output_shift": 5,
                    },
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        low = result.low_ir["operations"]
        opcodes = [str(item["opcode"]) for item in low]
        self.assertIn("FILL", opcodes)
        self.assertIn("COPY_1D", opcodes)
        self.assertIn("GEMM", opcodes)
        self.assertNotIn("COPY_ND", opcodes)
        self.assertFalse(any("CONV" in opcode.upper() for opcode in opcodes))
        gemm = next(
            operation
            for operation in result.assembled_operations
            if operation.engine == "matrix"
        )
        self.assertEqual(gemm.payload & 0x1F, 5)

    def test_relu_marks_unused_vector_scales_as_zero(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "relu"},
            "inputs": [
                {"name": "x", "shape": [2, 4], "dtype": "int8"}
            ],
            "constants": [],
            "operators": [
                {
                    "name": "relu",
                    "type": "ReLU",
                    "inputs": ["x"],
                    "outputs": ["y"],
                    "attributes": {"scale": 0.03125},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        operation = next(
            item
            for item in result.low_ir["operations"]
            if item["name"] == "relu"
        )
        vector = operation["fields"]["vector"]
        self.assertEqual(vector["src1_scale_bits"], 0)
        self.assertEqual(vector["src2_scale_bits"], 0)

    def test_segmented_integer_reduction_uses_ordered_stat_chain(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "segmented_sum"},
            "inputs": [
                {"name": "x", "shape": [1, 513], "dtype": "int8"}
            ],
            "constants": [],
            "operators": [
                {
                    "name": "reduce",
                    "type": "ReduceSum",
                    "inputs": ["x"],
                    "outputs": ["y"],
                    "attributes": {"axis": -1, "input_abs_max": 7},
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        self.assertEqual(result.tensors["y"].shape, (1, 1))
        self.assertEqual(result.tensors["y"].dtype, "int32")
        reduction_tasks = [
            task for task in result.tasks if task.high_level_node == "reduce"
        ]
        self.assertEqual(
            [task.opcode for task in reduction_tasks],
            ["FILL", "STAT", "STAT", "STAT", "STAT"],
        )
        self.assertEqual(
            [
                task.descriptor.get("complex", {}).get("length")
                for task in reduction_tasks
            ],
            [None, 256, 256, 1, 12],
        )
        self.assertEqual(
            reduction_tasks[-1].extra_after,
            ("reduce_segment_2",),
        )

    def test_integer_reduction_rejects_packed_int4_source(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "packed_int4_sum"},
            "inputs": [
                {"name": "x", "shape": [1, 17], "dtype": "int4"}
            ],
            "constants": [],
            "operators": [
                {
                    "name": "reduce",
                    "type": "ReduceSum",
                    "inputs": ["x"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        with self.assertRaisesRegex(
            compiler.ModelCompileError,
            "reduction requires INT8",
        ):
            compiler.compile_model_document(document, compiler.TargetConfig())

    def test_int4_model_uses_row_padded_packed_storage(self) -> None:
        result = compiler.compile_model_document(
            add_model("int4", 5), compiler.TargetConfig()
        )
        self.assertEqual(result.tensors["x"].storage_bytes, 6)
        self.assertEqual(result.tensors["bias"].storage_bytes, 6)
        self.assertEqual(result.tensors["y"].storage_bytes, 6)
        self.assertEqual(result.constant_image[:6], b"\x11\x11\x01" * 2)
        vector = next(item for item in result.assembled_operations
                      if item.name == "sum")
        self.assertEqual((vector.command[10] >> 0) & 0x03, 0)
        transfers = [task for task in result.tasks if task.engine == "dma"]
        self.assertTrue(transfers)
        for task in transfers:
            self.assertNotEqual(
                task.descriptor["common"]["src0"].get("dtype"), "int4"
            )
            self.assertNotEqual(
                task.descriptor["common"]["dst"].get("dtype"), "int4"
            )

    def test_command_batches_fit_fixed_fifo_bursts(self) -> None:
        operators = []
        previous = "x"
        for index in range(40):
            output = f"t{index}"
            operators.append(
                {
                    "name": f"gelu{index}",
                    "type": "GELU",
                    "inputs": [previous],
                    "outputs": [output],
                }
            )
            previous = output
        document = {
            "schema_version": 1,
            "model": {"name": "long_chain"},
            "inputs": [{"name": "x", "shape": [1, 8], "dtype": "int8"}],
            "constants": [],
            "operators": operators,
            "outputs": [previous],
        }
        results = {}
        for task_entries in (1, 7, 8, 9, 32):
            with self.subTest(task_entries=task_entries):
                result = compiler.compile_model_document(
                    document,
                    compiler.TargetConfig(
                        task_entries=task_entries
                    ),
                )
                results[task_entries] = result
                batches = result.runtime["batches"]
                limit = min(task_entries, 8)
                self.assertTrue(batches)
                self.assertLessEqual(
                    max(len(batch) for batch in batches), limit
                )
                self.assertEqual(
                    sum(len(batch) for batch in batches),
                    result.runtime["command_count"],
                )
                self.assertEqual(
                    [item for batch in batches for item in batch],
                    list(range(result.runtime["command_count"])),
                )

        result = results[32]
        self.assertGreater(result.runtime["command_count"], 32)
        full_batches, final_batch = divmod(
            result.runtime["command_count"], 8
        )
        self.assertEqual(
            [len(batch) for batch in result.runtime["batches"]],
            [8] * full_batches + ([final_batch] if final_batch else []),
        )
        self.assertEqual(
            result.runtime["command_fifo_max_burst_commands"], 8
        )

        source = model_artifacts.build_model_c_source(
            "long_chain", result
        ).decode("ascii")
        offset = 0
        for batch in result.runtime["batches"]:
            self.assertIn(
                f"    {{{offset}u, {len(batch)}u, ",
                source,
            )
            offset += len(batch)
        self.assertEqual(
            len(result.runtime["batch_execution"]),
            len(result.runtime["batches"]),
        )
        self.assertFalse(
            result.runtime["batch_execution"][0]["host_sync_before"]
        )
        self.assertEqual(
            [
                row["host_sync_after"]
                for row in result.runtime["batch_execution"]
            ],
            [False, False, False, False, False, True],
        )

        with tempfile.TemporaryDirectory() as temporary:
            source_path = Path(temporary) / "long_chain.json"
            source_path.write_text(
                json.dumps(document), encoding="utf-8"
            )
            manifest = json.loads(
                model_artifacts.build_model_manifest(
                    source_path,
                    result,
                    {"long_chain_model.c": source.encode("ascii")},
                ).decode("utf-8")
            )
        self.assertEqual(
            manifest["command_batches"], result.runtime["batches"]
        )
        self.assertLessEqual(
            max(
                len(batch)
                for batch in manifest["command_batches"]
            ),
            8,
        )
        self.assertEqual(
            manifest["batch_execution"],
            result.runtime["batch_execution"],
        )

    def test_command_identifiers_wrap_for_host_synchronized_programs(
        self,
    ) -> None:
        tasks = [
            compiler.VirtualTask(
                name=f"nop_{index}",
                engine="control",
                opcode="NOP",
                reads=(),
                writes=(),
                descriptor={"control": {}},
            )
            for index in range(npu_assembler.MAX_COMMAND_ID + 2)
        ]
        low_ir, scheduled = compiler.build_low_ir(
            {}, tasks, compiler.TargetConfig()
        )
        self.assertEqual(len(scheduled), 1025)
        self.assertTrue(
            low_ir["target"]["compiler_managed_command_id_reuse"]
        )
        operations, image = npu_assembler.compile_document(low_ir)
        self.assertEqual(len(image), 1025 * 16)
        self.assertEqual(operations[0].command_id, 0)
        self.assertEqual(operations[1023].command_id, 1023)
        self.assertEqual(operations[1024].command_id, 0)

    def test_dependency_events_are_reused_with_host_synchronized_rearm(self) -> None:
        operators = []
        previous = "x"
        for index in range(280):
            output = f"t{index}"
            operators.append(
                {
                    "name": f"relu{index}",
                    "type": "ReLU",
                    "inputs": [previous],
                    "outputs": [output],
                }
            )
            previous = output
        document = {
            "schema_version": 1,
            "model": {"name": "event_reuse"},
            "inputs": [{"name": "x", "shape": [1, 8], "dtype": "int8"}],
            "constants": [],
            "operators": operators,
            "outputs": [previous],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        rearms = [
            operation
            for operation in result.assembled_operations
            if operation.engine == "control"
            and operation.opcode
            == npu_assembler.OPCODES["control"]["EVENT_REARM"]
        ]
        self.assertTrue(rearms)
        rearm_ids = {operation.command_id for operation in rearms}
        rearm_batch_lengths = []
        for row in result.runtime["batch_execution"]:
            contains_rearm = any(
                command_id in rearm_ids
                for command_id in row["command_ids"]
            )
            self.assertEqual(row["contains_event_rearm"], contains_rearm)
            if contains_rearm:
                rearm_batch_lengths.append(len(row["command_ids"]))
                self.assertLessEqual(len(row["command_ids"]), 8)
                self.assertTrue(
                    all(
                        command_id in rearm_ids
                        for command_id in row["command_ids"]
                    )
                )
                self.assertTrue(row["host_sync_before"])
                self.assertTrue(row["host_sync_after"])
        self.assertGreater(max(rearm_batch_lengths), 1)
        self.assertLessEqual(len(result.runtime["batches"]), 45)
        self.assertEqual(result.low_ir["target"]["name"], "single-core")
        self.assertEqual(result.runtime["external_descriptor_bytes"], 0)

    def test_l1_storage_is_reused_after_last_consumer(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "reuse"},
            "inputs": [{"name": "x", "shape": [1, 8], "dtype": "int8"}],
            "constants": [],
            "operators": [
                {
                    "name": "g0",
                    "type": "GELU",
                    "inputs": ["x"],
                    "outputs": ["a"],
                },
                {
                    "name": "g1",
                    "type": "GELU",
                    "inputs": ["a"],
                    "outputs": ["b"],
                },
                {
                    "name": "g2",
                    "type": "GELU",
                    "inputs": ["b"],
                    "outputs": ["y"],
                },
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document, compiler.TargetConfig()
        )
        reused = [
            tensor
            for tensor in result.tensors.values()
            if tensor.reused_from is not None
        ]
        self.assertTrue(reused)
        for tensor in reused:
            previous = result.tensors[tensor.reused_from]
            self.assertEqual(tensor.l1_addr, previous.l1_addr)
            self.assertEqual(tensor.storage_id, previous.storage_id)

    def test_two_stage_assembly_is_identical(self) -> None:
        result = compiler.compile_model_document(
            attention_model(), compiler.TargetConfig()
        )
        operations, commands = npu_assembler.compile_document(result.low_ir)
        self.assertEqual(len(operations), len(result.assembled_operations))
        self.assertEqual(commands, result.command_image)

    def test_cli_emits_default_c_model_package_and_check(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "model.json"
            output = base / "out"
            source.write_text(
                json.dumps(add_model(), indent=2), encoding="utf-8"
            )
            arguments = [
                str(source),
                "--output-dir",
                str(output),
            ]
            self.assertEqual(compiler.main(arguments), 0)
            expected = {
                "model_model.h",
                "model_model.c",
                "model.manifest.json",
            }
            self.assertEqual(
                {path.name for path in output.iterdir()}, expected
            )
            header = (output / "model_model.h").read_text(encoding="ascii")
            c_source = (output / "model_model.c").read_text(
                encoding="ascii"
            )
            self.assertIn("model_model_config_t", header)
            self.assertIn("model_model_commands", header)
            self.assertNotIn("model_model_descriptors", header)
            self.assertIn("model_model_weights", header)
            self.assertIn("model_model_inputs", header)
            self.assertIn("model_model_outputs", header)
            self.assertIn("model_model_command_batches", header)
            self.assertIn("NPU_MODEL_ALIGN(16)", c_source)
            self.assertIn("NPU_MODEL_ALIGN(256)", c_source)

            manifest = json.loads(
                (output / "model.manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                manifest["deployment_format"], "c-model-package-v2"
            )
            self.assertEqual(manifest["artifact_version"], 4)
            self.assertEqual(
                set(manifest["artifacts"]),
                {"model_model.c", "model_model.h"},
            )
            self.assertEqual(compiler.main(arguments + ["--check"]), 0)

            original = (output / "model_model.c").read_bytes()
            (output / "model_model.c").write_bytes(original + b"\n")
            with self.assertRaisesRegex(
                compiler.ModelCompileError, "artifact differs"
            ):
                compiler.main(arguments + ["--check"])

    def test_cli_target_config_and_explicit_overrides_reach_artifacts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "model.json"
            target_config = base / "target.json"
            output = base / "out"
            source.write_text(
                json.dumps(int16_matmul_model(), indent=2),
                encoding="utf-8",
            )
            target_config.write_text(
                json.dumps(
                    {
                        "l1_base": 0x800,
                        "l1_bytes": 0x20000,
                        "l1_banks": 8,
                        "ddr_bytes": 0x300000,
                        "mt": 4,
                        "kt": 16,
                        "nt": 8,
                        "base_mul_rows": 8,
                        "base_mul_cols": 16,
                        "task_entries": 12,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            arguments = [
                str(source),
                "--output-dir",
                str(output),
                "--target-config",
                str(target_config),
                "--emit-raw",
                "--l1-bytes",
                "0x40000",
                "--l1-banks",
                "16",
                "--mt",
                "7",
                "--kt",
                "16",
                "--nt",
                "8",
                "--base-mul-rows",
                "16",
                "--base-mul-cols",
                "8",
                "--task-entries",
                "10",
            ]
            self.assertEqual(compiler.main(arguments), 0)

            low_ir = json.loads(
                (output / "model.npuasm.json").read_text(
                    encoding="utf-8"
                )
            )
            runtime = json.loads(
                (output / "model.runtime.json").read_text(
                    encoding="utf-8"
                )
            )
            expected = {
                "l1_base": 0x800,
                "l1_bytes": 0x40000,
                "l1_banks": 16,
                "ddr_bytes": 0x300000,
                "mt": 7,
                "kt": 16,
                "nt": 8,
                "base_mul_rows": 16,
                "base_mul_cols": 8,
                "arithmetic_group_rows": 4,
                "arithmetic_group_columns": 2,
                "arithmetic_group_count": 8,
                "outer_pe_count": 4,
                "outer_base_multiplier_count": 64,
                "task_entries": 10,
            }
            for name, value in expected.items():
                self.assertEqual(low_ir["target"][name], value)
                self.assertEqual(runtime[name], value)
            expected_bank_statistics = {
                "bank_count": 16,
                "word_bytes": 8,
                "words_per_bank": 2048,
                "bank_select_source": "hardware_word_address",
                "compiler_selects_bank": False,
                "read_ports_per_bank": 1,
                "write_ports_per_bank": 1,
                "bank_coloring": True,
                "bank_coloring_method": "independent_reader_base_phase",
            }
            self.assertEqual(
                low_ir["target"]["l1_bank_statistics"],
                expected_bank_statistics,
            )
            self.assertEqual(
                runtime["l1_bank_statistics"],
                expected_bank_statistics,
            )
            self.assertEqual(
                runtime["ddr_region_capacity_bytes"],
                expected["ddr_bytes"],
            )

            header = (output / "model_model.h").read_text(
                encoding="ascii"
            )
            for text in (
                "#define MODEL_MODEL_L1_BYTES 262144u",
                "#define MODEL_MODEL_L1_BANKS 16u",
                "#define MODEL_MODEL_L1_WORD_BYTES 8u",
                "#define MODEL_MODEL_L1_WORDS_PER_BANK 2048u",
                "#define MODEL_MODEL_L1_COMPILER_SELECTS_BANK 0u",
                "#define MODEL_MODEL_DDR_BYTES 3145728u",
                "#define MODEL_MODEL_MT 7u",
                "#define MODEL_MODEL_KT 16u",
                "#define MODEL_MODEL_NT 8u",
                "#define MODEL_MODEL_BASE_MUL_ROWS 16u",
                "#define MODEL_MODEL_BASE_MUL_COLS 8u",
                "#define MODEL_MODEL_ARITHMETIC_GROUP_COUNT 8u",
                "#define MODEL_MODEL_OUTER_PE_COUNT 4u",
                "#define MODEL_MODEL_OUTER_BASE_MULTIPLIER_COUNT 64u",
                "#define MODEL_MODEL_TASK_ENTRIES 10u",
            ):
                self.assertIn(text, header)

            manifest = json.loads(
                (output / "model.manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["l1_banks"], 16)
            self.assertEqual(
                manifest["target_config"]["base_mul_rows"], 16
            )
            self.assertEqual(
                manifest["target_config"]["arithmetic_group_count"], 8
            )
            self.assertEqual(manifest["target_config"]["outer_pe_count"], 4)
            self.assertEqual(
                manifest["target_config"]["outer_base_multiplier_count"],
                64,
            )
            self.assertEqual(
                manifest["target_config"]["ddr_bytes"], 0x300000
            )
            self.assertEqual(
                manifest["l1_bank_statistics"],
                expected_bank_statistics,
            )

    def test_cli_target_config_rejects_unknown_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "model.json"
            target_config = base / "target.json"
            source.write_text(
                json.dumps(add_model(), indent=2), encoding="utf-8"
            )
            target_config.write_text(
                json.dumps({"unknown_hardware_field": 1}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                compiler.ModelCompileError,
                "unknown_hardware_field",
            ):
                compiler.main(
                    [
                        str(source),
                        "--output-dir",
                        str(base / "out"),
                        "--target-config",
                        str(target_config),
                    ]
                )

    def test_emit_raw_adds_debug_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "model.json"
            output = base / "out"
            source.write_text(
                json.dumps(add_model(), indent=2), encoding="utf-8"
            )
            arguments = [
                str(source),
                "--output-dir",
                str(output),
                "--emit-raw",
            ]
            self.assertEqual(compiler.main(arguments), 0)
            expected = {
                "model_model.h",
                "model_model.c",
                "model.npuasm.json",
                "model.cmd.bin",
                "model.const.bin",
                "model.runtime.json",
                "model.manifest.json",
            }
            self.assertEqual(
                {path.name for path in output.iterdir()}, expected
            )
            manifest = json.loads(
                (output / "model.manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                set(manifest["artifacts"]), expected - {"model.manifest.json"}
            )
            self.assertEqual(compiler.main(arguments + ["--check"]), 0)

    def test_generated_c_compiles_and_empty_weight_array_is_standard_c(
        self,
    ) -> None:
        compiler_path = shutil.which("cc")
        if compiler_path is None:
            self.skipTest("C compiler is unavailable")
        document = {
            "schema_version": 1,
            "model": {"name": "no_weights"},
            "inputs": [
                {"name": "x", "shape": [1, 8], "dtype": "int8"}
            ],
            "constants": [],
            "operators": [
                {
                    "name": "reshape",
                    "type": "Reshape",
                    "inputs": ["x"],
                    "outputs": ["y"],
                    "attributes": {"shape": [2, 4]},
                }
            ],
            "outputs": ["y"],
        }
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            result = compiler.compile_model_document(
                document, compiler.TargetConfig()
            )
            empty_result = replace(result, constant_image=b"")
            header_path = base / "empty_model.h"
            source_path = base / "empty_model.c"
            header_path.write_bytes(
                model_artifacts.build_model_c_header(
                    "empty", empty_result
                )
            )
            source_path.write_bytes(
                model_artifacts.build_model_c_source(
                    "empty", empty_result
                )
            )
            header = header_path.read_text(encoding="ascii")
            c_source = source_path.read_text(encoding="ascii")
            self.assertIn("#define EMPTY_MODEL_WEIGHT_BYTES 0u", header)
            self.assertIn(
                "#define EMPTY_MODEL_WEIGHT_STORAGE_BYTES 1u", header
            )
            self.assertIn(
                "empty_model_weights[EMPTY_MODEL_WEIGHT_STORAGE_BYTES]",
                c_source,
            )
            subprocess.run(
                [
                    compiler_path,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    str(source_path),
                    "-o",
                    str(base / "empty_model.o"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

    def test_cli_is_stable_across_python_hash_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "model.json"
            first = base / "first"
            second = base / "second"
            source.write_text(
                json.dumps(attention_model(), indent=2), encoding="utf-8"
            )
            for seed, output in (("1", first), ("987654", second)):
                environment = dict(os.environ)
                environment["PYTHONHASHSEED"] = seed
                subprocess.run(
                    [
                        sys.executable,
                        str(TRADITIONAL / "npu_model_compiler.py"),
                        str(source),
                        "--output-dir",
                        str(output),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=environment,
                )
            self.assertEqual(
                {path.name for path in first.iterdir()},
                {path.name for path in second.iterdir()},
            )
            for first_path in first.iterdir():
                self.assertEqual(
                    first_path.read_bytes(),
                    (second / first_path.name).read_bytes(),
                    first_path.name,
                )

    def test_memory_capacity_error_is_reported(self) -> None:
        with self.assertRaisesRegex(
            compiler.ModelCompileError, "L1 allocation"
        ):
            compiler.compile_model_document(
                attention_model(),
                compiler.TargetConfig(l1_bytes=0x1100),
            )

    def test_finite_l1_transformer_inserts_dma_and_reuses_buffers(
        self,
    ) -> None:
        target = compiler.TargetConfig(
            l1_bytes=0x5000,
            ddr_bytes=1 << 20,
            task_entries=8,
        )
        result = compiler.compile_model_document(
            finite_l1_transformer_model(),
            target,
        )
        schedule = result.runtime["memory_schedule"]
        self.assertEqual(schedule["mode"], "working_set_streaming")
        self.assertLessEqual(
            schedule["l1_base"] + schedule["peak_l1_bytes"],
            target.l1_bytes,
        )
        self.assertGreater(schedule["load_task_count"], 0)
        self.assertGreater(schedule["reload_task_count"], 0)
        self.assertGreater(schedule["spill_task_count"], 0)
        self.assertGreater(schedule["direct_l1_dma_task_count"], 0)
        self.assertGreater(schedule["reused_l1_address_count"], 0)
        self.assertEqual(
            schedule["local_psum_stable_sequence_count"], 1
        )
        self.assertEqual(
            schedule["local_psum_fallback_sequence_count"], 0
        )
        self.assertEqual(schedule["load_task_count"], 15)
        self.assertEqual(schedule["reload_task_count"], 2)
        self.assertEqual(schedule["resident_parameter_names"], ["__requant_shift_0"])
        self.assertEqual(schedule["resident_parameter_bytes"], 8)
        self.assertEqual(schedule["spill_task_count"], 9)
        self.assertEqual(schedule["direct_system_dma_task_count"], 0)
        self.assertEqual(schedule["direct_l1_dma_task_count"], 84)
        self.assertEqual(schedule["scheduled_task_count"], 138)
        self.assertGreater(len(result.constant_image), target.l1_bytes)
        self.assertGreater(
            result.runtime["ddr_regions"]["work"]["bytes"], 0
        )

        names = [
            operation["name"] for operation in result.low_ir["operations"]
        ]
        self.assertTrue(
            any(name.startswith("__l1_load_") for name in names)
        )
        self.assertTrue(
            any(name.startswith("__l1_reload_") for name in names)
        )
        self.assertTrue(
            any(name.startswith("__l1_spill_") for name in names)
        )
        self.assertFalse(
            any(name == "__load_constants" for name in names)
        )
        self.assertFalse(
            any(name.startswith("__event_rearm_") for name in names)
        )
        self.assertEqual(result.low_ir["tensors"], {})

        local_psum_operations = [
            operation
            for operation in result.low_ir["operations"]
            if operation["name"].startswith("ffn_down_")
            and operation["opcode"]
            in (
                "GEMM_ZERO_LOCAL",
                "GEMM_ACCUM_HOLD",
                "GEMM_ACCUM",
            )
        ]
        self.assertGreater(len(local_psum_operations), 2)
        self.assertEqual(
            len(
                {
                    operation["fields"]["common"]["dst"]["addr"]
                    for operation in local_psum_operations
                }
            ),
            1,
        )
        accumulator_transfers = [
            operation
            for operation in result.low_ir["operations"]
            if operation["engine"] == "dma"
            and "__ffn_down_blocks_acc_0_0" in operation["name"]
        ]
        self.assertEqual(accumulator_transfers, [])

        # Finite-L1 scheduling no longer imposes a global ordered chain.  The
        # scheduler emits only the RAW/WAR/WAW event edges needed for physical
        # buffer aliases, allowing independent DMA and compute operations to
        # be admitted concurrently.
        for operation in result.low_ir["operations"]:
            self.assertFalse(operation.get("flags", {}).get("ordered", False))
            common = operation["fields"].get("common", {})
            for key in ("src0", "src1", "src2", "dst", "aux0", "aux1"):
                reference = common.get(key)
                if not isinstance(reference, dict):
                    continue
                if reference.get("space") == "l1":
                    self.assertGreaterEqual(
                        reference["addr"], schedule["l1_base"]
                    )
                    self.assertLess(reference["addr"], target.l1_bytes)
                elif reference.get("space") == "ddr":
                    self.assertIn(
                        reference["base_select"],
                        compiler.DDR_REGION_SELECTORS,
                    )
                    self.assertLess(reference["addr"], 1 << 24)

        # Alias hazards remain event dependencies, while the first working
        # set can issue its two input loads without waiting on one another.
        self.assertGreater(
            sum(bool(operation["wait_events"]) for operation in result.low_ir["operations"]),
            0,
        )
        first_loads = [
            operation
            for operation in result.low_ir["operations"]
            if operation["name"].startswith("__l1_load_0000_")
        ]
        self.assertGreaterEqual(len(first_loads), 2)
        self.assertTrue(all(not operation["wait_events"] for operation in first_loads[:2]))

        work_tensors = [
            tensor
            for tensor in result.tensors.values()
            if tensor.kind == "internal"
        ]
        self.assertTrue(work_tensors)
        self.assertTrue(
            all(tensor.ddr_region is None for tensor in work_tensors)
        )
        model_source = model_artifacts.build_model_c_source(
            "finite_l1_transformer", result
        ).decode("ascii")
        self.assertIn(
            "FINITE_L1_TRANSFORMER_MODEL_WORK_BASE", model_source
        )

    def test_finite_l1_chunked_activation_runs_in_cmodel(self) -> None:
        target = compiler.TargetConfig(
            l1_bytes=0x6000,
            ddr_bytes=1 << 20,
            task_entries=3,
        )
        result = compiler.compile_model_document(
            finite_l1_chunked_activation_model(),
            target,
        )
        schedule = result.runtime["memory_schedule"]
        self.assertEqual(schedule["mode"], "working_set_streaming")
        self.assertEqual(schedule["peak_l1_bytes"], 16 * 1024)
        self.assertEqual(schedule["load_task_count"], 2)
        self.assertEqual(schedule["reload_task_count"], 0)
        self.assertEqual(schedule["spill_task_count"], 2)
        self.assertGreater(len(result.runtime["batches"]), 1)
        self.assertTrue(
            all(
                1 <= len(batch) <= target.task_entries
                for batch in result.runtime["batches"]
            )
        )

        operations = result.low_ir["operations"]
        activations = [
            operation
            for operation in operations
            if operation["engine"] == "complex"
            and operation["opcode"] == "ACT"
        ]
        self.assertEqual(len(activations), 2)
        self.assertEqual(
            [
                (
                    operation["fields"]["complex"]["rows"],
                    operation["fields"]["complex"]["length"],
                )
                for operation in activations
            ],
            [(32, 256), (32, 256)],
        )
        for operation in activations:
            common = operation["fields"]["common"]
            self.assertEqual(common["src0"]["region_bytes"], 8 * 1024)
            self.assertEqual(common["dst"]["region_bytes"], 8 * 1024)

        loads = [
            operation
            for operation in operations
            if operation["name"].startswith("__l1_load_")
        ]
        spills = [
            operation
            for operation in operations
            if operation["name"].startswith("__l1_spill_")
        ]
        self.assertEqual(
            [operation["fields"]["dma"]["shape"] for operation in loads],
            [[8 * 1024], [8 * 1024]],
        )
        self.assertEqual(
            [operation["fields"]["dma"]["shape"] for operation in spills],
            [[8 * 1024], [8 * 1024]],
        )
        self.assertEqual(
            [
                operation["fields"]["common"]["src0"]["addr"]
                for operation in loads
            ],
            [0, 8 * 1024],
        )
        self.assertEqual(
            [
                operation["fields"]["common"]["dst"]["addr"]
                for operation in spills
            ],
            [0, 8 * 1024],
        )

        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        repository = ROOT.parent
        cmodel = repository / "cmodel"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [
                make,
                "-C",
                str(cmodel),
                "build/libnpu_cmodel.a",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            (base / "segment_model.h").write_bytes(
                model_artifacts.build_model_c_header("segment", result)
            )
            (base / "segment_model.c").write_bytes(
                model_artifacts.build_model_c_source("segment", result)
            )
            runner = base / "finite_l1_cmodel_runner"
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
                    "-I",
                    str(base),
                    str(
                        ROOT
                        / "tests"
                        / "finite_l1_cmodel_runner.c"
                    ),
                    str(base / "segment_model.c"),
                    str(cmodel_library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [str(runner)],
                check=True,
                capture_output=True,
                text=True,
            )

    def test_finite_l1_vector_and_copy_use_contiguous_spans(self) -> None:
        document = {
            "schema_version": 1,
            "model": {"name": "vector_segments"},
            "inputs": [
                {"name": "x", "shape": [64, 32], "dtype": "int8"}
            ],
            "constants": [],
            "operators": [
                {
                    "name": "relu",
                    "type": "ReLU",
                    "inputs": ["x"],
                    "outputs": ["y"],
                }
            ],
            "outputs": ["y"],
        }
        result = compiler.compile_model_document(
            document,
            compiler.TargetConfig(
                l1_bytes=0x1800,
                ddr_bytes=1 << 20,
            ),
        )
        schedule = result.runtime["memory_schedule"]
        self.assertEqual(schedule["peak_l1_bytes"], 2 * 1024)
        vector_chunks = [
            operation
            for operation in result.low_ir["operations"]
            if operation["engine"] == "vector"
        ]
        self.assertEqual(len(vector_chunks), 2)
        for operation in vector_chunks:
            common = operation["fields"]["common"]
            self.assertEqual(common["src0"]["region_bytes"], 1024)
            self.assertEqual(common["dst"]["region_bytes"], 1024)

        tensors = {
            "source": compiler.TensorInfo(
                name="source",
                shape=(1024,),
                dtype="int8",
                kind="input",
                storage_bytes=1024,
                l1_addr=0x4000,
                ddr_region="input",
                ddr_offset=0x100,
            ),
            "destination": compiler.TensorInfo(
                name="destination",
                shape=(1024,),
                dtype="int8",
                kind="internal",
                storage_bytes=1024,
                l1_addr=0x5000,
                ddr_region="work",
                ddr_offset=0x200,
            ),
        }
        copy_task = compiler.VirtualTask(
            name="partial_copy",
            engine="dma",
            opcode="COPY_1D",
            reads=("source",),
            writes=("destination",),
            descriptor={
                "common": {
                    "src0": {
                        "addr": 0x4100,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": 0x5200,
                        "space": "l1",
                        "dtype": "int8",
                    },
                },
                "dma": {
                    "rank": 1,
                    "shape": [64],
                    "src_stride_bytes": [0],
                    "dst_stride_bytes": [0],
                },
            },
        )
        rewritten = (
            compiler.l1_memory_scheduler._rewrite_dma_to_system(
                copy_task,
                tensors,
                previous=None,
            )
        )
        common = rewritten.descriptor["common"]
        self.assertEqual(common["src0"]["addr"], 0x200)
        self.assertEqual(common["dst"]["addr"], 0x400)
        self.assertEqual(common["src0"]["region_bytes"], 64)
        self.assertEqual(common["dst"]["region_bytes"], 64)

    def test_finite_l1_falls_back_when_local_psum_c_moves(self) -> None:
        def matrix_task(
            name: str, opcode: str, destination: int
        ) -> compiler.VirtualTask:
            return compiler.VirtualTask(
                name=name,
                engine="matrix",
                opcode=opcode,
                reads=("acc",) if opcode != "GEMM_ZERO_LOCAL" else (),
                writes=("acc",),
                descriptor={
                    "common": {
                        "dst": {
                            "addr": destination,
                            "space": "l1",
                            "dtype": "int32",
                            "region_bytes": 128,
                        }
                    },
                    "matrix": {"m": 2, "n": 16, "k": 64},
                },
            )

        scheduled, stable_count, fallback_count = (
            compiler.l1_memory_scheduler._validate_local_psum_sequences(
                [
                    matrix_task(
                        "zero", "GEMM_ZERO_LOCAL", 0x1000
                    ),
                    matrix_task(
                        "hold", "GEMM_ACCUM_HOLD", 0x1200
                    ),
                    matrix_task(
                        "commit", "GEMM_ACCUM", 0x1200
                    ),
                ]
            )
        )
        self.assertEqual(stable_count, 0)
        self.assertEqual(fallback_count, 1)
        self.assertEqual(
            [task.opcode for task in scheduled],
            ["GEMM_ZERO", "GEMM_ACCUM", "GEMM_ACCUM"],
        )

    def test_relocatable_regions_and_aref_selectors_are_exported(
        self,
    ) -> None:
        result = compiler.compile_model_document(
            add_model(), compiler.TargetConfig()
        )
        self.assertEqual(result.runtime["axi_addr_bits"], 40)
        self.assertTrue(result.low_ir["target"]["relocatable_gaddr"])
        self.assertNotIn("gaddr_bases", result.low_ir["target"])
        for tensor in result.tensors.values():
            if tensor.ddr_offset is None:
                continue
            self.assertIn(
                tensor.ddr_region,
                compiler.DDR_REGION_SELECTORS,
            )
            self.assertLess(tensor.ddr_offset, 1 << 24)
            self.assertLessEqual(
                tensor.ddr_offset + tensor.storage_bytes,
                1 << 24,
            )

        header = model_artifacts.build_model_c_header(
            "relocatable", result
        ).decode("ascii")
        source = model_artifacts.build_model_c_source(
            "relocatable", result
        ).decode("ascii")
        _regions, _offsets, system_memory_bytes = (
            model_artifacts._region_layout(result)
        )
        self.assertIn(
            "#ifndef RELOCATABLE_MODEL_SYSTEM_MEMORY_BYTES",
            header,
        )
        self.assertIn(
            "#define RELOCATABLE_MODEL_SYSTEM_MEMORY_BYTES "
            f"{system_memory_bytes}u",
            header,
        )
        self.assertIn(
            "#define RELOCATABLE_MODEL_AXI_ADDR_BITS 40u", header
        )
        self.assertIn(
            "#define RELOCATABLE_MODEL_INPUT_BASE_SELECT 1u", header
        )
        self.assertIn(
            "#define RELOCATABLE_MODEL_WEIGHT_BASE_SELECT 2u", header
        )
        self.assertIn(
            "#define RELOCATABLE_MODEL_OUTPUT_BASE_SELECT 4u", header
        )
        self.assertIn("RELOCATABLE_MODEL_INPUT_BASE", source)
        commands = {
            item.name: item for item in result.assembled_operations
        }
        constant_load = next(
            operation
            for operation in result.assembled_operations
            if operation.name.startswith("__load_constant_")
        )
        constant_aref = (constant_load.payload >> 52) & 0x0FFFFFFF
        input_aref = (
            commands["__load_input_x"].payload >> 52
        ) & 0x0FFFFFFF
        output_aref = (
            commands["__store_output_y"].payload >> 24
        ) & 0x0FFFFFFF
        self.assertEqual((constant_aref >> 24) & 0x7, 2)
        self.assertEqual((input_aref >> 24) & 0x7, 1)
        self.assertEqual((output_aref >> 24) & 0x7, 4)
        self.assertNotEqual((constant_aref >> 24) & 0x7, 0)
        self.assertNotEqual((input_aref >> 24) & 0x7, 0)
        self.assertNotEqual((output_aref >> 24) & 0x7, 0)

    def test_relocatable_region_capacity_errors_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            compiler.ModelCompileError, r"at most 2\^24"
        ):
            compiler.compile_model_document(
                add_model(),
                compiler.TargetConfig(ddr_bytes=(1 << 24) + 1),
            )
        with self.assertRaisesRegex(
            compiler.ModelCompileError,
            "DDR region allocation",
        ):
            compiler.compile_model_document(
                add_model(),
                compiler.TargetConfig(ddr_bytes=4),
            )
        with self.assertRaisesRegex(
            compiler.ModelCompileError, "axi_addr_bits.*equal 40"
        ):
            compiler.compile_model_document(
                add_model(),
                compiler.TargetConfig(axi_addr_bits=48),
            )

    def test_model_artifact_rejects_24_bit_region_overrun(self) -> None:
        result = compiler.compile_model_document(
            add_model(), compiler.TargetConfig()
        )
        runtime = dict(result.runtime)
        runtime["inputs"] = [
            dict(result.runtime["inputs"][0], region_offset=1 << 24)
        ]
        invalid = replace(result, runtime=runtime)
        with self.assertRaisesRegex(ValueError, r"fit 24 bits"):
            model_artifacts.build_model_c_header("invalid", invalid)

    def test_model_artifact_rejects_selector_zero(self) -> None:
        result = compiler.compile_model_document(
            add_model(), compiler.TargetConfig()
        )
        runtime = dict(result.runtime)
        runtime["inputs"] = [
            dict(result.runtime["inputs"][0], base_select=0)
        ]
        invalid = replace(result, runtime=runtime)
        with self.assertRaisesRegex(ValueError, r"must be in 1..5"):
            model_artifacts.build_model_c_header("invalid", invalid)


if __name__ == "__main__":
    unittest.main()
