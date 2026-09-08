from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


COMPILER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPILER / "tvm_backend"))
sys.path.insert(0, str(COMPILER / "traditional"))

import npu_model_compiler
import tvm_relax_backend

try:
    import tvm
    from tvm import relax
    from tvm.relax.backend.contrib.transformer_npu import (
        FloatQuantizationError,
        extract_partition_descriptions,
        partition_for_transformer_npu,
        quantize_float_for_transformer_npu,
        set_artifact_callback,
    )

    TVM_IMPORT_ERROR: Exception | None = None
except (ImportError, OSError) as error:
    tvm = None
    relax = None
    FloatQuantizationError = ValueError
    extract_partition_descriptions = None
    partition_for_transformer_npu = None
    quantize_float_for_transformer_npu = None
    set_artifact_callback = None
    TVM_IMPORT_ERROR = error


@unittest.skipIf(
    tvm is None,
    f"TVM checkout is not importable: {TVM_IMPORT_ERROR}",
)
class TvmRelaxPartitionTests(unittest.TestCase):
    @staticmethod
    def _external_functions(mod) -> list:
        return [
            function
            for _, function in mod.functions.items()
            if getattr(function, "attrs", None) is not None
            and function.attrs.get("Codegen") == "transformer_npu"
        ]

    def test_saturating_add_and_relu_are_partitioned(
        self,
    ) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        left = relax.Var(
            "left",
            relax.TensorType((2, 8), "int8"),
        )
        right = relax.Var(
            "right",
            relax.TensorType((2, 8), "int8"),
        )
        with builder.function("main", [left, right]):
            with builder.dataflow():
                summed = builder.emit(relax.op.add(left, right))
                output = builder.emit(relax.op.nn.relu(summed))
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            ordinal = len(descriptions)
            return {
                "entry_symbol": f"test_npu_entry_{ordinal}",
                "artifact_key": f"test_npu_artifact_{ordinal}",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(builder.get())
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)

        selected = [
            node
            for description in descriptions
            for node in description["nodes"]
        ]
        self.assertEqual(
            [node["op"] for node in selected],
            ["relax.add", "relax.nn.relu"],
        )
        self.assertTrue(selected[0]["attrs"]["saturate_enable"])

    def test_partition_descriptions_can_be_consumed_without_codegen(
        self,
    ) -> None:
        assert relax is not None
        assert extract_partition_descriptions is not None
        assert partition_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        source = relax.Var(
            "source",
            relax.TensorType((1, 16), "int8"),
        )
        weight = relax.const(np.zeros((16, 8), dtype=np.int8))
        with builder.function("main", [source]):
            with builder.dataflow():
                output = builder.emit(
                    relax.op.matmul(source, weight, out_dtype="int32")
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        partitioned = partition_for_transformer_npu(builder.get())
        descriptions = extract_partition_descriptions(partitioned)
        self.assertEqual(len(descriptions), 1)
        self.assertEqual(
            [node["op"] for node in descriptions[0]["nodes"]],
            ["relax.matmul"],
        )
        self.assertEqual(descriptions[0]["inputs"][0]["shape"], [1, 16])
        self.assertEqual(
            descriptions[0]["constants"][0]["shape"], [16, 8]
        )

    def test_float_complex_call_remains_on_cpu(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        source = relax.Var(
            "source",
            relax.TensorType((2, 8), "float32"),
        )
        with builder.function("main", [source]):
            with builder.dataflow():
                output = builder.emit(relax.op.nn.softmax(source, axis=-1))
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        partitioned = partition_for_transformer_npu(builder.get())
        self.assertEqual(self._external_functions(partitioned), [])

    def test_calibrated_float_graph_is_quantized_and_partitioned(self) -> None:
        assert relax is not None
        assert quantize_float_for_transformer_npu is not None
        assert partition_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        source = relax.Var("source", relax.TensorType((64, 16), "float32"))
        weight = relax.const(np.ones((16, 16), dtype=np.float32))
        with builder.function("main", [source]):
            with builder.dataflow():
                projection = builder.emit(
                    relax.op.matmul(source, weight),
                    name_hint="projection",
                )
                activated = builder.emit(
                    relax.op.sigmoid(projection),
                    name_hint="activated",
                )
                activated = builder.emit_output(activated)
            builder.emit_func_output(activated)

        quantized = quantize_float_for_transformer_npu(
            builder.get(),
            {
                "format_version": 1,
                "tensors": {
                    "source": {"min": -4.0, "max": 4.0},
                    "projection": {"min": -256.0, "max": 256.0},
                },
            },
        )
        partitioned = partition_for_transformer_npu(quantized)
        external = self._external_functions(partitioned)
        self.assertEqual(len(external), 1)
        external_text = "\n".join(str(function) for function in external)
        self.assertIn("transformer_npu.qmatmul", external_text)
        self.assertIn("transformer_npu.qsigmoid", external_text)
        descriptions = extract_partition_descriptions(partitioned)
        self.assertEqual(len(descriptions), 1)
        self.assertEqual(
            [node["composite"] for node in descriptions[0]["nodes"]],
            [
                "transformer_npu.matmul",
                "transformer_npu.qrequant",
                "transformer_npu.qsigmoid",
            ],
        )
        result = tvm_relax_backend.compile_relax_function(
            descriptions[0],
            npu_model_compiler.TargetConfig(direct_array_enable=False),
        )
        pipeline = [
            operation.engine
            for operation in result.assembled_operations
            if operation.engine in ("matrix", "complex")
        ]
        self.assertEqual(
            pipeline,
            ["matrix", "complex", "matrix", "complex", "complex", "complex"],
        )
        self.assertEqual(
            result.runtime["instruction_schedule"]
            ["matrix_complex_dependency_edges"],
            2,
        )

    def test_float_quantization_requires_calibrated_runtime_values(self) -> None:
        assert relax is not None
        assert quantize_float_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        source = relax.Var("source", relax.TensorType((2, 8), "float32"))
        with builder.function("main", [source]):
            with builder.dataflow():
                output = builder.emit(
                    relax.op.nn.gelu(source), name_hint="gelu_output"
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        with self.assertRaisesRegex(
            FloatQuantizationError,
            "missing calibration parameters for tensor 'source'",
        ):
            quantize_float_for_transformer_npu(
                builder.get(), {"format_version": 1, "tensors": {}}
            )

    def test_float_relu_uses_zero_centered_integer_encoding(self) -> None:
        assert relax is not None
        assert quantize_float_for_transformer_npu is not None
        assert partition_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        source = relax.Var("source", relax.TensorType((2, 8), "float32"))
        with builder.function("main", [source]):
            with builder.dataflow():
                output = builder.emit(
                    relax.op.nn.relu(source), name_hint="relu_output"
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        quantized = quantize_float_for_transformer_npu(
            builder.get(),
            {
                "format_version": 1,
                "tensors": {
                    "source": {"scale": 0.25, "zero_point": 7},
                },
            },
        )
        self.assertNotIn('R.const(7, "int32")', str(quantized))
        partitioned = partition_for_transformer_npu(quantized)
        external = self._external_functions(partitioned)
        self.assertEqual(len(external), 1)
        self.assertIn("transformer_npu.relu", str(external[0]))

    def test_qdq_add_is_partitioned_with_fixed_point_parameters(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        left = relax.Var("left", relax.TensorType((2, 8), "int8"))
        right = relax.Var("right", relax.TensorType((8,), "int8"))
        scale0 = relax.const(np.asarray(0.5, dtype=np.float32))
        zero0 = relax.const(np.asarray(3, dtype=np.int32))
        scale1 = relax.const(np.asarray(0.25, dtype=np.float32))
        zero1 = relax.const(np.asarray(1, dtype=np.int32))
        output_scale = relax.const(np.asarray(1.0, dtype=np.float32))
        output_zero = relax.const(np.asarray(0, dtype=np.int32))
        with builder.function("main", [left, right]):
            with builder.dataflow():
                left_f32 = builder.emit(
                    relax.op.dequantize(left, scale0, zero0, axis=0)
                )
                right_f32 = builder.emit(
                    relax.op.dequantize(right, scale1, zero1, axis=0)
                )
                summed = builder.emit(relax.op.add(left_f32, right_f32))
                output = builder.emit(
                    relax.op.quantize(
                        summed,
                        output_scale,
                        output_zero,
                        axis=0,
                        out_dtype="int8",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            return {
                "entry_symbol": "test_qdq_add_entry",
                "artifact_key": "test_qdq_add_artifact",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(builder.get())
        self.assertEqual(len(self._external_functions(partitioned)), 1)
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)

        self.assertEqual(len(descriptions), 1)
        node = descriptions[0]["nodes"][0]
        self.assertEqual(node["composite"], "transformer_npu.qadd")
        self.assertEqual(node["inputs"], ["left", "right"])
        self.assertEqual(
            node["attrs"],
            {
                "input0_scale": 0.5,
                "input0_zero_point": 3,
                "input1_scale": 0.25,
                "input1_zero_point": 1,
                "output_scale": 1.0,
                "output_zero_point": 0,
                "activation_min": -128,
                "activation_max": 127,
            },
        )

    def test_qdq_matmul_is_partitioned_as_matrix_and_requantize(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        left = relax.Var("left", relax.TensorType((2, 4), "int8"))
        right = relax.const(
            np.asarray(
                [[1, 2, 3], [4, -5, 6], [7, 8, 9], [-10, 11, 12]],
                dtype=np.int8,
            )
        )
        with builder.function("main", [left]):
            with builder.dataflow():
                left_f32 = builder.emit(
                    relax.op.dequantize(
                        left,
                        relax.const(np.float32(0.02)),
                        relax.const(np.int32(0)),
                        axis=0,
                    )
                )
                right_f32 = builder.emit(
                    relax.op.dequantize(
                        right,
                        relax.const(np.float32(0.03)),
                        relax.const(np.int32(0)),
                        axis=0,
                    )
                )
                accumulator = builder.emit(relax.op.matmul(left_f32, right_f32))
                output = builder.emit(
                    relax.op.quantize(
                        accumulator,
                        relax.const(np.float32(0.01)),
                        relax.const(np.int32(-3)),
                        axis=0,
                        out_dtype="int8",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            return {
                "entry_symbol": "test_qdq_matmul_entry",
                "artifact_key": "test_qdq_matmul_artifact",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(builder.get())
        self.assertEqual(len(self._external_functions(partitioned)), 1)
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)

        self.assertEqual(len(descriptions), 1)
        nodes = descriptions[0]["nodes"]
        self.assertEqual(
            [node["composite"] for node in nodes],
            ["transformer_npu.matmul", "transformer_npu.qrequant"],
        )
        self.assertEqual(nodes[0]["outputs"][0]["dtype"], "int32")
        self.assertEqual(nodes[1]["inputs"], [nodes[0]["name"]])
        self.assertAlmostEqual(nodes[1]["attrs"]["accumulator_scale"], 0.0006)
        self.assertEqual(nodes[1]["attrs"]["output_zero_point"], -3)

    def test_integer_tflite_add_reaches_qadd_partition(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        try:
            import flatbuffers
            import tflite.Model
            from tvm.relax.frontend.tflite import from_tflite
        except ImportError as error:
            self.skipTest(f"TensorFlow Lite dependencies are unavailable: {error}")

        def schema_module(name):
            return __import__(f"tflite.{name}", fromlist=[name])

        add_options = schema_module("AddOptions")
        buffer_schema = schema_module("Buffer")
        model_schema = schema_module("Model")
        operator_schema = schema_module("Operator")
        operator_code_schema = schema_module("OperatorCode")
        quant_schema = schema_module("QuantizationParameters")
        subgraph_schema = schema_module("SubGraph")
        tensor_schema = schema_module("Tensor")
        activation_type = schema_module("ActivationFunctionType").ActivationFunctionType
        builtin_operator = schema_module("BuiltinOperator").BuiltinOperator
        builtin_options = schema_module("BuiltinOptions").BuiltinOptions
        tensor_type = schema_module("TensorType").TensorType

        def int32_vector(builder, start, values):
            start(builder, len(values))
            for value in reversed(values):
                builder.PrependInt32(value)
            return builder.EndVector()

        def int64_vector(builder, start, values):
            start(builder, len(values))
            for value in reversed(values):
                builder.PrependInt64(value)
            return builder.EndVector()

        def float_vector(builder, start, values):
            start(builder, len(values))
            for value in reversed(values):
                builder.PrependFloat32(value)
            return builder.EndVector()

        def offset_vector(builder, start, values):
            start(builder, len(values))
            for value in reversed(values):
                builder.PrependUOffsetTRelative(value)
            return builder.EndVector()

        def quant_params(builder, scale, zero_point):
            scales = float_vector(
                builder,
                quant_schema.QuantizationParametersStartScaleVector,
                [scale],
            )
            zero_points = int64_vector(
                builder,
                quant_schema.QuantizationParametersStartZeroPointVector,
                [zero_point],
            )
            quant_schema.QuantizationParametersStart(builder)
            quant_schema.QuantizationParametersAddScale(builder, scales)
            quant_schema.QuantizationParametersAddZeroPoint(builder, zero_points)
            quant_schema.QuantizationParametersAddQuantizedDimension(builder, 0)
            return quant_schema.QuantizationParametersEnd(builder)

        def tensor(builder, shape, parameters):
            shape_vector = int32_vector(
                builder, tensor_schema.TensorStartShapeVector, shape
            )
            tensor_schema.TensorStart(builder)
            tensor_schema.TensorAddBuffer(builder, 0)
            tensor_schema.TensorAddHasRank(builder, True)
            tensor_schema.TensorAddShape(builder, shape_vector)
            tensor_schema.TensorAddQuantization(builder, parameters)
            tensor_schema.TensorAddType(builder, tensor_type.INT8)
            return tensor_schema.TensorEnd(builder)

        builder = flatbuffers.Builder(1024)
        left_tensor = tensor(builder, [2, 8], quant_params(builder, 0.5, 3))
        right_tensor = tensor(builder, [8], quant_params(builder, 0.25, 1))
        output_tensor = tensor(builder, [2, 8], quant_params(builder, 1.0, 0))
        add_options.AddOptionsStart(builder)
        add_options.AddOptionsAddFusedActivationFunction(
            builder, activation_type.RELU6
        )
        options = add_options.AddOptionsEnd(builder)
        operator_inputs = int32_vector(
            builder, operator_schema.OperatorStartInputsVector, [0, 1]
        )
        operator_outputs = int32_vector(
            builder, operator_schema.OperatorStartOutputsVector, [2]
        )
        operator_schema.OperatorStart(builder)
        operator_schema.OperatorAddOpcodeIndex(builder, 0)
        operator_schema.OperatorAddInputs(builder, operator_inputs)
        operator_schema.OperatorAddOutputs(builder, operator_outputs)
        operator_schema.OperatorAddBuiltinOptionsType(
            builder, builtin_options.AddOptions
        )
        operator_schema.OperatorAddBuiltinOptions(builder, options)
        add_operator = operator_schema.OperatorEnd(builder)
        tensors = offset_vector(
            builder,
            subgraph_schema.SubGraphStartTensorsVector,
            [left_tensor, right_tensor, output_tensor],
        )
        operators = offset_vector(
            builder,
            subgraph_schema.SubGraphStartOperatorsVector,
            [add_operator],
        )
        inputs = int32_vector(
            builder, subgraph_schema.SubGraphStartInputsVector, [0, 1]
        )
        outputs = int32_vector(
            builder, subgraph_schema.SubGraphStartOutputsVector, [2]
        )
        subgraph_schema.SubGraphStart(builder)
        subgraph_schema.SubGraphAddTensors(builder, tensors)
        subgraph_schema.SubGraphAddOperators(builder, operators)
        subgraph_schema.SubGraphAddInputs(builder, inputs)
        subgraph_schema.SubGraphAddOutputs(builder, outputs)
        subgraph = subgraph_schema.SubGraphEnd(builder)
        operator_code_schema.OperatorCodeStart(builder)
        operator_code_schema.OperatorCodeAddDeprecatedBuiltinCode(
            builder, builtin_operator.ADD
        )
        operator_code_schema.OperatorCodeAddBuiltinCode(
            builder, builtin_operator.ADD
        )
        operator_code_schema.OperatorCodeAddVersion(builder, 1)
        operator_code = operator_code_schema.OperatorCodeEnd(builder)
        buffer_schema.BufferStart(builder)
        empty_buffer = buffer_schema.BufferEnd(builder)
        model_buffers = offset_vector(
            builder, model_schema.ModelStartBuffersVector, [empty_buffer]
        )
        model_opcodes = offset_vector(
            builder, model_schema.ModelStartOperatorCodesVector, [operator_code]
        )
        model_subgraphs = offset_vector(
            builder, model_schema.ModelStartSubgraphsVector, [subgraph]
        )
        model_schema.ModelStart(builder)
        model_schema.ModelAddBuffers(builder, model_buffers)
        model_schema.ModelAddSubgraphs(builder, model_subgraphs)
        model_schema.ModelAddOperatorCodes(builder, model_opcodes)
        model_schema.ModelAddVersion(builder, 3)
        model = model_schema.ModelEnd(builder)
        builder.Finish(model, b"TFL3")
        model_buffer = bytes(builder.Output())
        model_type = getattr(tflite.Model, "Model", tflite.Model)
        relax_module = from_tflite(
            model_type.GetRootAsModel(model_buffer, 0)
        )

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            return {
                "entry_symbol": "test_tflite_qadd_entry",
                "artifact_key": "test_tflite_qadd_artifact",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(relax_module)
        self.assertEqual(len(self._external_functions(partitioned)), 1)
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)
        self.assertEqual(len(descriptions), 1)
        self.assertEqual(
            descriptions[0]["nodes"][0]["composite"],
            "transformer_npu.qadd",
        )

    def test_qdq_mul_is_partitioned_with_tflite_parameters(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        left = relax.Var("left", relax.TensorType((2, 8), "int8"))
        right = relax.Var("right", relax.TensorType((1,), "int8"))
        with builder.function("main", [left, right]):
            with builder.dataflow():
                left_f32 = builder.emit(
                    relax.op.dequantize(
                        left,
                        relax.const(np.float32(0.3)),
                        relax.const(np.int32(-3)),
                        axis=0,
                    )
                )
                right_f32 = builder.emit(
                    relax.op.dequantize(
                        right,
                        relax.const(np.float32(0.25)),
                        relax.const(np.int32(5)),
                        axis=0,
                    )
                )
                product = builder.emit(
                    relax.op.multiply(left_f32, right_f32)
                )
                output = builder.emit(
                    relax.op.quantize(
                        product,
                        relax.const(np.float32(0.05)),
                        relax.const(np.int32(-7)),
                        axis=0,
                        out_dtype="int8",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            return {
                "entry_symbol": "test_qdq_mul_entry",
                "artifact_key": "test_qdq_mul_artifact",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(builder.get())
        self.assertEqual(len(self._external_functions(partitioned)), 1)
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)

        node = descriptions[0]["nodes"][0]
        self.assertEqual(node["composite"], "transformer_npu.qmul")
        self.assertEqual(node["inputs"], ["left", "right"])
        self.assertEqual(node["attrs"]["input0_scale"], np.float32(0.3))
        self.assertEqual(node["attrs"]["output_zero_point"], -7)

    def test_qdq_add_with_clip_is_selected_as_one_partition(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        left = relax.Var("left", relax.TensorType((8,), "int8"))
        right = relax.Var("right", relax.TensorType((8,), "int8"))
        with builder.function("main", [left, right]):
            with builder.dataflow():
                left_f32 = builder.emit(
                    relax.op.dequantize(
                        left,
                        relax.const(np.float32(0.5)),
                        relax.const(np.int32(3)),
                        axis=0,
                    )
                )
                right_f32 = builder.emit(
                    relax.op.dequantize(
                        right,
                        relax.const(np.float32(0.25)),
                        relax.const(np.int32(1)),
                        axis=0,
                    )
                )
                summed = builder.emit(relax.op.add(left_f32, right_f32))
                clipped = builder.emit(relax.op.clip(summed, 0.0, 6.0))
                output = builder.emit(
                    relax.op.quantize(
                        clipped,
                        relax.const(np.float32(1.0)),
                        relax.const(np.int32(0)),
                        axis=0,
                        out_dtype="int8",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        partitioned = partition_for_transformer_npu(builder.get())
        external = self._external_functions(partitioned)
        self.assertEqual(len(external), 1)
        self.assertIn("transformer_npu.qadd_clip", str(external[0]))

    def test_qdq_sigmoid_is_selected_as_one_partition(self) -> None:
        assert relax is not None
        assert quantize_float_for_transformer_npu is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        source = relax.Var("source", relax.TensorType((2, 8), "int8"))
        with builder.function("main", [source]):
            with builder.dataflow():
                dequantized = builder.emit(
                    relax.op.dequantize(
                        source,
                        relax.const(np.float32(0.3)),
                        relax.const(np.int32(-7)),
                        axis=0,
                    )
                )
                activated = builder.emit(relax.op.sigmoid(dequantized))
                output = builder.emit(
                    relax.op.quantize(
                        activated,
                        relax.const(np.float32(1.0 / 256.0)),
                        relax.const(np.int32(-128)),
                        axis=0,
                        out_dtype="int8",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            return {
                "entry_symbol": "test_qdq_sigmoid_entry",
                "artifact_key": "test_qdq_sigmoid_artifact",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        quantized = quantize_float_for_transformer_npu(
            builder.get(), {"format_version": 1, "tensors": {}}
        )
        partitioned = partition_for_transformer_npu(quantized)
        external = self._external_functions(partitioned)
        self.assertEqual(len(external), 1)
        self.assertIn("transformer_npu.qsigmoid", str(external[0]))
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)
        self.assertEqual(len(descriptions), 1)
        node = descriptions[0]["nodes"][0]
        self.assertEqual(node["composite"], "transformer_npu.qsigmoid")
        self.assertEqual(node["inputs"], ["source"])
        self.assertEqual(node["attrs"]["input_zero_point"], -7)
        self.assertEqual(node["attrs"]["output_zero_point"], -128)

    def test_qdq_softmax_is_selected_as_one_partition(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        source = relax.Var("source", relax.TensorType((2, 8), "int8"))
        with builder.function("main", [source]):
            with builder.dataflow():
                dequantized = builder.emit(
                    relax.op.dequantize(
                        source,
                        relax.const(np.float32(0.3)),
                        relax.const(np.int32(-7)),
                        axis=0,
                    )
                )
                probabilities = builder.emit(
                    relax.op.nn.softmax(dequantized, axis=-1)
                )
                output = builder.emit(
                    relax.op.quantize(
                        probabilities,
                        relax.const(np.float32(1.0 / 256.0)),
                        relax.const(np.int32(-128)),
                        axis=0,
                        out_dtype="int8",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            return {
                "entry_symbol": "test_qdq_softmax_entry",
                "artifact_key": "test_qdq_softmax_artifact",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(builder.get())
        external = self._external_functions(partitioned)
        self.assertEqual(len(external), 1)
        self.assertIn("transformer_npu.qsoftmax", str(external[0]))
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)
        self.assertEqual(len(descriptions), 1)
        node = descriptions[0]["nodes"][0]
        self.assertEqual(node["composite"], "transformer_npu.qsoftmax")
        self.assertEqual(node["inputs"], ["source"])
        self.assertEqual(node["attrs"]["axis"], -1)
        self.assertEqual(node["attrs"]["input_zero_point"], -7)
        self.assertEqual(node["attrs"]["output_zero_point"], -128)

    def test_qdq_rmsnorm_is_selected_as_one_partition(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        source = relax.Var("source", relax.TensorType((2, 8), "int8"))
        gamma = relax.const(np.full((8,), 4, dtype=np.int8))
        with builder.function("main", [source]):
            with builder.dataflow():
                dequantized_source = builder.emit(
                    relax.op.dequantize(
                        source,
                        relax.const(np.float32(0.25)),
                        relax.const(np.int32(5)),
                        axis=0,
                    )
                )
                dequantized_gamma = builder.emit(
                    relax.op.dequantize(
                        gamma,
                        relax.const(np.float32(0.125)),
                        relax.const(np.int32(3)),
                        axis=0,
                    )
                )
                normalized = builder.emit(
                    relax.op.nn.rms_norm(
                        dequantized_source,
                        dequantized_gamma,
                        axes=-1,
                        epsilon=2.5e-5,
                    )
                )
                output = builder.emit(
                    relax.op.quantize(
                        normalized,
                        relax.const(np.float32(0.125)),
                        relax.const(np.int32(-4)),
                        axis=0,
                        out_dtype="int8",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            return {
                "entry_symbol": "test_qdq_rmsnorm_entry",
                "artifact_key": "test_qdq_rmsnorm_artifact",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(builder.get())
        external = self._external_functions(partitioned)
        self.assertEqual(len(external), 1)
        self.assertIn("transformer_npu.qrmsnorm", str(external[0]))
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)
        self.assertEqual(len(descriptions), 1)
        node = descriptions[0]["nodes"][0]
        self.assertEqual(node["composite"], "transformer_npu.qrmsnorm")
        self.assertEqual(node["inputs"][0], "source")
        self.assertEqual(node["attrs"]["axes"], [-1])
        self.assertEqual(node["attrs"]["epsilon"], 2.5e-5)
        self.assertEqual(node["attrs"]["input_zero_point"], 5)
        self.assertEqual(node["attrs"]["gamma_zero_point"], 3)
        self.assertEqual(node["attrs"]["output_zero_point"], -4)

    def test_lfm_width_qdq_rmsnorm_uses_staged_npu_slices(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert extract_partition_descriptions is not None
        builder = relax.BlockBuilder()
        source = relax.Var("source", relax.TensorType((1, 1024), "int8"))
        gamma = relax.const(np.full((1024,), 4, dtype=np.int8))
        with builder.function("main", [source]):
            with builder.dataflow():
                dequantized_source = builder.emit(
                    relax.op.dequantize(
                        source,
                        relax.const(np.float32(0.25)),
                        relax.const(np.int32(0)),
                        axis=-1,
                    )
                )
                dequantized_gamma = builder.emit(
                    relax.op.dequantize(
                        gamma,
                        relax.const(np.float32(0.125)),
                        relax.const(np.int32(0)),
                        axis=-1,
                    )
                )
                normalized = builder.emit(
                    relax.op.nn.rms_norm(
                        dequantized_source,
                        dequantized_gamma,
                        axes=-1,
                        epsilon=1.0e-5,
                    )
                )
                output = builder.emit(
                    relax.op.quantize(
                        normalized,
                        relax.const(np.float32(0.125)),
                        relax.const(np.int32(0)),
                        axis=-1,
                        out_dtype="int8",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        partitioned = partition_for_transformer_npu(builder.get())
        external = self._external_functions(partitioned)
        self.assertEqual(len(external), 1)
        self.assertIn("transformer_npu.qrmsnorm", str(external[0]))
        descriptions = extract_partition_descriptions(partitioned)
        self.assertEqual(len(descriptions), 1)
        result = tvm_relax_backend.compile_relax_function(descriptions[0])
        norm_slices = [
            task for task in result.tasks if task.opcode == "NORM"
        ]
        self.assertEqual(len(norm_slices), 8)
        self.assertEqual(
            [task.descriptor["complex"]["slice_role"] for task in norm_slices],
            [
                "reduce0_partial",
                "reduce0_partial",
                "reduce0_partial",
                "reduce0_final",
                "output_partial",
                "output_partial",
                "output_partial",
                "output_final",
            ],
        )

    def test_qdq_layernorm_is_selected_as_one_partition(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        source = relax.Var("source", relax.TensorType((2, 8), "int16"))
        gamma = relax.const(np.full((8,), 10, dtype=np.int16))
        beta = relax.const(np.full((8,), -3, dtype=np.int16))
        with builder.function("main", [source]):
            with builder.dataflow():
                dequantized_source = builder.emit(
                    relax.op.dequantize(
                        source,
                        relax.const(np.float32(0.2)),
                        relax.const(np.int32(7)),
                        axis=0,
                    )
                )
                dequantized_gamma = builder.emit(
                    relax.op.dequantize(
                        gamma,
                        relax.const(np.float32(0.05)),
                        relax.const(np.int32(2)),
                        axis=0,
                    )
                )
                dequantized_beta = builder.emit(
                    relax.op.dequantize(
                        beta,
                        relax.const(np.float32(0.125)),
                        relax.const(np.int32(-1)),
                        axis=0,
                    )
                )
                normalized = builder.emit(
                    relax.op.nn.layer_norm(
                        dequantized_source,
                        dequantized_gamma,
                        dequantized_beta,
                        axes=-1,
                        epsilon=3.0e-5,
                    )
                )
                output = builder.emit(
                    relax.op.quantize(
                        normalized,
                        relax.const(np.float32(0.25)),
                        relax.const(np.int32(-5)),
                        axis=0,
                        out_dtype="int16",
                    )
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            return {
                "entry_symbol": "test_qdq_layernorm_entry",
                "artifact_key": "test_qdq_layernorm_artifact",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(builder.get())
        external = self._external_functions(partitioned)
        self.assertEqual(len(external), 1)
        self.assertIn("transformer_npu.qlayernorm", str(external[0]))
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)
        self.assertEqual(len(descriptions), 1)
        node = descriptions[0]["nodes"][0]
        self.assertEqual(node["composite"], "transformer_npu.qlayernorm")
        self.assertEqual(node["inputs"][0], "source")
        self.assertEqual(node["attrs"]["axes"], [-1])
        self.assertEqual(node["attrs"]["epsilon"], 3.0e-5)
        self.assertEqual(node["attrs"]["input_zero_point"], 7)
        self.assertEqual(node["attrs"]["gamma_zero_point"], 2)
        self.assertEqual(node["attrs"]["beta_zero_point"], -1)
        self.assertEqual(node["attrs"]["output_zero_point"], -5)

    def test_narrowing_matmul_remains_on_cpu(self) -> None:
        assert tvm is not None
        assert relax is not None
        assert partition_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        source = relax.Var(
            "source",
            relax.TensorType((2, 4), "int8"),
        )
        weight = relax.const(
            np.asarray([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.int8)
        )
        with builder.function("main", [source]):
            with builder.dataflow():
                output = builder.emit(
                    relax.op.matmul(source, weight, out_dtype="int8")
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        partitioned = partition_for_transformer_npu(builder.get())
        self.assertEqual(self._external_functions(partitioned), [])


if __name__ == "__main__":
    unittest.main()
