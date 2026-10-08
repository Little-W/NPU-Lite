"""Keep Vector multiply admission consistent with the shared physical PE."""
import importlib.util
import sys
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "npu_assembler", Path(__file__).resolve().parents[1] / "traditional" / "npu_assembler.py")
assert SPEC is not None and SPEC.loader is not None
npu_assembler = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = npu_assembler
SPEC.loader.exec_module(npu_assembler)


class VectorMultiplyDtypeContractTest(unittest.TestCase):
    def encode(self, opcode, dtype):
        tensors = {
            "a": {"space": "l1", "dtype": dtype, "addr": 256},
            "b": {"space": "l1", "dtype": dtype, "addr": 512},
            "c": {"space": "l1", "dtype": "int32", "addr": 768},
            "y": {"space": "l1", "dtype": "int32" if opcode in ("MUL", "FMA") else dtype,
                  "addr": 1024},
        }
        common = {"src0": "a", "dst": "y"}
        if opcode in ("MUL", "FMA"):
            common["src1"] = "b"
        if opcode == "FMA":
            common["src2"] = "c"
        return npu_assembler.encode_vector_payload(
            opcode, common, {"rows": 1, "length": 4}, tensors, "Vector contract")

    def test_unsupported_multiply_widths(self):
        for opcode in ("MUL", "FMA"):
            for dtype in ("int4", "int32"):
                with self.subTest(opcode=opcode, dtype=dtype):
                    with self.assertRaisesRegex(npu_assembler.CompileError, "INT8/INT16"):
                        self.encode(opcode, dtype)

    def test_supported_multiply_widths(self):
        for opcode in ("MUL", "FMA"):
            for dtype in ("int8", "int16"):
                with self.subTest(opcode=opcode, dtype=dtype):
                    _, encoded_dtype = self.encode(opcode, dtype)
                    self.assertEqual(encoded_dtype, npu_assembler.DTYPE_CODES[dtype])

    def test_int4_non_multiply_alu_remains_supported(self):
        _, dtype = self.encode("RELU", "int4")
        self.assertEqual(dtype, npu_assembler.DTYPE_CODES["int4"])


if __name__ == "__main__":
    unittest.main()
