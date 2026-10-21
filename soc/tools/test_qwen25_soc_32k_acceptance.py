from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from soc.tools.qwen25_soc_32k_acceptance import check_32k


def _package(path: Path, magic: bytes, version: int, positions: int, capacity: int, flags: int) -> None:
    header = bytearray(256)
    record_bytes = 256 if magic == b"Q25FUL2\0" else 64
    struct.pack_into("<8s4I", header, 0, magic, version, 256, record_bytes, positions)
    struct.pack_into("<I", header, 28, capacity)
    struct.pack_into("<I", header, 64, flags)
    if magic != b"Q25FUL2\0":
        path.write_bytes(header)
        return
    descriptor = bytearray(256)
    struct.pack_into("<8s3I", descriptor, 0, b"Q25CTX2\0", 2, 256, 7)
    struct.pack_into("<I", descriptor, 36, capacity)
    struct.pack_into("<I", descriptor, 44, 1)
    struct.pack_into("<I", descriptor, 48, 1)
    struct.pack_into("<I", descriptor, 52, 2)
    struct.pack_into("<Q", descriptor, 64, 512)
    struct.pack_into("<Q", descriptor, 72, 32)
    patch_low = 0x00C025A7 | (15 << 32) | (512 << 48)
    patch_high = (53 << 58) | (0x02 << 16)
    online_high = 49 << 58
    commands = struct.pack("<QQQQ", patch_low, patch_high, 0, online_high)
    total = 512 + len(commands)
    struct.pack_into("<Q", header, 72, total)
    struct.pack_into("<Q", header, 80, 256)
    struct.pack_into("<Q", header, 88, 512)
    path.write_bytes(header + descriptor + commands)


def _runtime_manifest(
    package: Path, *, structural_only: bool = False, fail_closed_at: str | None = None
) -> None:
    import json

    (package.parent / "manifest.json").write_text(
        json.dumps(
            {
                "structural_compile_only": structural_only,
                "whole_token_executable": not structural_only,
                "release_sampling_executable": not structural_only,
                "fail_closed_at": fail_closed_at,
            }
        ),
        encoding="utf-8",
    )


class Qwen25Soc32KAcceptanceTest(unittest.TestCase):
    def _rtl(self, root: Path, *, complete: bool) -> Path:
        complex_root = root / "engines" / "complex"
        complex_root.mkdir(parents=True)
        controller = """
        function automatic logic opcode_known(input logic [7:0] opcode);
          return opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV;
        endfunction
        function automatic logic function_matches(input logic [7:0] opcode,
                                                  input logic [31:0] value);
          case (opcode)
            NPU_COMPLEX_ONLINE_SOFTMAX_PV: return value == 23;
            default: return 1'b0;
          endcase
        endfunction
        """
        engine = "wire online_softmax_pv_route = 1'b1;" if complete else ""
        implementation = (
            "module npu_complex_online_softmax_pv; endmodule" if complete else ""
        )
        (complex_root / "npu_complex_controller.sv").write_text(controller, encoding="utf-8")
        (complex_root / "npu_complex_engine.sv").write_text(engine, encoding="utf-8")
        if complete:
            (complex_root / "npu_complex_online_softmax_pv.sv").write_text(
                implementation, encoding="utf-8"
            )
        return root

    def test_split_controller_and_stream_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "q25ful2.bin"
            _package(package, b"Q25FUL2\0", 2, 1, 32768, 14)
            _runtime_manifest(package)
            rtl = self._rtl(root / "rtl", complete=True)
            complex_root = rtl / "engines" / "complex"
            (complex_root / "control").mkdir()
            (complex_root / "descriptor").mkdir()
            (complex_root / "streams").mkdir()
            old = complex_root / "npu_complex_controller.sv"
            old.rename(complex_root / "control" / "npu_complex_controller_pkg.sv")
            (complex_root / "control" / "npu_complex_controller.sv").write_text(
                "module npu_complex_controller; npu_complex_descriptor_validation u_validation(); endmodule"
            )
            validation = complex_root / "descriptor" / "npu_complex_descriptor_validation.sv"
            validation.write_text("opcode_known(req_i.opcode); function_matches(req_i.opcode);")
            (complex_root / "npu_complex_online_softmax_pv.sv").rename(
                complex_root / "streams" / "npu_complex_online_softmax_pv.sv"
            )
            self.assertTrue(check_32k(package, rtl, 32768)["ready"])
            validation.unlink()
            self.assertFalse(check_32k(package, rtl, 32768)["ready"])

    def test_missing_package_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = check_32k(root / "missing.bin", root / "rtl", 32768)
            self.assertFalse(result["ready"])
            self.assertIn("package is missing", result["blocking_reasons"][0])

    def test_position_specialized_q25ful1_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "q25ful1.bin"
            _package(package, b"Q25FUL1\0", 1, 32768, 32768, 1)
            result = check_32k(package, root / "rtl", 32768)
            self.assertFalse(result["ready"])
            self.assertFalse(result["checks"]["reusable_package"])

    def test_reusable_package_still_requires_rtl(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "q25ful2.bin"
            _package(package, b"Q25FUL2\0", 2, 1, 32768, 14)
            result = check_32k(package, root / "rtl", 32768)
            self.assertFalse(result["ready"])
            self.assertTrue(result["checks"]["reusable_package"])
            self.assertFalse(result["checks"]["rtl_online_softmax_pv"])

    def test_complete_contract_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "q25ful2.bin"
            _package(package, b"Q25FUL2\0", 2, 1, 32768, 14)
            _runtime_manifest(package)
            result = check_32k(package, self._rtl(root / "rtl", complete=True), 32768)
            self.assertTrue(result["ready"])
            self.assertEqual(result["blocking_reasons"], [])

    def test_structural_only_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "q25ful2.bin"
            _package(package, b"Q25FUL2\0", 2, 1, 32768, 14)
            _runtime_manifest(
                package,
                structural_only=True,
                fail_closed_at="full_24_layer_cmodel_numeric_validation",
            )
            result = check_32k(package, self._rtl(root / "rtl", complete=True), 32768)
            self.assertFalse(result["ready"])
            self.assertFalse(result["checks"]["long_dialogue_image"])
            self.assertIn("structural-compile-only", result["blocking_reasons"][-1])


if __name__ == "__main__":
    unittest.main()
