from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).with_name("npu_target_budget.py")


def _write_minimal_qnpuaot(path: Path, *, w4_bytes: int, scale_bytes: int) -> None:
    header = bytearray(192)
    header[0:8] = b"QNPUAOT\0"
    struct.pack_into("<I", header, 96, 2)  # tensor count
    struct.pack_into("<Q", header, 112, 192)  # tensor table offset

    def _record(name: str, kind: int, size: int) -> bytes:
        rec = bytearray(112)
        raw = name.encode("utf-8")
        rec[: len(raw)] = raw
        struct.pack_into("<I", rec, 72, kind)
        struct.pack_into("<Q", rec, 104, size)
        return bytes(rec)

    payload = (
        bytes(header)
        + _record("layer0.q_proj.weight", 7, w4_bytes)
        + _record("layer0.q_proj:scale", 1, scale_bytes)
    )
    path.write_bytes(payload)


class NpuTargetBudgetTests(unittest.TestCase):
    def test_kv_bits_4_is_supported_and_halves_kv_8_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg = Path(tmpdir) / "dummy.qnpuaot"
            _write_minimal_qnpuaot(pkg, w4_bytes=1024, scale_bytes=256)

            def _run(kv_bits: int) -> dict:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT_PATH),
                        "--package",
                        str(pkg),
                        "--kv-bits",
                        str(kv_bits),
                        "--context",
                        "1024",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return json.loads(proc.stdout)

            res4 = _run(4)
            res8 = _run(8)

        entry4 = res4["ddr_lower_bound"][0]
        entry8 = res8["ddr_lower_bound"][0]
        self.assertEqual(entry4["kv_storage_bits"], 4)
        self.assertEqual(entry4["weight_profile_read_bytes"], 1280)
        # 24 layers * 2 (K,V) * 2 kv_heads * 64 head_dim * 4 bits // 8 = 3072 B/token
        self.assertEqual(entry4["kv_history_read_bytes"], 1024 * 3072)
        self.assertEqual(entry4["kv_history_read_bytes"] * 2, entry8["kv_history_read_bytes"])

    def test_invalid_kv_bits_rejected(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--kv-bits", "6"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
