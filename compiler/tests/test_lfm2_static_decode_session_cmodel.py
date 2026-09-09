"""Regression gate for the persistent LFM2 static-decode CModel session.

The full LFM2 package is deliberately opt-in elsewhere.  This test keeps the
session runner fast by using three one-command position images: it proves that
the state initializer runs once, prompt IDs are consumed in order, and the
last prompt result is fed back into the following position without rebuilding
the CModel, L1, or DDR image.
"""

from __future__ import annotations

import os
import select
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import sys

sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import npu_assembler


class LFM2StaticDecodeSessionCModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = shutil.which("cc")
        cls.make = shutil.which("make")
        if cls.cc is None or cls.make is None:
            raise unittest.SkipTest("C compiler or make is unavailable")
        cls.cmodel = ROOT.parent / "cmodel"
        cls.library = cls.cmodel / "build/libnpu_cmodel.a"
        subprocess.run(
            [cls.make, "-C", str(cls.cmodel), str(cls.library.relative_to(cls.cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )

    def _build_runner(self, directory: Path) -> Path:
        runner = directory / "lfm2_static_decode_session_cmodel_runner"
        subprocess.run(
            [
                self.cc,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-I",
                str(self.cmodel / "include"),
                str(ROOT / "tests/lfm2_static_decode_session_cmodel_runner.c"),
                str(self.library),
                "-lm",
                "-o",
                str(runner),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return runner

    @staticmethod
    def _fill_image(value: int, destination: int, count: int = 1) -> bytes:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                {
                    "name": f"fill_{value}",
                    "command_id": 1,
                    "engine": "dma",
                    "opcode": "FILL",
                    "fields": {
                        "common": {
                            "dst": {
                                "addr": destination,
                                "space": "l1",
                                "dtype": "int32",
                            },
                            "dst_dtype": "int32",
                        },
                        "dma": {
                            "shape": [count],
                            "count": count,
                            "fill_value": value,
                        },
                    },
                    "flags": {"ordered": True},
                }
            ],
        }
        _operations, image = npu_assembler.compile_document(document)
        return image

    @staticmethod
    def _read_pipe_until(fd: int, marker: bytes, timeout_seconds: float) -> bytes:
        """Read a child pipe without waiting for the child to exit."""

        chunks: list[bytes] = []
        deadline = time.monotonic() + timeout_seconds
        while marker not in b"".join(chunks):
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            ready, _unused_writable, _unused_errors = select.select(
                [fd], [], [], remaining
            )
            if not ready:
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)

    def test_runner_preserves_one_session_and_feeds_back_argmax(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            runner = self._build_runner(directory)
            state_init = directory / "state-init.cmd128"
            state_init.write_bytes(self._fill_image(99, 0x200))
            programs = []
            for position, token in enumerate((11, 22, 33)):
                program = directory / f"position_{position}.cmd128"
                program.write_bytes(self._fill_image(token, 0x100))
                programs.append(program)
            embedding = directory / "embedding.bin"
            weights = directory / "weights.bin"
            kv = directory / "kv.bin"
            for image in (embedding, weights, kv):
                image.write_bytes(bytes(8))

            completed = subprocess.run(
                [
                    str(runner),
                    str(state_init),
                    str(embedding),
                    str(weights),
                    str(kv),
                    "7,8",
                    "0x100",
                    "64",
                    *(str(program) for program in programs),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )

        self.assertIn(
            "LFM2 static decode session CModel STATE_INIT: commands=1", completed.stdout
        )
        self.assertIn(
            "STEP: position=0 source=prompt input=7 output=11 commands=1",
            completed.stdout,
        )
        self.assertIn(
            "STEP: position=1 source=prompt input=8 output=22 commands=1",
            completed.stdout,
        )
        self.assertIn(
            "STEP: position=2 source=feedback input=22 output=33 commands=1",
            completed.stdout,
        )
        self.assertIn(
            "PASS: prompt_tokens=2 generated_tokens=2 programs=3 "
            "available_programs=3 stopped=0 commands=4",
            completed.stdout,
        )

    def test_runner_stops_after_a_generated_terminal_token(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            runner = self._build_runner(directory)
            state_init = directory / "state-init.cmd128"
            state_init.write_bytes(self._fill_image(99, 0x200))
            programs = []
            for position, token in enumerate((11, 22, 33)):
                program = directory / f"position_{position}.cmd128"
                program.write_bytes(self._fill_image(token, 0x100))
                programs.append(program)
            embedding = directory / "embedding.bin"
            weights = directory / "weights.bin"
            kv = directory / "kv.bin"
            for image in (embedding, weights, kv):
                image.write_bytes(bytes(8))

            completed = subprocess.run(
                [
                    str(runner),
                    str(state_init),
                    str(embedding),
                    str(weights),
                    str(kv),
                    "7,8",
                    "0x100",
                    "64",
                    *(str(program) for program in programs),
                    "--stop-token",
                    "22",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )

        self.assertIn(
            "STEP: position=1 source=prompt input=8 output=22 commands=1",
            completed.stdout,
        )
        self.assertNotIn("STEP: position=2", completed.stdout)
        self.assertIn(
            "PASS: prompt_tokens=2 generated_tokens=1 programs=2 "
            "available_programs=3 stopped=1 commands=3",
            completed.stdout,
        )

    @unittest.skipUnless(
        os.name == "posix" and hasattr(os, "mkfifo"),
        "requires POSIX named-pipe semantics",
    )
    def test_runner_flushes_progress_while_next_image_is_blocked(self) -> None:
        """STATE_INIT and STEP must reach a pipe before a later image ends.

        The runner blocks opening the second position FIFO.  Observing the
        first two records while the child remains alive distinguishes a true
        flush from normal stdout cleanup at process exit.
        """

        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            runner = self._build_runner(directory)
            state_init = directory / "state-init.cmd128"
            state_init.write_bytes(self._fill_image(99, 0x200))
            position_zero = directory / "position_0.cmd128"
            position_zero.write_bytes(self._fill_image(11, 0x100))
            blocked_position = directory / "position_1_wait.cmd128"
            os.mkfifo(blocked_position)
            embedding = directory / "embedding.bin"
            weights = directory / "weights.bin"
            kv = directory / "kv.bin"
            for image in (embedding, weights, kv):
                image.write_bytes(bytes(8))

            process = subprocess.Popen(
                [
                    str(runner),
                    str(state_init),
                    str(embedding),
                    str(weights),
                    str(kv),
                    "7,8",
                    "0x100",
                    "64",
                    str(position_zero),
                    str(blocked_position),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.assertIsNotNone(process.stdout)
            try:
                observed = self._read_pipe_until(
                    process.stdout.fileno(),
                    b"LFM2 static decode session CModel STEP: position=0",
                    timeout_seconds=5.0,
                )
                self.assertIn(
                    b"LFM2 static decode session CModel STATE_INIT: commands=1",
                    observed,
                )
                self.assertIn(
                    b"STEP: position=0 source=prompt input=7 output=11 commands=1",
                    observed,
                )
                self.assertIsNone(process.poll())
            finally:
                if process.poll() is None:
                    process.terminate()
                _remaining_stdout, _stderr = process.communicate(timeout=10)

    def test_runner_reports_the_outer_position_for_a_program_failure(self) -> None:
        """A failure after a completed position must identify the next image."""

        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            runner = self._build_runner(directory)
            state_init = directory / "state-init.cmd128"
            state_init.write_bytes(self._fill_image(99, 0x200))
            position_zero = directory / "position_0.cmd128"
            position_zero.write_bytes(self._fill_image(11, 0x100))
            position_one = directory / "position_1_invalid.cmd128"
            # The inline descriptor is encodable, but its 32-byte L1 fill
            # crosses the 1 MiB CModel L1 boundary and must be rejected.
            position_one.write_bytes(self._fill_image(22, 0xFFFF0, count=8))
            embedding = directory / "embedding.bin"
            weights = directory / "weights.bin"
            kv = directory / "kv.bin"
            for image in (embedding, weights, kv):
                image.write_bytes(bytes(8))

            completed = subprocess.run(
                [
                    str(runner),
                    str(state_init),
                    str(embedding),
                    str(weights),
                    str(kv),
                    "7,8",
                    "0x100",
                    "64",
                    str(position_zero),
                    str(position_one),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(
            "STEP: position=0 source=prompt input=7 output=11 commands=1",
            completed.stdout,
        )
        self.assertIn(
            "submit failed: phase=token position=1 command=0",
            completed.stderr,
        )


if __name__ == "__main__":
    unittest.main()
