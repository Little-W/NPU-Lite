"""Execution gate for the complete fixed-position LFM2 static decode image.

The ordinary test is intentionally small: it verifies the standalone CModel
runner itself handles the two mutable GADDR window controls and compiler
managed command-ID reuse.  The actual 16-layer gate uses a 134 MiB embedding
image, a 265 MiB packed weight image, and an approximately 129M-cycle CModel
run, so it is opt-in rather than silently pretending that assembling an image
is enough.

Run the complete gate on a machine holding the local GGUF and calibration:

    NPU_RUN_LFM2_STATIC_DECODE_CMODEL=1 \
      PYTHONPATH=compiler/tvm_backend:compiler/traditional \
      python3 -m unittest compiler.tests.test_lfm2_static_decode_cmodel \
      -v

The heavy test builds the real context-32 plan and calibration, exports the
native Q6 embedding and patched external-weight image, runs every generated
cmd128 instruction in the CModel, then requires a vocabulary-valid scalar
Argmax result from the advertised L1 location.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import lfm2_static_frontend
import npu_assembler


def _find_shared_work_directory() -> Path:
    """Find the primary repository's .work directory from any worktree."""

    for ancestor in (ROOT, *ROOT.parents):
        candidate = ancestor / ".work"
        if (
            candidate / "models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
        ).is_file() or (candidate / "lfm2_export_20260909/lfm2.calibration.json").is_file():
            return candidate
    return ROOT.parent / ".work"


SHARED_WORK = _find_shared_work_directory()
MODEL = Path(
    os.environ.get(
        "LFM2_GGUF",
        str(
            SHARED_WORK
            / "models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
        ),
    )
)
CALIBRATION = Path(
    os.environ.get(
        "LFM2_CALIBRATION",
        str(SHARED_WORK / "lfm2_export_20260909/lfm2.calibration.json"),
    )
)


class LFM2StaticDecodeCModelRunnerTests(unittest.TestCase):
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
        runner = directory / "lfm2_static_decode_cmodel_runner"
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
                str(ROOT / "tests/lfm2_static_decode_cmodel_runner.c"),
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

    def test_runner_retires_barriers_and_reused_command_ids(self) -> None:
        """The runner keeps mutable roots, Event generations and IDs isolated.

        The 1,029-instruction synthetic image cycles command IDs through the
        full inline 10-bit space.  It has both window controls plus an
        EVENT_SIGNAL → waiter → EVENT_REARM → EVENT_SIGNAL reuse sequence.
        A runner that submits the second producer before the rearm retires
        binds it to the old generation and fails.  A successful CModel run
        therefore proves the static-program admission discipline before the
        runner is trusted with the long LFM program.
        """

        operations: list[dict] = []
        for index in range(1025):
            operations.append(
                {
                    "name": f"nop_{index}",
                    "command_id": index % 1024,
                    "engine": "control",
                    "opcode": "NOP",
                    "fields": {"control": {}},
                    "flags": {"ordered": True},
                }
            )
        operations.extend(
            [
                {
                    "name": "switch_weight_window",
                    "command_id": 1,
                    "engine": "control",
                    "opcode": "SET_WEIGHT_WINDOW",
                    "fields": {"control": {"weight_window": 0}},
                    "flags": {"ordered": True},
                },
                {
                    "name": "switch_kv_window",
                    "command_id": 2,
                    "engine": "control",
                    "opcode": "SET_KV_WINDOW",
                    "fields": {"control": {"kv_window": 0}},
                    "flags": {"ordered": True},
                },
                {
                    "name": "write_argmax_result_sentinel_replacement",
                    "command_id": 3,
                    "engine": "dma",
                    "opcode": "FILL",
                    "fields": {
                        "common": {
                            "dst": {
                                "addr": 0x100,
                                "space": "l1",
                                "dtype": "int32",
                            },
                            "dst_dtype": "int32",
                        },
                        "dma": {"shape": [1], "count": 1, "fill_value": 0},
                    },
                    "flags": {"ordered": True},
                },
                {
                    "name": "event_generation_zero_signal",
                    "command_id": 4,
                    "engine": "control",
                    "opcode": "EVENT_SIGNAL",
                    "signal_event": 0,
                    "fields": {"control": {}},
                    "flags": {"ordered": True},
                },
                {
                    "name": "event_generation_zero_waiter",
                    "command_id": 5,
                    "engine": "dma",
                    "opcode": "FILL",
                    "depends_on": ["event_generation_zero_signal"],
                    "fields": {
                        "common": {
                            "dst": {
                                "addr": 0x108,
                                "space": "l1",
                                "dtype": "int32",
                            },
                            "dst_dtype": "int32",
                        },
                        "dma": {"shape": [1], "count": 1, "fill_value": 0},
                    },
                },
                {
                    "name": "event_generation_rearm",
                    "command_id": 6,
                    "engine": "control",
                    "opcode": "EVENT_REARM",
                    "signal_event": 0,
                    "fields": {"control": {}},
                    "flags": {"ordered": True},
                },
                {
                    "name": "event_generation_one_signal",
                    "command_id": 7,
                    "engine": "control",
                    "opcode": "EVENT_SIGNAL",
                    "signal_event": 0,
                    "fields": {"control": {}},
                    "flags": {"ordered": True},
                },
                {
                    "name": "event_generation_one_waiter",
                    "command_id": 8,
                    "engine": "dma",
                    "opcode": "FILL",
                    "depends_on": ["event_generation_one_signal"],
                    "fields": {
                        "common": {
                            "dst": {
                                "addr": 0x10C,
                                "space": "l1",
                                "dtype": "int32",
                            },
                            "dst_dtype": "int32",
                        },
                        "dma": {"shape": [1], "count": 1, "fill_value": 0},
                    },
                },
            ]
        )
        document = {
            "schema_version": 1,
            "target": {
                "command_format": npu_assembler.COMMAND_FORMAT,
                "relocatable_gaddr": True,
                "compiler_managed_command_id_reuse": True,
            },
            "tensors": {},
            "operations": operations,
        }
        _compiled, image = npu_assembler.compile_document(document)

        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            runner = self._build_runner(directory)
            command = directory / "synthetic.cmd128"
            embedding = directory / "embedding.bin"
            weights = directory / "weights.bin"
            kv = directory / "kv.bin"
            command.write_bytes(image)
            embedding.write_bytes(bytes(8))
            weights.write_bytes(bytes(8))
            kv.write_bytes(bytes(8))
            completed = subprocess.run(
                [
                    str(runner),
                    str(command),
                    str(embedding),
                    str(weights),
                    str(kv),
                    "0",
                    "0x100",
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertIn("LFM2 static decode CModel PASS", completed.stdout)
        self.assertIn("commands=1033", completed.stdout)
        self.assertIn("weight_windows=1", completed.stdout)
        self.assertIn("kv_windows=1", completed.stdout)
        self.assertIn("isolated_windows=2", completed.stdout)
        self.assertIn("event_rearms=1", completed.stdout)
        self.assertIn("isolated_rearms=1", completed.stdout)
        self.assertIn("LFM2 static decode CModel perf:", completed.stdout)

    @unittest.skipUnless(
        os.environ.get("NPU_RUN_LFM2_STATIC_DECODE_CMODEL") == "1",
        "set NPU_RUN_LFM2_STATIC_DECODE_CMODEL=1 for the full LFM2 CModel gate",
    )
    @unittest.skipUnless(
        MODEL.exists() and CALIBRATION.exists(),
        "local LFM2 GGUF or calibration is unavailable",
    )
    def test_real_context32_static_decode_executes_every_command(self) -> None:
        """Run real W4A8/Q6 artifacts through all 16 layers and Argmax.

        The position is fixed at 16 for a 32-token context.  The zeroed KV
        backing store is deterministic test state; it is valid storage for the
        scatter/gather protocol but does not claim to model a populated chat
        prefix.  This gate validates command execution, address-window
        semantics, and token handoff rather than language quality.
        """

        temporary_root = Path(
            os.environ.get("NPU_LFM2_CMODEL_TMPDIR", str(SHARED_WORK))
        )
        temporary_root.mkdir(parents=True, exist_ok=True)
        timeout_seconds = int(
            os.environ.get("NPU_LFM2_STATIC_DECODE_CMODEL_TIMEOUT", "7200")
        )
        with tempfile.TemporaryDirectory(
            prefix="lfm2_static_decode_cmodel_", dir=temporary_root
        ) as raw_directory:
            directory = Path(raw_directory)
            print("LFM2 static decode CModel: build real context-32 plan", flush=True)
            plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
            lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
            document = lfm2_static_frontend.build_static_decode_token_kernel_document(
                plan, position=16
            )
            command = directory / "decode_t17.cmd128.bin"
            artifact = lfm2_static_frontend.write_static_decode_token_image(
                plan, command, position=16
            )
            scalar_interface = artifact["host_l1_scalar_interface"]
            self.assertEqual(artifact["artifact_kind"], "lfm2_static_decode_token_cmd128")
            self.assertEqual(artifact["command_count"], 107_962)
            self.assertEqual(artifact["command_bytes"], 107_962 * 16)
            self.assertEqual(artifact["lm_head_pipeline_segment_count"], 4_096)
            self.assertEqual(
                artifact["lm_head_pipeline_event_group_segments"], 64
            )
            self.assertTrue(artifact["lm_head_pipeline_scale_preload"])
            self.assertEqual(
                artifact["lm_head_pipeline_dependency_event_count"], 254
            )
            self.assertEqual(
                artifact["lm_head_pipeline_event_rearm_command_count"], 16_252
            )
            self.assertEqual(artifact["input_token_l1_address"], 0)
            self.assertEqual(scalar_interface["input_token_l1_addr"], 0)
            self.assertEqual(
                artifact["output_token_l1_address"],
                scalar_interface["next_token_l1_addr"],
            )
            self.assertEqual(
                artifact["tail_l1_layout"]["next_token_l1_addr"],
                scalar_interface["next_token_l1_addr"],
            )
            self.assertEqual(artifact["runtime_cpu_large_tensor_bytes_per_token"], 0)
            self.assertEqual(artifact["intermediate_cpu_copy_bytes"], 0)
            gguf = lfm2_static_frontend.lfm2_gguf.read_gguf(MODEL)
            weights = directory / "weights.bin"
            print("LFM2 static decode CModel: export patched weight image", flush=True)
            weight_artifact = lfm2_static_frontend.write_external_weight_image(
                MODEL,
                gguf,
                plan,
                weights,
                program_document=document,
            )
            embedding = directory / "embedding.bin"
            print("LFM2 static decode CModel: export native embedding image", flush=True)
            lfm2_static_frontend.write_native_q6_embedding_image(
                MODEL, gguf, plan, embedding
            )
            kv = directory / "kv.bin"
            kv.write_bytes(bytes(plan["kv_cache_layout"]["region_bytes"]))
            runner = self._build_runner(directory)
            print(
                "LFM2 static decode CModel: execute all "
                f"{artifact['command_count']} commands",
                flush=True,
            )
            try:
                completed = subprocess.run(
                    [
                        str(runner),
                        str(command),
                        str(embedding),
                        str(weights),
                        str(kv),
                        "1",
                        hex(artifact["output_token_l1_address"]),
                        str(plan["embedding_lookup"]["vocabulary"]),
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    text=True,
                    timeout=timeout_seconds,
                )
            except subprocess.CalledProcessError as error:
                self.fail(
                    "full static decode CModel runner failed:\n"
                    + (error.stdout or "<no stdout>")
                )
            print(completed.stdout, end="", flush=True)

        self.assertTrue(weight_artifact["final_token_static_weight_patches_written"])
        self.assertEqual(artifact["command_count"], 107_962)
        self.assertIn("LFM2 static decode CModel PASS", completed.stdout)
        self.assertIn("commands=107962", completed.stdout)
        self.assertIn("event_rearms=16252", completed.stdout)
        self.assertIn("token=", completed.stdout)


if __name__ == "__main__":
    unittest.main()
