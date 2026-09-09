from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))

import lfm2_soc_decode_runner as runner


def _artifact() -> dict[str, object]:
    """Match the public artifact fields emitted by the static composer."""

    return {
        "format": "lfm2_static_decode_token_cmd128_v1",
        "artifact_kind": "lfm2_static_decode_token_cmd128",
        "command_count": 9,
        "bytes": 9 * 16,
        "command_bytes": 9 * 16,
        "input_token_l1_address": 0,
        "next_token_l1_addr": 0x9E000,
        "output_token_l1_address": 0x9E000,
        "host_l1_scalar_interface": {
            "input_token_l1_address": 0,
            "next_token_l1_addr": 0x9E000,
        },
        "runtime_cpu_bytes_per_token": 8,
        "runtime_cpu_scalar_token_bytes_per_token": 4,
        "runtime_cpu_scalar_result_bytes_per_token": 4,
        "runtime_cpu_large_tensor_bytes_per_token": 0,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "runtime_cpu_float_math": False,
        "runtime_cpu_floating_point_math": False,
        "fixed_position": True,
        "persistent_long_context_deployment_ready": False,
        "shortconv_l1_state_zero_once_required": True,
    }


def _layout() -> dict[str, object]:
    base = 0x1000000000
    return {
        "format": "lfm2_soc_ddr_layout_v1",
        "m_axi": {"base": base, "limit": base + 0x1FFFFFF8},
        "command": {"address": base, "bytes": 9 * 16},
        "regions": {
            # The embedding artifact deliberately crosses the 16 MiB AREF
            # window.  Dynamic GATHER remains addressable through its index.
            "input": {"address": base + 0x01000000, "bytes": 20 * 1024 * 1024},
            "weight": {"address": base + 0x03000000, "bytes": 265_502_720},
            "work": {"address": base + 0x14000000, "bytes": 16 * 1024 * 1024},
            "output": {"address": base + 0x15000000, "bytes": 16 * 1024 * 1024},
            "kv": {"address": base + 0x16000000, "bytes": 32 * 1024 * 1024},
        },
        "l1_state_init_program": {"address": base + 0x18000000, "command_count": 2},
        "tokenizer": {"address": base + 0x18001000, "bytes": 4096},
        "initial_token_id": 42,
        "maximum_new_tokens": 1,
    }


def _state_init_artifact() -> dict[str, object]:
    return {
        "artifact_kind": "lfm2_static_decode_state_init_cmd128",
        "file": "lfm2.state_init.cmd128.bin",
        "command_count": 2,
        "command_bytes": 32,
        "runtime_cpu_memset": False,
    }


def _export_plan() -> dict[str, object]:
    return {
        "deployment_artifacts": {
            "command": {"file": "lfm2.decode.cmd128.bin", "bytes": 144},
            "embedding": {"file": "lfm2.embedding.bin", "bytes": 20 * 1024 * 1024},
            "weight": {
                "file": "lfm2.weights.bin",
                "bytes": 265_502_720,
                "final_token_static_weight_patches_written": True,
            },
            "kv_rope": {"file": "lfm2.kv.bin", "bytes": 245_760},
            "tokenizer": {"file": "lfm2.tokenizer.bin", "bytes": 4096},
        },
        "static_decode_token_artifact": _artifact(),
    }


class LFM2SocDecodeRunnerTests(unittest.TestCase):
    def test_contract_accepts_composer_aliases(self) -> None:
        contract = runner.parse_static_decode_contract(_artifact())
        self.assertEqual(contract.command_count, 9)
        self.assertEqual(contract.command_bytes, 144)
        self.assertEqual(contract.input_token_l1_address, 0)
        self.assertEqual(contract.output_token_l1_address, 0x9E000)
        self.assertTrue(contract.fixed_position)
        self.assertFalse(contract.persistent_long_context_deployment_ready)

        planned = {"deployment_artifacts": {"command": _artifact()}}
        self.assertEqual(
            runner.parse_static_decode_contract(planned).command_count, 9
        )

    def test_layout_preserves_full_embedding_artifact_and_static_window(self) -> None:
        contract = runner.parse_static_decode_contract(_artifact())
        layout = runner.parse_package_layout(_layout(), contract)
        self.assertEqual(layout.input.artifact_bytes, 20 * 1024 * 1024)
        self.assertEqual(
            layout.input.aref_window_bytes, runner.STATIC_AREF_WINDOW_BYTES
        )
        self.assertEqual(layout.input.static_aref_base_ref, 0)
        self.assertEqual(layout.l1_state_init_program_command_count, 2)

    def test_reference_layout_comes_from_real_artifact_sizes(self) -> None:
        layout = runner.build_reference_package_layout(
            _export_plan(), _state_init_artifact(), initial_token_id=17
        )
        self.assertEqual(layout["initial_token_id"], 17)
        self.assertEqual(layout["maximum_new_tokens"], 1)
        self.assertEqual(layout["regions"]["input"]["bytes"], 20 * 1024 * 1024)
        self.assertEqual(
            layout["regions"]["input"]["aref_window_bytes"],
            runner.STATIC_AREF_WINDOW_BYTES,
        )
        self.assertEqual(layout["regions"]["input"]["static_aref_base_ref"], 0)
        self.assertEqual(
            layout["l1_state_init_program"]["command_count"], 2
        )
        contract = runner.parse_static_decode_contract(_export_plan())
        runner.parse_package_layout(layout, contract)

    def test_layout_rejects_cpu_shortconv_zeroing_and_fixed_multi_token(self) -> None:
        contract = runner.parse_static_decode_contract(_artifact())
        missing_init = _layout()
        del missing_init["l1_state_init_program"]
        with self.assertRaisesRegex(runner.LFM2SocDecodeRunnerError, "CPU may not"):
            runner.parse_package_layout(missing_init, contract)

        multi_token = _layout()
        multi_token["maximum_new_tokens"] = 2
        with self.assertRaisesRegex(runner.LFM2SocDecodeRunnerError, "fixed-position"):
            runner.parse_package_layout(multi_token, contract)

        rebased_input = _layout()
        rebased_input["regions"]["input"]["static_aref_base_ref"] = 1
        with self.assertRaisesRegex(runner.LFM2SocDecodeRunnerError, "must be zero"):
            runner.parse_package_layout(rebased_input, contract)

    def test_generated_runner_is_driver_only_and_host_compiles(self) -> None:
        compiler = shutil.which("cc")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = runner.write_soc_decode_runner(
                _artifact(), output, package_layout=_layout()
            )
            header = (output / runner.RUNNER_HEADER).read_text(encoding="ascii")
            source = (output / runner.RUNNER_SOURCE).read_text(encoding="ascii")
            package_source = (output / runner.PACKAGE_SOURCE).read_text(
                encoding="ascii"
            )
            self.assertIn("npu_drv_l1_write64", source)
            self.assertIn("npu_drv_l1_read64", source)
            self.assertIn("npu_drv_program_launch", source)
            self.assertIn("LFM2_350M_DECODE_SOC_WAIT_POLL", header)
            self.assertIn("LFM2_350M_DECODE_SOC_WAIT_INTERRUPT", header)
            self.assertIn("wait_for_interrupt", header)
            self.assertIn(
                "if (session->wait_mode == LFM2_350M_DECODE_SOC_WAIT_POLL)",
                source,
            )
            self.assertIn("NPU_DRV_PROGRAM_COMPLETION_ID", source)
            self.assertIn("npu_drv_irq_enable", source)
            self.assertNotIn("memcpy(", source)
            self.assertNotIn("memset(", source)
            self.assertEqual(
                manifest["cpu_data_plane"]["large_tensor_copy_bytes"], 0
            )
            self.assertEqual(
                manifest["package_layout"]["input"]["artifact_bytes"],
                20 * 1024 * 1024,
            )
            self.assertEqual(
                manifest["package_layout"],
                asdict(
                    runner.parse_package_layout(
                        _layout(), runner.parse_static_decode_contract(_artifact())
                    )
                ),
            )
            self.assertIn(
                ".command_physical_address = UINT64_C(68719476736)",
                package_source,
            )
            self.assertIn(
                "#define LFM2_350M_DECODE_SOC_COMMAND_COUNT UINT32_C(9)",
                header,
            )
            if compiler is None:
                return
            command = [
                compiler,
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-I",
                str(ROOT.parent / "driver" / "include"),
                "-I",
                directory,
                "-fsyntax-only",
                str(output / runner.RUNNER_SOURCE),
                str(output / runner.PACKAGE_SOURCE),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)

    def test_generated_runner_hands_off_only_two_l1_scalar_words(self) -> None:
        compiler = shutil.which("cc")
        if compiler is None:
            self.skipTest("host C compiler is unavailable")
        harness = r'''
#include "lfm2_350m_decode_soc_runner.h"

#include <stdint.h>
#include <string.h>

typedef struct {
    uint64_t registers[0x400 / 8];
    uint64_t l1[NPU_DRV_L1BUF_BYTES / 8];
    uint64_t last_program_address;
    uint64_t last_program_count;
    uint32_t launches;
    uint32_t l1_writes;
    uint32_t l1_reads;
    uint32_t host_gate_writes;
    uint32_t irq_ack_writes;
    uint32_t irq_mask_writes;
} fake_t;

static int fake_read(void *opaque, uint32_t offset, uint64_t *value)
{
    fake_t *fake = (fake_t *)opaque;
    if (offset == NPU_DRV_REG_CORE_STATUS) { *value = NPU_DRV_CORE_STATUS_IDLE; return 0; }
    if (offset == NPU_DRV_REG_PROGRAM_STATUS) { *value = NPU_DRV_PROGRAM_STATUS_DONE; return 0; }
    if (offset == NPU_DRV_REG_PROGRAM_SUBMITTED || offset == NPU_DRV_REG_PROGRAM_COMPLETED) {
        *value = fake->launches; return 0;
    }
    if (offset >= NPU_DRV_L1BUF_HOST_WINDOW &&
        offset < NPU_DRV_L1BUF_HOST_WINDOW + NPU_DRV_L1BUF_BYTES) {
        *value = fake->l1[(offset - NPU_DRV_L1BUF_HOST_WINDOW) / 8];
        fake->l1_reads++;
        return 0;
    }
    *value = offset < sizeof(fake->registers) ? fake->registers[offset / 8] : 0;
    return 0;
}

static int fake_write(void *opaque, uint32_t offset, uint64_t value, uint8_t strobe)
{
    fake_t *fake = (fake_t *)opaque;
    if (strobe == 0) return -1;
    if (offset == NPU_DRV_REG_PROGRAM_ADDR) fake->last_program_address = value;
    if (offset == NPU_DRV_REG_PROGRAM_COMMAND_COUNT) fake->last_program_count = value;
    if (offset == NPU_DRV_REG_PROGRAM_CONTROL && (value & NPU_DRV_PROGRAM_START) != 0)
        fake->launches++;
    if (offset == NPU_DRV_REG_L1_HOST_ACCESS_ENABLE) fake->host_gate_writes++;
    if (offset == NPU_DRV_REG_IRQ_STATUS) fake->irq_ack_writes++;
    if (offset == NPU_DRV_REG_IRQ_MASK) fake->irq_mask_writes++;
    if (offset >= NPU_DRV_L1BUF_HOST_WINDOW &&
        offset < NPU_DRV_L1BUF_HOST_WINDOW + NPU_DRV_L1BUF_BYTES) {
        fake->l1[(offset - NPU_DRV_L1BUF_HOST_WINDOW) / 8] = value;
        fake->l1_writes++;
        return 0;
    }
    if (offset < sizeof(fake->registers)) fake->registers[offset / 8] = value;
    return 0;
}

static void fake_barrier(void *opaque) { (void)opaque; }

int main(void)
{
    const uint64_t base = UINT64_C(0x1000000000);
    fake_t fake;
    npu_drv_platform_ops_t ops;
    npu_driver_t driver;
    lfm2_350m_decode_soc_config_t config;
    lfm2_350m_decode_soc_session_t session;
    uint32_t output = 0;
    int result;

    memset(&fake, 0, sizeof(fake));
    memset(&ops, 0, sizeof(ops));
    ops.context = &fake;
    ops.mmio_read64 = fake_read;
    ops.mmio_write64 = fake_write;
    ops.write_barrier = fake_barrier;
    ops.read_barrier = fake_barrier;
    if (npu_drv_init(&driver, &ops) != NPU_DRV_OK) return 1;
    memset(&config, 0, sizeof(config));
    config.driver = &driver;
    config.poll_limit = 32;
    config.m_axi_address_base = base;
    config.m_axi_address_limit = base + UINT64_C(0x3ffffff8);
    config.command_physical_address = base;
    config.input = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x01000000), UINT64_C(0x01400000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.weight = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x03000000), UINT64_C(0x10000000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.work = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x14000000), UINT64_C(0x01000000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.output = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x15000000), UINT64_C(0x01000000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.kv = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x16000000), UINT64_C(0x02000000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.l1_state_init_program_physical_address = base + UINT64_C(0x18000000);
    config.l1_state_init_program_command_count = 2;
    result = lfm2_350m_decode_soc_init(&session, &config);
    if (result != NPU_DRV_OK || fake.launches != 1) return 2;
    fake.l1[LFM2_350M_DECODE_SOC_OUTPUT_TOKEN_L1_ADDRESS / 8] = UINT64_C(0x00000000deadbeef);
    result = lfm2_350m_decode_soc_run_token(&session, UINT32_C(0x12345678), &output);
    if (result != NPU_DRV_OK || output != UINT32_C(0xdeadbeef)) return 3;
    if (fake.l1[LFM2_350M_DECODE_SOC_INPUT_TOKEN_L1_ADDRESS / 8] != UINT64_C(0x12345678)) return 4;
    if (fake.launches != 2 || fake.l1_writes != 1 || fake.l1_reads != 1 ||
        fake.host_gate_writes < 5 || fake.last_program_address != base ||
        fake.last_program_count != LFM2_350M_DECODE_SOC_COMMAND_COUNT ||
        fake.irq_ack_writes != 0 || fake.irq_mask_writes != 0) return 5;
    return lfm2_350m_decode_soc_deinit(&session) == NPU_DRV_OK ? 0 : 6;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner.write_soc_decode_runner(_artifact(), output, package_layout=_layout())
            harness_path = output / "runner_harness.c"
            executable = output / "runner_harness"
            harness_path.write_text(harness, encoding="ascii")
            subprocess.run(
                [
                    compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(ROOT.parent / "driver" / "include"),
                    "-I",
                    directory,
                    str(harness_path),
                    str(output / runner.RUNNER_SOURCE),
                    str(ROOT.parent / "driver" / "src" / "npu_driver_device.c"),
                    "-o",
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run([str(executable)], check=True, capture_output=True, text=True)

    def test_generated_runner_interrupt_wait_callback_preserves_program_launch(
        self,
    ) -> None:
        compiler = shutil.which("cc")
        if compiler is None:
            self.skipTest("host C compiler is unavailable")
        harness = r'''
#include "lfm2_350m_decode_soc_runner.h"

#include <stdint.h>
#include <string.h>

typedef struct {
    uint64_t registers[0x400 / 8];
    uint64_t l1[NPU_DRV_L1BUF_BYTES / 8];
    uint64_t last_program_address;
    uint64_t last_program_count;
    uint32_t launches;
    uint32_t callback_calls;
    uint32_t irq_ack_writes;
    uint32_t irq_mask_writes;
    uint8_t completion_ready;
} fake_t;

static int fake_read(void *opaque, uint32_t offset, uint64_t *value)
{
    fake_t *fake = (fake_t *)opaque;
    if (offset == NPU_DRV_REG_CORE_STATUS) { *value = NPU_DRV_CORE_STATUS_IDLE; return 0; }
    if (offset == NPU_DRV_REG_PROGRAM_STATUS) {
        if (fake->launches >= 2u && fake->completion_ready == 0u) {
            *value = NPU_DRV_PROGRAM_STATUS_BUSY;
        } else {
            *value = NPU_DRV_PROGRAM_STATUS_DONE;
        }
        return 0;
    }
    if (offset == NPU_DRV_REG_PROGRAM_SUBMITTED || offset == NPU_DRV_REG_PROGRAM_COMPLETED) {
        *value = fake->launches; return 0;
    }
    if (offset >= NPU_DRV_L1BUF_HOST_WINDOW &&
        offset < NPU_DRV_L1BUF_HOST_WINDOW + NPU_DRV_L1BUF_BYTES) {
        *value = fake->l1[(offset - NPU_DRV_L1BUF_HOST_WINDOW) / 8];
        return 0;
    }
    *value = offset < sizeof(fake->registers) ? fake->registers[offset / 8] : 0;
    return 0;
}

static int fake_write(void *opaque, uint32_t offset, uint64_t value, uint8_t strobe)
{
    fake_t *fake = (fake_t *)opaque;
    if (strobe == 0) return -1;
    if (offset == NPU_DRV_REG_PROGRAM_ADDR) fake->last_program_address = value;
    if (offset == NPU_DRV_REG_PROGRAM_COMMAND_COUNT) fake->last_program_count = value;
    if (offset == NPU_DRV_REG_PROGRAM_CONTROL && (value & NPU_DRV_PROGRAM_START) != 0)
        fake->launches++;
    if (offset == NPU_DRV_REG_IRQ_STATUS) fake->irq_ack_writes++;
    if (offset == NPU_DRV_REG_IRQ_MASK) fake->irq_mask_writes++;
    if (offset >= NPU_DRV_L1BUF_HOST_WINDOW &&
        offset < NPU_DRV_L1BUF_HOST_WINDOW + NPU_DRV_L1BUF_BYTES) {
        fake->l1[(offset - NPU_DRV_L1BUF_HOST_WINDOW) / 8] = value;
        return 0;
    }
    if (offset < sizeof(fake->registers)) fake->registers[offset / 8] = value;
    return 0;
}

static int fake_wait_for_interrupt(void *opaque, uint16_t completion_id)
{
    fake_t *fake = (fake_t *)opaque;
    if (completion_id != NPU_DRV_PROGRAM_COMPLETION_ID) return -1;
    fake->callback_calls++;
    fake->completion_ready = 1u;
    return 0;
}

static void fake_barrier(void *opaque) { (void)opaque; }

int main(void)
{
    const uint64_t base = UINT64_C(0x1000000000);
    fake_t fake;
    npu_drv_platform_ops_t ops;
    npu_driver_t driver;
    lfm2_350m_decode_soc_config_t config;
    lfm2_350m_decode_soc_session_t session;
    uint32_t output = 0;
    int result;

    memset(&fake, 0, sizeof(fake));
    memset(&ops, 0, sizeof(ops));
    ops.context = &fake;
    ops.mmio_read64 = fake_read;
    ops.mmio_write64 = fake_write;
    ops.write_barrier = fake_barrier;
    ops.read_barrier = fake_barrier;
    if (npu_drv_init(&driver, &ops) != NPU_DRV_OK) return 1;
    memset(&config, 0, sizeof(config));
    config.driver = &driver;
    config.poll_limit = 4;
    config.interrupt_context = &fake;
    config.wait_mode = LFM2_350M_DECODE_SOC_WAIT_INTERRUPT;
    config.m_axi_address_base = base;
    config.m_axi_address_limit = base + UINT64_C(0x3ffffff8);
    config.command_physical_address = base;
    config.input = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x01000000), UINT64_C(0x01400000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.weight = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x03000000), UINT64_C(0x10000000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.work = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x14000000), UINT64_C(0x01000000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.output = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x15000000), UINT64_C(0x01000000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.kv = (lfm2_350m_decode_soc_ddr_region_t){base + UINT64_C(0x16000000), UINT64_C(0x02000000), LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES, 0u};
    config.l1_state_init_program_physical_address = base + UINT64_C(0x18000000);
    config.l1_state_init_program_command_count = 2;
    if (lfm2_350m_decode_soc_init(&session, &config) != NPU_DRV_EINVAL) return 2;
    config.wait_for_interrupt = fake_wait_for_interrupt;
    result = lfm2_350m_decode_soc_init(&session, &config);
    if (result != NPU_DRV_OK || fake.launches != 1u || session.irq_enabled == 0u) return 3;
    fake.l1[LFM2_350M_DECODE_SOC_OUTPUT_TOKEN_L1_ADDRESS / 8] = UINT64_C(0x00000000cafebabe);
    result = lfm2_350m_decode_soc_run_token(&session, UINT32_C(0x89abcdef), &output);
    if (result != NPU_DRV_OK || output != UINT32_C(0xcafebabe)) return 4;
    if (fake.callback_calls != 1u || fake.launches != 2u ||
        fake.last_program_address != base ||
        fake.last_program_count != LFM2_350M_DECODE_SOC_COMMAND_COUNT ||
        fake.irq_ack_writes < 4u || fake.irq_mask_writes != 1u) return 5;
    result = lfm2_350m_decode_soc_deinit(&session);
    if (result != NPU_DRV_OK || fake.irq_mask_writes != 2u ||
        session.irq_enabled != 0u) return 6;
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner.write_soc_decode_runner(_artifact(), output, package_layout=_layout())
            harness_path = output / "runner_irq_harness.c"
            executable = output / "runner_irq_harness"
            harness_path.write_text(harness, encoding="ascii")
            subprocess.run(
                [
                    compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(ROOT.parent / "driver" / "include"),
                    "-I",
                    directory,
                    str(harness_path),
                    str(output / runner.RUNNER_SOURCE),
                    str(ROOT.parent / "driver" / "src" / "npu_driver_device.c"),
                    "-o",
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run([str(executable)], check=True, capture_output=True, text=True)

    def test_cli_writes_auditable_manifest_and_stream_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "artifact.json"
            layout = root / "layout.json"
            stream_header = root / "lfm2_350m_decode_token_stream.h"
            stream_source = root / "lfm2_350m_decode_token_stream.c"
            output = root / "generated"
            artifact.write_text(json.dumps(_artifact()), encoding="utf-8")
            layout.write_text(json.dumps(_layout()), encoding="utf-8")
            stream_header.write_text(
                "#ifndef LFM_STREAM_H\n#define LFM_STREAM_H\n#endif\n",
                encoding="ascii",
            )
            stream_source.write_text(
                '#include "lfm2_350m_decode_token_stream.h"\n',
                encoding="ascii",
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tvm_backend" / "lfm2_soc_decode_runner.py"),
                    "--artifact",
                    str(artifact),
                    "--package-layout",
                    str(layout),
                    "--streaming-header",
                    str(stream_header),
                    "--streaming-source",
                    str(stream_source),
                    "--output-dir",
                    str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("commands=9", completed.stdout)
            saved = json.loads(
                (output / "lfm2_350m_decode_soc.manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(saved["contract"]["command_count"], 9)
            self.assertTrue((output / runner.PACKAGE_SOURCE).is_file())
            self.assertTrue((output / stream_source.name).is_file())


if __name__ == "__main__":
    unittest.main()
