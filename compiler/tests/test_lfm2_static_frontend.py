from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))

import lfm2_static_frontend

MODEL = (
    ROOT.parent
    / ".work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
)


class LFM2TokenizerOutputTests(unittest.TestCase):
    def test_synthetic_bytelevel_table_and_generated_c_compile(self) -> None:
        model = lfm2_static_frontend.lfm2_gguf.GGUFModel(
            version=3,
            metadata={
                "tokenizer.ggml.tokens": ["ä½ł", "å¥½", "<eos>"],
                "tokenizer.ggml.token_type": [1, 1, 3],
                "tokenizer.ggml.eos_token_id": 2,
            },
            tensors=(),
            data_offset=0,
        )
        image, metadata = lfm2_static_frontend.build_tokenizer_image(model)
        self.assertEqual(metadata["vocab_size"], 3)
        self.assertEqual(metadata["eos_token_id"], 2)
        self.assertEqual(image[:8], lfm2_static_frontend.TOKENIZER_MAGIC)
        records_offset = struct.unpack_from("<Q", image, 24)[0]
        blob_offset = struct.unpack_from("<Q", image, 32)[0]

        pieces = []
        flags = []
        for token_id in range(3):
            offset, byte_count, token_flags, _reserved = struct.unpack_from(
                "<IIII",
                image,
                records_offset
                + token_id * lfm2_static_frontend.TOKENIZER_RECORD_BYTES,
            )
            pieces.append(image[blob_offset + offset : blob_offset + offset + byte_count])
            flags.append(token_flags)
        self.assertEqual(pieces, ["你".encode(), "好".encode(), b""])
        self.assertEqual(flags, [0, 0, 3])

        c_compiler = shutil.which("cc")
        if c_compiler is None:
            return
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "lfm2_350m_decode_token_stream.c"
            header = Path(directory) / "lfm2_350m_decode_token_stream.h"
            source.write_bytes(
                lfm2_static_frontend.build_streaming_output_source()
            )
            header.write_bytes(
                lfm2_static_frontend.build_streaming_output_header()
            )
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    directory,
                    "-c",
                    str(source),
                    "-o",
                    str(Path(directory) / "stream.o"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )


@unittest.skipUnless(MODEL.exists(), "local LFM2.5 GGUF is unavailable")
class LFM2StaticFrontendTests(unittest.TestCase):
    def test_real_checkpoint_exports_complete_static_topology(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(
            MODEL, context_length=4096
        )
        self.assertEqual(
            plan["model"]["source_sha256"],
            "3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d",
        )
        self.assertEqual(plan["model"]["tensor_count"], 148)
        self.assertEqual(plan["model"]["layers"], 16)
        self.assertEqual(
            [layer["kind"] for layer in plan["layers"]],
            [
                "shortconv",
                "shortconv",
                "attention",
                "shortconv",
                "shortconv",
                "attention",
                "shortconv",
                "shortconv",
                "attention",
                "shortconv",
                "attention",
                "shortconv",
                "attention",
                "shortconv",
                "attention",
                "shortconv",
            ],
        )
        totals = plan["totals"]
        self.assertEqual(totals["linear_tensors"], 93)
        self.assertEqual(totals["linear_mac"], 354_418_688)
        self.assertEqual(totals["matrix_commands"], 19_072)
        self.assertEqual(totals["reduce_commands"], 26_240)
        self.assertEqual(totals["linear_program_commands_min"], 83_456)
        self.assertEqual(totals["source_parameter_bytes"], 216_923_136)
        self.assertEqual(totals["export_parameter_bytes"], 263_715_840)
        self.assertEqual(totals["external_weight_image_bytes"], 265_256_960)
        self.assertEqual(totals["weight_window_count"], 16)
        self.assertEqual(totals["weight_binding_alignment"], 32_768)

        for linear in plan["linear_plans"].values():
            for segment in linear["segments"]:
                for kind in ("weight", "scale"):
                    offset = segment[f"{kind}_window_byte_offset"]
                    byte_count = segment[f"{kind}_bytes"]
                    self.assertLess(offset + byte_count, (1 << 24) + 1)
                    self.assertEqual(
                        segment[f"{kind}_global_byte_offset"] // (1 << 24),
                        segment[f"{kind}_window"],
                    )

        state = plan["persistent_state"]
        self.assertEqual(state["shortconv_layers"], 10)
        self.assertEqual(state["attention_layers"], 6)
        self.assertEqual(state["shortconv_bytes"], 122_880)
        self.assertEqual(state["kv_bytes"], 25_165_824)
        self.assertEqual(state["total_bytes"], 25_288_704)

        gates = plan["capability_gates"]
        self.assertTrue(gates["whole_model_topology_exported"])
        self.assertTrue(gates["native_linear_schedules_exported"])
        self.assertTrue(gates["instruction_level_address_rebase_available"])
        self.assertTrue(gates["static_weight_window_layout_available"])
        self.assertFalse(gates["whole_model_npu_program_emitted"])
        self.assertFalse(gates["one_token_cmodel_validated"])

        streaming = plan["streaming_output"]
        self.assertTrue(streaming["required"])
        self.assertEqual(streaming["maximum_buffered_generated_tokens"], 1)
        self.assertFalse(streaming["history_redecode"])
        self.assertEqual(streaming["terminal_token_ids"], [7])
        self.assertEqual(streaming["tokenizer"]["vocab_size"], 65_536)

        conv = next(
            operation
            for operation in plan["layers"][0]["operations"]
            if operation["operator"] == "FP32ReduceMac"
        )
        self.assertEqual(
            conv["weights"], ["blk.0.shortconv.conv.weight"]
        )

    def test_cli_writes_machine_readable_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "lfm2.plan.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tvm_backend" / "lfm2_static_frontend.py"),
                    str(MODEL),
                    str(output),
                    "--context-length",
                    "2048",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("layers=16", completed.stdout)
            plan = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(plan["target"]["context_length"], 2048)
            self.assertEqual(plan["persistent_state"]["kv_bytes"], 12_582_912)
            token_path = output.with_suffix(".tokenizer.bin")
            token_image = token_path.read_bytes()
            self.assertEqual(
                token_image[:8], lfm2_static_frontend.TOKENIZER_MAGIC
            )
            self.assertEqual(
                len(token_image),
                plan["streaming_output"]["tokenizer"]["image_bytes"],
            )
            self.assertEqual(
                plan["streaming_output"]["tokenizer_artifact"],
                token_path.name,
            )
            self.assertTrue(
                (Path(directory) / "lfm2_350m_decode_token_stream.c").is_file()
            )

            c_compiler = shutil.which("cc")
            if c_compiler is None:
                return
            runner_source = Path(directory) / "stream_runner.c"
            runner_source.write_text(
                r'''#include "lfm2_350m_decode_token_stream.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t index;
    uint8_t output[16];
    uint32_t output_bytes;
} state_t;

static int32_t run_token(void *opaque, uint32_t input, uint32_t *output)
{
    static const uint32_t sequence[] = {11754u, 6400u, 7u};
    state_t *state = (state_t *)opaque;
    (void)input;
    if (state->index >= 3u) return -20;
    if ((state->index == 1u && state->output_bytes != 3u) ||
        (state->index == 2u && state->output_bytes != 6u)) return -21;
    *output = sequence[state->index++];
    return 0;
}

static int32_t write_byte(void *opaque, uint8_t value)
{
    state_t *state = (state_t *)opaque;
    if (state->output_bytes >= sizeof(state->output)) return -1;
    state->output[state->output_bytes++] = value;
    return 0;
}

int main(int argc, char **argv)
{
    FILE *stream;
    long size;
    uint8_t *image;
    uint32_t generated = 0;
    state_t state = {0};
    int32_t result;
    static const uint8_t expected[] = {0xe4u, 0xbdu, 0xa0u,
                                      0xe5u, 0xa5u, 0xbdu};
    if (argc != 2) return 1;
    stream = fopen(argv[1], "rb");
    if (stream == NULL || fseek(stream, 0, SEEK_END) != 0) return 2;
    size = ftell(stream);
    if (size <= 0 || fseek(stream, 0, SEEK_SET) != 0) return 3;
    image = (uint8_t *)malloc((size_t)size);
    if (image == NULL || fread(image, 1, (size_t)size, stream) != (size_t)size)
        return 4;
    fclose(stream);
    result = lfm2_350m_decode_generate_stream(
        &state, run_token, image, (size_t)size, &state, write_byte,
        1u, 8u, &generated);
    free(image);
    if (result != 0 || generated != 2u || state.index != 3u ||
        state.output_bytes != sizeof(expected) ||
        memcmp(state.output, expected, sizeof(expected)) != 0) return 5;
    puts("LFM2 tokens streamed before EOS");
    return 0;
}
''',
                encoding="ascii",
            )
            runner = Path(directory) / "stream_runner"
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    directory,
                    str(runner_source),
                    str(Path(directory) / "lfm2_350m_decode_token_stream.c"),
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            streamed = subprocess.run(
                [str(runner), str(token_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("tokens streamed before EOS", streamed.stdout)


if __name__ == "__main__":
    unittest.main()
