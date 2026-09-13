from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))

import qwen25_multiturn_contract as contract
import qwen25_soc_three_turn_acceptance as acceptance
import qwen25_static_full_package as package


ORACLE = ROOT / "tests/data/qwen25_awq_oracle_three_turn_long.json"


class Qwen25SocThreeTurnAcceptanceTests(unittest.TestCase):
    def test_header_embeds_byte_decoded_oracle_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            oracle, _ = self._oracle_fixture(root)
            tokenizer = root / "tokenizer.json"
            required = sorted({
                token
                for turn in json.loads(oracle.read_text())["turns"]
                for token in turn["expected_token_ids"]
            } | {99461})
            alphabet = list(acceptance._byte_decoder())
            vocabulary = {
                alphabet[index // len(alphabet)] + alphabet[index % len(alphabet)]: token
                for index, token in enumerate(value for value in required if value != 151645)
            }
            tokenizer.write_text(json.dumps({
                "model": {"type": "BPE", "vocab": vocabulary},
                "added_tokens": [{
                    "id": 151645,
                    "content": "<|im_end|>",
                    "special": True,
                }],
            }), encoding="utf-8")
            header = root / "oracle.h"
            acceptance.emit_c_header(
                contract.load_contract(oracle, expected_turns=3), header, tokenizer
            )
            text = header.read_text(encoding="utf-8")
            self.assertIn("qwen25_oracle_text_bytes", text)
            self.assertIn("qwen25_oracle_text_records", text)
            self.assertIn("UINT32_C(99461)", text)
            self.assertIn("{UINT32_C(151645),", text)

    def _oracle_fixture(self, root: Path) -> tuple[Path, Path]:
        document = json.loads(ORACLE.read_text(encoding="utf-8"))
        source = root / "gpu.log"
        lines = []
        for turn in document["turns"]:
            for index, token in enumerate(turn["expected_token_ids"]):
                lines.append(
                    f"QWEN_PYTHON_TOKEN_TRACE index={index} token_id={token}\n"
                )
        source.write_text("".join(lines), encoding="utf-8")
        document["source"]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        oracle = root / "oracle.json"
        oracle.write_text(json.dumps(document), encoding="utf-8")
        return oracle, source

    def _full_package_fixture(self, root: Path, position_count: int = 1129) -> tuple[Path, Path]:
        capacity = 1129
        stride = 12288
        table_offset = package.HEADER_BYTES
        commands_offset = package._align(
            table_offset + position_count * package.POSITION_RECORD_BYTES
        )
        embedding_offset = package._align(commands_offset + position_count * 16)
        weights_offset = embedding_offset + 64
        constants_offset = weights_offset + 64
        tokenizer_offset = constants_offset + 64
        kv_offset = tokenizer_offset + 64
        total_bytes = kv_offset + capacity * stride
        header = package.HEADER.pack(
            package.MAGIC, package.VERSION, package.HEADER_BYTES,
            package.POSITION_RECORD_BYTES, position_count, 0, capacity, 151936,
            24, 2, 64, 2, stride, 0x10000, 0x17FC0,
            package.FLAG_POSITION_SPECIALIZED | package.FLAG_KV_RING, 0,
            total_bytes, table_offset, commands_offset, embedding_offset,
            weights_offset, constants_offset, tokenizer_offset, kv_offset,
            bytes(32),
        )
        image = bytearray(total_bytes)
        image[:len(header)] = header
        for index in range(position_count):
            record = package.POSITION_RECORD.pack(
                index, min(index + 1, capacity), commands_offset + index * 16, 1,
                index % capacity, 50_000_000, bytes([index & 0xFF]) * 32,
            )
            offset = table_offset + index * package.POSITION_RECORD_BYTES
            image[offset:offset + len(record)] = record
        digest_offset = package.HEADER.size - 32
        digest = hashlib.sha256(image).digest()
        image[digest_offset:digest_offset + 32] = digest
        binary = root / "full.bin"
        binary.write_bytes(image)
        manifest = {
            "format": package.FORMAT,
            "package_sha256": hashlib.sha256(image).hexdigest(),
            "validation_scope": "complete numerical token graph; no activation replay",
            "staged_activation_replay": False,
            "generation_policy": dict(package.OFFICIAL_SAMPLING_POLICY),
            "runtime": {
                "persistent_session": True,
                "address_roots_configured_once": True,
                "cpu_large_tensor_bytes_per_token": 0,
                "cpu_candidate_bytes_per_token": 160,
                "cpu_tensor_math": False,
                "cpu_fixed_point_candidate_sampling": True,
                "sampling_overlap": "next_token_invariant_prefetch",
                "uart_token_after_each_completed_program": True,
            },
            "positions": [{"position": index} for index in range(position_count)],
        }
        manifest_path = root / "full.bin.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return binary, manifest_path

    def test_long_gpu_oracle_has_shared_limit_and_phase_counts(self) -> None:
        oracle = contract.load_contract(ORACLE, expected_turns=3)
        plan = contract.execution_plan(oracle)
        self.assertEqual([len(turn.expected_tokens) for turn in oracle.turns], [61, 83, 94])
        self.assertEqual(sum(len(turn.expected_tokens) for turn in oracle.turns), 238)
        self.assertEqual(oracle.maximum_generated_tokens_total, 1024)
        self.assertEqual(len(plan), 343)
        document = json.loads(ORACLE.read_text(encoding="utf-8"))
        self.assertEqual(
            [len(turn["prompt_delta_token_ids"]) for turn in document["turns"]],
            [46, 33, 29],
        )
        self.assertEqual(
            [len(turn.expected_tokens) - 1 for turn in oracle.turns],
            [60, 82, 93],
        )
        self.assertEqual(oracle.turns[2].expected_tokens[4], 20412)

    def test_preflight_accepts_only_complete_full_package(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            oracle, source = self._oracle_fixture(root)
            binary, manifest = self._full_package_fixture(root)
            result = acceptance.validate_acceptance(binary, manifest, oracle, source)
            self.assertEqual(result["package_magic"], "Q25FUL1")
            self.assertEqual(result["required_position_programs"], 343)
            self.assertEqual(result["tie_safe_position_programs"], 1129)
            self.assertEqual(result["prompt_tokens"], [46, 33, 29])
            self.assertEqual(result["generated_tokens"], [61, 83, 94])

            staged = root / "staged.bin"
            staged.write_bytes(b"Q25STG1\0" + bytes(256))
            with self.assertRaisesRegex(acceptance.Qwen25SocAcceptanceError,
                                        "Q25STG1 activation-replay"):
                acceptance.validate_acceptance(staged, manifest, oracle, source)

    def test_preflight_rejects_insufficient_positions_and_changed_gpu_log(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            oracle, source = self._oracle_fixture(root)
            binary, manifest = self._full_package_fixture(root, position_count=1128)
            with self.assertRaisesRegex(acceptance.Qwen25SocAcceptanceError,
                                        "tie-safe three-turn cap requires 1129"):
                acceptance.validate_acceptance(binary, manifest, oracle, source)
            source.write_text(source.read_text() + "changed\n", encoding="utf-8")
            with self.assertRaisesRegex(acceptance.Qwen25SocAcceptanceError,
                                        "SHA-256 mismatch"):
                acceptance.validate_acceptance(binary, manifest, oracle, source)

    def test_contract_rejects_per_turn_limit_disguised_as_shared_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "oracle.json"
            document = json.loads(ORACLE.read_text(encoding="utf-8"))
            document["generation"]["maximum_generated_tokens_total"] = 200
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(contract.Qwen25MultiturnContractError,
                                        "generated-token total"):
                contract.load_contract(path)


if __name__ == "__main__":
    unittest.main()
