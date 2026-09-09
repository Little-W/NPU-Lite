from __future__ import annotations

import importlib.util
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "examples" / "lfm2_350m" / "lfm2_cmodel_chat.py"
SPEC = importlib.util.spec_from_file_location("lfm2_cmodel_chat", FRONTEND)
assert SPEC is not None and SPEC.loader is not None
chat = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = chat
SPEC.loader.exec_module(chat)


class _Tokenizer:
    def __init__(self) -> None:
        self.encoded: list[str] = []
        self.mapping = {
            "<|im_start|>": [10],
            "<|im_end|>": [11],
            "user\n": [12],
            "assistant\n": [13],
            "system\n": [14],
            "你好": [15],
            "再见": [16],
            "\n": [17],
        }

    def encode(self, text: str, *, add_special_tokens: bool) -> object:
        self.assert_add_special_tokens(add_special_tokens)
        self.encoded.append(text)
        return SimpleNamespace(ids=self.mapping.get(text, [100 + len(text)]))

    @staticmethod
    def assert_add_special_tokens(value: bool) -> None:
        if value:
            raise AssertionError("chat frontend must not inject implicit special tokens")

    @staticmethod
    def decode(ids: list[int], *, skip_special_tokens: bool) -> str:
        if not skip_special_tokens:
            raise AssertionError("streaming output must skip control tokens")
        table = {41: "你", 42: "好", 43: "！"}
        return "".join(table.get(value, "") for value in ids)


def _tokenizer() -> object:
    return chat.LFM2Tokenizer(
        tokenizer=_Tokenizer(),
        bos_token_id=1,
        eos_token_ids=frozenset({2}),
        im_start_token_id=10,
        im_end_token_id=11,
        vocabulary_size=1000,
    )


class LFM2CModelChatTests(unittest.TestCase):
    @staticmethod
    def _write_position_package(
        root: Path, *, first: int = 0, count: int = 2
    ) -> Path:
        for name in ("state", "embedding", "weights", "kv"):
            (root / name).write_bytes(b"x")
        variants = []
        for position in range(first, first + count):
            program = root / f"p{position}"
            program.write_bytes(b"x")
            variants.append(
                {
                    "position": position,
                    "valid_tokens": position + 1,
                    "source_file": program.name,
                }
            )
        document = {
            "format": "lfm2_static_decode_position_package_v1",
            "bounded_position_range": {
                "first": first,
                "last": first + count - 1,
                "count": count,
            },
            "runtime": {
                "input_token_l1_address": 0,
                "output_token_l1_address": 0x100,
            },
            "shared_artifacts": {
                "state_init": {"file": "state"},
                "embedding": {"file": "embedding"},
                "weight": {"file": "weights"},
                "kv_rope": {"file": "kv"},
            },
            "variants": variants,
        }
        manifest = root / "positions.json"
        manifest.write_text(json.dumps(document), encoding="utf-8")
        return manifest

    def test_position_package_binds_artifacts_and_contiguous_programs(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            package = chat.load_position_package(self._write_position_package(root))
        self.assertEqual([path.name for path in package.position_programs], ["p0", "p1"])
        self.assertEqual(package.input_token_l1_address, 0)
        self.assertEqual(package.output_token_l1_address, 0x100)

    def test_position_package_rejects_a_nonzero_probe_start(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self._write_position_package(root, first=16, count=1)
            with self.assertRaisesRegex(chat.LFM2CModelChatError, "beginning at position 0"):
                chat.load_position_package(manifest)

    def test_byte_stream_waits_for_a_complete_split_utf8_code_point(self) -> None:
        tokenizer = _tokenizer()
        tokenizer = chat.LFM2Tokenizer(
            tokenizer=tokenizer.tokenizer,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_ids=tokenizer.eos_token_ids,
            im_start_token_id=tokenizer.im_start_token_id,
            im_end_token_id=tokenizer.im_end_token_id,
            vocabulary_size=tokenizer.vocabulary_size,
            token_bytes=tuple(
                b"\xe4\xbd" if index == 41 else b"\xa0" if index == 42 else b""
                for index in range(tokenizer.vocabulary_size)
            ),
        )
        stream = chat.TokenTextStream(tokenizer)
        self.assertEqual(stream.feed(41), "")
        self.assertEqual(stream.feed(42), "你")
        self.assertEqual(stream.finish(), "")

    def test_prompt_keeps_generated_assistant_ids_without_retokenizing(self) -> None:
        tokenizer = _tokenizer()
        messages = [
            chat.ChatMessage(role="user", text="你好"),
            chat.ChatMessage(role="assistant", token_ids=(41, 42)),
            chat.ChatMessage(role="user", text="再见"),
        ]
        prompt = chat.build_chat_prompt(tokenizer, messages)
        self.assertIn(41, prompt)
        self.assertIn(42, prompt)
        self.assertNotIn("你好", tokenizer.tokenizer.encoded[3:])
        self.assertEqual(prompt[0], 1)
        self.assertEqual(prompt[-2:], [10, 13])

    def test_required_program_count_uses_last_prompt_argmax(self) -> None:
        self.assertEqual(chat.required_position_programs(1, 1), 1)
        self.assertEqual(chat.required_position_programs(5, 3), 7)
        with self.assertRaisesRegex(chat.LFM2CModelChatError, "at least one"):
            chat.required_position_programs(0, 1)

    def test_history_trim_removes_only_whole_completed_turns(self) -> None:
        tokenizer = _tokenizer()
        messages = [
            chat.ChatMessage(role="system", text="sys"),
            chat.ChatMessage(role="user", text="你好"),
            chat.ChatMessage(role="assistant", token_ids=(41,)),
            chat.ChatMessage(role="user", text="再见"),
        ]
        trimmed, prompt = chat.trim_chat_history(tokenizer, messages, 13)
        self.assertEqual([item.role for item in trimmed], ["system", "user"])
        self.assertLessEqual(len(prompt), 13)

    def test_runner_streams_last_prompt_output_then_feedback_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            runner = root / "runner.py"
            runner.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "print('LFM2 static decode session CModel STATE_INIT: commands=1 cycles=3', flush=True)\n"
                "print('LFM2 static decode session CModel STEP: position=0 source=prompt input=7 output=99 cycles=11', flush=True)\n"
                "print('LFM2 static decode session CModel STEP: position=1 source=prompt input=8 output=41 cycles=22', flush=True)\n"
                "print('LFM2 static decode session CModel STEP: position=2 source=feedback input=41 output=42 cycles=33', flush=True)\n"
                "print('LFM2 static decode session CModel PASS: steps=3 cycles=33', flush=True)\n",
                encoding="utf-8",
            )
            runner.chmod(runner.stat().st_mode | stat.S_IXUSR)
            artifacts = []
            for name in ("state", "embedding", "weights", "kv", "p0", "p1", "p2"):
                path = root / name
                path.write_bytes(b"x")
                artifacts.append(path)
            config = chat.RunnerConfig(
                executable=runner,
                state_init=artifacts[0],
                embedding=artifacts[1],
                weights=artifacts[2],
                kv=artifacts[3],
                next_token_l1_address=0x100,
                vocabulary_size=1000,
                position_programs=tuple(artifacts[4:]),
            )
            emitted: list[int] = []
            statuses: list[str] = []
            result = chat.CModelSessionRunner(config).run(
                [7, 8], 2, emitted.append, statuses.append
            )
        self.assertEqual(result.generated_token_ids, (41, 42))
        self.assertEqual(emitted, [41, 42])
        self.assertEqual([step.source for step in result.steps], ["prompt", "prompt", "feedback"])
        self.assertEqual(result.total_cycles, 33)
        self.assertGreaterEqual(result.host_wall_seconds, 0.0)
        self.assertEqual(statuses, ["LFM2 static decode session CModel STATE_INIT: commands=1 cycles=3"])

    def test_command_rejects_a_short_position_bank(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            paths = []
            for name in ("runner", "state", "embedding", "weights", "kv", "p0"):
                path = root / name
                path.write_bytes(b"x")
                paths.append(path)
            config = chat.RunnerConfig(
                executable=paths[0],
                state_init=paths[1],
                embedding=paths[2],
                weights=paths[3],
                kv=paths[4],
                next_token_l1_address=0,
                vocabulary_size=8,
                position_programs=(paths[5],),
            )
            with self.assertRaisesRegex(chat.LFM2CModelChatError, "needs 2"):
                chat.CModelSessionRunner(config).command_for([1], 2)

    def test_runner_accepts_a_configured_terminal_token_before_limit(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            runner = root / "runner.py"
            runner.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "assert '--stop-token' in sys.argv\n"
                "print('LFM2 static decode session CModel STEP: position=0 source=prompt input=7 output=2 cycles=11', flush=True)\n"
                "print('LFM2 static decode session CModel PASS: steps=1 stopped=1', flush=True)\n",
                encoding="utf-8",
            )
            runner.chmod(runner.stat().st_mode | stat.S_IXUSR)
            artifacts = []
            for name in ("state", "embedding", "weights", "kv", "p0", "p1"):
                path = root / name
                path.write_bytes(b"x")
                artifacts.append(path)
            config = chat.RunnerConfig(
                executable=runner,
                state_init=artifacts[0],
                embedding=artifacts[1],
                weights=artifacts[2],
                kv=artifacts[3],
                next_token_l1_address=0x100,
                vocabulary_size=1000,
                position_programs=tuple(artifacts[4:]),
                stop_token_ids=(2,),
            )
            result = chat.CModelSessionRunner(config).run([7], 2)
        self.assertEqual(result.generated_token_ids, (2,))


if __name__ == "__main__":
    unittest.main()
