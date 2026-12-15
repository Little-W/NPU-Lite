from __future__ import annotations

import struct
import unittest

from compiler.tvm_backend import qwen25_mqr4_soc_relocation as relocation


SOURCE_BASE = 0x0010_0000
SOURCE_BYTES = 1024
GUARD_BASE = 0x0010_0000_0000
GUARD_BYTES = 0x4000
TARGET_BASE = GUARD_BASE + 0x800
TARGET_BYTES = SOURCE_BYTES


def _command(opcode: int, payload: int, *, dtype: int = 2,
             payload_high: int = 0, command_id: int = 0) -> bytes:
    high = (
        payload_high
        | (dtype << 16)
        | (command_id << 48)
        | (opcode << 58)
    )
    return struct.pack("<QQ", payload, high)


def _document() -> dict:
    return {
        "main_graph_mqr4_v2": {
            "enabled": True,
            "linear_count": 2,
            "descriptor_pointer_layout": "cmodel_full_token_physical",
            "soc_descriptor_relocation_required": True,
            "linears": [
                {
                    "name": "q_proj",
                    "descriptor_parameter_offset": 64,
                    "descriptor_bytes": 256,
                },
                {
                    "name": "down_proj",
                    "descriptor_parameter_offset": 512,
                    "descriptor_bytes": 512,
                },
            ],
        }
    }


def _relocate(commands: bytes, document: dict | None = None,
              **overrides: int) -> relocation.RelocationResult:
    arguments = {
        "source_parameter_base": SOURCE_BASE,
        "source_parameter_bytes": SOURCE_BYTES,
        "target_parameter_base": TARGET_BASE,
        "target_parameter_bytes": TARGET_BYTES,
        "axi_guard_base": GUARD_BASE,
        "axi_guard_bytes": GUARD_BYTES,
    }
    arguments.update(overrides)
    return relocation.relocate_external_descriptors(
        commands, _document() if document is None else document, **arguments
    )


class Qwen25Mqr4SocRelocationTests(unittest.TestCase):
    def test_relocates_only_external_descriptor_pointer_words(self) -> None:
        commands = b"".join((
            _command(0, 0x0123456789ABCDEF, dtype=1, command_id=3),
            _command(50, SOURCE_BASE + 64, command_id=4),
            _command(48, SOURCE_BASE + 512, command_id=5),
            _command(48, SOURCE_BASE + 768, command_id=6),
        ))
        result = _relocate(commands)

        self.assertEqual(result.relocated_commands, 3)
        self.assertEqual(result.source_parameter_base, SOURCE_BASE)
        self.assertEqual(result.source_parameter_bytes, SOURCE_BYTES)
        self.assertEqual(result.target_parameter_base, TARGET_BASE)
        self.assertEqual(result.target_parameter_bytes, TARGET_BYTES)
        self.assertEqual(result.commands[:16], commands[:16])

        changed = set()
        for index in range(4):
            before = commands[index * 16:(index + 1) * 16]
            after = result.commands[index * 16:(index + 1) * 16]
            if before != after:
                changed.add(index)
                self.assertEqual(after[8:], before[8:])
                old = struct.unpack_from("<Q", before)[0]
                new = struct.unpack_from("<Q", after)[0]
                self.assertEqual(new, TARGET_BASE + old - SOURCE_BASE)
                self.assertGreaterEqual(old, SOURCE_BASE)
                self.assertLessEqual(old + relocation.DESCRIPTOR_BYTES,
                                     SOURCE_BASE + SOURCE_BYTES)
                self.assertGreaterEqual(new, TARGET_BASE)
                self.assertLessEqual(new + relocation.DESCRIPTOR_BYTES,
                                     TARGET_BASE + TARGET_BYTES)
                self.assertGreaterEqual(new, GUARD_BASE)
                self.assertLessEqual(new + relocation.DESCRIPTOR_BYTES,
                                     GUARD_BASE + GUARD_BYTES)
        self.assertEqual(changed, {1, 2, 3})

    def test_relocates_declared_final_norm_descriptor(self) -> None:
        document = _document()
        document["main_graph_mqr4_v2"]["additional_external_descriptors"] = [
            {"offset": 1024, "bytes": 256}
        ]
        commands = b"".join((
            _command(50, SOURCE_BASE + 1024, command_id=1),
            _command(48, SOURCE_BASE + 64, command_id=2),
            _command(48, SOURCE_BASE + 512, command_id=3),
            _command(48, SOURCE_BASE + 768, command_id=4),
        ))
        result = _relocate(
            commands, document, source_parameter_bytes=1536,
            target_parameter_bytes=1536,
        )
        self.assertEqual(result.relocated_commands, 4)
        self.assertEqual(
            struct.unpack_from("<Q", result.commands, 0)[0],
            TARGET_BASE + 1024,
        )

    def test_non_mqr4_image_is_byte_exact_passthrough(self) -> None:
        commands = _command(0, 123, dtype=1)
        result = _relocate(commands, {})
        self.assertIs(result.commands, commands)
        self.assertEqual(result.relocated_commands, 0)

    def test_external_command_requires_relocation_metadata(self) -> None:
        with self.assertRaisesRegex(
            relocation.Qwen25Mqr4SocRelocationError,
            "require enabled MQR4 relocation metadata",
        ):
            _relocate(_command(48, SOURCE_BASE + 64), {})

    def test_rejects_pointer_outside_declared_descriptor_ranges(self) -> None:
        commands = b"".join((
            _command(50, SOURCE_BASE + 128),
            _command(48, SOURCE_BASE + 512),
            _command(48, SOURCE_BASE + 768),
        ))
        with self.assertRaisesRegex(
            relocation.Qwen25Mqr4SocRelocationError,
            "outside the declared MQR4 descriptor ranges",
        ):
            _relocate(commands)

    def test_rejects_pointer_outside_source_static_parameter_image(self) -> None:
        commands = b"".join((
            _command(50, SOURCE_BASE - 64),
            _command(48, SOURCE_BASE + 512),
            _command(48, SOURCE_BASE + 768),
        ))
        with self.assertRaisesRegex(
            relocation.Qwen25Mqr4SocRelocationError,
            "outside the source static parameter image",
        ):
            _relocate(commands)

    def test_rejects_missing_and_duplicate_descriptor_commands(self) -> None:
        cases = {
            "absent": b"".join((
                _command(50, SOURCE_BASE + 64),
                _command(48, SOURCE_BASE + 512),
            )),
            "more than once": b"".join((
                _command(50, SOURCE_BASE + 64),
                _command(48, SOURCE_BASE + 512),
                _command(48, SOURCE_BASE + 512),
                _command(48, SOURCE_BASE + 768),
            )),
        }
        for message, commands in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(
                    relocation.Qwen25Mqr4SocRelocationError, message
                ):
                    _relocate(commands)

    def test_rejects_malformed_external_command_header(self) -> None:
        valid_tail = b"".join((
            _command(48, SOURCE_BASE + 512),
            _command(48, SOURCE_BASE + 768),
        ))
        for bad in (
            _command(50, SOURCE_BASE + 64, dtype=1),
            _command(50, SOURCE_BASE + 64, payload_high=1),
        ):
            with self.subTest(command=bad.hex()):
                with self.assertRaisesRegex(
                    relocation.Qwen25Mqr4SocRelocationError,
                    "malformed external pointer",
                ):
                    _relocate(bad + valid_tail)

    def test_rejects_target_section_outside_package_guard(self) -> None:
        commands = b"".join((
            _command(50, SOURCE_BASE + 64),
            _command(48, SOURCE_BASE + 512),
            _command(48, SOURCE_BASE + 768),
        ))
        with self.assertRaisesRegex(
            relocation.Qwen25Mqr4SocRelocationError,
            "outside the Q25FUL1 AXI guard",
        ):
            _relocate(commands, target_parameter_base=GUARD_BASE + GUARD_BYTES)

    def test_rejects_descriptor_that_leaves_target_static_section(self) -> None:
        commands = b"".join((
            _command(50, SOURCE_BASE + 64),
            _command(48, SOURCE_BASE + 512),
            _command(48, SOURCE_BASE + 768),
        ))
        with self.assertRaisesRegex(
            relocation.Qwen25Mqr4SocRelocationError,
            "leaves the static parameter image",
        ):
            _relocate(commands, target_parameter_bytes=768)

    def test_rejects_inconsistent_or_overlapping_metadata(self) -> None:
        commands = b"".join((
            _command(50, SOURCE_BASE + 64),
            _command(48, SOURCE_BASE + 512),
            _command(48, SOURCE_BASE + 768),
        ))
        count = _document()
        count["main_graph_mqr4_v2"]["linear_count"] = 1
        overlap = _document()
        overlap["main_graph_mqr4_v2"]["linears"][1][
            "descriptor_parameter_offset"
        ] = 256
        for document, message in (
            (count, "linear_count"),
            (overlap, "overlap"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(
                    relocation.Qwen25Mqr4SocRelocationError, message
                ):
                    _relocate(commands, document)


if __name__ == "__main__":
    unittest.main()
