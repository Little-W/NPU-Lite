import struct
import unittest

from compiler.traditional import npu_assembler as asm
from compiler.tvm_backend.npu_program_entrypoints import (
    ProgramEntrypointError, insert_prefill_barrier,
)
from compiler.tvm_backend import qwen25_static_full_package as package
from compiler.tvm_backend import qwen25_reusable_context_abi as abi


def control(name, opcode, **fields):
    return dict(name=name, engine="control", opcode=opcode,
                fields={"control": fields}, flags={"ordered": True})


class ProgramEntrypointTests(unittest.TestCase):
    def test_windows_are_restored_on_both_paths_without_graph_duplication(self):
        ops = [control("w", "SET_WEIGHT_WINDOW", weight_window=11),
               control("k", "SET_KV_WINDOW", kv_window=1),
               control("head", "NOP")]
        result, entry = insert_prefill_barrier(ops, before_operation="head")
        self.assertEqual(entry["prefill_command_count"], 5)
        self.assertEqual(entry["inserted_commands"], 5)
        self.assertEqual(result[4]["opcode"], "GLOBAL_FENCE")
        self.assertEqual(result[5]["fields"]["control"], {"weight_window": 11})
        self.assertEqual(result[6]["fields"]["control"], {"kv_window": 1})
        self.assertEqual(result[-1], ops[-1])
        self.assertEqual(len(ops), 3)

    def test_conditional_window_cannot_be_guessed(self):
        ops = [control("guard", "CONTEXT_GUARD", predicate="position_ne",
                       compare_value=0, skip_commands=1),
               control("w", "SET_WEIGHT_WINDOW", weight_window=3), control("head", "NOP")]
        with self.assertRaisesRegex(ProgramEntrypointError, "conditional"):
            insert_prefill_barrier(ops, before_operation="head")
        ops.insert(2, control("known", "SET_WEIGHT_WINDOW", weight_window=2))
        _, entry = insert_prefill_barrier(ops, before_operation="head")
        self.assertEqual(entry["full_boundary_windows"]["weight"], 2)

    def test_boundary_cannot_cut_loop_or_guard(self):
        for ops in (
            [control("loop", "CONTEXT_LOOP_BEGIN"), control("head", "NOP")],
            [control("guard", "CONTEXT_GUARD", predicate="position_ne",
                     compare_value=0, skip_commands=2), control("head", "NOP")],
        ):
            with self.assertRaisesRegex(ProgramEntrypointError, "cuts"):
                insert_prefill_barrier(ops, before_operation="head")

    def test_loop_body_executes_at_least_once_but_guarded_writes_stay_unknown(self):
        ops = [control("loop", "CONTEXT_LOOP_BEGIN", body_commands=1, chunk_log2=7),
               control("kv", "SET_KV_WINDOW", kv_window=3),
               control("end", "CONTEXT_LOOP_END"), control("head", "NOP")]
        _, entry = insert_prefill_barrier(ops, before_operation="head")
        self.assertEqual(entry["full_boundary_windows"]["kv"], 3)
        ops.insert(1, control("guard", "CONTEXT_GUARD", predicate="position_ne",
                              compare_value=0, skip_commands=1))
        with self.assertRaisesRegex(ProgramEntrypointError, "conditional"):
            insert_prefill_barrier(ops, before_operation="head")
        ops.insert(1, control("nested", "CONTEXT_LOOP_BEGIN"))
        with self.assertRaisesRegex(ProgramEntrypointError, "nested"):
            insert_prefill_barrier(ops, before_operation="head")

    def test_descriptor_legacy_and_optional_extension_roundtrip(self):
        old = abi.for_reusable_capacity(32768, command_offset=512, command_count=20)
        self.assertEqual(abi.unpack(old.pack()).prefill_command_count, 0)
        new = abi.for_reusable_capacity(32768, command_offset=512, command_count=20,
                                        prefill_command_count=12)
        self.assertEqual(abi.unpack(new.pack()).prefill_command_count, 12)
        self.assertEqual(new.pack()[:136], old.pack()[:136])
        for count in (-1, 1, 2, 20, 21, True):
            with self.assertRaises(abi.ReusableContextAbiError):
                abi.for_reusable_capacity(32768, command_offset=512, command_count=20,
                                         prefill_command_count=count)
        bad = bytearray(new.pack()); bad[144] = 2
        with self.assertRaises(abi.ReusableContextAbiError): abi.unpack(bad)

    def test_encoded_prefix_requires_exact_zero_windows_and_fence(self):
        patch = struct.pack("<QQ", package.CONTEXT_PATCH_MAGIC | (128 << 48),
                            (53 << 58) | (2 << 16))
        online = struct.pack("<QQ", 0, (49 << 58) | (3 << 16))
        footer = [control("w", "SET_WEIGHT_WINDOW"), control("k", "SET_KV_WINDOW"),
                  control("f", "GLOBAL_FENCE", engine_mask=15), control("head", "NOP")]
        _, image = asm.compile_document(dict(schema_version=1, operations=footer, tensors={}))
        image = patch + online + image
        self.assertEqual(package.validate_prefill_command_prefix(image, 5)["command_bytes"], 80)
        for count in (0, 2, 4, 6):
            with self.assertRaises(package.Qwen25StaticFullPackageError):
                package.validate_prefill_command_prefix(image, count)
        for index in (2, 3, 4):
            bad = bytearray(image); bad[index * 16] = 1
            with self.assertRaises(package.Qwen25StaticFullPackageError):
                package.validate_prefill_command_prefix(bad, 5)


if __name__ == "__main__": unittest.main()
