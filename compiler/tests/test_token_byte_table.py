import ctypes
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from compiler.tvm_backend.token_byte_table import compile_table, replace_package_tokenizer


class Table(ctypes.Structure):
    _fields_ = [("records", ctypes.c_void_p), ("blob", ctypes.c_void_p),
                ("blob_bytes", ctypes.c_uint64), ("vocabulary_size", ctypes.c_uint32)]


class TokenByteTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.library = Path(cls.temporary.name) / "decode.so"
        root = Path(__file__).resolve().parents[2]
        subprocess.run(["cc", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        "-I" + str(root / "driver/include"),
                        str(root / "driver/src/npu_token_bytes.c"),
                        str(root / "driver/src/npu_token_uart.c"), "-o", str(cls.library)], check=True)
        cls.lib = ctypes.CDLL(str(cls.library))
        cls.lib.npu_token_bytes_init.argtypes = [ctypes.POINTER(Table), ctypes.c_void_p,
                                                ctypes.c_uint64, ctypes.c_uint32]
        cls.lib.npu_token_bytes_lookup.argtypes = [ctypes.POINTER(Table), ctypes.c_uint32,
                                                  ctypes.POINTER(ctypes.c_void_p),
                                                  ctypes.POINTER(ctypes.c_uint32)]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def source(self):
        return json.dumps(dict(decoder={"type": "ByteLevel"}, model={"type": "BPE",
            "vocab": {"A": 0, "Ġ": 1, "æ": 2, "Ĥ": 3, "¨": 4}}, added_tokens=[
                {"id": 6, "content": "<|im_end|>", "special": True},
                {"id": 7, "content": "你好", "special": False}]), ensure_ascii=False).encode()

    def initialize(self, data):
        self.buffer = ctypes.create_string_buffer(data)
        table = Table()
        result = self.lib.npu_token_bytes_init(ctypes.byref(table), self.buffer, len(data), 10)
        return result, table

    def lookup(self, table, token):
        data, count = ctypes.c_void_p(), ctypes.c_uint32()
        result = self.lib.npu_token_bytes_lookup(ctypes.byref(table), token,
                                                ctypes.byref(data), ctypes.byref(count))
        return result, ctypes.string_at(data, count.value) if result == 0 else None

    def test_cpu_reads_raw_fragments_specials_and_added_literal(self):
        result, table = self.initialize(compile_table(self.source(), 10))
        self.assertEqual(result, 0)
        pieces = [self.lookup(table, token)[1] for token in (0, 1, 2, 3, 4, 7)]
        self.assertEqual(b"".join(pieces), "A 您你好".encode())
        self.assertEqual(pieces[2:5], [b"\xe6", b"\x82", b"\xa8"])
        self.assertEqual(self.lookup(table, 6), (0, b""))
        for token in (5, 8, 9, 10, 0xffffffff):
            self.assertEqual(self.lookup(table, token)[0], -1)

    def test_real_uart_writer_preserves_fragments_and_special_empty_frame(self):
        class Event(ctypes.Structure):
            _fields_ = [("turn", ctypes.c_uint32), ("index", ctypes.c_uint32),
                        ("token", ctypes.c_uint32), ("context_length", ctypes.c_uint32),
                        ("overlapped", ctypes.c_uint32), ("program_cycles", ctypes.c_uint64)]
        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint8)
        function = self.lib.npu_token_uart_emit
        function.argtypes = [ctypes.POINTER(Table), ctypes.POINTER(Event), callback, ctypes.c_void_p]
        _, table = self.initialize(compile_table(self.source(), 10))
        for token, expected in [(2, b"\xe6"), (7, "你好".encode()), (6, b"")]:
            output = bytearray()
            writer = callback(lambda _, byte: output.append(byte) or 0)
            event = Event(1, 0, token, 30, 1, 12345678901234)
            self.assertEqual(function(ctypes.byref(table), ctypes.byref(event), writer, None), 0)
            head = f"\x1b]777;Q25T;1;0;{token};30;12345678901234;1;{len(expected)}\x07".encode()
            self.assertEqual(output, head + expected)
        failure = callback(lambda _, byte: -1)
        self.assertEqual(function(ctypes.byref(table), ctypes.byref(event), failure, None), -1)

    def test_rejects_corrupt_header_and_record_bounds(self):
        data = compile_table(self.source(), 10)
        for offset, value in [(8, 2), (12, 63), (16, 9), (20, 16), (24, 0), (28, 1),
                              (32, 63), (40, 100), (48, 0xffffffff), (56, len(data) + 1)]:
            corrupted = bytearray(data)
            struct.pack_into("<I", corrupted, offset, value)
            self.assertEqual(self.initialize(bytes(corrupted))[0], -1, offset)
        for offset, flags in [(0xffffffff, 0x80000001), (0, 0x80001001), (0, 0xc0000001), (0, 1)]:
            corrupted = bytearray(data)
            struct.pack_into("<II", corrupted, 64, offset, flags)
            result, table = self.initialize(bytes(corrupted))
            self.assertEqual(result, 0)
            self.assertEqual(self.lookup(table, 0)[0], -1)

    def test_package_upgrade_preserves_all_non_tokenizer_bytes(self):
        root = Path(self.temporary.name)
        source, package, output = [root / name for name in ("tokenizer.json", "source.bin", "new.bin")]
        raw = self.source()
        source.write_bytes(raw)
        image = bytearray((i * 17 % 256) for i in range(4096))
        image[:8] = b"Q25FUL2\0"
        struct.pack_into("<I", image, 32, 10)
        struct.pack_into("<Q", image, 72, len(image))
        struct.pack_into("<QQ", image, 120, 1024, 3072)
        image[1024:1024 + len(raw)] = raw
        package.write_bytes(image)
        report = replace_package_tokenizer(package, source, output)
        upgraded = output.read_bytes()
        self.assertEqual(package.read_bytes(), image)
        self.assertEqual(upgraded[:136], image[:136])
        self.assertEqual(upgraded[168:1024], image[168:1024])
        self.assertEqual(upgraded[1024 + len(raw):], image[1024 + len(raw):])
        digest = upgraded[136:168]
        zeroed = upgraded[:136] + bytes(32) + upgraded[168:]
        self.assertEqual(digest, hashlib.sha256(zeroed).digest())
        self.assertTrue(report["unchanged_kv"])
        with self.assertRaises(ValueError):
            replace_package_tokenizer(package, source, output)

    def test_rejects_unsupported_tokenizer_and_unbounded_piece(self):
        document = json.loads(self.source())
        document["decoder"]["type"] = "WordPiece"
        with self.assertRaises(ValueError):
            compile_table(json.dumps(document).encode(), 10)
        with self.assertRaises(ValueError):
            compile_table(self.source(), 10, pad_to=64)
        document = json.loads(self.source())
        document["model"]["vocab"]["A" * 4097] = 9
        with self.assertRaises(ValueError):
            compile_table(json.dumps(document).encode(), 10)


if __name__ == "__main__":
    unittest.main()
