import struct
import unittest

from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_soc_staged_package


class Qwen25SocStagedPackageTest(unittest.TestCase):
    def test_npu_argmax_covers_full_vocabulary(self) -> None:
        programs = qwen25_soc_staged_package._npu_argmax_programs(151_936)
        self.assertEqual([len(program) // 16 for program in programs], [250, 250, 94])
        argmax_commands = sum(len(program) // 16 for program in programs)
        self.assertEqual(argmax_commands, (151_936 + 255) // 256)
        first_low, first_high = struct.unpack_from("<QQ", programs[0], 0)
        first_payload = first_low | ((first_high & 0xFFFF) << 64)
        self.assertEqual((first_payload >> 12) & 1, 1)
        _last_low, last_high = struct.unpack_from("<QQ", programs[-1], len(programs[-1]) - 16)
        self.assertEqual((last_high >> 58) & 0x3F, npu_assembler.OPCODE_FIELDS[("complex", "ARGMAX")])


if __name__ == "__main__":
    unittest.main()
