"""Independent binary16/binary32 to integer RNE vectors for the RTL word unit.

Uses exact IEEE values promoted to binary64 and multiplication by powers of
two; there is no intermediate precision loss before Python's ties-to-even
integer rounding. This does not reuse the RTL's exponent or shift algorithm.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct


def convert(bits, half, fraction):
    fmt = "e" if half else "f"
    width = 2 if half else 4
    value = struct.unpack("<" + fmt, bits.to_bytes(width, "little"))[0]
    limit = 1 << (15 if half else 31)
    if math.isnan(value):
        return 0
    if math.isinf(value):
        integer = -limit if value < 0 else limit - 1
    else:
        integer = max(-limit, min(limit - 1, round(math.ldexp(value, fraction))))
    return integer & ((1 << (16 if half else 32)) - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256()
    count = 0
    with args.output.open("wb") as output:
        def emit(half, fraction, codes):
            nonlocal count
            width = 16 if half else 32
            data = sum(x << (i * width) for i, x in enumerate(codes))
            expected = sum(convert(x, half, fraction) << (i * width)
                           for i, x in enumerate(codes))
            record = (int(half) << 133) | (fraction << 128) | (data << 64) | expected
            line = f"{record:034x}\n".encode()
            output.write(line)
            digest.update(line)
            count += 1
        # Every binary16 pattern and every supported fraction_bits value.
        for fraction in range(32):
            for first in range(0, 65536, 4):
                emit(True, fraction, range(first, first + 4))
        mantissas = (0, 1, 0x3fffff, 0x400000, 0x7ffffe, 0x7fffff)
        for fraction in range(32):
            for exponent in range(256):
                for mantissa in mantissas:
                    positive = (exponent << 23) | mantissa
                    emit(False, fraction, (positive, positive | 0x80000000))
        # Alternate formats/fraction bits to verify metadata pipeline alignment.
        rng = random.Random(20261023)
        for i in range(32768):
            half = bool(i & 1)
            emit(half, rng.randrange(32),
                 [rng.getrandbits(16 if half else 32) for _ in range(4 if half else 2)])
    print(json.dumps({"beats": count, "sha256": digest.hexdigest(),
                      "fp16_exhaustive_values": 65536 * 32,
                      "fp32_exponent_corner_values": 32 * 256 * len(mantissas) * 2,
                      "mixed_random_beats": 32768}))


if __name__ == "__main__":
    main()
