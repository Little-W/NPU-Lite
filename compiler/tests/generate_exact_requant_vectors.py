"""Independent exact rational oracle for QFR2 integer RTL/CModel checks."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import random
import struct


def number(bits):
    e = (bits >> 23) & 255
    if e == 255:
        raise ValueError('non-finite')
    m = (bits & 0x7fffff) | (0x800000 if e else 0)
    n = Fraction(m) * Fraction(2) ** ((e if e else 1) - 150)
    return -n if bits >> 31 else n


def oracle(x, scale, zero, lower, upper):
    # Fraction.__round__ uses exact ties-to-even; no float division/reciprocal.
    return max(lower, min(upper, round(number(x) / number(scale)) + zero))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261108)
    vectors = []
    scales = [1, 0x007fffff, 0x00800000, 0x33800000, 0x3e99999a,
              0x3f000000, 0x3f800000, 0x41800000, 0x7f7fffff]
    fixed = [0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000,
             0x3f000000, 0xbf000000, 0x3fc00000, 0xbfc00000, 0x7f7fffff, 0xff7fffff]
    for scale in scales:
        for zero in (-32768, -1, 0, 1, 32767):
            for x in fixed:
                vectors.append((x, scale, zero, -32768, 32767))
        # Exact half-code boundaries and adjacent binary32 bit patterns.
        for q in (0, 1, 2, 3, 126, 127, 128, 32766, 32767, 65534):
            real = float((Fraction(q) + Fraction(1, 2)) * number(scale))
            try:
                bits = struct.unpack('<I', struct.pack('<f', real))[0]
            except OverflowError:
                continue
            for offset in (-1, 0, 1):
                for sign in (0, 0x80000000):
                    x = max(0, bits + offset) | sign
                    if (x >> 23) & 255 != 255:
                        vectors.append((x, scale, 0, -32768, 32767))
    for _ in range(24000):
        x = rng.getrandbits(32)
        if (x >> 23) & 255 == 255:
            x &= ~0x00800000
        scale = rng.randrange(1, 0x7f800000)
        low, high = (-128, 127) if rng.randrange(2) else (-32768, 32767)
        vectors.append((x, scale, rng.randint(low, high), low, high))
    invalid = [(0x7f800000, 0x3f800000), (0xff800000, 0x3f800000),
               (0x7fc00001, 0x3f800000), (0x3f800000, 0),
               (0x3f800000, 0xbf800000), (0x3f800000, 0x7f800000)]
    with (args.output/'exact_vectors.txt').open('w') as out:
        for x, scale, zero, lo, hi in vectors:
            out.write(f'{x:08x} {scale:08x} {zero} {lo} {hi} {oracle(x,scale,zero,lo,hi)} 0\n')
        for x, scale in invalid:
            out.write(f'{x:08x} {scale:08x} 0 -32768 32767 0 1\n')
    # Aligned, fixed-scale rows for the real L1 stream test.
    with (args.output/'exact_rows.txt').open('w') as out:
        for scale in scales:
            for bits in (8, 16):
                lo, hi = (-128, 127) if bits == 8 else (-32768, 32767)
                zero = -17 if bits == 16 else 5
                out.write(f'{scale:08x} {zero} {lo} {hi} {bits}\n')
                for i in range(256):
                    x = fixed[i] if i < len(fixed) else rng.getrandbits(32)
                    if (x >> 23) & 255 == 255:
                        x &= ~0x00800000
                    out.write(f'{x:08x} {oracle(x,scale,zero,lo,hi)}\n')
    (args.output/'vector_manifest.json').write_text(json.dumps(dict(
        generator='exact Fraction rational RNE', seed=20261108,
        finite_cases=len(vectors), invalid_cases=len(invalid), rows=len(scales)*2,
        row_elements=256), indent=2)+'\n')
    print((args.output/'vector_manifest.json').read_text())


if __name__ == '__main__':
    main()
