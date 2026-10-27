"""Task-service cost calibration from bounded RTL traces and explicit fallbacks.

Analytical costs are screening estimates. They cannot certify token/s, semantic
correctness, or timing closure. Profiles record the implementation provenance.
"""
from __future__ import annotations

from collections import defaultdict
from math import ceil, prod
import re
from statistics import median

from compiler.traditional.npu_assembler import (
    ACT_FUNCTION_CODES, COMPLEX_SLICE_ROLE_CODES, OPCODES, DTYPE_CODES, DTYPE_BITS,
)

ENGINE = {'dma': 1, 'matrix': 2, 'vector': 3, 'complex': 4}
FEATURE_KEY_VERSION = 5
DTYPE_BY_CODE = {v: k for k, v in DTYPE_CODES.items()}


def tensor(ref, tensors):
    if isinstance(ref, str):
        return tensors[ref]
    return ref or {}


def features(operation, tensors):
    engine, opcode = operation['engine'], operation['opcode']
    common = operation.get('fields', {}).get('common', {})
    f = operation.get('fields', {}).get(engine, {})
    src = tensor(common.get('src0'), tensors)
    dst = tensor(common.get('dst'), tensors)
    sd, dd = src.get('dtype', 'int8'), dst.get('dtype', src.get('dtype', 'int8'))
    if engine == 'matrix':
        if opcode.startswith('MQR4'):
            return ('mqr', int(f.get('rows', 1)), int(f['n']), int(f['k']),
                    int(f.get('tile_columns', 16)), int(f['total_tiles']),
                    {'accum': 1, 'reduce': 2, 'final': 3}[f['phase']],
                    int(f.get('first_tile', False)), int(f.get('last_tile', False)))
        b = tensor(common.get('src1'), tensors)
        return ('direct', int(f.get('m', 1)), int(f['n']), int(f['k']), sd,
                b.get('dtype', sd), int(f.get('compact_a', False)),
                int(f.get('compact_c', False)), int(f.get('accumulate_c', False)),
                int(operation.get('user_tag', operation.get('command_id', 0)) != 0))
    if engine == 'complex':
        code = OPCODES[engine][opcode]
        length, valid = int(f.get('length', 1)), int(f.get('valid_length', f.get('length', 1)))
        if opcode == 'ONLINE_SOFTMAX_PV' and f.get('online_mode') == 'final':
            length = valid = 0  # FINAL visits the fixed 64-lane state, not the KV rows.
        return ('complex', code, int(f.get('rows', 1)), length, valid, sd, dd,
                COMPLEX_SLICE_ROLE_CODES[f.get('slice_role', 'single')],
                ACT_FUNCTION_CODES[f['function']] if opcode == 'ACT' else
                25 if opcode == 'RMS_A8' else 24 if opcode in ('DYNAMIC_A8', 'DYNAMIC_A8_INLINE') else 0,
                {'init': 0, 'update': 1, 'final': 2}[f.get('online_mode', 'update')]
                if opcode == 'ONLINE_SOFTMAX_PV' else 0)
    if engine == 'dma':
        count = int(f.get('count', prod(f.get('shape', [1]))))
        if opcode in ('PACK', 'SPLIT', 'GATHER_ND', 'SCATTER_ND'):
            count_bytes = int(f.get('segment_count', f.get('block_count', 1))) * int(
                f.get('segment_bytes', f.get('block_bytes', 1)))
        else:
            count_bytes = ceil(count * DTYPE_BITS.get(sd, 8)/8)
        segments = int(f.get('segment_count', f.get('block_count', 0)))
        segment_bytes = int(f.get('segment_bytes', f.get('block_bytes', 0)))
        rows, cols, row_stride = 0, 0, 0
        if opcode == 'TRANSPOSE_2D':
            rows, cols = map(int, f['shape'])
            row_stride = f.get('src_stride_bytes', 0)
            if isinstance(row_stride, list):
                row_stride = row_stride[0]
            row_stride = int(row_stride) or ceil(cols*DTYPE_BITS[sd]/8)
        key = ('dma', OPCODES[engine][opcode], src.get('space', 'l1'),
                dst.get('space', 'l1'), sd, dd, count_bytes, segments, segment_bytes,
                int(f.get('segment_stride', 0)), rows, cols, row_stride,
                int(src.get('addr', 0)) & 7, int(dst.get('addr', 0)) & 7)
        if opcode == 'TRANSPOSE_2D':
            # Include both physical strides: equal logical shapes can have
            # different bank conflicts. Zero inner stride means dtype default.
            size = DTYPE_BITS[sd]//8
            ss, ds = f.get('src_stride_bytes', 0), f.get('dst_stride_bytes', 0)
            dst_stride = (ds[0] if isinstance(ds, list) else ds) or rows*size
            key += (int(dst_stride), int(ss[1] or size) if isinstance(ss, list) and len(ss)>1 else size,
                    int(ds[1] or size) if isinstance(ds, list) and len(ds)>1 else size)
        return key
    return ('control', opcode)


def observed_features(engine, opcode, raw_shape):
    b = int(raw_shape, 16).to_bytes(256, 'little')
    def u(offset):
        return int.from_bytes(b[offset:offset+4], 'little')
    cfg = u(0x38)
    sd, dd = DTYPE_BY_CODE[cfg & 3], DTYPE_BY_CODE[(cfg >> 6) & 3]
    if engine == 2:
        if opcode == 0x47:
            return ('mqr', u(0x40), u(0x44), u(0x48), u(0x54), u(0xc4),
                    u(0x58) & 3, u(0x5c) & 1, (u(0x5c) >> 1) & 1)
        flags = u(0x5c)
        return ('direct', u(0x40), u(0x44), u(0x48), sd,
                DTYPE_BY_CODE[(cfg >> 2) & 3], (flags >> 8) & 1,
                (flags >> 9) & 1, (flags >> 6) & 1, int(u(0x3c) != 0))
    if engine == 4:
        # PV repurposes 0xac as compact online metadata, not slice_role.
        # Its descriptor valid_length word remains the static vector length.
        valid = u(0x48)
        role = b[0xac] & 7
        if opcode == 0x90:
            valid = (b[0xac] & 127)+1 if sd == 'int16' else (b[0xac] & 127) or valid
            role = 0
        length = u(0x44)
        if opcode == 0x90 and b[0x9f] == 2:
            length = valid = 0
        return ('complex', opcode, u(0x40), length, valid, sd, dd,
                role, u(0x4c) if opcode in (0x80, 0x91) else 0,
                b[0x9f] if opcode == 0x90 else 0)
    if engine == 1:
        rank = b[0x40]
        dims = [u(0x48+i*4) for i in range(rank)]
        count_bytes = ceil(prod(dims)*DTYPE_BITS[sd]/8)
        if opcode in (0x24, 0x25, 0x28, 0x29):
            count_bytes = int.from_bytes(b[0xa8:0xaa], 'little') * int.from_bytes(b[0xaa:0xac], 'little')
        segments = segment_bytes = segment_stride = rows = cols = row_stride = 0
        if opcode in (0x24, 0x25, 0x28, 0x29):
            segments = int.from_bytes(b[0xa8:0xaa], 'little')
            segment_bytes = int.from_bytes(b[0xaa:0xac], 'little')
            segment_stride = u(0xac)
        if opcode == 0x23:
            rows, cols = dims
            row_stride = u(0x60)
        key = ('dma', opcode, 'l1' if b[0x41] == 0 else 'ddr',
                'l1' if b[0x42] == 0 else 'ddr', sd, dd, count_bytes,
                segments, segment_bytes, segment_stride, rows, cols, row_stride,
                b[8] & 7, b[32] & 7)
        if opcode == 0x23:
            size = DTYPE_BITS[sd]//8
            key += (u(0x78) or rows*size, u(0x64) or size, u(0x7c) or size)
        return key
    return None


def parse_cost_trace(text):
    records = defaultdict(list)
    for line in text.splitlines():
        if not line.startswith('SOC_TASK_COST '):
            continue
        f = dict(re.findall(r'(\w+)=(\S+)', line))
        if int(f['status']) != 0:
            continue
        cycles = int(f['cycles'])
        if cycles <= 0:
            raise ValueError('nonpositive RTL task latency')
        key = observed_features(int(f['engine']), int(f['opcode']), f['shape'])
        if key and key[0] == 'direct' and int(f.get('key_version', 1)) < 2:
            # v1 omitted the header/path bit; do not mistake native for wide-path timing.
            continue
        if key is not None:
            records[key].append(cycles)
    return records


def parse_dma_segment_trace(text):
    """Real 16-bank L1 microbench; fill only shapes absent from SoC samples.

    The deliberately throttled test is functional stress, not a production
    service sample. Require the explicit dtype/alignment fields and final PASS.
    """
    if 'DMA_SEGMENT_BANKED_ALL_PASS' not in text:
        raise ValueError('DMA segment cost log did not complete its data checks')
    records = defaultdict(list)
    for line in text.splitlines():
        if not line.startswith('DMA_SEGMENT_PROFILE '):
            continue
        f = dict(re.findall(r'(\w+)=(\S+)', line))
        if 'dtype' not in f or int(f.get('memory_stall', 1)):
            continue
        dtype = DTYPE_BY_CODE[int(f['dtype'])]
        segments, size = int(f['segments']), int(f['bytes'])
        key = ('dma', 0x25 if int(f['split']) else 0x24, 'l1', 'l1',
               dtype, dtype, segments*size, segments, size, int(f['stride']),
               0, 0, 0, int(f['src_phase']) & 7, int(f['dst_phase']) & 7)
        cycles = int(f['cycles'])
        if cycles <= 0:
            raise ValueError('nonpositive DMA segment service')
        records[key].append(cycles)
    return records


def parse_dma_transpose_trace(text):
    """Completed real-bank transpose costs; forced stalls are stress tests."""
    if 'DMA_TRANSPOSE_BANKED_ALL_PASS' not in text:
        raise ValueError('DMA transpose cost log did not complete its data checks')
    records = defaultdict(list)
    for line in text.splitlines():
        if not line.startswith('DMA_TRANSPOSE_PROFILE '):
            continue
        f = dict(re.findall(r'(\w+)=(\S+)', line))
        if int(f.get('memory_stall', 1)) or int(f['dtype']) != 3:
            continue
        rows, cols = int(f['rows']), int(f['columns'])
        inner = int(f['inner_stride']) or 2
        key = ('dma', 0x23, 'l1', 'l1', 'int16', 'int16', rows*cols*2,
               0, 0, 0, rows, cols, int(f['src_stride']),
               int(f['src_phase']) & 7, int(f['dst_phase']) & 7,
               int(f['dst_stride']), inner, inner)
        cycles = int(f['cycles'])
        if cycles <= 0:
            raise ValueError('nonpositive DMA transpose service')
        records[key].append(cycles)
    return records


class CostModel:
    def __init__(self, observations=None, *, bound='median', group_cycles=55,
                 direct_cycles=None, calibration_group_cycles=55):
        # 36曾是窄L1搬入144个word的下界，不是组执行的算术下界。
        # 4096-bit原生宽口已测得20拍；1024-MAC阵列处理2048 MAC至少两拍。
        if bound not in ('low', 'median', 'high') or group_cycles < 2 or calibration_group_cycles < 2:
            raise ValueError('invalid cost model bound or W4 group service')
        self.observations = observations or {}
        self.bound = bound
        self.group_cycles = group_cycles
        self.calibration_group_cycles = calibration_group_cycles
        self.direct_cycles = direct_cycles or {}
        self.coverage = defaultdict(int)
        self.unprofiled = defaultdict(int)

    def duration(self, operation, tensors):
        key = features(operation, tensors)
        values = self.observations.get(key, [])
        if values:
            self.coverage['measured_shape_tasks'] += 1
            cost = ceil({'low': min, 'median': median, 'high': max}[self.bound](values))
            if key[0] == 'mqr' and key[6] == 1 and self.group_cycles != self.calibration_group_cycles:
                self.coverage['projected_service_tasks'] += 1
                cost += key[1]*ceil(key[3]/128)*(self.group_cycles-self.calibration_group_cycles)
            return max(1, cost)
        self.coverage['analytical_tasks'] += 1
        self.unprofiled[str(key)] += 1
        cost = self.analytical(operation, tensors, key)
        # Screening uncertainty is deliberately visible, not fitted to force 10 token/s.
        return max(1, ceil(cost * {'low': 0.85, 'median': 1., 'high': 1.25}[self.bound]))

    def analytical(self, op, tensors, key):
        f = op.get('fields', {}).get(op['engine'], {})
        if key[0] == 'mqr':
            _, rows, n, k, cols, tiles, phase, first, last = key
            # K256/N16 real RTL regression: ACCUM=231, FINAL=126; REDUCE
            # two summaries=203. More groups are a projection, not measurements.
            if phase == 1:
                return rows*(121 + self.group_cycles*ceil(k/128) - (16-cols)*3)
            if phase == 2:
                return rows*(119 + tiles*42)
            return rows*(56 + ceil(cols*70/16))
        if key[0] == 'direct':
            _, m, n, k, sd, wd, ca, cc, acc, native = key
            exact = self.direct_cycles.get(str(key))
            if exact:
                return exact
            if m == 1 and native and sd == 'int16':
                return k + 19 + 17*acc
            if m == 1 and native and sd == 'int8' and wd == 'int8':
                # Native-header RTL probes: K64=35, K896=243, both exact
                # output checked; narrow-panel response stalls are extra.
                return ceil(k/4) + 19 + 17*acc
            if m == 1 and native and sd == 'int8' and wd == 'int4':
                # Separate W4 native probes: K128=54, K896=246, full
                # numerical verification; this is not 1024-MAC peak timing.
                return ceil(k/4) + 22 + 17*acc
            lanes = 8 if wd == 'int4' else 4 if sd == 'int8' else 1
            return 64 + ceil(m*n*k/(128*lanes)) + ceil(k*n*DTYPE_BITS[wd]/256)
        if key[0] == 'complex':
            _, code, rows, length, valid, sd, dd, role, function, mode = key
            length *= rows
            if code == 0x90:  # 8-PV stream: conservative row control + vector work.
                if mode != 2:
                    anchors = defaultdict(list)
                    for other, values in self.observations.items():
                        if (other[0] == 'complex' and other[1] == code and
                                other[2] == rows and other[5:] == key[5:]):
                            anchors[other[4]].extend(values)
                    lower = max((v for v in anchors if v <= valid), default=None)
                    upper = min((v for v in anchors if v >= valid), default=None)
                    if lower is not None and upper is not None and lower != upper:
                        self.coverage['interpolated_pv_tasks'] += 1
                        lo, hi = median(anchors[lower]), median(anchors[upper])
                        return ceil(lo+(hi-lo)*(valid-lower)/(upper-lower))
                return 700 if mode == 2 else 674 + max(1, valid)*(24 + ceil(64/8)*3)
            rates = {0x80: 3., 0x81: 14., 0x82: 6., 0x83: 7., 0x84: 3.,
                     0x85: 2., 0x86: 6.2, 0x87: 3.7, 0x88: 3.5,
                     0x89: 1., 0x8a: 1., 0x8b: 2., 0x8c: 1.,
                     0x8d: 1., 0x8e: 1., 0x8f: 1., 0x91: 4., 0x92: 2.}
            if code not in rates:
                raise ValueError(f'unsupported Complex opcode {code}')
            return 20 + ceil(length*rates[code])
        if key[0] == 'dma':
            _, code, src, dst, sd, dd, count, *_geometry = key
            if src == 'ddr' or dst == 'ddr':
                return 20 + ceil(count/(32*.8))
            if code == 0x20:
                return 18 + ceil(count/8)*(4 if sd != dd else 1)
            if code in (0x23, 0x24, 0x25):
                return 20 + ceil(count/8)*10
            if code in (0x28, 0x29):
                return 25 + ceil(count/8)*3
            return 20 + ceil(count/8)*4
        return 4
