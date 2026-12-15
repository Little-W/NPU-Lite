"""Producer/consumer events and memory lifetime checks for chunk pipelining."""
from copy import deepcopy
import random
import struct
import unittest

from compiler.tvm_backend.npu_chunk_pipeline import pipeline_pointwise_chunks
from compiler.traditional.npu_memory_contract import attach_static_activation_table
from compiler.traditional import integer_requant as iq


def ref(addr, dtype='int8'):
    return dict(addr=addr, space='l1', dtype=dtype)


def fixture():
    ops = [dict(name='params', engine='dma', opcode='COPY_1D', fields=dict(
        common=dict(src0=dict(addr=0, space='ddr', dtype='int8'),
                    dst=ref(0x1000)), dma=dict(count=512)))]
    for i in range(3):
        side = dict(name=f'side{i}', engine='complex', opcode='ACT',
            depends_on=['params' if i == 0 else f'side{i-1}'], fields=dict(common=dict(
                src0=ref(0x2000+i*256), dst=ref(0x3000+i*256),
                quant_params=ref(0x1080, 'int32')), complex=dict(
                    rows=1, length=256, function='silu' if i == 0 else 'silu_stream')))
        attach_static_activation_table(side, table_address=0x1100)
        ops.append(side)
    for i in range(3):
        ops.append(dict(name=f'produce{i}', engine='dma', opcode='COPY_1D',
            depends_on=['params' if i == 0 else f'produce{i-1}'], fields=dict(
                common=dict(src0=ref(0x4000, 'int16'), dst=ref(0x5000+i*512, 'int16')),
                dma=dict(count=256, shape=[256]))))
    for i in range(3):
        ops.extend([
            dict(name=f'rq{i}', engine='complex', opcode='REQUANTIZE',
                depends_on=['produce2' if i == 0 else f'rq{i-1}'], fields=dict(
                    common=dict(src0=ref(0x5000+i*512, 'int16'),
                                dst=ref(0x6000+i*256), quant_params=ref(0x1000, 'int32')),
                    complex=dict(rows=1, length=256))),
            dict(name=f'join{i}', engine='complex', opcode='MUL_RESCALE',
                depends_on=[f'rq{i}', f'side{i}'], fields=dict(common=dict(
                    src0=ref(0x3000+i*256), src1=ref(0x6000+i*256),
                    dst=ref(0x7000+i*256), quant_params=ref(0x1040, 'int32')),
                    complex=dict(rows=1, length=256)))])
    ops.append(dict(name='global_a8', engine='complex', opcode='DYNAMIC_A8',
                    depends_on=['join2']))
    return ops


def apply(ops, **kwargs):
    return pipeline_pointwise_chunks(ops, {},
        producer_names=[f'produce{i}' for i in range(3)],
        requant_names=[f'rq{i}' for i in range(3)],
        join_names=[f'join{i}' for i in range(3)],
        side_names=[f'side{i}' for i in range(3)], whole_terminal='produce2',
        parameter_producers=['params'], **kwargs)


class ChunkPipelineTests(unittest.TestCase):
    def test_random_ready_execution_matches_integer_swiglu_golden(self):
        rng = random.Random(2710)
        up = [-32768, 32767, -1, 0, 1] + [rng.randrange(-32768, 32768) for _ in range(251)]
        gate = bytes(rng.randrange(256) for _ in range(768))
        rq = iq.prepare_qrequant_parameters(1/256, 1/32, 0, 'int8', input_dtype='int16')
        mul = iq.prepare_qmul_parameters(1/64, 0, 1/32, 0, 1/64, 0, 'int8')
        act = iq.prepare_qactivation_parameters(1/32, 0, 1/64, 0, 'int8',
            record_magic=iq.QACT_LUT_PARAMS_MAGIC, lut_addr=0x1100)
        params = bytearray(512)
        params[:64], params[64:128], params[128:192] = rq.pack(), mul.pack(), act.pack()
        table = iq.build_qactivation_silu_lut(act)
        params[256:512] = table
        def signed(v):
            return v if v < 128 else v-256
        expected = bytes(iq.reference_qmul(signed(table[g ^ 128]),
                         iq.reference_qrequant(up[i % 256], rq), mul) & 255
                         for i, g in enumerate(gate))
        before = fixture()
        after = deepcopy(before)
        self.assertTrue(apply(after))
        for randomized, program in ((False, before), (True, after)):
            for seed in range(20):
                memory = bytearray(0x10000)
                memory[0x4000:0x4200] = struct.pack('<256h', *up)
                memory[0x2000:0x2300] = gate
                pending, done = deepcopy(program), set()
                randomizer = random.Random(seed)
                while pending:
                    ready = [o for o in pending if set(o.get('depends_on', ())) <= done]
                    self.assertTrue(ready)
                    op = randomizer.choice(ready) if randomized else ready[0]
                    if op['name'] == 'global_a8':
                        self.assertTrue({f'join{i}' for i in range(3)} <= done)
                    else:
                        common = op['fields']['common']
                        src, dst = common['src0']['addr'], common['dst']['addr']
                        if op['engine'] == 'dma':
                            memory[dst:dst+512] = params if op['name'] == 'params' else memory[src:src+512]
                        elif op['opcode'] == 'REQUANTIZE':
                            values = struct.unpack_from('<256h', memory, src)
                            memory[dst:dst+256] = bytes(iq.reference_qrequant(v, rq) & 255 for v in values)
                        elif op['opcode'] == 'ACT':
                            memory[dst:dst+256] = bytes(memory[0x1100+(v ^ 128)] for v in memory[src:src+256])
                        else:
                            src1 = common['src1']['addr']
                            memory[dst:dst+256] = bytes(iq.reference_qmul(signed(a), signed(b), mul) & 255
                                for a, b in zip(memory[src:src+256], memory[src1:src1+256], strict=True))
                    done.add(op['name'])
                    pending.remove(op)
                self.assertEqual(memory[0x7000:0x7300], expected)

    def test_partial_output_consumed_before_later_producers(self):
        ops = fixture()
        numeric = {o['name']: deepcopy(o.get('fields')) for o in ops}
        self.assertTrue(apply(ops))
        names = [o['name'] for o in ops]
        by_name = {o['name']: o for o in ops}
        self.assertLess(names.index('join0'), names.index('produce1'))
        self.assertEqual(by_name['rq0']['depends_on'], ['produce0', 'side0'])
        self.assertEqual(by_name['rq1']['depends_on'], ['produce1', 'join0'])
        self.assertEqual(by_name['join1']['depends_on'], ['rq1', 'side1'])
        ancestors = {}
        for op in ops:
            parents = op.get('depends_on', [])
            self.assertLessEqual(len(parents), 2)
            self.assertTrue(all(p in ancestors for p in parents))
            ancestors[op['name']] = set(parents)
            for p in parents:
                ancestors[op['name']].update(ancestors[p])
        self.assertTrue({'join0', 'join1', 'join2'} <= ancestors['global_a8'])
        self.assertEqual(numeric, {o['name']: o.get('fields') for o in ops})

    def assert_rejected_without_mutation(self, ops):
        before = deepcopy(ops)
        self.assertFalse(apply(ops))
        self.assertEqual(ops, before)

    def test_partial_or_oversized_producer_is_not_a_full_chunk(self):
        for count in (128, 512):
            with self.subTest(count=count):
                ops = fixture()
                next(o for o in ops if o['name'] == 'produce0')['fields']['dma']['count'] = count
                self.assert_rejected_without_mutation(ops)

    def test_indirect_parameters_need_real_readiness_event(self):
        ops = fixture()
        for o in ops:
            if o['name'].startswith('side'):
                o['depends_on'] = []
        self.assert_rejected_without_mutation(ops)

    def test_control_fence_and_unknown_memory_effects_are_not_crossed(self):
        for fence in (dict(name='fence', engine='dma', opcode='FILL', flags=dict(ordered=True)),
                      dict(name='fence', engine='control', opcode='CONTEXT_PATCH')):
            ops = fixture()
            ops.insert(next(i for i, o in enumerate(ops) if o['name'] == 'produce1'), fence)
            self.assert_rejected_without_mutation(ops)

    def test_live_source_overwrite_and_early_output_reader_reject(self):
        for common in (dict(src0=ref(0x9000), dst=ref(0x5000)),
                       dict(src0=ref(0x7000), dst=ref(0x9000))):
            ops = fixture()
            op = dict(name='hazard', engine='dma', opcode='COPY_1D',
                      fields=dict(common=common, dma=dict(count=256)))
            ops.insert(next(i for i, o in enumerate(ops) if o['name'] == 'produce1'), op)
            self.assert_rejected_without_mutation(ops)

    def test_external_wait_is_never_silently_discarded(self):
        ops = fixture()
        next(o for o in ops if o['name'] == 'rq1')['depends_on'].append('external')
        self.assert_rejected_without_mutation(ops)

    def test_stateful_reduction_is_not_mistaken_for_independent_memory(self):
        ops = fixture()
        reduction = dict(name='slice', engine='complex', opcode='FP32_SUM', fields=dict(
            common=dict(src0=ref(0x9000, 'int32'), dst=ref(0xa000, 'int32')),
            complex=dict(rows=1, length=256, slice_role='reduce0_partial')))
        ops.insert(next(i for i, o in enumerate(ops) if o['name'] == 'produce1'), reduction)
        self.assert_rejected_without_mutation(ops)

    def test_private_result_bypass_must_be_an_explicit_target_contract(self):
        for bypass in (False, True):
            ops = fixture()
            legacy_c_writer = dict(name='accum', engine='matrix', opcode='MQR4_GEMM',
                fields=dict(common=dict(dst=dict(addr=0x7000, space='l1', dtype='int32',
                                                region_bytes=1024)),
                            matrix=dict(phase='accum', n=16, k=128)))
            ops.insert(next(i for i, o in enumerate(ops) if o['name'] == 'produce1'), legacy_c_writer)
            before = deepcopy(ops)
            self.assertEqual(apply(ops, direct_result_bypass=bypass), bypass)
            if not bypass:
                self.assertEqual(ops, before)

    def test_out_of_range_chunks_do_not_match_invalid_producer_regions(self):
        for address in (-512, 2**21-256):
            ops = fixture()
            next(o for o in ops if o['name'] == 'produce0')['fields']['common']['dst']['addr'] = address
            next(o for o in ops if o['name'] == 'rq0')['fields']['common']['src0']['addr'] = address
            self.assert_rejected_without_mutation(ops)

    def test_side_source_must_not_be_overwritten_before_consumption(self):
        ops = fixture()
        op = dict(name='overwrite', engine='dma', opcode='FILL', fields=dict(
            common=dict(dst=ref(0x3000)), dma=dict(count=256)))
        ops.insert(next(i for i, o in enumerate(ops) if o['name'] == 'produce0'), op)
        self.assert_rejected_without_mutation(ops)

    def test_requant_parameters_must_remain_immutable(self):
        ops = fixture()
        op = dict(name='overwrite_params', engine='dma', opcode='FILL', fields=dict(
            common=dict(dst=ref(0x1000)), dma=dict(count=64)))
        ops.insert(next(i for i, o in enumerate(ops) if o['name'] == 'produce0'), op)
        self.assert_rejected_without_mutation(ops)

    def test_cross_chunk_feedback_is_not_independent_pointwise_work(self):
        ops = fixture()
        rq = next(o for o in ops if o['name'] == 'rq1')
        rq['fields']['common']['dst'] = ref(0x3000)
        join = next(o for o in ops if o['name'] == 'join1')
        join['fields']['common']['src1'] = ref(0x3000)
        self.assert_rejected_without_mutation(ops)


    def test_unary_chunk_pipeline_supports_2mib_l1_and_preserves_order(self):
        from compiler.tvm_backend.npu_chunk_pipeline import pipeline_unary_chunks
        base = 0x120000
        tensors = {
            'param_ddr': {'space': 'ddr', 'addr': 0, 'dtype': 'int8', 'region_bytes': 64},
            'param_l1': {'space': 'l1', 'addr': base, 'dtype': 'int8', 'region_bytes': 64},
            'src0': {'space': 'l1', 'addr': base + 0x100, 'dtype': 'int16', 'region_bytes': 64},
            'src1': {'space': 'l1', 'addr': base + 0x200, 'dtype': 'int16', 'region_bytes': 64},
            'mid0': {'space': 'l1', 'addr': base + 0x300, 'dtype': 'int16', 'region_bytes': 64},
            'mid1': {'space': 'l1', 'addr': base + 0x400, 'dtype': 'int16', 'region_bytes': 64},
            'dst0': {'space': 'l1', 'addr': base + 0x500, 'dtype': 'int8', 'region_bytes': 32},
            'dst1': {'space': 'l1', 'addr': base + 0x600, 'dtype': 'int8', 'region_bytes': 32},
        }
        ops = [
            {'name': 'p_dma', 'engine': 'dma', 'opcode': 'COPY_1D',
             'fields': {'common': {'src0': 'param_ddr', 'dst': 'param_l1'}, 'dma': {'count': 64}}},
            {'name': 'd0', 'engine': 'dma', 'opcode': 'COPY_1D',
             'fields': {'common': {'src0': 'src0', 'dst': 'mid0'}, 'dma': {'count': 32}}},
            {'name': 'd1', 'engine': 'dma', 'opcode': 'COPY_1D',
             'fields': {'common': {'src0': 'src1', 'dst': 'mid1'}, 'dma': {'count': 32}}},
            {'name': 'r0', 'engine': 'complex', 'opcode': 'REQUANTIZE', 'depends_on': ['d1'],
             'fields': {'common': {'src0': 'mid0', 'dst': 'dst0', 'quant_params': 'param_l1'},
                        'complex': {'rows': 1, 'length': 32}}},
            {'name': 'r1', 'engine': 'complex', 'opcode': 'REQUANTIZE', 'depends_on': ['r0'],
             'fields': {'common': {'src0': 'mid1', 'dst': 'dst1', 'quant_params': 'param_l1'},
                        'complex': {'rows': 1, 'length': 32}}},
        ]
        self.assertTrue(pipeline_unary_chunks(
            ops, tensors,
            producer_names=['d0', 'd1'], requant_names=['r0', 'r1'],
            whole_terminal='d1', parameter_producers=['p_dma'],
        ))
        names = [o['name'] for o in ops]
        self.assertEqual(names, ['p_dma', 'd0', 'r0', 'd1', 'r1'])
        self.assertEqual(ops[2]['depends_on'], ['d0', 'p_dma'])
        self.assertEqual(ops[4]['depends_on'], ['d1', 'r0'])

if __name__ == '__main__':
    unittest.main()
