"""Producer/consumer events and memory lifetime checks for chunk pipelining."""
from copy import deepcopy
import unittest

from compiler.tvm_backend.npu_chunk_pipeline import pipeline_pointwise_chunks
from compiler.traditional.npu_memory_contract import attach_static_activation_table


def ref(addr, dtype='int8'):
    return dict(addr=addr, space='l1', dtype=dtype)


def fixture():
    ops = [dict(name='params', engine='dma', opcode='COPY_1D', fields=dict(
        common=dict(src0=dict(addr=0, space='ddr', dtype='int8'),
                    dst=ref(0x1000)), dma=dict(count=512)))]
    for i in range(3):
        side = dict(name=f'side{i}', engine='complex', opcode='ACT',
            depends_on=['params'], fields=dict(common=dict(
                src0=ref(0x2000+i*256), dst=ref(0x3000+i*256),
                quant_params=ref(0x1080, 'int32')), complex=dict(
                    rows=1, length=256, function='silu_stream')))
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


def apply(ops):
    return pipeline_pointwise_chunks(ops, {},
        producer_names=[f'produce{i}' for i in range(3)],
        requant_names=[f'rq{i}' for i in range(3)],
        join_names=[f'join{i}' for i in range(3)],
        side_names=[f'side{i}' for i in range(3)], whole_terminal='produce2',
        parameter_producers=['params'])


class ChunkPipelineTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
