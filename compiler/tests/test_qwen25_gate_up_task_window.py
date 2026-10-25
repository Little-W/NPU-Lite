"""Regression for bounded-window Matrix/Complex dispatch, independent of model weights."""
import copy
import unittest
from compiler.tvm_backend.qwen25_static_full_token import _overlap_mqr4_gate_glue_with_up


class GateUpTaskWindowTest(unittest.TestCase):
    def document(self, tiles=16, chunks=6):
        scope='full.layer0'
        operations=[dict(name=f'{scope}.ffn.parameters',engine='dma'),
                    dict(name=f'{scope}.mqr4.gate_proj.output',engine='dma')]
        for i in range(tiles):
            operations.append(dict(name=f'{scope}.mqr4.up_proj.weight{i}',engine='dma'))
            operations.append(dict(name=f'{scope}.mqr4.up_proj.accum{i}',engine='matrix',
                                   opcode='MQR4_GEMM',fields={'matrix':{'phase':'accum'}},
                                   depends_on=[f'{scope}.mqr4.up_proj.weight{i}']))
        for prefix in ('gate_requant','up_requant','silu','swiglu'):
            for i in range(chunks):
                operations.append(dict(name=f'{scope}.ffn.{prefix}.{i}',engine='complex',flags=['ordered']))
        return operations

    def test_exposes_both_engines_within_eight_entries(self):
        operations=self.document()
        original=copy.deepcopy(operations)
        self.assertTrue(_overlap_mqr4_gate_glue_with_up(operations,layer=0))
        self.assertEqual(sorted(o['name'] for o in operations),sorted(o['name'] for o in original))
        up=[o for o in operations if o.get('engine')=='matrix']
        first=next(i for i,o in enumerate(operations) if o is up[0])
        visible=operations[first:first+8]
        self.assertTrue(any(o.get('engine')=='complex' for o in visible))
        self.assertGreaterEqual(sum(o.get('engine')=='matrix' for o in visible),2)
        # No projection DMA/Matrix command or original dependency may be lost/reordered.
        self.assertEqual([o for o in operations if o.get('engine')!='complex'],
                         [o for o in original if o.get('engine')!='complex'])
        for i in range(6):
            gate=next(o for o in operations if o['name']==f'full.layer0.ffn.gate_requant.{i}')
            silu=next(o for o in operations if o['name']==f'full.layer0.ffn.silu.{i}')
            swiglu=next(o for o in operations if o['name']==f'full.layer0.ffn.swiglu.{i}')
            self.assertNotIn('flags',gate)
            self.assertNotIn('flags',silu)
            self.assertEqual(silu['depends_on'],[gate['name']])
            self.assertEqual(swiglu['depends_on'],[f'full.layer0.ffn.up_requant.{i}',silu['name']])
            self.assertLess(operations.index(up[min(i*2,len(up)-1)]),operations.index(gate))

    def test_short_projection_keeps_all_tail_chunks_before_join(self):
        operations=self.document(tiles=1,chunks=6)
        self.assertTrue(_overlap_mqr4_gate_glue_with_up(operations,layer=0))
        names=[o['name'] for o in operations]
        self.assertLess(names.index('full.layer0.ffn.silu.5'),names.index('full.layer0.ffn.up_requant.0'))
        self.assertEqual(len(set(names)),len(names))

    def test_no_matching_chain_leaves_graph_untouched(self):
        operations=self.document(chunks=0)
        original=copy.deepcopy(operations)
        self.assertFalse(_overlap_mqr4_gate_glue_with_up(operations,layer=0))
        self.assertEqual(operations,original)


if __name__=='__main__':
    unittest.main()
