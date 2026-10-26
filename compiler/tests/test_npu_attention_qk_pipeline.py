"""Validate physical QK layouts and encoded cross-engine buffer lifetimes."""
from copy import deepcopy
import random
import struct
import unittest

import numpy as np

from compiler.traditional.npu_assembler import compile_document
from compiler.traditional.npu_task_cost import CostModel
from compiler.traditional.npu_window_schedule import simulate_window
from compiler.tvm_backend.npu_attention_qk_pipeline import build_qk_pipeline, interleave_qk_pipeline
from compiler.tvm_backend.npu_schedule_screen import build_tasks, event_contract_audit, memory_accesses


def fixture(tokens=128, heads=7):
    return build_qk_pipeline(prefix='qk', query_base=0x10000,
        history_base=0x80000, score_base=0x30000, score_row_bytes=256,
        quant_params=dict(addr=0x40000, space='l1', dtype='int32', region_bytes=64),
        query_heads=14, kv_heads=2, head_dim=64, chunk_tokens=tokens,
        query_scratch=0x20000, key_scratch=0x22000,
        result_scratch=0x24000, compact_scratch=0x25000,
        query_stage_scratch=0x28000,
        heads_per_command=heads)


class BatchedQkTests(unittest.TestCase):
    def test_generic_gqa_uses_eight_row_batches_without_model_specific_padding(self):
        preloads, commands, terminals = build_qk_pipeline(prefix='generic',
            query_base=0x10000, history_base=0x80000, score_base=0x30000,
            score_row_bytes=256,
            quant_params=dict(addr=0x40000, space='l1', dtype='int32', region_bytes=64),
            query_heads=32, kv_heads=2, head_dim=64, chunk_tokens=16,
            query_scratch=0x20000, key_scratch=0x22000,
            result_scratch=0x24000, compact_scratch=0x25000,
            query_stage_scratch=0x28000)
        matrices = [op for op in commands if op['engine'] == 'matrix']
        self.assertEqual(len(matrices), 4)
        self.assertEqual([op['fields']['matrix']['m'] for op in matrices], [8]*4)
        self.assertEqual(set(terminals), set(range(32)))
        interleave_qk_pipeline(commands)
        compile_document(dict(schema_version=1, operations=preloads+commands))

    def test_argmax_state_chain_is_not_a_global_matrix_fence(self):
        common = dict(src0=dict(addr=0x10000, space='l1', dtype='int16', region_bytes=512),
                      dst=dict(addr=0x20000, space='l1', dtype='int32', region_bytes=4))
        def argmax(name, parents=()):
            return dict(name=name, engine='complex', opcode='ARGMAX',
                depends_on=list(parents), fields=dict(common=deepcopy(common),
                complex=dict(length=256, slice_role='reduce0_partial')))
        matrix = dict(name='independent', engine='matrix', opcode='DIRECT_GEMM',
            fields=dict(matrix=dict(m=1, n=16, k=896)))
        tasks = build_tasks(dict(operations=[argmax('a'), matrix, argmax('b', ['a'])]),
                            CostModel(), for_reorder=False)
        self.assertFalse(tasks[0].barrier)
        self.assertFalse(tasks[2].barrier)
        self.assertGreater(simulate_window(tasks)['matrix_complex_overlap_cycles'], 0)
        # An unrelated wait does not prove the hidden PARTIAL/FINAL state order.
        unproven = build_tasks(dict(operations=[argmax('a'), matrix,
            argmax('b', ['independent']), argmax('c', ['b'])]), CostModel())
        self.assertTrue(unproven[2].barrier)
        self.assertTrue(unproven[3].barrier)

    def test_epilogue_last_events_dominate_every_earlier_buffer_reader(self):
        from compiler.tvm_backend.awq_w4a8_lowering import build_mqr4_v2_tiled_document
        from compiler.tvm_backend.mqr4_bias_epilogue import add_mqr4_v2_batched_bias_epilogue
        d = build_mqr4_v2_tiled_document(name='x', k=256, n=64,
            source_ddr=0x10000, weight_ddr=0x20000, profile_ddr=0x100000,
            state_ddr=0x180000, output_ddr=0x190000, descriptor_ddr=0x200000,
            wide_spill_ddr=0x300000, shift_spill_ddr=0x400000,
            source_l1=0x10000, weight_l1=0x16000, profile_l1=0x1F800,
            state_l1=0x20B40, codes_l1=0x14C00, wide_l1=0x20B80,
            shifts_l1=0x33B80, summaries_l1=0x34E80, output_l1=0x37480,
            final_output_l1=0x50000, output_scale_l1=0x374C0)
        d = add_mqr4_v2_batched_bias_epilogue(d, name='x', n=64,
            bias_ddr=0x500000, ones_ddr=0x600000, output_ddr=0x700000,
            widened_l1=0x54000, fp32_output_l1=0x58000, ones_l1=0x5C000,
            batch_columns=16)
        closure = {}
        for op in d['operations']:
            parents = set(op.get('depends_on', ()))
            self.assertLessEqual(len(parents), 2)
            closure[op['name']] = parents | set().union(*(closure[p] for p in parents))
        for batch in range(3):
            self.assertIn(f'x_bias_epilogue_mac_batch_{batch}',
                          closure['x_bias_epilogue_mac_batch_3'])
            self.assertIn(f'x_dma_output_batch_{batch}', closure['x_dma_output_batch_3'])
        compile_document(d)

    def test_patch_is_a_reorder_atom_but_not_an_engine_completion_fence(self):
        ops = [dict(name='busy', engine='complex', opcode='FP32_ADD',
                    fields=dict(complex=dict(length=256))),
               dict(name='patch', engine='control', opcode='CONTEXT_PATCH'),
               dict(name='independent', engine='matrix', opcode='DIRECT_GEMM',
                    fields=dict(matrix=dict(m=1, n=16, k=896)))]
        d = dict(operations=ops)
        fixed = build_tasks(d, CostModel())
        runtime = build_tasks(d, CostModel(), for_reorder=False)
        self.assertTrue(fixed[1].barrier)
        self.assertTrue(fixed[2].barrier)
        self.assertFalse(runtime[1].barrier)
        self.assertFalse(runtime[2].barrier)
        self.assertIn('patch', runtime[2].dependencies)
        self.assertGreater(simulate_window(runtime)['matrix_complex_overlap_cycles'], 0)
        self.assertEqual(simulate_window(fixed)['matrix_complex_overlap_cycles'], 0)

    def test_full_linker_rebuilds_replayable_event_pools_and_loop_lengths(self):
        from compiler.tests.test_qwen25_static_vertical_slice import (
            _minimal_q_projection, _minimal_kv_projection, _minimal_o_projection)
        from compiler.tvm_backend.qwen25_static_vertical_slice import build_document
        from compiler.tvm_backend.qwen25_static_full_token import (
            _partition_reusable_event_pools, _refresh_context_loop_body_counts)
        inputs = (_minimal_q_projection(), _minimal_kv_projection('k'),
                  _minimal_kv_projection('v'), _minimal_o_projection())
        segments = [dict(weight_image=dict(offset=0), parameter_image=dict(offset=0)) for _ in inputs]
        for chunk in (32, 128):
            d = build_document(*inputs, projection_segments=segments,
                constants_parameter_bytes=4096, position=0, kv_capacity=32768,
                wide_residual=True, reusable_context=True,
                reusable_rope_table_offset=8192, reusable_attention_chunk_tokens=chunk,
                batch_qk_heads=True)
            _partition_reusable_event_pools(d['operations'], 'link_test')
            _refresh_context_loop_body_counts(d['operations'], 'link_test')
            for i, op in enumerate(d['operations']):
                op['command_id'] = i
            compiled, data = compile_document(d)
            self.assertEqual(len(data), 16*len(compiled))
            matrix = [op for op in d['operations'] if op['engine'] == 'matrix']
            self.assertEqual(len(matrix), chunk//8)
            self.assertTrue(all(op['fields']['matrix']['m'] == 7 for op in matrix))
            start = next(i for i, o in enumerate(d['operations']) if o['opcode'] == 'CONTEXT_LOOP_BEGIN')
            end = next(i for i, o in enumerate(d['operations']) if o['opcode'] == 'CONTEXT_LOOP_END')
            self.assertEqual(d['operations'][start]['fields']['control']['body_commands'], end-start-1)
            # Every valid-length patch still immediately precedes its PV task.
            for i, op in enumerate(d['operations']):
                if op['opcode'] == 'CONTEXT_PATCH' and op['fields']['control']['target'] == 'online_valid_length':
                    self.assertEqual(d['operations'][i+1]['opcode'], 'ONLINE_SOFTMAX_PV')

    def test_group_final_does_not_write_the_complex_output_scale(self):
        scale = dict(addr=65536, space='l1', dtype='int32', region_bytes=16)
        shifts = dict(addr=65600, space='l1', dtype='int8', region_bytes=16)
        summary = dict(addr=65728, space='l1', dtype='int32', region_bytes=64)
        op = dict(engine='matrix', opcode='MQR4_CONTINUE', fields=dict(
            common={}, matrix=dict(phase='final', output_scale=scale,
                                   common_shifts=shifts, summaries=summary)))
        reads, writes, known = memory_accesses(op, {})
        self.assertTrue(known)
        self.assertNotIn(('l1', 65536, 65552), reads+writes)
        self.assertIn(('l1', 65600, 65616), reads)
        self.assertNotIn(('l1', 65600, 65616), writes)
        op['fields']['matrix']['phase'] = 'reduce'
        reads, writes, _ = memory_accesses(op, {})
        self.assertIn(('l1', 65536, 65552), writes)
        self.assertNotIn(('l1', 65536, 65552), reads)
        self.assertIn(('l1', 65728, 65792), reads)
        self.assertNotIn(('l1', 65728, 65792), writes)

    def test_private_partial_result_does_not_write_compatibility_scratch(self):
        scratch = dict(addr=65536, space='l1', dtype='int16', region_bytes=128)
        op = dict(engine='matrix', opcode='MQR4_CONTINUE', fields=dict(
            common=dict(dst=scratch), matrix=dict(phase='accum')))
        self.assertIn(('l1', 65536, 65664), memory_accesses(op, {})[1])
        self.assertNotIn(('l1', 65536, 65664),
                         memory_accesses(op, {}, direct_result_bypass=True)[1])

    def test_native_commands_compile_and_all_hazards_have_events(self):
        for tokens in (32, 64, 128):
            preloads, ops, terminals = fixture(tokens)
            self.assertEqual(len(preloads), 6)
            self.assertEqual(len(terminals), 14)
            self.assertEqual(sum(o['engine'] == 'matrix' for o in ops), tokens//8)
            # An entire 128-token chunk needs multiple ordinary event pools;
            # compile per 32-token region to validate native instruction ABI.
            short = fixture(32)[1]
            short_preloads = fixture(32)[0]
            compiled, data = compile_document(dict(schema_version=1,
                target=dict(command_format='cmd128'), tensors={}, operations=short_preloads+short))
            self.assertEqual(len(data), len(compiled)*16)
            tasks = build_tasks(dict(tensors={}, operations=ops), CostModel())
            self.assertTrue(event_contract_audit(dict(operations=ops), tasks)['deployable_event_contract'])
            woven, score = interleave_qk_pipeline(ops)
            self.assertLessEqual(score['optimized']['estimated_cycles'], score['baseline']['estimated_cycles'])
            self.assertTrue(event_contract_audit(dict(operations=woven),
                build_tasks(dict(operations=woven), CostModel()))['deployable_event_contract'])
            self.assertTrue(score['all_memory_conflicts_explicitly_encoded'])
            self.assertGreater(score['optimized']['matrix_complex_overlap_cycles'], 0)

    def test_physical_layout_matches_all_independent_int16_dot_products(self):
        # Execute the memory-format contract, including paired-column C,
        # padded K-major A, and the eight strided C reads for each head.
        rng = np.random.default_rng(20261026)
        for tokens, batch in ((32, 2), (32, 4), (128, 7)):
            preloads, ops, _ = fixture(tokens, batch)
            memory = bytearray(2**20)
            q = rng.integers(-100, 101, (14, 64), dtype=np.int16)
            k = rng.integers(-100, 101, (tokens, 2, 64), dtype=np.int16)
            memory[0x10000:0x10000+q.nbytes] = q.tobytes()
            for t in range(tokens):
                for h in range(2):
                    base = 0x80000+t*512+h*128
                    memory[base:base+128] = k[t, h].tobytes()
            commands, _ = interleave_qk_pipeline(ops)
            completed = set()
            pending = list(enumerate(preloads+commands))
            expected = np.stack([k[:, h//7].astype(np.int64)@q[h].astype(np.int64)
                                 for h in range(14)])
            # Random ready-task order tests correctness without an implicit
            # engine FIFO. Preloads run before the explicitly delimited body.
            chooser = random.Random(17)
            while pending:
                ready = [(i, o) for i, o in pending
                         if all(d in completed for d in o.get('depends_on', ()))
                         and (all(p['name'] in completed for p in preloads[:i]) if i < len(preloads)
                              else all(p['name'] in completed for p in preloads))]
                self.assertTrue(ready)
                i, op = chooser.choice(ready)
                c, f = op['fields']['common'], op['fields'][op['engine']]
                src, dst = c.get('src0', {}).get('addr'), c['dst']['addr']
                if op['opcode'] == 'FILL':
                    memory[dst:dst+f['count']*2] = bytes(f['count']*2)
                elif op['opcode'] == 'COPY_1D':
                    memory[dst:dst+f['count']*2] = memory[src:src+f['count']*2]
                elif op['opcode'] == 'TRANSPOSE_2D':
                    rows, cols = f['shape']
                    ss, ds = f.get('src_stride_bytes', cols*2), f.get('dst_stride_bytes', rows*2)
                    values = [[memory[src+r*ss+c*2:src+r*ss+c*2+2] for c in range(cols)] for r in range(rows)]
                    for r in range(rows):
                        for col in range(cols):
                            memory[dst+col*ds+r*2:dst+col*ds+r*2+2] = values[r][col]
                elif op['engine'] == 'matrix':
                    rows, cols, dim = f['m'], f['n'], f['k']
                    stride = (rows*2+7)//8*8
                    for r in range(rows):
                        for col in range(cols):
                            value = sum(struct.unpack_from('<h', memory, src+t*stride+r*2)[0]
                                *struct.unpack_from('<h', memory, c['src1']['addr']+t*32+col*2)[0]
                                for t in range(dim))
                            value = max(-2**31, min(2**31-1, value))
                            struct.pack_into('<i', memory, dst+(col//2)*128+r*8+(col%2)*4, value)
                elif op['opcode'] == 'PACK':
                    data = b''.join(memory[src+j*128:src+j*128+8] for j in range(8))
                    memory[dst:dst+64] = data
                else:
                    qhead = (dst-0x30000)//256
                    tile = ((dst-0x30000)%256)//2
                    actual = np.array(struct.unpack_from('<'+str(f['length'])+'i', memory, src))
                    rows = (f['length']+tokens-1)//tokens
                    golden = np.concatenate([expected[qhead+h] for h in range(rows)])
                    np.testing.assert_array_equal(actual, golden[tile:tile+f['length']])
                completed.add(op['name'])
                pending.remove((i, op))

    def test_invalid_geometry_and_aliases_are_rejected(self):
        args = dict(prefix='bad', query_base=0x10000, history_base=0x80000,
            score_base=0x30000, score_row_bytes=256, quant_params={},
            query_heads=14, kv_heads=2, head_dim=64, chunk_tokens=128,
            query_scratch=0x20000, key_scratch=0x22000,
            result_scratch=0x24000, compact_scratch=0x25000)
        args['query_stage_scratch'] = 0x28000
        for change in (dict(kv_heads=3), dict(chunk_tokens=17),
                       dict(result_scratch=0x20000), dict(heads_per_command=9)):
            with self.assertRaises(ValueError):
                build_qk_pipeline(**(args | change))


if __name__ == '__main__':
    unittest.main()
