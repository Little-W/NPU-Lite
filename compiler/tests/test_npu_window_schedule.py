from copy import deepcopy
import random
import unittest

from compiler.traditional.npu_window_schedule import (
    ScheduleTask, dependency_graph, simulate_window, optimize_window,
)
from compiler.tvm_backend.npu_schedule_screen import (
    expand_context, screen_document, build_tasks, memory_accesses, event_contract_audit,
)
from compiler.traditional.npu_task_cost import features, CostModel, parse_cost_trace, parse_dma_segment_trace, parse_dma_transpose_trace
from compiler.traditional.npu_memory_contract import attach_static_activation_table


class WindowScheduleTests(unittest.TestCase):
    def test_window_is_finite_and_cannot_hide_distant_complex(self):
        # An independent Complex task hidden behind a full window of Matrix
        # jobs cannot start just because an unbounded DAG makes it ready.
        tasks = [ScheduleTask('m'+str(i), 'matrix', 100) for i in range(12)]
        tasks += [ScheduleTask('c', 'complex', 900)]
        one = simulate_window(tasks, window=1, issue_cycles=1, dispatch_cycles=0)
        eight = simulate_window(tasks, window=8, issue_cycles=1, dispatch_cycles=0)
        large = simulate_window(tasks, window=64, issue_cycles=1, dispatch_cycles=0)
        self.assertGreater(one['estimated_cycles'], eight['estimated_cycles'])
        self.assertGreater(eight['estimated_cycles'], large['estimated_cycles'])
        order, result = optimize_window(tasks, window=8, issue_cycles=1, dispatch_cycles=0)
        self.assertLess(result['optimized']['estimated_cycles'], eight['estimated_cycles'])
        self.assertGreater(result['optimized']['matrix_complex_overlap_cycles'], 0)
        self.assertEqual([tasks[i].name for i in order if tasks[i].engine == 'matrix'],
                         ['m'+str(i) for i in range(12)])

    def test_memory_raw_war_waw_and_barrier_survive_reordering(self):
        region = (('l1', 64, 128),)
        tasks = [ScheduleTask('load', 'dma', 20, writes=region),
                 ScheduleTask('read', 'matrix', 200, reads=region),
                 ScheduleTask('overwrite', 'dma', 20, writes=region),
                 ScheduleTask('independent', 'complex', 300),
                 ScheduleTask('fence', 'control', 4, barrier=True),
                 ScheduleTask('after', 'matrix', 20)]
        order, result = optimize_window(tasks)
        pos = {tasks[i].name: j for j, i in enumerate(order)}
        self.assertLess(pos['load'], pos['read'])
        self.assertLess(pos['read'], pos['overwrite'])
        self.assertLess(pos['independent'], pos['fence'])
        self.assertLess(pos['fence'], pos['after'])
        intervals = result['optimized']['intervals']
        remapped = {tasks[i].name: intervals[j] for j, i in enumerate(order)}
        self.assertLessEqual(remapped['read'][1], remapped['overwrite'][0])
        self.assertLessEqual(remapped['independent'][1], remapped['after'][0])

    def test_invalid_dependencies_and_costs_fail_closed(self):
        for tasks in ([ScheduleTask('a', 'matrix', 0)],
                      [ScheduleTask('a', 'matrix', 2, ('b',)), ScheduleTask('b', 'dma', 1)],
                      [ScheduleTask('a', 'matrix', 1), ScheduleTask('a', 'complex', 1)]):
            with self.assertRaises(ValueError):
                simulate_window(tasks)

    def test_interval_frontiers_preserve_all_original_conflicts(self):
        rng = random.Random(17)
        tasks = []
        for i in range(180):
            lo = rng.randrange(0, 32)*8
            region = (('l1', lo, lo+rng.randrange(1, 24)*8),)
            write = rng.choice((True, False))
            tasks.append(ScheduleTask(str(i), rng.choice(('matrix', 'complex', 'dma')),
                rng.randrange(1, 200), reads=() if write else region,
                writes=region if write else (), barrier=i%41 == 0))
        order, _ = optimize_window(tasks)
        positions = {old: new for new, old in enumerate(order)}
        def overlap(a, b):
            return any(x[0] == y[0] and x[1] < y[2] and y[1] < x[2] for x in a for y in b)
        for i, a in enumerate(tasks):
            for j, b in enumerate(tasks[:i]):
                if (a.engine == b.engine or overlap(a.reads, b.writes)
                        or overlap(a.writes, b.reads) or overlap(a.writes, b.writes)):
                    self.assertLess(positions[j], positions[i])

    def test_analytical_cost_never_certifies_hardware_target(self):
        d = {'tensors': {}, 'operations': [{'name': 'fence', 'engine': 'control',
             'opcode': 'GLOBAL_FENCE', 'fields': {'control': {}}}]}
        report, output = screen_document(d, optimize=True)
        self.assertTrue(report['graph_estimate_meets_target'])
        self.assertFalse(report['hardware_target_verified'])
        self.assertFalse(report['measured_shape_coverage_complete'])
        self.assertEqual(report['current_program_bounds']['median']['estimated_cycles'],
                         report['bounds']['median']['estimated_cycles'])
        self.assertEqual(d, output)

    def test_loop_expansion_preserves_fixed_program_and_actual_tail(self):
        d = {'operations': [
            {'name': 'begin', 'engine': 'control', 'opcode': 'CONTEXT_LOOP_BEGIN',
             'fields': {'control': {'chunk_log2': 7}}},
            {'name': 'load', 'engine': 'dma', 'opcode': 'COPY_1D'},
            {'name': 'pv', 'engine': 'complex', 'opcode': 'ONLINE_SOFTMAX_PV',
             'depends_on': ['load'], 'fields': {'complex': {'length': 128}}},
            {'name': 'end', 'engine': 'control', 'opcode': 'CONTEXT_LOOP_END'},
        ]}
        before = deepcopy(d)
        expanded = expand_context(d, 129)['operations']
        self.assertEqual(d, before)
        self.assertEqual([o['fields']['complex']['valid_length'] for o in expanded
                          if o['opcode'] == 'ONLINE_SOFTMAX_PV'], [128, 1])
        self.assertEqual(expanded[4]['depends_on'], ['load@1'])

    def test_group_cost_fallback_is_separate_from_sampled_shape(self):
        op = dict(name='acc', engine='matrix', opcode='MQR4_GEMM', fields={
            'matrix': dict(rows=1, n=17, k=256, tile_columns=16, total_tiles=2,
                           phase='accum', first_tile=True)})
        key = features(op, {})
        sampled = CostModel({key: [230, 232, 240]})
        self.assertEqual(sampled.duration(op, {}), 232)
        self.assertEqual(CostModel().duration(op, {}), 231)
        self.assertEqual(sampled.coverage['measured_shape_tasks'], 1)
        latest = CostModel({key: [228]}, group_cycles=54, calibration_group_cycles=54)
        self.assertEqual(latest.duration(op, {}), 228)  # Do not subtract the already measured gain twice.
        projected = CostModel({key: [228]}, group_cycles=53, calibration_group_cycles=54)
        self.assertEqual(projected.duration(op, {}), 226)

    def test_patch_and_target_stay_adjacent(self):
        ops = [dict(name='patch', engine='control', opcode='CONTEXT_PATCH'),
               dict(name='target', engine='dma', opcode='COPY_1D'),
               dict(name='independent', engine='control', opcode='GLOBAL_FENCE')]
        tasks = build_tasks({'operations': ops}, CostModel())
        self.assertTrue(tasks[1].barrier)
        order, _ = optimize_window(tasks)
        self.assertEqual(order, [0, 1, 2])

    def test_unencoded_memory_edges_do_not_become_implicit_hardware_waits(self):
        ops = [dict(name='a', engine='dma'), dict(name='b', engine='matrix')]
        region = (('l1', 0, 16),)
        tasks = [ScheduleTask('a', 'dma', 8, writes=region),
                 ScheduleTask('b', 'matrix', 8, reads=region)]
        self.assertFalse(event_contract_audit({'operations': ops}, tasks)['deployable_event_contract'])
        tasks[1] = ScheduleTask('b', 'matrix', 8, ('a',), reads=region)
        self.assertTrue(event_contract_audit({'operations': ops}, tasks)['deployable_event_contract'])

    def test_unknown_activation_table_and_ddr_alias_fail_closed(self):
        op = dict(name='lut', engine='complex', opcode='ACT', fields={
            'common': {'quant_params': {'addr': 0, 'space': 'l1', 'dtype': 'int32'}},
            'complex': {'function': 'silu', 'length': 128}})
        self.assertFalse(memory_accesses(op, {})[2])
        op = dict(name='store', engine='dma', opcode='COPY_1D', fields={
            'common': {'dst': {'addr': 0, 'space': 'ddr', 'dtype': 'int8', 'region_bytes': 16}},
            'dma': {'count': 16}})
        self.assertFalse(memory_accesses(op, {})[2])

    def test_monitor_native_path_key_and_cold_warm_activation_are_distinct(self):
        shape = bytearray(256)
        def word(offset, value):
            shape[offset:offset+4] = value.to_bytes(4, 'little')
        word(0x38, 1 | 1 << 2 | 2 << 6)
        word(0x40, 1); word(0x44, 16); word(0x48, 896)
        word(0x3c, 1); word(0x5c, 3 << 8)
        raw = shape[::-1].hex()
        v1 = f'SOC_TASK_COST engine=2 opcode=65 shape={raw} cycles=243 status=0'
        self.assertFalse(parse_cost_trace(v1))
        self.assertEqual(len(parse_cost_trace(v1.replace('engine=', 'key_version=2 engine='))), 1)
        op = dict(engine='complex', opcode='ACT', fields={
            'complex': {'length': 256, 'function': 'silu'}})
        cold = features(op, {})
        op['fields']['complex']['function'] = 'silu_stream'
        self.assertNotEqual(cold, features(op, {}))

    def test_online_pv_metadata_is_valid_count_not_slice_role(self):
        shape = bytearray(256)
        def word(offset, value):
            shape[offset:offset+4] = value.to_bytes(4, 'little')
        word(0x38, 3 | 2 << 6); word(0x40, 1)
        word(0x44, 128); word(0x48, 128)
        word(0xac, 29)  # INT16 online valid_length = metadata[6:0]+1.
        raw = shape[::-1].hex()
        records = parse_cost_trace(f'SOC_TASK_COST key_version=2 engine=4 opcode=144 shape={raw} cycles=1234 status=0')
        op = dict(engine='complex', opcode='ONLINE_SOFTMAX_PV', fields={
            'common': {'src0': {'dtype': 'int16'}, 'dst': {'dtype': 'int32'}},
            'complex': {'length': 128, 'valid_length': 30, 'online_mode': 'init'}})
        self.assertIn(features(op, {}), records)
        shape[0x9f] = 2
        records = parse_cost_trace(f'SOC_TASK_COST key_version=2 engine=4 opcode=144 shape={shape[::-1].hex()} cycles=598 status=0')
        op['fields']['complex'].update(length=32, valid_length=32, online_mode='final')
        self.assertIn(features(op, {}), records)  # FINAL always normalizes 64 lanes.

    def test_guard_skip_and_replayed_online_update_follow_sequencer(self):
        d = {'operations': [
            dict(name='begin', engine='control', opcode='CONTEXT_LOOP_BEGIN',
                 fields={'control': {'chunk_log2': 7}}),
            dict(name='guard', engine='control', opcode='CONTEXT_GUARD',
                 fields={'control': {'predicate': 'valid_tokens_le', 'compare_value': 128, 'skip_commands': 2}}),
            dict(name='patch', engine='control', opcode='CONTEXT_PATCH'),
            dict(name='prefetch', engine='dma', opcode='COPY_1D'),
            dict(name='pv', engine='complex', opcode='ONLINE_SOFTMAX_PV',
                 fields={'complex': {'length': 128, 'online_mode': 'init'}}),
            dict(name='end', engine='control', opcode='CONTEXT_LOOP_END'),
        ]}
        before = deepcopy(d)
        small = expand_context(d, 30)['operations']
        self.assertEqual([x['name'] for x in small], ['begin', 'guard@0', 'pv@0', 'end'])
        self.assertEqual(small[2]['fields']['complex']['valid_length'], 30)
        large = expand_context(d, 129)['operations']
        self.assertEqual([x['fields']['complex']['online_mode'] for x in large if x['opcode']=='ONLINE_SOFTMAX_PV'],
                         ['init', 'update'])
        self.assertEqual(d, before)

    def test_pv_models_whole_value_matrix_and_read_modify_write_state(self):
        op = dict(name='pv', engine='complex', opcode='ONLINE_SOFTMAX_PV', fields={
            'common': {'src0': {'space': 'l1', 'addr': 0, 'dtype': 'int16'},
                       'src1': {'space': 'l1', 'addr': 1024, 'dtype': 'int16'},
                       'dst': {'space': 'l1', 'addr': 20000, 'dtype': 'int32'}},
            'complex': {'length': 128, 'online_mode': 'init'}})
        reads, writes, known = memory_accesses(op, {})
        self.assertTrue(known)
        self.assertIn(('l1', 1024, 1024+128*128), reads)
        self.assertIn(('l1', 20000, 20272), reads)
        self.assertIn(('l1', 20000, 20272), writes)
        op['fields']['complex']['online_mode'] = 'final'
        reads, writes, known = memory_accesses(op, {})
        self.assertEqual(reads, (('l1', 20000, 20272),))

    def test_static_indirect_table_effects_are_bound_to_instruction_fields(self):
        op = dict(name='lut', engine='complex', opcode='ACT', fields={
            'common': {'src0': {'space':'l1','addr':64,'dtype':'int8'},
                       'dst': {'space':'l1','addr':512,'dtype':'int8'},
                       'quant_params': {'space':'l1','addr':1024,'dtype':'int32'}},
            'complex': {'rows':1,'length':128,'function':'silu'}})
        attach_static_activation_table(op, table_address=2048)
        reads, writes, known = memory_accesses(op, {})
        self.assertTrue(known)
        self.assertIn(('l1',2048,2304), reads)
        self.assertEqual(writes, (('l1',512,640),))
        op['fields']['common']['src0']['addr'] += 64
        with self.assertRaisesRegex(ValueError, 'stale'):
            memory_accesses(op, {})

    def test_dma_geometry_is_part_of_cost_contract(self):
        op = dict(engine='dma', opcode='PACK', fields={
            'common': {'src0': {'space':'l1','dtype':'int16'},
                       'dst': {'space':'l1','dtype':'int16'}},
            'dma': {'segment_count':64,'segment_bytes':128,'segment_stride':512}})
        key = features(op, {})
        other = deepcopy(op)
        other['fields']['dma'].update(segment_count=128,segment_bytes=64)
        self.assertNotEqual(key,features(other, {}))
        raw = bytearray(256)
        def word(offset,value):
            raw[offset:offset+4] = value.to_bytes(4,'little')
        word(0x38,3 | 3<<6);word(0x40,1);word(0x48,64)
        raw[0xa8:0xaa]=(64).to_bytes(2,'little')
        raw[0xaa:0xac]=(128).to_bytes(2,'little');word(0xac,512)
        records = parse_cost_trace(f'SOC_TASK_COST key_version=2 engine=1 opcode=36 shape={raw[::-1].hex()} cycles=1500 status=0')
        self.assertIn(key,records)
        other=deepcopy(op);other['fields']['common']['src0']['addr']=2
        self.assertNotEqual(key,features(other,{}))
        bench='DMA_SEGMENT_PROFILE split=0 dtype=3 memory_stall=0 segments=64 bytes=128 stride=512 src_phase=0 dst_phase=0 cycles=1047\nDMA_SEGMENT_BANKED_ALL_PASS'
        self.assertEqual(parse_dma_segment_trace(bench)[key],[1047])
        self.assertFalse(parse_dma_segment_trace(bench.replace('memory_stall=0','memory_stall=1')))
        with self.assertRaises(ValueError):
            parse_dma_segment_trace(bench.replace('DMA_SEGMENT_BANKED_ALL_PASS',''))

    def test_cached_graph_scoring_equals_fresh_graph(self):
        tasks=[ScheduleTask('load','dma',30,writes=(('l1',0,64),)),
               ScheduleTask('m','matrix',80,('load',),reads=(('l1',0,64),)),
               ScheduleTask('c','complex',90),ScheduleTask('out','dma',20,('m',))]
        order,result=optimize_window(tasks)
        fresh=simulate_window([tasks[i] for i in order])
        self.assertEqual(result['optimized']['estimated_cycles'],fresh['estimated_cycles'])
        self.assertEqual(result['optimized']['intervals'],fresh['intervals'])

    def test_transpose_benchmark_matches_both_descriptor_strides(self):
        op=dict(engine='dma',opcode='TRANSPOSE_2D',fields={
            'common':{'src0':{'space':'l1','dtype':'int16'},'dst':{'space':'l1','dtype':'int16'}},
            'dma':{'shape':[16,64],'src_stride_bytes':[512,2],'dst_stride_bytes':[32,2]}})
        key=features(op,{})
        raw=bytearray(256)
        for offset,value in ((0x38,3|3<<6),(0x40,2),(0x48,16),(0x4c,64),(0x60,512),(0x78,32)):
            raw[offset:offset+4]=value.to_bytes(4,'little')
        trace=f'SOC_TASK_COST key_version=2 engine=1 opcode=35 shape={raw[::-1].hex()} cycles=441 status=0'
        self.assertIn(key,parse_cost_trace(trace))
        bench='DMA_TRANSPOSE_PROFILE dtype=3 memory_stall=0 rows=16 columns=64 src_stride=512 dst_stride=32 src_phase=0 dst_phase=0 inner_stride=0 cycles=441\nDMA_TRANSPOSE_BANKED_ALL_PASS'
        self.assertEqual(parse_dma_transpose_trace(bench)[key],[441])
        other=deepcopy(op);other['fields']['dma']['dst_stride_bytes'][0]=64
        self.assertNotEqual(key,features(other,{}))
        self.assertFalse(parse_dma_transpose_trace(bench.replace('memory_stall=0','memory_stall=1')))
        with self.assertRaises(ValueError):
            parse_dma_transpose_trace(bench.replace('DMA_TRANSPOSE_BANKED_ALL_PASS',''))


    def test_window_overlap_heuristic_and_bubble_metrics(self):
        # 8 independent matrix tasks followed by 8 independent complex tasks:
        # finite window=4 starves complex in original order, while interleaving exposes both.
        tasks = (
            [ScheduleTask(f'm{i}', 'matrix', 40) for i in range(8)]
            + [ScheduleTask(f'c{i}', 'complex', 40) for i in range(8)]
        )
        base = simulate_window(tasks, window=4, issue_cycles=1)
        order, search = optimize_window(tasks, window=4, issue_cycles=1)
        opt = search['optimized']
        self.assertLess(opt['estimated_cycles'], base['estimated_cycles'])
        self.assertGreater(opt['matrix_complex_overlap_cycles'], base['matrix_complex_overlap_cycles'])
        self.assertIn('all_engines_idle_cycles', opt)
        self.assertIn('matrix_complex_idle_cycles', opt)
        self.assertIn('dma_matrix_overlap_cycles', opt)
        self.assertEqual(len(order), len(tasks))


    def test_window_aware_scheduler_feeds_idle_engines_within_bounded_window(self):
        # A 6-task DMA+Matrix chain followed by independent Complex work:
        # window_aware/window_mc must keep both Matrix and Complex fed inside window=4.
        tasks = [
            ScheduleTask('d0', 'dma', 20),
            ScheduleTask('m0', 'matrix', 50, dependencies=('d0',)),
            ScheduleTask('m1', 'matrix', 50, dependencies=('m0',)),
            ScheduleTask('m2', 'matrix', 50, dependencies=('m1',)),
            ScheduleTask('m3', 'matrix', 50, dependencies=('m2',)),
            ScheduleTask('c0', 'complex', 50),
            ScheduleTask('c1', 'complex', 50, dependencies=('c0',)),
            ScheduleTask('c2', 'complex', 50, dependencies=('c1',)),
            ScheduleTask('c3', 'complex', 50, dependencies=('c2',)),
        ]
        order, search = optimize_window(tasks, window=4, issue_cycles=1)
        priorities = {item['priority'] for item in search['trials']}
        self.assertIn('window_aware', priorities)
        self.assertIn('window_mc', priorities)
        self.assertLess(
            search['optimized']['estimated_cycles'],
            search['baseline']['estimated_cycles'],
        )
        self.assertGreater(
            search['optimized']['matrix_complex_overlap_cycles'],
            search['baseline']['matrix_complex_overlap_cycles'],
        )
        self.assertEqual(len(order), len(tasks))

if __name__ == '__main__':
    unittest.main()
