"""Build a conservative schedule-screening graph from the actual low-level IR.

No numerical operation is dropped. Reordering preserves every explicit event,
engine order, memory conflict, ordered operation and sequencer-control boundary.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import replace
from collections import defaultdict
from math import ceil, prod

from compiler.traditional.npu_task_cost import CostModel, tensor, features
from compiler.traditional.npu_memory_contract import declared_effects
from compiler.traditional.npu_window_schedule import (
    ScheduleTask, dependency_graph, optimize_window, simulate_window,
)

BITS = {'int4': 4, 'int8': 8, 'int16': 16, 'int32': 32, 'fp16': 16, 'fp32': 32}


def memory_accesses(operation, tensors, *, direct_result_bypass=False):
    effects = declared_effects(operation)
    if effects is not None:
        return effects
    common = operation.get('fields', {}).get('common', {})
    engine = operation['engine']
    f = operation.get('fields', {}).get(engine, {})
    group_phase = f.get('phase') if engine == 'matrix' and operation['opcode'].startswith('MQR4') else None
    reads, writes = [], []
    known = True
    for role, ref in common.items():
        if role not in ('src0', 'src1', 'src2', 'aux0', 'aux1', 'dst', 'quant_params'):
            continue
        if group_phase == 'reduce' or (group_phase == 'final' and role not in ('aux1', 'dst')):
            continue  # REDUCE/FINAL do not re-read the GEMM operands/profile.
        if group_phase == 'accum' and role == 'src0':
            continue  # Dynamic A8's source row is not the Matrix A8 code buffer.
        if group_phase == 'accum' and role == 'dst' and direct_result_bypass:
            # npu_matrix_engine wires DIRECT_RESULT_BYPASS=1: the private
            # partial-result bus replaces the compatibility L1 C scratch.
            continue
        if (engine == 'complex' and operation['opcode'] == 'ONLINE_SOFTMAX_PV'
                and f.get('online_mode') == 'final' and role != 'dst'):
            continue
        t = tensor(ref, tensors)
        if not t:
            continue
        if 'addr' not in t or t.get('space') not in ('l1', 'ddr'):
            known = False
            continue
        size = t.get('region_bytes')
        if size is None:
            if engine == 'complex':
                size = ceil(int(f.get('length', 1))*int(f.get('rows', 1))*BITS.get(t.get('dtype', 'int8'), 8)/8)
                if operation['opcode'] == 'ONLINE_SOFTMAX_PV':
                    if role in ('src1', 'aux0'):
                        size *= 64  # One complete 64-value row for each score.
                    elif role == 'dst':
                        size = 16+64*4  # Magic/max/sum and FP32 numerators.
                if operation['opcode'] == 'ARGMAX':
                    if role == 'src0' and f.get('matrix_tiled_c'):
                        size = ceil(int(f.get('length', 1))/16)*64
                    elif role == 'dst':
                        size = 4  # Only the selected UINT32 index is stored.
                if role == 'quant_params':
                    # These four admitted ABI records are exactly 16 words.
                    # ACT tables and other records need an explicit extent.
                    if operation['opcode'] in ('REQUANTIZE', 'FP32_REQUANTIZE',
                                                'ADD_RESCALE', 'MUL_RESCALE'):
                        size = 64
                    else:
                        known = False
                if int(f.get('rows', 1)) > 1:
                    known = False  # row strides can exceed a dense interval.
            elif engine == 'dma':
                if f.get('count') is not None or f.get('shape') is not None:
                    size = ceil(int(f.get('count', prod(f.get('shape', [1]))))*BITS.get(t.get('dtype', 'int8'), 8)/8)
                else:
                    size = 0
                    known = False
                if operation['opcode'] not in ('COPY_1D', 'COPY_ND', 'FILL'):
                    known = False  # strided footprints require their declared extent.
            else:
                known = False
                size = 0
        start = int(t['addr'])
        if role == 'dst' and t['space'] == 'ddr':
            known = False  # unresolved GADDR bases can alias physical DDR.
        if int(size) <= 0:
            known = False
        region = (str(t['space']), start, start+int(size))
        (writes if role == 'dst' else reads).append(region)
        if operation['opcode'] == 'ONLINE_SOFTMAX_PV' and role == 'dst':
            reads.append(region)
        if engine == 'complex' and ((operation['opcode'] in ('DYNAMIC_A8', 'DYNAMIC_A8_INLINE') and role == 'src1')
                                  or (operation['opcode'] == 'RMS_A8' and role == 'src2')):
            # M4TS is updated by the producer as well as read for configuration.
            writes.append(region)
    # Group-requant effects are phase-specific. FINAL only reads packed shifts
    # and never touches the external output-scale record. That record is
    # written once by REDUCE; its later Complex readers may overlap FINAL.
    # Treating every pointer as RMW invents a WAR edge for every output tile.
    if engine == 'matrix' and operation['opcode'].startswith('MQR4'):
        for role in ('state', 'common_shifts', 'summaries', 'output_scale'):
            if ((group_phase == 'final' and role in ('summaries', 'output_scale'))
                    or (group_phase == 'accum' and role == 'output_scale')
                    or (group_phase == 'reduce' and role == 'common_shifts')):
                continue
            ref = f.get(role)
            if ref is None:
                continue
            t = tensor(ref, tensors)
            if 'addr' not in t or 'region_bytes' not in t:
                known = False
                continue
            r = (str(t['space']), int(t['addr']), int(t['addr'])+int(t['region_bytes']))
            if not (role == 'output_scale' and group_phase == 'reduce'):
                reads.append(r)
            if not ((role == 'common_shifts' and group_phase == 'final')
                    or (role == 'summaries' and group_phase == 'reduce')):
                writes.append(r)
        # aux1 points to the wide accumulator; conservatively keep all users ordered.
        if group_phase == 'accum' and common.get('aux1'):
            t = tensor(common['aux1'], tensors)
            if 'region_bytes' in t:
                writes.append((str(t['space']), int(t['addr']), int(t['addr'])+int(t['region_bytes'])))
    return tuple(reads), tuple(writes), known


def _event_ordered_argmax(operations):
    """Prove the hidden ARGMAX reduction state is ordered by real events.

    PARTIAL/FINAL share Complex state, not a global Matrix/DMA fence. Only
    relax the conservative cut when explicit ancestors (or a real ordered
    command) already serialize every earlier ARGMAX. No event is invented.
    """
    ancestors, last = {}, None
    chain_valid = True
    certified = set()
    for operation in operations:
        name = str(operation['name'])
        if operation.get('flags', {}).get('ordered'):
            ancestors.clear()
            last = None
            chain_valid = True
            continue
        inherited = 0
        for parent in operation.get('depends_on', ()):
            if parent in ancestors:
                bit, parents = ancestors[parent]
                inherited |= bit | parents
        bit = 1 << len(ancestors)
        ancestors[name] = bit, inherited
        if operation['engine'] == 'complex' and operation['opcode'] == 'ARGMAX':
            chain_valid = chain_valid and (last is None or bool(last & inherited))
            if chain_valid:
                certified.add(name)
            last = bit
    return certified


def build_tasks(document, costs: CostModel, *, for_reorder=True):
    tasks = []
    tensors = document.get('tensors', {})
    patch_target = False
    guarded_records = 0
    previous_meta = None
    event_ordered_argmax = _event_ordered_argmax(document['operations'])
    for op in document['operations']:
        reads, writes, known = memory_accesses(op, tensors, direct_result_bypass=
            document.get('target', {}).get('matrix_result_transport') == 'private_return')
        metadata = op['engine'] == 'control' and op['opcode'] in ('CONTEXT_PATCH', 'CONTEXT_GUARD')
        barrier = (bool(op.get('flags', {}).get('ordered'))
                   or (op['engine'] == 'control' and (for_reorder or not metadata))
                   or not known or (for_reorder and (patch_target or guarded_records > 0)))
        dependencies = tuple(op.get('depends_on', ()))
        if not for_reorder and previous_meta is not None:
            # Sequencer metadata is processed before its physical successor;
            # it does not wait for already dispatched engines to drain.
            dependencies += (previous_meta,)
        previous_meta = str(op['name']) if metadata else None
        # CONTEXT_PATCH modifies the immediately following command. Its target
        # cannot be moved away even when its memory is independent.
        patch_target = op['opcode'] == 'CONTEXT_PATCH'
        guarded_records = max(0, guarded_records-1)
        if op['opcode'] == 'CONTEXT_GUARD':
            guarded_records = int(op['fields']['control']['skip_commands'])
        # Even absent explicit ordered flags, reductions can carry internal
        # state across slices. They are never converted to pointwise chains.
        if (op['engine'] == 'complex' and op['opcode'] in (
            'NORM', 'STAT', 'SOFTMAX', 'FP32_SUM', 'ARGMAX')
                and not (op['opcode'] == 'ARGMAX' and str(op['name']) in event_ordered_argmax)):
            barrier = True
        tasks.append(ScheduleTask(str(op['name']), op['engine'], costs.duration(op, tensors),
                                  dependencies, reads, writes, barrier))
    return tasks


def traffic_floor(document, *, bytes_per_cycle, efficiency):
    """Raw DDR lower bound, independent of task overlap; never a speed claim."""
    if bytes_per_cycle <= 0 or not 0 < efficiency <= 1:
        raise ValueError('invalid DDR bandwidth configuration')
    tensors = document.get('tensors', {})
    reads = writes = 0
    for op in document['operations']:
        if op['engine'] != 'dma':
            continue
        f = op.get('fields', {}).get('dma', {})
        common = op.get('fields', {}).get('common', {})
        for role in ('src0', 'dst'):
            t = tensor(common.get(role), tensors)
            if t.get('space') != 'ddr':
                continue
            elements = int(f.get('count', prod(f.get('shape', [1]))))
            size = ceil(elements*BITS.get(t.get('dtype', 'int8'), 8)/8)
            if op['opcode'] in ('PACK', 'SPLIT', 'GATHER_ND', 'SCATTER_ND'):
                size = int(f.get('segment_count', f.get('block_count', 1)))*int(
                    f.get('segment_bytes', f.get('block_bytes', 1)))
            if role == 'src0':
                reads += size
            else:
                writes += size
    # One shared DDR data channel changes read/write direction; full duplex AXI
    # requests do not imply simultaneous physical DRAM reads and writes.
    cycles = ceil((reads+writes)/(bytes_per_cycle*efficiency))
    return dict(read_bytes=reads, write_bytes=writes, estimated_cycles=cycles,
                bytes_per_cycle=bytes_per_cycle, efficiency=efficiency,
                excludes_instruction_and_descriptor_bytes=True)


def event_contract_audit(document, tasks):
    """Do not mistake estimator-only memory edges for real command waits.

    A topological permutation of a memory proof graph is not by itself a
    deployable event graph. Check every cross-engine inferred edge against
    explicit events and actual ordered flags. Same-engine tasks cannot
    overlap, but no same-engine out-of-order completion is assumed here.
    """
    # Unknown footprints and stateful screening cuts deliberately overestimate
    # serialization. They are not hardware waits, and independent pairs around
    # them must not be mistaken for missing memory dependencies.
    graph = dependency_graph([replace(t, barrier=bool(op.get('flags', {}).get('ordered')))
                              for t, op in zip(tasks, document['operations'])])
    names = {t.name: i for i, t in enumerate(tasks)}
    ancestors, epoch_start = {}, 0
    missing, examples = 0, []
    for i, (op, task) in enumerate(zip(document['operations'], tasks)):
        if op.get('flags', {}).get('ordered'):
            # This actual hardware flag waits for all older live tasks and
            # blocks younger tasks until completion. Reset the proof epoch.
            ancestors.clear()
            epoch_start = i+1
            continue
        bits = 0
        for parent in task.dependencies:
            j = names[parent]
            if j >= epoch_start:
                bits |= ancestors[j] | (1 << (j-epoch_start))
        for j in graph[i]:
            if (j >= epoch_start and tasks[j].engine != task.engine
                    and not bits & (1 << (j-epoch_start))):
                missing += 1
                if len(examples) < 8:
                    examples.append([tasks[j].name, task.name])
        ancestors[i] = bits
    return dict(unencoded_cross_engine_edges=missing, examples=examples,
                deployable_event_contract=missing == 0)


def arithmetic_roofline(document):
    macs = dict(w4a8=0, w8a8=0, w16a16=0)
    for op in document['operations']:
        if op['engine'] != 'matrix':
            continue
        key = features(op, document.get('tensors', {}))
        if key[0] == 'mqr':
            if key[6] == 1:
                macs['w4a8'] += key[1]*key[3]*key[4]
        elif key[0] == 'direct':
            kind = 'w4a8' if key[5] == 'int4' else 'w16a16' if key[4] == 'int16' else 'w8a8'
            macs[kind] += key[1]*key[2]*key[3]
    peaks = dict(w4a8=1024, w8a8=512, w16a16=128)
    return dict(useful_macs=macs, peak_macs_per_cycle=peaks,
                arithmetic_only_cycles=sum(ceil(macs[k]/peaks[k]) for k in macs),
                scope='128 physical PE configuration; excludes reduction, scale and data supply')


def expand_context(document, context_tokens):
    """Expand only sequencer loops for timing; do not specialize the deployment IR."""
    if not 1 <= context_tokens <= 262144:
        raise ValueError('invalid active context length')
    operations = document['operations']
    def apply_guards(items):
        result, index = [], 0
        while index < len(items):
            item = items[index]
            result.append(item)
            if item['opcode'] == 'CONTEXT_GUARD' and not item.get('_screen_guard_evaluated'):
                result[-1] = dict(item, _screen_guard_evaluated=True)
                f = item['fields']['control']
                count, compare = int(f['skip_commands']), int(f['compare_value'])
                if count < 1 or index+count >= len(items):
                    raise ValueError('guard skip crosses timing block boundary')
                predicate = f['predicate']
                if predicate not in ('valid_tokens_le', 'position_ne', 'position_lt', 'position_ge'):
                    raise ValueError('unsupported sequencer guard predicate')
                taken = {'valid_tokens_le': context_tokens <= compare,
                         'position_ne': context_tokens-1 != compare,
                         'position_lt': context_tokens-1 < compare,
                         'position_ge': context_tokens-1 >= compare}[predicate]
                if taken:
                    if any(x['opcode'] in ('CONTEXT_LOOP_BEGIN', 'CONTEXT_LOOP_END')
                           for x in items[index+1:index+count+1]):
                        raise ValueError('guard crosses loop metadata')
                    index += count
            index += 1
        return result
    result = []
    i = 0
    while i < len(operations):
        op = operations[i]
        if op['opcode'] != 'CONTEXT_LOOP_BEGIN':
            result.append(deepcopy(op))
            i += 1
            continue
        end = next((j for j in range(i+1, len(operations))
                    if operations[j]['opcode'] == 'CONTEXT_LOOP_END'), None)
        if end is None or any(o['opcode'] == 'CONTEXT_LOOP_BEGIN' for o in operations[i+1:end]):
            raise ValueError('missing or nested context loop')
        chunk = 1 << int(op['fields']['control']['chunk_log2'])
        body = apply_guards(operations[i+1:end])
        names = {o['name'] for o in body}
        result.append(deepcopy(op))
        for iteration in range(ceil(context_tokens/chunk)):
            suffix = '@'+str(iteration)
            for original in body:
                item = deepcopy(original)
                item['name'] += suffix
                item['depends_on'] = [d+suffix if d in names else d
                                      for d in item.get('depends_on', ())]
                if item['engine'] == 'complex' and item['opcode'] == 'ONLINE_SOFTMAX_PV':
                    c = item['fields']['complex']
                    c['valid_length'] = min(chunk, context_tokens-iteration*chunk)
                    if iteration and c.get('online_mode') == 'init':
                        c['online_mode'] = 'update'
                result.append(item)
        result.append(deepcopy(operations[end]))
        i = end+1
    expanded = apply_guards(result)
    for item in expanded:
        item.pop('_screen_guard_evaluated', None)
    return dict(document, operations=expanded)


def screen_document(document, *, context_tokens=1, observations=None, group_cycles=55,
                    direct_cycles=None, window=8, issue_cycles=4, clock_hz=200_000_000,
                    target_token_per_s=10., optimize=False, ddr_bytes_per_cycle=32,
                    ddr_efficiency=0.8, cpu_tail_cycles=50000, uart_baud=115200,
                    text_bytes_per_token=8, calibration_group_cycles=55):
    # Reorder the fixed program first, then expand runtime loops for the requested history.
    if clock_hz <= 0 or target_token_per_s <= 0 or cpu_tail_cycles < 0 or uart_baud <= 0 or text_bytes_per_token < 0:
        raise ValueError('invalid clock, target or CPU/UART configuration')
    median = CostModel(observations, group_cycles=group_cycles, direct_cycles=direct_cycles,
                       calibration_group_cycles=calibration_group_cycles)
    fixed_tasks = build_tasks(document, median)
    order = list(range(len(fixed_tasks)))
    search = None
    if optimize:
        order, search = optimize_window(fixed_tasks, window=window, issue_cycles=issue_cycles)
    candidate = deepcopy(document)
    candidate['operations'] = [candidate['operations'][i] for i in order]
    audit = event_contract_audit(candidate, [fixed_tasks[i] for i in order])
    expanded = expand_context(candidate, context_tokens)
    traffic = traffic_floor(expanded, bytes_per_cycle=ddr_bytes_per_cycle,
                            efficiency=ddr_efficiency)
    arithmetic = arithmetic_roofline(expanded)
    uart_cycles = ceil(text_bytes_per_token*10*clock_hz/uart_baud)
    reports = {}
    original_reports = {}
    coverage = {}
    prototype, graph = None, None
    original_expanded = expand_context(document, context_tokens) if order != list(range(len(order))) else None
    original_prototype, original_graph = None, None
    for bound in ('low', 'median', 'high'):
        model = CostModel(observations, bound=bound, group_cycles=group_cycles,
                          direct_cycles=direct_cycles, calibration_group_cycles=calibration_group_cycles)
        if prototype is None:
            tasks = build_tasks(expanded, model, for_reorder=False)
            prototype = tasks
            graph = dependency_graph(tasks)
        else:
            tasks = [replace(t, cycles=model.duration(op, expanded.get('tensors', {})))
                     for t, op in zip(prototype, expanded['operations'])]
        report = simulate_window(tasks, window=window, issue_cycles=issue_cycles, _graph=graph)
        report.pop('intervals')
        report['engine_graph_cycles'] = report['estimated_cycles']
        report['matrix_useful_mac_duty_estimate'] = min(1., arithmetic['arithmetic_only_cycles']/max(
            1, report['engine_service_cycles'].get('matrix', 0)))
        # CPU tail is assumed sequential; UART can overlap the next inference.
        # The last text character still has to be delivered for this token.
        core = max(report['estimated_cycles'], traffic['estimated_cycles'])
        report['estimated_cycles'] = core+cpu_tail_cycles+uart_cycles
        report['estimated_token_per_s'] = clock_hz/report['estimated_cycles']
        report['engine_active_fraction'] = {engine: cycles/report['estimated_cycles']
            for engine, cycles in report['engine_service_cycles'].items()}
        report['matrix_complex_overlap_fraction'] = report['matrix_complex_overlap_cycles']/report['estimated_cycles']
        report['dma_matrix_overlap_fraction'] = report.get('dma_matrix_overlap_cycles', 0)/report['estimated_cycles']
        report['dma_complex_overlap_fraction'] = report.get('dma_complex_overlap_cycles', 0)/report['estimated_cycles']
        report['matrix_complex_idle_fraction'] = report.get('matrix_complex_idle_cycles', 0)/max(1, report['engine_graph_cycles'])
        report['all_engines_idle_fraction'] = report.get('all_engines_idle_cycles', 0)/max(1, report['engine_graph_cycles'])
        report['useful_ddr_payload_fraction'] = (traffic['read_bytes']+traffic['write_bytes'])/(
            ddr_bytes_per_cycle*report['estimated_cycles'])
        reports[bound] = report
        if original_expanded is not None:
            original_model = CostModel(observations, bound=bound, group_cycles=group_cycles,
                                       direct_cycles=direct_cycles, calibration_group_cycles=calibration_group_cycles)
            if original_prototype is None:
                original_tasks = build_tasks(original_expanded, original_model, for_reorder=False)
                original_prototype = original_tasks
                original_graph = dependency_graph(original_tasks)
            else:
                original_tasks = [replace(t, cycles=original_model.duration(op, document.get('tensors', {})))
                    for t, op in zip(original_prototype, original_expanded['operations'])]
            original_result = simulate_window(original_tasks, window=window, issue_cycles=issue_cycles,
                                               _graph=original_graph)
            original_result.pop('intervals')
            original_result['engine_graph_cycles'] = original_result['estimated_cycles']
            original_result['estimated_cycles'] = max(original_result['estimated_cycles'],
                traffic['estimated_cycles'])+cpu_tail_cycles+uart_cycles
            original_result['estimated_token_per_s'] = clock_hz/original_result['estimated_cycles']
            original_reports[bound] = original_result
        else:
            original_reports[bound] = dict(report)
        if bound == 'median':
            breakdown = defaultdict(lambda: dict(tasks=0, cycles=0))
            for op, task in zip(expanded['operations'], tasks):
                phase = op.get('fields', {}).get('matrix', {}).get('phase')
                key = '/'.join((op['engine'], op['opcode'], str(phase or ''))).rstrip('/')
                breakdown[key]['tasks'] += 1
                breakdown[key]['cycles'] += task.cycles
            report['service_breakdown'] = dict(sorted(breakdown.items(), key=lambda x: -x[1]['cycles']))
            coverage = dict(model.coverage)
            coverage['unprofiled_shape_count'] = len(model.unprofiled)
            coverage['unprofiled_top'] = sorted(model.unprofiled.items(), key=lambda x: -x[1])[:15]
    calibrated = coverage.get('analytical_tasks', 0) == 0
    service = reports['median']['engine_service_cycles']
    engine_floor = max(service.values(), default=0)
    target_cycles = int(clock_hz/target_token_per_s)
    report = dict(schema='transformer_npu.schedule_screen.v1', context_tokens=context_tokens,
                  clock_hz=clock_hz, window=window, issue_cycles=issue_cycles,
                  group_service_cycles=group_cycles, calibration_group_service_cycles=calibration_group_cycles,
                  bounds=reports, coverage=coverage,
                  current_program_bounds=original_reports,
                  scheduling_cycle_saving={b:original_reports[b]['estimated_cycles']-reports[b]['estimated_cycles']
                                           for b in reports},
                  ddr_traffic_lower_bound=traffic,
                  arithmetic_roofline=arithmetic,
                  parallelism_budget=dict(engine_serial_floor_cycles=engine_floor,
                      engine_only_token_per_s=clock_hz/max(1, engine_floor),
                      additional_cycles_to_remove=max(0, reports['median']['estimated_cycles']-target_cycles),
                      complex_service_cycles=service.get('complex', 0),
                      matrix_service_cycles=service.get('matrix', 0),
                      dma_service_cycles=service.get('dma', 0),
                      is_hardware_lower_bound=False),
                  inference_scope='one decode token at the supplied actual history; prefill excluded',
                  output_assumptions=dict(cpu_tail_cycles=cpu_tail_cycles,
                      text_bytes_per_token=text_bytes_per_token, uart_baud=uart_baud,
                      uart_tail_cycles=uart_cycles, calibrated=False),
                  hardware_projection=group_cycles != calibration_group_cycles,
                  event_contract_audit=audit,
                  target_token_per_s=target_token_per_s,
                  target_cycle_budget=int(clock_hz/target_token_per_s),
                  graph_estimate_meets_target=reports['high']['estimated_cycles'] <= clock_hz/target_token_per_s,
                  measured_shape_coverage_complete=calibrated,
                  hardware_target_verified=False, semantic_acceptance=False,
                  reordered_operations=sum(i != j for i, j in enumerate(order)),
                  notes=['Screening model; not measured full-token throughput.',
                         'Missing cost shapes use explicit analytical costs and a wider uncertainty band.',
                         'Ordered/stateful/unknown-footprint operations remain cuts; sequencer PATCH/GUARD are not engine drains.',
                         'Bank contention is not re-simulated; CPU/UART tail uses explicit assumptions.',
                         'A group service different from the calibration reference is an unimplemented hardware scenario.',
                         'Only explicit graph dependencies and proven non-conflicting memory can be reordered.'])
    if search is not None:
        for item in ('baseline', 'optimized'):
            search[item].pop('intervals', None)
        report['fixed_program_search'] = search
    return report, candidate


def screen_prefill_document(document, *, prefill_tokens: int, observations=None,
                            group_cycles=55, direct_cycles=None, window=8,
                            issue_cycles=4, clock_hz=200_000_000,
                            target_token_per_s=10., optimize=False,
                            ddr_bytes_per_cycle=32, ddr_efficiency=0.8,
                            cpu_tail_cycles=50000, uart_baud=115200,
                            text_bytes_per_token=8,
                            calibration_group_cycles=55):
    """Estimate prompt TTFT with intermediate-token LM Head skipping.

    Uses ``metadata.prefill_entry.prefill_command_count`` when present so
    tokens ``0 .. prefill_tokens-2`` execute only the drained decoder prefix
    (updating KV) while token ``prefill_tokens-1`` runs the full graph
    including final RMSNorm, LM Head, and Argmax.
    """
    if prefill_tokens < 1:
        raise ValueError('prefill_tokens must be positive')
    entry = document.get('metadata', {}).get('prefill_entry') or {}
    prefill_count = int(entry.get('prefill_command_count', 0))
    total_commands = len(document.get('operations', ()))
    has_prefill_prefix = 3 <= prefill_count < total_commands
    common_kwargs = dict(
        observations=observations, group_cycles=group_cycles,
        direct_cycles=direct_cycles, window=window, issue_cycles=issue_cycles,
        clock_hz=clock_hz, target_token_per_s=target_token_per_s,
        optimize=optimize, ddr_bytes_per_cycle=ddr_bytes_per_cycle,
        ddr_efficiency=ddr_efficiency, cpu_tail_cycles=cpu_tail_cycles,
        uart_baud=uart_baud, text_bytes_per_token=text_bytes_per_token,
        calibration_group_cycles=calibration_group_cycles,
    )
    final_report, _ = screen_document(
        document, context_tokens=prefill_tokens, **common_kwargs
    )
    final_cycles = int(final_report['bounds']['median']['estimated_cycles'])
    final_graph_cycles = int(final_report['bounds']['median']['engine_graph_cycles'])
    if has_prefill_prefix and prefill_tokens > 1:
        prefix_doc = dict(document, operations=document['operations'][:prefill_count])
        # Representative midpoint context for intermediate prompt tokens (1..P-1).
        mid_ctx = max(1, prefill_tokens // 2)
        inter_report, _ = screen_document(
            prefix_doc, context_tokens=mid_ctx, **common_kwargs
        )
        base_mid_report, _ = screen_document(
            document, context_tokens=mid_ctx, **common_kwargs
        )
        inter_graph = int(inter_report['bounds']['median']['engine_graph_cycles'])
        base_mid_graph = int(base_mid_report['bounds']['median']['engine_graph_cycles'])
        inter_total = int(inter_report['bounds']['median']['estimated_cycles'])
        base_mid_total = int(base_mid_report['bounds']['median']['estimated_cycles'])
    else:
        inter_graph = base_mid_graph = final_graph_cycles
        inter_total = base_mid_total = final_cycles
    baseline_ttft_cycles = (prefill_tokens - 1) * base_mid_total + final_cycles
    optimized_ttft_cycles = (prefill_tokens - 1) * inter_total + final_cycles
    saved_cycles = baseline_ttft_cycles - optimized_ttft_cycles
    return dict(
        prefill_tokens=prefill_tokens,
        prefill_command_count=prefill_count if has_prefill_prefix else total_commands,
        full_command_count=total_commands,
        skipped_commands_per_intermediate_token=(
            total_commands - prefill_count if has_prefill_prefix else 0
        ),
        prefill_skip_enabled=has_prefill_prefix,
        intermediate_token_graph_cycles=inter_graph,
        baseline_intermediate_token_graph_cycles=base_mid_graph,
        final_token_graph_cycles=final_graph_cycles,
        baseline_ttft_cycles=baseline_ttft_cycles,
        optimized_ttft_cycles=optimized_ttft_cycles,
        ttft_saved_cycles=saved_cycles,
        ttft_saving_fraction=saved_cycles / max(1, baseline_ttft_cycles),
        baseline_ttft_ms=baseline_ttft_cycles / clock_hz * 1000.0,
        optimized_ttft_ms=optimized_ttft_cycles / clock_hz * 1000.0,
    )
