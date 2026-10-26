"""Batch GQA query rows and pipeline QK, DMA packing, and score requantization.

Only scheduling/layout change: INT16 dot products and their existing score
quantization records are retained. No extra floating-point operation is used.
The caller owns these scratch ranges until all returned commands retire.
"""
from __future__ import annotations

from copy import deepcopy


def _ref(addr, dtype, size):
    return dict(addr=addr, space='l1', dtype=dtype, region_bytes=size)


def build_qk_pipeline(*, prefix, query_base, history_base, score_base,
                      score_row_bytes, quant_params, query_heads, kv_heads,
                      head_dim, chunk_tokens, query_scratch, key_scratch,
                      result_scratch, compact_scratch, query_stage_scratch,
                      heads_per_command=8):
    """Return query preloads, a finite event DAG, and per-head terminals.

    Native Direct A stores K-major rows, padded to eight bytes. Its full C
    tile stores column pairs at 128-byte strides (16 rows, two INT32s/row).
    Two 1-KiB C banks survive until the last DMA reader. Compact INT32 score
    rows are retained for the chunk, freeing Matrix from per-tile Complex
    backpressure. Scalar score qparams allow one requant command per head; QRQ1 retains
    its legacy high-mul/POT rounding (not Matrix's single final RNE).
    Every resource/buffer order is an explicit event, not assumed engine FIFO.
    All commands support at most two direct waits after transitive reduction.
    """
    if (query_heads < 1 or kv_heads < 1 or query_heads % kv_heads
            or not 1 <= heads_per_command <= 8 or head_dim < 1
            or head_dim > 4864 or not 16 <= chunk_tokens <= 256 or chunk_tokens % 16
            or score_row_bytes < chunk_tokens * 2):
        raise ValueError('unsupported batched QK geometry')
    group = query_heads // kv_heads
    batches = [(kv, start, min(heads_per_command, group-start))
               for kv in range(kv_heads)
               for start in range(0, group, heads_per_command)]
    query_bytes = [head_dim * ((count*2+7)//8*8) for _, _, count in batches]
    # The fast read port fetches whole 32-byte beats, including the final
    # unused lanes. Reserve that physical overread as well as the live data.
    query_spans = [(head_dim-1)*((count*2+7)//8*8)+(count*2+31)//32*32
                   for _, _, count in batches]
    q_offsets, offset = [], 0
    for size in query_spans:
        q_offsets.append(offset)
        offset += (size+63)//64*64
    ranges = [(query_scratch, query_scratch+offset, 'query'),
              (key_scratch, key_scratch+2*head_dim*32, 'key'),
              (result_scratch, result_scratch+2048, 'result'),
              (compact_scratch, compact_scratch+query_heads*chunk_tokens*4, 'compact'),
              (query_stage_scratch, query_stage_scratch+max(query_bytes), 'query stage'),
              (score_base, score_base+query_heads*score_row_bytes, 'score'),
              (query_base, query_base+query_heads*head_dim*2, 'source query'),
              (history_base, history_base+chunk_tokens*kv_heads*head_dim*4, 'history')]
    for i, (lo, hi, name) in enumerate(ranges):
        if lo < 0 or lo % 8 or hi > 2**21:
            raise ValueError(f'{name} scratch is outside aligned L1')
        if any(lo < b and a < hi for a, b, _ in ranges[:i]):
            raise ValueError(f'{name} scratch aliases another live region')
    preloads, commands, ancestors = [], [], {}

    def emit(name, engine, opcode, common, fields, dependencies=(), *, preload=False):
        dependencies = list(dict.fromkeys(d for d in dependencies if d))
        # Remove a wait only when another retained wait transitively proves it.
        dependencies = [d for d in dependencies if not any(
            d in ancestors.get(other, ()) for other in dependencies if d != other)]
        if len(dependencies) > 2:
            raise ValueError(f'{name} requires more than two event waits')
        op = dict(name=name, engine=engine, opcode=opcode,
                  fields=dict(common=common, **{engine: fields}))
        if dependencies:
            op['depends_on'] = dependencies
        ancestors[name] = set(dependencies)
        for dependency in dependencies:
            ancestors[name].update(ancestors.get(dependency, ()))
        (preloads if preload else commands).append(op)
        return name

    for b, (kv, start, count) in enumerate(batches):
        stride = (count*2+7)//8*8
        padded_rows = stride//2
        # TRANSPOSE_2D only writes dense rows. Pad the row-major source via
        # DMA, then transpose the padded extent; never depend on unallocated
        # bytes beyond the last query head.
        emit(f'{prefix}.query_batch{b}.zero', 'dma', 'FILL', dict(
            dst=_ref(query_stage_scratch, 'int16', query_bytes[b])),
            dict(count=padded_rows*head_dim, shape=[padded_rows*head_dim], fill_value=0),
            preload=True)
        emit(f'{prefix}.query_batch{b}.copy', 'dma', 'COPY_1D', dict(
            src0=_ref(query_base+(kv*group+start)*head_dim*2, 'int16', count*head_dim*2),
            dst=_ref(query_stage_scratch, 'int16', query_bytes[b])),
            dict(count=count*head_dim, shape=[count*head_dim]), preload=True)
        emit(f'{prefix}.query_batch{b}', 'dma', 'TRANSPOSE_2D', dict(
            src0=_ref(query_stage_scratch, 'int16', query_bytes[b]),
            dst=_ref(query_scratch+q_offsets[b], 'int16', query_bytes[b])),
            dict(shape=[padded_rows, head_dim], src_stride_bytes=head_dim*2,
                 dst_stride_bytes=stride), preload=True)
        # Preloads are a small region-entry barrier. The caller places them
        # before the context loop, so Q is materialized once per decode.
        for op in preloads[-3:]:
            op['flags'] = dict(ordered=True)

    complex_tail = pack_tail = None
    key_reader, result_reader = [None]*2, [None]*2
    terminals = {}
    sequence = 0
    for kv in range(kv_heads):
        for tile in range(0, chunk_tokens, 16):
            key_bank = (kv*(chunk_tokens//16)+tile//16) % 2
            key_addr = key_scratch+key_bank*head_dim*32
            key_name = f'{prefix}.kv{kv}.t{tile}.key'
            key_ready = emit(key_name, 'dma', 'TRANSPOSE_2D', dict(
                src0=_ref(history_base+tile*kv_heads*head_dim*4+kv*head_dim*2,
                          'int16', 15*kv_heads*head_dim*4+head_dim*2),
                dst=_ref(key_addr, 'int16', head_dim*32)),
                dict(shape=[16, head_dim], src_stride_bytes=kv_heads*head_dim*4),
                [key_reader[key_bank]])
            matrix_tail = None
            for b, (batch_kv, start, count) in enumerate(batches):
                if batch_kv != kv:
                    continue
                bank = sequence % 2
                c_addr = result_scratch+bank*1024
                matrix = emit(f'{prefix}.kv{kv}.t{tile}.batch{b}.gemm',
                    'matrix', 'DIRECT_GEMM', dict(
                        src0=_ref(query_scratch+q_offsets[b], 'int16', query_spans[b]),
                        src1=_ref(key_addr, 'int16', head_dim*32),
                        dst=_ref(c_addr, 'int32', 1024)),
                    dict(m=count, n=16, k=head_dim, requant_shift=0,
                         accumulate_c=False, compact_a=True, compact_c=False,
                         final_output=True, overflow_mode='saturate'),
                    [matrix_tail, key_ready, result_reader[bank]])
                matrix_tail = key_reader[key_bank] = matrix
                for row in range(count):
                    qhead = kv*group+start+row
                    packed = compact_scratch+qhead*chunk_tokens*4+tile*4
                    packed_ready = emit(f'{prefix}.kv{kv}.t{tile}.q{qhead}.pack',
                        'dma', 'PACK', dict(
                            src0=_ref(c_addr+row*8, 'int32', 7*128+8),
                            dst=_ref(packed, 'int32', 64)),
                        dict(segment_count=8, segment_bytes=8, segment_stride=128),
                        [matrix, pack_tail])
                    pack_tail = result_reader[bank] = packed_ready
                sequence += 1
        # This batch uses scalar per-tensor score qparams. Existing Q31 rounding/saturation for
        # each score is unchanged by coalescing its 16-element commands.
        head_batch = min(group, 256//chunk_tokens) if score_row_bytes == chunk_tokens*2 else 1
        for qhead in range(kv*group, (kv+1)*group, head_batch):
            count = min(head_batch, (kv+1)*group-qhead)
            length = count*chunk_tokens
            complex_tail = emit(f'{prefix}.q{qhead}.score_requant',
                'complex', 'REQUANTIZE', dict(
                    src0=_ref(compact_scratch+qhead*chunk_tokens*4, 'int32', length*4),
                    dst=_ref(score_base+qhead*score_row_bytes, 'int16', length*2),
                    quant_params=deepcopy(quant_params)),
                dict(rows=1, length=length), [pack_tail, complex_tail])
            for h in range(qhead, qhead+count):
                terminals[h] = complex_tail
    return preloads, commands, terminals


def interleave_qk_pipeline(commands, *, costs=None, tensors=None, window=8):
    """Expose independent Matrix/Complex jobs inside the hardware window.

    The explicit DAG encodes every buffer lifetime, including same-engine
    hazards. Unrelated tasks on one engine may bypass one another, as in RTL.
    Validate *all* earlier memory conflicts, without the generic estimator's
    FIFO/frontier shortcut, before allowing that freedom in this small region.
    """
    from compiler.traditional.npu_task_cost import CostModel
    from compiler.tvm_backend.npu_schedule_screen import build_tasks
    from compiler.traditional.npu_window_schedule import optimize_window
    document = dict(tensors=tensors or {}, operations=commands)
    tasks = build_tasks(document, costs or CostModel())
    names = {t.name: i for i, t in enumerate(tasks)}
    graph, ancestors = [], []
    def overlap(a, b):
        return any(x[0] == y[0] and x[1] < y[2] and y[1] < x[2] for x in a for y in b)
    for i, task in enumerate(tasks):
        if task.barrier:
            raise ValueError('QK pipeline region contains an unproven/control boundary')
        parents = {names[d] for d in task.dependencies}
        if any(j >= i for j in parents):
            raise ValueError('QK pipeline has a future event dependency')
        inherited = set(parents)
        for j in parents:
            inherited.update(ancestors[j])
        for j, other in enumerate(tasks[:i]):
            hazard = (overlap(other.writes, task.reads) or overlap(other.reads, task.writes)
                      or overlap(other.writes, task.writes))
            if hazard and j not in inherited:
                raise ValueError(f'unencoded QK buffer lifetime: {other.name} -> {task.name}')
        graph.append(parents)
        ancestors.append(inherited)
    order, score = optimize_window(tasks, window=window, _graph=graph)
    result = [deepcopy(commands[i]) for i in order]
    score['all_memory_conflicts_explicitly_encoded'] = True
    score['implicit_engine_fifo'] = False
    return result, score
