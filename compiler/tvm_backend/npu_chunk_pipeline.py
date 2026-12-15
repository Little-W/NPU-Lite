"""Expose completed producer chunks to pointwise Complex consumers.

This pass changes command placement and events only. It never changes scales,
rounding, tensor layout or the global reduction boundary of dynamic A8.
"""
from __future__ import annotations

from math import prod

from compiler.traditional.npu_task_cost import tensor
from compiler.tvm_backend.npu_schedule_screen import memory_accesses


def _overlap(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _dense(ref, count, tensors):
    t = tensor(ref, tensors)
    width = {'int8': 1, 'int16': 2, 'int32': 4}.get(t.get('dtype'))
    if width is None or t.get('space') != 'l1' or 'addr' not in t:
        return None
    start = int(t['addr'])
    if count < 1 or start < 0 or start + count * width > 2**21:
        return None
    return ('l1', start, start + count * width)


def pipeline_pointwise_chunks(operations, tensors, *, producer_names,
                              requant_names, join_names, side_names,
                              whole_terminal, parameter_producers,
                              obsolete_requant_parents=(), direct_result_bypass=False):
    """Move REQUANTIZE/MUL_RESCALE pairs directly behind dense COPY_1D writes.

    ``side_names`` are completed SiLU chunks. Their parameters are immutable
    throughout this region. All destination chunks must be disjoint and each
    requant input must equal one producer's *actual* dense destination, not a
    guessed command-name suffix or an oversized tensor allocation.

    The first requant waits for its producer and side input (also proving
    parameter readiness); later requants wait for their producer and the
    preceding join. Every join additionally waits for its own side input.
    Consequently the final join dominates all chunks using at most two waits.
    Unknown memory effects, ordered/control fences, aliases or unsupported
    layouts make the pass leave the entire region unchanged.
    """
    if not (requant_names and len(requant_names) == len(join_names) == len(side_names)):
        return False
    by_name = {str(o['name']): o for o in operations}
    if len(by_name) != len(operations):
        return False
    required = [*producer_names, *requant_names, *join_names, *side_names,
                *parameter_producers, whole_terminal]
    if any(name not in by_name for name in required):
        return False
    index = {str(o['name']): i for i, o in enumerate(operations)}
    moved = set(requant_names) | set(join_names)
    if len(moved) != 2 * len(requant_names):
        return False
    obsolete = set(obsolete_requant_parents) | {whole_terminal} | set(requant_names)
    effects, pairs, destinations = {}, [], []

    def effect(name):
        if name not in effects:
            effects[name] = memory_accesses(by_name[name], tensors,
                                           direct_result_bypass=direct_result_bypass)
        return effects[name]

    ancestors, todo = set(), [side_names[0]]
    while todo:
        name = todo.pop()
        if name in ancestors:
            continue
        ancestors.add(name)
        if name in by_name:
            todo.extend(by_name[name].get('depends_on', ()))
    if not parameter_producers or not set(parameter_producers) <= ancestors:
        return False
    parameter_ranges = []
    for name in parameter_producers:
        if not effect(name)[2]:
            return False
        parameter_ranges.extend(effect(name)[1])

    producers = {}
    for name in producer_names:
        op = by_name[name]
        f = op.get('fields', {}).get('dma', {})
        if op['engine'] != 'dma' or op['opcode'] != 'COPY_1D':
            return False
        count = int(f.get('count', prod(f.get('shape', [0]))))
        dst = _dense(op['fields']['common'].get('dst'), count, tensors)
        if not count or dst is None or dst in producers:
            return False
        producers[dst] = name

    for rname, jname, sname in zip(requant_names, join_names, side_names, strict=True):
        r, j, s = (by_name[n] for n in (rname, jname, sname))
        if (r['engine'] != j['engine'] or r['engine'] != 'complex'
                or r['opcode'] != 'REQUANTIZE' or j['opcode'] != 'MUL_RESCALE'
                or s['engine'] != 'complex' or s['opcode'] != 'ACT'
                or s.get('fields', {}).get('complex', {}).get('function') not in ('silu', 'silu_stream')):
            return False
        rf, jf, sf = (o.get('fields', {}).get('complex', {}) for o in (r, j, s))
        length = int(rf.get('length', 0))
        if not (0 < length <= 256 and int(jf.get('length', 0)) == length
                and int(sf.get('length', 0)) == length
                and all(int(f.get('rows', 1)) == 1 for f in (rf, jf, sf))):
            return False
        rc, jc, sc = (o['fields']['common'] for o in (r, j, s))
        for common in (rc, jc):
            param = _dense(common.get('quant_params'), 16, tensors)
            if param is None or not any(param[0] == p[0] and p[1] <= param[1]
                                        and param[2] <= p[2] for p in parameter_ranges):
                return False
        source = _dense(rc.get('src0'), length, tensors)
        producer = producers.get(source)
        rd, jd, sd = (_dense(c.get('dst'), length, tensors) for c in (rc, jc, sc))
        if (producer is None or None in (rd, jd, sd)
                or rd != _dense(jc.get('src1'), length, tensors)
                or sd != _dense(jc.get('src0'), length, tensors)
                or any(_overlap(a, b) for a, b in ((rd, jd), (sd, rd), (sd, jd)))
                or any(_overlap(a, b) for a in (rd, jd) for b in destinations)):
            return False
        # 不推测旧事件的含义：只替换调用者确认的旧整行/逐块串行等待。
        if (not set(r.get('depends_on', ())) <= obsolete
                or not set(j.get('depends_on', ())) <= {rname, sname}
                or any(o.get('flags') for o in (r, j))
                or not index[sname] < index[producer] < index[rname] < index[jname]):
            return False
        if not all(effect(n)[2] for n in (rname, jname, sname)):
            return False
        destinations.extend((rd, jd))
        pairs.append((producer, rname, jname, sname))

    if len({p[0] for p in pairs}) != len(pairs):
        return False
    if [index[p[0]] for p in pairs] != sorted(index[p[0]] for p in pairs):
        return False
    # 不同块之间也不得有隐藏的数据交换；否则不能跳过原来的串行边。
    for i, (_, rname, jname, _) in enumerate(pairs):
        r = (*effect(rname)[0], *effect(jname)[0])
        w = (*effect(rname)[1], *effect(jname)[1])
        for _, other_r, other_j, _ in pairs[:i]:
            other_reads = (*effect(other_r)[0], *effect(other_j)[0])
            other_writes = (*effect(other_r)[1], *effect(other_j)[1])
            if (any(_overlap(a, b) for a in w for b in (*other_reads, *other_writes))
                    or any(_overlap(a, b) for a in r for b in other_writes)):
                return False
    params = [(_dense(by_name[n]['fields']['common']['quant_params'], 16, tensors))
              for n in (*requant_names, *join_names)]
    for other in operations[min(index[n] for n in parameter_producers)+1:
                            max(index[n] for n in join_names)]:
        name = str(other['name'])
        if name in moved or name in parameter_producers:
            continue
        _, w, known = effect(name)
        if not known or any(_overlap(a, b) for a in params for b in w):
            return False
    # 提前执行不能跨越任何真实 RAW/WAR/WAW 或全局屏障。
    for producer, rname, jname, sname in pairs:
        reads = (*effect(rname)[0], *effect(jname)[0])
        writes = (*effect(rname)[1], *effect(jname)[1])
        for other in operations[index[producer] + 1:index[jname]]:
            name = str(other['name'])
            if name in moved:
                continue
            if other.get('flags', {}).get('ordered') or other['engine'] not in ('matrix', 'dma', 'complex'):
                return False
            if (other['engine'] == 'complex' and other.get('fields', {}).get('complex',
                    {}).get('slice_role', 'single') != 'single'):
                # 分片归约还持有私有状态；显式内存范围不能证明它可被跨越。
                return False
            r, w, known = effect(name)
            if (not known or any(_overlap(a, b) for a in reads for b in w)
                    or any(_overlap(a, b) for a in writes for b in (*r, *w))):
                return False
        # Side 数据和常量参数必须在第一个生产块之前就已完成，并保持不变。
        for source in effect(jname)[0]:
            if source in effect(rname)[1]:
                continue
            for other in operations[index[sname] + 1:index[producer]]:
                if str(other['name']) in moved:
                    continue
                _, w, known = effect(str(other['name']))
                if not known or any(_overlap(source, b) for b in w):
                    return False

    # 到此才提交变更；所有失败路径都不修改输入 IR。
    insertions = {}
    for i, (producer, rname, jname, sname) in enumerate(pairs):
        by_name[rname]['depends_on'] = [producer, sname if i == 0 else pairs[i-1][2]]
        by_name[jname]['depends_on'] = [rname, sname]
        insertions[producer] = [by_name[rname], by_name[jname]]
    result = []
    for op in operations:
        name = str(op['name'])
        if name not in moved:
            result.append(op)
            result.extend(insertions.get(name, ()))
    operations[:] = result
    return True


def pipeline_unary_chunks(operations, tensors, *, producer_names,
                          requant_names, whole_terminal, parameter_producers,
                          obsolete_requant_parents=(),
                          direct_result_bypass=False):
    """Move unary REQUANTIZE chunks directly behind dense COPY_1D writes.

    Applies the same strict memory-effect, non-aliasing, parameter-immutability,
    and two-wait-event proofs as ``pipeline_pointwise_chunks`` for single-input
    pointwise consumers (e.g. projection output requantization) across the full
    2 MiB L1 address space.
    """
    if not requant_names:
        return False
    by_name = {str(o['name']): o for o in operations}
    if len(by_name) != len(operations):
        return False
    required = [*producer_names, *requant_names, *parameter_producers, whole_terminal]
    if any(name not in by_name for name in required):
        return False
    index = {str(o['name']): i for i, o in enumerate(operations)}
    moved = set(requant_names)
    if len(moved) != len(requant_names):
        return False
    obsolete = set(obsolete_requant_parents) | {whole_terminal} | set(requant_names)
    effects, pairs, destinations = {}, [], []

    def effect(name):
        if name not in effects:
            effects[name] = memory_accesses(by_name[name], tensors,
                                            direct_result_bypass=direct_result_bypass)
        return effects[name]

    if not parameter_producers or len(parameter_producers) != 1:
        return False
    parameter_ranges = []
    for name in parameter_producers:
        if not effect(name)[2]:
            return False
        parameter_ranges.extend(effect(name)[1])

    producers = {}
    for name in producer_names:
        op = by_name[name]
        f = op.get('fields', {}).get('dma', {})
        if op['engine'] != 'dma' or op['opcode'] != 'COPY_1D':
            return False
        count = int(f.get('count', prod(f.get('shape', [0]))))
        dst = _dense(op['fields']['common'].get('dst'), count, tensors)
        if not count or dst is None or dst in producers:
            return False
        producers[dst] = name

    param_prod = parameter_producers[0]
    for rname in requant_names:
        r = by_name[rname]
        if r['engine'] != 'complex' or r['opcode'] != 'REQUANTIZE':
            return False
        rf = r.get('fields', {}).get('complex', {})
        length = int(rf.get('length', 0))
        if not (0 < length <= 256 and int(rf.get('rows', 1)) == 1):
            return False
        rc = r['fields']['common']
        param = _dense(rc.get('quant_params'), 16, tensors)
        if param is None or not any(param[0] == p[0] and p[1] <= param[1]
                                    and param[2] <= p[2] for p in parameter_ranges):
            return False
        source = _dense(rc.get('src0'), length, tensors)
        producer = producers.get(source)
        rd = _dense(rc.get('dst'), length, tensors)
        if (producer is None or rd is None
                or _overlap(source, rd)
                or any(_overlap(rd, b) for b in destinations)):
            return False
        if (not set(r.get('depends_on', ())) <= (obsolete | {param_prod})
                or r.get('flags')
                or not index[param_prod] < index[producer] < index[rname]):
            return False
        if not effect(rname)[2]:
            return False
        destinations.append(rd)
        pairs.append((producer, rname))

    if len({p[0] for p in pairs}) != len(pairs):
        return False
    if [index[p[0]] for p in pairs] != sorted(index[p[0]] for p in pairs):
        return False
    params = [_dense(by_name[n]['fields']['common']['quant_params'], 16, tensors)
              for n in requant_names]
    for other in operations[index[param_prod] + 1:max(index[n] for n in requant_names)]:
        name = str(other['name'])
        if name in moved or name == param_prod:
            continue
        _, w, known = effect(name)
        if not known or any(_overlap(a, b) for a in params for b in w):
            return False
    for producer, rname in pairs:
        reads, writes, _ = effect(rname)
        for other in operations[index[producer] + 1:index[rname]]:
            name = str(other['name'])
            if name in moved:
                continue
            if other.get('flags', {}).get('ordered') or other['engine'] not in ('matrix', 'dma', 'complex'):
                return False
            if (other['engine'] == 'complex' and other.get('fields', {}).get('complex',
                    {}).get('slice_role', 'single') != 'single'):
                return False
            r, w, known = effect(name)
            if (not known or any(_overlap(a, b) for a in reads for b in w)
                    or any(_overlap(a, b) for a in writes for b in (*r, *w))):
                return False

    insertions = {}
    for i, (producer, rname) in enumerate(pairs):
        by_name[rname]['depends_on'] = [producer, param_prod if i == 0 else pairs[i - 1][1]]
        insertions[producer] = [by_name[rname]]
    result = []
    for op in operations:
        name = str(op['name'])
        if name not in moved:
            result.append(op)
            result.extend(insertions.get(name, ()))
    operations[:] = result
    return True
