"""Bounded-window scheduling model and conservative independent-task reordering.

This model is not a cycle simulator. Durations must include engine service,
not just arithmetic. Memory conflicts and stateful/ordered barriers stay intact.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from bisect import bisect_right
import heapq
from typing import Sequence


@dataclass(frozen=True)
class ScheduleTask:
    name: str
    engine: str
    cycles: int
    dependencies: tuple[str, ...] = ()
    reads: tuple[tuple[str, int, int], ...] = ()
    writes: tuple[tuple[str, int, int], ...] = ()
    barrier: bool = False


class _Frontier:
    """Disjoint address intervals containing the last access on one engine."""
    def __init__(self):
        self.spaces = {}

    def query(self, region):
        space, lo, hi = region
        segments = self.spaces.get(space, [])
        first = max(0, bisect_right(segments, (lo, float('inf'), float('inf')))-1)
        latest = None
        for a, b, task in segments[first:]:
            if a >= hi:
                break
            if b > lo:
                latest = task if latest is None else max(latest, task)
        # The frontier belongs to one serial engine: its newest overlapping
        # access transitively orders all older accesses, including split ranges.
        return set() if latest is None else {latest}

    def update(self, region, task):
        space, lo, hi = region
        if hi <= lo:
            return
        segments = self.spaces.setdefault(space, [])
        first = max(0, bisect_right(segments, (lo, float('inf'), float('inf')))-1)
        while first < len(segments) and segments[first][1] <= lo:
            first += 1
        end = first
        insert = []
        while end < len(segments) and segments[end][0] < hi:
            a, b, old = segments[end]
            if a < lo:
                insert.append((a, lo, old))
            if b > hi:
                insert.append((hi, b, old))
            end += 1
        insert.append((lo, hi, task))
        segments[first:end] = sorted(insert)


def dependency_graph(tasks: Sequence[ScheduleTask]) -> list[set[int]]:
    """Preserve explicit events, engine order, RAW/WAR/WAW and global cuts.

    Control/ordered tasks split epochs. Reordering never removes a wait,
    changes a signal event, or changes the number of records in a loop body.
    """
    names = {t.name: i for i, t in enumerate(tasks)}
    if len(names) != len(tasks):
        raise ValueError('duplicate task names')
    deps = [set() for _ in tasks]
    previous_cut = None
    engine_tail = {}
    read_frontiers, write_frontiers = {}, {}
    for i, task in enumerate(tasks):
        if task.cycles < 1:
            raise ValueError('task cycles must be positive')
        for name in task.dependencies:
            if name not in names or names[name] >= i:
                raise ValueError(f'{task.name}: missing or future dependency {name}')
            deps[i].add(names[name])
        if previous_cut is not None:
            deps[i].add(previous_cut)
        if task.engine in engine_tail:
            deps[i].add(engine_tail[task.engine])
        engine_tail[task.engine] = i
        if task.barrier:
            deps[i].update(j for j in engine_tail.values() if j != i)
            previous_cut = i
            read_frontiers.clear()
            write_frontiers.clear()
        else:
            for engine in write_frontiers.keys() | read_frontiers.keys():
                if engine == task.engine:
                    continue  # Same-engine predecessor already orders all accesses.
                writers = write_frontiers.get(engine, _Frontier())
                readers = read_frontiers.get(engine, _Frontier())
                for region in task.reads:
                    deps[i].update(writers.query(region))
                for region in task.writes:
                    deps[i].update(writers.query(region))
                    deps[i].update(readers.query(region))
            for regions, frontiers in ((task.reads, read_frontiers), (task.writes, write_frontiers)):
                frontier = frontiers.setdefault(task.engine, _Frontier())
                for region in regions:
                    frontier.update(region, i)
    return deps


def _interval_intersection(a_list: Sequence[tuple[int, int]],
                           b_list: Sequence[tuple[int, int]]) -> int:
    """Linear merge measuring intersection of two sorted disjoint interval lists."""
    i = j = overlap = 0
    while i < len(a_list) and j < len(b_list):
        a, b = a_list[i], b_list[j]
        overlap += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] <= b[1]:
            i += 1
        else:
            j += 1
    return overlap


def _interval_union(intervals: Sequence[tuple[int, int]]) -> int:
    """Measure total covered cycles across a collection of intervals."""
    if not intervals:
        return 0
    ordered = sorted(intervals)
    cur_start, cur_end = ordered[0]
    covered = 0
    for start, end in ordered[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            covered += cur_end - cur_start
            cur_start, cur_end = start, end
    return covered + (cur_end - cur_start)


def simulate_window(tasks: Sequence[ScheduleTask], *, window: int = 8,
                    issue_cycles: int = 4, dispatch_cycles: int = 1,
                    _graph=None) -> dict:
    """Finite admission, single engine per type, oldest-ready dispatch.

    Completed tasks retire in program order (conservative slot lifetime).
    Service times may already include memory stalls; bank arbitration is not
    re-simulated. No unbounded-lookahead speed is presented as RTL throughput.
    """
    if window < 1 or issue_cycles < 1 or dispatch_cycles < 0:
        raise ValueError('invalid window or frontend timing')
    deps = dependency_graph(tasks) if _graph is None else _graph
    finish = [None] * len(tasks)
    intervals = [None] * len(tasks)
    running = []
    resource_free = {}
    admitted = retired = completed = tick = next_issue = 0
    while completed < len(tasks):
        while running and running[0][0] <= tick:
            end, i = heapq.heappop(running)
            finish[i] = end
            completed += 1
        while retired < admitted and finish[retired] is not None:
            retired += 1
        if admitted < len(tasks) and admitted-retired < window and next_issue <= tick:
            admitted += 1
            next_issue = tick + issue_cycles
        for i in range(retired, admitted):
            task = tasks[i]
            if intervals[i] is not None or resource_free.get(task.engine, 0) > tick:
                continue
            if not all(finish[j] is not None for j in deps[i]):
                continue
            start = tick + dispatch_cycles
            end = start + task.cycles
            intervals[i] = (start, end)
            resource_free[task.engine] = end
            heapq.heappush(running, (end, i))
        events = [running[0][0]] if running else []
        if admitted < len(tasks) and admitted-retired < window:
            events.append(max(tick+1, next_issue))
        if not events:
            if completed == len(tasks):
                break
            raise ValueError('bounded scheduler deadlock')
        tick = min(events)
    by_engine = {}
    for task, interval in zip(tasks, intervals):
        by_engine.setdefault(task.engine, []).append(interval)
    matrix = by_engine.get('matrix', [])
    complex_ = by_engine.get('complex', [])
    dma = by_engine.get('dma', [])
    # Each resource is serial, so a linear merge measures the union intersection.
    overlap = _interval_intersection(matrix, complex_)
    dma_matrix_overlap = _interval_intersection(dma, matrix)
    dma_complex_overlap = _interval_intersection(dma, complex_)
    total = max((x[1] for x in intervals), default=0)
    mc_active = _interval_union(matrix + complex_)
    any_active = _interval_union(dma + matrix + complex_)
    return dict(estimated_cycles=total, matrix_complex_overlap_cycles=overlap,
                dma_matrix_overlap_cycles=dma_matrix_overlap,
                dma_complex_overlap_cycles=dma_complex_overlap,
                matrix_complex_idle_cycles=max(0, total - mc_active),
                all_engines_idle_cycles=max(0, total - any_active),
                engine_service_cycles={k: sum(b-a for a, b in v)
                                       for k, v in by_engine.items()},
                intervals=intervals, is_measurement=False,
                window=window, issue_cycles=issue_cycles,
                dispatch_cycles=dispatch_cycles)


def reorder_independent(tasks: Sequence[ScheduleTask], *, priority='critical', window: int = 8, issue_cycles: int = 4, _graph=None) -> list[int]:
    """List scheduling with a proof graph; move only independent cross-engine tasks."""
    deps = dependency_graph(tasks) if _graph is None else _graph
    successors = [[] for _ in tasks]
    counts = [len(x) for x in deps]
    for i, parents in enumerate(deps):
        for j in parents:
            successors[j].append(i)
    critical = [t.cycles for t in tasks]
    for i in reversed(range(len(tasks))):
        critical[i] += max((critical[j] for j in successors[i]), default=0)
    unlocks_compute = [
        any(tasks[j].engine in ('matrix', 'complex') for j in successors[i])
        for i in range(len(tasks))
    ]
    ready = {i for i, count in enumerate(counts) if count == 0}
    order, ends, free = [], {}, {}
    last_engine = None
    win_fifo: deque[tuple[int, str]] = deque()
    inflight: Counter[str] = Counter()
    issue_tick = 0
    while ready:
        if priority in ('window_aware', 'window_mc'):
            if len(win_fifo) >= window:
                head_end, _ = win_fifo[0]
                if head_end > issue_tick:
                    issue_tick = head_end
            while win_fifo and win_fifo[0][0] <= issue_tick:
                _, done_engine = win_fifo.popleft()
                inflight[done_engine] -= 1
        if priority == 'overlap':
            # Prefer exposing a ready task on a different engine before issuing
            # a long same-engine burst that can starve the 8-entry RTL window.
            horizon = max(free.values(), default=0)
            def rank(i):
                engine = tasks[i].engine
                start = max(free.get(engine, 0),
                            max((ends[j] for j in deps[i]), default=0))
                can_overlap = 0 if (last_engine is not None and engine != last_engine and start <= horizon) else 1
                return can_overlap, start, -critical[i], i
        elif priority == 'interleave_mc':
            # Explicitly alternate Matrix/Complex (and ready DMA prefetches)
            # within the admission window to maximize Matrix-Complex overlap.
            horizon = max(free.get('matrix', 0), free.get('complex', 0))
            def rank(i):
                engine = tasks[i].engine
                start = max(free.get(engine, 0),
                            max((ends[j] for j in deps[i]), default=0))
                if last_engine == 'matrix':
                    eng_pref = 0 if engine == 'complex' else (1 if engine == 'dma' else 2)
                elif last_engine == 'complex':
                    eng_pref = 0 if engine == 'matrix' else (1 if engine == 'dma' else 2)
                else:
                    eng_pref = 0 if engine in ('matrix', 'complex') else 1
                within_horizon = 0 if start <= horizon else 1
                return within_horizon, eng_pref, start, -critical[i], i
        elif priority == 'window_aware':
            # Model the bounded FIFO admission window: prefer earliest-start tasks
            # on engines with no queued work in the active window so long same-engine
            # bursts do not starve idle cross-engine units.
            def rank(i):
                engine = tasks[i].engine
                dep_ready = max((ends[j] for j in deps[i]), default=0)
                start = max(free.get(engine, 0), dep_ready, issue_tick + 1)
                idle_eng = 0 if inflight[engine] == 0 else 1
                return start, idle_eng, -critical[i], i
        elif priority == 'window_mc':
            # Prioritize feeding idle engines inside the bounded window, giving
            # compute-unlocking DMA prefetches and Matrix/Complex tasks priority.
            def rank(i):
                engine = tasks[i].engine
                dep_ready = max((ends[j] for j in deps[i]), default=0)
                start = max(free.get(engine, 0), dep_ready, issue_tick + 1)
                idle_eng = 0 if inflight[engine] == 0 else 1
                eng_prio = (
                    0 if (engine == 'dma' and unlocks_compute[i])
                    else (1 if engine in ('matrix', 'complex') else 2)
                )
                return idle_eng, start, eng_prio, -critical[i], i
        else:
            def rank(i):
                start = max(free.get(tasks[i].engine, 0),
                            max((ends[j] for j in deps[i]), default=0))
                prefer = -critical[i] if priority == 'critical' else (
                    0 if tasks[i].engine == priority else 1)
                return start, prefer, i
        i = min(ready, key=rank)
        ready.remove(i)
        dep_ready = max((ends[j] for j in deps[i]), default=0)
        start = max(free.get(tasks[i].engine, 0), dep_ready)
        if priority in ('window_aware', 'window_mc'):
            start = max(start, issue_tick + 1)
        ends[i] = start + tasks[i].cycles
        free[tasks[i].engine] = ends[i]
        last_engine = tasks[i].engine
        if priority in ('window_aware', 'window_mc'):
            win_fifo.append((ends[i], tasks[i].engine))
            inflight[tasks[i].engine] += 1
            issue_tick += issue_cycles
        order.append(i)
        for j in successors[i]:
            counts[j] -= 1
            if counts[j] == 0:
                ready.add(j)
    if len(order) != len(tasks):
        raise ValueError('cyclic task graph')
    # Stronger than an engine-only ordering: every original conflict/cut/event survives.
    positions = {old: new for new, old in enumerate(order)}
    if any(positions[j] >= positions[i] for i, parents in enumerate(deps) for j in parents):
        raise AssertionError('scheduler changed a dependency')
    return order


def optimize_window(tasks: Sequence[ScheduleTask], *, _graph=None, **kwargs) -> tuple[list[int], dict]:
    """Score candidates with the bounded model; keep the original on ties/regression."""
    graph = dependency_graph(tasks) if _graph is None else _graph
    baseline = simulate_window(tasks, _graph=graph, **kwargs)
    best_order = list(range(len(tasks)))
    best = baseline
    trials = []
    win = int(kwargs.get('window', 8))
    iss = int(kwargs.get('issue_cycles', 4))
    for priority in ('critical', 'matrix', 'complex', 'dma', 'overlap', 'interleave_mc', 'window_aware', 'window_mc'):
        order = reorder_independent(tasks, priority=priority, window=win, issue_cycles=iss, _graph=graph)
        positions = {old: new for new, old in enumerate(order)}
        remapped = [{positions[parent] for parent in graph[i]} for i in order]
        result = simulate_window([tasks[i] for i in order], _graph=remapped, **kwargs)
        trials.append(dict(
            priority=priority,
            estimated_cycles=result['estimated_cycles'],
            matrix_complex_overlap_cycles=result['matrix_complex_overlap_cycles'],
        ))
        if (result['estimated_cycles'] < best['estimated_cycles'] or
                (result['estimated_cycles'] == best['estimated_cycles'] and
                 result['matrix_complex_overlap_cycles'] > best['matrix_complex_overlap_cycles'])):
            best_order, best = order, result
    return best_order, dict(baseline=baseline, optimized=best, trials=trials)
