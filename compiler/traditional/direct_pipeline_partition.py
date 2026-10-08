"""Aligned elementwise consumption tiles for the finite NPU task window.

Only complete-K, statically scaled elementwise consumers may use this policy.
Row-wide dynamic quantization, RMSNorm and Softmax need their reduction barrier.
"""
from math import gcd, lcm


def compact_elementwise_tile_elements(source_bits: int, output_bits: int,
                                      task_entries: int) -> int:
    """Keep producer tiles plus a consumer/prefetch near one admission window.

    Each Direct producer completes up to sixteen columns. Every chunk starts
    at a 64-byte-aligned input and output address, including packed INT4.
    When alignment exceeds the window budget, correctness takes precedence.
    This policy is not proof of lower execution time; compare complete runs.
    """
    if source_bits not in (4, 8, 16, 32) or output_bits not in (4, 8, 16, 32):
        raise ValueError("unsupported element width")
    if task_entries < 1:
        raise ValueError("task window must be positive")
    quantum = lcm(16, 512 // gcd(512, source_bits), 512 // gcd(512, output_bits))
    budget = min(256, 16 * max(1, task_entries - 2))
    return max(quantum, (budget // quantum) * quantum)


def direct_weight_prefetch_ranges(
    total_bytes: int, panel_bytes: int, task_entries: int,
) -> tuple[tuple[int, int], ...]:
    """Load whole column panels once, amortizing DMA command startup.

    Four panels match a default INT8 elementwise consumer window. Retain
    a single transfer when that window is below 4 KiB: measured small-panel
    command overhead can exceed the compute time hidden by prefetch.
    Allocation and weight format remain unchanged, including tail padding.
    """
    if total_bytes <= 0 or panel_bytes <= 0 or panel_bytes % 64:
        raise ValueError("positive transport-aligned panel sizes are required")
    panels = compact_elementwise_tile_elements(32, 8, task_entries) // 16
    block_bytes = panels * panel_bytes
    if block_bytes < 4096:
        return ((0, total_bytes),)
    return tuple((start, min(block_bytes, total_bytes - start))
                 for start in range(0, total_bytes, block_bytes))


def matrix_complex_row_tile(k: int, n: int, source_bits: int,
                            output_bits: int) -> int:
    """Prefer a 256-element row block when transport alignment permits.

    K is completed before a row is published. Feature axes of reductions are
    never divided here. Both Matrix endpoints retain their 64-byte alignment.
    A transport quantum larger than 32 keeps the legacy limit: lowering still
    rejects a genuinely unrepresentable address rather than silently pad it.
    """
    if k < 1 or n < 1 or source_bits not in (4, 8, 16, 32) or output_bits not in (4, 8, 16, 32):
        raise ValueError("positive dimensions and supported element widths required")
    quantum = lcm(512 // gcd(512, k * source_bits),
                  512 // gcd(512, n * output_bits))
    if quantum > 32:
        return 32
    budget = max(1, min(32, 256 // n))
    return max(quantum, (budget // quantum) * quantum)
