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
