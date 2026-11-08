#ifndef NPU_EXACT_REQUANT_H
#define NPU_EXACT_REQUANT_H

#include <stdint.h>

/* QFR2: finite IEEE binary32 input/positive scale -> integer RNE + zero point.
 * All data-dependent arithmetic is integer. This mirrors the 17 restoring
 * quotient stages in npu_complex_exact_requant_pipeline, not host FP64. */
static inline int npu_exact_requant_code(uint32_t x, uint32_t s,
                                       int32_t zero_point, int32_t *result)
{
    uint32_t mx, ms, ex, es, q = 0;
    uint64_t remainder, divisor;
    int dx = 0, ds = 0, delta, bit;
    int32_t magnitude;
    ex = (x >> 23) & 255u;
    es = (s >> 23) & 255u;
    if (ex == 255u || es == 255u || (s >> 31) || !(s & 0x7fffffffu))
        return 0;
    mx = (x & 0x7fffffu) | (ex ? 0x800000u : 0u);
    ms = (s & 0x7fffffu) | (es ? 0x800000u : 0u);
    if (!mx) { *result = zero_point; return 1; }
    while (!(mx & 0x800000u)) { mx <<= 1; ++dx; }
    while (!(ms & 0x800000u)) { ms <<= 1; ++ds; }
    delta = (int)(ex ? ex : 1u) - dx - (int)(es ? es : 1u) + ds;
    if (delta < -1) magnitude = 0;
    else if (delta >= 17) magnitude = 1 << 20;
    else {
        remainder = (uint64_t)mx << (delta > 0 ? delta : 0);
        divisor = (uint64_t)ms << (delta == -1 ? 1 : 0);
        for (bit = 16; bit >= 0; --bit) {
            if (remainder >= (divisor << bit)) {
                remainder -= divisor << bit;
                q |= 1u << bit;
            }
        }
        q += (remainder * 2u > divisor) ||
             (remainder * 2u == divisor && (q & 1u));
        magnitude = (int32_t)q;
    }
    *result = (x >> 31 ? -magnitude : magnitude) + zero_point;
    return 1;
}
#endif
