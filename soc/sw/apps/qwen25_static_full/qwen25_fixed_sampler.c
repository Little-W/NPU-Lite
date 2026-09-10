#include "qwen25_fixed_sampler.h"

#include <stddef.h>

#define QWEN25_INV_TEMPERATURE_Q20 UINT32_C(1497966)
#define QWEN25_TOP_P_Q31 UINT32_C(1717986918)
#define QWEN25_ONE_Q31 UINT64_C(2147483648)
#define QWEN25_EXP_LIMIT_Q12 INT32_C(-65536)

static uint32_t random_u32(qwen25_fixed_sampler_t *sampler)
{
    uint32_t value = sampler->random_state;
    if (value == 0u) value = UINT32_C(0x6d2b79f5);
    value ^= value << 13u;
    value ^= value >> 17u;
    value ^= value << 5u;
    sampler->random_state = value;
    return value;
}

/* exp(x), x in [-16, 0], using (1 + x/256)^256.  Input is Q12 and the
 * result is unsigned Q31.  Eight squarings keep the RV64 path integer-only. */
static uint32_t exp_negative_q31(int32_t value_q12)
{
    uint64_t value;
    int64_t base;
    uint32_t iteration;
    if (value_q12 >= 0) return UINT32_C(0x80000000);
    if (value_q12 <= QWEN25_EXP_LIMIT_Q12) return 0u;
    base = (int64_t)QWEN25_ONE_Q31 + (int64_t)value_q12 * INT64_C(2048);
    if (base <= 0) return 0u;
    value = (uint64_t)base;
    for (iteration = 0u; iteration < 8u; ++iteration) {
        value = (value * value + (UINT64_C(1) << 30u)) >> 31u;
    }
    return (uint32_t)value;
}

void qwen25_fixed_sampler_init(qwen25_fixed_sampler_t *sampler, uint32_t seed)
{
    if (sampler != NULL) {
        sampler->random_state = seed == 0u ? UINT32_C(0x6d2b79f5) : seed;
    }
}

uint32_t qwen25_fixed_sampler_select(
    qwen25_fixed_sampler_t *sampler,
    const qwen25_sample_candidate_t *candidates,
    uint32_t count,
    uint32_t *token_id)
{
    uint32_t weights[QWEN25_SAMPLE_TOP_K];
    uint64_t total = 0u;
    uint64_t prefix = 0u;
    uint64_t target;
    uint32_t limit = 0u;
    uint32_t index;
    if (sampler == NULL || candidates == NULL || token_id == NULL ||
        count == 0u || count > QWEN25_SAMPLE_TOP_K) {
        return 1u;
    }
    for (index = 0u; index < count; ++index) {
        int64_t delta;
        int32_t tempered;
        if (index != 0u && candidates[index].score_q12 >
                candidates[index - 1u].score_q12) {
            return 1u;
        }
        delta = (int64_t)candidates[index].score_q12 -
            candidates[0].score_q12;
        delta = (delta * QWEN25_INV_TEMPERATURE_Q20) >> 20u;
        if (delta < INT32_MIN) delta = INT32_MIN;
        tempered = (int32_t)delta;
        /* Q31 to Q24 bounds the sum of 20 candidates below 2^32. */
        weights[index] = exp_negative_q31(tempered) >> 7u;
        if (weights[index] == 0u && index == 0u) weights[index] = 1u;
        total += weights[index];
    }
    if (total == 0u) return 1u;
    for (index = 0u; index < count; ++index) {
        prefix += weights[index];
        limit = index + 1u;
        if (prefix * QWEN25_ONE_Q31 >= total * QWEN25_TOP_P_Q31) break;
    }
    target = ((uint64_t)random_u32(sampler) * prefix) >> 32u;
    prefix = 0u;
    for (index = 0u; index < limit; ++index) {
        prefix += weights[index];
        if (target < prefix) {
            *token_id = candidates[index].token_id;
            return 0u;
        }
    }
    *token_id = candidates[limit - 1u].token_id;
    return 0u;
}
