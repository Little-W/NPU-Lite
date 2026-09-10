#ifndef QWEN25_FIXED_SAMPLER_H
#define QWEN25_FIXED_SAMPLER_H

#include <stdint.h>

#define QWEN25_SAMPLE_TOP_K UINT32_C(20)

typedef struct {
    int32_t score_q12;
    uint32_t token_id;
} qwen25_sample_candidate_t;

typedef struct {
    uint32_t random_state;
} qwen25_fixed_sampler_t;

void qwen25_fixed_sampler_init(qwen25_fixed_sampler_t *sampler, uint32_t seed);

/* Candidates are sorted by descending score after repetition penalty.  The
 * NPU creates this bounded table; RV64 never scans the vocabulary logits. */
uint32_t qwen25_fixed_sampler_select(
    qwen25_fixed_sampler_t *sampler,
    const qwen25_sample_candidate_t *candidates,
    uint32_t count,
    uint32_t *token_id);

#endif
