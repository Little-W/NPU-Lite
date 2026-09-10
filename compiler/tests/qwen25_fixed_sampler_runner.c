#include "qwen25_fixed_sampler.h"

#include <stdint.h>
#include <stdio.h>

int main(void)
{
    qwen25_fixed_sampler_t left;
    qwen25_fixed_sampler_t right;
    qwen25_sample_candidate_t candidates[3] = {
        {0, 11u}, {-2048, 22u}, {-8192, 33u}
    };
    uint32_t token_left;
    uint32_t token_right;
    uint32_t iteration;
    qwen25_fixed_sampler_init(&left, 42u);
    qwen25_fixed_sampler_init(&right, 42u);
    for (iteration = 0u; iteration < 32u; ++iteration) {
        if (qwen25_fixed_sampler_select(&left, candidates, 3u, &token_left) != 0u ||
            qwen25_fixed_sampler_select(&right, candidates, 3u, &token_right) != 0u ||
            token_left != token_right ||
            (token_left != 11u && token_left != 22u)) {
            return 1;
        }
    }
    candidates[1].score_q12 = 1;
    if (qwen25_fixed_sampler_select(&left, candidates, 3u, &token_left) == 0u) {
        return 2;
    }
    printf("QWEN25_FIXED_SAMPLER_PASS state=%u\n", left.random_state);
    return 0;
}
