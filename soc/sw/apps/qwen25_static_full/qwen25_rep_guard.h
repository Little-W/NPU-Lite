/* Lightweight recent-window repetition guard for bare-metal SoC greedy decode.
 *
 * Operates solely on the current turn's recent generated token stream (never
 * prompt or early-turn user facts) and exempts special/control tokens.
 * Disabled by default when window == 0 to preserve exact greedy regression
 * compatibility.
 */
#ifndef QWEN25_REP_GUARD_H
#define QWEN25_REP_GUARD_H

#include <stdint.h>

#define QWEN25_REP_GUARD_MAX_WINDOW UINT32_C(64)
#define QWEN25_REP_GUARD_DEFAULT_MAX_REPEAT UINT32_C(3)
#define QWEN25_REP_GUARD_MIN_SINGLE_REPEAT UINT32_C(4)

typedef struct {
    uint32_t window;
    uint32_t max_repeat;
    uint32_t count;
    uint32_t tokens[QWEN25_REP_GUARD_MAX_WINDOW];
} qwen25_rep_guard_t;

static inline uint32_t qwen25_rep_guard_is_special(uint32_t token)
{
    /* Qwen2.5 / Qwen3 special control tokens:
     * <|endoftext|>=151643, <|im_start|>=151644, <|im_end|>=151645,
     * <think>=151667, </think>=151668. */
    return (token == UINT32_C(151643) || token == UINT32_C(151644) ||
            token == UINT32_C(151645) || token == UINT32_C(151667) ||
            token == UINT32_C(151668)) ? 1u : 0u;
}

static inline void qwen25_rep_guard_init(qwen25_rep_guard_t *guard,
                                         uint32_t window,
                                         uint32_t max_repeat)
{
    if (window > QWEN25_REP_GUARD_MAX_WINDOW) {
        window = QWEN25_REP_GUARD_MAX_WINDOW;
    }
    guard->window = window;
    guard->max_repeat = (max_repeat >= 2u) ? max_repeat
                                           : QWEN25_REP_GUARD_DEFAULT_MAX_REPEAT;
    guard->count = 0u;
}

static inline void qwen25_rep_guard_reset_turn(qwen25_rep_guard_t *guard)
{
    guard->count = 0u;
}

/* Observe one newly generated token from the current turn.
 * Returns the detected repeating n-gram period (> 0) if a degenerate loop is
 * detected within the recent window, or 0 if generation should continue.
 */
static inline uint32_t qwen25_rep_guard_observe(qwen25_rep_guard_t *guard,
                                                uint32_t token)
{
    uint32_t i;
    uint32_t period;
    uint32_t max_period;

    if (guard->window == 0u || qwen25_rep_guard_is_special(token)) {
        return 0u;
    }
    if (guard->count < guard->window) {
        guard->tokens[guard->count++] = token;
    } else {
        for (i = 1u; i < guard->window; ++i) {
            guard->tokens[i - 1u] = guard->tokens[i];
        }
        guard->tokens[guard->window - 1u] = token;
    }

    max_period = guard->count / guard->max_repeat;
    for (period = 1u; period <= max_period; ++period) {
        uint32_t required_repeats = guard->max_repeat;
        uint32_t span;
        uint32_t base;
        uint32_t matched = 1u;
        uint32_t r;
        uint32_t offset;

        if (period == 1u && required_repeats < QWEN25_REP_GUARD_MIN_SINGLE_REPEAT) {
            required_repeats = QWEN25_REP_GUARD_MIN_SINGLE_REPEAT;
        }
        span = period * required_repeats;
        if (span > guard->count) {
            continue;
        }
        base = guard->count - span;
        for (r = 1u; r < required_repeats && matched; ++r) {
            for (offset = 0u; offset < period; ++offset) {
                if (guard->tokens[base + offset] !=
                    guard->tokens[base + r * period + offset]) {
                    matched = 0u;
                    break;
                }
            }
        }
        if (matched) {
            return period;
        }
    }
    return 0u;
}

#endif /* QWEN25_REP_GUARD_H */
