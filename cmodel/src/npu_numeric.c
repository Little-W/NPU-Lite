#include "npu_numeric.h"

#include <limits.h>

void npu_numeric_clear(npu_numeric_state_t *state, uint8_t mask)
{
    uint32_t category;
    for (category = 0u; category < 3u; category++) {
        if ((mask & (1u << category)) != 0u) {
            state->status &= (uint8_t)~(1u << category);
            state->count[category] = 0u;
            state->first_command[category] = 0u;
            state->last_command[category] = 0u;
            state->pending_count[category] = 0u;
            state->pending_first_command[category] = 0u;
        }
    }
}

void npu_numeric_record(npu_numeric_state_t *state,
                        const npu_numeric_event_t *event)
{
    uint32_t increment[3];
    uint32_t category;
    uint16_t identity = (uint16_t)(((uint16_t)(event->engine & 15u) << 12u) |
                                  (event->command_id & 4095u));
    increment[0] = event->saturations;
    increment[1] = event->overflow;
    increment[2] = event->invalid_scale;
    for (category = 0u; category < 3u; category++) {
        if (increment[category] != 0u) {
            if (state->pending_count[category] == 0u)
                state->pending_first_command[category] = identity;
            state->pending_count[category] += increment[category];
            state->emitted[category] += increment[category];
            if ((state->status & (1u << category)) == 0u)
                state->first_command[category] = identity;
            state->last_command[category] = identity;
            state->status |= (uint8_t)(1u << category);
            state->count[category] = UINT32_MAX - state->count[category] <
                    increment[category]
                ? UINT32_MAX : state->count[category] + increment[category];
        }
    }
}
