#ifndef NPU_NUMERIC_H
#define NPU_NUMERIC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NPU_NUMERIC_SATURATION 1u
#define NPU_NUMERIC_OVERFLOW 2u
#define NPU_NUMERIC_INVALID_SCALE 4u

typedef struct {
    uint8_t engine;
    uint16_t command_id;
    uint32_t saturations;
    /* Functional work may retire multiple errors in one host step. */
    uint32_t overflow;
    uint32_t invalid_scale;
} npu_numeric_event_t;

typedef struct {
    uint8_t status;
    uint32_t count[3];
    uint16_t first_command[3];
    /* Functional-to-cycle bridge uses the latest producer identity. */
    uint16_t last_command[3];
    /* Unsaturated event totals let the cycle bridge survive CSR W1C/count saturation. */
    uint64_t emitted[3];
    uint64_t pending_count[3];
    uint16_t pending_first_command[3];
} npu_numeric_state_t;

void npu_numeric_clear(npu_numeric_state_t *state, uint8_t mask);
void npu_numeric_record(npu_numeric_state_t *state,
                        const npu_numeric_event_t *event);

#ifdef __cplusplus
}
#endif
#endif
