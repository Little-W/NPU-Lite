#ifndef NPU_MV_PE_CYCLE_H
#define NPU_MV_PE_CYCLE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t reset_n;
    uint8_t matrix_request;
    uint8_t vector_request;
} npu_mv_pe_cycle_inputs_t;

typedef struct {
    uint8_t matrix_grant;
    uint8_t vector_grant;
    uint8_t matrix_wait;
    uint8_t vector_wait;
    uint8_t conflict;
    uint8_t idle;
} npu_mv_pe_cycle_outputs_t;

typedef struct {
    uint64_t matrix_grant_count;
    uint64_t vector_grant_count;
    uint64_t matrix_wait_count;
    uint64_t vector_wait_count;
    uint64_t conflict_count;
    uint64_t idle_count;
} npu_mv_pe_cycle_perf_t;

/*
 * Cycle model for the MAC PE shared by Matrix and Vector. Requests are
 * independent of grants. When both clients request the PE, the client that
 * did not win the previous accepted request has priority.
 */
typedef struct {
    uint8_t prefer_vector;
    npu_mv_pe_cycle_perf_t perf;
} npu_mv_pe_cycle_t;

void npu_mv_pe_cycle_reset(npu_mv_pe_cycle_t *model);

void npu_mv_pe_cycle_eval(
    const npu_mv_pe_cycle_t *model,
    const npu_mv_pe_cycle_inputs_t *inputs,
    npu_mv_pe_cycle_outputs_t *outputs);

void npu_mv_pe_cycle_step(
    npu_mv_pe_cycle_t *model,
    const npu_mv_pe_cycle_inputs_t *inputs,
    npu_mv_pe_cycle_outputs_t *outputs);

#ifdef __cplusplus
}
#endif

#endif
