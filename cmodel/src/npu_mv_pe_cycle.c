#include "npu_mv_pe_cycle.h"

#include <string.h>

void npu_mv_pe_cycle_reset(npu_mv_pe_cycle_t *model)
{
    if (model == (npu_mv_pe_cycle_t *)0) {
        return;
    }
    (void)memset(model, 0, sizeof(*model));
}

void npu_mv_pe_cycle_eval(
    const npu_mv_pe_cycle_t *model,
    const npu_mv_pe_cycle_inputs_t *inputs,
    npu_mv_pe_cycle_outputs_t *outputs)
{
    if (model == (const npu_mv_pe_cycle_t *)0 ||
        inputs == (const npu_mv_pe_cycle_inputs_t *)0 ||
        outputs == (npu_mv_pe_cycle_outputs_t *)0) {
        return;
    }
    (void)memset(outputs, 0, sizeof(*outputs));
    if (inputs->reset_n == 0u) {
        outputs->idle = 1u;
        return;
    }

    outputs->conflict =
        (uint8_t)(inputs->matrix_request != 0u &&
                  inputs->vector_request != 0u);
    outputs->idle =
        (uint8_t)(inputs->matrix_request == 0u &&
                  inputs->vector_request == 0u);

    if (outputs->conflict != 0u) {
        outputs->vector_grant = model->prefer_vector;
        outputs->matrix_grant =
            (uint8_t)(model->prefer_vector == 0u);
    } else {
        outputs->matrix_grant =
            (uint8_t)(inputs->matrix_request != 0u);
        outputs->vector_grant =
            (uint8_t)(inputs->vector_request != 0u);
    }
    outputs->matrix_wait =
        (uint8_t)(inputs->matrix_request != 0u &&
                  outputs->matrix_grant == 0u);
    outputs->vector_wait =
        (uint8_t)(inputs->vector_request != 0u &&
                  outputs->vector_grant == 0u);
}

void npu_mv_pe_cycle_step(
    npu_mv_pe_cycle_t *model,
    const npu_mv_pe_cycle_inputs_t *inputs,
    npu_mv_pe_cycle_outputs_t *outputs)
{
    npu_mv_pe_cycle_outputs_t resolved;

    if (model == (npu_mv_pe_cycle_t *)0 ||
        inputs == (const npu_mv_pe_cycle_inputs_t *)0) {
        return;
    }
    npu_mv_pe_cycle_eval(model, inputs, &resolved);
    if (outputs != (npu_mv_pe_cycle_outputs_t *)0) {
        *outputs = resolved;
    }
    if (inputs->reset_n == 0u) {
        npu_mv_pe_cycle_reset(model);
        return;
    }

    model->perf.matrix_grant_count +=
        resolved.matrix_grant;
    model->perf.vector_grant_count +=
        resolved.vector_grant;
    model->perf.matrix_wait_count +=
        resolved.matrix_wait;
    model->perf.vector_wait_count +=
        resolved.vector_wait;
    model->perf.conflict_count += resolved.conflict;
    model->perf.idle_count += resolved.idle;

    if (resolved.matrix_grant != 0u) {
        model->prefer_vector = 1u;
    } else if (resolved.vector_grant != 0u) {
        model->prefer_vector = 0u;
    }
}
