#include "npu_mv_pe_cycle.h"
#include "test_util.h"

#include <string.h>

static void mv_pe_test_step(
    npu_mv_pe_cycle_t *model,
    uint8_t matrix_request,
    uint8_t vector_request,
    npu_mv_pe_cycle_outputs_t *outputs)
{
    npu_mv_pe_cycle_inputs_t inputs;

    (void)memset(&inputs, 0, sizeof(inputs));
    inputs.reset_n = 1u;
    inputs.matrix_request = matrix_request;
    inputs.vector_request = vector_request;
    npu_mv_pe_cycle_step(model, &inputs, outputs);
}

int test_mv_pe_cycle(void)
{
    npu_mv_pe_cycle_t model;
    npu_mv_pe_cycle_inputs_t inputs;
    npu_mv_pe_cycle_outputs_t outputs;
    uint32_t cycle;

    (void)memset(&model, 0x5a, sizeof(model));
    (void)memset(&inputs, 0, sizeof(inputs));
    inputs.reset_n = 0u;
    npu_mv_pe_cycle_step(&model, &inputs, &outputs);
    TEST_CHECK(outputs.matrix_grant == 0u);
    TEST_CHECK(outputs.vector_grant == 0u);
    TEST_CHECK(model.perf.matrix_grant_count == 0u);

    mv_pe_test_step(&model, 1u, 1u, &outputs);
    TEST_CHECK(outputs.matrix_grant != 0u);
    TEST_CHECK(outputs.vector_grant != 0u);
    TEST_CHECK(outputs.matrix_wait == 0u);
    TEST_CHECK(outputs.vector_wait == 0u);
    mv_pe_test_step(&model, 1u, 1u, &outputs);
    TEST_CHECK(outputs.matrix_grant != 0u);
    TEST_CHECK(outputs.vector_grant != 0u);
    mv_pe_test_step(&model, 1u, 0u, &outputs);
    TEST_CHECK(outputs.matrix_grant != 0u);
    mv_pe_test_step(&model, 1u, 1u, &outputs);
    TEST_CHECK(outputs.matrix_grant != 0u);
    TEST_CHECK(outputs.vector_grant != 0u);
    mv_pe_test_step(&model, 0u, 1u, &outputs);
    TEST_CHECK(outputs.vector_grant != 0u);
    mv_pe_test_step(&model, 0u, 0u, &outputs);
    TEST_CHECK(outputs.idle != 0u);

    TEST_CHECK(model.perf.matrix_grant_count == 4u);
    TEST_CHECK(model.perf.vector_grant_count == 4u);
    TEST_CHECK(model.perf.matrix_wait_count == 0u);
    TEST_CHECK(model.perf.vector_wait_count == 0u);
    TEST_CHECK(model.perf.conflict_count == 0u);
    TEST_CHECK(model.perf.idle_count == 1u);

    /*
     * Two resident Matrix contexts still form one Matrix request.  Scalar
     * Matrix and Vector multiplication have separate resources, so both
     * requests can be granted in the same cycle.
     */
    npu_mv_pe_cycle_reset(&model);
    for (cycle = 0u; cycle < 8u; cycle++) {
        uint8_t matrix_context0_request = 1u;
        uint8_t matrix_context1_request =
            (uint8_t)((cycle & 1u) == 0u);
        uint8_t matrix_request =
            (uint8_t)(matrix_context0_request != 0u ||
                      matrix_context1_request != 0u);

        mv_pe_test_step(
            &model, matrix_request, 1u, &outputs);
        TEST_CHECK(outputs.matrix_grant != 0u);
        TEST_CHECK(outputs.vector_grant != 0u);
    }
    TEST_CHECK(model.perf.matrix_grant_count == 8u);
    TEST_CHECK(model.perf.vector_grant_count == 8u);
    TEST_CHECK(model.perf.matrix_wait_count == 0u);
    TEST_CHECK(model.perf.vector_wait_count == 0u);
    TEST_CHECK(model.perf.conflict_count == 0u);
    return 0;
}
