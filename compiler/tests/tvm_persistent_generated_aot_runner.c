#include "npu_generated_model.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef TEST_GENERATED_INIT_SYMBOL
#error "TEST_GENERATED_INIT_SYMBOL is required"
#endif
#ifndef TEST_GENERATED_RUN_TOKEN_SYMBOL
#error "TEST_GENERATED_RUN_TOKEN_SYMBOL is required"
#endif
#ifndef TEST_GENERATED_DEINIT_SYMBOL
#error "TEST_GENERATED_DEINIT_SYMBOL is required"
#endif

int tvm_npu_test_platform_init(void);
void tvm_npu_test_platform_shutdown(void);
int tvm_npu_test_generated_platform(
    npu_generated_model_platform_t *platform,
    void **workspace,
    size_t *workspace_bytes);
uint64_t tvm_npu_test_submitted_bursts(void);
uint64_t tvm_npu_test_copy_operations(void);
uint64_t tvm_npu_test_copy_bytes(void);
uint64_t tvm_npu_test_fill_operations(void);
uint64_t tvm_npu_test_fill_bytes(void);

extern int32_t TEST_GENERATED_INIT_SYMBOL(
    npu_generated_model_session_t *session,
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t arena_bytes);
extern int32_t TEST_GENERATED_RUN_TOKEN_SYMBOL(
    npu_generated_model_session_t *session,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count);
extern int32_t TEST_GENERATED_DEINIT_SYMBOL(
    npu_generated_model_session_t *session);

static const int8_t test_input[6] = {
    7, -3, 2,
    -5, 4, 9,
};

static const int32_t expected_output[8] = {
    38, -18, 12, 2,
    28, 43, -38, 44,
};

static int32_t test_output[8];

static int check_output(void)
{
    uint32_t index;

    for (index = 0u; index < 8u; index++) {
        if (test_output[index] != expected_output[index]) {
            (void)fprintf(
                stderr, "output[%u]=%d expected %d\n",
                index, test_output[index], expected_output[index]);
            return -1;
        }
    }
    return 0;
}

int main(void)
{
    npu_generated_model_platform_t platform;
    npu_generated_model_session_t session = {0};
    const void *inputs[1] = {test_input};
    void *outputs[1] = {test_output};
    void *workspace = (void *)0;
    size_t workspace_bytes = 0u;
    uint64_t init_copy_bytes;
    uint64_t init_copy_operations;
    uint64_t init_fill_bytes;
    uint64_t init_fill_operations;
    uint64_t init_submitted_bursts;
    uint32_t iteration;
    int32_t status;

    if (tvm_npu_test_platform_init() != 0 ||
        tvm_npu_test_generated_platform(
            &platform, &workspace, &workspace_bytes) != 0) {
        (void)fprintf(stderr, "platform initialization failed\n");
        return 1;
    }
    status = TEST_GENERATED_INIT_SYMBOL(
        &session, &platform, (uint8_t *)workspace,
        platform.workspace_physical_address, workspace_bytes);
    if (status != NPU_DRV_OK || session.initialized == 0u) {
        (void)fprintf(stderr, "persistent init returned %d\n", status);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    init_copy_bytes = tvm_npu_test_copy_bytes();
    init_copy_operations = tvm_npu_test_copy_operations();
    init_fill_bytes = tvm_npu_test_fill_bytes();
    init_fill_operations = tvm_npu_test_fill_operations();
    init_submitted_bursts = tvm_npu_test_submitted_bursts();
    if (init_copy_bytes == 0u || init_fill_bytes != 0u ||
        init_fill_operations != 0u || init_submitted_bursts == 0u) {
        (void)fprintf(stderr, "static images were not initialized once\n");
        (void)TEST_GENERATED_DEINIT_SYMBOL(&session);
        tvm_npu_test_platform_shutdown();
        return 1;
    }

    for (iteration = 0u; iteration < 2u; iteration++) {
        (void)memset(test_output, 0xa5, sizeof(test_output));
        status = TEST_GENERATED_RUN_TOKEN_SYMBOL(
            &session, inputs, 1u, outputs, 1u);
        if (status != NPU_DRV_OK || check_output() != 0) {
            (void)fprintf(
                stderr, "persistent token %u returned %d\n",
                iteration, status);
            if (session.initialized != 0u) {
                (void)TEST_GENERATED_DEINIT_SYMBOL(&session);
            }
            tvm_npu_test_platform_shutdown();
            return 1;
        }
    }
    if (tvm_npu_test_fill_operations() != init_fill_operations ||
        tvm_npu_test_fill_bytes() != init_fill_bytes ||
        tvm_npu_test_copy_bytes() !=
            init_copy_bytes + 2u * (sizeof(test_input) + sizeof(test_output)) ||
        tvm_npu_test_copy_operations() != init_copy_operations + 4u) {
        (void)fprintf(
            stderr, "weights, program, or arena were copied per token\n");
        (void)TEST_GENERATED_DEINIT_SYMBOL(&session);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    status = TEST_GENERATED_DEINIT_SYMBOL(&session);
    if (status != NPU_DRV_OK || session.initialized != 0u) {
        (void)fprintf(stderr, "persistent deinit returned %d\n", status);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    tvm_npu_test_platform_shutdown();
    (void)printf("2/2 persistent generated NPU tokens correct\n");
    return 0;
}
