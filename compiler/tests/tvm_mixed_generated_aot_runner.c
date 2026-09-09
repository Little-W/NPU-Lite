#include "mixed_static_model_static_aot.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int tvm_npu_test_platform_init(void);
void tvm_npu_test_platform_shutdown(void);
int tvm_npu_test_generated_platform(
    npu_generated_model_platform_t *platform,
    void **workspace,
    size_t *workspace_bytes);
int tvm_npu_test_visible_buffers(
    void **input,
    size_t input_bytes,
    void **output,
    size_t output_bytes);
uint64_t tvm_npu_test_submitted_bursts(void);
uint64_t tvm_npu_test_copy_operations(void);
uint64_t tvm_npu_test_copy_bytes(void);
uint64_t tvm_npu_test_fill_operations(void);
uint64_t tvm_npu_test_fill_bytes(void);

static const int8_t test_input[6] = {
    7, -3, 2,
    -5, 4, 9,
};

static const int32_t expected_output[8] = {
    139, -220, 315, -402,
    533, -563, 669, -764,
};

static int32_t *test_output;

int main(void)
{
    npu_generated_model_platform_t platform;
    mixed_static_session_t session = {0};
    npu_static_aot_tensor_t inputs[MIXED_STATIC_INPUT_COUNT];
    npu_static_aot_tensor_t outputs[MIXED_STATIC_OUTPUT_COUNT];
    void *workspace = (void *)0;
    void *visible_input = (void *)0;
    void *visible_output = (void *)0;
    size_t workspace_bytes = 0u;
    uint32_t index;
    uint32_t iteration;
    uint64_t init_copy_bytes;
    uint64_t init_copy_operations;
    uint64_t init_fill_bytes;
    uint64_t init_fill_operations;
    int32_t status;

    if (tvm_npu_test_platform_init() != 0 ||
        tvm_npu_test_generated_platform(
            &platform, &workspace, &workspace_bytes) != 0 ||
        tvm_npu_test_visible_buffers(
            &visible_input, sizeof(test_input),
            &visible_output, sizeof(expected_output)) != 0) {
        (void)fprintf(stderr, "platform initialization failed\n");
        return 1;
    }
    (void)memcpy(visible_input, test_input, sizeof(test_input));
    test_output = (int32_t *)visible_output;
    inputs[0].data = visible_input;
    inputs[0].bytes = sizeof(test_input);
    outputs[0].data = visible_output;
    outputs[0].bytes = sizeof(expected_output);
    platform.wait_mode = NPU_GENERATED_WAIT_INTERRUPT;
    status = mixed_static_run_generated_init(
        &session, &platform, workspace, workspace_bytes);
    if (status != 0) {
        (void)fprintf(stderr, "generated model init returned %d\n", status);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    init_copy_bytes = tvm_npu_test_copy_bytes();
    init_copy_operations = tvm_npu_test_copy_operations();
    init_fill_bytes = tvm_npu_test_fill_bytes();
    init_fill_operations = tvm_npu_test_fill_operations();
    if (init_fill_operations != 0u || init_fill_bytes != 0u) {
        (void)fprintf(stderr, "arena fill did not use generated NPU DMA\n");
        (void)mixed_static_run_generated_deinit(&session);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    for (iteration = 0u; iteration < 2u; iteration++) {
        status = mixed_static_run_generated_run_token(
            &session,
            inputs,
            MIXED_STATIC_INPUT_COUNT,
            outputs,
            MIXED_STATIC_OUTPUT_COUNT);
        if (status != 0) {
            (void)fprintf(
                stderr, "generated token %u returned %d\n",
                iteration, status);
            (void)mixed_static_run_generated_deinit(&session);
            tvm_npu_test_platform_shutdown();
            return 1;
        }
        for (index = 0u; index < 8u; ++index) {
            if (test_output[index] != expected_output[index]) {
                (void)fprintf(
                    stderr,
                    "token %u output[%u]=%d expected %d\n",
                    iteration,
                    index,
                    test_output[index],
                    expected_output[index]);
                (void)mixed_static_run_generated_deinit(&session);
                tvm_npu_test_platform_shutdown();
                return 1;
            }
        }
    }
    if (tvm_npu_test_submitted_bursts() == 0u) {
        (void)fprintf(stderr, "no NPU instruction burst was submitted\n");
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    if (tvm_npu_test_fill_operations() != init_fill_operations ||
        tvm_npu_test_fill_bytes() != init_fill_bytes ||
        tvm_npu_test_copy_operations() != init_copy_operations ||
        tvm_npu_test_copy_bytes() != init_copy_bytes) {
        (void)fprintf(stderr, "device-visible token copy used CPU glue\n");
        (void)mixed_static_run_generated_deinit(&session);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    platform.resolve_physical_address = (npu_generated_resolve_physical_address_fn)0;
    status = mixed_static_run_generated_run_token(
        &session,
        inputs,
        MIXED_STATIC_INPUT_COUNT,
        outputs,
        MIXED_STATIC_OUTPUT_COUNT);
    if (status != 0) {
        (void)fprintf(stderr, "fallback token returned %d\n", status);
        (void)mixed_static_run_generated_deinit(&session);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    for (index = 0u; index < 8u; ++index) {
        if (test_output[index] != expected_output[index]) {
            (void)fprintf(
                stderr,
                "fallback output[%u]=%d expected %d\n",
                index,
                test_output[index],
                expected_output[index]);
            (void)mixed_static_run_generated_deinit(&session);
            tvm_npu_test_platform_shutdown();
            return 1;
        }
    }
    if (tvm_npu_test_copy_operations() != init_copy_operations + 2u ||
        tvm_npu_test_copy_bytes() !=
            init_copy_bytes + sizeof(test_input) + sizeof(expected_output)) {
        (void)fprintf(stderr, "unmapped token did not take CPU fallback\n");
        (void)mixed_static_run_generated_deinit(&session);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    status = mixed_static_run_generated_deinit(&session);
    if (status != 0 || session.initialized != 0u) {
        (void)fprintf(stderr, "generated model deinit returned %d\n", status);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    tvm_npu_test_platform_shutdown();
    (void)printf(
        "2/2 device-DMA and 1/1 fallback generated tokens correct\n");
    return 0;
}
