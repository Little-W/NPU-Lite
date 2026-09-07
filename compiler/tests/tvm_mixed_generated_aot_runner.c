#include "mixed_static_model_static_aot.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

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

static const int8_t test_input[6] = {
    7, -3, 2,
    -5, 4, 9,
};

static const int32_t expected_output[8] = {
    139, -220, 315, -402,
    533, -563, 669, -764,
};

static int32_t test_output[8];

int main(void)
{
    npu_generated_model_platform_t platform;
    npu_static_aot_tensor_t inputs[MIXED_STATIC_INPUT_COUNT];
    npu_static_aot_tensor_t outputs[MIXED_STATIC_OUTPUT_COUNT];
    void *workspace = (void *)0;
    size_t workspace_bytes = 0u;
    uint32_t index;
    int32_t status;

    inputs[0].data = (void *)(uintptr_t)(const void *)test_input;
    inputs[0].bytes = sizeof(test_input);
    outputs[0].data = test_output;
    outputs[0].bytes = sizeof(test_output);
    if (tvm_npu_test_platform_init() != 0 ||
        tvm_npu_test_generated_platform(
            &platform, &workspace, &workspace_bytes) != 0) {
        (void)fprintf(stderr, "platform initialization failed\n");
        return 1;
    }
    platform.wait_mode = NPU_GENERATED_WAIT_INTERRUPT;
    status = mixed_static_run_generated(
        &platform,
        inputs,
        MIXED_STATIC_INPUT_COUNT,
        outputs,
        MIXED_STATIC_OUTPUT_COUNT,
        workspace,
        workspace_bytes);
    if (status != 0) {
        (void)fprintf(stderr, "generated model returned %d\n", status);
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    for (index = 0u; index < 8u; ++index) {
        if (test_output[index] != expected_output[index]) {
            (void)fprintf(
                stderr,
                "output[%u]=%d expected %d\n",
                index,
                test_output[index],
                expected_output[index]);
            tvm_npu_test_platform_shutdown();
            return 1;
        }
    }
    if (tvm_npu_test_submitted_bursts() == 0u) {
        (void)fprintf(stderr, "no NPU instruction burst was submitted\n");
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    if (tvm_npu_test_copy_operations() < 3u ||
        tvm_npu_test_copy_bytes() == 0u ||
        tvm_npu_test_fill_operations() == 0u ||
        tvm_npu_test_fill_bytes() == 0u) {
        (void)fprintf(stderr, "generated memory callbacks were not used\n");
        tvm_npu_test_platform_shutdown();
        return 1;
    }
    tvm_npu_test_platform_shutdown();
    (void)printf(
        "8/8 generated CPU and NPU outputs correct\n");
    return 0;
}
