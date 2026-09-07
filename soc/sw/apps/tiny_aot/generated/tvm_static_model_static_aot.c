#include "tvm_static_model_static_aot.h"
#include <npu_tvm_runtime.h>


#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    NPU_STATIC_AOT_OK = 0,
    NPU_STATIC_AOT_INVALID_ARGUMENT = -1,
    NPU_STATIC_AOT_INVALID_TENSOR = -2,
    NPU_STATIC_AOT_WORKSPACE_TOO_SMALL = -3,
    NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR = -4,
    NPU_STATIC_AOT_NPU_FAILURE = -5
};

extern int32_t tvm_soc_int4_matmul_6b8e054a1d77_entry(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs);



static int64_t tvm_static_model_shape_input[2u] = {16ll, 16ll};
static int64_t tvm_static_model_shape_projected[2u] = {16ll, 16ll};

int32_t tvm_static_model_run(
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes)
{
    uint8_t *workspace_bytes_base = (uint8_t *)workspace;
    (void)workspace_bytes_base;
    if (inputs == NULL || outputs == NULL ||
        input_count != 1u ||
        output_count != 1u) {
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }
    if (inputs[0u].data == NULL || inputs[0u].bytes < 128u) {
        return NPU_STATIC_AOT_INVALID_TENSOR;
    }
    if (outputs[0u].data == NULL || outputs[0u].bytes < 1024u) {
        return NPU_STATIC_AOT_INVALID_TENSOR;
    }
    if (workspace == NULL || workspace_bytes < 3328u) {
        return NPU_STATIC_AOT_WORKSPACE_TOO_SMALL;
    }
    if (((uintptr_t)workspace % 64u) != 0u) {
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }
    DLTensor step_0_input_0 = {
        inputs[0u].data,
        {kDLCPU, 0},
        2,
        {0u, 4u, 1u},
        tvm_static_model_shape_input,
        NULL,
        0u,
    };
    DLTensor step_0_output_0 = {
        outputs[0u].data,
        {kDLCPU, 0},
        2,
        {0u, 32u, 1u},
        tvm_static_model_shape_projected,
        NULL,
        0u,
    };
    DLTensor *step_0_inputs[1u] = {&step_0_input_0};
    DLTensor *step_0_outputs[1u] = {&step_0_output_0};
    if (tvm_soc_int4_matmul_6b8e054a1d77_entry(
            step_0_inputs, 1,
            step_0_outputs, 1) != 0) {
        return NPU_STATIC_AOT_NPU_FAILURE;
    }
    return NPU_STATIC_AOT_OK;
}
