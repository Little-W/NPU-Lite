#include "qwen3_q_checkpoint_model_static_aot.h"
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

extern int32_t tvm_soc_qwen3_q_group0_tile0_b371cbd9d56b_entry(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs);



static int64_t qwen3_q_checkpoint_shape_input[2u] = {1ll, 32ll};
static int64_t qwen3_q_checkpoint_shape_projected[2u] = {1ll, 16ll};

int32_t qwen3_q_checkpoint_run(
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes)
{
    (void)workspace;
    (void)workspace_bytes;
    if (inputs == NULL || outputs == NULL ||
        input_count != 1u ||
        output_count != 1u) {
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }
    if (inputs[0u].data == NULL || inputs[0u].bytes < 16u) {
        return NPU_STATIC_AOT_INVALID_TENSOR;
    }
    if (outputs[0u].data == NULL || outputs[0u].bytes < 64u) {
        return NPU_STATIC_AOT_INVALID_TENSOR;
    }

    DLTensor step_0_input_0 = {
        inputs[0u].data,
        {kDLCPU, 0},
        2,
        {0u, 4u, 1u},
        qwen3_q_checkpoint_shape_input,
        NULL,
        0u,
    };
    DLTensor step_0_output_0 = {
        outputs[0u].data,
        {kDLCPU, 0},
        2,
        {0u, 32u, 1u},
        qwen3_q_checkpoint_shape_projected,
        NULL,
        0u,
    };
    DLTensor *step_0_inputs[1u] = {&step_0_input_0};
    DLTensor *step_0_outputs[1u] = {&step_0_output_0};
    if (tvm_soc_qwen3_q_group0_tile0_b371cbd9d56b_entry(
            step_0_inputs, 1,
            step_0_outputs, 1) != 0) {
        return NPU_STATIC_AOT_NPU_FAILURE;
    }
    return NPU_STATIC_AOT_OK;
}
