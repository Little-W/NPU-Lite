#include "tvm_static_model_static_aot.h"

#include <stddef.h>
#include <stdint.h>

enum {
    NPU_STATIC_AOT_OK = 0,
    NPU_STATIC_AOT_INVALID_ARGUMENT = -1,
    NPU_STATIC_AOT_INVALID_TENSOR = -2,
    NPU_STATIC_AOT_WORKSPACE_TOO_SMALL = -3,
    NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR = -4,
    NPU_STATIC_AOT_NPU_FAILURE = -5,
    NPU_STATIC_AOT_MEMORY_FAILURE = -6
};

extern int32_t tvm_soc_int4_matmul_6b8e054a1d77_generated_entry(
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t arena_bytes,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count);



int32_t tvm_static_model_run_generated(
    const npu_generated_model_platform_t *platform,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes)
{
    uint8_t *workspace_bytes_base = (uint8_t *)workspace;

    if (platform == NULL || platform->driver == NULL ||
        platform->copy_memory == NULL ||
        inputs == NULL || outputs == NULL ||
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
    if (workspace == NULL || workspace_bytes < 3072u) {
        return NPU_STATIC_AOT_WORKSPACE_TOO_SMALL;
    }
    if (((uintptr_t)workspace % 256u) != 0u ||
        (platform->workspace_physical_address %
         256u) != 0u) {
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }
    if (platform->workspace_physical_address > NPU_DRV_PHYS_ADDR_MASK ||
        3071u >
            NPU_DRV_PHYS_ADDR_MASK -
                platform->workspace_physical_address) {
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }
    const void *step_0_inputs[1u] = {inputs[0u].data};
    void *step_0_outputs[1u] = {outputs[0u].data};
    if (tvm_soc_int4_matmul_6b8e054a1d77_generated_entry(
            platform,
            workspace_bytes_base + 0u,
            platform->workspace_physical_address + 0u,
            3072u,
            step_0_inputs, 1u,
            step_0_outputs, 1u) != NPU_DRV_OK) {
        return NPU_STATIC_AOT_NPU_FAILURE;
    }
    return NPU_STATIC_AOT_OK;
}
