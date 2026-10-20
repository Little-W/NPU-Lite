#include "tvm_static_model_static_aot.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    NPU_STATIC_AOT_OK = 0,
    NPU_STATIC_AOT_INVALID_ARGUMENT = -1,
    NPU_STATIC_AOT_INVALID_TENSOR = -2,
    NPU_STATIC_AOT_WORKSPACE_TOO_SMALL = -3,
    NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR = -4,
    NPU_STATIC_AOT_NPU_FAILURE = -5,
    NPU_STATIC_AOT_MEMORY_FAILURE = -6
};

extern int32_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_init(
    npu_generated_model_session_t *session,
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t arena_bytes);
extern int32_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_run_token(
    npu_generated_model_session_t *session,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count);
extern int32_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_deinit(
    npu_generated_model_session_t *session);



int32_t tvm_static_model_run_generated_init(
    tvm_static_model_session_t *session,
    const npu_generated_model_platform_t *platform,
    void *workspace,
    size_t workspace_bytes)
{
    int result;

    if (session == NULL || session->workspace != NULL ||
        session->workspace_bytes != 0u || session->initialized != 0u ||
        session->reserved[0] != 0u || session->reserved[1] != 0u ||
        session->reserved[2] != 0u || session->reserved[3] != 0u ||
        session->reserved[4] != 0u || session->reserved[5] != 0u ||
        session->reserved[6] != 0u || platform == NULL ||
        platform->driver == NULL || platform->copy_memory == NULL) {
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }
    if (workspace == NULL || workspace_bytes < 3328u) {
        return NPU_STATIC_AOT_WORKSPACE_TOO_SMALL;
    }
    if (((uintptr_t)workspace % 256u) != 0u ||
        (platform->workspace_physical_address %
         256u) != 0u) {
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }
    if (platform->workspace_physical_address > NPU_DRV_PHYS_ADDR_MASK ||
        3327u >
            NPU_DRV_PHYS_ADDR_MASK -
                platform->workspace_physical_address) {
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_init(
        &session->npu, platform,
        (uint8_t *)workspace + 0u,
        platform->workspace_physical_address +
            0u,
        3328u);
    if (result != NPU_DRV_OK) {
        return NPU_STATIC_AOT_NPU_FAILURE;
    }
    session->workspace = workspace;
    session->workspace_bytes = workspace_bytes;
    session->initialized = 1u;
    return NPU_STATIC_AOT_OK;
}

int32_t tvm_static_model_run_generated_run_token(
    tvm_static_model_session_t *session,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count)
{
    const npu_generated_model_platform_t *platform;
    uint8_t *workspace_bytes_base;

    if (session == NULL || session->initialized == 0u ||
        session->workspace == NULL || session->npu.initialized == 0u ||
        session->npu.platform == NULL || inputs == NULL || outputs == NULL ||
        input_count != 1u ||
        output_count != 1u) {
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }
    platform = session->npu.platform;
    workspace_bytes_base = (uint8_t *)session->workspace;
    (void)platform;
    (void)workspace_bytes_base;
    if (inputs[0u].data == NULL || inputs[0u].bytes < 256u) {
        return NPU_STATIC_AOT_INVALID_TENSOR;
    }
    if (outputs[0u].data == NULL || outputs[0u].bytes < 1024u) {
        return NPU_STATIC_AOT_INVALID_TENSOR;
    }
    const void *step_0_inputs[1u] = {inputs[0u].data};
    void *step_0_outputs[1u] = {outputs[0u].data};
    if (tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_run_token(
            &session->npu,
            step_0_inputs, 1u,
            step_0_outputs, 1u) != NPU_DRV_OK) {
        return NPU_STATIC_AOT_NPU_FAILURE;
    }
    return NPU_STATIC_AOT_OK;
}

int32_t tvm_static_model_run_generated_deinit(
    tvm_static_model_session_t *session)
{
    int result;

    if (session == NULL || session->initialized == 0u ||
        session->npu.initialized == 0u) {
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_deinit(&session->npu);
    (void)memset(session, 0, sizeof(*session));
    return result == NPU_DRV_OK
        ? NPU_STATIC_AOT_OK : NPU_STATIC_AOT_NPU_FAILURE;
}

int32_t tvm_static_model_run_generated(
    const npu_generated_model_platform_t *platform,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes)
{
    tvm_static_model_session_t session = {0};
    int result = tvm_static_model_run_generated_init(
        &session, platform, workspace, workspace_bytes);

    if (result == NPU_STATIC_AOT_OK) {
        result = tvm_static_model_run_generated_run_token(
            &session, inputs, input_count, outputs, output_count);
    }
    if (session.initialized != 0u) {
        int cleanup_result =
            tvm_static_model_run_generated_deinit(&session);
        if (result == NPU_STATIC_AOT_OK &&
            cleanup_result != NPU_STATIC_AOT_OK) {
            result = cleanup_result;
        }
    }
    return result;
}
