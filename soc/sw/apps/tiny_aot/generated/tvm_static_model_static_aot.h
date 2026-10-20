#ifndef TVM_STATIC_MODEL_STATIC_AOT_H
#define TVM_STATIC_MODEL_STATIC_AOT_H

#include <stddef.h>
#include <stdint.h>
#include <npu_generated_model.h>


#ifdef __cplusplus
extern "C" {
#endif

#ifndef NPU_STATIC_AOT_TENSOR_DEFINED
#define NPU_STATIC_AOT_TENSOR_DEFINED
typedef struct {
    void *data;
    size_t bytes;
} npu_static_aot_tensor_t;
#endif

#define TVM_STATIC_MODEL_INPUT_COUNT 1u
#define TVM_STATIC_MODEL_OUTPUT_COUNT 1u
#define TVM_STATIC_MODEL_WORKSPACE_BYTES 3328u
#define TVM_STATIC_MODEL_WORKSPACE_ALIGNMENT 256u

int32_t tvm_static_model_run(
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes);

int32_t tvm_static_model_run_generated(
    const npu_generated_model_platform_t *platform,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes);

typedef struct {
    npu_generated_model_session_t npu;
    void *workspace;
    size_t workspace_bytes;
    uint8_t initialized;
    uint8_t reserved[7];
} tvm_static_model_session_t;

int32_t tvm_static_model_run_generated_init(
    tvm_static_model_session_t *session,
    const npu_generated_model_platform_t *platform,
    void *workspace,
    size_t workspace_bytes);

int32_t tvm_static_model_run_generated_run_token(
    tvm_static_model_session_t *session,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count);

int32_t tvm_static_model_run_generated_deinit(
    tvm_static_model_session_t *session);

#ifdef __cplusplus
}
#endif

#endif
