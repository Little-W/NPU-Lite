#ifndef QWEN3_Q_CHECKPOINT_STATIC_AOT_H
#define QWEN3_Q_CHECKPOINT_STATIC_AOT_H

#include <stddef.h>
#include <stdint.h>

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

#define QWEN3_Q_CHECKPOINT_INPUT_COUNT 1u
#define QWEN3_Q_CHECKPOINT_OUTPUT_COUNT 1u
#define QWEN3_Q_CHECKPOINT_WORKSPACE_BYTES 0u
#define QWEN3_Q_CHECKPOINT_WORKSPACE_ALIGNMENT 64u

int32_t qwen3_q_checkpoint_run(
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes);

#ifdef __cplusplus
}
#endif

#endif
