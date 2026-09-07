#include "tvm_soc_int4_matmul_6b8e054a1d77_model.h"
#include <npu_tvm_runtime.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define NPU_TVM_EXTERN_C extern "C"
#define NPU_TVM_STATIC_ASSERT(condition, message) \
    static_assert(condition, message)
#else
#define NPU_TVM_EXTERN_C
#define NPU_TVM_STATIC_ASSERT(condition, message) \
    _Static_assert(condition, message)
#endif

#ifndef NPU_TVM_RUNTIME_ABI_TYPES
#define NPU_TVM_RUNTIME_ABI_TYPES
#define NPU_TVM_RUNTIME_ABI_VERSION 2u
#define NPU_TVM_RUNTIME_MAX_RANK 5u
#define NPU_TVM_RUNTIME_REGION_COUNT 6u

typedef struct {
    const char *name;
    uint8_t base_select;
    uint8_t dtype;
    uint8_t rank;
    uint8_t reserved;
    uint32_t region_offset;
    uint32_t bytes;
    uint32_t shape[NPU_TVM_RUNTIME_MAX_RANK];
} npu_tvm_runtime_binding_t;

typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint8_t dtype;
    uint8_t source_base_select;
    uint8_t destination_base_select;
    uint8_t packed_a_base_select;
    uint8_t packed_c_base_select;
    uint8_t output_dtype;
    uint8_t compact_a;
    uint8_t reserved;
    uint32_t source_region_offset;
    uint32_t source_bytes;
    uint32_t destination_region_offset;
    uint32_t destination_bytes;
    uint32_t packed_a_region_offset;
    uint32_t packed_a_bytes;
    uint32_t packed_c_region_offset;
    uint32_t packed_c_bytes;
} npu_tvm_runtime_direct_panel_t;

typedef struct {
    uint32_t command_offset;
    uint32_t command_count;
    uint32_t command_id_offset;
    uint8_t host_sync_before;
    uint8_t host_sync_after;
    uint8_t contains_event_rearm;
    uint8_t reserved;
} npu_tvm_runtime_batch_t;

typedef struct {
    uint32_t abi_version;
    const char *model_name;
    const uint8_t *command_bytes;
    uint32_t command_count;
    const uint16_t *command_ids;
    uint32_t command_id_count;
    const uint8_t *weights;
    uint32_t weight_bytes;
    uint8_t weight_base_select;
    uint8_t reserved0[3];
    uint32_t weight_region_offset;
    uint32_t region_bytes[NPU_TVM_RUNTIME_REGION_COUNT];
    const npu_tvm_runtime_binding_t *inputs;
    uint32_t input_count;
    const npu_tvm_runtime_binding_t *outputs;
    uint32_t output_count;
    const npu_tvm_runtime_direct_panel_t *direct_panels;
    uint32_t direct_panel_count;
    const npu_tvm_runtime_batch_t *batches;
    uint32_t batch_count;
    uint32_t l1_base;
    uint32_t l1_bytes;
    uint32_t l1_banks;
    uint32_t ddr_region_capacity_bytes;
    uint16_t task_entries;
    uint8_t mt;
    uint8_t kt;
    uint8_t nt;
    uint8_t base_mul_rows;
    uint8_t base_mul_cols;
    uint8_t reserved1;
} npu_tvm_runtime_model_t;

NPU_TVM_EXTERN_C int32_t npu_tvm_runtime_invoke(
    const npu_tvm_runtime_model_t *model,
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs);
#endif

NPU_TVM_STATIC_ASSERT(
    sizeof(tvm_soc_int4_matmul_6b8e054a1d77_model_cmd128_t) == 16u,
    "generated NPU instruction storage must use 16 bytes");

static const npu_tvm_runtime_binding_t
tvm_soc_int4_matmul_6b8e054a1d77_runtime_inputs[1] = {
    {"input", 1u, 0u, 2u, 0u, UINT32_C(0x0), 128u, {16u, 16u, 0u, 0u, 0u}},
};

static const npu_tvm_runtime_binding_t
tvm_soc_int4_matmul_6b8e054a1d77_runtime_outputs[1] = {
    {"projected", 4u, 2u, 2u, 0u, UINT32_C(0x0), 1024u, {16u, 16u, 0u, 0u, 0u}},
};

static const npu_tvm_runtime_direct_panel_t
tvm_soc_int4_matmul_6b8e054a1d77_runtime_direct_panels[1] = {
    {16u, 16u, 16u, 0u, 1u, 4u, 3u, 3u, 2u, 1u, 0u, UINT32_C(0x0), 128u, UINT32_C(0x0), 1024u, UINT32_C(0x0), 128u, UINT32_C(0x80), 1024u},
};

static const npu_tvm_runtime_batch_t
tvm_soc_int4_matmul_6b8e054a1d77_runtime_batches[1] = {
    {0u, 4u, 0u, 0u, 1u, 0u, 0u},
};

static const npu_tvm_runtime_model_t tvm_soc_int4_matmul_6b8e054a1d77_runtime_view = {
    NPU_TVM_RUNTIME_ABI_VERSION,
    "soc_int4_matmul",
    (const uint8_t *)(const void *)tvm_soc_int4_matmul_6b8e054a1d77_model_commands,
    4u,
    tvm_soc_int4_matmul_6b8e054a1d77_model_batch_command_ids,
    4u,
    tvm_soc_int4_matmul_6b8e054a1d77_model_weights,
    192u,
    2u,
    {0u, 0u, 0u},
    UINT32_C(0x0),
    {0u, 128u, 192u, 1152u, 1024u, 0u},
    tvm_soc_int4_matmul_6b8e054a1d77_runtime_inputs,
    1u,
    tvm_soc_int4_matmul_6b8e054a1d77_runtime_outputs,
    1u,
    tvm_soc_int4_matmul_6b8e054a1d77_runtime_direct_panels,
    1u,
    tvm_soc_int4_matmul_6b8e054a1d77_runtime_batches,
    1u,
    4096u,
    1048576u,
    16u,
    32768u,
    8u,
    8u,
    16u,
    8u,
    16u,
    16u,
    0u,
};

NPU_TVM_EXTERN_C int32_t tvm_soc_int4_matmul_6b8e054a1d77_entry(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs)
{
    return npu_tvm_runtime_invoke(
        &tvm_soc_int4_matmul_6b8e054a1d77_runtime_view,
        inputs,
        num_inputs,
        outputs,
        num_outputs);
}

NPU_TVM_EXTERN_C int32_t tvm_soc_int4_matmul_6b8e054a1d77_entry_with_weights(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs,
    const uint8_t *weights,
    uint32_t weight_bytes)
{
    npu_tvm_runtime_model_t model = tvm_soc_int4_matmul_6b8e054a1d77_runtime_view;

    if (weights == NULL || weight_bytes != model.weight_bytes) {
        return -1;
    }
    model.weights = weights;
    return npu_tvm_runtime_invoke(
        &model,
        inputs,
        num_inputs,
        outputs,
        num_outputs);
}
