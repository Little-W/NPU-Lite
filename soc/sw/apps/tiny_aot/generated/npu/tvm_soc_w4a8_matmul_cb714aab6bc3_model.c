#include "tvm_soc_w4a8_matmul_cb714aab6bc3_model.h"

#if defined(_MSC_VER)
#define NPU_MODEL_ALIGN(bytes) __declspec(align(bytes))
#elif defined(__GNUC__) || defined(__clang__)
#define NPU_MODEL_ALIGN(bytes) __attribute__((aligned(bytes)))
#else
#define NPU_MODEL_ALIGN(bytes) _Alignas(bytes)
#endif
#if defined(__GNUC__) || defined(__clang__)
#define NPU_MODEL_DMA_COMMAND __attribute__((section(".npu_model_commands")))
#define NPU_MODEL_DMA_CONSTANT __attribute__((section(".npu_model_weights")))
#else
#define NPU_MODEL_DMA_COMMAND
#define NPU_MODEL_DMA_CONSTANT
#endif

NPU_MODEL_ALIGN(16) NPU_MODEL_DMA_COMMAND const tvm_soc_w4a8_matmul_cb714aab6bc3_model_cmd128_t tvm_soc_w4a8_matmul_cb714aab6bc3_model_commands[TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_COMMAND_STORAGE_COUNT] = {
    {UINT64_C(0x0000001000000804), UINT64_C(0x1400ffff0001a000)},
    {UINT64_C(0x00000010c0001004), UINT64_C(0x140100ff0101b000)},
    {UINT64_C(0x040011cf3c00f00a), UINT64_C(0x8c0201ff0201010c)},
    {UINT64_C(0x1c0b000100004004), UINT64_C(0x140302ffff010001)},
};

NPU_MODEL_ALIGN(256) NPU_MODEL_DMA_CONSTANT const uint8_t tvm_soc_w4a8_matmul_cb714aab6bc3_model_weights[TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WEIGHT_STORAGE_BYTES] = {
    0xc9, 0x2f, 0x95, 0xfc, 0x52, 0xc9, 0x2f, 0x95, 0x1e, 0x74, 0xeb, 0x41,
    0xb7, 0x1e, 0x74, 0xeb, 0x63, 0xda, 0x30, 0xa6, 0x0d, 0x63, 0xda, 0x30,
    0xc9, 0x2f, 0x95, 0xfc, 0x52, 0xc9, 0x2f, 0x95, 0x1e, 0x74, 0xeb, 0x41,
    0xb7, 0x1e, 0x74, 0xeb, 0x63, 0xda, 0x30, 0xa6, 0x0d, 0x63, 0xda, 0x30,
    0xc9, 0x2f, 0x95, 0xfc, 0x52, 0xc9, 0x2f, 0x95, 0x1e, 0x74, 0xeb, 0x41,
    0xb7, 0x1e, 0x74, 0xeb, 0x63, 0xda, 0x30, 0xa6, 0x0d, 0x63, 0xda, 0x30,
    0xc9, 0x2f, 0x95, 0xfc, 0x52, 0xc9, 0x2f, 0x95, 0x1e, 0x74, 0xeb, 0x41,
    0xb7, 0x1e, 0x74, 0xeb, 0x63, 0xda, 0x30, 0xa6, 0x0d, 0x63, 0xda, 0x30,
    0xc9, 0x2f, 0x95, 0xfc, 0x52, 0xc9, 0x2f, 0x95, 0x1e, 0x74, 0xeb, 0x41,
    0xb7, 0x1e, 0x74, 0xeb, 0x63, 0xda, 0x30, 0xa6, 0x0d, 0x63, 0xda, 0x30,
    0xc9, 0x2f, 0x95, 0xfc, 0x52, 0xc9, 0x2f, 0x95, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

const tvm_soc_w4a8_matmul_cb714aab6bc3_model_binding_t tvm_soc_w4a8_matmul_cb714aab6bc3_model_inputs[TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_INPUT_STORAGE_COUNT] = {
    {"input", 1u, UINT32_C(0x0), TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_INPUT_BASE + UINT64_C(0x0), UINT64_C(0x0), 256u, 1u, 2u, {16u, 16u, 0u, 0u, 0u}},
};

const tvm_soc_w4a8_matmul_cb714aab6bc3_model_binding_t tvm_soc_w4a8_matmul_cb714aab6bc3_model_outputs[TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OUTPUT_STORAGE_COUNT] = {
    {"projected", 4u, UINT32_C(0x0), TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OUTPUT_BASE + UINT64_C(0x0), UINT64_C(0x0), 1024u, 2u, 2u, {16u, 16u, 0u, 0u, 0u}},
};

const tvm_soc_w4a8_matmul_cb714aab6bc3_model_operation_t tvm_soc_w4a8_matmul_cb714aab6bc3_model_operations[TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OPERATION_STORAGE_COUNT] = {
    {"__load_constant_0", "__runtime", "dma", "COPY_1D", 0u},
    {"__direct_load_projected_a", "__runtime", "dma", "COPY_1D", 1u},
    {"projected", "projected", "matrix", "DIRECT_GEMM", 2u},
    {"__direct_store_projected_c", "__runtime", "dma", "COPY_1D", 3u},
};

const tvm_soc_w4a8_matmul_cb714aab6bc3_model_command_batch_t tvm_soc_w4a8_matmul_cb714aab6bc3_model_command_batches[TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_COMMAND_BATCH_STORAGE_COUNT] = {
    {0u, 4u, 0u, 1u, 0u, 0u},
};

const uint16_t tvm_soc_w4a8_matmul_cb714aab6bc3_model_batch_command_ids[TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_BATCH_COMMAND_ID_STORAGE_COUNT] = {
    0u, 1u, 2u, 3u,
};

const tvm_soc_w4a8_matmul_cb714aab6bc3_model_config_t tvm_soc_w4a8_matmul_cb714aab6bc3_model_config = {
    "soc_w4a8_matmul",
    "cmd128",
    tvm_soc_w4a8_matmul_cb714aab6bc3_model_commands,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_COMMAND_COUNT,
    tvm_soc_w4a8_matmul_cb714aab6bc3_model_weights,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WEIGHT_BYTES,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WEIGHT_BASE_SELECT,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WEIGHT_REGION_OFFSET,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WEIGHT_BASE_L1,
    {UINT64_C(0), TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_INPUT_BASE, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WEIGHT_BASE, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WORK_BASE, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OUTPUT_BASE, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_KV_BASE},
    {0u, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_INPUT_REGION_BYTES, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WEIGHT_REGION_BYTES, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_WORK_REGION_BYTES, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OUTPUT_REGION_BYTES, TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_KV_REGION_BYTES},
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_M_AXI_ADDR_BASE,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_M_AXI_ADDR_LIMIT,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_AXI_ADDR_BITS,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_L1_BASE,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_L1_BYTES,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_L1_BANKS,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_DDR_BYTES,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_TASK_ENTRIES,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_MT,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_KT,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_NT,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_BASE_MUL_ROWS,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_BASE_MUL_COLS,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_ARITHMETIC_GROUP_ROWS,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_ARITHMETIC_GROUP_COLUMNS,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_ARITHMETIC_GROUP_COUNT,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OUTER_PE_COUNT,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OUTER_BASE_MULTIPLIER_COUNT,
    tvm_soc_w4a8_matmul_cb714aab6bc3_model_inputs,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_INPUT_COUNT,
    tvm_soc_w4a8_matmul_cb714aab6bc3_model_outputs,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OUTPUT_COUNT,
    tvm_soc_w4a8_matmul_cb714aab6bc3_model_operations,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_OPERATION_COUNT,
    tvm_soc_w4a8_matmul_cb714aab6bc3_model_command_batches,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_COMMAND_BATCH_COUNT,
    tvm_soc_w4a8_matmul_cb714aab6bc3_model_batch_command_ids,
    TVM_SOC_W4A8_MATMUL_CB714AAB6BC3_MODEL_BATCH_COMMAND_ID_COUNT,
};
