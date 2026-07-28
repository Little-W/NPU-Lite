#include "npu_matrix_dispatch.h"

#include <stdint.h>

#define NPU_MATRIX_LOCAL_ADDR_LIMIT (UINT64_C(1) << 20)

static uint64_t npu_matrix_row_bytes(
    uint32_t elements,
    npu_dtype_t dtype)
{
    if (dtype == NPU_DTYPE_INT4) {
        return ((uint64_t)elements + 1u) / 2u;
    }
    if (dtype == NPU_DTYPE_INT8) {
        return elements;
    }
    if (dtype == NPU_DTYPE_INT16) {
        return (uint64_t)elements * 2u;
    }
    if (dtype == NPU_DTYPE_INT32) {
        return (uint64_t)elements * 4u;
    }
    return UINT64_MAX;
}

static int npu_matrix_tensor_base_supported(
    const npu_tensor_t *tensor)
{
    return tensor->space == NPU_SPACE_L1 &&
           tensor->addr < NPU_MATRIX_LOCAL_ADDR_LIMIT;
}

static int npu_matrix_tensor_alignment_supported(
    const npu_tensor_t *tensor)
{
    if (tensor->dtype == NPU_DTYPE_INT16) {
        return (tensor->addr & 1u) == 0u &&
               (tensor->row_stride_bytes & 1u) == 0u;
    }
    if (tensor->dtype == NPU_DTYPE_INT32) {
        return (tensor->addr & 3u) == 0u &&
               (tensor->row_stride_bytes & 3u) == 0u;
    }
    return 1;
}

int npu_matrix_context1_supported(
    uint8_t opcode,
    const npu_matrix_desc_t *desc)
{
    uint64_t a_row_bytes;
    uint64_t c_row_bytes;
    int int32_output;

    if (desc == (const npu_matrix_desc_t *)0 ||
        opcode != NPU_MATRIX_GEMM ||
        desc->m == 0u || desc->m > 64u ||
        desc->n == 0u || desc->n > 64u ||
        desc->k == 0u || desc->batch_count != 1u ||
        desc->a.dtype != desc->b.dtype ||
        (desc->a.dtype != NPU_DTYPE_INT4 &&
         desc->a.dtype != NPU_DTYPE_INT8 &&
         desc->a.dtype != NPU_DTYPE_INT16) ||
        (desc->c.dtype != NPU_DTYPE_INT4 &&
         desc->c.dtype != NPU_DTYPE_INT8 &&
         desc->c.dtype != NPU_DTYPE_INT16 &&
         desc->c.dtype != NPU_DTYPE_INT32) ||
        desc->b_tiled == 0u ||
        desc->transpose_a != 0u ||
        desc->transpose_b != 0u ||
        desc->bias_enable != 0u ||
        desc->residual_enable != 0u ||
        desc->accum_from_src2 != 0u ||
        desc->relu_enable != 0u ||
        desc->final_output == 0u ||
        desc->overflow_mode != NPU_OVERFLOW_SATURATE ||
        desc->output_zero_point != 0 ||
        !npu_matrix_tensor_base_supported(&desc->a) ||
        !npu_matrix_tensor_base_supported(&desc->b) ||
        !npu_matrix_tensor_base_supported(&desc->c) ||
        !npu_matrix_tensor_alignment_supported(&desc->a) ||
        !npu_matrix_tensor_alignment_supported(&desc->b) ||
        !npu_matrix_tensor_alignment_supported(&desc->c)) {
        return 0;
    }

    a_row_bytes =
        npu_matrix_row_bytes(desc->k, desc->a.dtype);
    c_row_bytes =
        npu_matrix_row_bytes(desc->n, desc->c.dtype);
    if ((uint64_t)desc->a.row_stride_bytes < a_row_bytes ||
        (uint64_t)desc->c.row_stride_bytes < c_row_bytes) {
        return 0;
    }

    int32_output = desc->c.dtype == NPU_DTYPE_INT32;
    if (int32_output) {
        return desc->requant_enable == 0u &&
               desc->requant_addr == 0u &&
               desc->requant_count == 0u &&
               desc->requant_region_bytes == 0u &&
               desc->inline_requant_enable == 0u &&
               desc->inline_requant_multiplier == 0u &&
               desc->inline_requant_shift == 0 &&
               desc->bias_addr == 0u &&
               desc->bias_count == 0u &&
               desc->bias_stride_bytes == 0u;
    }

    return desc->requant_enable != 0u &&
           desc->requant_count == 1u &&
           desc->requant_region_bytes >= 8u &&
           (desc->requant_addr & 7u) == 0u &&
           desc->requant_addr < NPU_MATRIX_LOCAL_ADDR_LIMIT &&
           desc->inline_requant_enable == 0u &&
           desc->inline_requant_multiplier == 0u &&
           desc->inline_requant_shift == 0 &&
           desc->bias_addr == 0u &&
           desc->bias_count == 0u &&
           desc->bias_stride_bytes == 0u;
}
