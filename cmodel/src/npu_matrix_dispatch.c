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

static int npu_matrix_a_alignment_supported(
    const npu_tensor_t *tensor)
{
    return tensor->dtype != NPU_DTYPE_INT16 ||
           ((tensor->addr & 1u) == 0u &&
            (tensor->row_stride_bytes & 1u) == 0u);
}

static int npu_matrix_b_alignment_supported(
    const npu_tensor_t *tensor)
{
    return tensor->dtype != NPU_DTYPE_INT16 ||
           (tensor->addr & 1u) == 0u;
}

static int npu_matrix_c_alignment_supported(
    const npu_tensor_t *tensor)
{
    return tensor->dtype == NPU_DTYPE_INT4 ||
           tensor->dtype == NPU_DTYPE_INT8 ||
           (tensor->dtype == NPU_DTYPE_INT16 &&
            (tensor->addr & 1u) == 0u &&
            (tensor->row_stride_bytes & 1u) == 0u) ||
           (tensor->dtype == NPU_DTYPE_INT32 &&
            (tensor->addr & 3u) == 0u &&
            (tensor->row_stride_bytes & 3u) == 0u);
}

int npu_matrix_outer_supported(
    uint8_t opcode,
    const npu_matrix_desc_t *desc)
{
    uint64_t a_row_bytes;
    uint64_t b_row_bytes;
    uint64_t c_row_bytes;
    int accum_task;
    int int32_output;

    accum_task = opcode == NPU_MATRIX_GEMM_ACCUM;

    /*
     * Header fields, exact pack codes, pack version, mode bytes, and
     * reserved bytes are not retained in npu_matrix_desc_t. Wire decode
     * validates them before a TS task becomes READY; inline decode builds
     * their canonical equivalents. The checks below cover every retained
     * field used by multi_dtype_outer_task_supported.
     */
    if (desc == (const npu_matrix_desc_t *)0 ||
        (opcode != NPU_MATRIX_GEMM && !accum_task) ||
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
        desc->relu_enable != 0u ||
        desc->accum_from_src2 != (uint8_t)accum_task ||
        desc->final_output == (uint8_t)accum_task ||
        desc->overflow_mode != NPU_OVERFLOW_SATURATE ||
        desc->output_zero_point != 0 ||
        !npu_matrix_tensor_base_supported(&desc->a) ||
        !npu_matrix_tensor_base_supported(&desc->b) ||
        !npu_matrix_tensor_base_supported(&desc->c) ||
        !npu_matrix_tensor_base_supported(&desc->src2) ||
        !npu_matrix_a_alignment_supported(&desc->a) ||
        !npu_matrix_b_alignment_supported(&desc->b) ||
        !npu_matrix_c_alignment_supported(&desc->c)) {
        return 0;
    }

    a_row_bytes =
        npu_matrix_row_bytes(desc->k, desc->a.dtype);
    b_row_bytes =
        npu_matrix_row_bytes(desc->n, desc->b.dtype);
    c_row_bytes =
        npu_matrix_row_bytes(desc->n, desc->c.dtype);
    if ((uint64_t)desc->a.row_stride_bytes < a_row_bytes ||
        (uint64_t)desc->b.row_stride_bytes < b_row_bytes ||
        (uint64_t)desc->c.row_stride_bytes < c_row_bytes) {
        return 0;
    }

    if (accum_task) {
        return desc->c.dtype == NPU_DTYPE_INT32 &&
               desc->src2.dtype == NPU_DTYPE_INT32 &&
               desc->src2.addr == desc->c.addr &&
               desc->requant_enable == 0u &&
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

    /*
     * Inline decode stores the multiplier and shift directly instead of
     * retaining the synthetic one-entry requant table created by RTL.
     */
    return desc->requant_enable != 0u &&
           desc->requant_addr == 0u &&
           desc->requant_count == 0u &&
           desc->requant_region_bytes == 0u &&
           desc->inline_requant_enable != 0u &&
           desc->inline_requant_multiplier == 1u &&
           desc->inline_requant_shift >= 0 &&
           desc->inline_requant_shift <= 31 &&
           desc->bias_addr == 0u &&
           desc->bias_count == 0u &&
           desc->bias_stride_bytes == 0u;
}
