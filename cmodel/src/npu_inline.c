#include "npu_inline.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

enum {
    NPU_CMD_OPCODE_NOP = 0,
    NPU_CMD_OPCODE_EVENT_SIGNAL = 1,
    NPU_CMD_OPCODE_EVENT_REARM = 2,
    NPU_CMD_OPCODE_EVENT_JOIN = 3,
    NPU_CMD_OPCODE_GLOBAL_FENCE = 4,
    NPU_CMD_OPCODE_DMA_COPY_1D = 5,
    NPU_CMD_OPCODE_DMA_COPY_ND = 6,
    NPU_CMD_OPCODE_DMA_FILL = 7,
    NPU_CMD_OPCODE_DMA_TRANSPOSE_2D = 8,
    NPU_CMD_OPCODE_DMA_PACK = 9,
    NPU_CMD_OPCODE_DMA_SPLIT = 10,
    NPU_CMD_OPCODE_DMA_GATHER_ND = 11,
    NPU_CMD_OPCODE_MATRIX_GEMM = 12,
    NPU_CMD_OPCODE_MATRIX_BMM = 13,
    NPU_CMD_OPCODE_MATRIX_GEMM_ACCUM = 14,
    NPU_CMD_OPCODE_MATRIX_GEMM_ZERO = 15,
    NPU_CMD_OPCODE_VECTOR_ADD = 16,
    NPU_CMD_OPCODE_VECTOR_SUB = 17,
    NPU_CMD_OPCODE_VECTOR_MUL = 18,
    NPU_CMD_OPCODE_VECTOR_FMA = 19,
    NPU_CMD_OPCODE_VECTOR_MAX = 20,
    NPU_CMD_OPCODE_VECTOR_MIN = 21,
    NPU_CMD_OPCODE_VECTOR_CMP = 22,
    NPU_CMD_OPCODE_VECTOR_SELECT = 23,
    NPU_CMD_OPCODE_VECTOR_CLAMP = 24,
    NPU_CMD_OPCODE_VECTOR_RELU = 25,
    NPU_CMD_OPCODE_COMPLEX_ACT = 26,
    NPU_CMD_OPCODE_COMPLEX_SOFTMAX = 27,
    NPU_CMD_OPCODE_COMPLEX_NORM = 28,
    NPU_CMD_OPCODE_COMPLEX_ROPE = 29,
    NPU_CMD_OPCODE_COMPLEX_STAT = 30,
    NPU_CMD_OPCODE_COMPLEX_I2F = 31,
    NPU_CMD_OPCODE_COMPLEX_ADD_RESCALE = 32,
    NPU_CMD_OPCODE_MATRIX_GEMM_ZERO_LOCAL = 33,
    NPU_CMD_OPCODE_MATRIX_GEMM_ACCUM_HOLD = 34,
    NPU_CMD_OPCODE_MATRIX_DIRECT_GEMM = 35,
    NPU_CMD_OPCODE_COMPLEX_MUL_RESCALE = 36,
    NPU_CMD_OPCODE_COMPLEX_REQUANTIZE = 37,
    NPU_CMD_OPCODE_COMPLEX_FP32_ADD = 38,
    NPU_CMD_OPCODE_COMPLEX_FP32_SUM = 39,
    NPU_CMD_OPCODE_COMPLEX_FP32_MAC = 40,
    NPU_CMD_OPCODE_COMPLEX_FP32_REQUANTIZE = 41,
    NPU_CMD_OPCODE_COMPLEX_ARGMAX = 42,
    NPU_CMD_OPCODE_COMPLEX_FP32_REDUCE_MAC = 43,
    NPU_CMD_OPCODE_SET_WEIGHT_WINDOW = 44,
    NPU_CMD_OPCODE_DMA_SCATTER_ND = 45,
    NPU_CMD_OPCODE_SET_KV_WINDOW = 46,
    NPU_CMD_OPCODE_COMPLEX_MIXED_FMA = 47,
    NPU_CMD_OPCODE_MATRIX_MQR4_GEMM = 48,
    NPU_CMD_OPCODE_COMPLEX_ONLINE_SOFTMAX_PV = 49,
    NPU_CMD_OPCODE_COMPLEX_DYNAMIC_A8 = 50,
    NPU_CMD_OPCODE_COMPLEX_FP32_MUL_SCALE = 51,
    NPU_CMD_OPCODE_EVENT_REARM_RANGE = 52,
    NPU_CMD_OPCODE_CONTEXT_GUARD = 53,
    NPU_CMD_OPCODE_MATRIX_MQR4_CONTINUE = 54,
    NPU_CMD_OPCODE_MATRIX_MQR4_INLINE = 55,
    NPU_CMD_OPCODE_COMPLEX_DYNAMIC_A8_INLINE = 56
};

static uint64_t npu_inline_mask(uint32_t width)
{
    if (width >= 64u) {
        return UINT64_MAX;
    }
    return (UINT64_C(1) << width) - UINT64_C(1);
}

static uint64_t npu_inline_bits(const npu_cmd_t *cmd,
                                uint32_t lsb,
                                uint32_t width)
{
    uint64_t value;

    if (width == 0u || lsb >= 80u || width > 64u ||
        width > 80u - lsb) {
        return 0u;
    }
    if (lsb >= 64u) {
        value = (uint64_t)cmd->inline_payload_hi >> (lsb - 64u);
    } else {
        value = cmd->inline_payload_lo >> lsb;
        if (lsb + width > 64u) {
            value |= (uint64_t)cmd->inline_payload_hi << (64u - lsb);
        }
    }
    return value & npu_inline_mask(width);
}

static uint32_t npu_inline_dtype_bits(npu_dtype_t dtype)
{
    if (dtype == NPU_DTYPE_INT4) {
        return 4u;
    }
    if (dtype == NPU_DTYPE_INT8) {
        return 8u;
    }
    if (dtype == NPU_DTYPE_INT16) {
        return 16u;
    }
    if (dtype == NPU_DTYPE_INT32) {
        return 32u;
    }
    return 0u;
}

static uint32_t npu_inline_dtype_bytes(npu_dtype_t dtype)
{
    if (dtype == NPU_DTYPE_INT4) {
        return 1u;
    }
    if (dtype == NPU_DTYPE_INT8) {
        return 1u;
    }
    if (dtype == NPU_DTYPE_INT16) {
        return 2u;
    }
    if (dtype == NPU_DTYPE_INT32) {
        return 4u;
    }
    return 0u;
}

static int npu_inline_dtype_valid(npu_dtype_t dtype)
{
    return dtype == NPU_DTYPE_INT4 ||
           dtype == NPU_DTYPE_INT8 ||
           dtype == NPU_DTYPE_INT16 ||
           dtype == NPU_DTYPE_INT32;
}

static int npu_inline_mul_u64(uint64_t left,
                              uint64_t right,
                              uint64_t *result)
{
    if (right != 0u && left > UINT64_MAX / right) {
        return 0;
    }
    *result = left * right;
    return 1;
}

static int npu_inline_add_u64(uint64_t left,
                              uint64_t right,
                              uint64_t *result)
{
    if (left > UINT64_MAX - right) {
        return 0;
    }
    *result = left + right;
    return 1;
}

static int npu_inline_storage_bytes(npu_dtype_t dtype,
                                    uint64_t elements,
                                    uint64_t *bytes)
{
    uint32_t bits = npu_inline_dtype_bits(dtype);
    uint64_t total_bits;

    if (bits == 0u ||
        !npu_inline_mul_u64(elements, bits, &total_bits) ||
        total_bits > UINT64_MAX - 7u) {
        return 0;
    }
    *bytes = (total_bits + 7u) / 8u;
    return 1;
}

static int npu_inline_row_bytes(npu_dtype_t dtype,
                                uint32_t elements,
                                uint32_t *bytes)
{
    uint64_t value;

    if (!npu_inline_storage_bytes(dtype, elements, &value) ||
        value > UINT32_MAX) {
        return 0;
    }
    *bytes = (uint32_t)value;
    return 1;
}

static uint64_t npu_inline_align_up_u64(uint64_t value,
                                        uint64_t alignment)
{
    if (alignment == 0u || value > UINT64_MAX - (alignment - 1u)) {
        return UINT64_MAX;
    }
    return (value + alignment - 1u) & ~(alignment - 1u);
}

static int32_t npu_inline_sign_extend(uint32_t value, uint32_t width)
{
    uint32_t sign;
    uint32_t mask;

    if (width == 0u || width >= 32u) {
        return (int32_t)value;
    }
    sign = UINT32_C(1) << (width - 1u);
    mask = (UINT32_C(1) << width) - UINT32_C(1);
    value &= mask;
    if ((value & sign) == 0u) {
        return (int32_t)value;
    }
    return -1 - (int32_t)(mask - value);
}

static float npu_inline_pow2_scale(uint32_t raw)
{
    return ldexpf(1.0f, npu_inline_sign_extend(raw, 4u));
}

static float npu_inline_epsilon(uint32_t profile)
{
    if (profile == 0u) {
        return 1.0e-5f;
    }
    if (profile == 1u) {
        return 1.0e-6f;
    }
    if (profile == 2u) {
        return 1.0e-3f;
    }
    return 1.0e-4f;
}

static int npu_inline_address_in_range(npu_space_t space,
                                       uint64_t address,
                                       uint64_t bytes,
                                       const npu_wire_limits_t *limits)
{
    uint64_t limit =
        space == NPU_SPACE_L1 ? limits->l1_bytes : limits->gaddr_limit;

    if (address > limit) {
        return 0;
    }
    return bytes <= limit - address;
}

static npu_status_t npu_inline_resolve_aref(
    uint32_t raw,
    const npu_wire_limits_t *limits,
    npu_space_t *space,
    uint64_t *address)
{
    uint32_t base_select = (raw >> 24u) & 0x07u;
    uint64_t offset = raw & UINT32_C(0x00ffffff);

    if ((raw & UINT32_C(0x08000000)) == 0u) {
        if (base_select != 0u || offset >= limits->l1_bytes) {
            return NPU_STATUS_ADDR_FAULT;
        }
        *space = NPU_SPACE_L1;
        *address = offset;
        return NPU_STATUS_SUCCESS;
    }
    if (base_select >= 6u ||
        !npu_inline_add_u64(limits->gaddr_base[base_select],
                            offset, address) ||
        *address >= limits->gaddr_limit) {
        return NPU_STATUS_ADDR_FAULT;
    }
    *space = NPU_SPACE_DDR;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_resolve_lref(uint32_t raw,
                                           uint32_t shift,
                                           const npu_wire_limits_t *limits,
                                           uint64_t *address)
{
    *address = (uint64_t)raw << shift;
    if (*address >= limits->l1_bytes) {
        return NPU_STATUS_ADDR_FAULT;
    }
    return NPU_STATUS_SUCCESS;
}

static void npu_inline_tensor_init(npu_tensor_t *tensor,
                                   npu_space_t space,
                                   npu_dtype_t dtype,
                                   uint64_t address,
                                   uint64_t region_bytes,
                                   uint32_t row_stride,
                                   uint32_t element_stride,
                                   uint32_t batch_stride)
{
    memset(tensor, 0, sizeof(*tensor));
    tensor->space = space;
    tensor->dtype = dtype;
    tensor->addr = address;
    tensor->region_bytes = region_bytes;
    tensor->row_stride_bytes = row_stride;
    tensor->elem_stride_bytes = element_stride;
    tensor->batch_stride_bytes = batch_stride;
}

static uint8_t npu_inline_pack_format(npu_dtype_t dtype, int tiled)
{
    if (dtype == NPU_DTYPE_INT8) {
        return (uint8_t)(tiled != 0 ? 2u : 0u);
    }
    if (dtype == NPU_DTYPE_INT16) {
        return (uint8_t)(tiled != 0 ? 6u : 5u);
    }
    return 4u;
}

static uint32_t npu_inline_tail(uint32_t size, uint32_t tile)
{
    if (size == 0u) {
        return 0u;
    }
    if (size % tile == 0u) {
        return tile;
    }
    return size % tile;
}

static npu_status_t npu_inline_decode_control(
    const npu_cmd_t *cmd,
    npu_task_request_t *request,
    npu_wire_meta_t *meta)
{
    uint32_t address_window_opcode =
        cmd->opcode == NPU_CTRL_SET_WEIGHT_WINDOW ||
        cmd->opcode == NPU_CTRL_SET_KV_WINDOW;
    uint32_t engine_mask = address_window_opcode
        ? 0u : (uint32_t)npu_inline_bits(cmd, 76u, 4u);
    uint32_t address_window = (uint32_t)npu_inline_bits(
        cmd, cmd->opcode == NPU_CTRL_SET_KV_WINDOW ? 72u : 76u,
        cmd->opcode == NPU_CTRL_SET_KV_WINDOW ? 8u : 4u);
    uint32_t join_mode = address_window_opcode
        ? 0u : (uint32_t)npu_inline_bits(cmd, 75u, 1u);
    uint32_t reserved_payload = (uint32_t)npu_inline_bits(
        cmd, 64u, cmd->opcode == NPU_CTRL_SET_KV_WINDOW ? 8u : 11u);

    request->desc.control.event0 = cmd->wait_event[0];
    request->desc.control.event1 = cmd->wait_event[1];
    request->desc.control.target = cmd->signal_event;
    request->desc.control.join_mode = (uint8_t)join_mode;
    request->desc.control.engine_mask = (uint8_t)engine_mask;
    request->desc.control.address_window =
        (cmd->opcode == NPU_CTRL_SET_WEIGHT_WINDOW ||
         cmd->opcode == NPU_CTRL_SET_KV_WINDOW)
            ? (uint8_t)address_window : 0u;
    meta->control_join_mode = (uint8_t)join_mode;
    meta->control_engine_mask = (uint8_t)engine_mask;

    if (cmd->opcode == NPU_CTRL_EVENT_REARM) {
        request->desc.control.event0 = cmd->signal_event;
        request->desc.control.target.id = cmd->signal_event.id;
        request->desc.control.target.generation =
            (uint8_t)((cmd->signal_event.generation + 1u) & 0x0fu);
    } else if (cmd->opcode == NPU_CTRL_EVENT_REARM_RANGE) {
        request->desc.control.event0.id = 0u;
        request->desc.control.event0.generation = 0u;
        request->desc.control.target = cmd->signal_event;
    }

    if (npu_inline_bits(cmd, 0u, 64u) != 0u ||
        reserved_payload != 0u ||
        (cmd->opcode != NPU_CTRL_EVENT_JOIN && join_mode != 0u) ||
        (cmd->opcode != NPU_CTRL_GLOBAL_FENCE &&
         cmd->opcode != NPU_CTRL_SET_WEIGHT_WINDOW &&
         cmd->opcode != NPU_CTRL_SET_KV_WINDOW &&
         engine_mask != 0u)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (cmd->opcode == NPU_CTRL_NOP &&
        (cmd->wait_event[0].id != 0xffu ||
         cmd->wait_event[1].id != 0xffu ||
         cmd->signal_event.id != 0xffu)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (cmd->opcode == NPU_CTRL_EVENT_JOIN &&
        (cmd->wait_event[0].id == 0xffu ||
         cmd->wait_event[1].id == 0xffu ||
         cmd->signal_event.id == 0xffu)) {
        return NPU_STATUS_BAD_DESC;
    }
    if ((cmd->opcode == NPU_CTRL_EVENT_SIGNAL ||
         cmd->opcode == NPU_CTRL_EVENT_REARM ||
         cmd->opcode == NPU_CTRL_EVENT_REARM_RANGE) &&
        cmd->signal_event.id == 0xffu) {
        return NPU_STATUS_BAD_DESC;
    }
    if (cmd->opcode == NPU_CTRL_GLOBAL_FENCE &&
        (engine_mask == 0u || (engine_mask & ~0x0fu) != 0u)) {
        return NPU_STATUS_BAD_DESC;
    }
    if ((cmd->opcode == NPU_CTRL_SET_WEIGHT_WINDOW ||
         cmd->opcode == NPU_CTRL_SET_KV_WINDOW) &&
        (cmd->wait_event[0].id != 0xffu ||
         cmd->wait_event[1].id != 0xffu ||
         cmd->signal_event.id != 0xffu)) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_dma_convert_t npu_inline_convert_mode(npu_dtype_t source,
                                                 npu_dtype_t destination)
{
    uint32_t source_bits = npu_inline_dtype_bits(source);
    uint32_t destination_bits = npu_inline_dtype_bits(destination);

    if (source == destination) {
        return NPU_DMA_CONVERT_NONE;
    }
    if (source_bits < destination_bits) {
        return NPU_DMA_SIGN_EXTEND;
    }
    return NPU_DMA_SATURATE_NARROW;
}

static npu_status_t npu_inline_decode_dma(
    const npu_cmd_t *cmd,
    const npu_wire_limits_t *limits,
    npu_task_request_t *request,
    npu_wire_meta_t *meta)
{
    npu_dma_desc_t *desc = &request->desc.dma;
    uint32_t source_ref;
    uint32_t destination_ref;
    uint32_t count;
    uint32_t rows;
    uint32_t columns;
    uint32_t row_bytes;
    uint32_t encoded_source_stride;
    uint64_t source_bytes;
    uint64_t destination_bytes;
    uint64_t total;
    npu_dtype_t source_dtype = cmd->inline_dtype;
    npu_dtype_t destination_dtype = source_dtype;
    npu_status_t status;

    memset(desc, 0, sizeof(*desc));
    if (!npu_inline_dtype_valid(source_dtype)) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    desc->rank = 1u;
    desc->src_dtype = source_dtype;
    desc->dst_dtype = destination_dtype;
    desc->burst_beats =
        limits->dma_max_burst_beats > NPU_REF_DMA_MAX_BURST_BEATS
            ? NPU_REF_DMA_MAX_BURST_BEATS
            : limits->dma_max_burst_beats;
    desc->max_outstanding =
        limits->dma_max_outstanding > 16u
            ? 16u
            : limits->dma_max_outstanding;
    meta->dma_burst_beats = desc->burst_beats;

    if (cmd->opcode == NPU_DMA_GATHER_ND ||
        cmd->opcode == NPU_DMA_SCATTER_ND) {
        uint32_t index_ref =
            (uint32_t)npu_inline_bits(cmd, 36u, 16u);
        uint32_t local_lref =
            (uint32_t)npu_inline_bits(cmd, 20u, 16u);
        uint8_t gather = cmd->opcode == NPU_DMA_GATHER_ND;

        source_ref = (uint32_t)npu_inline_bits(cmd, 52u, 28u);
        if ((source_ref & UINT32_C(0x08000000)) == 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        status = npu_inline_resolve_aref(
            source_ref, limits,
            gather != 0u ? &desc->src_space : &desc->dst_space,
            gather != 0u ? &desc->src_addr : &desc->dst_addr);
        if (status != NPU_STATUS_SUCCESS ||
            (gather != 0u ? desc->src_space : desc->dst_space) !=
                NPU_SPACE_DDR) {
            return NPU_STATUS_ADDR_FAULT;
        }
        if (gather != 0u) {
            desc->dst_space = NPU_SPACE_L1;
            desc->dst_addr = (uint64_t)local_lref << 4u;
        } else {
            desc->src_space = NPU_SPACE_L1;
            desc->src_addr = (uint64_t)local_lref << 4u;
        }
        desc->index_addr = (uint64_t)index_ref << 4u;
        desc->block_count =
            (uint32_t)npu_inline_bits(cmd, 12u, 8u) + 1u;
        desc->block_bytes =
            (uint32_t)npu_inline_bits(cmd, 0u, 12u) + 1u;
        desc->shape[0] = desc->block_bytes;
        if (!npu_inline_mul_u64(desc->block_count,
                                desc->block_bytes,
                                &destination_bytes) ||
            desc->index_addr > limits->l1_bytes ||
            (uint64_t)desc->block_count * 4u >
                limits->l1_bytes - desc->index_addr ||
            (gather != 0u ? desc->dst_addr : desc->src_addr) >
                limits->l1_bytes ||
            destination_bytes > limits->l1_bytes -
                (gather != 0u ? desc->dst_addr : desc->src_addr)) {
            return NPU_STATUS_ADDR_FAULT;
        }
        if (gather != 0u) {
            desc->src_region_bytes = limits->gaddr_limit - desc->src_addr;
            desc->dst_region_bytes = destination_bytes;
        } else {
            desc->src_region_bytes = destination_bytes;
            desc->dst_region_bytes = limits->gaddr_limit - desc->dst_addr;
        }
        return NPU_STATUS_SUCCESS;
    }
    if (source_dtype == NPU_DTYPE_INT4) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }

    if (cmd->opcode == NPU_DMA_FILL) {
        destination_ref =
            (uint32_t)npu_inline_bits(cmd, 52u, 28u);
        count = (uint32_t)npu_inline_bits(cmd, 32u, 20u);
        if (count == 0u) {
            return NPU_STATUS_BAD_SHAPE;
        }
        status = npu_inline_resolve_aref(
            destination_ref, limits, &desc->dst_space, &desc->dst_addr);
        if (status != NPU_STATUS_SUCCESS ||
            !npu_inline_storage_bytes(destination_dtype, count,
                                      &destination_bytes) ||
            !npu_inline_address_in_range(
                desc->dst_space, desc->dst_addr, destination_bytes,
                limits)) {
            return NPU_STATUS_ADDR_FAULT;
        }
        desc->shape[0] = count;
        desc->fill_value = npu_inline_bits(cmd, 0u, 32u);
        desc->dst_region_bytes = destination_bytes;
        return NPU_STATUS_SUCCESS;
    }

    source_ref = (uint32_t)npu_inline_bits(cmd, 52u, 28u);
    destination_ref = (uint32_t)npu_inline_bits(cmd, 24u, 28u);
    status = npu_inline_resolve_aref(
        source_ref, limits, &desc->src_space, &desc->src_addr);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    status = npu_inline_resolve_aref(
        destination_ref, limits, &desc->dst_space, &desc->dst_addr);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }

    if (cmd->opcode == NPU_DMA_COPY_1D ||
        cmd->opcode == NPU_DMA_COPY_ND) {
        count = (uint32_t)npu_inline_bits(cmd, 4u, 20u);
        destination_dtype =
            (npu_dtype_t)npu_inline_bits(cmd, 2u, 2u);
        if (count == 0u) {
            return NPU_STATUS_BAD_SHAPE;
        }
        if (!npu_inline_dtype_valid(destination_dtype) ||
            destination_dtype == NPU_DTYPE_INT4) {
            return NPU_STATUS_DTYPE_UNSUPPORTED;
        }
        desc->dst_dtype = destination_dtype;
        desc->convert_mode =
            npu_inline_convert_mode(source_dtype, destination_dtype);
        /* Match inline RTL: four credits only for local INT16/INT32
         * conversion. Explicit external descriptors retain their own limit. */
        {
            uint8_t copy_limit =
                desc->src_space == NPU_SPACE_L1 &&
                desc->dst_space == NPU_SPACE_L1 &&
                ((source_dtype == NPU_DTYPE_INT16 &&
                  destination_dtype == NPU_DTYPE_INT32) ||
                 (source_dtype == NPU_DTYPE_INT32 &&
                  destination_dtype == NPU_DTYPE_INT16)) ? 4u : 1u;
            if (desc->max_outstanding > copy_limit) {
                desc->max_outstanding = copy_limit;
            }
        }
        if (npu_inline_bits(cmd, 0u, 2u) != 0u ||
            !npu_inline_storage_bytes(source_dtype, count,
                                      &source_bytes) ||
            !npu_inline_storage_bytes(destination_dtype, count,
                                      &destination_bytes)) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->shape[0] = count;
        desc->src_region_bytes = source_bytes;
        desc->dst_region_bytes = destination_bytes;
    } else if (cmd->opcode == NPU_DMA_TRANSPOSE_2D) {
        rows = (uint32_t)npu_inline_bits(cmd, 16u, 8u);
        columns = (uint32_t)npu_inline_bits(cmd, 8u, 8u);
        destination_dtype =
            (npu_dtype_t)npu_inline_bits(cmd, 6u, 2u);
        if (rows == 0u || columns == 0u) {
            return NPU_STATUS_BAD_SHAPE;
        }
        if (destination_dtype != source_dtype ||
            !npu_inline_row_bytes(source_dtype, columns, &row_bytes)) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->rank = 2u;
        desc->shape[0] = rows;
        desc->shape[1] = columns;
        encoded_source_stride =
            (uint32_t)npu_inline_bits(cmd, 0u, 6u) << 4u;
        desc->src_stride_bytes[0] = encoded_source_stride == 0u
            ? row_bytes : encoded_source_stride;
        if (desc->src_stride_bytes[0] < row_bytes) {
            return NPU_STATUS_BAD_DESC;
        }
        if (!npu_inline_row_bytes(destination_dtype, rows, &row_bytes)) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->dst_stride_bytes[0] = row_bytes;
        if (!npu_inline_mul_u64(rows - 1u, desc->src_stride_bytes[0],
                                &source_bytes) ||
            !npu_inline_add_u64(source_bytes,
                                (uint64_t)columns *
                                    npu_inline_dtype_bytes(source_dtype),
                                &source_bytes) ||
            !npu_inline_mul_u64(columns, desc->dst_stride_bytes[0],
                                &destination_bytes)) {
            return NPU_STATUS_ADDR_FAULT;
        }
        desc->src_region_bytes = source_bytes;
        desc->dst_region_bytes = destination_bytes;
    } else if (cmd->opcode == NPU_DMA_PACK ||
               cmd->opcode == NPU_DMA_SPLIT) {
        uint64_t encoded_segment_bytes;

        desc->segment_count =
            (uint32_t)npu_inline_bits(cmd, 18u, 6u) + 1u;
        if (!npu_inline_storage_bytes(
                source_dtype,
                (uint32_t)npu_inline_bits(cmd, 12u, 6u) + 1u,
                &encoded_segment_bytes) ||
            encoded_segment_bytes > UINT32_MAX) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->segment_bytes = (uint32_t)encoded_segment_bytes;
        desc->segment_stride =
            (uint32_t)npu_inline_bits(cmd, 0u, 12u) + 1u;
        if (desc->segment_count == 0u ||
            desc->segment_bytes == 0u ||
            desc->segment_stride < desc->segment_bytes) {
            return NPU_STATUS_BAD_SHAPE;
        }
        desc->shape[0] = desc->segment_count;
        if (!npu_inline_mul_u64(desc->segment_count,
                                desc->segment_bytes, &total)) {
            return NPU_STATUS_ADDR_FAULT;
        }
        if (cmd->opcode == NPU_DMA_PACK) {
            source_bytes =
                (uint64_t)(desc->segment_count - 1u) *
                    desc->segment_stride +
                desc->segment_bytes;
            destination_bytes = total;
        } else {
            source_bytes = total;
            destination_bytes =
                (uint64_t)(desc->segment_count - 1u) *
                    desc->segment_stride +
                desc->segment_bytes;
        }
        desc->src_region_bytes = source_bytes;
        desc->dst_region_bytes = destination_bytes;
    } else {
        return NPU_STATUS_ILLEGAL_OPCODE;
    }

    if (!npu_inline_address_in_range(
            desc->src_space, desc->src_addr, desc->src_region_bytes,
            limits) ||
        !npu_inline_address_in_range(
            desc->dst_space, desc->dst_addr, desc->dst_region_bytes,
            limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_matrix_tensor(
    npu_tensor_t *tensor,
    uint32_t reference,
    npu_dtype_t dtype,
    uint64_t region_bytes,
    uint32_t row_stride,
    uint32_t batch_stride,
    const npu_wire_limits_t *limits)
{
    uint64_t address;
    npu_status_t status =
        npu_inline_resolve_lref(reference, 6u, limits, &address);

    if (status != NPU_STATUS_SUCCESS ||
        !npu_inline_address_in_range(
            NPU_SPACE_L1, address, region_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    npu_inline_tensor_init(
        tensor, NPU_SPACE_L1, dtype, address, region_bytes,
        row_stride, npu_inline_dtype_bytes(dtype), batch_stride);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_decode_matrix(
    const npu_cmd_t *cmd,
    const npu_wire_limits_t *limits,
    npu_task_request_t *request,
    npu_wire_meta_t *meta)
{
    npu_matrix_desc_t *desc = &request->desc.matrix;
    uint32_t a_ref = (uint32_t)npu_inline_bits(cmd, 66u, 14u);
    uint32_t b_ref = (uint32_t)npu_inline_bits(cmd, 52u, 14u);
    uint32_t c_ref = (uint32_t)npu_inline_bits(cmd, 38u, 14u);
    uint32_t bias_ref = 0u;
    uint32_t reserved_bit;
    uint32_t requant_shift;
    uint32_t row_bytes_a;
    uint32_t row_bytes_b;
    uint32_t row_bytes_c;
    uint32_t batch_stride_a;
    uint32_t batch_stride_b;
    uint32_t batch_stride_c;
    uint64_t region_a;
    uint64_t region_b;
    uint64_t region_c;
    uint64_t elements_b;
    uint64_t bias_address;
    uint64_t bias_bytes;
    npu_dtype_t a_dtype = cmd->inline_dtype;
    npu_dtype_t b_dtype;
    npu_dtype_t c_dtype;
    npu_status_t status;

    memset(desc, 0, sizeof(*desc));
    if (cmd->opcode == NPU_MATRIX_DIRECT_GEMM) {
        uint32_t group_count;
        uint32_t requant_profile;
        uint64_t a_tiles;
        uint64_t b_tiles;
        uint64_t c_tiles;
        uint64_t a_tile_bytes;
        uint64_t b_tile_bytes;

        desc->batch_count = 1u;
        desc->m = (uint32_t)npu_inline_bits(cmd, 32u, 4u) + 1u;
        desc->n = (uint32_t)npu_inline_bits(cmd, 26u, 4u) + 1u;
        desc->k = (uint32_t)npu_inline_bits(cmd, 12u, 14u) + 1u;
        a_dtype = cmd->inline_dtype;
        desc->direct_b_int4 =
            (uint8_t)npu_inline_bits(cmd, 3u, 1u);
        desc->direct_b_q6 = desc->direct_b_int4 == 0u
            ? (uint8_t)npu_inline_bits(cmd, 5u, 1u) : 0u;
        b_dtype = desc->direct_b_int4 != 0u
            ? NPU_DTYPE_INT4 : a_dtype;
        c_dtype = NPU_DTYPE_INT32;
        desc->direct_compact_a =
            (uint8_t)npu_inline_bits(cmd, 1u, 1u);
        desc->direct_compact_c =
            (uint8_t)npu_inline_bits(cmd, 2u, 1u);
        requant_profile =
            ((uint32_t)npu_inline_bits(cmd, 36u, 2u) << 8u) |
            ((uint32_t)npu_inline_bits(cmd, 30u, 2u) << 6u) |
            (uint32_t)npu_inline_bits(cmd, 6u, 6u);
        desc->direct_compact_requant =
            desc->direct_b_int4 != 0u && requant_profile != 0u
                ? (uint8_t)npu_inline_bits(cmd, 5u, 1u) : 0u;
        desc->direct_ultra_compact_requant =
            desc->direct_compact_requant != 0u &&
                    (requant_profile & 0x100u) != 0u
                ? 1u : 0u;
        desc->direct_q4_block_partials = requant_profile == 0u
            ? (uint8_t)npu_inline_bits(cmd, 4u, 1u) : 0u;
        desc->direct_awq_grouped_requant = requant_profile != 0u
            ? (uint8_t)npu_inline_bits(cmd, 4u, 1u) : 0u;
        if ((requant_profile != 0u &&
             ((uint64_t)limits->param_l1_base +
                  (uint64_t)requant_profile * 64u +
                      (desc->direct_ultra_compact_requant != 0u
                           ? 64u
                           : (desc->direct_compact_requant != 0u
                                  ? 128u : 192u)) >
              limits->l1_bytes)) ||
            (desc->direct_b_int4 != 0u && desc->direct_b_q6 != 0u) ||
            (desc->direct_b_int4 != 0u && a_dtype != NPU_DTYPE_INT8) ||
            (desc->direct_b_q6 != 0u && a_dtype != NPU_DTYPE_INT8) ||
            !((a_dtype == NPU_DTYPE_INT4) ||
              (a_dtype == NPU_DTYPE_INT8) ||
              (a_dtype == NPU_DTYPE_INT16)) ||
            desc->m == 0u || desc->m > 16u ||
            desc->n == 0u || desc->n > 16u || desc->k == 0u ||
            (a_dtype == NPU_DTYPE_INT4
                 ? desc->k > 511u
                 : (desc->direct_b_int4 != 0u
                        ? desc->k > 4864u
                        : (desc->direct_b_q6 != 0u
                               ? desc->k > 2048u
                               : desc->k > 16384u)))) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_compact_c != 0u && desc->m != 1u) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_q4_block_partials != 0u &&
            (desc->direct_b_int4 == 0u || desc->m != 1u ||
             desc->direct_compact_c == 0u ||
             npu_inline_bits(cmd, 0u, 1u) != 0u)) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_awq_grouped_requant != 0u &&
            (desc->direct_b_int4 == 0u || desc->m != 1u ||
             desc->direct_compact_c == 0u || requant_profile == 0u ||
             desc->k < 256u || desc->k > 4864u ||
             (desc->k & 127u) != 0u ||
             requant_profile + (desc->k / 128u - 1u) *
                 (desc->direct_ultra_compact_requant != 0u
                      ? 1u
                      : (desc->direct_compact_requant != 0u ? 2u : 3u)) >
                 1023u)) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_b_q6 != 0u &&
            (desc->m != 1u || desc->direct_compact_c == 0u ||
             npu_inline_bits(cmd, 0u, 1u) != 0u ||
             desc->direct_q4_block_partials != 0u)) {
            return NPU_STATUS_BAD_DESC;
        }
        group_count = desc->direct_b_int4 != 0u
            ? (desc->k + 7u) / 8u
            : (a_dtype == NPU_DTYPE_INT4
            ? (desc->k + 15u) / 16u
            : (a_dtype == NPU_DTYPE_INT8
                   ? (desc->k + 3u) / 4u : desc->k));
        a_tiles = ((uint64_t)desc->m + 15u) / 16u;
        b_tiles = ((uint64_t)desc->n + 15u) / 16u;
        c_tiles = a_tiles * b_tiles;
        if (desc->direct_compact_a == 0u) {
            a_tile_bytes = (uint64_t)group_count * 128u;
        } else if (desc->direct_b_int4 != 0u ||
                   a_dtype == NPU_DTYPE_INT4) {
            a_tile_bytes = (uint64_t)group_count * desc->m * 8u;
        } else if (a_dtype == NPU_DTYPE_INT8) {
            a_tile_bytes = (uint64_t)group_count *
                (((uint64_t)desc->m + 1u) / 2u) * 8u;
        } else {
            a_tile_bytes = (uint64_t)group_count *
                (((uint64_t)desc->m + 3u) / 4u) * 8u;
        }
        b_tile_bytes = (uint64_t)group_count *
            (desc->direct_b_int4 != 0u
                 ? 64u
                 : (a_dtype == NPU_DTYPE_INT4
                        ? 128u
                        : (a_dtype == NPU_DTYPE_INT8 ? 64u : 32u)));
        region_a = a_tiles * a_tile_bytes;
        region_b = b_tiles * b_tile_bytes;
        region_c = (desc->direct_q4_block_partials != 0u ||
                    desc->direct_b_q6 != 0u)
            ? ((uint64_t)desc->k +
               (desc->direct_b_q6 != 0u ? 15u : 31u)) /
              (desc->direct_b_q6 != 0u ? 16u : 32u) * 64u
            : (desc->direct_compact_c != 0u ? 64u : c_tiles * 1024u);
        status = npu_inline_matrix_tensor(
            &desc->a, a_ref, a_dtype, region_a, 0u, 0u, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        status = npu_inline_matrix_tensor(
            &desc->b, b_ref, b_dtype, region_b, 0u, 0u, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        status = npu_inline_matrix_tensor(
            &desc->c, c_ref, c_dtype, region_c, 0u, 0u, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        desc->b_tiled = 1u;
        desc->direct_panel_layout = 1u;
        desc->direct_accumulate_c =
            (uint8_t)npu_inline_bits(cmd, 0u, 1u);
        if (requant_profile != 0u) {
            desc->requant_enable = 1u;
            desc->requant_addr = (uint64_t)limits->param_l1_base +
                (uint64_t)requant_profile * 64u;
            /* MQR1/MQR2/MQR3 occupy three/two/one 64-byte slots. */
            desc->requant_count = 16u;
            desc->requant_region_bytes =
                desc->direct_ultra_compact_requant != 0u
                    ? 64u
                    : (desc->direct_compact_requant != 0u ? 128u : 192u);
        }
        desc->final_output = 1u;
        desc->round_mode = NPU_ROUND_NEAREST_EVEN;
        desc->overflow_mode = NPU_OVERFLOW_SATURATE;
        meta->matrix_last_tile_valid_m = 16u;
        meta->matrix_last_tile_valid_n = 16u;
        meta->matrix_last_tile_valid_k =
            desc->direct_b_int4 != 0u ?
                ((desc->k & 7u) == 0u ? 8u : desc->k & 7u) :
            (a_dtype == NPU_DTYPE_INT8 ?
                ((desc->k & 3u) == 0u ? 4u : desc->k & 3u) : 1u);
        meta->matrix_a_pack_format = desc->direct_b_int4 != 0u
            ? 12u : (a_dtype == NPU_DTYPE_INT8 ? 7u : 9u);
        meta->matrix_b_pack_format = desc->direct_b_int4 != 0u
            ? 13u : (a_dtype == NPU_DTYPE_INT8 ? 8u : 10u);
        meta->matrix_c_pack_format = 11u;
        return NPU_STATUS_SUCCESS;
    }
    if (cmd->opcode == NPU_MATRIX_BMM) {
        desc->batch_count =
            (uint32_t)npu_inline_bits(cmd, 32u, 6u) + 1u;
        desc->m = (uint32_t)npu_inline_bits(cmd, 26u, 6u) + 1u;
        desc->n = (uint32_t)npu_inline_bits(cmd, 20u, 6u) + 1u;
        desc->k = (uint32_t)npu_inline_bits(cmd, 14u, 6u) + 1u;
        reserved_bit = (uint32_t)npu_inline_bits(cmd, 13u, 1u);
        c_dtype = (npu_dtype_t)npu_inline_bits(cmd, 11u, 2u);
        requant_shift = (uint32_t)npu_inline_bits(cmd, 6u, 5u);
        if (npu_inline_bits(cmd, 0u, 6u) != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
    } else {
        bias_ref = (uint32_t)npu_inline_bits(cmd, 26u, 12u);
        desc->batch_count = 1u;
        desc->m = (uint32_t)npu_inline_bits(cmd, 20u, 6u) + 1u;
        desc->n = (uint32_t)npu_inline_bits(cmd, 14u, 6u) + 1u;
        desc->k = (uint32_t)npu_inline_bits(cmd, 8u, 6u) + 1u;
        reserved_bit = (uint32_t)npu_inline_bits(cmd, 7u, 1u);
        c_dtype = (npu_dtype_t)npu_inline_bits(cmd, 5u, 2u);
        requant_shift = (uint32_t)npu_inline_bits(cmd, 0u, 5u);
    }
    if (reserved_bit != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    b_dtype = a_dtype;
    if (cmd->opcode == NPU_MATRIX_GEMM_ZERO ||
        cmd->opcode == NPU_MATRIX_GEMM_ZERO_LOCAL) {
        uint64_t zero_region;

        if (!npu_inline_dtype_valid(c_dtype) ||
            c_dtype != NPU_DTYPE_INT32 ||
            a_ref != 0u ||
            b_ref != 0u ||
            bias_ref != 0u ||
            requant_shift != 0u ||
            desc->k != 1u ||
            !npu_inline_row_bytes(
                c_dtype, desc->n, &row_bytes_c) ||
            !npu_inline_mul_u64(
                row_bytes_c, desc->m, &zero_region) ||
            zero_region > UINT32_MAX) {
            return NPU_STATUS_BAD_DESC;
        }
        status = npu_inline_matrix_tensor(
            &desc->c, c_ref, c_dtype, zero_region,
            row_bytes_c, (uint32_t)zero_region, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        desc->k = 0u;
        desc->batch_count = 1u;
        desc->round_mode = NPU_ROUND_NEAREST_EVEN;
        desc->overflow_mode = NPU_OVERFLOW_SATURATE;
        meta->matrix_last_tile_valid_m =
            npu_inline_tail(desc->m, limits->mt);
        meta->matrix_last_tile_valid_n =
            npu_inline_tail(desc->n, limits->nt);
        meta->matrix_last_tile_valid_k = 0u;
        meta->matrix_c_pack_format =
            npu_inline_pack_format(c_dtype, 0);
        return NPU_STATUS_SUCCESS;
    }
    if (!npu_inline_dtype_valid(a_dtype) ||
        !npu_inline_dtype_valid(b_dtype) ||
        !npu_inline_dtype_valid(c_dtype) ||
        !((a_dtype == NPU_DTYPE_INT8 &&
           b_dtype == NPU_DTYPE_INT8) ||
          (a_dtype == NPU_DTYPE_INT16 &&
           b_dtype == NPU_DTYPE_INT16)) ||
        !npu_inline_row_bytes(a_dtype, desc->k, &row_bytes_a) ||
        !npu_inline_row_bytes(b_dtype, desc->n, &row_bytes_b) ||
        !npu_inline_row_bytes(c_dtype, desc->n, &row_bytes_c)) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }

    if (!npu_inline_mul_u64(
            row_bytes_a, desc->m, &region_a) ||
        !npu_inline_mul_u64(
            row_bytes_c, desc->m, &region_c) ||
        region_a > UINT32_MAX ||
        region_c > UINT32_MAX) {
        return NPU_STATUS_BAD_SHAPE;
    }
    batch_stride_a = (uint32_t)region_a;
    batch_stride_c = (uint32_t)region_c;
    elements_b =
        (uint64_t)((desc->k + limits->kt - 1u) / limits->kt) *
        ((desc->n + limits->nt - 1u) / limits->nt) *
        limits->kt * limits->nt;
    if (!npu_inline_storage_bytes(b_dtype, elements_b, &region_b) ||
        region_b > UINT32_MAX ||
        !npu_inline_mul_u64(batch_stride_a, desc->batch_count,
                            &region_a) ||
        !npu_inline_mul_u64(batch_stride_c, desc->batch_count,
                            &region_c) ||
        region_a > UINT32_MAX || region_c > UINT32_MAX) {
        return NPU_STATUS_BAD_SHAPE;
    }
    batch_stride_b = (uint32_t)region_b;
    if (!npu_inline_mul_u64(
            region_b, desc->batch_count, &region_b)) {
        return NPU_STATUS_BAD_SHAPE;
    }

    status = npu_inline_matrix_tensor(
        &desc->a, a_ref, a_dtype, region_a, row_bytes_a,
        batch_stride_a, limits);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    status = npu_inline_matrix_tensor(
        &desc->b, b_ref, b_dtype, region_b, row_bytes_b,
        batch_stride_b, limits);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    status = npu_inline_matrix_tensor(
        &desc->c, c_ref, c_dtype, region_c, row_bytes_c,
        batch_stride_c, limits);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }

    desc->b_tiled = 1u;
    desc->final_output =
        (uint8_t)(cmd->opcode == NPU_MATRIX_GEMM ||
                  cmd->opcode == NPU_MATRIX_BMM);
    desc->overflow_mode = NPU_OVERFLOW_SATURATE;
    desc->round_mode = NPU_ROUND_NEAREST_EVEN;
    if (cmd->opcode == NPU_MATRIX_GEMM_ACCUM ||
        cmd->opcode == NPU_MATRIX_GEMM_ACCUM_HOLD) {
        if (c_dtype != NPU_DTYPE_INT32 || bias_ref != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->accum_from_src2 = 1u;
        desc->src2 = desc->c;
        desc->final_output = 0u;
    }
    if (cmd->opcode == NPU_MATRIX_GEMM_ZERO ||
        cmd->opcode == NPU_MATRIX_GEMM_ZERO_LOCAL) {
        if (c_dtype != NPU_DTYPE_INT32 || bias_ref != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->final_output = 0u;
    }
    if (bias_ref != 0u) {
        if (cmd->opcode != NPU_MATRIX_GEMM) {
            return NPU_STATUS_BAD_DESC;
        }
        status = npu_inline_resolve_lref(
            bias_ref, 6u, limits, &bias_address);
        bias_bytes = (uint64_t)desc->n * 4u;
        if (status != NPU_STATUS_SUCCESS ||
            !npu_inline_address_in_range(
                NPU_SPACE_L1, bias_address, bias_bytes, limits)) {
            return NPU_STATUS_ADDR_FAULT;
        }
        desc->bias_enable = 1u;
        desc->bias_addr = bias_address;
        desc->bias_count = desc->n;
        desc->bias_stride_bytes = 4u;
    }
    if (c_dtype != NPU_DTYPE_INT32) {
        desc->requant_enable = 1u;
        desc->inline_requant_enable = 1u;
        desc->inline_requant_multiplier = 1u;
        desc->inline_requant_shift = (int8_t)requant_shift;
    } else if (requant_shift != 0u) {
        return NPU_STATUS_BAD_DESC;
    }

    meta->matrix_last_tile_valid_m =
        npu_inline_tail(desc->m, limits->mt);
    meta->matrix_last_tile_valid_n =
        npu_inline_tail(desc->n, limits->nt);
    meta->matrix_last_tile_valid_k =
        npu_inline_tail(desc->k, limits->kt);
    meta->matrix_a_pack_format =
        npu_inline_pack_format(a_dtype, 0);
    meta->matrix_b_pack_format =
        npu_inline_pack_format(b_dtype, 1);
    meta->matrix_c_pack_format =
        npu_inline_pack_format(c_dtype, 0);
    meta->matrix_requant_mode =
        desc->inline_requant_enable != 0u ? 3u : 0u;
    return NPU_STATUS_SUCCESS;
}

static uint32_t npu_inline_vector_row_stride(npu_dtype_t dtype,
                                             uint32_t length,
                                             npu_broadcast_t broadcast)
{
    uint32_t bytes = 0u;

    if (broadcast == NPU_BROADCAST_SCALAR ||
        broadcast == NPU_BROADCAST_FEATURE) {
        return 0u;
    }
    if (broadcast == NPU_BROADCAST_ROW) {
        return npu_inline_dtype_bytes(dtype);
    }
    if (!npu_inline_row_bytes(dtype, length, &bytes)) {
        return 0u;
    }
    return bytes;
}

static void npu_inline_vector_tensor(npu_tensor_t *tensor,
                                     uint32_t reference,
                                     npu_dtype_t dtype,
                                     uint32_t rows,
                                     uint32_t length,
                                     npu_broadcast_t broadcast)
{
    uint32_t row_stride =
        npu_inline_vector_row_stride(dtype, length, broadcast);
    uint64_t address = (uint64_t)reference << 4u;
    uint64_t region_bytes;
    uint64_t elements;

    if (broadcast == NPU_BROADCAST_SCALAR) {
        elements = 1u;
    } else if (broadcast == NPU_BROADCAST_ROW) {
        elements = rows;
    } else if (broadcast == NPU_BROADCAST_FEATURE) {
        elements = length;
    } else {
        elements = (uint64_t)rows * length;
    }
    if (dtype == NPU_DTYPE_INT4 &&
        broadcast == NPU_BROADCAST_NONE) {
        region_bytes = (uint64_t)rows * ((length + 1u) / 2u);
    } else if (dtype == NPU_DTYPE_INT4 &&
               broadcast == NPU_BROADCAST_ROW) {
        region_bytes = rows;
    } else if (!npu_inline_storage_bytes(dtype, elements, &region_bytes)) {
        region_bytes = 0u;
    }
    npu_inline_tensor_init(
        tensor, NPU_SPACE_L1, dtype, address, region_bytes,
        row_stride, npu_inline_dtype_bytes(dtype), 0u);
}

static npu_status_t npu_inline_decode_vector(
    const npu_cmd_t *cmd,
    const npu_wire_limits_t *limits,
    npu_task_request_t *request,
    npu_wire_meta_t *meta)
{
    npu_vector_desc_t *desc = &request->desc.vector;
    uint32_t src0_ref = (uint32_t)npu_inline_bits(cmd, 64u, 16u);
    uint32_t src1_raw = (uint32_t)npu_inline_bits(cmd, 48u, 16u);
    uint32_t src2_raw = (uint32_t)npu_inline_bits(cmd, 32u, 16u);
    uint32_t dst_ref = (uint32_t)npu_inline_bits(cmd, 16u, 16u);
    npu_dtype_t source_dtype = cmd->inline_dtype;
    npu_dtype_t destination_dtype = source_dtype;
    uint64_t region;

    (void)meta;
    memset(desc, 0, sizeof(*desc));
    if (!npu_inline_dtype_valid(source_dtype)) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    desc->rows = (uint32_t)npu_inline_bits(cmd, 11u, 5u) + 1u;
    desc->length = (uint32_t)npu_inline_bits(cmd, 6u, 5u) + 1u;
    desc->valid_length = desc->length;
    desc->broadcast0 =
        (npu_broadcast_t)npu_inline_bits(cmd, 4u, 2u);
    desc->broadcast1 =
        (npu_broadcast_t)npu_inline_bits(cmd, 2u, 2u);
    if (cmd->opcode == NPU_VECTOR_ADD) {
        desc->broadcast2 = NPU_BROADCAST_NONE;
        desc->overflow_mode =
            (npu_overflow_mode_t)npu_inline_bits(cmd, 0u, 2u);
        if (desc->overflow_mode != NPU_OVERFLOW_SATURATE &&
            desc->overflow_mode != NPU_OVERFLOW_WRAP) {
            return NPU_STATUS_BAD_DESC;
        }
    } else {
        desc->broadcast2 =
            (npu_broadcast_t)npu_inline_bits(cmd, 0u, 2u);
        desc->overflow_mode = NPU_OVERFLOW_SATURATE;
    }
    desc->src0_scale_bits = UINT32_C(0x3f800000);
    desc->src1_scale_bits = UINT32_C(0x3f800000);
    desc->src2_scale_bits = UINT32_C(0x3f800000);
    desc->dst_scale_bits = UINT32_C(0x3f800000);

    if (cmd->opcode != NPU_VECTOR_FMA &&
        cmd->opcode != NPU_VECTOR_CMP &&
        cmd->opcode != NPU_VECTOR_SELECT &&
        cmd->opcode != NPU_VECTOR_CLAMP &&
        src2_raw != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (cmd->opcode == NPU_VECTOR_RELU &&
        (src1_raw != 0u ||
         desc->broadcast1 != NPU_BROADCAST_NONE ||
         desc->broadcast2 != NPU_BROADCAST_NONE)) {
        return NPU_STATUS_BAD_DESC;
    }
    if ((cmd->opcode == NPU_VECTOR_CMP ||
         cmd->opcode == NPU_VECTOR_SELECT) &&
        desc->broadcast2 != NPU_BROADCAST_NONE) {
        return NPU_STATUS_BAD_DESC;
    }
    if (cmd->opcode == NPU_VECTOR_CLAMP &&
        (desc->broadcast1 != NPU_BROADCAST_NONE ||
         desc->broadcast2 != NPU_BROADCAST_NONE)) {
        return NPU_STATUS_BAD_DESC;
    }

    if (cmd->opcode == NPU_VECTOR_MUL ||
        cmd->opcode == NPU_VECTOR_FMA) {
        destination_dtype = NPU_DTYPE_INT32;
    } else if (cmd->opcode == NPU_VECTOR_CMP) {
        destination_dtype = NPU_DTYPE_INT8;
        desc->compare_mode =
            (npu_compare_t)((src2_raw >> 13u) & 0x07u);
        if (desc->compare_mode > NPU_COMPARE_GE ||
            (src2_raw & 0x1fffu) != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        src2_raw = 0u;
    } else if (cmd->opcode == NPU_VECTOR_CLAMP) {
        desc->scalar0 = npu_inline_sign_extend(src1_raw, 16u);
        desc->scalar1 = npu_inline_sign_extend(src2_raw, 16u);
        desc->clamp_min = desc->scalar0;
        desc->clamp_max = desc->scalar1;
        src1_raw = 0u;
        src2_raw = 0u;
    }

    npu_inline_vector_tensor(
        &desc->src0, src0_ref, source_dtype, desc->rows,
        desc->length, desc->broadcast0);
    npu_inline_vector_tensor(
        &desc->src1, src1_raw, source_dtype, desc->rows,
        desc->length, desc->broadcast1);
    npu_inline_vector_tensor(
        &desc->src2, src2_raw,
        cmd->opcode == NPU_VECTOR_FMA ? NPU_DTYPE_INT32
                                      : source_dtype,
        desc->rows, desc->length, desc->broadcast2);
    npu_inline_vector_tensor(
        &desc->dst, dst_ref, destination_dtype, desc->rows,
        desc->length, NPU_BROADCAST_NONE);

    if (cmd->opcode == NPU_VECTOR_SELECT) {
        desc->mask_enable = 1u;
        desc->mask_false_keep_dst = 0u;
        npu_inline_vector_tensor(
            &desc->mask, src2_raw, NPU_DTYPE_INT8, desc->rows,
            desc->length, NPU_BROADCAST_NONE);
        desc->src2.addr = 0u;
        desc->src2.region_bytes = 0u;
    }

    if (!npu_inline_address_in_range(
            NPU_SPACE_L1, desc->src0.addr,
            desc->src0.region_bytes, limits) ||
        !npu_inline_address_in_range(
            NPU_SPACE_L1, desc->dst.addr,
            desc->dst.region_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    region = desc->src1.region_bytes;
    if (region != 0u &&
        !npu_inline_address_in_range(
            NPU_SPACE_L1, desc->src1.addr, region, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    region = desc->src2.region_bytes;
    if (region != 0u &&
        !npu_inline_address_in_range(
            NPU_SPACE_L1, desc->src2.addr, region, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    if (desc->mask_enable != 0u &&
        !npu_inline_address_in_range(
            NPU_SPACE_L1, desc->mask.addr,
            desc->mask.region_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_complex_tensor(
    npu_tensor_t *tensor,
    uint32_t reference,
    npu_dtype_t dtype,
    uint32_t rows,
    uint32_t length,
    npu_broadcast_t broadcast,
    const npu_wire_limits_t *limits)
{
    uint64_t address = (uint64_t)reference << 4u;
    uint64_t region_bytes;
    uint32_t row_bytes;
    uint64_t elements;

    if (!npu_inline_row_bytes(dtype, length, &row_bytes)) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    if (broadcast == NPU_BROADCAST_SCALAR) {
        elements = 1u;
        row_bytes = 0u;
    } else if (broadcast == NPU_BROADCAST_ROW) {
        elements = rows;
        row_bytes = npu_inline_dtype_bytes(dtype);
    } else if (broadcast == NPU_BROADCAST_FEATURE) {
        elements = length;
        row_bytes = 0u;
    } else {
        elements = (uint64_t)rows * length;
    }
    if (broadcast == NPU_BROADCAST_NONE &&
        dtype == NPU_DTYPE_INT4) {
        region_bytes = (uint64_t)rows * row_bytes;
    } else if (!npu_inline_storage_bytes(dtype, elements, &region_bytes)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    if (
        !npu_inline_address_in_range(
            NPU_SPACE_L1, address, region_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    npu_inline_tensor_init(
        tensor, NPU_SPACE_L1, dtype, address, region_bytes,
        row_bytes, npu_inline_dtype_bytes(dtype), 0u);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_complex_fp32_tensor(
    npu_tensor_t *tensor,
    uint32_t reference,
    uint32_t rows,
    uint32_t length,
    const npu_wire_limits_t *limits)
{
    uint64_t address = (uint64_t)reference << 4u;
    uint32_t row_bytes = ((length + 1u) / 2u) * 8u;
    uint64_t region_bytes = (uint64_t)rows * row_bytes;

    if (!npu_inline_address_in_range(
            NPU_SPACE_L1, address, region_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    npu_inline_tensor_init(
        tensor, NPU_SPACE_L1, NPU_DTYPE_INT32, address, region_bytes,
        row_bytes, 4u, 0u);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_complex_mixed_fma_tensor(
    npu_tensor_t *tensor,
    uint32_t reference,
    npu_dtype_t dtype,
    uint32_t rows,
    uint32_t length,
    const npu_wire_limits_t *limits)
{
    uint64_t address = (uint64_t)reference << 4u;
    uint32_t row_bytes = dtype == NPU_DTYPE_INT16
        ? ((length + 7u) / 8u) * 16u
        : ((length + 1u) / 2u) * 8u;
    uint64_t region_bytes = (uint64_t)rows * row_bytes;

    if (!npu_inline_address_in_range(
            NPU_SPACE_L1, address, region_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    npu_inline_tensor_init(
        tensor, NPU_SPACE_L1, dtype, address, region_bytes,
        row_bytes, dtype == NPU_DTYPE_INT16 ? 2u : 4u, 0u);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_complex_fp32_reduce_tensor(
    npu_tensor_t *tensor,
    uint32_t reference,
    uint32_t rows,
    uint32_t length,
    const npu_wire_limits_t *limits)
{
    uint64_t address = (uint64_t)reference << 4u;
    uint32_t row_bytes = ((length + 1u) / 2u) * 8u;
    uint64_t region_bytes;

    if (row_bytes < 64u) {
        row_bytes = 64u;
    }
    region_bytes = (uint64_t)rows * row_bytes;
    if (!npu_inline_address_in_range(
            NPU_SPACE_L1, address, region_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    npu_inline_tensor_init(
        tensor, NPU_SPACE_L1, NPU_DTYPE_INT32, address, region_bytes,
        row_bytes, 4u, 0u);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_complex_matrix_compact_a_tensor(
    npu_tensor_t *tensor,
    uint32_t reference,
    uint32_t length,
    const npu_wire_limits_t *limits)
{
    uint64_t address = (uint64_t)reference << 4u;
    uint32_t row_bytes = ((length + 3u) / 4u) * 8u;

    if (!npu_inline_address_in_range(
            NPU_SPACE_L1, address, row_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    npu_inline_tensor_init(
        tensor, NPU_SPACE_L1, NPU_DTYPE_INT8, address, row_bytes,
        row_bytes, 1u, 0u);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_complex_fp_sum_destination(
    npu_tensor_t *tensor,
    uint32_t reference,
    npu_dtype_t dtype,
    uint32_t rows,
    const npu_wire_limits_t *limits)
{
    uint64_t address = (uint64_t)reference << 4u;
    uint64_t region_bytes = (uint64_t)rows * 8u;

    if (!npu_inline_address_in_range(
            NPU_SPACE_L1, address, region_bytes, limits)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    npu_inline_tensor_init(
        tensor, NPU_SPACE_L1, dtype, address, region_bytes,
        8u, dtype == NPU_DTYPE_INT16 ? 2u : 4u, 0u);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_inline_decode_complex(
    const npu_cmd_t *cmd,
    const npu_wire_limits_t *limits,
    npu_task_request_t *request,
    npu_wire_meta_t *meta)
{
    npu_complex_desc_t *desc = &request->desc.complex;
    uint32_t src_ref = (uint32_t)npu_inline_bits(cmd, 64u, 16u);
    uint32_t aux_ref = (uint32_t)npu_inline_bits(cmd, 48u, 16u);
    uint32_t dst_ref = (uint32_t)npu_inline_bits(cmd, 32u, 16u);
    uint32_t meta_bits = (uint32_t)npu_inline_bits(cmd, 0u, 19u);
    npu_dtype_t source_dtype = cmd->inline_dtype;
    npu_dtype_t destination_dtype = source_dtype;
    uint32_t parameter_row_bytes;
    uint64_t beta_address;
    uint64_t beta_offset;
    int raw_fp32_norm;
    npu_status_t status;

    memset(desc, 0, sizeof(*desc));
    if (!npu_inline_dtype_valid(source_dtype) ||
        source_dtype == NPU_DTYPE_INT4) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    desc->rows = (uint32_t)npu_inline_bits(cmd, 27u, 5u) + 1u;
    desc->length = (uint32_t)npu_inline_bits(cmd, 19u, 8u) + 1u;
    desc->valid_length = desc->length;
    desc->round_mode = NPU_ROUND_NEAREST_EVEN;
    desc->overflow_mode = NPU_OVERFLOW_SATURATE;
    desc->scale_mode = NPU_SCALE_PER_TENSOR;
    desc->strict_numeric =
        (uint8_t)((cmd->header_flags >> 2u) & 0x01u);
    status = (cmd->opcode == NPU_COMPLEX_MIXED_FMA ||
              cmd->opcode == NPU_COMPLEX_I2F ||
              (source_dtype == NPU_DTYPE_INT16 &&
               (cmd->opcode == NPU_COMPLEX_FP32_ADD ||
                cmd->opcode == NPU_COMPLEX_FP32_SUM ||
                cmd->opcode == NPU_COMPLEX_FP32_MAC)))
        ? npu_inline_complex_mixed_fma_tensor(
              &desc->src0, src_ref, source_dtype,
              desc->rows, desc->length, limits)
        : cmd->opcode == NPU_COMPLEX_FP32_REDUCE_MAC
        ? npu_inline_complex_fp32_reduce_tensor(
              &desc->src0, src_ref, desc->rows, desc->length, limits)
        : (cmd->opcode == NPU_COMPLEX_FP32_ADD ||
              cmd->opcode == NPU_COMPLEX_FP32_SUM ||
              cmd->opcode == NPU_COMPLEX_FP32_MAC ||
              cmd->opcode == NPU_COMPLEX_FP32_MUL_SCALE ||
              cmd->opcode == NPU_COMPLEX_FP32_REQUANTIZE)
        ? npu_inline_complex_fp32_tensor(
              &desc->src0, src_ref, desc->rows, desc->length, limits)
        : npu_inline_complex_tensor(
              &desc->src0, src_ref, source_dtype, desc->rows,
              desc->length, NPU_BROADCAST_NONE, limits);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }

    if (cmd->opcode == NPU_COMPLEX_ACT) {
        if ((meta_bits & 0x01u) != 0u) {
            desc->quantized_activation = 1u;
            desc->scale_mode = NPU_SCALE_NONE;
            desc->function =
                (npu_function_t)((meta_bits >> 1u) & 0x03u);
            if ((meta_bits & 0x08u) != 0u) {
                if (desc->function != NPU_FUNC_SILU) {
                    return NPU_STATUS_BAD_DESC;
                }
                desc->function = NPU_FUNC_SILU_STREAM;
            }
            desc->quant_params_addr =
                (uint64_t)(((meta_bits >> 3u) & 0xffffu) & ~3u) << 4u;
            if ((meta_bits & 0x10u) != 0u ||
                !npu_inline_address_in_range(
                    NPU_SPACE_L1, desc->quant_params_addr,
                    NPU_QACT_PARAMS_BYTES, limits)) {
                return NPU_STATUS_ADDR_FAULT;
            }
        } else {
            desc->function =
                (npu_function_t)((meta_bits >> 17u) & 0x03u);
            desc->src0_scale =
                npu_inline_pow2_scale((meta_bits >> 13u) & 0x0fu);
            desc->dst_scale =
                npu_inline_pow2_scale((meta_bits >> 9u) & 0x0fu);
            destination_dtype =
                (npu_dtype_t)((meta_bits >> 7u) & 0x03u);
            if (((meta_bits >> 5u) & 0x03u) == 0u) {
                desc->input_clip_min = -16.0f;
                desc->input_clip_max = 16.0f;
            } else if (((meta_bits >> 5u) & 0x03u) == 1u) {
                desc->input_clip_min = -8.0f;
                desc->input_clip_max = 8.0f;
            } else if (((meta_bits >> 5u) & 0x03u) == 2u) {
                desc->input_clip_min = -4.0f;
                desc->input_clip_max = 4.0f;
            } else {
                desc->input_clip_min = -2.0f;
                desc->input_clip_max = 2.0f;
            }
            desc->fp32_src0_i32 = (uint8_t)((meta_bits >> 1u) & 1u);
            if ((meta_bits & 0x1du) != 0u ||
                (desc->fp32_src0_i32 != 0u &&
                 (desc->function != NPU_FUNC_SILU ||
                  desc->src0.dtype != NPU_DTYPE_INT32 ||
                  destination_dtype != NPU_DTYPE_INT32 ||
                  desc->src0_scale != 1.0f || desc->dst_scale != 1.0f))) {
                return NPU_STATUS_BAD_DESC;
            }
            if (desc->fp32_src0_i32 != 0u) {
                desc->input_clip_min = -0x1.fffffep127f;
                desc->input_clip_max = 0x1.fffffep127f;
            }
        }
    } else if (cmd->opcode == NPU_COMPLEX_SOFTMAX) {
        desc->function = NPU_FUNC_SOFTMAX;
        desc->scratch_request_elems = desc->length;
        desc->input_clip_min = -16.0f;
        desc->input_clip_max = 16.0f;
        if ((meta_bits & 0x01u) != 0u) {
            desc->quantized_softmax = 1u;
            desc->slice_role = (uint8_t)((meta_bits >> 1u) & 0x07u);
            desc->scale_mode = NPU_SCALE_NONE;
            desc->quant_params_addr =
                (uint64_t)(((meta_bits >> 3u) & 0xffffu) & ~3u) << 4u;
            if ((meta_bits & 0x10u) != 0u || aux_ref != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
            if ((desc->quant_params_addr & 63u) != 0u ||
                !npu_inline_address_in_range(
                    NPU_SPACE_L1, desc->quant_params_addr,
                    NPU_QSOFTMAX_PARAMS_BYTES, limits)) {
                return NPU_STATUS_ADDR_FAULT;
            }
        } else {
            desc->mask_mode =
                (npu_mask_mode_t)((meta_bits >> 17u) & 0x03u);
            desc->all_mask_mode =
                (npu_all_mask_mode_t)((meta_bits >> 16u) & 0x01u);
            desc->src0_scale =
                npu_inline_pow2_scale((meta_bits >> 12u) & 0x0fu);
            desc->dst_scale =
                npu_inline_pow2_scale((meta_bits >> 8u) & 0x0fu);
            destination_dtype =
                (npu_dtype_t)((meta_bits >> 6u) & 0x03u);
            if ((meta_bits & 0x3fu) != 0u ||
                desc->mask_mode == NPU_MASK_CAUSAL) {
                return NPU_STATUS_BAD_DESC;
            }
            if (desc->mask_mode == NPU_MASK_BOOLEAN) {
                status = npu_inline_complex_tensor(
                    &desc->mask, aux_ref, NPU_DTYPE_INT8,
                    desc->rows, desc->length, NPU_BROADCAST_NONE,
                    limits);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            } else if (desc->mask_mode == NPU_MASK_VALID_LENGTH) {
                status = npu_inline_complex_tensor(
                    &desc->valid_lengths, aux_ref, NPU_DTYPE_INT32,
                    desc->rows, 1u, NPU_BROADCAST_NONE, limits);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            } else if (desc->mask_mode != NPU_MASK_NONE) {
                return NPU_STATUS_BAD_DESC;
            }
        }
    } else if (cmd->opcode == NPU_COMPLEX_NORM) {
        desc->function =
            ((meta_bits >> 18u) & 0x01u) != 0u
                ? NPU_FUNC_RMSNORM
                : NPU_FUNC_LAYERNORM;
        desc->scratch_request_elems = desc->length;
        if ((meta_bits & 0x01u) != 0u) {
            desc->quantized_norm = 1u;
            desc->slice_role = (uint8_t)((meta_bits >> 1u) & 0x07u);
            desc->scale_mode = NPU_SCALE_NONE;
            destination_dtype = source_dtype;
            desc->quant_params_addr =
                (uint64_t)(((meta_bits >> 2u) & 0xffffu) & ~3u) << 4u;
            if ((desc->quant_params_addr & 63u) != 0u ||
                !npu_inline_address_in_range(
                    NPU_SPACE_L1, desc->quant_params_addr,
                    NPU_QNORM_PARAMS_BYTES, limits)) {
                return NPU_STATUS_ADDR_FAULT;
            }
        } else {
            /* bit 1 is reserved by non-qparam NORM for raw binary32 bits in
             * INT32 containers. Bit 0 remains the qparam/slice selector. */
            raw_fp32_norm = (meta_bits & 0x03u) == 0x02u;
            desc->epsilon =
                npu_inline_epsilon((meta_bits >> 16u) & 0x03u);
            desc->src0_scale =
                npu_inline_pow2_scale((meta_bits >> 12u) & 0x0fu);
            desc->src1_scale =
                npu_inline_pow2_scale((meta_bits >> 8u) & 0x0fu);
            desc->src2_scale =
                ((meta_bits >> 18u) & 0x01u) != 0u
                    ? 0.0f : desc->src1_scale;
            desc->dst_scale =
                npu_inline_pow2_scale((meta_bits >> 4u) & 0x0fu);
            destination_dtype =
                (npu_dtype_t)((meta_bits >> 2u) & 0x03u);
            if (raw_fp32_norm) {
                desc->slice_role = (uint8_t)((meta_bits >> 4u) & 0x07u);
                if (source_dtype != NPU_DTYPE_INT32 ||
                    destination_dtype != NPU_DTYPE_INT32 ||
                    desc->function != NPU_FUNC_RMSNORM ||
                    (meta_bits & UINT32_C(0x0ff80)) != 0u ||
                    (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE &&
                     desc->slice_role != NPU_COMPLEX_SLICE_REDUCE0_PARTIAL &&
                     desc->slice_role != NPU_COMPLEX_SLICE_REDUCE0_FINAL &&
                     desc->slice_role != NPU_COMPLEX_SLICE_OUTPUT_PARTIAL &&
                     desc->slice_role != NPU_COMPLEX_SLICE_OUTPUT_FINAL)) {
                    return NPU_STATUS_BAD_DESC;
                }
                /* Raw RMSNorm reuses [6:4] for the slice role.  It is not
                 * a destination-scale exponent in this ABI. */
                desc->dst_scale = 1.0f;
                desc->fp32_src0_i32 = 1u;
            } else if ((meta_bits & 0x03u) != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
        }
        status = npu_inline_complex_tensor(
            &desc->src1, aux_ref, source_dtype, 1u,
            desc->length, NPU_BROADCAST_FEATURE, limits);
        if (status != NPU_STATUS_SUCCESS ||
            !npu_inline_row_bytes(source_dtype, desc->length,
                                  &parameter_row_bytes)) {
            return NPU_STATUS_ADDR_FAULT;
        }
        if (desc->function == NPU_FUNC_LAYERNORM) {
            beta_offset =
                npu_inline_align_up_u64(parameter_row_bytes, 64u);
            if (beta_offset == UINT64_MAX ||
                !npu_inline_add_u64(
                    desc->src1.addr, beta_offset, &beta_address) ||
                !npu_inline_address_in_range(
                    NPU_SPACE_L1, beta_address,
                    parameter_row_bytes, limits)) {
                return NPU_STATUS_ADDR_FAULT;
            }
            npu_inline_tensor_init(
                &desc->src2, NPU_SPACE_L1, source_dtype,
                beta_address, parameter_row_bytes, 0u,
                npu_inline_dtype_bytes(source_dtype), 0u);
            desc->beta_enable = 1u;
        }
    } else if (cmd->opcode == NPU_COMPLEX_ROPE) {
        if (source_dtype != NPU_DTYPE_INT16 ||
            (desc->length & 1u) != 0u || meta_bits != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function = NPU_FUNC_ROPE;
        desc->scale_mode = NPU_SCALE_NONE;
        status = npu_inline_complex_tensor(
            &desc->src1, aux_ref, NPU_DTYPE_INT16, desc->rows,
            desc->length, NPU_BROADCAST_NONE, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    } else if (cmd->opcode == NPU_COMPLEX_STAT) {
        uint32_t stats_mode = (meta_bits >> 17u) & 0x03u;

        desc->slice_role = (uint8_t)((meta_bits >> 14u) & 0x07u);
        if ((meta_bits & 0x3fffu) != 0u || stats_mode > 2u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function =
            (npu_function_t)(NPU_FUNC_STAT_SUM + stats_mode);
        desc->stats_mode = 0u;
        desc->scale_mode = NPU_SCALE_NONE;
        desc->overflow_mode = NPU_OVERFLOW_SATURATE;
        destination_dtype = NPU_DTYPE_INT32;
    } else if (cmd->opcode == NPU_COMPLEX_ARGMAX) {
        desc->slice_role = (uint8_t)((meta_bits >> 14u) & 0x07u);
        desc->fp32_argmax_input = (uint8_t)((meta_bits >> 13u) & 1u);
        desc->matrix_tiled_c_input = (uint8_t)((meta_bits >> 12u) & 1u);
        if (aux_ref != 0u || (meta_bits & 0x60fffu) != 0u ||
            desc->slice_role > NPU_COMPLEX_SLICE_REDUCE0_FINAL ||
            (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE &&
             desc->rows != 1u) ||
            (desc->fp32_argmax_input != 0u &&
             source_dtype != NPU_DTYPE_INT32) ||
            (desc->matrix_tiled_c_input != 0u &&
             ((source_dtype != NPU_DTYPE_INT8 && source_dtype != NPU_DTYPE_INT16) ||
              desc->rows != 1u))) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->matrix_tiled_c_input != 0u) {
            uint32_t bytes = source_dtype == NPU_DTYPE_INT16 ? 2u : 1u;
            uint64_t last = (uint64_t)src_ref * 16u +
                (uint64_t)((desc->length - 1u) / 16u) * 64u +
                (uint64_t)((desc->length - 1u) % 16u) * bytes;
            if (!npu_inline_address_in_range(
                    NPU_SPACE_L1, last, bytes, limits)) {
                return NPU_STATUS_ADDR_FAULT;
            }
        }
        desc->function = NPU_FUNC_ARGMAX;
        desc->scale_mode = NPU_SCALE_NONE;
        desc->overflow_mode = NPU_OVERFLOW_SATURATE;
        destination_dtype = NPU_DTYPE_INT32;
    } else if (cmd->opcode == NPU_COMPLEX_REQUANTIZE) {
        desc->function = NPU_FUNC_REQUANTIZE;
        desc->quantized_requant = 1u;
        desc->matrix_compact_a = (uint8_t)((meta_bits >> 3u) & 1u);
        desc->scale_mode = NPU_SCALE_NONE;
        destination_dtype = (npu_dtype_t)((meta_bits >> 1u) & 0x03u);
        desc->quant_params_addr =
            (uint64_t)((meta_bits >> 3u) & 0xfffeu) << 4u;
        if ((meta_bits & 0x01u) == 0u ||
            (source_dtype != NPU_DTYPE_INT8 &&
             source_dtype != NPU_DTYPE_INT16 &&
             source_dtype != NPU_DTYPE_INT32) ||
            (destination_dtype != NPU_DTYPE_INT4 &&
             destination_dtype != NPU_DTYPE_INT8 &&
             destination_dtype != NPU_DTYPE_INT16) ||
            aux_ref != 0u ||
            (meta_bits & 0x10u) != 0u ||
            (desc->matrix_compact_a != 0u &&
             (desc->rows != 1u ||
              destination_dtype != NPU_DTYPE_INT8)) ||
            (desc->quant_params_addr & 63u) != 0u ||
            !npu_inline_address_in_range(
                NPU_SPACE_L1, desc->quant_params_addr,
                NPU_QREQUANT_PARAMS_BYTES, limits)) {
            return NPU_STATUS_BAD_DESC;
        }
    } else if (cmd->opcode == NPU_COMPLEX_I2F) {
        if ((source_dtype != NPU_DTYPE_INT16 &&
             source_dtype != NPU_DTYPE_INT32) || aux_ref != 0u ||
            (meta_bits & ~UINT32_C(0x3f)) != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function = NPU_FUNC_I2F;
        desc->scale_mode = NPU_SCALE_NONE;
        if ((meta_bits & UINT32_C(0x20)) != 0u) {
            desc->mixed_output_fixed = 1u;
            desc->mixed_output_fraction_bits =
                (uint8_t)(meta_bits & 0x1fu);
        } else {
            desc->mixed_input_fixed = 1u;
            desc->mixed_input_fraction_bits =
                (uint8_t)(meta_bits & 0x1fu);
        }
        destination_dtype = source_dtype;
    } else if (cmd->opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV) {
        const uint8_t online_mode = (uint8_t)((meta_bits >> 17u) & 0x03u);
        const uint8_t online_int16 = source_dtype == NPU_DTYPE_INT16;
        const uint32_t score_exp_raw = (meta_bits >> 7u) & 0x0fu;
        const uint32_t value_exp_raw = (meta_bits >> 11u) & 0x3fu;
        const uint32_t valid_length = online_int16
            ? (meta_bits & 0x7fu) + 1u
            : ((meta_bits & 0x7fu) == 0u
                   ? desc->length : (meta_bits & 0x7fu));
        const uint64_t values_bytes = (uint64_t)desc->length *
            NPU_ONLINE_SOFTMAX_PV_LANES * (online_int16 ? 2u : 4u);
        const uint64_t state_address = (uint64_t)dst_ref << 4u;
        if ((source_dtype != NPU_DTYPE_INT16 &&
             source_dtype != NPU_DTYPE_INT32) ||
            online_mode > NPU_ONLINE_SOFTMAX_PV_FINAL ||
            (online_int16
                 ? (valid_length == 0u || valid_length > desc->length)
                 : ((meta_bits & 0x1ff80u) != 0u ||
                    valid_length == 0u || valid_length > desc->length)) ||
            desc->rows != 1u ||
            desc->length > 128u || (state_address & 63u) != 0u ||
            !npu_inline_address_in_range(
                NPU_SPACE_L1, state_address,
                NPU_ONLINE_SOFTMAX_PV_STATE_BYTES, limits) ||
            !npu_inline_address_in_range(
                NPU_SPACE_L1, (uint64_t)aux_ref << 4u, values_bytes,
                limits)) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function = NPU_FUNC_ONLINE_SOFTMAX_PV;
        desc->scale_mode = NPU_SCALE_NONE;
        desc->stats_mode = online_mode;
        desc->online_int16 = online_int16;
        desc->valid_length = valid_length;
        desc->online_score_exponent = online_int16
            ? (int8_t)npu_inline_sign_extend(score_exp_raw, 4u) : 0;
        desc->online_value_exponent = online_int16
            ? (int8_t)npu_inline_sign_extend(value_exp_raw, 6u) : 0;
        desc->src0_scale = online_int16
            ? npu_inline_pow2_scale(score_exp_raw) : 0.0f;
        desc->src1_scale = online_int16
            ? ldexpf(1.0f, desc->online_value_exponent) : 0.0f;
        if (online_int16) {
            status = npu_inline_complex_mixed_fma_tensor(
                &desc->src0, src_ref, NPU_DTYPE_INT16,
                desc->rows, desc->length, limits);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        npu_inline_tensor_init(&desc->src1, NPU_SPACE_L1,
                               online_int16 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT32,
                               (uint64_t)aux_ref << 4u, values_bytes,
                               online_int16
                                   ? NPU_ONLINE_SOFTMAX_PV_LANES * 2u
                                   : NPU_ONLINE_SOFTMAX_PV_LANES * 4u,
                               online_int16 ? 2u : 4u, 0u);
        npu_inline_tensor_init(&desc->dst, NPU_SPACE_L1, NPU_DTYPE_INT32,
                               state_address,
                               NPU_ONLINE_SOFTMAX_PV_STATE_BYTES, 4u, 4u, 0u);
        destination_dtype = NPU_DTYPE_INT32;
    } else if (cmd->opcode == NPU_COMPLEX_MIXED_FMA) {
        if ((source_dtype != NPU_DTYPE_INT16 &&
             source_dtype != NPU_DTYPE_INT32) ||
            (meta_bits & ~UINT32_C(0xfff)) != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function = NPU_FUNC_MIXED_FMA;
        desc->scale_mode = NPU_SCALE_NONE;
        desc->mixed_input_fixed = (uint8_t)(meta_bits & 1u);
        desc->mixed_output_fixed = (uint8_t)((meta_bits >> 1u) & 1u);
        desc->mixed_input_fraction_bits =
            (uint8_t)((meta_bits >> 2u) & 0x1fu);
        desc->mixed_output_fraction_bits =
            (uint8_t)((meta_bits >> 7u) & 0x1fu);
        destination_dtype = source_dtype;
        status = npu_inline_complex_mixed_fma_tensor(
            &desc->src1, aux_ref, source_dtype,
            desc->rows, desc->length, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    } else if (cmd->opcode == NPU_COMPLEX_FP32_ADD) {
        if ((source_dtype != NPU_DTYPE_INT16 &&
             source_dtype != NPU_DTYPE_INT32) || meta_bits != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function = NPU_FUNC_FP32_ADD;
        desc->scale_mode = NPU_SCALE_NONE;
        destination_dtype = source_dtype;
        status = source_dtype == NPU_DTYPE_INT16
            ? npu_inline_complex_mixed_fma_tensor(
                &desc->src1, aux_ref, source_dtype,
                desc->rows, desc->length, limits)
            : npu_inline_complex_fp32_tensor(
                &desc->src1, aux_ref, desc->rows, desc->length, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    } else if (cmd->opcode == NPU_COMPLEX_FP32_SUM) {
        desc->slice_role = (uint8_t)((meta_bits >> 14u) & 0x07u);
        if ((source_dtype != NPU_DTYPE_INT16 &&
             source_dtype != NPU_DTYPE_INT32) || aux_ref != 0u ||
            (meta_bits & 0x60000u) != 0u ||
            (meta_bits & 0x1fffu) != 0u ||
            ((meta_bits & 0x2000u) != 0u && source_dtype != NPU_DTYPE_INT16) ||
            desc->slice_role > NPU_COMPLEX_SLICE_REDUCE0_FINAL ||
            (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE &&
             desc->rows != 1u)) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function = NPU_FUNC_FP32_SUM;
        desc->scale_mode = NPU_SCALE_NONE;
        destination_dtype = (meta_bits & 0x2000u) != 0u
            ? NPU_DTYPE_INT32 : source_dtype;
    } else if (cmd->opcode == NPU_COMPLEX_FP32_MAC ||
               cmd->opcode == NPU_COMPLEX_FP32_MUL_SCALE) {
        const uint32_t row_scale_ref = (meta_bits >> 3u) & 0xffffu;
        const uint8_t source1_feature_broadcast =
            (uint8_t)((meta_bits >> 2u) & 1u);
        const uint8_t row_scale_enable =
            (uint8_t)((meta_bits >> 1u) & 1u);
        if ((source_dtype != NPU_DTYPE_INT16 &&
             source_dtype != NPU_DTYPE_INT32) ||
            (row_scale_enable == 0u && row_scale_ref != 0u)) {
            return NPU_STATUS_BAD_DESC;
        }
        if (source_dtype == NPU_DTYPE_INT16 && meta_bits != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function = NPU_FUNC_FP32_MAC;
        desc->scale_mode = NPU_SCALE_NONE;
        desc->fp32_src0_i32 = (uint8_t)(meta_bits & 1u);
        desc->fp32_row_scale_enable = row_scale_enable;
        destination_dtype = source_dtype;
        desc->src1_broadcast = source1_feature_broadcast != 0u
            ? NPU_BROADCAST_FEATURE : NPU_BROADCAST_NONE;
        if (cmd->opcode == NPU_COMPLEX_FP32_MUL_SCALE &&
            (source_dtype != NPU_DTYPE_INT32 ||
             desc->fp32_src0_i32 == 0u || row_scale_enable == 0u ||
             source1_feature_broadcast == 0u)) {
            return NPU_STATUS_BAD_DESC;
        }
        status = source_dtype == NPU_DTYPE_INT16
            ? npu_inline_complex_mixed_fma_tensor(
                  &desc->src1, aux_ref, source_dtype, desc->rows,
                  desc->length, limits)
            : source1_feature_broadcast != 0u
            ? npu_inline_complex_tensor(
                  &desc->src1, aux_ref, NPU_DTYPE_INT32, desc->rows,
                  desc->length, NPU_BROADCAST_FEATURE, limits)
            : npu_inline_complex_fp32_tensor(
                  &desc->src1, aux_ref, desc->rows, desc->length, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (row_scale_enable != 0u) {
            const uint64_t row_scale_addr =
                (uint64_t)row_scale_ref << 4u;
            const uint64_t row_scale_bytes =
                (uint64_t)desc->rows * 16u;
            if (!npu_inline_address_in_range(
                    NPU_SPACE_L1, row_scale_addr,
                    row_scale_bytes, limits)) {
                return NPU_STATUS_ADDR_FAULT;
            }
            npu_inline_tensor_init(
                &desc->src2, NPU_SPACE_L1, NPU_DTYPE_INT32,
                row_scale_addr, row_scale_bytes, 16u, 4u, 0u);
        }
    } else if (cmd->opcode == NPU_COMPLEX_FP32_REDUCE_MAC) {
        if (source_dtype != NPU_DTYPE_INT32 || meta_bits != 1u) {
            return NPU_STATUS_BAD_DESC;
        }
        desc->function = NPU_FUNC_FP32_MAC;
        desc->scale_mode = NPU_SCALE_NONE;
        desc->fp32_src0_i32 = 1u;
        destination_dtype = NPU_DTYPE_INT32;
        status = npu_inline_complex_fp32_reduce_tensor(
            &desc->src1, aux_ref, desc->rows, desc->length, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    } else if (cmd->opcode == NPU_COMPLEX_FP32_REQUANTIZE) {
        desc->function = NPU_FUNC_FP32_REQUANTIZE;
        desc->quantized_fp32_requant = 1u;
        desc->matrix_compact_a = (uint8_t)((meta_bits >> 3u) & 1u);
        desc->scale_mode = NPU_SCALE_NONE;
        destination_dtype = (npu_dtype_t)((meta_bits >> 1u) & 0x03u);
        desc->quant_params_addr =
            (uint64_t)((meta_bits >> 3u) & 0xfffeu) << 4u;
        if ((meta_bits & 0x01u) == 0u ||
            source_dtype != NPU_DTYPE_INT32 ||
            (destination_dtype != NPU_DTYPE_INT4 &&
             destination_dtype != NPU_DTYPE_INT8 &&
             destination_dtype != NPU_DTYPE_INT16) ||
            aux_ref != 0u ||
            (meta_bits & 0x10u) != 0u ||
            (desc->matrix_compact_a != 0u &&
             (desc->rows != 1u ||
              destination_dtype != NPU_DTYPE_INT8)) ||
            (desc->quant_params_addr & 63u) != 0u ||
            !npu_inline_address_in_range(
                NPU_SPACE_L1, desc->quant_params_addr,
                NPU_QFP32_REQUANT_PARAMS_BYTES, limits)) {
            return NPU_STATUS_BAD_DESC;
        }
    } else if (cmd->opcode == NPU_COMPLEX_ADD_RESCALE ||
               cmd->opcode == NPU_COMPLEX_MUL_RESCALE) {
        desc->function = cmd->opcode == NPU_COMPLEX_ADD_RESCALE
                             ? NPU_FUNC_ADD_RESCALE
                             : NPU_FUNC_MUL_RESCALE;
        if ((meta_bits & 0x01u) != 0u) {
            if (cmd->opcode == NPU_COMPLEX_ADD_RESCALE) {
                desc->quantized_add = 1u;
            } else {
                desc->quantized_mul = 1u;
            }
            desc->scale_mode = NPU_SCALE_NONE;
            desc->src1_broadcast =
                (npu_broadcast_t)((meta_bits >> 1u) & 0x03u);
            desc->quant_params_addr =
                (uint64_t)((meta_bits >> 3u) & 0xffffu) << 4u;
            if ((desc->quant_params_addr & 63u) != 0u ||
                !npu_inline_address_in_range(
                    NPU_SPACE_L1, desc->quant_params_addr,
                    cmd->opcode == NPU_COMPLEX_ADD_RESCALE
                        ? NPU_QADD_PARAMS_BYTES
                        : NPU_QMUL_PARAMS_BYTES,
                    limits)) {
                return NPU_STATUS_ADDR_FAULT;
            }
        } else {
            if (cmd->opcode == NPU_COMPLEX_MUL_RESCALE) {
                return NPU_STATUS_BAD_DESC;
            }
            desc->src0_scale =
                npu_inline_pow2_scale((meta_bits >> 15u) & 0x0fu);
            desc->src1_scale =
                npu_inline_pow2_scale((meta_bits >> 11u) & 0x0fu);
            desc->dst_scale =
                npu_inline_pow2_scale((meta_bits >> 7u) & 0x0fu);
            destination_dtype =
                (npu_dtype_t)((meta_bits >> 5u) & 0x03u);
            if ((meta_bits & 0x1fu) != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
        }
        status = npu_inline_complex_tensor(
            &desc->src1, aux_ref, source_dtype, desc->rows,
            desc->length, desc->src1_broadcast, limits);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    } else {
        return NPU_STATUS_ILLEGAL_OPCODE;
    }
    if (!npu_inline_dtype_valid(destination_dtype)) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    if (cmd->opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV) {
        status = NPU_STATUS_SUCCESS;
    } else if (desc->matrix_compact_a != 0u) {
        status = npu_inline_complex_matrix_compact_a_tensor(
            &desc->dst, dst_ref, desc->length, limits);
    } else if (cmd->opcode == NPU_COMPLEX_MIXED_FMA ||
               cmd->opcode == NPU_COMPLEX_I2F) {
        status = npu_inline_complex_mixed_fma_tensor(
            &desc->dst, dst_ref, destination_dtype,
            desc->rows, desc->length, limits);
    } else if (cmd->opcode == NPU_COMPLEX_FP32_ADD ||
        cmd->opcode == NPU_COMPLEX_FP32_MAC ||
        cmd->opcode == NPU_COMPLEX_FP32_MUL_SCALE) {
        status = destination_dtype == NPU_DTYPE_INT16
            ? npu_inline_complex_mixed_fma_tensor(
                &desc->dst, dst_ref, destination_dtype,
                desc->rows, desc->length, limits)
            : npu_inline_complex_fp32_tensor(
                &desc->dst, dst_ref, desc->rows, desc->length, limits);
    } else if (cmd->opcode == NPU_COMPLEX_FP32_REDUCE_MAC) {
        status = npu_inline_complex_fp32_reduce_tensor(
            &desc->dst, dst_ref, 1u, desc->length, limits);
    } else if (cmd->opcode == NPU_COMPLEX_FP32_SUM) {
        status = npu_inline_complex_fp_sum_destination(
            &desc->dst, dst_ref, destination_dtype, desc->rows, limits);
    } else {
        status = npu_inline_complex_tensor(
              &desc->dst, dst_ref, destination_dtype, desc->rows,
              (cmd->opcode == NPU_COMPLEX_STAT ||
               cmd->opcode == NPU_COMPLEX_ARGMAX) ? 1u : desc->length,
              NPU_BROADCAST_NONE, limits);
    }
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }

    meta->cme_approx_mode = 0u;
    meta->cme_stats_mode = desc->stats_mode;
    meta->internal_fp32_enable =
        (uint8_t)(cmd->opcode != NPU_COMPLEX_STAT &&
                  (cmd->opcode != NPU_COMPLEX_ARGMAX ||
                   desc->fp32_argmax_input != 0u) &&
                  cmd->opcode != NPU_COMPLEX_ROPE &&
                  cmd->opcode != NPU_COMPLEX_FP32_SUM &&
                  desc->quantized_add == 0u &&
                  desc->quantized_mul == 0u &&
                  desc->quantized_requant == 0u);
    meta->scale_mode = (uint8_t)desc->scale_mode;
    meta->saturate_enable = 1u;
    return NPU_STATUS_SUCCESS;
}

int npu_inline_opcode_decode(uint8_t opcode_field,
                             npu_engine_t *engine,
                             uint8_t *opcode)
{
    if (engine == (npu_engine_t *)0 || opcode == (uint8_t *)0 ||
        opcode_field > NPU_CMD_OPCODE_COMPLEX_DYNAMIC_A8_INLINE ||
        opcode_field == NPU_CMD_OPCODE_CONTEXT_GUARD) {
        return 0;
    }
    if (opcode_field == NPU_CMD_OPCODE_MATRIX_MQR4_CONTINUE ||
        opcode_field == NPU_CMD_OPCODE_MATRIX_MQR4_INLINE) {
        *engine = NPU_ENGINE_MATRIX;
        *opcode = NPU_MATRIX_MQR4_GEMM;
    } else if (opcode_field == NPU_CMD_OPCODE_EVENT_REARM_RANGE) {
        *engine = NPU_ENGINE_CONTROL;
        *opcode = NPU_CTRL_EVENT_REARM_RANGE;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_FP32_MUL_SCALE) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_FP32_MUL_SCALE;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_DYNAMIC_A8) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_DYNAMIC_A8;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_DYNAMIC_A8_INLINE) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_DYNAMIC_A8;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_ONLINE_SOFTMAX_PV) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_ONLINE_SOFTMAX_PV;
    } else if (opcode_field == NPU_CMD_OPCODE_MATRIX_MQR4_GEMM) {
        *engine = NPU_ENGINE_MATRIX;
        *opcode = NPU_MATRIX_MQR4_GEMM;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_MIXED_FMA) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_MIXED_FMA;
    } else if (opcode_field == NPU_CMD_OPCODE_SET_KV_WINDOW) {
        *engine = NPU_ENGINE_CONTROL;
        *opcode = NPU_CTRL_SET_KV_WINDOW;
    } else if (opcode_field == NPU_CMD_OPCODE_DMA_SCATTER_ND) {
        *engine = NPU_ENGINE_DMA;
        *opcode = NPU_DMA_SCATTER_ND;
    } else if (opcode_field == NPU_CMD_OPCODE_SET_WEIGHT_WINDOW) {
        *engine = NPU_ENGINE_CONTROL;
        *opcode = NPU_CTRL_SET_WEIGHT_WINDOW;
    } else if (opcode_field <= NPU_CMD_OPCODE_GLOBAL_FENCE) {
        *engine = NPU_ENGINE_CONTROL;
        *opcode = opcode_field;
    } else if (opcode_field <= NPU_CMD_OPCODE_DMA_SPLIT) {
        *engine = NPU_ENGINE_DMA;
        *opcode =
            (uint8_t)(NPU_DMA_COPY_1D +
                      opcode_field - NPU_CMD_OPCODE_DMA_COPY_1D);
    } else if (opcode_field == NPU_CMD_OPCODE_DMA_GATHER_ND) {
        *engine = NPU_ENGINE_DMA;
        *opcode = NPU_DMA_GATHER_ND;
    } else if (opcode_field <= NPU_CMD_OPCODE_MATRIX_GEMM_ZERO) {
        *engine = NPU_ENGINE_MATRIX;
        *opcode =
            (uint8_t)(NPU_MATRIX_GEMM +
                      opcode_field - NPU_CMD_OPCODE_MATRIX_GEMM);
    } else if (opcode_field ==
               NPU_CMD_OPCODE_MATRIX_GEMM_ZERO_LOCAL) {
        *engine = NPU_ENGINE_MATRIX;
        *opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
    } else if (opcode_field ==
               NPU_CMD_OPCODE_MATRIX_GEMM_ACCUM_HOLD) {
        *engine = NPU_ENGINE_MATRIX;
        *opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
    } else if (opcode_field == NPU_CMD_OPCODE_MATRIX_DIRECT_GEMM) {
        *engine = NPU_ENGINE_MATRIX;
        *opcode = NPU_MATRIX_DIRECT_GEMM;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_MUL_RESCALE) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_MUL_RESCALE;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_REQUANTIZE) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_REQUANTIZE;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_FP32_ADD) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_FP32_ADD;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_FP32_SUM) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_FP32_SUM;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_FP32_MAC) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_FP32_MAC;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_FP32_REQUANTIZE) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_FP32_REQUANTIZE;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_ARGMAX) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_ARGMAX;
    } else if (opcode_field == NPU_CMD_OPCODE_COMPLEX_FP32_REDUCE_MAC) {
        *engine = NPU_ENGINE_COMPLEX;
        *opcode = NPU_COMPLEX_FP32_REDUCE_MAC;
    } else if (opcode_field <= NPU_CMD_OPCODE_VECTOR_RELU) {
        *engine = NPU_ENGINE_VECTOR;
        *opcode =
            (uint8_t)(NPU_VECTOR_ADD +
                      opcode_field - NPU_CMD_OPCODE_VECTOR_ADD);
    } else {
        static const uint8_t complex_opcode[7] = {
            NPU_COMPLEX_ACT,
            NPU_COMPLEX_SOFTMAX,
            NPU_COMPLEX_NORM,
            NPU_COMPLEX_ROPE,
            NPU_COMPLEX_STAT,
            NPU_COMPLEX_I2F,
            NPU_COMPLEX_ADD_RESCALE
        };
        *engine = NPU_ENGINE_COMPLEX;
        *opcode =
            complex_opcode[opcode_field - NPU_CMD_OPCODE_COMPLEX_ACT];
    }
    return 1;
}

int npu_inline_opcode_encode(npu_engine_t engine,
                             uint8_t opcode,
                             uint8_t *opcode_field)
{
    if (opcode_field == (uint8_t *)0) {
        return 0;
    }
    if (engine == NPU_ENGINE_CONTROL &&
        opcode == NPU_CTRL_SET_WEIGHT_WINDOW) {
        *opcode_field = NPU_CMD_OPCODE_SET_WEIGHT_WINDOW;
        return 1;
    }
    if (engine == NPU_ENGINE_CONTROL &&
        opcode == NPU_CTRL_SET_KV_WINDOW) {
        *opcode_field = NPU_CMD_OPCODE_SET_KV_WINDOW;
        return 1;
    }
    if (engine == NPU_ENGINE_CONTROL &&
        opcode == NPU_CTRL_EVENT_REARM_RANGE) {
        *opcode_field = NPU_CMD_OPCODE_EVENT_REARM_RANGE;
        return 1;
    }
    if (engine == NPU_ENGINE_CONTROL &&
        opcode <= NPU_CTRL_GLOBAL_FENCE) {
        *opcode_field = opcode;
        return 1;
    }
    if (engine == NPU_ENGINE_DMA &&
        opcode >= NPU_DMA_COPY_1D &&
        opcode <= NPU_DMA_SPLIT) {
        *opcode_field =
            (uint8_t)(NPU_CMD_OPCODE_DMA_COPY_1D +
                      opcode - NPU_DMA_COPY_1D);
        return 1;
    }
    if (engine == NPU_ENGINE_DMA &&
        opcode == NPU_DMA_GATHER_ND) {
        *opcode_field = NPU_CMD_OPCODE_DMA_GATHER_ND;
        return 1;
    }
    if (engine == NPU_ENGINE_DMA &&
        opcode == NPU_DMA_SCATTER_ND) {
        *opcode_field = NPU_CMD_OPCODE_DMA_SCATTER_ND;
        return 1;
    }
    if (engine == NPU_ENGINE_MATRIX &&
        opcode >= NPU_MATRIX_GEMM &&
        opcode <= NPU_MATRIX_GEMM_ZERO) {
        *opcode_field =
            (uint8_t)(NPU_CMD_OPCODE_MATRIX_GEMM +
                      opcode - NPU_MATRIX_GEMM);
        return 1;
    }
    if (engine == NPU_ENGINE_MATRIX &&
        opcode == NPU_MATRIX_GEMM_ZERO_LOCAL) {
        *opcode_field = NPU_CMD_OPCODE_MATRIX_GEMM_ZERO_LOCAL;
        return 1;
    }
    if (engine == NPU_ENGINE_MATRIX &&
        opcode == NPU_MATRIX_GEMM_ACCUM_HOLD) {
        *opcode_field = NPU_CMD_OPCODE_MATRIX_GEMM_ACCUM_HOLD;
        return 1;
    }
    if (engine == NPU_ENGINE_MATRIX &&
        opcode == NPU_MATRIX_DIRECT_GEMM) {
        *opcode_field = NPU_CMD_OPCODE_MATRIX_DIRECT_GEMM;
        return 1;
    }
    if (engine == NPU_ENGINE_MATRIX &&
        opcode == NPU_MATRIX_MQR4_GEMM) {
        *opcode_field = NPU_CMD_OPCODE_MATRIX_MQR4_GEMM;
        return 1;
    }
    if (engine == NPU_ENGINE_VECTOR &&
        opcode >= NPU_VECTOR_ADD &&
        opcode <= NPU_VECTOR_RELU) {
        *opcode_field =
            (uint8_t)(NPU_CMD_OPCODE_VECTOR_ADD +
                      opcode - NPU_VECTOR_ADD);
        return 1;
    }
    if (engine == NPU_ENGINE_COMPLEX) {
        if (opcode == NPU_COMPLEX_ACT) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_ACT;
            return 1;
        }
        if (opcode == NPU_COMPLEX_SOFTMAX) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_SOFTMAX;
            return 1;
        }
        if (opcode == NPU_COMPLEX_NORM) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_NORM;
            return 1;
        }
        if (opcode == NPU_COMPLEX_ROPE) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_ROPE;
            return 1;
        }
        if (opcode == NPU_COMPLEX_STAT) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_STAT;
            return 1;
        }
        if (opcode == NPU_COMPLEX_I2F) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_I2F;
            return 1;
        }
        if (opcode == NPU_COMPLEX_ADD_RESCALE) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_ADD_RESCALE;
            return 1;
        }
        if (opcode == NPU_COMPLEX_MUL_RESCALE) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_MUL_RESCALE;
            return 1;
        }
        if (opcode == NPU_COMPLEX_REQUANTIZE) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_REQUANTIZE;
            return 1;
        }
        if (opcode == NPU_COMPLEX_FP32_ADD) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_FP32_ADD;
            return 1;
        }
        if (opcode == NPU_COMPLEX_FP32_SUM) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_FP32_SUM;
            return 1;
        }
        if (opcode == NPU_COMPLEX_FP32_MAC) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_FP32_MAC;
            return 1;
        }
        if (opcode == NPU_COMPLEX_FP32_REQUANTIZE) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_FP32_REQUANTIZE;
            return 1;
        }
        if (opcode == NPU_COMPLEX_ARGMAX) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_ARGMAX;
            return 1;
        }
        if (opcode == NPU_COMPLEX_FP32_REDUCE_MAC) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_FP32_REDUCE_MAC;
            return 1;
        }
        if (opcode == NPU_COMPLEX_MIXED_FMA) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_MIXED_FMA;
            return 1;
        }
        if (opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_ONLINE_SOFTMAX_PV;
            return 1;
        }
        if (opcode == NPU_COMPLEX_DYNAMIC_A8) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_DYNAMIC_A8;
            return 1;
        }
        if (opcode == NPU_COMPLEX_FP32_MUL_SCALE) {
            *opcode_field = NPU_CMD_OPCODE_COMPLEX_FP32_MUL_SCALE;
            return 1;
        }
    }
    return 0;
}

npu_status_t npu_inline_decode_task(
    const npu_cmd_t *cmd,
    const npu_wire_limits_t *limits,
    npu_task_request_t *request,
    npu_wire_meta_t *meta)
{
    npu_status_t status;

    if (cmd == (const npu_cmd_t *)0 ||
        limits == (const npu_wire_limits_t *)0 ||
        request == (npu_task_request_t *)0 ||
        meta == (npu_wire_meta_t *)0 ||
        cmd->inline_format == 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    memset(request, 0, sizeof(*request));
    memset(meta, 0, sizeof(*meta));
    request->cmd = *cmd;
    if (cmd->engine == NPU_ENGINE_CONTROL &&
        (cmd->opcode == NPU_CTRL_SET_WEIGHT_WINDOW ||
         cmd->opcode == NPU_CTRL_SET_KV_WINDOW)) {
        request->cmd.header_flags |= (uint16_t)(1u << 4u);
    }
    request->cmd.user_tag = cmd->command_id;
    request->desc_version = NPU_INLINE_DESC_VERSION;
    request->desc_bytes = NPU_WIRE_CMD_BYTES;
    meta->desc_version = NPU_INLINE_DESC_VERSION;
    meta->desc_type = (uint8_t)cmd->engine;
    meta->desc_bytes = NPU_WIRE_CMD_BYTES;

    if (cmd->engine == NPU_ENGINE_CONTROL) {
        status = npu_inline_decode_control(cmd, request, meta);
    } else if (cmd->engine == NPU_ENGINE_DMA) {
        status = npu_inline_decode_dma(cmd, limits, request, meta);
    } else if (cmd->engine == NPU_ENGINE_MATRIX) {
        status = npu_inline_decode_matrix(cmd, limits, request, meta);
    } else if (cmd->engine == NPU_ENGINE_VECTOR) {
        status = npu_inline_decode_vector(cmd, limits, request, meta);
    } else if (cmd->engine == NPU_ENGINE_COMPLEX) {
        status = npu_inline_decode_complex(cmd, limits, request, meta);
    } else {
        status = NPU_STATUS_ILLEGAL_OPCODE;
    }
    return status;
}
