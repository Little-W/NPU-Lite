#include "npu_internal.h"
#include "npu_host_packed_w4_mac.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NPU_MATRIX_REQUANT_MAGIC 0x3152514du
#define NPU_MATRIX_REQUANT_HEADER_BYTES 64u
#define NPU_MATRIX_REQUANT_ENTRY_BYTES 8u
#define NPU_MATRIX_COMPACT_REQUANT_BYTES 128u
#define NPU_MATRIX_COMPACT_REQUANT_MARKER 0xa0u
#define NPU_MATRIX_ULTRA_COMPACT_REQUANT_BYTES 64u
#define NPU_MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT 9u
#define NPU_MATRIX_ULTRA_COMPACT_SHIFT_MIN 23u

typedef struct {
    uint8_t output_dtype;
    uint8_t per_output;
    int32_t input_zero_point;
    int32_t output_zero_point;
    int32_t activation_min;
    int32_t activation_max;
    uint32_t group_size;
    uint32_t entry_count;
} npu_matrix_direct_requant_header_t;

typedef struct {
    uint32_t multiplier;
    uint8_t shift;
    int8_t weight_zero_point;
    int16_t weight_sum;
} npu_matrix_direct_requant_entry_t;

__extension__ typedef __int128 npu_matrix_mqr4_wide_t;
__extension__ typedef unsigned __int128 npu_matrix_mqr4_uwide_t;

typedef union {
    float value;
    uint32_t bits;
} npu_matrix_mqr4_float_bits_t;

typedef struct {
    float scale;
    int8_t zero_point;
} npu_matrix_mqr4_entry_t;

typedef struct {
    int32_t multiplier;
    uint8_t shift;
    int8_t zero_point;
} npu_matrix_mqr4_fixed_entry_t;

typedef struct {
    uint8_t version;
    uint8_t entry_bytes;
    uint8_t base_shift;
} npu_matrix_mqr4_fixed_format_t;

static int32_t npu_matrix_u32_as_i32(uint32_t value)
{
    return value <= (uint32_t)INT32_MAX
        ? (int32_t)value
        : -1 - (int32_t)(UINT32_MAX - value);
}

static npu_status_t npu_matrix_direct_read_value(
    const npu_model_t *model,
    const npu_tensor_t *tensor,
    uint64_t offset,
    int32_t *value)
{
    npu_status_t status;

    if (value == (int32_t *)0 ||
        offset > tensor->region_bytes ||
        npu_dtype_bytes(tensor->dtype) > tensor->region_bytes - offset ||
        UINT64_MAX - tensor->addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    if (tensor->dtype == NPU_DTYPE_INT8) {
        uint8_t raw_value;

        status = npu_memory_read_u8(
            model, tensor->space, tensor->addr + offset, &raw_value);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        *value = (raw_value & 0x80u) != 0u
            ? -1 - (int32_t)(0xffu - raw_value) : (int32_t)raw_value;
        return NPU_STATUS_SUCCESS;
    }
    if (tensor->dtype == NPU_DTYPE_INT16) {
        return npu_memory_read_i16(
            model, tensor->space, tensor->addr + offset, value);
    }
    return NPU_STATUS_DTYPE_UNSUPPORTED;
}

static npu_status_t npu_matrix_direct_read_int4(
    const npu_model_t *model,
    const npu_tensor_t *tensor,
    uint64_t offset,
    uint8_t high_nibble,
    int32_t *value)
{
    uint8_t packed;
    uint8_t nibble;
    npu_status_t status;

    if (value == (int32_t *)0 ||
        tensor->dtype != NPU_DTYPE_INT4 ||
        offset >= tensor->region_bytes ||
        UINT64_MAX - tensor->addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    status = npu_memory_read_u8(
        model, tensor->space, tensor->addr + offset, &packed);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    nibble = high_nibble != 0u ? packed >> 4u : packed & 0x0fu;
    *value = (nibble & 0x08u) != 0u
        ? (int32_t)nibble - 16 : (int32_t)nibble;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_direct_read_a(
    const npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint32_t m,
    uint32_t k,
    int32_t *value)
{
    uint64_t group_count;
    uint64_t offset;

    if (desc->a.dtype == NPU_DTYPE_INT4) {
        if (desc->direct_compact_a != 0u) {
            uint64_t group_bytes = (uint64_t)desc->m * 8u;
            offset = (uint64_t)(k / 16u) * group_bytes +
                (uint64_t)m * 8u + (uint64_t)(k % 16u) / 2u;
            return npu_matrix_direct_read_int4(
                model, &desc->a, offset, (uint8_t)(k & 1u), value);
        }
        group_count = ((uint64_t)desc->k + 15u) / 16u;
        offset = ((uint64_t)(m / 16u) * group_count + k / 16u) * 128u +
            (uint64_t)(m % 16u) * 8u + (uint64_t)(k % 16u) / 2u;
        return npu_matrix_direct_read_int4(
            model, &desc->a, offset, (uint8_t)(k & 1u), value);
    }
    if (desc->a.dtype == NPU_DTYPE_INT8) {
        if (desc->direct_b_int4 != 0u) {
            if (desc->direct_compact_a != 0u) {
                uint64_t group_bytes = (uint64_t)desc->m * 8u;
                offset = (uint64_t)(k / 8u) * group_bytes +
                    (uint64_t)m * 8u + (uint64_t)(k % 8u);
                return npu_matrix_direct_read_value(
                    model, &desc->a, offset, value);
            }
            group_count = ((uint64_t)desc->k + 7u) / 8u;
            offset = ((uint64_t)(m / 16u) * group_count + k / 8u) *
                128u + (uint64_t)(m % 16u) * 8u +
                (uint64_t)(k % 8u);
            return npu_matrix_direct_read_value(
                model, &desc->a, offset, value);
        }
        if (desc->direct_compact_a != 0u) {
            uint64_t group_bytes = ((uint64_t)desc->m + 1u) / 2u * 8u;
            offset = (uint64_t)(k / 4u) * group_bytes +
                (uint64_t)m * 4u + (uint64_t)(k % 4u);
            return npu_matrix_direct_read_value(model, &desc->a, offset, value);
        }
        group_count = ((uint64_t)desc->k + 3u) / 4u;
        offset = ((uint64_t)(m / 16u) * group_count + k / 4u) * 128u +
            (uint64_t)(m % 16u) * 8u + (uint64_t)(k % 4u);
    } else {
        if (desc->direct_compact_a != 0u) {
            uint64_t group_bytes = ((uint64_t)desc->m + 3u) / 4u * 8u;
            offset = (uint64_t)k * group_bytes + (uint64_t)m * 2u;
            return npu_matrix_direct_read_value(model, &desc->a, offset, value);
        }
        group_count = (uint64_t)desc->k;
        offset = ((uint64_t)(m / 16u) * group_count + k) * 128u +
            (uint64_t)(m % 16u) * 8u;
    }
    return npu_matrix_direct_read_value(model, &desc->a, offset, value);
}

static npu_status_t npu_matrix_direct_read_b(
    const npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint32_t k,
    uint32_t n,
    int32_t *value)
{
    uint64_t offset;

    if (desc->direct_b_int4 != 0u) {
        offset = (uint64_t)(k / 8u) * 64u +
            (uint64_t)(k % 8u) * 8u + (uint64_t)(n % 16u) / 2u;
        return npu_matrix_direct_read_int4(
            model, &desc->b, offset, (uint8_t)(n & 1u), value);
    }
    if (desc->b.dtype == NPU_DTYPE_INT4) {
        offset = (uint64_t)(k / 16u) * 128u +
            (uint64_t)(n % 16u) * 8u + (uint64_t)(k % 16u) / 2u;
        return npu_matrix_direct_read_int4(
            model, &desc->b, offset, (uint8_t)(k & 1u), value);
    }
    if (desc->b.dtype == NPU_DTYPE_INT8) {
        offset = (uint64_t)(k / 4u) * 64u +
            (uint64_t)(k % 4u) * 16u + (uint64_t)(n % 16u);
    } else {
        offset = (uint64_t)k * 32u + (uint64_t)(n % 16u) * 2u;
    }
    {
        npu_status_t status =
            npu_matrix_direct_read_value(model, &desc->b, offset, value);
        if (status == NPU_STATUS_SUCCESS && desc->direct_b_q6 != 0u) {
            *value &= 0x3f;
            if ((*value & 0x20) != 0) {
                *value -= 64;
            }
        }
        return status;
    }
}

static npu_status_t npu_matrix_direct_c_offset(
    const npu_matrix_desc_t *desc,
    uint32_t m,
    uint32_t n,
    uint64_t *offset)
{
    if (desc == (const npu_matrix_desc_t *)0 ||
        offset == (uint64_t *)0 ||
        desc->m == 0u || desc->m > 16u ||
        desc->n == 0u || desc->n > 16u ||
        m >= desc->m || n >= desc->n) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->direct_compact_c != 0u) {
        if (desc->m != 1u) {
            return NPU_STATUS_BAD_DESC;
        }
        *offset = (uint64_t)n * 4u;
    } else {
        *offset = (uint64_t)(n / 2u) * 128u +
            (uint64_t)m * 8u + (uint64_t)(n % 2u) * 4u;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_direct_read_c(
    const npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint32_t m,
    uint32_t n,
    int32_t *value)
{
    uint64_t offset;
    npu_status_t status;

    if (value == (int32_t *)0) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_matrix_direct_c_offset(desc, m, n, &offset);
    if (status != NPU_STATUS_SUCCESS ||
        offset > desc->c.region_bytes ||
        4u > desc->c.region_bytes - offset ||
        UINT64_MAX - desc->c.addr < offset) {
        return status == NPU_STATUS_SUCCESS
            ? NPU_STATUS_ADDR_FAULT : status;
    }
    return npu_memory_read_i32(
        model, desc->c.space, desc->c.addr + offset, value);
}

static npu_status_t npu_matrix_read_b(const npu_model_t *model,
                                      const npu_matrix_desc_t *desc,
                                      uint32_t batch,
                                      uint32_t k,
                                      uint32_t n,
                                      int32_t *value)
{
    uint64_t n_tiles;
    uint64_t k_outer;
    uint64_t n_outer;
    uint64_t k_inner;
    uint64_t n_inner;
    uint64_t linear;
    uint64_t addr;
    uint64_t batch_offset;
    uint64_t element_offset;
    uint8_t byte_value;
    uint8_t byte_high;
    uint16_t raw_value;
    npu_status_t status;

    if (desc->direct_panel_layout != 0u) {
        return npu_matrix_direct_read_b(model, desc, k, n, value);
    }
    if (!desc->b_tiled) {
        if (desc->transpose_b != 0u) {
            return npu_tensor_read(model, &desc->b, batch, n, k, value);
        }
        return npu_tensor_read(model, &desc->b, batch, k, n, value);
    }
    if (desc->transpose_b != 0u) {
        return NPU_STATUS_BAD_DESC;
    }

    n_tiles = npu_ceil_div_u64(desc->n, model->config.nt);
    k_outer = k / model->config.kt;
    n_outer = n / model->config.nt;
    k_inner = k % model->config.kt;
    n_inner = n % model->config.nt;
    linear = (((k_outer * n_tiles + n_outer) * model->config.kt +
               k_inner) *
              model->config.nt) +
             n_inner;
    batch_offset = (uint64_t)batch * desc->b.batch_stride_bytes;
    if (UINT64_MAX - desc->b.addr < batch_offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    if (desc->b.dtype == NPU_DTYPE_INT8 ||
        desc->b.dtype == NPU_DTYPE_INT16) {
        if (desc->b.dtype == NPU_DTYPE_INT16 &&
            linear > UINT64_MAX / 2u) {
            return NPU_STATUS_ADDR_FAULT;
        }
        element_offset =
            desc->b.dtype == NPU_DTYPE_INT16 ? linear * 2u : linear;
        if (UINT64_MAX - batch_offset < element_offset) {
            return NPU_STATUS_ADDR_FAULT;
        }
        element_offset += batch_offset;
        if ((desc->b.region_bytes != 0u &&
             (element_offset >= desc->b.region_bytes ||
              (desc->b.dtype == NPU_DTYPE_INT16 &&
               desc->b.region_bytes - element_offset < 2u))) ||
            UINT64_MAX - desc->b.addr < element_offset) {
            return NPU_STATUS_ADDR_FAULT;
        }
        addr = desc->b.addr + element_offset;
        status = npu_memory_read_u8(model, desc->b.space, addr, &byte_value);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (desc->b.dtype == NPU_DTYPE_INT16) {
            if (addr == UINT64_MAX) {
                return NPU_STATUS_ADDR_FAULT;
            }
            status = npu_memory_read_u8(model, desc->b.space, addr + 1u,
                                        &byte_high);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            raw_value = (uint16_t)byte_value |
                        (uint16_t)((uint16_t)byte_high << 8);
            if ((raw_value & 0x8000u) != 0u) {
                *value = -1 - (int32_t)(0xffffu - raw_value);
            } else {
                *value = raw_value;
            }
            return NPU_STATUS_SUCCESS;
        }
        if ((byte_value & 0x80u) != 0u) {
            *value = -1 - (int32_t)(0xffu - byte_value);
        } else {
            *value = byte_value;
        }
        return NPU_STATUS_SUCCESS;
    }
    return NPU_STATUS_DTYPE_UNSUPPORTED;
}

static npu_status_t npu_matrix_read_a(const npu_model_t *model,
                                      const npu_matrix_desc_t *desc,
                                      uint32_t batch,
                                      uint32_t m,
                                      uint32_t k,
                                      int32_t *value)
{
    if (desc->direct_panel_layout != 0u) {
        return npu_matrix_direct_read_a(model, desc, m, k, value);
    }
    if (desc->transpose_a != 0u) {
        return npu_tensor_read(model, &desc->a, batch, k, m, value);
    }
    return npu_tensor_read(model, &desc->a, batch, m, k, value);
}

static npu_status_t npu_matrix_read_requant(const npu_model_t *model,
                                            const npu_matrix_desc_t *desc,
                                            uint32_t n,
                                            npu_requant_t *entry)
{
    uint32_t index;
    uint32_t multiplier;
    uint8_t shift_bits;
    uint8_t reserved;
    uint64_t addr;
    uint32_t byte;
    npu_status_t status;

    if (desc->inline_requant_enable != 0u) {
        if (desc->inline_requant_multiplier == 0u ||
            desc->inline_requant_multiplier > 0x7fffffffu ||
            desc->inline_requant_shift < -31 ||
            desc->inline_requant_shift > 63) {
            return NPU_STATUS_BAD_DESC;
        }
        entry->multiplier = desc->inline_requant_multiplier;
        entry->shift = desc->inline_requant_shift;
        return NPU_STATUS_SUCCESS;
    }
    if (desc->requant_count == 1u) {
        index = 0u;
    } else if (desc->requant_count == desc->n) {
        index = n;
    } else {
        return NPU_STATUS_BAD_DESC;
    }
    if ((uint64_t)(index + 1u) * 8u > desc->requant_region_bytes) {
        return NPU_STATUS_ADDR_FAULT;
    }
    addr = desc->requant_addr + (uint64_t)index * 8u;
    status = npu_memory_read_u32(model, NPU_SPACE_L1, addr, &multiplier);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (multiplier == 0u || multiplier > 0x7fffffffu) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_memory_read_u8(model, NPU_SPACE_L1, addr + 4u,
                                &shift_bits);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    for (byte = 5u; byte < 8u; byte++) {
        status = npu_memory_read_u8(model, NPU_SPACE_L1, addr + byte,
                                    &reserved);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (reserved != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
    }
    entry->multiplier = multiplier;
    if ((shift_bits & 0x80u) != 0u) {
        entry->shift = (int8_t)(-1 - (int8_t)(0xffu - shift_bits));
    } else {
        entry->shift = (int8_t)shift_bits;
    }
    if (entry->shift < -31 || entry->shift > 63) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_direct_read_requant_header(
    const npu_model_t *model,
    const npu_matrix_desc_t *desc,
    npu_matrix_direct_requant_header_t *header)
{
    uint32_t word[16];
    uint32_t index;
    npu_status_t status;

    if (header == (npu_matrix_direct_requant_header_t *)0 ||
        desc->requant_region_bytes < NPU_MATRIX_REQUANT_HEADER_BYTES ||
        (desc->requant_addr & 7u) != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->direct_compact_requant != 0u) {
        uint8_t encoded_shift;
        uint8_t encoded_zero;

        if (desc->direct_ultra_compact_requant != 0u) {
            uint32_t encoded_entry;
            if (desc->requant_region_bytes <
                NPU_MATRIX_ULTRA_COMPACT_REQUANT_BYTES) {
                return NPU_STATUS_BAD_DESC;
            }
            status = npu_memory_read_u32(
                model, NPU_SPACE_L1, desc->requant_addr, &encoded_entry);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            header->output_dtype = (uint8_t)(encoded_entry >> 30u);
            header->per_output = 1u;
            header->input_zero_point = 0;
            header->output_zero_point = 0;
            header->group_size = desc->k;
            header->entry_count = 16u;
            if (header->output_dtype == NPU_DTYPE_INT4) {
                header->activation_min = -8;
                header->activation_max = 7;
            } else if (header->output_dtype == NPU_DTYPE_INT8) {
                header->activation_min = -128;
                header->activation_max = 127;
            } else if (header->output_dtype == NPU_DTYPE_INT16) {
                header->activation_min = -32768;
                header->activation_max = 32767;
            } else if (header->output_dtype == NPU_DTYPE_INT32) {
                header->activation_min = INT32_MIN;
                header->activation_max = INT32_MAX;
            } else {
                return NPU_STATUS_BAD_DESC;
            }
            return NPU_STATUS_SUCCESS;
        }

        if (desc->requant_region_bytes < NPU_MATRIX_COMPACT_REQUANT_BYTES) {
            return NPU_STATUS_BAD_DESC;
        }
        status = npu_memory_read_u8(
            model, NPU_SPACE_L1, desc->requant_addr + 4u, &encoded_shift);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        status = npu_memory_read_u8(
            model, NPU_SPACE_L1, desc->requant_addr + 5u, &encoded_zero);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if ((encoded_zero & 0xf0u) != NPU_MATRIX_COMPACT_REQUANT_MARKER) {
            return NPU_STATUS_BAD_DESC;
        }
        header->output_dtype = (uint8_t)(encoded_shift >> 6u);
        header->per_output = 1u;
        header->input_zero_point = 0;
        header->output_zero_point = 0;
        header->group_size = desc->k;
        header->entry_count = 16u;
        if (header->output_dtype == NPU_DTYPE_INT4) {
            header->activation_min = -8;
            header->activation_max = 7;
        } else if (header->output_dtype == NPU_DTYPE_INT8) {
            header->activation_min = -128;
            header->activation_max = 127;
        } else if (header->output_dtype == NPU_DTYPE_INT16) {
            header->activation_min = -32768;
            header->activation_max = 32767;
        } else if (header->output_dtype == NPU_DTYPE_INT32) {
            header->activation_min = INT32_MIN;
            header->activation_max = INT32_MAX;
        } else {
            return NPU_STATUS_BAD_DESC;
        }
        return NPU_STATUS_SUCCESS;
    }
    for (index = 0u; index < 16u; index++) {
        status = npu_memory_read_u32(
            model, NPU_SPACE_L1, desc->requant_addr + index * 4u,
            &word[index]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    if (word[0] != NPU_MATRIX_REQUANT_MAGIC ||
        (word[1] & ~7u) != 0u || word[8] != NPU_MATRIX_REQUANT_HEADER_BYTES) {
        return NPU_STATUS_BAD_DESC;
    }
    for (index = 9u; index < 16u; index++) {
        if (word[index] != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
    }
    header->output_dtype = (uint8_t)(word[1] & 3u);
    header->per_output = (uint8_t)((word[1] >> 2u) & 1u);
    header->input_zero_point = npu_matrix_u32_as_i32(word[2]);
    header->output_zero_point = npu_matrix_u32_as_i32(word[3]);
    header->activation_min = npu_matrix_u32_as_i32(word[4]);
    header->activation_max = npu_matrix_u32_as_i32(word[5]);
    header->group_size = word[6];
    header->entry_count = word[7];
    if (!npu_dtype_valid(header->output_dtype) ||
        header->input_zero_point < -128 ||
        header->input_zero_point > 127 ||
        header->activation_min > header->activation_max ||
        header->group_size != desc->k ||
        !((header->entry_count == 1u && header->per_output == 0u) ||
          (header->entry_count == 16u && header->per_output != 0u)) ||
        NPU_MATRIX_REQUANT_HEADER_BYTES +
            (uint64_t)header->entry_count * NPU_MATRIX_REQUANT_ENTRY_BYTES >
            desc->requant_region_bytes) {
        return NPU_STATUS_BAD_DESC;
    }
    if ((header->output_dtype == NPU_DTYPE_INT4 &&
         (header->output_zero_point < -8 || header->output_zero_point > 7 ||
          header->activation_min < -8 || header->activation_max > 7)) ||
        (header->output_dtype == NPU_DTYPE_INT8 &&
         (header->output_zero_point < -128 ||
          header->output_zero_point > 127 ||
          header->activation_min < -128 || header->activation_max > 127)) ||
        (header->output_dtype == NPU_DTYPE_INT16 &&
         (header->output_zero_point < -32768 ||
          header->output_zero_point > 32767 ||
          header->activation_min < -32768 ||
          header->activation_max > 32767))) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_direct_read_requant_entry(
    const npu_model_t *model,
    const npu_matrix_desc_t *desc,
    const npu_matrix_direct_requant_header_t *header,
    uint32_t column,
    npu_matrix_direct_requant_entry_t *entry)
{
    uint32_t index = header->per_output != 0u ? column : 0u;
    uint32_t multiplier;
    uint64_t addr = desc->requant_addr +
        (desc->direct_compact_requant != 0u
             ? 0u : NPU_MATRIX_REQUANT_HEADER_BYTES) +
        (uint64_t)index * NPU_MATRIX_REQUANT_ENTRY_BYTES;
    uint8_t shift;
    uint8_t weight_zero_point;
    int32_t weight_sum;
    npu_status_t status;

    if (desc->direct_ultra_compact_requant != 0u) {
        uint32_t encoded_entry;
        uint32_t encoded_zero;
        status = npu_memory_read_u32(
            model, NPU_SPACE_L1,
            desc->requant_addr + (uint64_t)index * 4u,
            &encoded_entry);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if ((encoded_entry >> 30u) != header->output_dtype) {
            return NPU_STATUS_BAD_DESC;
        }
        multiplier = (encoded_entry & 0x003fffffu) <<
            NPU_MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT;
        shift = (uint8_t)(((encoded_entry >> 22u) & 0x0fu) +
                          NPU_MATRIX_ULTRA_COMPACT_SHIFT_MIN);
        encoded_zero = (encoded_entry >> 26u) & 0x0fu;
        entry->multiplier = multiplier;
        entry->shift = shift;
        entry->weight_zero_point = encoded_zero < 8u
            ? (int8_t)encoded_zero : (int8_t)(encoded_zero - 16u);
        entry->weight_sum = 0;
        return multiplier != 0u ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
    }

    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, addr, &multiplier);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    status = npu_memory_read_u8(
        model, NPU_SPACE_L1, addr + 4u, &shift);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    status = npu_memory_read_u8(
        model, NPU_SPACE_L1, addr + 5u, &weight_zero_point);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    status = npu_memory_read_i16(
        model, NPU_SPACE_L1, addr + 6u, &weight_sum);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (desc->direct_compact_requant != 0u) {
        if ((weight_zero_point & 0xf0u) !=
                NPU_MATRIX_COMPACT_REQUANT_MARKER ||
            (shift >> 6u) != header->output_dtype) {
            return NPU_STATUS_BAD_DESC;
        }
        shift &= 0x3fu;
        weight_zero_point &= 0x0fu;
        if (weight_zero_point >= 8u) {
            weight_zero_point |= 0xf0u;
        }
    }
    if (multiplier == 0u || multiplier > 0x7fffffffu ||
        shift == 0u || shift > 63u ||
        !((weight_zero_point <= 7u) || weight_zero_point >= 0xf8u)) {
        return NPU_STATUS_BAD_DESC;
    }
    entry->multiplier = multiplier;
    entry->shift = shift;
    entry->weight_zero_point = weight_zero_point <= 7u
        ? (int8_t)weight_zero_point
        : (int8_t)(-1 - (int32_t)(0xffu - weight_zero_point));
    entry->weight_sum = (int16_t)weight_sum;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_bias(const npu_model_t *model,
                                    const npu_matrix_desc_t *desc,
                                    uint32_t n,
                                    int32_t *bias)
{
    uint64_t offset;
    uint64_t addr;

    if (desc->bias_enable == 0u) {
        *bias = 0;
        return NPU_STATUS_SUCCESS;
    }
    if (desc->bias_count != desc->n ||
        desc->bias_stride_bytes < 4u) {
        return NPU_STATUS_BAD_DESC;
    }
    offset = (uint64_t)n * desc->bias_stride_bytes;
    if (UINT64_MAX - desc->bias_addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    addr = desc->bias_addr + offset;
    return npu_memory_read_i32(model, NPU_SPACE_L1, addr, bias);
}

static npu_status_t npu_matrix_accumulator(npu_model_t *model,
                                           const npu_matrix_desc_t *desc,
                                           uint32_t batch,
                                           uint32_t m,
                                           uint32_t n,
                                           int32_t *accumulator,
                                           int count_saturation)
{
    uint32_t k;
    int32_t a;
    int32_t b;
    int32_t bias;
    int32_t old_value;
    int64_t sum = 0;
    int64_t with_aux;
    npu_status_t status;

    for (k = 0u; k < desc->k; k++) {
        status = npu_matrix_read_a(model, desc, batch, m, k, &a);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        status = npu_matrix_read_b(model, desc, batch, k, n, &b);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        sum += (int64_t)a * b;
    }
    status = npu_matrix_bias(model, desc, n, &bias);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    with_aux = sum + bias;

    if (desc->direct_panel_layout != 0u &&
        desc->direct_accumulate_c != 0u && desc->requant_enable == 0u) {
        status = npu_matrix_direct_read_c(
            model, desc, m, n, &old_value);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        with_aux += old_value;
    } else if (desc->residual_enable != 0u ||
        desc->accum_from_src2 != 0u) {
        status = npu_tensor_read(model, &desc->src2, batch, m, n,
                                 &old_value);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        with_aux += old_value;
    }
    return npu_cast_integer(count_saturation != 0 ? model
                                                  : (npu_model_t *)0,
                            with_aux, NPU_DTYPE_INT32,
                            desc->overflow_mode, accumulator);
}

static npu_status_t npu_matrix_write_result(npu_model_t *model,
                                            const npu_matrix_desc_t *desc,
                                            uint32_t batch,
                                            uint32_t m,
                                            uint32_t n,
                                            int32_t accumulator)
{
    npu_requant_t requant;
    int64_t value = accumulator;
    int64_t shifted;
    int32_t output;
    npu_status_t status;

    if (desc->direct_panel_layout != 0u) {
        uint64_t offset;

        if (desc->c.dtype != NPU_DTYPE_INT32 || batch != 0u ||
            desc->relu_enable != 0u || desc->requant_enable != 0u ||
            desc->bias_enable != 0u || desc->residual_enable != 0u ||
            desc->accum_from_src2 != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        status = npu_cast_integer(model, accumulator, NPU_DTYPE_INT32,
                                  desc->overflow_mode, &output);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        status = npu_matrix_direct_c_offset(desc, m, n, &offset);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (offset > desc->c.region_bytes ||
            4u > desc->c.region_bytes - offset ||
            UINT64_MAX - desc->c.addr < offset) {
            return NPU_STATUS_ADDR_FAULT;
        }
        return npu_memory_write_i32(
            model, desc->c.space, desc->c.addr + offset, output);
    }

    if (desc->relu_enable != 0u && value < 0) {
        value = 0;
    }
    if (desc->c.dtype == NPU_DTYPE_INT32) {
        status = npu_cast_integer(model, value, NPU_DTYPE_INT32,
                                  desc->overflow_mode, &output);
    } else {
        status = npu_matrix_read_requant(model, desc, n, &requant);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        shifted = npu_round_shift(value * (int64_t)requant.multiplier,
                                  requant.shift,
                                  desc->round_mode);
        if (desc->output_zero_point > 0 &&
            shifted > INT64_MAX - desc->output_zero_point) {
            shifted = INT64_MAX;
        } else if (desc->output_zero_point < 0 &&
                   shifted < INT64_MIN - desc->output_zero_point) {
            shifted = INT64_MIN;
        } else {
            shifted += desc->output_zero_point;
        }
        status = npu_cast_integer(model, shifted, desc->c.dtype,
                                  NPU_OVERFLOW_SATURATE, &output);
    }
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    return npu_tensor_write(model, &desc->c, batch, m, n, output);
}

static npu_status_t npu_matrix_direct_block_partials(
    npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint64_t *progress)
{
    uint32_t block;
    uint32_t column;
    uint32_t k;
    uint32_t k_begin;
    uint32_t k_end;
    int32_t a;
    int32_t b;
    int32_t output;
    int64_t sum;
    uint64_t offset;
    npu_status_t status;
    uint32_t block_k = desc->direct_b_q6 != 0u ? 16u : 32u;

    for (block = 0u; block < (desc->k + block_k - 1u) / block_k; block++) {
        k_begin = block * block_k;
        k_end = k_begin + block_k;
        if (k_end > desc->k) {
            k_end = desc->k;
        }
        for (column = 0u; column < desc->n; column++) {
            sum = 0;
            for (k = k_begin; k < k_end; k++) {
                status = npu_matrix_read_a(model, desc, 0u, 0u, k, &a);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                status = npu_matrix_read_b(model, desc, 0u, k, column, &b);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                sum += (int64_t)a * b;
            }
            status = npu_cast_integer(
                model, sum, NPU_DTYPE_INT32, desc->overflow_mode, &output);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            offset = (uint64_t)block * 64u + (uint64_t)column * 4u;
            if (offset > desc->c.region_bytes ||
                4u > desc->c.region_bytes - offset ||
                UINT64_MAX - desc->c.addr < offset) {
                return NPU_STATUS_ADDR_FAULT;
            }
            status = npu_memory_write_i32(
                model, desc->c.space, desc->c.addr + offset, output);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
        for (column = desc->n; column < 16u; column++) {
            offset = (uint64_t)block * 64u + (uint64_t)column * 4u;
            status = npu_memory_write_i32(
                model, desc->c.space, desc->c.addr + offset, 0);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_direct_write_quantized(
    npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint8_t dtype,
    uint32_t column,
    int32_t value)
{
    uint64_t offset;
    uint8_t byte_value;
    uint8_t packed;
    npu_status_t status;

    if (dtype == NPU_DTYPE_INT4) {
        offset = column / 2u;
    } else {
        offset = (uint64_t)column * npu_dtype_bytes(dtype);
    }
    if (offset >= desc->c.region_bytes ||
        UINT64_MAX - desc->c.addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    if (dtype == NPU_DTYPE_INT4) {
        status = npu_memory_read_u8(
            model, desc->c.space, desc->c.addr + offset, &packed);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        byte_value = (uint8_t)value & 0x0fu;
        packed = (column & 1u) == 0u
            ? (uint8_t)((packed & 0xf0u) | byte_value)
            : (uint8_t)((packed & 0x0fu) | (uint8_t)(byte_value << 4u));
        return npu_memory_write_u8(
            model, desc->c.space, desc->c.addr + offset, packed);
    }
    if (dtype == NPU_DTYPE_INT8) {
        return npu_memory_write_u8(
            model, desc->c.space, desc->c.addr + offset, (uint8_t)value);
    }
    if (dtype == NPU_DTYPE_INT16) {
        return npu_memory_write_i16(
            model, desc->c.space, desc->c.addr + offset, value);
    }
    return npu_memory_write_i32(
        model, desc->c.space, desc->c.addr + offset, value);
}

static npu_status_t npu_matrix_direct_requant_execute(
    npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint64_t *progress)
{
    npu_matrix_direct_requant_header_t header;
    npu_matrix_direct_requant_entry_t entry[16];
    int32_t accumulator[16];
    int32_t prior[16] = {0};
    int32_t activation;
    int32_t activation_sum = 0;
    uint32_t column;
    uint32_t k;
    int64_t corrected;
    int64_t shifted;
    int32_t corrected_i32;
    int32_t output;
    npu_status_t status;

    status = npu_matrix_direct_read_requant_header(model, desc, &header);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    for (k = 0u; k < desc->k; k++) {
        status = npu_matrix_direct_read_a(
            model, desc, 0u, k, &activation);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        activation_sum += activation;
    }
    for (column = 0u; column < desc->n; column++) {
        status = npu_matrix_direct_read_requant_entry(
            model, desc, &header, column, &entry[column]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (desc->direct_accumulate_c != 0u) {
            status = npu_matrix_direct_read_c(
                model, desc, 0u, column, &prior[column]);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        status = npu_matrix_accumulator(
            model, desc, 0u, 0u, column, &accumulator[column], 1);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    for (column = 0u; column < desc->n; column++) {
        corrected = (int64_t)accumulator[column]
            - (int64_t)entry[column].weight_zero_point * activation_sum
            - (int64_t)header.input_zero_point * entry[column].weight_sum
            + (int64_t)desc->k * header.input_zero_point *
                entry[column].weight_zero_point;
        status = npu_cast_integer(
            model, corrected, NPU_DTYPE_INT32,
            NPU_OVERFLOW_SATURATE, &corrected_i32);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        shifted = npu_round_shift(
            (int64_t)corrected_i32 * entry[column].multiplier,
            (int8_t)entry[column].shift, NPU_ROUND_NEAREST_EVEN);
        shifted += prior[column];
        shifted += header.output_zero_point;
        if (shifted < header.activation_min) {
            output = header.activation_min;
        } else if (shifted > header.activation_max) {
            output = header.activation_max;
        } else {
            output = (int32_t)shifted;
        }
        status = npu_matrix_direct_write_quantized(
            model, desc, header.output_dtype, column, output);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        (*progress)++;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_direct_grouped_requant_execute(
    npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint64_t *progress)
{
    npu_matrix_desc_t group_desc;
    uint32_t group;
    uint32_t group_count = desc->k / 128u;
    uint64_t group_progress;
    npu_status_t status;

    for (group = 0u; group < group_count; group++) {
        group_desc = *desc;
        group_desc.k = 128u;
        group_desc.a.addr = desc->a.addr + (uint64_t)group * 128u;
        group_desc.a.region_bytes = 128u;
        group_desc.b.addr = desc->b.addr + (uint64_t)group * 1024u;
        group_desc.b.region_bytes = 1024u;
        group_desc.requant_addr = desc->requant_addr + (uint64_t)group *
            (desc->direct_ultra_compact_requant != 0u
                 ? 64u
                 : (desc->direct_compact_requant != 0u ? 128u : 192u));
        group_desc.direct_awq_grouped_requant = 0u;
        if (group != 0u) {
            group_desc.direct_accumulate_c = 1u;
        }
        group_progress = 0u;
        status = npu_matrix_direct_requant_execute(
            model, &group_desc, &group_progress);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        *progress += group_progress;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_matrix_mqr4_uwide_t npu_matrix_mqr4_magnitude(
    npu_matrix_mqr4_wide_t value)
{
    return value < 0
        ? (npu_matrix_mqr4_uwide_t)(-(value + 1)) + 1u
        : (npu_matrix_mqr4_uwide_t)value;
}

static npu_status_t npu_matrix_mqr4_add(
    npu_matrix_mqr4_wide_t left,
    npu_matrix_mqr4_wide_t right,
    npu_matrix_mqr4_wide_t *result)
{
    const npu_matrix_mqr4_uwide_t sign =
        (npu_matrix_mqr4_uwide_t)1u << 127u;
    const npu_matrix_mqr4_wide_t maximum =
        (npu_matrix_mqr4_wide_t)(sign - 1u);
    const npu_matrix_mqr4_wide_t minimum = -maximum - 1;

    if (result == (npu_matrix_mqr4_wide_t *)0 ||
        (right > 0 && left > maximum - right) ||
        (right < 0 && left < minimum - right)) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    *result = left + right;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_shift_left(
    npu_matrix_mqr4_wide_t value,
    uint32_t shift,
    npu_matrix_mqr4_wide_t *result)
{
    const npu_matrix_mqr4_uwide_t sign =
        (npu_matrix_mqr4_uwide_t)1u << 127u;
    npu_matrix_mqr4_uwide_t magnitude;
    npu_matrix_mqr4_uwide_t limit;

    if (result == (npu_matrix_mqr4_wide_t *)0 || shift > 126u) {
        return NPU_STATUS_BAD_DESC;
    }
    magnitude = npu_matrix_mqr4_magnitude(value);
    limit = value < 0 ? sign : sign - 1u;
    if (shift != 0u && magnitude > (limit >> shift)) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    magnitude <<= shift;
    if (value >= 0) {
        *result = (npu_matrix_mqr4_wide_t)magnitude;
    } else if (magnitude == sign) {
        *result = -(npu_matrix_mqr4_wide_t)(sign - 1u) - 1;
    } else {
        *result = -(npu_matrix_mqr4_wide_t)magnitude;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_mul_positive(
    npu_matrix_mqr4_wide_t value, uint32_t multiplier,
    npu_matrix_mqr4_wide_t *result)
{
    const npu_matrix_mqr4_uwide_t sign =
        (npu_matrix_mqr4_uwide_t)1u << 127u;
    npu_matrix_mqr4_uwide_t magnitude;
    npu_matrix_mqr4_uwide_t limit;

    if (result == (npu_matrix_mqr4_wide_t *)0 || multiplier == 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    magnitude = npu_matrix_mqr4_magnitude(value);
    limit = value < 0 ? sign : sign - 1u;
    if (magnitude > limit / multiplier) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    magnitude *= multiplier;
    if (value >= 0) {
        *result = (npu_matrix_mqr4_wide_t)magnitude;
    } else if (magnitude == sign) {
        *result = -(npu_matrix_mqr4_wide_t)(sign - 1u) - 1;
    } else {
        *result = -(npu_matrix_mqr4_wide_t)magnitude;
    }
    return NPU_STATUS_SUCCESS;
}

static int64_t npu_matrix_mqr4_round_shift(
    npu_matrix_mqr4_wide_t value,
    uint32_t shift)
{
    npu_matrix_mqr4_uwide_t magnitude =
        npu_matrix_mqr4_magnitude(value);
    npu_matrix_mqr4_uwide_t quotient;
    npu_matrix_mqr4_uwide_t mask =
        ((npu_matrix_mqr4_uwide_t)1u << shift) - 1u;
    npu_matrix_mqr4_uwide_t remainder = magnitude & mask;
    npu_matrix_mqr4_uwide_t halfway;
    int64_t rounded;

    if (shift == 0u) {
        if (magnitude > (npu_matrix_mqr4_uwide_t)INT64_MAX +
                (value < 0 ? 1u : 0u)) {
            return value < 0 ? INT64_MIN : INT64_MAX;
        }
        if (value < 0 && magnitude ==
                (npu_matrix_mqr4_uwide_t)INT64_MAX + 1u) {
            return INT64_MIN;
        }
        rounded = (int64_t)magnitude;
        return value < 0 ? -rounded : rounded;
    }
    quotient = magnitude >> shift;
    halfway = (npu_matrix_mqr4_uwide_t)1u << (shift - 1u);

    quotient += remainder > halfway ||
        (remainder == halfway && (quotient & 1u) != 0u);
    if (quotient > (npu_matrix_mqr4_uwide_t)INT64_MAX +
            (value < 0 ? 1u : 0u)) {
        return value < 0 ? INT64_MIN : INT64_MAX;
    }
    if (value < 0 && quotient ==
            (npu_matrix_mqr4_uwide_t)INT64_MAX + 1u) {
        return INT64_MIN;
    }
    rounded = (int64_t)quotient;
    return value < 0 ? -rounded : rounded;
}

static npu_status_t npu_matrix_mqr4_write_wide(
    npu_model_t *model,
    const npu_tensor_t *tensor,
    uint32_t column,
    npu_matrix_mqr4_wide_t value)
{
    npu_matrix_mqr4_uwide_t raw = (npu_matrix_mqr4_uwide_t)value;
    uint64_t offset = (uint64_t)column * NPU_MATRIX_MQR4_WIDE_BYTES;
    uint32_t byte;
    npu_status_t status;

    if (offset > tensor->region_bytes ||
        NPU_MATRIX_MQR4_WIDE_BYTES > tensor->region_bytes - offset ||
        UINT64_MAX - tensor->addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (byte = 0u; byte < NPU_MATRIX_MQR4_WIDE_BYTES; byte++) {
        status = npu_memory_write_u8(
            model, tensor->space, tensor->addr + offset + byte,
            (uint8_t)(raw >> (byte * 8u)));
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_read_wide(
    const npu_model_t *model,
    const npu_tensor_t *tensor,
    uint32_t column,
    npu_matrix_mqr4_wide_t *value)
{
    const npu_matrix_mqr4_uwide_t sign =
        (npu_matrix_mqr4_uwide_t)1u << 127u;
    npu_matrix_mqr4_uwide_t raw = 0u;
    uint64_t offset = (uint64_t)column * NPU_MATRIX_MQR4_WIDE_BYTES;
    uint32_t byte;
    uint8_t part;
    npu_status_t status;

    if (value == (npu_matrix_mqr4_wide_t *)0 ||
        offset > tensor->region_bytes ||
        NPU_MATRIX_MQR4_WIDE_BYTES > tensor->region_bytes - offset ||
        UINT64_MAX - tensor->addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (byte = 0u; byte < NPU_MATRIX_MQR4_WIDE_BYTES; byte++) {
        status = npu_memory_read_u8(
            model, tensor->space, tensor->addr + offset + byte, &part);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        raw |= (npu_matrix_mqr4_uwide_t)part << (byte * 8u);
    }
    *value = (raw & sign) == 0u
        ? (npu_matrix_mqr4_wide_t)raw
        : -1 - (npu_matrix_mqr4_wide_t)(~raw);
    return NPU_STATUS_SUCCESS;
}

/* Descriptor v3 matches the RTL accumulator width and stores one signed
 * 64-bit L1 beat per tile column.  Version 2 keeps the original 128-bit ABI
 * so existing packages remain executable. */
static npu_status_t npu_matrix_mqr4_tiled_write_wide(
    npu_model_t *model,
    const npu_matrix_mqr4_desc_t *desc,
    uint32_t column,
    npu_matrix_mqr4_wide_t value)
{
    uint64_t raw;
    uint64_t offset;
    uint32_t byte;
    npu_status_t status;

    if (desc->descriptor_version !=
            NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE) {
        return npu_matrix_mqr4_write_wide(
            model, &desc->wide_accumulators, column, value);
    }
    if (value < (npu_matrix_mqr4_wide_t)INT64_MIN ||
        value > (npu_matrix_mqr4_wide_t)INT64_MAX) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    raw = (uint64_t)(int64_t)value;
    offset = (uint64_t)column * NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES;
    if (offset > desc->wide_accumulators.region_bytes ||
        NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES >
            desc->wide_accumulators.region_bytes - offset ||
        UINT64_MAX - desc->wide_accumulators.addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (byte = 0u; byte < NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES; byte++) {
        status = npu_memory_write_u8(
            model, desc->wide_accumulators.space,
            desc->wide_accumulators.addr + offset + byte,
            (uint8_t)(raw >> (byte * 8u)));
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_tiled_read_wide(
    const npu_model_t *model,
    const npu_matrix_mqr4_desc_t *desc,
    uint32_t column,
    npu_matrix_mqr4_wide_t *value)
{
    uint64_t raw = 0u;
    uint64_t offset;
    uint32_t byte;
    uint8_t part;
    npu_status_t status;

    if (desc->descriptor_version !=
            NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE) {
        return npu_matrix_mqr4_read_wide(
            model, &desc->wide_accumulators, column, value);
    }
    offset = (uint64_t)column * NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES;
    if (value == (npu_matrix_mqr4_wide_t *)0 ||
        offset > desc->wide_accumulators.region_bytes ||
        NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES >
            desc->wide_accumulators.region_bytes - offset ||
        UINT64_MAX - desc->wide_accumulators.addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (byte = 0u; byte < NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES; byte++) {
        status = npu_memory_read_u8(
            model, desc->wide_accumulators.space,
            desc->wide_accumulators.addr + offset + byte, &part);
        if (status != NPU_STATUS_SUCCESS) return status;
        raw |= (uint64_t)part << (byte * 8u);
    }
    *value = (raw & (UINT64_C(1) << 63u)) == 0u
        ? (npu_matrix_mqr4_wide_t)raw
        : -1 - (npu_matrix_mqr4_wide_t)(~raw);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_read_float(
    const npu_model_t *model,
    npu_space_t space,
    uint64_t addr,
    float *value)
{
    npu_matrix_mqr4_float_bits_t bits;
    npu_status_t status;

    if (value == (float *)0) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_memory_read_u32(model, space, addr, &bits.bits);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    *value = bits.value;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_write_float(
    npu_model_t *model,
    npu_space_t space,
    uint64_t addr,
    float value)
{
    npu_matrix_mqr4_float_bits_t bits;
    uint32_t byte;
    npu_status_t status;

    bits.value = value;
    for (byte = 0u; byte < 4u; byte++) {
        status = npu_memory_write_u8(
            model, space, addr + byte,
            (uint8_t)(bits.bits >> (byte * 8u)));
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_fixed_point(
    double value,
    int32_t *multiplier,
    uint8_t *shift)
{
    double significand;
    int exponent;
    int fixed_shift;
    int64_t fixed_multiplier;

    if (multiplier == (int32_t *)0 || shift == (uint8_t *)0 ||
        !isfinite(value) || value <= 0.0) {
        return NPU_STATUS_BAD_DESC;
    }
    significand = frexp(value, &exponent);
    fixed_multiplier = (int64_t)floor(
        significand * 2147483648.0 + 0.5);
    if (fixed_multiplier == INT64_C(2147483648)) {
        fixed_multiplier >>= 1;
        exponent++;
    }
    fixed_shift = 31 - exponent;
    if (fixed_multiplier < 1 || fixed_multiplier > INT32_MAX ||
        fixed_shift < 1 || fixed_shift > 63) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    *multiplier = (int32_t)fixed_multiplier;
    *shift = (uint8_t)fixed_shift;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_read_entry(
    const npu_model_t *model,
    const npu_matrix_mqr4_desc_t *desc,
    uint32_t group,
    uint32_t column,
    npu_matrix_mqr4_entry_t *entry)
{
    uint64_t index = (uint64_t)group * desc->n + column;
    uint64_t offset = NPU_MATRIX_MQR4_HEADER_BYTES +
        index * NPU_MATRIX_MQR4_ENTRY_BYTES;
    uint8_t raw_zero;
    uint8_t reserved;
    uint32_t byte;
    npu_status_t status;

    if (entry == (npu_matrix_mqr4_entry_t *)0 ||
        offset > desc->profile_region_bytes ||
        NPU_MATRIX_MQR4_ENTRY_BYTES > desc->profile_region_bytes - offset ||
        UINT64_MAX - desc->profile_addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    status = npu_matrix_mqr4_read_float(
        model, desc->profile_space, desc->profile_addr + offset,
        &entry->scale);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    status = npu_memory_read_u8(
        model, desc->profile_space, desc->profile_addr + offset + 4u,
        &raw_zero);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    entry->zero_point = (raw_zero & 0x80u) != 0u
        ? (int8_t)(-1 - (int32_t)(0xffu - raw_zero))
        : (int8_t)raw_zero;
    for (byte = 5u; byte < NPU_MATRIX_MQR4_ENTRY_BYTES; byte++) {
        status = npu_memory_read_u8(
            model, desc->profile_space, desc->profile_addr + offset + byte,
            &reserved);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (reserved != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
    }
    if (!isfinite(entry->scale) || entry->scale <= 0.0f ||
        entry->zero_point < -8 || entry->zero_point > 7) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_read_weight(
    const npu_model_t *model,
    const npu_matrix_mqr4_desc_t *desc,
    uint32_t group,
    uint32_t inner,
    uint32_t column,
    int32_t *value)
{
    uint64_t n_tiles = ((uint64_t)desc->n + 15u) / 16u;
    uint64_t tile = column / 16u;
    uint64_t lane = column % 16u;
    uint64_t panel = (uint64_t)group * n_tiles + tile;

    if (desc->descriptor_version == NPU_MATRIX_MQR4_DESC_VERSION_TILED ||
        desc->descriptor_version ==
            NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE) {
        if (column < desc->tile_column_base ||
            column >= desc->tile_column_base + desc->tile_columns) {
            return NPU_STATUS_BAD_DESC;
        }
        lane = column - desc->tile_column_base;
        panel = group;
    }
    uint64_t offset = panel * 1024u + (uint64_t)(inner / 8u) * 64u +
        (uint64_t)(inner % 8u) * 8u + lane / 2u;
    uint8_t packed;
    uint8_t nibble;
    npu_status_t status;

    if (value == (int32_t *)0 || offset >= desc->weights.region_bytes ||
        UINT64_MAX - desc->weights.addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    status = npu_memory_read_u8(
        model, desc->weights.space, desc->weights.addr + offset, &packed);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    nibble = (lane & 1u) != 0u ? packed >> 4u : packed & 0x0fu;
    *value = (nibble & 8u) != 0u ? (int32_t)nibble - 16 : nibble;
    return NPU_STATUS_SUCCESS;
}

static const uint8_t *npu_matrix_mqr4_direct_read(
    const npu_model_t *model,
    npu_space_t space,
    uint64_t addr,
    uint64_t bytes)
{
    size_t size;
    const uint8_t *base;

    if (model->internal_bus_trace != (void *)0) {
        return (const uint8_t *)0;
    }
    if (space == NPU_SPACE_L1) {
        base = model->l1;
        size = model->l1_size;
    } else if (space == NPU_SPACE_DDR) {
        base = model->ddr;
        size = model->ddr_size;
    } else {
        return (const uint8_t *)0;
    }
    if (addr > (uint64_t)size || bytes > (uint64_t)size - addr) {
        return (const uint8_t *)0;
    }
    return base + (size_t)addr;
}

static uint8_t *npu_matrix_mqr4_direct_write(
    npu_model_t *model,
    npu_space_t space,
    uint64_t addr,
    uint64_t bytes)
{
    return (uint8_t *)npu_matrix_mqr4_direct_read(
        model, space, addr, bytes);
}

static void npu_matrix_mqr4_direct_entry(
    const uint8_t *profile,
    uint32_t columns,
    uint32_t group,
    uint32_t column,
    npu_matrix_mqr4_entry_t *entry)
{
    const uint8_t *raw = profile + NPU_MATRIX_MQR4_HEADER_BYTES +
        ((size_t)group * columns + column) * NPU_MATRIX_MQR4_ENTRY_BYTES;

    (void)memcpy(&entry->scale, raw, sizeof(entry->scale));
    entry->zero_point = (raw[4] & 0x80u) != 0u
        ? (int8_t)(-1 - (int32_t)(0xffu - raw[4]))
        : (int8_t)raw[4];
}

/* Execute one independent 16-column panel in the native, trace-free model.
 * The helper has no model-global writes: callers may evaluate different
 * column tiles concurrently while retaining the exact group/K order within
 * every output accumulator. */
static npu_status_t npu_matrix_mqr4_direct_tile(
    const npu_matrix_mqr4_desc_t *desc,
    const uint8_t *weights,
    const uint8_t *profile,
    const uint8_t *activation_codes,
    const uint8_t *common_shifts,
    const uint8_t *bias,
    uint8_t *wide,
    uint32_t group_count,
    uint64_t tile_count,
    uint32_t tile,
    uint32_t row_shift,
    double activation_scale,
    uint8_t bias_enable)
{
    npu_matrix_mqr4_wide_t accumulators[16] = {0};
    uint32_t lanes = desc->n - tile * 16u;
    uint32_t group;
    uint32_t inner;
    uint32_t lane;

    if (lanes > 16u) {
        lanes = 16u;
    }
    for (group = 0u; group < group_count; group++) {
        npu_matrix_mqr4_entry_t entries[16];
        int32_t partials[16] = {0};
        const uint8_t *panel = weights +
            ((size_t)group * tile_count + tile) * 1024u;

        for (lane = 0u; lane < lanes; lane++) {
            npu_matrix_mqr4_direct_entry(
                profile, desc->n, group, tile * 16u + lane,
                &entries[lane]);
        }
        for (inner = 0u; inner < NPU_MATRIX_MQR4_GROUP_SIZE; inner++) {
            uint8_t activation_raw = activation_codes[
                group * NPU_MATRIX_MQR4_GROUP_SIZE + inner];
            int32_t activation = (activation_raw & 0x80u) != 0u
                ? -1 - (int32_t)(0xffu - activation_raw)
                : activation_raw;
            const uint8_t *packed_row = panel +
                (size_t)(inner / 8u) * 64u +
                (size_t)(inner % 8u) * 8u;

            for (lane = 0u; lane < lanes; lane += 2u) {
                uint8_t packed = packed_row[lane >> 1u];
                uint8_t low = packed & 0x0fu;
                uint8_t high = packed >> 4u;
                int32_t weight0 = (low & 8u) != 0u
                    ? (int32_t)low - 16 : low;

                partials[lane] += activation *
                    (weight0 - entries[lane].zero_point);
                if (lane + 1u < lanes) {
                    int32_t weight1 = (high & 8u) != 0u
                        ? (int32_t)high - 16 : high;
                    partials[lane + 1u] += activation *
                        (weight1 - entries[lane + 1u].zero_point);
                }
            }
        }
        for (lane = 0u; lane < lanes; lane++) {
            uint32_t global_column = tile * 16u + lane;
            uint8_t common_shift = common_shifts[global_column];
            double rounded = nearbyint(ldexp(
                activation_scale * (double)entries[lane].scale,
                common_shift));
            npu_matrix_mqr4_wide_t product;
            npu_status_t status;

            if (!isfinite(rounded) || rounded < 1.0 ||
                rounded > (double)INT32_MAX) {
                return NPU_STATUS_NUMERIC_EXCEPTION;
            }
            product = (npu_matrix_mqr4_wide_t)partials[lane] *
                (int32_t)rounded;
            status = npu_matrix_mqr4_add(
                accumulators[lane], product, &accumulators[lane]);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    for (lane = 0u; lane < lanes; lane++) {
        uint32_t global_column = tile * 16u + lane;
        uint8_t common_shift = common_shifts[global_column];
        npu_matrix_mqr4_wide_t aligned;
        npu_matrix_mqr4_uwide_t raw;
        npu_status_t status;
        uint32_t byte;

        if (bias_enable != 0u) {
            float bias_value;
            long double scaled_bias;
            npu_matrix_mqr4_wide_t rounded_bias;

            (void)memcpy(
                &bias_value, bias + (size_t)global_column * 4u,
                sizeof(bias_value));
            scaled_bias = ldexpl((long double)bias_value, common_shift);
            if (!isfinite(bias_value) || !isfinite(scaled_bias) ||
                fabsl(scaled_bias) >= ldexpl(1.0L, 126)) {
                return NPU_STATUS_NUMERIC_EXCEPTION;
            }
            rounded_bias = (npu_matrix_mqr4_wide_t)nearbyintl(scaled_bias);
            status = npu_matrix_mqr4_add(
                accumulators[lane], rounded_bias, &accumulators[lane]);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        status = npu_matrix_mqr4_shift_left(
            accumulators[lane], row_shift - common_shift, &aligned);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        raw = (npu_matrix_mqr4_uwide_t)aligned;
        for (byte = 0u; byte < NPU_MATRIX_MQR4_WIDE_BYTES; byte++) {
            wide[(size_t)global_column * NPU_MATRIX_MQR4_WIDE_BYTES + byte] =
                (uint8_t)(raw >> (byte * 8u));
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_validate(
    const npu_model_t *model,
    const npu_matrix_mqr4_desc_t *desc,
    float *clipping_ratio,
    uint8_t *bias_enable)
{
    uint32_t word[16];
    uint32_t group_count;
    uint32_t index;
    uint64_t profile_bytes;
    uint64_t weight_bytes;
    npu_matrix_mqr4_float_bits_t clipping;
    npu_matrix_mqr4_entry_t entry;
    const uint8_t *profile_direct;
    npu_status_t status;

    if (model == (const npu_model_t *)0 ||
        desc == (const npu_matrix_mqr4_desc_t *)0 ||
        clipping_ratio == (float *)0 || bias_enable == (uint8_t *)0 ||
        desc->rows != 1u || desc->n == 0u || desc->k < 256u ||
        desc->n > (1u << 20u) ||
        desc->k > 4864u ||
        (desc->k % NPU_MATRIX_MQR4_GROUP_SIZE) != 0u ||
        desc->source.dtype != NPU_DTYPE_INT32 ||
        desc->weights.dtype != NPU_DTYPE_INT4 ||
        desc->output.dtype != NPU_DTYPE_INT16 ||
        desc->activation_codes.dtype != NPU_DTYPE_INT8 ||
        desc->common_shifts.dtype != NPU_DTYPE_INT8 ||
        desc->wide_accumulators.dtype != NPU_DTYPE_INT32 ||
        desc->source.space != NPU_SPACE_L1 ||
        desc->activation_codes.space != NPU_SPACE_L1 ||
        desc->profile_space > NPU_SPACE_DDR ||
        desc->bias_space > NPU_SPACE_DDR ||
        desc->output_scale_space > NPU_SPACE_DDR ||
        desc->weights.space > NPU_SPACE_DDR ||
        desc->output.space > NPU_SPACE_DDR ||
        desc->common_shifts.space > NPU_SPACE_DDR ||
        desc->wide_accumulators.space > NPU_SPACE_DDR ||
        desc->source.region_bytes < (uint64_t)desc->k * 4u ||
        desc->activation_codes.region_bytes < desc->k ||
        desc->output.region_bytes < (uint64_t)desc->n * 2u ||
        desc->common_shifts.region_bytes < desc->n ||
        desc->wide_accumulators.region_bytes <
            (uint64_t)desc->n * NPU_MATRIX_MQR4_WIDE_BYTES ||
        desc->output_scale_region_bytes < 4u) {
        return NPU_STATUS_BAD_DESC;
    }
    group_count = desc->k / NPU_MATRIX_MQR4_GROUP_SIZE;
    profile_bytes = NPU_MATRIX_MQR4_HEADER_BYTES +
        (uint64_t)group_count * desc->n * NPU_MATRIX_MQR4_ENTRY_BYTES;
    weight_bytes = (uint64_t)group_count *
        (((uint64_t)desc->n + 15u) / 16u) * 1024u;
    if (desc->profile_region_bytes < profile_bytes ||
        desc->weights.region_bytes < weight_bytes ||
        UINT64_MAX - desc->profile_addr < profile_bytes ||
        UINT64_MAX - desc->weights.addr < weight_bytes ||
        UINT64_MAX - desc->source.addr < (uint64_t)desc->k * 4u ||
        UINT64_MAX - desc->activation_codes.addr < desc->k ||
        UINT64_MAX - desc->output.addr < (uint64_t)desc->n * 2u ||
        UINT64_MAX - desc->common_shifts.addr < desc->n ||
        UINT64_MAX - desc->wide_accumulators.addr <
            (uint64_t)desc->n * NPU_MATRIX_MQR4_WIDE_BYTES ||
        UINT64_MAX - desc->output_scale_addr < 4u) {
        return NPU_STATUS_BAD_DESC;
    }
    profile_direct = npu_matrix_mqr4_direct_read(
        model, desc->profile_space, desc->profile_addr, profile_bytes);
    if (profile_direct != (const uint8_t *)0) {
        (void)memcpy(word, profile_direct, sizeof(word));
    } else {
        for (index = 0u; index < 16u; index++) {
            status = npu_memory_read_u32(
                model, desc->profile_space,
                desc->profile_addr + (uint64_t)index * 4u, &word[index]);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    clipping.bits = word[6];
    if (word[0] != NPU_MATRIX_MQR4_MAGIC ||
        word[1] != NPU_MATRIX_MQR4_VERSION ||
        word[2] != NPU_MATRIX_MQR4_GROUP_SIZE ||
        word[3] != group_count || word[4] != desc->n ||
        (word[5] & ~1u) != 0u ||
        word[7] != NPU_MATRIX_MQR4_ENTRY_BYTES ||
        !isfinite(clipping.value) || clipping.value <= 0.0f ||
        clipping.value > 1.0f) {
        return NPU_STATUS_BAD_DESC;
    }
    for (index = 8u; index < 16u; index++) {
        if (word[index] != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
    }
    *bias_enable = (uint8_t)(word[5] & 1u);
    if (*bias_enable != 0u &&
        (desc->bias_region_bytes < (uint64_t)desc->n * 4u ||
         UINT64_MAX - desc->bias_addr < (uint64_t)desc->n * 4u)) {
        return NPU_STATUS_BAD_DESC;
    }
    for (index = 0u; index < group_count * desc->n; index++) {
        if (profile_direct != (const uint8_t *)0) {
            const uint8_t *raw = profile_direct +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                (size_t)index * NPU_MATRIX_MQR4_ENTRY_BYTES;
            uint32_t reserved;

            npu_matrix_mqr4_direct_entry(
                profile_direct, desc->n, index / desc->n,
                index % desc->n, &entry);
            (void)memcpy(&reserved, raw + 4u, sizeof(reserved));
            if (!isfinite(entry.scale) || entry.scale <= 0.0f ||
                entry.zero_point < -8 || entry.zero_point > 7 ||
                (reserved & UINT32_C(0xffffff00)) != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
        } else {
            status = npu_matrix_mqr4_read_entry(
                model, desc, index / desc->n, index % desc->n, &entry);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    *clipping_ratio = clipping.value;
    return NPU_STATUS_SUCCESS;
}

npu_status_t npu_matrix_mqr4_wide_dynamic_execute(
    npu_model_t *model,
    const npu_matrix_mqr4_desc_t *desc,
    npu_matrix_mqr4_trace_t *trace,
    uint64_t *progress)
{
    npu_matrix_mqr4_uwide_t maximum = 0u;
    double activation_scale;
    double maximum_input = 0.0;
    float clipping_ratio;
    float source_value;
    float bias_value;
    float output_scale;
    uint32_t group_count;
    uint32_t row_shift = 0u;
    uint32_t output_shift;
    uint32_t column;
    uint32_t group;
    uint32_t inner;
    uint64_t n_tiles;
    uint8_t bias_enable;
    const uint8_t *source_direct;
    const uint8_t *weights_direct;
    const uint8_t *profile_direct;
    const uint8_t *bias_direct;
    uint8_t *activation_direct;
    uint8_t *shift_direct;
    uint8_t *wide_direct;
    npu_status_t status;

    if (trace == (npu_matrix_mqr4_trace_t *)0 ||
        progress == (uint64_t *)0) {
        return NPU_STATUS_BAD_DESC;
    }
    *progress = 0u;
    (void)memset(trace, 0, sizeof(*trace));
    if (model->mqr4_validation_cache_enabled != 0u &&
        model->mqr4_validation_cache_valid != 0u &&
        memcmp(&model->mqr4_validation_cache_desc, desc,
               sizeof(*desc)) == 0) {
        clipping_ratio = model->mqr4_validation_cache_clipping;
        bias_enable = model->mqr4_validation_cache_bias_enable;
    } else {
        status = npu_matrix_mqr4_validate(
            model, desc, &clipping_ratio, &bias_enable);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (model->mqr4_validation_cache_enabled != 0u) {
            model->mqr4_validation_cache_desc = *desc;
            model->mqr4_validation_cache_clipping = clipping_ratio;
            model->mqr4_validation_cache_bias_enable = bias_enable;
            model->mqr4_validation_cache_valid = 1u;
        }
    }
    source_direct = npu_matrix_mqr4_direct_read(
        model, desc->source.space, desc->source.addr,
        (uint64_t)desc->k * 4u);
    weights_direct = npu_matrix_mqr4_direct_read(
        model, desc->weights.space, desc->weights.addr,
        (uint64_t)(desc->k / NPU_MATRIX_MQR4_GROUP_SIZE) *
            (((uint64_t)desc->n + 15u) / 16u) * 1024u);
    profile_direct = npu_matrix_mqr4_direct_read(
        model, desc->profile_space, desc->profile_addr,
        NPU_MATRIX_MQR4_HEADER_BYTES +
            (uint64_t)(desc->k / NPU_MATRIX_MQR4_GROUP_SIZE) *
                desc->n * NPU_MATRIX_MQR4_ENTRY_BYTES);
    activation_direct = npu_matrix_mqr4_direct_write(
        model, desc->activation_codes.space,
        desc->activation_codes.addr, desc->k);
    shift_direct = npu_matrix_mqr4_direct_write(
        model, desc->common_shifts.space,
        desc->common_shifts.addr, desc->n);
    wide_direct = npu_matrix_mqr4_direct_write(
        model, desc->wide_accumulators.space,
        desc->wide_accumulators.addr,
        (uint64_t)desc->n * NPU_MATRIX_MQR4_WIDE_BYTES);
    bias_direct = bias_enable != 0u
        ? npu_matrix_mqr4_direct_read(
            model, desc->bias_space, desc->bias_addr,
            (uint64_t)desc->n * 4u)
        : (const uint8_t *)0;
    group_count = desc->k / NPU_MATRIX_MQR4_GROUP_SIZE;
    n_tiles = ((uint64_t)desc->n + 15u) / 16u;
    for (inner = 0u; inner < desc->k; inner++) {
        if (source_direct != (const uint8_t *)0) {
            (void)memcpy(
                &source_value, source_direct + (size_t)inner * 4u,
                sizeof(source_value));
        } else {
            status = npu_matrix_mqr4_read_float(
                model, desc->source.space,
                desc->source.addr + (uint64_t)inner * 4u, &source_value);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        if (!isfinite(source_value)) {
            return NPU_STATUS_NUMERIC_EXCEPTION;
        }
        maximum_input = fmax(maximum_input, fabs((double)source_value));
    }
    activation_scale = fmax(
        maximum_input * (double)clipping_ratio / 127.0,
        ldexp(1.0, -24));
    for (inner = 0u; inner < desc->k; inner++) {
        double quantized;
        int32_t code;

        if (source_direct != (const uint8_t *)0) {
            (void)memcpy(
                &source_value, source_direct + (size_t)inner * 4u,
                sizeof(source_value));
        } else {
            status = npu_matrix_mqr4_read_float(
                model, desc->source.space,
                desc->source.addr + (uint64_t)inner * 4u, &source_value);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        quantized = nearbyint((double)source_value / activation_scale);
        code = quantized < -128.0 ? -128
            : quantized > 127.0 ? 127 : (int32_t)quantized;
        if (activation_direct != (uint8_t *)0) {
            activation_direct[inner] = (uint8_t)(int8_t)code;
        } else {
            status = npu_memory_write_u8(
                model, desc->activation_codes.space,
                desc->activation_codes.addr + inner,
                (uint8_t)(int8_t)code);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
    }

    for (column = 0u; column < desc->n; column++) {
        uint8_t common_shift = 63u;

        for (group = 0u; group < group_count; group++) {
            npu_matrix_mqr4_entry_t entry;
            int32_t multiplier;
            uint8_t shift;

            if (profile_direct != (const uint8_t *)0) {
                npu_matrix_mqr4_direct_entry(
                    profile_direct, desc->n, group, column, &entry);
            } else {
                status = npu_matrix_mqr4_read_entry(
                    model, desc, group, column, &entry);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            }
            status = npu_matrix_mqr4_fixed_point(
                activation_scale * (double)entry.scale,
                &multiplier, &shift);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (shift < common_shift) {
                common_shift = shift;
            }
        }
        if (shift_direct != (uint8_t *)0) {
            shift_direct[column] = common_shift;
        } else {
            status = npu_memory_write_u8(
                model, desc->common_shifts.space,
                desc->common_shifts.addr + column, common_shift);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        if (common_shift > row_shift) {
            row_shift = common_shift;
        }
    }

    if (weights_direct != (const uint8_t *)0 &&
        activation_direct != (uint8_t *)0 &&
        profile_direct != (const uint8_t *)0 &&
        shift_direct != (uint8_t *)0 && wide_direct != (uint8_t *)0 &&
        (bias_enable == 0u || bias_direct != (const uint8_t *)0)) {
        uint8_t *tile_status = (uint8_t *)calloc((size_t)n_tiles, 1u);
        uint64_t tile_index;

        if (tile_status == (uint8_t *)0) {
            return NPU_STATUS_BUSY;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (tile_index = 0u; tile_index < n_tiles; tile_index++) {
            tile_status[tile_index] = (uint8_t)npu_matrix_mqr4_direct_tile(
                desc, weights_direct, profile_direct, activation_direct,
                shift_direct, bias_direct, wide_direct, group_count, n_tiles,
                (uint32_t)tile_index, row_shift, activation_scale,
                bias_enable);
        }
        for (tile_index = 0u; tile_index < n_tiles; tile_index++) {
            if (tile_status[tile_index] != NPU_STATUS_SUCCESS) {
                status = (npu_status_t)tile_status[tile_index];
                free(tile_status);
                return status;
            }
        }
        free(tile_status);
        for (column = 0u; column < desc->n; column++) {
            npu_matrix_mqr4_wide_t aligned;

            status = npu_matrix_mqr4_read_wide(
                model, &desc->wide_accumulators, column, &aligned);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (npu_matrix_mqr4_magnitude(aligned) > maximum) {
                maximum = npu_matrix_mqr4_magnitude(aligned);
            }
        }
    } else for (column = 0u; column < desc->n; column++) {
        npu_matrix_mqr4_wide_t accumulator = 0;
        npu_matrix_mqr4_wide_t aligned;
        uint8_t common_shift;

        if (shift_direct != (uint8_t *)0) {
            common_shift = shift_direct[column];
        } else {
            status = npu_memory_read_u8(
                model, desc->common_shifts.space,
                desc->common_shifts.addr + column, &common_shift);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        for (group = 0u; group < group_count; group++) {
            npu_matrix_mqr4_entry_t entry;
            int32_t partial = 0;
            int32_t multiplier;

            if (profile_direct != (const uint8_t *)0) {
                npu_matrix_mqr4_direct_entry(
                    profile_direct, desc->n, group, column, &entry);
            } else {
                status = npu_matrix_mqr4_read_entry(
                    model, desc, group, column, &entry);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            }
            for (inner = 0u; inner < NPU_MATRIX_MQR4_GROUP_SIZE; inner++) {
                uint8_t activation_raw;
                int32_t activation;
                int32_t weight;

                if (activation_direct != (uint8_t *)0) {
                    activation_raw = activation_direct[
                        group * NPU_MATRIX_MQR4_GROUP_SIZE + inner];
                } else {
                    status = npu_memory_read_u8(
                        model, desc->activation_codes.space,
                        desc->activation_codes.addr +
                            (uint64_t)group *
                                NPU_MATRIX_MQR4_GROUP_SIZE + inner,
                        &activation_raw);
                    if (status != NPU_STATUS_SUCCESS) {
                        return status;
                    }
                }
                activation = (activation_raw & 0x80u) != 0u
                    ? -1 - (int32_t)(0xffu - activation_raw)
                    : activation_raw;
                if (weights_direct != (const uint8_t *)0) {
                    uint64_t lane = column % 16u;
                    uint64_t panel = (uint64_t)group * n_tiles +
                        column / 16u;
                    uint64_t offset = panel * 1024u +
                        (uint64_t)(inner / 8u) * 64u +
                        (uint64_t)(inner % 8u) * 8u + lane / 2u;
                    uint8_t packed = weights_direct[(size_t)offset];
                    uint8_t nibble = (lane & 1u) != 0u
                        ? packed >> 4u : packed & 0x0fu;
                    weight = (nibble & 8u) != 0u
                        ? (int32_t)nibble - 16 : nibble;
                } else {
                    status = npu_matrix_mqr4_read_weight(
                        model, desc, group, inner, column, &weight);
                    if (status != NPU_STATUS_SUCCESS) {
                        return status;
                    }
                }
                partial += activation * (weight - entry.zero_point);
            }
            {
                double rounded = nearbyint(ldexp(
                    activation_scale * (double)entry.scale,
                    common_shift));
                npu_matrix_mqr4_wide_t product;

                if (!isfinite(rounded) || rounded < 1.0 ||
                    rounded > (double)INT32_MAX) {
                    return NPU_STATUS_NUMERIC_EXCEPTION;
                }
                multiplier = (int32_t)rounded;
                product = (npu_matrix_mqr4_wide_t)partial * multiplier;
                status = npu_matrix_mqr4_add(
                    accumulator, product, &accumulator);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        if (bias_enable != 0u) {
            long double scaled_bias;
            npu_matrix_mqr4_wide_t rounded_bias;

            status = npu_matrix_mqr4_read_float(
                model, desc->bias_space,
                desc->bias_addr + (uint64_t)column * 4u, &bias_value);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            scaled_bias = ldexpl((long double)bias_value, common_shift);
            if (!isfinite(bias_value) || !isfinite(scaled_bias) ||
                fabsl(scaled_bias) >= ldexpl(1.0L, 126)) {
                return NPU_STATUS_NUMERIC_EXCEPTION;
            }
            rounded_bias = (npu_matrix_mqr4_wide_t)nearbyintl(scaled_bias);
            status = npu_matrix_mqr4_add(
                accumulator, rounded_bias, &accumulator);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        status = npu_matrix_mqr4_shift_left(
            accumulator, row_shift - common_shift, &aligned);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        status = npu_matrix_mqr4_write_wide(
            model, &desc->wide_accumulators, column, aligned);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (npu_matrix_mqr4_magnitude(aligned) > maximum) {
            maximum = npu_matrix_mqr4_magnitude(aligned);
        }
    }

    output_shift = 1u;
    /* 32767 << 114 no longer fits in 128 bits.  At that point its
     * mathematical value exceeds every representable 128-bit magnitude, so
     * the normalization predicate is unconditionally true.  Keep the state
     * ABI's 0..126 range without evaluating a wrapped C shift. */
    while (output_shift < 126u && output_shift < 114u && maximum >
           ((npu_matrix_mqr4_uwide_t)32767u << output_shift)) {
        output_shift++;
    }
    if (output_shift < 114u && maximum >
        ((npu_matrix_mqr4_uwide_t)32767u << output_shift)) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    output_scale = (float)ldexp(1.0, (int)output_shift - (int)row_shift);
    status = npu_matrix_mqr4_write_float(
        model, desc->output_scale_space, desc->output_scale_addr,
        output_scale);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    for (column = 0u; column < desc->n; column++) {
        npu_matrix_mqr4_wide_t aligned;
        int64_t rounded;
        int32_t code;

        status = npu_matrix_mqr4_read_wide(
            model, &desc->wide_accumulators, column, &aligned);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        rounded = npu_matrix_mqr4_round_shift(aligned, output_shift);
        code = rounded < -32768 ? -32768
            : rounded > 32767 ? 32767 : (int32_t)rounded;
        status = npu_memory_write_i16(
            model, desc->output.space,
            desc->output.addr + (uint64_t)column * 2u, code);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        (*progress)++;
    }
    trace->activation_scale = activation_scale;
    trace->output_scale = output_scale;
    trace->row_shift = (uint8_t)row_shift;
    trace->output_shift = (uint8_t)output_shift;
    return NPU_STATUS_SUCCESS;
}


static npu_status_t npu_matrix_mqr4_write_le(
    npu_model_t *model, uint64_t address, uint64_t value, uint32_t bytes)
{
    uint32_t index;
    npu_status_t status;

    for (index = 0u; index < bytes; index++) {
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, address + index,
            (uint8_t)(value >> (index * 8u)));
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_read_le(
    const npu_model_t *model, uint64_t address, uint64_t *value,
    uint32_t bytes)
{
    uint32_t index;
    uint8_t part;
    npu_status_t status;

    *value = 0u;
    for (index = 0u; index < bytes; index++) {
        status = npu_memory_read_u8(
            model, NPU_SPACE_L1, address + index, &part);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        *value |= (uint64_t)part << (index * 8u);
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_state_write_wide(
    npu_model_t *model, const npu_tensor_t *state, uint64_t offset,
    npu_matrix_mqr4_uwide_t value)
{
    uint32_t byte;
    npu_status_t status;

    for (byte = 0u; byte < NPU_MATRIX_MQR4_WIDE_BYTES; byte++) {
        status = npu_memory_write_u8(
            model, state->space, state->addr + offset + byte,
            (uint8_t)(value >> (byte * 8u)));
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_state_read_wide(
    const npu_model_t *model, const npu_tensor_t *state, uint64_t offset,
    npu_matrix_mqr4_uwide_t *value)
{
    uint32_t byte;
    uint8_t part;
    npu_status_t status;

    *value = 0u;
    for (byte = 0u; byte < NPU_MATRIX_MQR4_WIDE_BYTES; byte++) {
        status = npu_memory_read_u8(
            model, state->space, state->addr + offset + byte, &part);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        *value |= (npu_matrix_mqr4_uwide_t)part << (byte * 8u);
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_state_u32(
    const npu_model_t *model, const npu_tensor_t *state, uint64_t offset,
    uint32_t *value)
{
    uint64_t raw;
    npu_status_t status = npu_matrix_mqr4_read_le(
        model, state->addr + offset, &raw, 4u);
    *value = (uint32_t)raw;
    return status;
}

static npu_status_t npu_matrix_mqr4_state_check(
    const npu_model_t *model, const npu_matrix_mqr4_desc_t *desc)
{
    uint32_t magic;
    uint32_t version;
    uint32_t flags_word;
    uint32_t total_tiles;
    npu_status_t status;

    status = npu_matrix_mqr4_state_u32(model, &desc->state, 0u, &magic);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_state_u32(model, &desc->state, 4u, &version);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_state_u32(model, &desc->state, 8u, &flags_word);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_state_u32(model, &desc->state, 12u, &total_tiles);
    if (status != NPU_STATUS_SUCCESS) return status;
    return magic == NPU_MATRIX_MQR4_STATE_MAGIC &&
           version == NPU_MATRIX_MQR4_DESC_VERSION_TILED &&
           total_tiles == desc->total_tiles &&
           (flags_word & NPU_MATRIX_MQR4_STATE_A8_READY) != 0u &&
           (flags_word & ~(uint32_t)(NPU_MATRIX_MQR4_STATE_A8_READY |
                                     NPU_MATRIX_MQR4_STATE_REDUCED)) == 0u
        ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
}

static npu_status_t npu_matrix_mqr4_state_read_activation_scale(
    const npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    double *activation_scale)
{
    npu_matrix_mqr4_float_bits_t bits;
    npu_status_t status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->state.addr + 16u, &bits.bits);
    *activation_scale = (double)bits.value;
    return status;
}

static npu_status_t npu_matrix_mqr4_read_fixed_format(
    const npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    npu_matrix_mqr4_fixed_format_t *format)
{
    uint32_t version;
    uint32_t base_shift;
    uint32_t entry_bytes;
    npu_status_t status;

    if (format == (npu_matrix_mqr4_fixed_format_t *)0) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_memory_read_u32(
        model, desc->profile_space, desc->profile_addr + 4u, &version);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, desc->profile_space, desc->profile_addr + 20u, &base_shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, desc->profile_space, desc->profile_addr + 28u, &entry_bytes);
    if (status != NPU_STATUS_SUCCESS) return status;
    if ((version == NPU_MATRIX_MQR4_FIXED_PROFILE_VERSION &&
         entry_bytes == NPU_MATRIX_MQR4_ENTRY_BYTES && base_shift == 0u) ||
        (version == NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION &&
         entry_bytes == NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES &&
         base_shift >= 1u && base_shift <= 63u)) {
        format->version = (uint8_t)version;
        format->entry_bytes = (uint8_t)entry_bytes;
        format->base_shift = (uint8_t)base_shift;
        return NPU_STATUS_SUCCESS;
    }
    return NPU_STATUS_BAD_DESC;
}

/* Exact hardware contract: positive normalized Q31 with 24 significant bits. */
static int npu_matrix_mqr4_multiplier_valid(uint32_t multiplier)
{
    return (multiplier & UINT32_C(0xc000007f)) == UINT32_C(0x40000000);
}

static npu_status_t npu_matrix_mqr4_read_fixed_entry(
    const npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    const npu_matrix_mqr4_fixed_format_t *format,
    uint32_t group, uint32_t column, npu_matrix_mqr4_fixed_entry_t *entry)
{
    uint64_t index;
    uint64_t offset;
    uint32_t raw_multiplier;
    uint8_t raw_zero;
    uint8_t reserved;
    uint32_t byte;
    npu_status_t status;

    if (column < desc->tile_column_base ||
        column >= desc->tile_column_base + desc->tile_columns) {
        return NPU_STATUS_BAD_DESC;
    }
    index = column - desc->tile_column_base;
    offset = NPU_MATRIX_MQR4_HEADER_BYTES +
        (uint64_t)group *
            (format->version == NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION
                ? ((uint64_t)desc->tile_columns + 1u) / 2u * 8u
                : (uint64_t)desc->tile_columns * format->entry_bytes) +
        index * format->entry_bytes;
    if (entry == (npu_matrix_mqr4_fixed_entry_t *)0 ||
        offset > desc->profile_region_bytes ||
        format->entry_bytes > desc->profile_region_bytes - offset ||
        UINT64_MAX - desc->profile_addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    status = npu_memory_read_u32(
        model, desc->profile_space, desc->profile_addr + offset,
        &raw_multiplier);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (format->version == NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION) {
        if ((raw_multiplier & UINT32_C(0x00800000)) != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        entry->multiplier = (int32_t)(
            UINT32_C(0x40000000) |
            ((raw_multiplier & UINT32_C(0x007fffff)) << 7u));
        raw_zero = (uint8_t)((raw_multiplier >> 24u) & 0x0fu);
        entry->zero_point = (raw_zero & 0x08u) != 0u
            ? (int8_t)(raw_zero | 0xf0u) : (int8_t)raw_zero;
        entry->shift = (uint8_t)(
            format->base_shift + (uint8_t)(raw_multiplier >> 28u));
    } else {
        status = npu_memory_read_u8(
            model, desc->profile_space, desc->profile_addr + offset + 4u,
            &entry->shift);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_memory_read_u8(
            model, desc->profile_space, desc->profile_addr + offset + 5u,
            &raw_zero);
        if (status != NPU_STATUS_SUCCESS) return status;
        for (byte = 6u; byte < format->entry_bytes; byte++) {
            status = npu_memory_read_u8(
                model, desc->profile_space, desc->profile_addr + offset + byte,
                &reserved);
            if (status != NPU_STATUS_SUCCESS) return status;
            if (reserved != 0u) return NPU_STATUS_BAD_DESC;
        }
        entry->multiplier = npu_matrix_u32_as_i32(raw_multiplier);
        entry->zero_point = (raw_zero & 0x80u) != 0u
            ? (int8_t)(-1 - (int32_t)(0xffu - raw_zero))
            : (int8_t)raw_zero;
    }
    if (!npu_matrix_mqr4_multiplier_valid((uint32_t)entry->multiplier) || entry->shift == 0u || entry->shift > 63u ||
        entry->zero_point < -8 || entry->zero_point > 7) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static void npu_matrix_numeric_event(npu_model_t *model, uint8_t category)
{
    npu_numeric_event_t event = {0};
    event.engine = NPU_ENGINE_MATRIX;
    event.command_id = model->numeric_command_id;
    event.saturations = category == NPU_NUMERIC_SATURATION;
    event.overflow = category == NPU_NUMERIC_OVERFLOW;
    event.invalid_scale = category == NPU_NUMERIC_INVALID_SCALE;
    npu_numeric_record(&model->numeric, &event);
}

static npu_status_t npu_matrix_mqr4_tiled_validate(
    npu_model_t *model, const npu_matrix_mqr4_desc_t *desc)
{
    uint32_t word[16];
    uint32_t group_count;
    uint32_t index;
    uint64_t profile_bytes;
    uint64_t weight_bytes;
    npu_matrix_mqr4_fixed_entry_t entry;
    npu_matrix_mqr4_fixed_format_t format;
    npu_status_t status;

    if (model == (const npu_model_t *)0 ||
        desc == (const npu_matrix_mqr4_desc_t *)0 ||
        (desc->descriptor_version != NPU_MATRIX_MQR4_DESC_VERSION_TILED &&
         desc->descriptor_version !=
             NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE) ||
        desc->phase == NPU_MATRIX_MQR4_PHASE_PREP ||
        desc->phase > NPU_MATRIX_MQR4_PHASE_FINAL ||
        desc->rows != 1u || desc->n == 0u || desc->k < 256u ||
        desc->n > (1u << 20u) || desc->k > 4864u ||
        (desc->k % NPU_MATRIX_MQR4_GROUP_SIZE) != 0u ||
        desc->tile_columns == 0u || desc->tile_columns > 16u ||
        (desc->tile_column_base & 15u) != 0u ||
        desc->tile_column_base >= desc->n ||
        desc->tile_columns > desc->n - desc->tile_column_base ||
        desc->total_tiles != (desc->n + 15u) / 16u ||
        desc->tile_column_base / 16u >= desc->total_tiles ||
        desc->source.dtype != NPU_DTYPE_INT32 ||
        desc->weights.dtype != NPU_DTYPE_INT4 ||
        desc->output.dtype != NPU_DTYPE_INT16 ||
        desc->activation_codes.dtype != NPU_DTYPE_INT8 ||
        desc->common_shifts.dtype != NPU_DTYPE_INT8 ||
        desc->wide_accumulators.dtype != NPU_DTYPE_INT32 ||
        desc->source.space != NPU_SPACE_L1 ||
        desc->weights.space != NPU_SPACE_L1 ||
        desc->profile_space != NPU_SPACE_L1 ||
        desc->output.space != NPU_SPACE_L1 ||
        desc->activation_codes.space != NPU_SPACE_L1 ||
        desc->common_shifts.space != NPU_SPACE_L1 ||
        desc->wide_accumulators.space != NPU_SPACE_L1 ||
        desc->bias_space != NPU_SPACE_L1 ||
        desc->output_scale_space != NPU_SPACE_L1 ||
        desc->state.space != NPU_SPACE_L1 ||
        desc->summaries.space != NPU_SPACE_L1 ||
        desc->bias_addr != 0u || desc->bias_region_bytes != 0u ||
        desc->state.region_bytes < NPU_MATRIX_MQR4_STATE_BYTES ||
        desc->summaries.region_bytes <
            (uint64_t)desc->total_tiles * NPU_MATRIX_MQR4_SUMMARY_BYTES) {
        return NPU_STATUS_BAD_DESC;
    }
    group_count = desc->k / NPU_MATRIX_MQR4_GROUP_SIZE;
    {
    uint64_t wide_bytes_per_column =
        desc->descriptor_version ==
                NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE
            ? NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES
            : NPU_MATRIX_MQR4_WIDE_BYTES;
    if (desc->phase == NPU_MATRIX_MQR4_PHASE_ACCUM &&
        (desc->activation_codes.region_bytes < desc->k ||
         desc->common_shifts.region_bytes < desc->tile_columns ||
         desc->wide_accumulators.region_bytes <
             (uint64_t)desc->tile_columns * wide_bytes_per_column)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->phase == NPU_MATRIX_MQR4_PHASE_REDUCE &&
        desc->output_scale_region_bytes < 4u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->phase == NPU_MATRIX_MQR4_PHASE_FINAL &&
        (desc->output.region_bytes < (uint64_t)desc->tile_columns * 2u ||
         desc->common_shifts.region_bytes < desc->tile_columns ||
         desc->wide_accumulators.region_bytes <
             (uint64_t)desc->tile_columns * wide_bytes_per_column)) {
        return NPU_STATUS_BAD_DESC;
    }
    }
    if (desc->phase != NPU_MATRIX_MQR4_PHASE_ACCUM) {
        return npu_matrix_mqr4_state_check(model, desc);
    }
    status = npu_matrix_mqr4_read_fixed_format(model, desc, &format);
    if (status != NPU_STATUS_SUCCESS) return status;
    profile_bytes = NPU_MATRIX_MQR4_HEADER_BYTES +
        (uint64_t)group_count *
            (format.version == NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION
                ? ((uint64_t)desc->tile_columns + 1u) / 2u * 8u
                : (uint64_t)desc->tile_columns * format.entry_bytes);
    weight_bytes = (uint64_t)group_count * 1024u;
    if (desc->profile_region_bytes < profile_bytes ||
        desc->weights.region_bytes < weight_bytes) return NPU_STATUS_BAD_DESC;
    for (index = 0u; index < 16u; index++) {
        status = npu_memory_read_u32(
            model, NPU_SPACE_L1,
            desc->profile_addr + (uint64_t)index * 4u, &word[index]);
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    if (word[0] != NPU_MATRIX_MQR4_MAGIC ||
        word[1] != format.version ||
        word[2] != NPU_MATRIX_MQR4_GROUP_SIZE ||
        word[3] != group_count || word[4] != desc->n ||
        word[5] != format.base_shift || word[7] != format.entry_bytes) {
        return NPU_STATUS_BAD_DESC;
    }
    for (index = 6u; index < 16u; index++) {
        if (index != 7u && index != 5u && word[index] != 0u)
            return NPU_STATUS_BAD_DESC;
    }
    for (index = 0u; index < group_count * desc->tile_columns; index++) {
        status = npu_matrix_mqr4_read_fixed_entry(
            model, desc, &format, index / desc->tile_columns,
            desc->tile_column_base + index % desc->tile_columns, &entry);
        if (status != NPU_STATUS_SUCCESS) {
            if (status == NPU_STATUS_BAD_DESC)
                npu_matrix_numeric_event(model, NPU_NUMERIC_INVALID_SCALE);
            return status;
        }
    }
    return npu_matrix_mqr4_state_check(model, desc);
}

static npu_status_t npu_matrix_mqr4_direct_fixed_entry(
    const uint8_t *profile, uint64_t profile_bytes,
    const npu_matrix_mqr4_fixed_format_t *format,
    uint32_t columns, uint32_t group, uint32_t column,
    npu_matrix_mqr4_fixed_entry_t *entry)
{
    uint64_t offset = NPU_MATRIX_MQR4_HEADER_BYTES +
        (uint64_t)group *
            (format->version == NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION
                ? ((uint64_t)columns + 1u) / 2u * 8u
                : (uint64_t)columns * format->entry_bytes) +
        (uint64_t)column * format->entry_bytes;
    uint32_t raw_multiplier;
    uint8_t raw_zero;

    if (entry == (npu_matrix_mqr4_fixed_entry_t *)0 ||
        offset > profile_bytes ||
        format->entry_bytes > profile_bytes - offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    (void)memcpy(&raw_multiplier, profile + (size_t)offset,
                 sizeof(raw_multiplier));
    if (format->version == NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION) {
        if ((raw_multiplier & UINT32_C(0x00800000)) != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        entry->multiplier = (int32_t)(
            UINT32_C(0x40000000) |
            ((raw_multiplier & UINT32_C(0x007fffff)) << 7u));
        raw_zero = (uint8_t)((raw_multiplier >> 24u) & 0x0fu);
        entry->zero_point = (raw_zero & 0x08u) != 0u
            ? (int8_t)(raw_zero | 0xf0u) : (int8_t)raw_zero;
        entry->shift = (uint8_t)(
            format->base_shift + (uint8_t)(raw_multiplier >> 28u));
    } else {
        if (profile[offset + 6u] != 0u || profile[offset + 7u] != 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        entry->multiplier = npu_matrix_u32_as_i32(raw_multiplier);
        entry->shift = profile[offset + 4u];
        raw_zero = profile[offset + 5u];
        entry->zero_point = (raw_zero & 0x80u) != 0u
            ? (int8_t)(-1 - (int32_t)(0xffu - raw_zero))
            : (int8_t)raw_zero;
    }
    if (!npu_matrix_mqr4_multiplier_valid((uint32_t)entry->multiplier) || entry->shift == 0u ||
        entry->shift > 63u || entry->zero_point < -8 ||
        entry->zero_point > 7) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

/* Compact-wide descriptors store one signed 64-bit accumulator per output
 * lane. Keep the functional model in that same checked width. Host 128-bit
 * temporaries must not conceal an overflow that the RTL reports. These
 * helpers also avoid undefined signed left shifts. */
static npu_status_t npu_matrix_mqr4_shift_left_i64(
    int64_t value, uint32_t shift, int64_t *result)
{
    uint64_t magnitude;
    uint64_t limit;

    if (result == (int64_t *)0 || shift > 63u) {
        return NPU_STATUS_BAD_DESC;
    }
    magnitude = value < 0
        ? (uint64_t)(-(value + 1)) + 1u
        : (uint64_t)value;
    limit = value < 0 ? (UINT64_C(1) << 63u) : (uint64_t)INT64_MAX;
    if (shift != 0u && magnitude > (limit >> shift)) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    magnitude <<= shift;
    if (value >= 0) {
        *result = (int64_t)magnitude;
    } else if (magnitude == (UINT64_C(1) << 63u)) {
        *result = INT64_MIN;
    } else {
        *result = -(int64_t)magnitude;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_add_i64(
    int64_t left, int64_t right, int64_t *result)
{
    if (result == (int64_t *)0 ||
        (right > 0 && left > INT64_MAX - right) ||
        (right < 0 && left < INT64_MIN - right)) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    *result = left + right;
    return NPU_STATUS_SUCCESS;
}

/* 与 RTL ACCUM 相同：按 group 顺序提升公共指数，每次移位和相加均
 * 检查 signed64，禁止由宿主 128b 中间值掩盖硬件已经发生的溢出。 */
static npu_status_t npu_matrix_mqr4_accum_step_i64(
    int32_t partial, const npu_matrix_mqr4_fixed_entry_t *entry,
    uint8_t first, int64_t *accumulator, uint8_t *common_shift)
{
    uint8_t next = first != 0u || entry->shift > *common_shift
        ? entry->shift : *common_shift;
    uint8_t old_shift = first != 0u ? 0u : (uint8_t)(next - *common_shift);
    uint8_t product_shift = next - entry->shift;
    int64_t existing;
    int64_t product = (int64_t)partial * entry->multiplier;
    npu_status_t status;
    if (old_shift > 15u || product_shift > 15u)
        return NPU_STATUS_NUMERIC_EXCEPTION;
    status = npu_matrix_mqr4_shift_left_i64(*accumulator, old_shift, &existing);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_shift_left_i64(product, product_shift, &product);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_add_i64(existing, product, accumulator);
    if (status != NPU_STATUS_SUCCESS) return status;
    *common_shift = next;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_tiled_accum_direct_compact64(
    npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    const npu_matrix_mqr4_fixed_format_t *format,
    const uint8_t *weights, const uint8_t *profile,
    const uint8_t *activations,
    uint32_t group_count, uint32_t tile_index,
    npu_matrix_mqr4_uwide_t *tile_max_out, uint8_t *tile_shift_out)
{
    int64_t accumulators[16] = {0};
    uint8_t shifts[16] = {0};
    uint8_t tile_shift = 0u;
    npu_matrix_mqr4_uwide_t tile_max = 0u;
    uint32_t group;
    uint32_t lane;
    npu_status_t status;

    if (format == (const npu_matrix_mqr4_fixed_format_t *)0 ||
        format->version != NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION ||
        desc->descriptor_version !=
            NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE) {
        return NPU_STATUS_BAD_DESC;
    }

    for (group = 0u; group < group_count; group++) {
        npu_matrix_mqr4_fixed_entry_t entries[16];
        int32_t partials[16] = {0};
        int8_t zero_points[16];
        const uint8_t *panel = weights + (size_t)group * 1024u;

        for (lane = 0u; lane < desc->tile_columns; lane++) {
            status = npu_matrix_mqr4_direct_fixed_entry(
                profile, desc->profile_region_bytes, format,
                desc->tile_columns, group, lane, &entries[lane]);
            if (status != NPU_STATUS_SUCCESS) return status;
            zero_points[lane] = (int8_t)entries[lane].zero_point;
        }
        npu_host_packed_w4_mac(
            activations + group * NPU_MATRIX_MQR4_GROUP_SIZE,
            panel, zero_points, desc->tile_columns, partials);
        for (lane = 0u; lane < desc->tile_columns; lane++) {
            status = npu_matrix_mqr4_accum_step_i64(
                partials[lane], &entries[lane], (uint8_t)(group == 0u),
                &accumulators[lane], &shifts[lane]);
            if (status != NPU_STATUS_SUCCESS) return status;
        }
    }

    /* 先确定整个 tile 的公共指数，再比较幅值；逐 lane 更新指数会
     * 让先前 lane 的最大值仍停留在旧指数域，低估 row absmax。 */
    for (lane = 0u; lane < desc->tile_columns; lane++) {
        if (shifts[lane] > tile_shift) tile_shift = shifts[lane];
    }
    for (lane = 0u; lane < desc->tile_columns; lane++) {
        int64_t aligned;
        uint64_t magnitude;

        status = npu_matrix_mqr4_shift_left_i64(
            accumulators[lane], tile_shift - shifts[lane], &aligned);
        if (status != NPU_STATUS_SUCCESS) return status;
        magnitude = aligned < 0
            ? (uint64_t)(-(aligned + 1)) + 1u
            : (uint64_t)aligned;
        if ((npu_matrix_mqr4_uwide_t)magnitude > tile_max) {
            tile_max = (npu_matrix_mqr4_uwide_t)magnitude;
        }
    }
    for (lane = 0u; lane < desc->tile_columns; lane++) {
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, desc->common_shifts.addr + lane,
            shifts[lane]);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_tiled_write_wide(
            model, desc, lane, (npu_matrix_mqr4_wide_t)accumulators[lane]);
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    {
        uint64_t summary = desc->summaries.addr +
            (uint64_t)tile_index * NPU_MATRIX_MQR4_SUMMARY_BYTES;
        uint32_t byte;

        for (byte = 0u; byte < NPU_MATRIX_MQR4_SUMMARY_BYTES; byte++) {
            status = npu_memory_write_u8(
                model, NPU_SPACE_L1, summary + byte, 0u);
            if (status != NPU_STATUS_SUCCESS) return status;
        }
        status = npu_matrix_mqr4_write_le(
            model, summary, desc->tile_column_base, 4u);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_write_le(
            model, summary + 4u, desc->tile_columns, 4u);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, summary + 8u, tile_shift);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_state_write_wide(
            model, &desc->summaries,
            (uint64_t)tile_index * NPU_MATRIX_MQR4_SUMMARY_BYTES + 16u,
            tile_max);
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    tile_index++;
    status = npu_matrix_mqr4_write_le(
        model, desc->state.addr + 48u, tile_index, 4u);
    if (status != NPU_STATUS_SUCCESS) return status;
    if ((desc->last_tile != 0u) != (tile_index == desc->total_tiles)) {
        return NPU_STATUS_BAD_DESC;
    }
    *tile_max_out = tile_max;
    *tile_shift_out = tile_shift;
    return NPU_STATUS_SUCCESS;
}

/* The staged command holds one complete <=16-column tile in L1.  Traverse
 * it group/inner/lane so every activation byte feeds all output lanes and
 * every packed weight byte is read directly once.  This is numerically the
 * same order as the scalar model for each output column; it only removes
 * generic byte-access calls and exposes lane-level host vectorization. */
static npu_status_t npu_matrix_mqr4_tiled_accum_direct(
    npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    const npu_matrix_mqr4_fixed_format_t *format,
    const uint8_t *weights, const uint8_t *profile,
    const uint8_t *activations,
    uint32_t group_count, uint32_t tile_index,
    npu_matrix_mqr4_uwide_t *tile_max_out, uint8_t *tile_shift_out)
{
    npu_matrix_mqr4_wide_t accumulators[16] = {0};
    uint8_t shifts[16] = {0};
    uint8_t tile_shift = 0u;
    npu_matrix_mqr4_uwide_t tile_max = 0u;
    uint32_t group;
    uint32_t lane;
    npu_status_t status;

    for (group = 0u; group < group_count; group++) {
        npu_matrix_mqr4_fixed_entry_t entries[16];
        int32_t partials[16] = {0};
        int8_t zero_points[16];
        const uint8_t *panel = weights + (size_t)group * 1024u;

        for (lane = 0u; lane < desc->tile_columns; lane++) {
            status = npu_matrix_mqr4_direct_fixed_entry(
                profile, desc->profile_region_bytes, format,
                desc->tile_columns, group, lane, &entries[lane]);
            if (status != NPU_STATUS_SUCCESS) return status;
            zero_points[lane] = (int8_t)entries[lane].zero_point;
        }
        npu_host_packed_w4_mac(
            activations + group * NPU_MATRIX_MQR4_GROUP_SIZE,
            panel, zero_points, desc->tile_columns, partials);
        for (lane = 0u; lane < desc->tile_columns; lane++) {
            int64_t accumulator = (int64_t)accumulators[lane];
            status = npu_matrix_mqr4_accum_step_i64(
                partials[lane], &entries[lane], (uint8_t)(group == 0u),
                &accumulator, &shifts[lane]);
            if (status != NPU_STATUS_SUCCESS) return status;
            accumulators[lane] = accumulator;
        }
    }
    for (lane = 0u; lane < desc->tile_columns; lane++) {
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, desc->common_shifts.addr + lane,
            shifts[lane]);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_tiled_write_wide(
            model, desc, lane, accumulators[lane]);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (shifts[lane] > tile_shift) tile_shift = shifts[lane];
    }
    for (lane = 0u; lane < desc->tile_columns; lane++) {
        npu_matrix_mqr4_wide_t aligned;
        status = npu_matrix_mqr4_shift_left(
            accumulators[lane], tile_shift - shifts[lane], &aligned);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (aligned < (npu_matrix_mqr4_wide_t)INT64_MIN ||
            aligned > (npu_matrix_mqr4_wide_t)INT64_MAX)
            return NPU_STATUS_NUMERIC_EXCEPTION;
        if (npu_matrix_mqr4_magnitude(aligned) > tile_max) {
            tile_max = npu_matrix_mqr4_magnitude(aligned);
        }
    }
    {
        uint64_t summary = desc->summaries.addr +
            (uint64_t)tile_index * NPU_MATRIX_MQR4_SUMMARY_BYTES;
        uint32_t byte;
        for (byte = 0u; byte < NPU_MATRIX_MQR4_SUMMARY_BYTES; byte++) {
            status = npu_memory_write_u8(
                model, NPU_SPACE_L1, summary + byte, 0u);
            if (status != NPU_STATUS_SUCCESS) return status;
        }
        status = npu_matrix_mqr4_write_le(
            model, summary, desc->tile_column_base, 4u);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_write_le(
            model, summary + 4u, desc->tile_columns, 4u);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, summary + 8u, tile_shift);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_state_write_wide(
            model, &desc->summaries,
            (uint64_t)tile_index * NPU_MATRIX_MQR4_SUMMARY_BYTES + 16u,
            tile_max);
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    tile_index++;
    status = npu_matrix_mqr4_write_le(
        model, desc->state.addr + 48u, tile_index, 4u);
    if (status != NPU_STATUS_SUCCESS) return status;
    if ((desc->last_tile != 0u) != (tile_index == desc->total_tiles)) {
        return NPU_STATUS_BAD_DESC;
    }
    *tile_max_out = tile_max;
    *tile_shift_out = tile_shift;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_tiled_accum(
    npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    npu_matrix_mqr4_uwide_t *tile_max_out, uint8_t *tile_shift_out)
{
    uint32_t accum_tiles;
    uint32_t group_count = desc->k / NPU_MATRIX_MQR4_GROUP_SIZE;
    uint32_t column;
    uint32_t group;
    uint32_t inner;
    uint32_t tile_index = desc->tile_column_base / 16u;
    uint8_t tile_shift = 0u;
    npu_matrix_mqr4_uwide_t tile_max = 0u;
    npu_status_t status;
    npu_matrix_mqr4_fixed_format_t format;

    status = npu_matrix_mqr4_read_fixed_format(model, desc, &format);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_state_u32(
        model, &desc->state, 48u, &accum_tiles);
    if (status != NPU_STATUS_SUCCESS || accum_tiles != tile_index ||
        (desc->first_tile != 0u) != (tile_index == 0u)) {
        return NPU_STATUS_BAD_DESC;
    }
    {
        uint64_t profile_group_bytes =
            format.version == NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION
                ? ((uint64_t)desc->tile_columns + 1u) / 2u * 8u
                : (uint64_t)desc->tile_columns * format.entry_bytes;
        uint64_t profile_bytes = NPU_MATRIX_MQR4_HEADER_BYTES +
            (uint64_t)group_count * profile_group_bytes;
        uint64_t weight_bytes = (uint64_t)group_count * 1024u;
        const uint8_t *weights;
        const uint8_t *profile;
        const uint8_t *activations;

        if (npu_memory_range_valid(
                model, NPU_SPACE_L1, desc->weights.addr, weight_bytes) &&
            npu_memory_range_valid(
                model, NPU_SPACE_L1, desc->profile_addr, profile_bytes) &&
            npu_memory_range_valid(
                model, NPU_SPACE_L1, desc->activation_codes.addr, desc->k)) {
            weights = model->l1 + (size_t)desc->weights.addr;
            profile = model->l1 + (size_t)desc->profile_addr;
            activations = model->l1 +
                (size_t)desc->activation_codes.addr;
            if (model->internal_bus_trace != (void *)0) {
                uint64_t byte;
                uint8_t captured;

                /* Capture each physical source byte once.  The old scalar
                 * column loop traced every broadcast activation up to 16
                 * times even though the real array reads it once. */
                for (byte = 0u; byte < weight_bytes; byte++) {
                    status = npu_memory_read_u8(
                        model, NPU_SPACE_L1,
                        desc->weights.addr + byte, &captured);
                    if (status != NPU_STATUS_SUCCESS) return status;
                }
                for (byte = 0u; byte < desc->k; byte++) {
                    status = npu_memory_read_u8(
                        model, NPU_SPACE_L1,
                        desc->activation_codes.addr + byte, &captured);
                    if (status != NPU_STATUS_SUCCESS) return status;
                }
            }
            if (format.version == NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION &&
                desc->descriptor_version ==
                    NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE &&
                model->internal_bus_trace == (void *)0) {
                return npu_matrix_mqr4_tiled_accum_direct_compact64(
                    model, desc, &format, weights, profile, activations,
                    group_count, tile_index, tile_max_out, tile_shift_out);
            }
            return npu_matrix_mqr4_tiled_accum_direct(
                model, desc, &format, weights, profile, activations,
                group_count, tile_index, tile_max_out, tile_shift_out);
        }
    }
    for (column = desc->tile_column_base;
         column < desc->tile_column_base + desc->tile_columns; column++) {
        uint32_t local_column = column - desc->tile_column_base;
        uint8_t weight_common_shift = 0u;
        npu_matrix_mqr4_wide_t weight_accumulator = 0;
        for (group = 0u; group < group_count; group++) {
            npu_matrix_mqr4_fixed_entry_t entry;
            int32_t partial = 0;
            int64_t accumulator;
            status = npu_matrix_mqr4_read_fixed_entry(
                model, desc, &format, group, column, &entry);
            if (status != NPU_STATUS_SUCCESS) return status;
            for (inner = 0u; inner < NPU_MATRIX_MQR4_GROUP_SIZE; inner++) {
                uint8_t activation_raw;
                int32_t activation;
                int32_t weight;
                status = npu_memory_read_u8(
                    model, NPU_SPACE_L1,
                    desc->activation_codes.addr +
                        (uint64_t)group * NPU_MATRIX_MQR4_GROUP_SIZE + inner,
                    &activation_raw);
                if (status != NPU_STATUS_SUCCESS) return status;
                activation = (activation_raw & 0x80u) != 0u
                    ? -1 - (int32_t)(0xffu - activation_raw)
                    : activation_raw;
                status = npu_matrix_mqr4_read_weight(
                    model, desc, group, inner, column, &weight);
                if (status != NPU_STATUS_SUCCESS) return status;
                partial += activation * (weight - entry.zero_point);
            }
            accumulator = (int64_t)weight_accumulator;
            status = npu_matrix_mqr4_accum_step_i64(
                partial, &entry, (uint8_t)(group == 0u),
                &accumulator, &weight_common_shift);
            if (status != NPU_STATUS_SUCCESS) return status;
            weight_accumulator = accumulator;
        }
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, desc->common_shifts.addr + local_column,
            weight_common_shift);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_tiled_write_wide(
            model, desc, local_column,
            weight_accumulator);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (weight_common_shift > tile_shift) tile_shift = weight_common_shift;
    }
    for (column = desc->tile_column_base;
         column < desc->tile_column_base + desc->tile_columns; column++) {
        uint32_t local_column = column - desc->tile_column_base;
        npu_matrix_mqr4_wide_t raw;
        npu_matrix_mqr4_wide_t aligned;
        uint8_t shift;
        status = npu_matrix_mqr4_tiled_read_wide(
            model, desc, local_column, &raw);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_memory_read_u8(
            model, NPU_SPACE_L1,
            desc->common_shifts.addr + local_column, &shift);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_shift_left(raw, tile_shift - shift, &aligned);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (aligned < (npu_matrix_mqr4_wide_t)INT64_MIN ||
            aligned > (npu_matrix_mqr4_wide_t)INT64_MAX)
            return NPU_STATUS_NUMERIC_EXCEPTION;
        if (npu_matrix_mqr4_magnitude(aligned) > tile_max) {
            tile_max = npu_matrix_mqr4_magnitude(aligned);
        }
    }
    {
        uint64_t summary = desc->summaries.addr +
            (uint64_t)tile_index * NPU_MATRIX_MQR4_SUMMARY_BYTES;
        uint32_t byte;
        for (byte = 0u; byte < NPU_MATRIX_MQR4_SUMMARY_BYTES; byte++) {
            status = npu_memory_write_u8(
                model, NPU_SPACE_L1, summary + byte, 0u);
            if (status != NPU_STATUS_SUCCESS) return status;
        }
        status = npu_matrix_mqr4_write_le(
            model, summary, desc->tile_column_base, 4u);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_write_le(
            model, summary + 4u, desc->tile_columns, 4u);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, summary + 8u, tile_shift);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_state_write_wide(
            model, &desc->summaries,
            (uint64_t)tile_index * NPU_MATRIX_MQR4_SUMMARY_BYTES + 16u,
            tile_max);
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    accum_tiles = tile_index + 1u;
    status = npu_matrix_mqr4_write_le(
        model, desc->state.addr + 48u, accum_tiles, 4u);
    if (status != NPU_STATUS_SUCCESS) return status;
    if ((desc->last_tile != 0u) != (accum_tiles == desc->total_tiles)) {
        return NPU_STATUS_BAD_DESC;
    }
    *tile_max_out = tile_max;
    *tile_shift_out = tile_shift;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_tiled_reduce(
    npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    uint8_t *row_shift_out, uint8_t *output_shift_out,
    float *output_scale_out)
{
    npu_matrix_mqr4_uwide_t maximum = 0u;
    uint32_t accum_tiles;
    uint32_t tile;
    uint8_t row_shift = 0u;
    uint32_t output_shift = 0u;
    uint32_t activation_multiplier_raw;
    int32_t activation_multiplier;
    uint8_t activation_shift;
    npu_matrix_mqr4_wide_t scaled_maximum;
    float output_scale;
    uint32_t flags;
    npu_status_t status;

    status = npu_matrix_mqr4_state_u32(
        model, &desc->state, 48u, &accum_tiles);
    if (status != NPU_STATUS_SUCCESS || accum_tiles != desc->total_tiles ||
        desc->first_tile == 0u || desc->last_tile == 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    for (tile = 0u; tile < desc->total_tiles; tile++) {
        uint64_t summary = desc->summaries.addr +
            (uint64_t)tile * NPU_MATRIX_MQR4_SUMMARY_BYTES;
        uint64_t raw;
        uint8_t tile_shift;
        npu_matrix_mqr4_uwide_t tile_max;
        npu_matrix_mqr4_wide_t aligned;
        status = npu_matrix_mqr4_read_le(model, summary, &raw, 4u);
        if (status != NPU_STATUS_SUCCESS || (uint32_t)raw != tile * 16u) {
            return NPU_STATUS_BAD_DESC;
        }
        status = npu_memory_read_u8(
            model, NPU_SPACE_L1, summary + 8u, &tile_shift);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_matrix_mqr4_state_read_wide(
            model, &desc->summaries,
            (uint64_t)tile * NPU_MATRIX_MQR4_SUMMARY_BYTES + 16u,
            &tile_max);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (tile == 0u) {
            row_shift = tile_shift;
            maximum = tile_max;
        } else if (tile_shift > row_shift) {
            status = npu_matrix_mqr4_shift_left(
                (npu_matrix_mqr4_wide_t)maximum,
                tile_shift - row_shift, &aligned);
            if (status != NPU_STATUS_SUCCESS) return status;
            row_shift = tile_shift;
            maximum = tile_max > (npu_matrix_mqr4_uwide_t)aligned
                ? tile_max : (npu_matrix_mqr4_uwide_t)aligned;
        } else {
            status = npu_matrix_mqr4_shift_left(
                (npu_matrix_mqr4_wide_t)tile_max,
                row_shift - tile_shift, &aligned);
            if (status != NPU_STATUS_SUCCESS) return status;
            if ((npu_matrix_mqr4_uwide_t)aligned > maximum) {
                maximum = (npu_matrix_mqr4_uwide_t)aligned;
            }
        }
    }
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->state.addr + 24u,
        &activation_multiplier_raw);
    if (status != NPU_STATUS_SUCCESS) return status;
    activation_multiplier = npu_matrix_u32_as_i32(activation_multiplier_raw);
    status = npu_memory_read_u8(
        model, NPU_SPACE_L1, desc->state.addr + 28u, &activation_shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (!npu_matrix_mqr4_multiplier_valid(activation_multiplier_raw) ||
        activation_shift == 0u || activation_shift > 63u ||
        (uint32_t)row_shift + activation_shift > 126u) {
        npu_matrix_numeric_event(model, NPU_NUMERIC_INVALID_SCALE);
        return NPU_STATUS_BAD_DESC;
    }
    if (maximum > (((npu_matrix_mqr4_uwide_t)1u << 127u) - 1u)) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    status = npu_matrix_mqr4_mul_positive(
        (npu_matrix_mqr4_wide_t)maximum,
        (uint32_t)activation_multiplier, &scaled_maximum);
    if (status != NPU_STATUS_SUCCESS) return status;
    maximum = (npu_matrix_mqr4_uwide_t)scaled_maximum;
    /* Shifts 114..126 necessarily fit an INT16 quotient for a 128-bit
     * magnitude.  Avoid truncating the 141-bit comparison constant. */
    while (output_shift < 126u && output_shift < 114u &&
           maximum > ((npu_matrix_mqr4_uwide_t)32767u << output_shift)) {
        output_shift++;
    }
    if (output_shift > 126u ||
        (output_shift < 114u &&
         maximum > ((npu_matrix_mqr4_uwide_t)32767u << output_shift))) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    output_scale = (float)ldexp(
        1.0, (int)output_shift -
             ((int)row_shift + (int)activation_shift));
    status = npu_matrix_mqr4_state_write_wide(
        model, &desc->state, 32u, maximum);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_write_le(
        model, desc->state.addr + 52u, desc->total_tiles, 4u);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_write_u8(
        model, NPU_SPACE_L1, desc->state.addr + 29u, row_shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_write_u8(
        model, NPU_SPACE_L1, desc->state.addr + 30u,
        (uint8_t)output_shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_state_u32(
        model, &desc->state, 8u, &flags);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->state.addr + 8u,
        (int32_t)(flags | NPU_MATRIX_MQR4_STATE_REDUCED));
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_write_float(
        model, NPU_SPACE_L1, desc->state.addr + 60u, output_scale);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_write_float(
        model, desc->output_scale_space, desc->output_scale_addr,
        output_scale);
    if (status != NPU_STATUS_SUCCESS) return status;
    *row_shift_out = row_shift;
    *output_shift_out = (uint8_t)output_shift;
    *output_scale_out = output_scale;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_tiled_final(
    npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    uint8_t *row_shift_out, uint8_t *output_shift_out,
    float *output_scale_out, uint64_t *progress)
{
    uint32_t reduced_tiles;
    uint32_t final_tiles;
    uint32_t tile_index = desc->tile_column_base / 16u;
    uint32_t column;
    uint32_t flags;
    uint32_t activation_multiplier_raw;
    int32_t activation_multiplier;
    uint8_t row_shift;
    uint8_t output_shift;
    uint8_t activation_shift;
    int16_t output_codes[16];
    npu_status_t status;

    status = npu_matrix_mqr4_state_u32(
        model, &desc->state, 8u, &flags);
    if (status != NPU_STATUS_SUCCESS ||
        (flags & NPU_MATRIX_MQR4_STATE_REDUCED) == 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_matrix_mqr4_state_u32(
        model, &desc->state, 52u, &reduced_tiles);
    if (status != NPU_STATUS_SUCCESS || reduced_tiles != desc->total_tiles) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_matrix_mqr4_state_u32(
        model, &desc->state, 56u, &final_tiles);
    if (status != NPU_STATUS_SUCCESS || final_tiles != tile_index ||
        (desc->first_tile != 0u) != (tile_index == 0u)) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_memory_read_u8(
        model, NPU_SPACE_L1, desc->state.addr + 29u, &row_shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u8(
        model, NPU_SPACE_L1, desc->state.addr + 30u, &output_shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->state.addr + 24u,
        &activation_multiplier_raw);
    if (status != NPU_STATUS_SUCCESS) return status;
    activation_multiplier = npu_matrix_u32_as_i32(activation_multiplier_raw);
    status = npu_memory_read_u8(
        model, NPU_SPACE_L1, desc->state.addr + 28u, &activation_shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (!npu_matrix_mqr4_multiplier_valid(activation_multiplier_raw) ||
        activation_shift == 0u || activation_shift > 63u ||
        output_shift > 126u ||
        (uint32_t)row_shift + activation_shift > 126u) {
        npu_matrix_numeric_event(model, NPU_NUMERIC_INVALID_SCALE);
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_matrix_mqr4_read_float(
        model, NPU_SPACE_L1, desc->state.addr + 60u, output_scale_out);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (!isfinite(*output_scale_out) || *output_scale_out <= 0.0f ||
        *output_scale_out != (float)ldexp(
            1.0, (int)output_shift -
                 ((int)row_shift + (int)activation_shift))) {
        npu_matrix_numeric_event(model, NPU_NUMERIC_INVALID_SCALE);
        return NPU_STATUS_BAD_DESC;
    }
    for (column = desc->tile_column_base;
         column < desc->tile_column_base + desc->tile_columns; column++) {
        uint32_t local_column = column - desc->tile_column_base;
        npu_matrix_mqr4_wide_t raw;
        npu_matrix_mqr4_wide_t aligned;
        uint8_t common_shift;
        int64_t rounded;
        int32_t code;
        status = npu_matrix_mqr4_tiled_read_wide(
            model, desc, local_column, &raw);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_memory_read_u8(
            model, NPU_SPACE_L1,
            desc->common_shifts.addr + local_column,
            &common_shift);
        if (status != NPU_STATUS_SUCCESS) return status;
        /* Match the signed64 accumulator and <=15-bit left alignment in RTL. */
        if (common_shift > row_shift || (uint32_t)row_shift - common_shift > 15u ||
            raw < (npu_matrix_mqr4_wide_t)INT64_MIN ||
            raw > (npu_matrix_mqr4_wide_t)INT64_MAX)
            return NPU_STATUS_NUMERIC_EXCEPTION;
        status = npu_matrix_mqr4_shift_left(
            raw, row_shift - common_shift, &aligned);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (aligned < (npu_matrix_mqr4_wide_t)INT64_MIN ||
            aligned > (npu_matrix_mqr4_wide_t)INT64_MAX)
            return NPU_STATUS_NUMERIC_EXCEPTION;
        status = npu_matrix_mqr4_mul_positive(
            aligned, (uint32_t)activation_multiplier, &aligned);
        if (status != NPU_STATUS_SUCCESS) return status;
        rounded = npu_matrix_mqr4_round_shift(aligned, output_shift);
        code = rounded < -32768 ? -32768
            : rounded > 32767 ? 32767 : (int32_t)rounded;
        output_codes[local_column] = (int16_t)code;
        if (rounded < -32768 || rounded > 32767) {
            npu_matrix_numeric_event(model, NPU_NUMERIC_SATURATION);
            model->perf.int_saturate_count++;
        }
    }
    /* RTL computes all tile codes before its first output store. */
    for (column = 0u; column < desc->tile_columns; column++) {
        status = npu_memory_write_i16(model, desc->output.space,
            desc->output.addr + (uint64_t)column * 2u, output_codes[column]);
        if (status != NPU_STATUS_SUCCESS) return status;
        (*progress)++;
    }
    final_tiles = tile_index + 1u;
    status = npu_matrix_mqr4_write_le(
        model, desc->state.addr + 56u, final_tiles, 4u);
    if (status != NPU_STATUS_SUCCESS) return status;
    if ((desc->last_tile != 0u) != (final_tiles == desc->total_tiles)) {
        return NPU_STATUS_BAD_DESC;
    }
    *row_shift_out = row_shift;
    *output_shift_out = output_shift;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_mqr4_tiled_execute_single(
    npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    npu_matrix_mqr4_trace_t *trace, uint64_t *progress)
{
    double activation_scale = 0.0;
    float output_scale = 0.0f;
    uint8_t row_shift = 0u;
    uint8_t output_shift = 0u;
    npu_status_t status;

    if (trace == (npu_matrix_mqr4_trace_t *)0 ||
        progress == (uint64_t *)0) return NPU_STATUS_BAD_DESC;
    (void)memset(trace, 0, sizeof(*trace));
    *progress = 0u;
    status = npu_matrix_mqr4_tiled_validate(model, desc);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_matrix_mqr4_state_read_activation_scale(
        model, desc, &activation_scale);
    if (status != NPU_STATUS_SUCCESS || !isfinite(activation_scale) ||
        activation_scale <= 0.0) return NPU_STATUS_BAD_DESC;
    if (desc->phase == NPU_MATRIX_MQR4_PHASE_ACCUM) {
        npu_matrix_mqr4_uwide_t tile_max;
        status = npu_matrix_mqr4_tiled_accum(
            model, desc, &tile_max, &row_shift);
        *progress = desc->tile_columns;
    } else if (desc->phase == NPU_MATRIX_MQR4_PHASE_REDUCE) {
        status = npu_matrix_mqr4_tiled_reduce(
            model, desc, &row_shift, &output_shift, &output_scale);
        *progress = desc->total_tiles;
    } else {
        status = npu_matrix_mqr4_tiled_final(
            model, desc, &row_shift, &output_shift, &output_scale, progress);
    }
    if (status != NPU_STATUS_SUCCESS) {
        if (status == NPU_STATUS_NUMERIC_EXCEPTION)
            npu_matrix_numeric_event(model, NPU_NUMERIC_OVERFLOW);
        return status;
    }
    trace->activation_scale = activation_scale;
    trace->output_scale = output_scale;
    trace->row_shift = row_shift;
    trace->output_shift = output_shift;
    return NPU_STATUS_SUCCESS;
}

static int npu_matrix_mqr4_batch_range_valid(
    const npu_model_t *model, const npu_tensor_t *tensor,
    uint64_t bytes)
{
    return tensor->region_bytes >= bytes &&
        npu_memory_range_valid(model, tensor->space, tensor->addr, bytes);
}

static uint64_t npu_matrix_mqr4_batch_stride(uint64_t bytes)
{
    return (bytes + 7u) & ~UINT64_C(7);
}

static int npu_matrix_mqr4_batch_addr(
    uint64_t base, uint64_t stride, uint32_t row, uint64_t *address)
{
    uint64_t offset;

    if (address == (uint64_t *)0 ||
        (stride != 0u && (uint64_t)row > UINT64_MAX / stride)) {
        return 0;
    }
    offset = stride * row;
    if (UINT64_MAX - base < offset) return 0;
    *address = base + offset;
    return 1;
}

npu_status_t npu_matrix_mqr4_tiled_execute(
    npu_model_t *model, const npu_matrix_mqr4_desc_t *desc,
    npu_matrix_mqr4_trace_t *trace, uint64_t *progress)
{
    npu_matrix_mqr4_desc_t row_desc;
    npu_matrix_mqr4_trace_t row_trace;
    uint64_t row_count;
    uint64_t source_stride;
    uint64_t activation_stride;
    uint64_t output_stride;
    uint64_t shift_stride;
    uint64_t wide_bytes;
    uint64_t summary_stride;
    uint64_t output_bytes;
    uint64_t progress_total = 0u;
    uint32_t row;
    npu_status_t status;

    if (desc == (const npu_matrix_mqr4_desc_t *)0 ||
        desc->descriptor_version !=
            NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH) {
        return npu_matrix_mqr4_tiled_execute_single(
            model, desc, trace, progress);
    }
    if (model == (npu_model_t *)0 ||
        trace == (npu_matrix_mqr4_trace_t *)0 ||
        progress == (uint64_t *)0 || desc->rows < 2u ||
        desc->rows > NPU_MATRIX_MQR4_MAX_BATCH_ROWS ||
        desc->n == 0u || desc->k == 0u ||
        desc->phase == NPU_MATRIX_MQR4_PHASE_PREP ||
        desc->phase > NPU_MATRIX_MQR4_PHASE_FINAL ||
        desc->tile_columns == 0u || desc->tile_columns > 16u ||
        (desc->tile_column_base & 15u) != 0u ||
        desc->tile_column_base >= desc->n ||
        desc->tile_columns > desc->n - desc->tile_column_base) {
        return NPU_STATUS_BAD_DESC;
    }
    row_count = desc->rows;
    source_stride = npu_matrix_mqr4_batch_stride((uint64_t)desc->k * 4u);
    activation_stride = npu_matrix_mqr4_batch_stride(desc->k);
    output_stride = npu_matrix_mqr4_batch_stride((uint64_t)desc->n * 2u);
    shift_stride = npu_matrix_mqr4_batch_stride(desc->n);
    wide_bytes = (uint64_t)desc->n * NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES;
    summary_stride = (uint64_t)desc->total_tiles *
        NPU_MATRIX_MQR4_SUMMARY_BYTES;
    output_bytes = desc->phase == NPU_MATRIX_MQR4_PHASE_FINAL
        ? (row_count - 1u) * output_stride + (uint64_t)desc->tile_columns * 2u
        : desc->output.region_bytes;
    if (row_count > UINT64_MAX / source_stride ||
        row_count > UINT64_MAX / activation_stride ||
        row_count > UINT64_MAX / output_stride ||
        row_count > UINT64_MAX / shift_stride ||
        row_count > UINT64_MAX / wide_bytes ||
        row_count > UINT64_MAX / desc->n ||
        row_count > UINT64_MAX / NPU_MATRIX_MQR4_STATE_BYTES ||
        (summary_stride != 0u && row_count > UINT64_MAX / summary_stride) ||
        row_count > UINT64_MAX / 4u ||
        !npu_matrix_mqr4_batch_range_valid(
            model, &desc->source, row_count * source_stride) ||
        !npu_matrix_mqr4_batch_range_valid(
            model, &desc->activation_codes, row_count * activation_stride) ||
        (desc->phase == NPU_MATRIX_MQR4_PHASE_FINAL &&
         !npu_matrix_mqr4_batch_range_valid(
             model, &desc->output, output_bytes)) ||
        !npu_matrix_mqr4_batch_range_valid(
            model, &desc->common_shifts,
            (row_count - 1u) * shift_stride + desc->tile_columns) ||
        !npu_matrix_mqr4_batch_range_valid(
            model, &desc->wide_accumulators,
            (row_count - 1u) * wide_bytes +
                (uint64_t)desc->tile_columns * NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES) ||
        !npu_matrix_mqr4_batch_range_valid(
            model, &desc->state,
            row_count * NPU_MATRIX_MQR4_STATE_BYTES) ||
        !npu_matrix_mqr4_batch_range_valid(
            model, &desc->summaries, row_count * summary_stride) ||
        desc->output_scale_region_bytes < row_count * 4u ||
        !npu_memory_range_valid(
            model, desc->output_scale_space, desc->output_scale_addr,
            row_count * 4u)) {
        return NPU_STATUS_BAD_DESC;
    }

    (void)memset(trace, 0, sizeof(*trace));
    *progress = 0u;
    for (row = 0u; row < desc->rows; row++) {
        uint64_t output_row_stride = desc->phase == NPU_MATRIX_MQR4_PHASE_FINAL
            ? output_stride : 0u;

        row_desc = *desc;
        row_desc.descriptor_version =
            NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE;
        row_desc.rows = 1u;
        if (!npu_matrix_mqr4_batch_addr(
                desc->source.addr, source_stride,
                row, &row_desc.source.addr) ||
            !npu_matrix_mqr4_batch_addr(
                desc->activation_codes.addr, activation_stride,
                row, &row_desc.activation_codes.addr) ||
            !npu_matrix_mqr4_batch_addr(
                desc->common_shifts.addr, shift_stride,
                row, &row_desc.common_shifts.addr) ||
            !npu_matrix_mqr4_batch_addr(
                desc->wide_accumulators.addr, wide_bytes,
                row, &row_desc.wide_accumulators.addr) ||
            !npu_matrix_mqr4_batch_addr(
                desc->state.addr, NPU_MATRIX_MQR4_STATE_BYTES,
                row, &row_desc.state.addr) ||
            !npu_matrix_mqr4_batch_addr(
                desc->summaries.addr, summary_stride,
                row, &row_desc.summaries.addr) ||
            !npu_matrix_mqr4_batch_addr(
                desc->output_scale_addr, 4u,
                row, &row_desc.output_scale_addr) ||
            !npu_matrix_mqr4_batch_addr(
                desc->output.addr, output_row_stride,
                row, &row_desc.output.addr)) {
            return NPU_STATUS_ADDR_FAULT;
        }
        row_desc.source.region_bytes = (uint64_t)desc->k * 4u;
        row_desc.activation_codes.region_bytes = desc->k;
        if (desc->phase == NPU_MATRIX_MQR4_PHASE_FINAL) {
            row_desc.output.region_bytes =
                (uint64_t)desc->tile_columns * 2u;
        }
        row_desc.common_shifts.region_bytes =
            desc->tile_columns;
        row_desc.wide_accumulators.region_bytes =
            (uint64_t)desc->tile_columns *
                NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES;
        row_desc.state.region_bytes = NPU_MATRIX_MQR4_STATE_BYTES;
        row_desc.summaries.region_bytes = summary_stride;
        row_desc.output_scale_region_bytes = 4u;
        status = npu_matrix_mqr4_tiled_execute_single(
            model, &row_desc, &row_trace, &progress_total);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (row == 0u) *trace = row_trace;
        if (UINT64_MAX - *progress < progress_total) {
            *progress = UINT64_MAX;
        } else {
            *progress += progress_total;
        }
        progress_total = 0u;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_validate(const npu_model_t *model,
                                        uint8_t opcode,
                                        const npu_matrix_desc_t *desc)
{
    if (desc->batch_count == 0u ||
        desc->a.space != NPU_SPACE_L1 ||
        desc->b.space != NPU_SPACE_L1 ||
        desc->c.space != NPU_SPACE_L1 ||
        !npu_dtype_valid(desc->a.dtype) ||
        !npu_dtype_valid(desc->b.dtype) ||
        !npu_dtype_valid(desc->c.dtype)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->round_mode > NPU_ROUND_TO_NEG_INF ||
        desc->overflow_mode > NPU_OVERFLOW_WRAP ||
        desc->direct_accumulate_c > 1u ||
        desc->direct_compact_a > 1u ||
        desc->direct_compact_c > 1u ||
        desc->direct_b_int4 > 1u ||
        desc->direct_b_q6 > 1u ||
        desc->direct_q4_block_partials > 1u ||
        desc->direct_awq_grouped_requant > 1u ||
        desc->direct_compact_requant > 1u ||
        desc->direct_ultra_compact_requant > 1u) {
        return NPU_STATUS_BAD_DESC;
    }
    if ((desc->direct_b_int4 != 0u && desc->direct_b_q6 != 0u) ||
        (desc->a.dtype != desc->b.dtype &&
         !(opcode == NPU_MATRIX_DIRECT_GEMM &&
           desc->direct_b_int4 != 0u &&
           desc->a.dtype == NPU_DTYPE_INT8 &&
           desc->b.dtype == NPU_DTYPE_INT4)) ||
        !((desc->a.dtype == NPU_DTYPE_INT8) ||
          (desc->a.dtype == NPU_DTYPE_INT16))) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    if (opcode == NPU_MATRIX_DIRECT_GEMM) {
        if (desc->direct_panel_layout == 0u ||
            desc->batch_count != 1u || desc->m == 0u || desc->m > 16u ||
            desc->n == 0u || desc->n > 16u ||
            desc->k == 0u ||
            (desc->a.dtype == NPU_DTYPE_INT4
                 ? desc->k > 511u
                 : (desc->direct_b_int4 != 0u
                        ? desc->k > 4864u
                        : (desc->direct_b_q6 != 0u
                               ? desc->k > 2048u
                               : desc->k > 16384u))) ||
            desc->c.dtype != NPU_DTYPE_INT32 ||
            desc->transpose_a != 0u || desc->transpose_b != 0u ||
            desc->bias_enable != 0u || desc->residual_enable != 0u ||
            desc->accum_from_src2 != 0u || desc->relu_enable != 0u ||
            desc->final_output == 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->requant_enable != 0u &&
            (!((desc->direct_b_int4 != 0u &&
                desc->a.dtype == NPU_DTYPE_INT8 &&
                desc->b.dtype == NPU_DTYPE_INT4) ||
               (desc->a.dtype == NPU_DTYPE_INT4 &&
                desc->b.dtype == NPU_DTYPE_INT4)) ||
             desc->m != 1u ||
             desc->direct_compact_c == 0u ||
             desc->direct_q4_block_partials != 0u ||
             desc->direct_b_q6 != 0u ||
             desc->inline_requant_enable != 0u ||
             desc->requant_count != 16u ||
             desc->requant_region_bytes <
                 (desc->direct_ultra_compact_requant != 0u
                      ? NPU_MATRIX_ULTRA_COMPACT_REQUANT_BYTES
                      : (desc->direct_compact_requant != 0u
                      ? NPU_MATRIX_COMPACT_REQUANT_BYTES
                      : NPU_MATRIX_REQUANT_HEADER_BYTES +
                            16u * NPU_MATRIX_REQUANT_ENTRY_BYTES)) ||
             (desc->requant_addr & 7u) != 0u)) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_compact_requant != 0u &&
            (desc->requant_enable == 0u || desc->direct_b_int4 == 0u ||
             desc->a.dtype != NPU_DTYPE_INT8 ||
             desc->b.dtype != NPU_DTYPE_INT4)) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_awq_grouped_requant != 0u &&
            (desc->requant_enable == 0u || desc->k < 256u ||
             desc->k > 4864u || (desc->k & 127u) != 0u)) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_compact_c != 0u &&
            (desc->m != 1u ||
             (desc->direct_q4_block_partials == 0u &&
              desc->direct_b_q6 == 0u &&
              desc->c.region_bytes != 64u))) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_q4_block_partials != 0u &&
            (desc->direct_b_int4 == 0u ||
             desc->direct_accumulate_c != 0u ||
             desc->m != 1u || desc->direct_compact_c == 0u ||
             desc->c.region_bytes !=
                 ((uint64_t)desc->k + 31u) / 32u * 64u)) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->direct_b_q6 != 0u &&
            (desc->a.dtype != NPU_DTYPE_INT8 ||
             desc->b.dtype != NPU_DTYPE_INT8 ||
             desc->direct_accumulate_c != 0u ||
             desc->direct_q4_block_partials != 0u ||
             desc->m != 1u || desc->direct_compact_c == 0u ||
             desc->c.region_bytes !=
                 ((uint64_t)desc->k + 15u) / 16u * 64u)) {
            return NPU_STATUS_BAD_DESC;
        }
    } else if (desc->direct_panel_layout != 0u ||
               desc->direct_accumulate_c != 0u ||
               desc->direct_compact_a != 0u ||
               desc->direct_compact_c != 0u ||
               desc->direct_b_int4 != 0u ||
               desc->direct_b_q6 != 0u ||
               desc->direct_q4_block_partials != 0u ||
               desc->direct_awq_grouped_requant != 0u ||
               desc->direct_compact_requant != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->b_tiled == 0u || desc->transpose_b != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (opcode == NPU_MATRIX_GEMM && desc->batch_count != 1u) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (opcode == NPU_MATRIX_BMM && desc->batch_count < 1u) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->residual_enable != 0u &&
        desc->accum_from_src2 != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if ((desc->residual_enable != 0u ||
         desc->accum_from_src2 != 0u) &&
        (desc->src2.dtype != NPU_DTYPE_INT32 ||
         desc->src2.space != NPU_SPACE_L1)) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    if (desc->bias_enable != 0u &&
        (desc->bias_count != desc->n ||
         desc->bias_stride_bytes < 4u)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->output_zero_point != 0) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->c.dtype == NPU_DTYPE_INT32) {
        uint8_t direct_requant =
            opcode == NPU_MATRIX_DIRECT_GEMM && desc->requant_enable != 0u;
        if (direct_requant != 0u) {
            if (desc->requant_count != 16u ||
                desc->requant_region_bytes <
                    (desc->direct_ultra_compact_requant != 0u
                         ? NPU_MATRIX_ULTRA_COMPACT_REQUANT_BYTES
                         : (desc->direct_compact_requant != 0u
                         ? NPU_MATRIX_COMPACT_REQUANT_BYTES
                         : NPU_MATRIX_REQUANT_HEADER_BYTES +
                               16u * NPU_MATRIX_REQUANT_ENTRY_BYTES)) ||
                desc->inline_requant_enable != 0u ||
                desc->inline_requant_multiplier != 0u ||
                desc->inline_requant_shift != 0) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->requant_enable != 0u ||
                   desc->requant_addr != 0u ||
                   desc->requant_count != 0u ||
                   desc->requant_region_bytes != 0u ||
                   desc->inline_requant_enable != 0u ||
                   desc->inline_requant_multiplier != 0u ||
                   desc->inline_requant_shift != 0) {
            return NPU_STATUS_BAD_DESC;
        }
    } else {
        if (desc->requant_enable == 0u) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->inline_requant_enable != 0u) {
            if (desc->inline_requant_multiplier == 0u ||
                desc->inline_requant_multiplier > 0x7fffffffu ||
                desc->inline_requant_shift < -31 ||
                desc->inline_requant_shift > 63 ||
                desc->requant_addr != 0u ||
                desc->requant_count != 0u ||
                desc->requant_region_bytes != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (!(desc->requant_count == 1u ||
                     desc->requant_count == desc->n) ||
                   desc->requant_region_bytes <
                       (uint64_t)desc->requant_count * 8u) {
            return NPU_STATUS_BAD_DESC;
        }
    }
    if (desc->final_output == 0u &&
        (desc->bias_enable != 0u ||
         desc->residual_enable != 0u ||
         desc->relu_enable != 0u ||
         desc->requant_enable != 0u ||
         desc->c.dtype != NPU_DTYPE_INT32)) {
        return NPU_STATUS_BAD_DESC;
    }
    if ((opcode == NPU_MATRIX_GEMM_ACCUM ||
         opcode == NPU_MATRIX_GEMM_ACCUM_HOLD) &&
        (desc->accum_from_src2 == 0u ||
         desc->final_output != 0u ||
         desc->c.dtype != NPU_DTYPE_INT32)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (model->config.mt == 0u ||
        model->config.kt == 0u ||
        model->config.nt == 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_zero(npu_model_t *model,
                                    const npu_matrix_desc_t *desc,
                                    uint64_t *progress)
{
    uint32_t batch;
    uint32_t m;
    uint32_t n;
    int32_t old_value;
    npu_status_t status;

    if (desc->c.dtype != NPU_DTYPE_INT32) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    if (desc->batch_count != 1u ||
        desc->k != 0u ||
        desc->c.space != NPU_SPACE_L1 ||
        desc->bias_enable != 0u ||
        desc->residual_enable != 0u ||
        desc->accum_from_src2 != 0u ||
        desc->final_output != 0u ||
        desc->relu_enable != 0u ||
        desc->requant_enable != 0u ||
        desc->bias_addr != 0u ||
        desc->bias_count != 0u ||
        desc->requant_addr != 0u ||
        desc->requant_count != 0u ||
        desc->requant_region_bytes != 0u ||
        desc->inline_requant_enable != 0u ||
        desc->inline_requant_multiplier != 0u ||
        desc->inline_requant_shift != 0 ||
        desc->output_zero_point != 0) {
        return NPU_STATUS_BAD_DESC;
    }
    for (batch = 0u; batch < desc->batch_count; batch++) {
        for (m = 0u; m < desc->m; m++) {
            for (n = 0u; n < desc->n; n++) {
                status = npu_tensor_read(model, &desc->c,
                                         batch, m, n, &old_value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
    }
    for (batch = 0u; batch < desc->batch_count; batch++) {
        for (m = 0u; m < desc->m; m++) {
            for (n = 0u; n < desc->n; n++) {
                status = npu_tensor_write(model, &desc->c,
                                          batch, m, n, 0);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                (*progress)++;
            }
        }
    }
    return NPU_STATUS_SUCCESS;
}

static void npu_matrix_psum_invalidate(npu_model_t *model)
{
    model->matrix_psum_valid = 0u;
    model->matrix_psum_has_data = 0u;
}

static int npu_matrix_psum_metadata_match(
    const npu_model_t *model,
    const npu_matrix_desc_t *desc)
{
    return model->matrix_psum_valid != 0u &&
           model->matrix_psum_c_addr == desc->c.addr &&
           model->matrix_psum_m == desc->m &&
           model->matrix_psum_n == desc->n &&
           model->matrix_psum_ldc_bytes ==
               desc->c.row_stride_bytes;
}

static npu_status_t npu_matrix_zero_local(
    npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint64_t *progress)
{
    uint64_t last_row;
    uint64_t span;

    npu_matrix_psum_invalidate(model);
    if (desc->c.dtype != NPU_DTYPE_INT32) {
        return NPU_STATUS_DTYPE_UNSUPPORTED;
    }
    if (desc->batch_count != 1u ||
        desc->m == 0u || desc->m > 64u ||
        desc->n == 0u || desc->n > 64u ||
        desc->k != 0u ||
        desc->c.space != NPU_SPACE_L1 ||
        desc->c.row_stride_bytes < desc->n * 4u ||
        (desc->c.row_stride_bytes & 3u) != 0u ||
        desc->bias_enable != 0u ||
        desc->residual_enable != 0u ||
        desc->accum_from_src2 != 0u ||
        desc->final_output != 0u ||
        desc->relu_enable != 0u ||
        desc->requant_enable != 0u ||
        desc->bias_addr != 0u ||
        desc->bias_count != 0u ||
        desc->requant_addr != 0u ||
        desc->requant_count != 0u ||
        desc->requant_region_bytes != 0u ||
        desc->inline_requant_enable != 0u ||
        desc->inline_requant_multiplier != 0u ||
        desc->inline_requant_shift != 0 ||
        desc->output_zero_point != 0) {
        return NPU_STATUS_BAD_DESC;
    }
    last_row = (uint64_t)(desc->m - 1u) *
               desc->c.row_stride_bytes;
    if (UINT64_MAX - last_row < (uint64_t)desc->n * 4u) {
        return NPU_STATUS_ADDR_FAULT;
    }
    span = last_row + (uint64_t)desc->n * 4u;
    if ((desc->c.region_bytes != 0u &&
         desc->c.region_bytes < span) ||
        !npu_memory_range_valid(
            model, NPU_SPACE_L1, desc->c.addr, span)) {
        return NPU_STATUS_ADDR_FAULT;
    }

    model->matrix_psum_valid = 1u;
    model->matrix_psum_has_data = 0u;
    model->matrix_psum_c_addr = desc->c.addr;
    model->matrix_psum_m = desc->m;
    model->matrix_psum_n = desc->n;
    model->matrix_psum_ldc_bytes = desc->c.row_stride_bytes;
    *progress = (uint64_t)desc->m * desc->n;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_psum_product(
    npu_model_t *model,
    const npu_matrix_desc_t *desc,
    uint32_t m,
    uint32_t n,
    int count_saturation,
    int32_t *value)
{
    npu_matrix_desc_t product = *desc;

    product.residual_enable = 0u;
    product.accum_from_src2 = 0u;
    return npu_matrix_accumulator(
        model, &product, 0u, m, n, value, count_saturation);
}

static npu_status_t npu_matrix_psum_execute(
    npu_model_t *model,
    uint8_t opcode,
    const npu_matrix_desc_t *desc,
    uint64_t *progress)
{
    uint32_t m;
    uint32_t n;
    uint32_t index;
    int32_t product;
    int32_t combined;
    int64_t sum;
    npu_status_t status;

    if (!npu_matrix_psum_metadata_match(model, desc)) {
        npu_matrix_psum_invalidate(model);
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_matrix_validate(model, opcode, desc);
    if (status != NPU_STATUS_SUCCESS ||
        desc->m > 64u || desc->n > 64u) {
        npu_matrix_psum_invalidate(model);
        return status == NPU_STATUS_SUCCESS
                   ? NPU_STATUS_BAD_DESC
                   : status;
    }

    for (m = 0u; m < desc->m; m++) {
        for (n = 0u; n < desc->n; n++) {
            status = npu_matrix_psum_product(
                model, desc, m, n, 0, &product);
            if (status != NPU_STATUS_SUCCESS) {
                npu_matrix_psum_invalidate(model);
                return status;
            }
        }
    }
    for (m = 0u; m < desc->m; m++) {
        for (n = 0u; n < desc->n; n++) {
            index = m * 64u + n;
            status = npu_matrix_psum_product(
                model, desc, m, n, 1, &product);
            if (status != NPU_STATUS_SUCCESS) {
                npu_matrix_psum_invalidate(model);
                return status;
            }
            sum = product;
            if (model->matrix_psum_has_data != 0u) {
                sum += model->matrix_psum_cache[index];
            }
            status = npu_cast_integer(
                model, sum, NPU_DTYPE_INT32,
                NPU_OVERFLOW_SATURATE, &combined);
            if (status != NPU_STATUS_SUCCESS) {
                npu_matrix_psum_invalidate(model);
                return status;
            }
            if (opcode == NPU_MATRIX_GEMM_ACCUM_HOLD) {
                model->matrix_psum_cache[index] = combined;
            } else {
                status = npu_matrix_write_result(
                    model, desc, 0u, m, n, combined);
                if (status != NPU_STATUS_SUCCESS) {
                    npu_matrix_psum_invalidate(model);
                    return status;
                }
            }
            (*progress)++;
        }
    }
    if (opcode == NPU_MATRIX_GEMM_ACCUM_HOLD) {
        model->matrix_psum_has_data = 1u;
    } else {
        npu_matrix_psum_invalidate(model);
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_matrix_preflight(
    npu_model_t *model,
    const npu_matrix_desc_t *desc)
{
    uint32_t batch;
    uint32_t m;
    uint32_t n;
    int32_t accumulator;
    int32_t old_value;
    npu_requant_t requant;
    npu_status_t status;

    for (batch = 0u; batch < desc->batch_count; batch++) {
        for (m = 0u; m < desc->m; m++) {
            for (n = 0u; n < desc->n; n++) {
                status = npu_matrix_accumulator(model, desc, batch,
                                                m, n, &accumulator, 0);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                status = npu_tensor_read(model, &desc->c,
                                         batch, m, n, &old_value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                if (desc->c.dtype != NPU_DTYPE_INT32) {
                    status = npu_matrix_read_requant(model, desc, n,
                                                     &requant);
                    if (status != NPU_STATUS_SUCCESS) {
                        return status;
                    }
                }
            }
        }
    }
    return NPU_STATUS_SUCCESS;
}

npu_status_t npu_matrix_execute(npu_model_t *model,
                                uint8_t opcode,
                                const npu_matrix_desc_t *desc,
                                uint64_t *progress)
{
    uint32_t batch;
    uint32_t m;
    uint32_t n;
    int32_t accumulator;
    npu_status_t status;

    if (model == (npu_model_t *)0 ||
        desc == (const npu_matrix_desc_t *)0 ||
        progress == (uint64_t *)0) {
        return NPU_STATUS_BAD_DESC;
    }
    *progress = 0u;
    if (opcode != NPU_MATRIX_GEMM &&
        opcode != NPU_MATRIX_BMM &&
        opcode != NPU_MATRIX_GEMM_ACCUM &&
        opcode != NPU_MATRIX_GEMM_ZERO &&
        opcode != NPU_MATRIX_GEMM_ZERO_LOCAL &&
        opcode != NPU_MATRIX_GEMM_ACCUM_HOLD &&
        opcode != NPU_MATRIX_DIRECT_GEMM) {
        return NPU_STATUS_ILLEGAL_OPCODE;
    }
    if (opcode == NPU_MATRIX_GEMM_ZERO_LOCAL) {
        return npu_matrix_zero_local(model, desc, progress);
    }
    if (opcode == NPU_MATRIX_GEMM_ACCUM_HOLD) {
        return npu_matrix_psum_execute(
            model, opcode, desc, progress);
    }
    if (opcode == NPU_MATRIX_GEMM_ACCUM &&
        model->matrix_psum_valid != 0u) {
        return npu_matrix_psum_execute(
            model, opcode, desc, progress);
    }
    if (model->matrix_psum_valid != 0u &&
        model->matrix_execution_context == 0u) {
        npu_matrix_psum_invalidate(model);
    }
    if (opcode == NPU_MATRIX_GEMM_ZERO) {
        return npu_matrix_zero(model, desc, progress);
    }
    status = npu_matrix_validate(model, opcode, desc);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (desc->m == 0u || desc->n == 0u) {
        return NPU_STATUS_SUCCESS;
    }

    if (opcode != NPU_MATRIX_DIRECT_GEMM) {
        status = npu_matrix_preflight(model, desc);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }

    if (opcode == NPU_MATRIX_DIRECT_GEMM &&
        desc->requant_enable != 0u) {
        if (desc->direct_awq_grouped_requant != 0u) {
            return npu_matrix_direct_grouped_requant_execute(
                model, desc, progress);
        }
        return npu_matrix_direct_requant_execute(model, desc, progress);
    }

    if (desc->direct_q4_block_partials != 0u ||
        desc->direct_b_q6 != 0u) {
        return npu_matrix_direct_block_partials(model, desc, progress);
    }

    for (batch = 0u; batch < desc->batch_count; batch++) {
        for (m = 0u; m < desc->m; m++) {
            for (n = 0u; n < desc->n; n++) {
                status = npu_matrix_accumulator(model, desc, batch,
                                                m, n, &accumulator, 1);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                status = npu_matrix_write_result(model, desc, batch,
                                                 m, n, accumulator);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                (*progress)++;
            }
        }
    }
    return NPU_STATUS_SUCCESS;
}
