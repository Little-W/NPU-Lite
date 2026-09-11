#include "npu_internal.h"

#include <limits.h>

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
          (desc->a.dtype == NPU_DTYPE_INT16) ||
          (opcode == NPU_MATRIX_DIRECT_GEMM &&
           desc->a.dtype == NPU_DTYPE_INT4))) {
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
            (desc->direct_b_int4 == 0u || desc->a.dtype != NPU_DTYPE_INT8 ||
             desc->b.dtype != NPU_DTYPE_INT4 || desc->m != 1u ||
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
            desc->requant_enable == 0u) {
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
