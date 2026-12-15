#include "npu_driver_internal.h"

#include <string.h>

static void npu_drv_store_u32(uint8_t *destination, uint32_t value)
{
    uint32_t byte;
    for (byte = 0u; byte < 4u; ++byte) {
        destination[byte] = (uint8_t)(value >> (byte * 8u));
    }
}

static void npu_drv_store_u64(uint8_t *destination, uint64_t value)
{
    uint32_t byte;
    for (byte = 0u; byte < 8u; ++byte) {
        destination[byte] = (uint8_t)(value >> (byte * 8u));
    }
}

int npu_drv_event_encode(npu_drv_event_t event, uint8_t *encoded)
{
    if (encoded == (uint8_t *)0 ||
        (event.id != NPU_DRV_EVENT_NONE &&
         event.id > NPU_DRV_MAX_EVENT_ID)) {
        return NPU_DRV_EINVAL;
    }
    *encoded = event.id;
    return NPU_DRV_OK;
}

int npu_drv_event_decode(uint8_t encoded, npu_drv_event_t *event)
{
    if (event == (npu_drv_event_t *)0 ||
        (encoded != NPU_DRV_EVENT_NONE &&
         encoded > NPU_DRV_MAX_EVENT_ID)) {
        return NPU_DRV_EINVAL;
    }
    event->id = encoded;
    return NPU_DRV_OK;
}

int npu_drv_payload_field_set(npu_drv_payload80_t *payload,
                              uint8_t lsb,
                              uint8_t width,
                              uint64_t value)
{
    uint8_t bit;

    if (payload == (npu_drv_payload80_t *)0 ||
        width == 0u || width > 64u ||
        lsb >= 80u || width > (uint8_t)(80u - lsb) ||
        (width < 64u && value >= (UINT64_C(1) << width))) {
        return NPU_DRV_EINVAL;
    }
    for (bit = 0u; bit < width; bit++) {
        uint8_t destination = (uint8_t)(lsb + bit);
        uint64_t source_mask = UINT64_C(1) << bit;

        if (destination < 64u) {
            uint64_t destination_mask = UINT64_C(1) << destination;
            if ((payload->lo & destination_mask) != 0u) {
                return NPU_DRV_EINVAL;
            }
            if ((value & source_mask) != 0u) {
                payload->lo |= destination_mask;
            }
        } else {
            uint16_t destination_mask =
                (uint16_t)(UINT16_C(1) << (destination - 64u));
            if ((payload->hi & destination_mask) != 0u) {
                return NPU_DRV_EINVAL;
            }
            if ((value & source_mask) != 0u) {
                payload->hi =
                    (uint16_t)(payload->hi | destination_mask);
            }
        }
    }
    return NPU_DRV_OK;
}

int npu_drv_aref_encode(uint8_t ddr_space,
                        uint8_t base_select,
                        uint32_t byte_offset,
                        uint32_t *encoded)
{
    if (encoded == (uint32_t *)0 ||
        ddr_space > 1u ||
        byte_offset > UINT32_C(0x00ffffff) ||
        (ddr_space == 0u && (base_select != 0u ||
                              byte_offset > NPU_DRV_L1_ADDR_MAX)) ||
        (ddr_space != 0u && base_select >= 6u)) {
        return NPU_DRV_EINVAL;
    }
    *encoded =
        ((uint32_t)ddr_space << 27u) |
        ((uint32_t)base_select << 24u) |
        byte_offset;
    return NPU_DRV_OK;
}

int npu_drv_lref_encode(uint32_t byte_address,
                        uint8_t unit_shift,
                        uint8_t width,
                        uint16_t *encoded)
{
    uint32_t reference;
    uint32_t alignment_mask;

    if (encoded == (uint16_t *)0 ||
        unit_shift >= 31u || width == 0u || width > 16u) {
        return NPU_DRV_EINVAL;
    }
    alignment_mask = (UINT32_C(1) << unit_shift) - 1u;
    reference = byte_address >> unit_shift;
    if ((byte_address & alignment_mask) != 0u ||
        reference >= (UINT32_C(1) << width)) {
        return NPU_DRV_ERANGE;
    }
    *encoded = (uint16_t)reference;
    return NPU_DRV_OK;
}

int npu_drv_dma_gather_nd_payload_encode(
    uint32_t source_aref,
    uint16_t index_ref,
    uint16_t destination_ref,
    uint16_t block_count,
    uint16_t block_bytes,
    npu_drv_payload80_t *payload)
{
    uint8_t source_base =
        (uint8_t)((source_aref >> 24u) & UINT32_C(0x7));

    if (payload == (npu_drv_payload80_t *)0 ||
        (source_aref & UINT32_C(0xf0000000)) != 0u ||
        (source_aref & UINT32_C(0x08000000)) == 0u ||
        source_base >= 6u ||
        block_count == 0u || block_count > 256u ||
        block_bytes == 0u || block_bytes > 4096u) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(
            payload, 52u, 28u, source_aref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 36u, 16u, index_ref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 20u, 16u, destination_ref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 12u, 8u, block_count - 1u) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 0u, 12u, block_bytes - 1u) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_dma_scatter_nd_payload_encode(
    uint32_t destination_aref,
    uint16_t index_ref,
    uint16_t source_ref,
    uint16_t block_count,
    uint16_t block_bytes,
    npu_drv_payload80_t *payload)
{
    return npu_drv_dma_gather_nd_payload_encode(
        destination_aref, index_ref, source_ref,
        block_count, block_bytes, payload);
}

int npu_drv_vector_add_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint8_t length,
    npu_drv_broadcast_t source0_broadcast,
    npu_drv_broadcast_t source1_broadcast,
    npu_drv_add_overflow_t overflow_mode,
    npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 32u ||
        source0_broadcast > NPU_DRV_BROADCAST_FEATURE ||
        source1_broadcast > NPU_DRV_BROADCAST_FEATURE ||
        (overflow_mode != NPU_DRV_ADD_SATURATE &&
         overflow_mode != NPU_DRV_ADD_WRAP)) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source0_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 48u, 16u, source1_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 16u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 11u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 6u, 5u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 4u, 2u, source0_broadcast) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 2u, 2u, source1_broadcast) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 2u, overflow_mode) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_qadd_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_broadcast_t source1_broadcast,
    npu_drv_payload80_t *payload)
{
    uint32_t metadata;

    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u ||
        source1_broadcast > NPU_DRV_BROADCAST_FEATURE ||
        (params_ref & 3u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    metadata = ((uint32_t)params_ref << 3u) |
               ((uint32_t)source1_broadcast << 1u) | 1u;
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source0_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 48u, 16u, source1_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 19u, metadata) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_qmul_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_broadcast_t source1_broadcast,
    npu_drv_payload80_t *payload)
{
    return npu_drv_complex_qadd_payload_encode(
        source0_ref, source1_ref, destination_ref, params_ref,
        rows, length, source1_broadcast, payload);
}

int npu_drv_complex_requantize_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_dtype_t destination_dtype,
    npu_drv_payload80_t *payload)
{
    return npu_drv_complex_requantize_layout_payload_encode(
        source_ref, destination_ref, params_ref, rows, length,
        destination_dtype, 0u, payload);
}

int npu_drv_complex_requantize_layout_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_dtype_t destination_dtype,
    uint8_t matrix_compact_a,
    npu_drv_payload80_t *payload)
{
    uint32_t metadata;

    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u ||
        (destination_dtype != NPU_DRV_DTYPE_INT8 &&
         destination_dtype != NPU_DRV_DTYPE_INT16) ||
        matrix_compact_a > 1u ||
        (matrix_compact_a != 0u &&
         (rows != 1u || destination_dtype != NPU_DRV_DTYPE_INT8)) ||
        (params_ref & 3u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    metadata = ((uint32_t)params_ref << 3u) |
               ((uint32_t)matrix_compact_a << 3u) |
               ((uint32_t)destination_dtype << 1u) | 1u;
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 19u, metadata) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_qactivation_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_activation_t function,
    npu_drv_payload80_t *payload)
{
    uint32_t metadata;

    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u ||
        (function > NPU_DRV_ACT_SILU &&
         function != NPU_DRV_ACT_SILU_STREAM) ||
        (params_ref & 3u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    metadata = ((uint32_t)params_ref << 3u) |
               ((uint32_t)(function == NPU_DRV_ACT_SILU_STREAM
                               ? NPU_DRV_ACT_SILU
                               : function) << 1u) |
               (function == NPU_DRV_ACT_SILU_STREAM ? 8u : 0u) | 1u;
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 19u, metadata) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_fp32_silu_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload)
{
    int status = npu_drv_complex_qactivation_payload_encode(
        source_ref, destination_ref, 0u, rows, length,
        NPU_DRV_ACT_SILU, payload);
    if (status != NPU_DRV_OK) return status;
    payload->lo &= ~UINT64_C(0x7ffff);
    payload->lo |= (UINT64_C(3) << 17u) |
                   ((uint64_t)NPU_DRV_DTYPE_INT32 << 7u) | UINT64_C(2);
    return NPU_DRV_OK;
}

int npu_drv_complex_rope_payload_encode(
    uint16_t source_ref,
    uint16_t coefficient_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u || (length & 1u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 48u, 16u, coefficient_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_fp32_add_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source0_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 48u, 16u, source1_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_mixed_fma_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload)
{
    return npu_drv_complex_mixed_fma_q_payload_encode(
        source0_ref, source1_ref, destination_ref, rows, length,
        0u, 0u, 0u, 0u, payload);
}

int npu_drv_complex_mixed_fma_q_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    uint8_t input_fixed,
    uint8_t output_fixed,
    uint8_t input_fraction_bits,
    uint8_t output_fraction_bits,
    npu_drv_payload80_t *payload)
{
    uint32_t metadata;
    int status;

    if (input_fixed > 1u || output_fixed > 1u ||
        input_fraction_bits > 31u || output_fraction_bits > 31u) {
        return NPU_DRV_EINVAL;
    }
    status = npu_drv_complex_fp32_add_payload_encode(
        source0_ref, source1_ref, destination_ref, rows, length, payload);
    if (status != NPU_DRV_OK) {
        return status;
    }
    metadata = (uint32_t)input_fixed |
        ((uint32_t)output_fixed << 1u) |
        ((uint32_t)input_fraction_bits << 2u) |
        ((uint32_t)output_fraction_bits << 7u);
    return npu_drv_payload_field_set(payload, 0u, 19u, metadata);
}

int npu_drv_complex_i2f_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    uint8_t fraction_bits,
    npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 || rows == 0u || rows > 32u ||
        length == 0u || length > 256u || fraction_bits > 31u) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source_ref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 5u, fraction_bits) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_fp32_mac_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    uint8_t source0_is_int32,
    npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u ||
        source0_is_int32 > 1u) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source0_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 48u, 16u, source1_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 1u,
                                  source0_is_int32) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_fp32_mac_row_scaled_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t row_scale_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    uint8_t source0_is_int32,
    uint8_t source1_feature_broadcast,
    npu_drv_payload80_t *payload)
{
    int status;

    if (source1_feature_broadcast > 1u) {
        return NPU_DRV_EINVAL;
    }
    status = npu_drv_complex_fp32_mac_payload_encode(
        source0_ref, source1_ref, destination_ref, rows, length,
        source0_is_int32, payload);
    if (status != NPU_DRV_OK) {
        return status;
    }
    if (npu_drv_payload_field_set(payload, 3u, 16u, row_scale_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 2u, 1u, source1_feature_broadcast) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 1u, 1u, 1u) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_fp32_reduce_mac_payload_encode(
    uint16_t partial_ref,
    uint16_t scale_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload)
{
    return npu_drv_complex_fp32_mac_payload_encode(
        partial_ref, scale_ref, destination_ref, rows, length, 1u,
        payload);
}

int npu_drv_complex_fp32_sum_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u ||
        (slice_role != NPU_DRV_COMPLEX_SLICE_SINGLE &&
         slice_role != NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL &&
         slice_role != NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL) ||
        (slice_role != NPU_DRV_COMPLEX_SLICE_SINGLE && rows != 1u)) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 14u, 3u, slice_role) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_fp16_wide_sum_payload_encode(
    uint16_t source_ref, uint16_t destination_ref,
    uint8_t rows, uint16_t length,
    npu_drv_complex_slice_role_t slice_role, npu_drv_payload80_t *payload)
{
    int status = npu_drv_complex_fp32_sum_payload_encode(
        source_ref, destination_ref, rows, length, slice_role, payload);
    if (status != NPU_DRV_OK) return status;
    return npu_drv_payload_field_set(payload, 13u, 1u, 1u);
}

int npu_drv_complex_argmax_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload)
{
    return npu_drv_complex_fp32_sum_payload_encode(
        source_ref, destination_ref, rows, length, slice_role, payload);
}

int npu_drv_complex_fp32_argmax_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload)
{
    int result = npu_drv_complex_argmax_payload_encode(
        source_ref, destination_ref, rows, length, slice_role, payload);
    if (result != NPU_DRV_OK) {
        return result;
    }
    return npu_drv_payload_field_set(payload, 13u, 1u, 1u);
}

int npu_drv_complex_qsoftmax_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload)
{
    return npu_drv_complex_qsoftmax_slice_payload_encode(
        source_ref, destination_ref, params_ref, rows, length,
        NPU_DRV_COMPLEX_SLICE_SINGLE, payload);
}

int npu_drv_complex_qsoftmax_slice_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload)
{
    uint32_t metadata;

    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u ||
        slice_role > NPU_DRV_COMPLEX_SLICE_OUTPUT_FINAL ||
        (slice_role != NPU_DRV_COMPLEX_SLICE_SINGLE && rows != 1u) ||
        (params_ref & 3u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    metadata = ((uint32_t)params_ref << 3u) |
               ((uint32_t)slice_role << 1u) | 1u;
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 19u, metadata) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_qnorm_payload_encode(
    uint16_t source_ref,
    uint16_t gamma_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_norm_t function,
    npu_drv_payload80_t *payload)
{
    return npu_drv_complex_qnorm_slice_payload_encode(
        source_ref, gamma_ref, destination_ref, params_ref, rows, length,
        function, NPU_DRV_COMPLEX_SLICE_SINGLE, payload);
}

int npu_drv_complex_qnorm_slice_payload_encode(
    uint16_t source_ref,
    uint16_t gamma_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_norm_t function,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload)
{
    uint32_t metadata;

    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u ||
        length == 0u || length > 256u ||
        function > NPU_DRV_NORM_RMSNORM ||
        slice_role > NPU_DRV_COMPLEX_SLICE_OUTPUT_FINAL ||
        (slice_role != NPU_DRV_COMPLEX_SLICE_SINGLE && rows != 1u) ||
        (function == NPU_DRV_NORM_RMSNORM &&
         (slice_role == NPU_DRV_COMPLEX_SLICE_REDUCE1_PARTIAL ||
          slice_role == NPU_DRV_COMPLEX_SLICE_REDUCE1_FINAL)) ||
        (params_ref & 3u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    metadata = ((uint32_t)function << 18u) |
               ((uint32_t)params_ref << 2u) |
               ((uint32_t)slice_role << 1u) | 1u;
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 48u, 16u, gamma_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 19u, metadata) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_complex_stat_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_stat_t function,
    npu_drv_payload80_t *payload)
{
    return npu_drv_complex_stat_slice_payload_encode(
        source_ref, destination_ref, rows, length, function,
        NPU_DRV_COMPLEX_SLICE_SINGLE, payload);
}

int npu_drv_complex_stat_slice_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_stat_t function,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload)
{
    uint32_t metadata;

    if (payload == (npu_drv_payload80_t *)0 ||
        rows == 0u || rows > 32u || length == 0u || length > 256u ||
        function > NPU_DRV_STAT_SUMSQ ||
        (slice_role != NPU_DRV_COMPLEX_SLICE_SINGLE &&
         slice_role != NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL &&
         slice_role != NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL) ||
        (slice_role != NPU_DRV_COMPLEX_SLICE_SINGLE && rows != 1u)) {
        return NPU_DRV_EINVAL;
    }
    metadata = ((uint32_t)function << 17u) |
               ((uint32_t)slice_role << 14u);
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 64u, 16u, source_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 16u, destination_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 27u, 5u, rows - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 19u, 8u, length - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 19u, metadata) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

static int npu_drv_dtype_is_active(npu_drv_dtype_t dtype)
{
    return dtype == NPU_DRV_DTYPE_INT4 ||
           dtype == NPU_DRV_DTYPE_INT8 ||
           dtype == NPU_DRV_DTYPE_INT16 ||
           dtype == NPU_DRV_DTYPE_INT32;
}

static int npu_drv_matrix_type_fields(npu_drv_dtype_t a_dtype,
                                      npu_drv_dtype_t b_dtype,
                                      npu_drv_dtype_t c_dtype,
                                      uint8_t requant_shift,
                                      uint8_t *reserved_bit)
{
    if (reserved_bit == (uint8_t *)0 ||
        (a_dtype != NPU_DRV_DTYPE_INT8 &&
         a_dtype != NPU_DRV_DTYPE_INT16) ||
        b_dtype != a_dtype ||
        !npu_drv_dtype_is_active(c_dtype) ||
        c_dtype == NPU_DRV_DTYPE_INT4 ||
        requant_shift > 31u ||
        (c_dtype == NPU_DRV_DTYPE_INT32 && requant_shift != 0u)) {
        return NPU_DRV_EINVAL;
    }
    *reserved_bit = 0u;
    return NPU_DRV_OK;
}

int npu_drv_matrix_gemm_payload_encode(
    uint16_t a_ref,
    npu_drv_dtype_t a_dtype,
    uint16_t b_ref,
    npu_drv_dtype_t b_dtype,
    uint16_t c_ref,
    npu_drv_dtype_t c_dtype,
    uint16_t bias_ref,
    uint8_t m,
    uint8_t n,
    uint8_t k,
    uint8_t requant_shift,
    npu_drv_payload80_t *payload)
{
    uint8_t reserved_bit;

    if (payload == (npu_drv_payload80_t *)0 ||
        a_ref >= (UINT16_C(1) << 14u) ||
        b_ref >= (UINT16_C(1) << 14u) ||
        c_ref >= (UINT16_C(1) << 14u) ||
        bias_ref >= (UINT16_C(1) << 12u) ||
        m == 0u || m > 64u ||
        n == 0u || n > 64u ||
        k == 0u || k > 64u ||
        npu_drv_matrix_type_fields(
            a_dtype, b_dtype, c_dtype, requant_shift, &reserved_bit) !=
            NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 66u, 14u, a_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 52u, 14u, b_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 38u, 14u, c_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 26u, 12u, bias_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 20u, 6u, m - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 14u, 6u, n - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 8u, 6u, k - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 7u, 1u, reserved_bit) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 5u, 2u, c_dtype) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 5u, requant_shift) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_matrix_bmm_payload_encode(
    uint16_t a_ref,
    npu_drv_dtype_t a_dtype,
    uint16_t b_ref,
    npu_drv_dtype_t b_dtype,
    uint16_t c_ref,
    npu_drv_dtype_t c_dtype,
    uint8_t batch_count,
    uint8_t m,
    uint8_t n,
    uint8_t k,
    uint8_t requant_shift,
    npu_drv_payload80_t *payload)
{
    uint8_t reserved_bit;

    if (payload == (npu_drv_payload80_t *)0 ||
        a_ref >= (UINT16_C(1) << 14u) ||
        b_ref >= (UINT16_C(1) << 14u) ||
        c_ref >= (UINT16_C(1) << 14u) ||
        batch_count == 0u || batch_count > 64u ||
        m == 0u || m > 64u ||
        n == 0u || n > 64u ||
        k == 0u || k > 64u ||
        npu_drv_matrix_type_fields(
            a_dtype, b_dtype, c_dtype, requant_shift, &reserved_bit) !=
            NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 66u, 14u, a_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 52u, 14u, b_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 38u, 14u, c_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 32u, 6u, batch_count - 1u) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 26u, 6u, m - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 20u, 6u, n - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 14u, 6u, k - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 13u, 1u, reserved_bit) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 11u, 2u, c_dtype) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 6u, 5u, requant_shift) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_matrix_direct_gemm_payload_encode(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    npu_drv_dtype_t dtype,
    uint8_t m,
    uint8_t n,
    uint16_t k,
    uint8_t accumulate_c,
    npu_drv_payload80_t *payload)
{
    return npu_drv_matrix_direct_gemm_payload_encode_ex(
        a_ref, b_ref, c_ref, dtype, m, n, k, accumulate_c,
        0u, 0u, payload);
}

int npu_drv_matrix_direct_gemm_payload_encode_ex(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    npu_drv_dtype_t dtype,
    uint8_t m,
    uint8_t n,
    uint16_t k,
    uint8_t accumulate_c,
    uint8_t compact_a,
    uint8_t compact_c,
    npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 ||
        a_ref >= (UINT16_C(1) << 14u) ||
        b_ref >= (UINT16_C(1) << 14u) ||
        c_ref >= (UINT16_C(1) << 14u) ||
        (dtype != NPU_DRV_DTYPE_INT4 &&
         dtype != NPU_DRV_DTYPE_INT8 &&
         dtype != NPU_DRV_DTYPE_INT16) ||
        m == 0u || m > 16u || n == 0u || n > 16u ||
        k == 0u ||
        (dtype == NPU_DRV_DTYPE_INT4 ? k > 511u : k > 16384u) ||
        accumulate_c > 1u || compact_a > 1u || compact_c > 1u ||
        (compact_c != 0u && m != 1u)) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 66u, 14u, a_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 52u, 14u, b_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 38u, 14u, c_ref) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 32u, 4u, m - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 26u, 4u, n - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 12u, 14u, k - 1u) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 1u, 1u, compact_a) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 2u, 1u, compact_c) !=
            NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 0u, 1u, accumulate_c) !=
            NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_matrix_direct_gemm_w4a8_payload_encode(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    uint8_t m,
    uint8_t n,
    uint16_t k,
    uint8_t accumulate_c,
    uint8_t compact_a,
    uint8_t compact_c,
    npu_drv_payload80_t *payload)
{
    int result;

    if (k == 0u || k > 4864u) {
        return NPU_DRV_EINVAL;
    }
    result = npu_drv_matrix_direct_gemm_payload_encode_ex(
        a_ref, b_ref, c_ref, NPU_DRV_DTYPE_INT8,
        m, n, k, accumulate_c, compact_a, compact_c, payload);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (npu_drv_payload_field_set(payload, 3u, 1u, 1u) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_matrix_direct_gemm_w4a8_block_partials_payload_encode(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    uint8_t n,
    uint16_t k,
    uint8_t compact_a,
    npu_drv_payload80_t *payload)
{
    int result = npu_drv_matrix_direct_gemm_w4a8_payload_encode(
        a_ref, b_ref, c_ref, 1u, n, k, 0u, compact_a, 1u, payload);

    if (result != NPU_DRV_OK) {
        return result;
    }
    if (npu_drv_payload_field_set(payload, 4u, 1u, 1u) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_matrix_direct_gemm_w6a8_block_partials_payload_encode(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    uint8_t n,
    uint16_t k,
    uint8_t compact_a,
    npu_drv_payload80_t *payload)
{
    int result;

    if (k == 0u || k > 2048u) {
        return NPU_DRV_EINVAL;
    }
    result = npu_drv_matrix_direct_gemm_payload_encode_ex(
        a_ref, b_ref, c_ref, NPU_DRV_DTYPE_INT8,
        1u, n, k, 0u, compact_a, 1u, payload);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (npu_drv_payload_field_set(payload, 5u, 1u, 1u) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_matrix_direct_requant_profile_set(
    npu_drv_payload80_t *payload,
    uint16_t requant_profile)
{
    if (payload == (npu_drv_payload80_t *)0 || requant_profile > 1023u) {
        return NPU_DRV_EINVAL;
    }
    payload->lo &= ~((UINT64_C(0x3f) << 6u) |
                     (UINT64_C(0x3) << 30u) |
                     (UINT64_C(0x3) << 36u));
    payload->lo |= ((uint64_t)requant_profile & UINT64_C(0x3f)) << 6u;
    payload->lo |= (((uint64_t)requant_profile >> 6u) & UINT64_C(0x3))
                   << 30u;
    payload->lo |= (((uint64_t)requant_profile >> 8u) & UINT64_C(0x3))
                   << 36u;
    return NPU_DRV_OK;
}

int npu_drv_cmd128_encode(const npu_drv_cmd_fields_t *fields,
                          npu_drv_cmd128_t *command)
{
    uint8_t wait0;
    uint8_t wait1;
    uint8_t signal;

    if (fields == (const npu_drv_cmd_fields_t *)0 ||
        command == (npu_drv_cmd128_t *)0 ||
        fields->command_id > NPU_DRV_MAX_COMMAND_ID ||
        (fields->opcode > NPU_DRV_OPCODE_CONTROL_EVENT_REARM_RANGE &&
         fields->opcode != NPU_DRV_OPCODE_MATRIX_MQR4_CONTINUE &&
         fields->opcode != NPU_DRV_OPCODE_MATRIX_MQR4_INLINE &&
         fields->opcode != NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8_INLINE) ||
        !npu_drv_dtype_is_active(fields->dtype) ||
        fields->timeout_class > 3u ||
        (fields->header_flags & (uint8_t)~NPU_DRV_HEADER_FLAGS_MASK) != 0u ||
        npu_drv_event_encode(fields->wait_event[0], &wait0) != NPU_DRV_OK ||
        npu_drv_event_encode(fields->wait_event[1], &wait1) != NPU_DRV_OK ||
        npu_drv_event_encode(fields->signal_event, &signal) != NPU_DRV_OK ||
        (signal != NPU_DRV_EVENT_NONE &&
         (signal == wait0 || signal == wait1))) {
        return NPU_DRV_EINVAL;
    }
    command->lo = fields->payload.lo;
    command->hi =
        (uint64_t)fields->payload.hi |
        ((uint64_t)fields->dtype << 16u) |
        ((uint64_t)fields->timeout_class << 18u) |
        ((uint64_t)fields->header_flags << 20u) |
        ((uint64_t)signal << 24u) |
        ((uint64_t)wait1 << 32u) |
        ((uint64_t)wait0 << 40u) |
        ((uint64_t)fields->command_id << 48u) |
        ((uint64_t)fields->opcode << 58u);
    return NPU_DRV_OK;
}

int npu_drv_cmd128_decode(const npu_drv_cmd128_t *command,
                          npu_drv_cmd_fields_t *fields)
{
    uint8_t wait0;
    uint8_t wait1;
    uint8_t signal;

    if (command == (const npu_drv_cmd128_t *)0 ||
        fields == (npu_drv_cmd_fields_t *)0) {
        return NPU_DRV_EINVAL;
    }
    memset(fields, 0, sizeof(*fields));
    fields->payload.lo = command->lo;
    fields->payload.hi = (uint16_t)(command->hi & UINT64_C(0xffff));
    fields->dtype =
        (npu_drv_dtype_t)((command->hi >> 16u) & UINT64_C(0x3));
    fields->timeout_class =
        (uint8_t)((command->hi >> 18u) & UINT64_C(0x3));
    fields->header_flags =
        (uint8_t)((command->hi >> 20u) & UINT64_C(0xf));
    signal = (uint8_t)((command->hi >> 24u) & UINT64_C(0xff));
    wait1 = (uint8_t)((command->hi >> 32u) & UINT64_C(0xff));
    wait0 = (uint8_t)((command->hi >> 40u) & UINT64_C(0xff));
    fields->command_id =
        (uint16_t)((command->hi >> 48u) & UINT64_C(0x3ff));
    fields->opcode =
        (npu_drv_opcode_t)(
            (command->hi >> 58u) & UINT64_C(0x3f));
    if ((fields->opcode > NPU_DRV_OPCODE_CONTROL_EVENT_REARM_RANGE &&
         fields->opcode != NPU_DRV_OPCODE_MATRIX_MQR4_CONTINUE &&
         fields->opcode != NPU_DRV_OPCODE_MATRIX_MQR4_INLINE &&
         fields->opcode != NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8_INLINE) ||
        !npu_drv_dtype_is_active(fields->dtype) ||
        npu_drv_event_decode(wait0, &fields->wait_event[0]) != NPU_DRV_OK ||
        npu_drv_event_decode(wait1, &fields->wait_event[1]) != NPU_DRV_OK ||
        npu_drv_event_decode(signal, &fields->signal_event) != NPU_DRV_OK ||
        (signal != NPU_DRV_EVENT_NONE &&
         (signal == wait0 || signal == wait1))) {
        memset(fields, 0, sizeof(*fields));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

static int npu_drv_inline_l1_range(uint64_t address, uint64_t bytes);
static int npu_drv_mqr4_l1_range(uint64_t address, uint64_t bytes);

int npu_drv_external_desc_payload_encode(
    uint64_t descriptor_gaddr, npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 ||
        descriptor_gaddr >=
            (UINT64_C(1) << NPU_DRV_EXTERNAL_DESC_ADDR_BITS) ||
        (descriptor_gaddr & 63u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    payload->lo = descriptor_gaddr;
    payload->hi = 0u;
    return NPU_DRV_OK;
}

int npu_drv_mqr4_command_payload_encode(
    uint64_t descriptor_gaddr, npu_drv_payload80_t *payload)
{
    return npu_drv_external_desc_payload_encode(descriptor_gaddr, payload);
}

int npu_drv_mqr4_continue_payload_encode(
    uint32_t weights_l1_addr,
    uint32_t profile_l1_addr,
    uint32_t wide_l1_addr,
    uint32_t output_l1_addr,
    npu_drv_payload80_t *payload)
{
    if (payload == (npu_drv_payload80_t *)0 ||
        weights_l1_addr == 0u || weights_l1_addr >= (1u << 20u) ||
        profile_l1_addr == 0u || profile_l1_addr >= (1u << 20u) ||
        wide_l1_addr == 0u || wide_l1_addr >= (1u << 20u) ||
        output_l1_addr == 0u || output_l1_addr >= (1u << 20u)) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(
            payload, 0u, 20u, weights_l1_addr) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 20u, 20u, profile_l1_addr) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 40u, 20u, wide_l1_addr) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            payload, 60u, 20u, output_l1_addr) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_dynamic_a8_inline_payload_encode(
    uint32_t source_l1_addr,
    uint32_t state_l1_addr,
    uint32_t destination_l1_addr,
    uint16_t length,
    npu_drv_dtype_t source_dtype,
    npu_drv_payload80_t *payload)
{
    uint32_t source_bytes;

    if (payload == (npu_drv_payload80_t *)0 ||
        length == 0u || length > 4864u ||
        (source_dtype != NPU_DRV_DTYPE_INT8 &&
         source_dtype != NPU_DRV_DTYPE_INT32) ||
        source_l1_addr == 0u || state_l1_addr == 0u ||
        destination_l1_addr == 0u || (state_l1_addr & 63u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    source_bytes = (uint32_t)length *
                   (source_dtype == NPU_DRV_DTYPE_INT8 ? 1u : 4u);
    if (!npu_drv_inline_l1_range(source_l1_addr, source_bytes) ||
        !npu_drv_inline_l1_range(state_l1_addr, NPU_DRV_MQR4_STATE_BYTES) ||
        !npu_drv_inline_l1_range(destination_l1_addr, length)) {
        return NPU_DRV_EINVAL;
    }
    memset(payload, 0, sizeof(*payload));
    if (npu_drv_payload_field_set(payload, 0u, 20u,
                                  source_l1_addr) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 20u, 20u,
                                  state_l1_addr) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 40u, 20u,
                                  destination_l1_addr) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 60u, 13u,
                                  length) != NPU_DRV_OK ||
        npu_drv_payload_field_set(payload, 73u, 2u,
                                  source_dtype) != NPU_DRV_OK) {
        memset(payload, 0, sizeof(*payload));
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

int npu_drv_dynamic_a8_descriptor_encode(
    const npu_drv_dynamic_a8_desc_fields_t *fields,
    npu_drv_dynamic_a8_descriptor_t *descriptor)
{
    uint32_t source_stride;
    uint32_t destination_stride;

    if (fields == (const npu_drv_dynamic_a8_desc_fields_t *)0 ||
        descriptor == (npu_drv_dynamic_a8_descriptor_t *)0 ||
        fields->length == 0u || fields->length > 4864u ||
        fields->source_addr == 0u || fields->state_addr == 0u ||
        fields->destination_addr == 0u ||
        (fields->source_dtype != NPU_DRV_DTYPE_INT32 &&
         fields->source_dtype != NPU_DRV_DTYPE_INT8) ||
        (fields->state_addr & 63u) != 0u ||
        !npu_drv_mqr4_l1_range(
            fields->source_addr,
            (uint64_t)fields->length *
                (fields->source_dtype == NPU_DRV_DTYPE_INT8 ? 1u : 4u)) ||
        !npu_drv_mqr4_l1_range(fields->state_addr,
                               NPU_DRV_MQR4_STATE_BYTES) ||
        !npu_drv_mqr4_l1_range(fields->destination_addr,
                               fields->length)) {
        return NPU_DRV_EINVAL;
    }
    memset(descriptor->bytes, 0, sizeof(descriptor->bytes));
    descriptor->bytes[0x00u] = 1u;
    descriptor->bytes[0x01u] = 4u;
    descriptor->bytes[0x02u] = 0u;
    descriptor->bytes[0x03u] = 1u;
    npu_drv_store_u64(&descriptor->bytes[0x08u], fields->source_addr);
    npu_drv_store_u64(&descriptor->bytes[0x10u], fields->state_addr);
    npu_drv_store_u64(&descriptor->bytes[0x20u], fields->destination_addr);
    npu_drv_store_u32(
        &descriptor->bytes[0x38u],
        UINT32_C(0x00011044) | (uint32_t)fields->source_dtype);
    npu_drv_store_u32(&descriptor->bytes[0x3cu], fields->user_tag);
    npu_drv_store_u32(&descriptor->bytes[0x40u], 1u);
    npu_drv_store_u32(&descriptor->bytes[0x44u], fields->length);
    npu_drv_store_u32(&descriptor->bytes[0x48u], fields->length);
    npu_drv_store_u32(&descriptor->bytes[0x4cu], 24u);
    source_stride = fields->source_dtype == NPU_DRV_DTYPE_INT8
                        ? ((fields->length + 7u) / 8u) * 8u
                        : ((fields->length + 1u) / 2u) * 8u;
    destination_stride = ((fields->length + 7u) / 8u) * 8u;
    npu_drv_store_u32(&descriptor->bytes[0x50u], source_stride);
    npu_drv_store_u32(&descriptor->bytes[0x54u], 64u);
    npu_drv_store_u32(&descriptor->bytes[0x5cu], destination_stride);
    return NPU_DRV_OK;
}

int npu_drv_rms_a8_descriptor_encode(
    const npu_drv_rms_a8_desc_fields_t *fields,
    npu_drv_rms_a8_descriptor_t *descriptor)
{
    uint32_t source_stride;
    uint32_t destination_stride;

    if (fields == (const npu_drv_rms_a8_desc_fields_t *)0 ||
        descriptor == (npu_drv_rms_a8_descriptor_t *)0 ||
        fields->length == 0u || fields->length > 4864u ||
        fields->source_addr == 0u || fields->gamma_addr == 0u ||
        fields->state_addr == 0u || fields->destination_addr == 0u ||
        fields->quant_params_addr == 0u ||
        (fields->state_addr & 63u) != 0u ||
        (fields->quant_params_addr & 63u) != 0u ||
        !npu_drv_mqr4_l1_range(fields->source_addr,
                               (uint64_t)fields->length * 2u) ||
        !npu_drv_mqr4_l1_range(fields->gamma_addr,
                               (uint64_t)fields->length * 2u) ||
        !npu_drv_mqr4_l1_range(fields->state_addr,
                               NPU_DRV_MQR4_STATE_BYTES) ||
        !npu_drv_mqr4_l1_range(fields->quant_params_addr,
                               NPU_DRV_QNORM_PARAMS_BYTES) ||
        !npu_drv_mqr4_l1_range(fields->destination_addr,
                               fields->length)) {
        return NPU_DRV_EINVAL;
    }
    memset(descriptor->bytes, 0, sizeof(descriptor->bytes));
    descriptor->bytes[0x00u] = 1u;
    descriptor->bytes[0x01u] = 4u;
    descriptor->bytes[0x02u] = 0u;
    descriptor->bytes[0x03u] = 1u;
    npu_drv_store_u64(&descriptor->bytes[0x08u], fields->source_addr);
    npu_drv_store_u64(&descriptor->bytes[0x10u], fields->gamma_addr);
    npu_drv_store_u64(&descriptor->bytes[0x18u], fields->state_addr);
    npu_drv_store_u64(&descriptor->bytes[0x20u], fields->destination_addr);
    npu_drv_store_u64(&descriptor->bytes[0x28u], fields->quant_params_addr);
    npu_drv_store_u32(&descriptor->bytes[0x38u], UINT32_C(0x0001105f));
    npu_drv_store_u32(&descriptor->bytes[0x3cu], fields->user_tag);
    npu_drv_store_u32(&descriptor->bytes[0x40u], 1u);
    npu_drv_store_u32(&descriptor->bytes[0x44u], fields->length);
    npu_drv_store_u32(&descriptor->bytes[0x48u], fields->length);
    npu_drv_store_u32(&descriptor->bytes[0x4cu], 25u);
    source_stride = ((fields->length + 3u) / 4u) * 8u;
    destination_stride = ((fields->length + 7u) / 8u) * 8u;
    npu_drv_store_u32(&descriptor->bytes[0x50u], source_stride);
    npu_drv_store_u32(&descriptor->bytes[0x54u], source_stride);
    npu_drv_store_u32(&descriptor->bytes[0x58u], 64u);
    npu_drv_store_u32(&descriptor->bytes[0x5cu], destination_stride);
    return NPU_DRV_OK;
}

int npu_drv_m4ts_state_init(uint32_t total_tiles,
                            uint32_t clipping_ratio_fp32_bits,
                            uint8_t state[NPU_DRV_MQR4_STATE_BYTES])
{
    uint32_t magnitude = clipping_ratio_fp32_bits & UINT32_C(0x7fffffff);

    if (state == (uint8_t *)0 || total_tiles == 0u ||
        (clipping_ratio_fp32_bits & UINT32_C(0x80000000)) != 0u ||
        magnitude == 0u || magnitude > UINT32_C(0x3f800000) ||
        magnitude >= UINT32_C(0x7f800000)) {
        return NPU_DRV_EINVAL;
    }
    memset(state, 0, NPU_DRV_MQR4_STATE_BYTES);
    npu_drv_store_u32(&state[0x00u], NPU_DRV_M4TS_MAGIC);
    npu_drv_store_u32(&state[0x04u], NPU_DRV_M4TS_VERSION);
    npu_drv_store_u32(&state[0x08u], 0u);
    npu_drv_store_u32(&state[0x0cu], total_tiles);
    npu_drv_store_u32(&state[0x14u], clipping_ratio_fp32_bits);
    return NPU_DRV_OK;
}

int npu_drv_m4ts_fixed_source_state_init(
    uint32_t total_tiles,
    uint32_t source_scale_fp32_bits,
    uint32_t clipping_ratio_fp32_bits,
    uint8_t state[NPU_DRV_MQR4_STATE_BYTES])
{
    uint32_t magnitude = source_scale_fp32_bits & UINT32_C(0x7fffffff);
    int status;

    if ((source_scale_fp32_bits & UINT32_C(0x80000000)) != 0u ||
        magnitude == 0u || magnitude >= UINT32_C(0x7f800000)) {
        return NPU_DRV_EINVAL;
    }
    status = npu_drv_m4ts_state_init(
        total_tiles, clipping_ratio_fp32_bits, state);
    if (status != NPU_DRV_OK) return status;
    npu_drv_store_u32(&state[0x10u], source_scale_fp32_bits);
    return NPU_DRV_OK;
}

static int npu_drv_mqr4_l1_range(uint64_t address, uint64_t bytes)
{
    return bytes != 0u && address < (UINT64_C(1) << 21u) &&
           bytes <= (UINT64_C(1) << 21u) - address;
}

static int npu_drv_inline_l1_range(uint64_t address, uint64_t bytes)
{
    return bytes != 0u && address < (UINT64_C(1) << 20u) &&
           bytes <= (UINT64_C(1) << 20u) - address;
}

static uint64_t npu_drv_mqr4_align8(uint64_t bytes)
{
    return (bytes + UINT64_C(7)) & ~UINT64_C(7);
}

int npu_drv_mqr4_descriptor_encode(
    const npu_drv_mqr4_desc_fields_t *fields,
    npu_drv_mqr4_descriptor_t *descriptor)
{
    uint32_t index;
    uint32_t numeric = 2u | (3u << 6u) | (1u << 12u);
    uint8_t version;

    if (fields == (const npu_drv_mqr4_desc_fields_t *)0 ||
        descriptor == (npu_drv_mqr4_descriptor_t *)0 ||
        fields->n == 0u || fields->k == 0u ||
        (fields->extra_ddr_mask & ~0x07u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    version = fields->descriptor_version == 0u
        ? 1u : fields->descriptor_version;
    if (version == 1u) {
        if (fields->tile_column_base != 0u ||
            fields->tile_columns != fields->n ||
            fields->phase != NPU_DRV_MQR4_PHASE_FULL ||
            (fields->operand_ddr_mask & 0x11u) != 0u) {
            return NPU_DRV_EINVAL;
        }
    } else if (version == NPU_DRV_MQR4_DESC_VERSION_TILED ||
               version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE ||
               version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH) {
        uint32_t groups;
        uint32_t rows = version ==
                NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH
            ? fields->rows : 1u;
        uint64_t profile_min;
        uint64_t wide_bytes_per_column =
            version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE
                ? NPU_DRV_MQR4_COMPACT_WIDE_BYTES : 16u;

        if (fields->k < 256u || fields->k > 4864u ||
            (fields->k % 128u) != 0u || fields->n > (1u << 20u)) {
            return NPU_DRV_EINVAL;
        }
        groups = fields->k / 128u;
        /* Header validation in Matrix selects the exact 4-byte compact or
         * 8-byte legacy profile bound.  The descriptor gate accepts the
         * smaller lossless profile so software can stage either version. */
        profile_min = 64u + (uint64_t)groups * fields->tile_columns * 4u;
        if (fields->operand_ddr_mask != 0u || fields->extra_ddr_mask != 0u ||
            fields->first_tile > 1u || fields->last_tile > 1u ||
            fields->phase == NPU_DRV_MQR4_PHASE_PREP ||
            fields->phase > NPU_DRV_MQR4_PHASE_FINAL ||
            fields->tile_columns == 0u || fields->tile_columns > 16u ||
            (fields->tile_column_base & 15u) != 0u ||
            fields->tile_column_base >= fields->n ||
            fields->tile_columns > fields->n - fields->tile_column_base ||
            fields->total_tiles != (fields->n + 15u) / 16u ||
            fields->state_bytes < NPU_DRV_MQR4_STATE_BYTES ||
            fields->summary_stride != NPU_DRV_MQR4_SUMMARY_BYTES ||
            fields->summary_bytes <
                fields->total_tiles * NPU_DRV_MQR4_SUMMARY_BYTES ||
            fields->bias_addr != 0u || fields->bias_bytes != 0u ||
            !npu_drv_mqr4_l1_range(fields->source_addr,
                                   fields->source_bytes) ||
            !npu_drv_mqr4_l1_range(fields->weights_addr,
                                   fields->weights_bytes) ||
            !npu_drv_mqr4_l1_range(fields->profile_addr,
                                   fields->profile_bytes) ||
            !npu_drv_mqr4_l1_range(fields->output_addr,
                                   fields->output_bytes) ||
            !npu_drv_mqr4_l1_range(fields->activation_codes_addr,
                                   fields->activation_codes_bytes) ||
            !npu_drv_mqr4_l1_range(fields->wide_accumulators_addr,
                                   fields->wide_accumulators_bytes) ||
            !npu_drv_mqr4_l1_range(fields->common_shifts_addr,
                                   fields->common_shifts_bytes) ||
            (fields->bias_bytes != 0u &&
             !npu_drv_mqr4_l1_range(fields->bias_addr,
                                    fields->bias_bytes)) ||
            !npu_drv_mqr4_l1_range(fields->output_scale_addr,
                                   fields->output_scale_bytes) ||
            !npu_drv_mqr4_l1_range(fields->state_addr,
                                   fields->state_bytes) ||
            !npu_drv_mqr4_l1_range(fields->summary_addr,
                                   fields->summary_bytes)) {
            return NPU_DRV_EINVAL;
        }
        if (version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH &&
            (rows < 2u || rows > 4u ||
             fields->source_bytes < npu_drv_mqr4_align8(
                 (uint64_t)fields->k * 4u) * rows ||
             fields->activation_codes_bytes < npu_drv_mqr4_align8(
                 fields->k) * rows ||
             fields->common_shifts_bytes < npu_drv_mqr4_align8(
                 fields->n) * rows ||
             fields->wide_accumulators_bytes <
                 (uint64_t)fields->n * NPU_DRV_MQR4_COMPACT_WIDE_BYTES * rows ||
             fields->state_bytes < NPU_DRV_MQR4_STATE_BYTES * rows ||
             fields->summary_bytes < fields->total_tiles *
                 NPU_DRV_MQR4_SUMMARY_BYTES * rows ||
             fields->output_scale_bytes < sizeof(float) * rows ||
             (fields->phase == NPU_DRV_MQR4_PHASE_FINAL &&
              fields->output_bytes < npu_drv_mqr4_align8(
                  (uint64_t)fields->n * 2u) * rows))) {
            return NPU_DRV_EINVAL;
        }
        if (fields->phase == NPU_DRV_MQR4_PHASE_ACCUM &&
            (fields->weights_bytes < (uint64_t)groups * 1024u ||
             fields->profile_bytes < profile_min ||
             fields->activation_codes_bytes < fields->k ||
             fields->wide_accumulators_bytes <
                 (uint64_t)fields->tile_columns * wide_bytes_per_column ||
             fields->common_shifts_bytes < fields->tile_columns)) {
            return NPU_DRV_EINVAL;
        }
        if (fields->phase == NPU_DRV_MQR4_PHASE_REDUCE &&
            fields->output_scale_bytes < 4u) {
            return NPU_DRV_EINVAL;
        }
        if (fields->phase == NPU_DRV_MQR4_PHASE_FINAL &&
             (fields->output_bytes < (uint64_t)fields->tile_columns * 2u ||
             fields->wide_accumulators_bytes <
                 (uint64_t)fields->tile_columns * wide_bytes_per_column ||
             fields->common_shifts_bytes < fields->tile_columns)) {
            return NPU_DRV_EINVAL;
        }
    } else {
        return NPU_DRV_EINVAL;
    }
    for (index = 0u; index < NPU_DRV_MQR4_DESC_BYTES; ++index) {
        descriptor->bytes[index] = 0u;
    }
    descriptor->bytes[0x00u] = version;
    descriptor->bytes[0x01u] = 2u;
    descriptor->bytes[0x02u] = 0u;
    descriptor->bytes[0x03u] = 1u;
    npu_drv_store_u32(&descriptor->bytes[0x04u],
                      fields->operand_ddr_mask & 0x3fu);
    npu_drv_store_u64(&descriptor->bytes[0x08u], fields->source_addr);
    npu_drv_store_u64(&descriptor->bytes[0x10u], fields->weights_addr);
    npu_drv_store_u64(&descriptor->bytes[0x18u], fields->profile_addr);
    npu_drv_store_u64(&descriptor->bytes[0x20u], fields->output_addr);
    npu_drv_store_u64(&descriptor->bytes[0x28u],
                      fields->activation_codes_addr);
    npu_drv_store_u64(&descriptor->bytes[0x30u],
                      fields->wide_accumulators_addr);
    npu_drv_store_u32(&descriptor->bytes[0x38u], numeric);
    npu_drv_store_u32(&descriptor->bytes[0x3cu], fields->user_tag);
    npu_drv_store_u32(&descriptor->bytes[0x40u],
        version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH
            ? fields->rows : 1u);
    npu_drv_store_u32(&descriptor->bytes[0x44u], fields->n);
    npu_drv_store_u32(&descriptor->bytes[0x48u], fields->k);
    npu_drv_store_u32(&descriptor->bytes[0x50u],
                      fields->tile_column_base);
    npu_drv_store_u32(&descriptor->bytes[0x54u], fields->tile_columns);
    npu_drv_store_u32(&descriptor->bytes[0x58u], fields->phase);
    if (version == NPU_DRV_MQR4_DESC_VERSION_TILED ||
        version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE ||
        version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH) {
        npu_drv_store_u32(&descriptor->bytes[0x5cu],
                          (uint32_t)fields->first_tile |
                          ((uint32_t)fields->last_tile << 1u));
    }
    npu_drv_store_u64(&descriptor->bytes[0x60u], fields->source_bytes);
    npu_drv_store_u64(&descriptor->bytes[0x68u], fields->weights_bytes);
    npu_drv_store_u64(&descriptor->bytes[0x70u], fields->profile_bytes);
    npu_drv_store_u64(&descriptor->bytes[0x78u], fields->output_bytes);
    npu_drv_store_u64(&descriptor->bytes[0x80u],
                      fields->activation_codes_bytes);
    npu_drv_store_u64(&descriptor->bytes[0x88u],
                      fields->wide_accumulators_bytes);
    npu_drv_store_u64(&descriptor->bytes[0x90u],
                      fields->common_shifts_addr);
    npu_drv_store_u64(&descriptor->bytes[0x98u], fields->bias_addr);
    npu_drv_store_u64(&descriptor->bytes[0xa0u],
                      fields->output_scale_addr);
    npu_drv_store_u32(&descriptor->bytes[0xa8u],
                      fields->common_shifts_bytes);
    npu_drv_store_u32(&descriptor->bytes[0xacu], fields->bias_bytes);
    npu_drv_store_u32(&descriptor->bytes[0xb0u],
                      fields->output_scale_bytes);
    npu_drv_store_u32(&descriptor->bytes[0xb4u],
                      fields->extra_ddr_mask);
    if (version == NPU_DRV_MQR4_DESC_VERSION_TILED ||
        version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE ||
        version == NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH) {
        npu_drv_store_u64(&descriptor->bytes[0xb8u], fields->state_addr);
        npu_drv_store_u32(&descriptor->bytes[0xc0u], fields->state_bytes);
        npu_drv_store_u32(&descriptor->bytes[0xc4u], fields->total_tiles);
        npu_drv_store_u64(&descriptor->bytes[0xc8u], fields->summary_addr);
        npu_drv_store_u32(&descriptor->bytes[0xd0u], fields->summary_bytes);
        npu_drv_store_u32(&descriptor->bytes[0xd4u],
                          fields->summary_stride);
    }
    return NPU_DRV_OK;
}

static void npu_drv_submit_result_decode(
    uint64_t response,
    npu_drv_submit_result_t *result)
{
    result->raw = response;
    result->command_id =
        (uint16_t)(response & (uint64_t)NPU_DRV_MAX_COMMAND_ID);
    result->status = (uint8_t)((response >> 12u) & 0xffu);
    result->fifo_free = (uint8_t)((response >> 20u) & 0xffu);
}

int npu_drv_submit_batch(
    npu_driver_t *driver,
    const npu_drv_cmd128_t *commands,
    size_t command_count,
    npu_drv_submit_result_t *results,
    npu_drv_submit_batch_result_t *batch_result)
{
    uint64_t beats[NPU_DRV_CMD_FIFO_MAX_BURST_BEATS];
    uint16_t expected_command_ids[
        NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_cmd_fields_t fields;
    size_t index;
    int saw_device_error = 0;
    int saw_protocol_error = 0;

    if (driver == (npu_driver_t *)0 ||
        commands == (const npu_drv_cmd128_t *)0 ||
        results == (npu_drv_submit_result_t *)0 ||
        batch_result == (npu_drv_submit_batch_result_t *)0 ||
        command_count == 0u) {
        return NPU_DRV_EINVAL;
    }
    if (command_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {
        return NPU_DRV_ERANGE;
    }
    memset(results, 0, command_count * sizeof(*results));
    memset(batch_result, 0, sizeof(*batch_result));
    batch_result->first_failed_index = NPU_DRV_NO_FAILED_COMMAND;
    if (driver->ops.submit_fixed_burst == (void *)0 ||
        driver->ops.submit_response == (void *)0) {
        return NPU_DRV_ENOTSUP;
    }
    for (index = 0u; index < command_count; index++) {
        if (npu_drv_cmd128_decode(&commands[index], &fields) != NPU_DRV_OK) {
            return NPU_DRV_EINVAL;
        }
        expected_command_ids[index] = fields.command_id;
        beats[index * NPU_DRV_CMD128_BEATS] = commands[index].lo;
        beats[index * NPU_DRV_CMD128_BEATS + 1u] = commands[index].hi;
    }
    if (driver->ops.write_barrier != (void *)0) {
        driver->ops.write_barrier(driver->ops.context);
    }
    if (driver->ops.submit_fixed_burst(
            driver->ops.context,
            NPU_DRV_CMD_FIFO_DATA,
            beats,
            command_count * NPU_DRV_CMD128_BEATS) != 0) {
        batch_result->first_failed_index = 0u;
        return NPU_DRV_EIO;
    }
    batch_result->burst_completed = 1u;
    for (index = 0u; index < command_count; index++) {
        uint64_t response;

        if (driver->ops.submit_response(
                driver->ops.context, &response) != 0) {
            if (batch_result->first_failed_index ==
                NPU_DRV_NO_FAILED_COMMAND) {
                batch_result->first_failed_index = index;
            }
            return NPU_DRV_EIO;
        }
        npu_drv_submit_result_decode(response, &results[index]);
        batch_result->responses_received++;
        if (results[index].command_id != expected_command_ids[index]) {
            saw_protocol_error = 1;
            if (batch_result->first_failed_index ==
                NPU_DRV_NO_FAILED_COMMAND) {
                batch_result->first_failed_index = index;
            }
        } else if (results[index].status != 0u) {
            saw_device_error = 1;
            if (batch_result->first_failed_index ==
                NPU_DRV_NO_FAILED_COMMAND) {
                batch_result->first_failed_index = index;
            }
        }
    }
    if (saw_protocol_error != 0) {
        return NPU_DRV_EIO;
    }
    return saw_device_error == 0 ? NPU_DRV_OK : NPU_DRV_EDEVICE;
}

int npu_drv_submit(npu_driver_t *driver,
                   const npu_drv_cmd128_t *command,
                   npu_drv_submit_result_t *result)
{
    npu_drv_submit_batch_result_t batch_result;

    return npu_drv_submit_batch(
        driver, command, 1u, result, &batch_result);
}
