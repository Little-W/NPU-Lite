#include "npu_packed_int4.h"

#include "npu_driver.h"

#include <stdint.h>

size_t npu_packed_int4_row_bytes(size_t logical_elements)
{
    return logical_elements / 2u + logical_elements % 2u;
}

int npu_packed_int4_pack_row(uint8_t *destination,
                             size_t destination_bytes,
                             const int8_t *source,
                             size_t logical_elements)
{
    size_t index;
    size_t required = npu_packed_int4_row_bytes(logical_elements);

    if ((required != 0u && (destination == (uint8_t *)0 ||
                           source == (const int8_t *)0)) ||
        destination_bytes < required) {
        return NPU_DRV_EINVAL;
    }
    for (index = 0u; index < logical_elements; index++) {
        if (source[index] < -8 || source[index] > 7) {
            return NPU_DRV_ERANGE;
        }
    }
    for (index = 0u; index < logical_elements; index++) {
        uint8_t nibble;

        nibble = (uint8_t)source[index] & 0x0fu;
        if ((index & 1u) == 0u) {
            destination[index / 2u] = nibble;
        } else {
            destination[index / 2u] |= (uint8_t)(nibble << 4u);
        }
    }
    return NPU_DRV_OK;
}

int npu_packed_int4_unpack_row(int8_t *destination,
                               size_t destination_elements,
                               const uint8_t *source,
                               size_t source_bytes,
                               size_t logical_elements)
{
    size_t index;
    size_t required = npu_packed_int4_row_bytes(logical_elements);

    if ((required != 0u && (destination == (int8_t *)0 ||
                           source == (const uint8_t *)0)) ||
        destination_elements < logical_elements || source_bytes < required) {
        return NPU_DRV_EINVAL;
    }
    for (index = 0u; index < logical_elements; index++) {
        uint8_t nibble = (uint8_t)(
            (source[index / 2u] >> (4u * (index & 1u))) & 0x0fu);

        destination[index] = (nibble & 0x08u) != 0u
                                 ? (int8_t)(nibble | 0xf0u)
                                 : (int8_t)nibble;
    }
    return NPU_DRV_OK;
}
