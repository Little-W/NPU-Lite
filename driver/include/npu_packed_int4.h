#ifndef NPU_PACKED_INT4_H
#define NPU_PACKED_INT4_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t npu_packed_int4_row_bytes(size_t logical_elements);

int npu_packed_int4_pack_row(uint8_t *destination,
                             size_t destination_bytes,
                             const int8_t *source,
                             size_t logical_elements);

int npu_packed_int4_unpack_row(int8_t *destination,
                               size_t destination_elements,
                               const uint8_t *source,
                               size_t source_bytes,
                               size_t logical_elements);

#ifdef __cplusplus
}
#endif

#endif
