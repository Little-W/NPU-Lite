#ifndef NPU_DIRECT_PANEL_H
#define NPU_DIRECT_PANEL_H

#include "npu_driver.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Storage helpers for MATRIX_DIRECT_GEMM.  The Direct Array reads A and B
 * through its 24-lane L1 panel port, so these buffers are different from
 * ordinary row-major matrices.  The helpers are intended for host-side AOT
 * code: pack an activation before its NPU task and unpack the INT32 result
 * after that task completes.
 */
typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    npu_drv_dtype_t dtype;
    uint8_t b_int4;
} npu_direct_panel_shape_t;

/* Validate a full packed-panel shape; one instruction may cover a K slice. */
int npu_direct_panel_validate(const npu_direct_panel_shape_t *shape);

/* Return exact packed storage sizes, or zero for an invalid shape. */
size_t npu_direct_panel_a_bytes(const npu_direct_panel_shape_t *shape);
size_t npu_direct_panel_compact_a_bytes(
    const npu_direct_panel_shape_t *shape);
size_t npu_direct_panel_b_bytes(const npu_direct_panel_shape_t *shape);
size_t npu_direct_panel_c_bytes(const npu_direct_panel_shape_t *shape);

/*
 * Pack one row-major A[M,K] or B[K,N] matrix.  Source row strides are bytes
 * and may include trailing storage. INT4 rows pack two signed nibbles per byte
 * and zero-pad an odd final element. INT8 source elements are signed bytes;
 * INT16 source elements use native little-endian int16_t storage.
 */
int npu_direct_panel_pack_a(
    void *packed,
    size_t packed_bytes,
    const void *source,
    size_t source_bytes,
    size_t source_row_stride_bytes,
    const npu_direct_panel_shape_t *shape);

int npu_direct_panel_pack_compact_a(
    void *packed,
    size_t packed_bytes,
    const void *source,
    size_t source_bytes,
    size_t source_row_stride_bytes,
    const npu_direct_panel_shape_t *shape);

int npu_direct_panel_pack_b(
    void *packed,
    size_t packed_bytes,
    const void *source,
    size_t source_bytes,
    size_t source_row_stride_bytes,
    const npu_direct_panel_shape_t *shape);

/* Convert packed Direct-Array C tiles into a row-major C[M,N] matrix. */
int npu_direct_panel_unpack_c(
    void *destination,
    size_t destination_bytes,
    size_t destination_row_stride_bytes,
    const void *packed,
    size_t packed_bytes,
    npu_drv_dtype_t output_dtype,
    const npu_direct_panel_shape_t *shape);

/* Backward-compatible INT32 unpacking entry point. */
int npu_direct_panel_unpack_c_int32(
    void *destination,
    size_t destination_bytes,
    size_t destination_row_stride_bytes,
    const void *packed,
    size_t packed_bytes,
    const npu_direct_panel_shape_t *shape);

#ifdef __cplusplus
}
#endif

#endif /* NPU_DIRECT_PANEL_H */
