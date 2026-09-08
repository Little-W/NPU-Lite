#include "npu_direct_panel.h"

#include <limits.h>
#include <string.h>

enum {
    NPU_DIRECT_PANEL_TILE = 16u,
    NPU_DIRECT_PANEL_A_INT4_GROUP_BYTES = 128u,
    NPU_DIRECT_PANEL_B_INT4_GROUP_BYTES = 128u,
    NPU_DIRECT_PANEL_A_INT8_GROUP_BYTES = 128u,
    NPU_DIRECT_PANEL_B_INT8_GROUP_BYTES = 64u,
    NPU_DIRECT_PANEL_A_INT16_GROUP_BYTES = 128u,
    NPU_DIRECT_PANEL_B_INT16_GROUP_BYTES = 32u,
    NPU_DIRECT_PANEL_C_TILE_BYTES = 1024u
};

static size_t npu_direct_panel_tile_count(uint32_t length)
{
    return ((size_t)length + NPU_DIRECT_PANEL_TILE - 1u) /
        NPU_DIRECT_PANEL_TILE;
}

static int npu_direct_panel_element_bytes(npu_drv_dtype_t dtype,
                                          size_t *element_bytes)
{
    if (element_bytes == (size_t *)0) {
        return NPU_DRV_EINVAL;
    }
    if (dtype == NPU_DRV_DTYPE_INT8) {
        *element_bytes = 1u;
        return NPU_DRV_OK;
    }
    if (dtype == NPU_DRV_DTYPE_INT16) {
        *element_bytes = 2u;
        return NPU_DRV_OK;
    }
    if (dtype == NPU_DRV_DTYPE_INT32) {
        *element_bytes = 4u;
        return NPU_DRV_OK;
    }
    return NPU_DRV_ENOTSUP;
}

static int npu_direct_panel_group_count(const npu_direct_panel_shape_t *shape,
                                        size_t *groups)
{
    if (shape == (const npu_direct_panel_shape_t *)0 ||
        groups == (size_t *)0) {
        return NPU_DRV_EINVAL;
    }
    if (shape->dtype == NPU_DRV_DTYPE_INT4) {
        *groups = ((size_t)shape->k + 15u) / 16u;
        return NPU_DRV_OK;
    }
    if (shape->b_int4 != 0u) {
        if (shape->dtype != NPU_DRV_DTYPE_INT8) {
            return NPU_DRV_EINVAL;
        }
        *groups = ((size_t)shape->k + 7u) / 8u;
        return NPU_DRV_OK;
    }
    if (shape->dtype == NPU_DRV_DTYPE_INT8) {
        *groups = ((size_t)shape->k + 3u) / 4u;
        return NPU_DRV_OK;
    }
    if (shape->dtype == NPU_DRV_DTYPE_INT16) {
        *groups = (size_t)shape->k;
        return NPU_DRV_OK;
    }
    return NPU_DRV_ENOTSUP;
}

static int npu_direct_panel_b_tile_bytes(
    const npu_direct_panel_shape_t *shape,
    size_t *tile_bytes)
{
    size_t groups;
    size_t group_bytes;

    if (tile_bytes == (size_t *)0 ||
        npu_direct_panel_group_count(shape, &groups) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    if (shape->b_int4 != 0u)
        group_bytes = NPU_DIRECT_PANEL_B_INT8_GROUP_BYTES;
    else if (shape->dtype == NPU_DRV_DTYPE_INT4)
        group_bytes = NPU_DIRECT_PANEL_B_INT4_GROUP_BYTES;
    else if (shape->dtype == NPU_DRV_DTYPE_INT8)
        group_bytes = NPU_DIRECT_PANEL_B_INT8_GROUP_BYTES;
    else
        group_bytes = NPU_DIRECT_PANEL_B_INT16_GROUP_BYTES;
    if (groups > (SIZE_MAX - 63u) / group_bytes) {
        return NPU_DRV_ERANGE;
    }
    *tile_bytes = (groups * group_bytes + 63u) & ~(size_t)63u;
    return NPU_DRV_OK;
}

static int npu_direct_panel_size_product(size_t left,
                                         size_t right,
                                         size_t *result)
{
    if (result == (size_t *)0 ||
        (right != 0u && left > SIZE_MAX / right)) {
        return NPU_DRV_ERANGE;
    }
    *result = left * right;
    return NPU_DRV_OK;
}

static int npu_direct_panel_matrix_bytes(uint32_t rows,
                                         uint32_t columns,
                                         npu_drv_dtype_t dtype,
                                         size_t row_stride,
                                         size_t total_bytes)
{
    size_t required_row;
    size_t minimum_bytes;

    if (dtype == NPU_DRV_DTYPE_INT4) {
        required_row = ((size_t)columns + 1u) / 2u;
    } else if (npu_direct_panel_size_product(
            (size_t)columns,
            dtype == NPU_DRV_DTYPE_INT8 ? 1u :
                (dtype == NPU_DRV_DTYPE_INT16 ? 2u : 4u),
            &required_row) != NPU_DRV_OK) {
        return NPU_DRV_ERANGE;
    }
    if (
        row_stride < required_row ||
        npu_direct_panel_size_product(
            (size_t)(rows - 1u), row_stride, &minimum_bytes) != NPU_DRV_OK ||
        minimum_bytes > SIZE_MAX - required_row ||
        total_bytes < minimum_bytes + required_row) {
        return NPU_DRV_ERANGE;
    }
    return NPU_DRV_OK;
}

int npu_direct_panel_validate(const npu_direct_panel_shape_t *shape)
{
    if (shape == (const npu_direct_panel_shape_t *)0) {
        return NPU_DRV_EINVAL;
    }
    if ((shape->dtype != NPU_DRV_DTYPE_INT4 &&
         shape->dtype != NPU_DRV_DTYPE_INT8 &&
         shape->dtype != NPU_DRV_DTYPE_INT16) ||
        shape->b_int4 > 1u ||
        (shape->b_int4 != 0u && shape->dtype != NPU_DRV_DTYPE_INT8) ||
        shape->m < 1u ||
        shape->m > 64u ||
        shape->n < 1u ||
        shape->n > 4096u ||
        shape->k == 0u) {
        return NPU_DRV_ERANGE;
    }
    return NPU_DRV_OK;
}

static size_t npu_direct_panel_bytes(const npu_direct_panel_shape_t *shape,
                                     int matrix_kind)
{
    size_t groups;
    size_t tile_count;
    size_t group_bytes;
    size_t result;

    if (npu_direct_panel_validate(shape) != NPU_DRV_OK ||
        npu_direct_panel_group_count(shape, &groups) != NPU_DRV_OK) {
        return 0u;
    }
    if (matrix_kind == 0) {
        tile_count = npu_direct_panel_tile_count(shape->m);
        if (shape->b_int4 != 0u)
            group_bytes = NPU_DIRECT_PANEL_A_INT8_GROUP_BYTES;
        else if (shape->dtype == NPU_DRV_DTYPE_INT4)
            group_bytes = NPU_DIRECT_PANEL_A_INT4_GROUP_BYTES;
        else if (shape->dtype == NPU_DRV_DTYPE_INT8)
            group_bytes = NPU_DIRECT_PANEL_A_INT8_GROUP_BYTES;
        else
            group_bytes = NPU_DIRECT_PANEL_A_INT16_GROUP_BYTES;
    } else if (matrix_kind == 1) {
        size_t tile_bytes;

        tile_count = npu_direct_panel_tile_count(shape->n);
        if (shape->dtype == NPU_DRV_DTYPE_INT4)
            group_bytes = NPU_DIRECT_PANEL_B_INT4_GROUP_BYTES;
        else if (shape->dtype == NPU_DRV_DTYPE_INT8)
            group_bytes = NPU_DIRECT_PANEL_B_INT8_GROUP_BYTES;
        else
            group_bytes = NPU_DIRECT_PANEL_B_INT16_GROUP_BYTES;
        if (npu_direct_panel_b_tile_bytes(shape, &tile_bytes) !=
                NPU_DRV_OK ||
            npu_direct_panel_size_product(
                tile_count - 1u, tile_bytes, &result) != NPU_DRV_OK ||
            groups > (SIZE_MAX - result) / group_bytes) {
            return 0u;
        }
        return result + groups * group_bytes;
    } else {
        if (npu_direct_panel_size_product(
                npu_direct_panel_tile_count(shape->m),
                npu_direct_panel_tile_count(shape->n),
                &tile_count) != NPU_DRV_OK ||
            npu_direct_panel_size_product(
                tile_count, NPU_DIRECT_PANEL_C_TILE_BYTES, &result) !=
                NPU_DRV_OK) {
            return 0u;
        }
        return result;
    }
    if (npu_direct_panel_size_product(tile_count, groups, &result) !=
            NPU_DRV_OK ||
        npu_direct_panel_size_product(result, group_bytes, &result) !=
            NPU_DRV_OK) {
        return 0u;
    }
    return result;
}

size_t npu_direct_panel_a_bytes(const npu_direct_panel_shape_t *shape)
{
    return npu_direct_panel_bytes(shape, 0);
}

size_t npu_direct_panel_compact_a_bytes(
    const npu_direct_panel_shape_t *shape)
{
    size_t groups;
    size_t cursor = 0u;
    uint32_t tile_row;
    size_t root_bytes;

    if (npu_direct_panel_validate(shape) != NPU_DRV_OK ||
        npu_direct_panel_group_count(shape, &groups) != NPU_DRV_OK) {
        return 0u;
    }
    root_bytes = (shape->b_int4 != 0u ||
                  shape->dtype == NPU_DRV_DTYPE_INT4) ? 8u :
        (shape->dtype == NPU_DRV_DTYPE_INT8 ? 4u : 2u);
    for (tile_row = 0u;
         tile_row < npu_direct_panel_tile_count(shape->m);
         tile_row++) {
        size_t tile_rows = (size_t)shape->m -
            (size_t)tile_row * NPU_DIRECT_PANEL_TILE;
        size_t group_bytes;
        size_t tile_bytes;
        if (tile_rows > NPU_DIRECT_PANEL_TILE)
            tile_rows = NPU_DIRECT_PANEL_TILE;
        cursor = (cursor + 63u) & ~(size_t)63u;
        group_bytes = (tile_rows * root_bytes + 7u) & ~(size_t)7u;
        if (npu_direct_panel_size_product(
                groups, group_bytes, &tile_bytes) != NPU_DRV_OK ||
            cursor > SIZE_MAX - tile_bytes) {
            return 0u;
        }
        cursor += tile_bytes;
    }
    return cursor;
}

size_t npu_direct_panel_b_bytes(const npu_direct_panel_shape_t *shape)
{
    return npu_direct_panel_bytes(shape, 1);
}

size_t npu_direct_panel_c_bytes(const npu_direct_panel_shape_t *shape)
{
    return npu_direct_panel_bytes(shape, 2);
}

int npu_direct_panel_pack_a(void *packed,
                            size_t packed_bytes,
                            const void *source,
                            size_t source_bytes,
                            size_t source_row_stride_bytes,
                            const npu_direct_panel_shape_t *shape)
{
    size_t packed_required;
    size_t element_bytes;
    size_t groups;
    uint8_t *destination;
    const uint8_t *input;
    uint32_t tile_row;
    uint32_t row;
    uint32_t group;

    if (packed == (void *)0 || source == (const void *)0 ||
        npu_direct_panel_validate(shape) != NPU_DRV_OK ||
        npu_direct_panel_group_count(shape, &groups) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    element_bytes = 0u;
    if (shape->dtype != NPU_DRV_DTYPE_INT4 &&
        npu_direct_panel_element_bytes(shape->dtype, &element_bytes) !=
            NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    packed_required = npu_direct_panel_a_bytes(shape);
    if (packed_required == 0u || packed_bytes < packed_required ||
        npu_direct_panel_matrix_bytes(
            shape->m, shape->k, shape->dtype, source_row_stride_bytes,
            source_bytes) != NPU_DRV_OK) {
        return NPU_DRV_ERANGE;
    }
    destination = (uint8_t *)packed;
    input = (const uint8_t *)source;
    memset(destination, 0, packed_required);
    for (tile_row = 0u;
         tile_row < npu_direct_panel_tile_count(shape->m);
         tile_row++) {
        size_t tile_base = (size_t)tile_row * groups *
            NPU_DIRECT_PANEL_A_INT8_GROUP_BYTES;
        for (group = 0u; group < (uint32_t)groups; group++) {
            for (row = 0u; row < NPU_DIRECT_PANEL_TILE; row++) {
                uint32_t source_row = tile_row * NPU_DIRECT_PANEL_TILE + row;
                uint32_t lane_count = shape->dtype == NPU_DRV_DTYPE_INT4
                    ? 16u : (shape->dtype == NPU_DRV_DTYPE_INT8 ? 4u : 1u);
                if (shape->b_int4 != 0u)
                    lane_count = 8u;
                uint32_t lane;
                for (lane = 0u; lane < lane_count; lane++) {
                    uint32_t source_k = group * lane_count + lane;
                    size_t destination_offset = tile_base +
                        (size_t)group * NPU_DIRECT_PANEL_A_INT8_GROUP_BYTES +
                        (size_t)row * 8u;
                    if (source_row < shape->m && source_k < shape->k) {
                        if (shape->dtype == NPU_DRV_DTYPE_INT4) {
                            uint8_t nibble = input[
                                (size_t)source_row * source_row_stride_bytes +
                                source_k / 2u
                            ];
                            nibble = (uint8_t)((nibble >>
                                (4u * (source_k & 1u))) & 0x0fu);
                            destination[destination_offset + lane / 2u] |=
                                (uint8_t)(nibble << (4u * (lane & 1u)));
                        } else {
                            memcpy(destination + destination_offset +
                                       (size_t)lane * element_bytes,
                                   input + (size_t)source_row *
                                       source_row_stride_bytes +
                                       (size_t)source_k * element_bytes,
                                   element_bytes);
                        }
                    }
                }
            }
        }
    }
    return NPU_DRV_OK;
}

int npu_direct_panel_pack_compact_a(
    void *packed,
    size_t packed_bytes,
    const void *source,
    size_t source_bytes,
    size_t source_row_stride_bytes,
    const npu_direct_panel_shape_t *shape)
{
    size_t packed_required;
    size_t element_bytes = 0u;
    size_t groups;
    size_t root_bytes;
    size_t tile_base = 0u;
    uint8_t *destination;
    const uint8_t *input;
    uint32_t tile_row;

    if (packed == (void *)0 || source == (const void *)0 ||
        npu_direct_panel_validate(shape) != NPU_DRV_OK ||
        npu_direct_panel_group_count(shape, &groups) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    if (shape->dtype != NPU_DRV_DTYPE_INT4 &&
        npu_direct_panel_element_bytes(shape->dtype, &element_bytes) !=
            NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    root_bytes = (shape->b_int4 != 0u ||
                  shape->dtype == NPU_DRV_DTYPE_INT4) ? 8u : element_bytes *
        (shape->dtype == NPU_DRV_DTYPE_INT8 ? 4u : 1u);
    packed_required = npu_direct_panel_compact_a_bytes(shape);
    if (packed_required == 0u || packed_bytes < packed_required ||
        npu_direct_panel_matrix_bytes(
            shape->m, shape->k, shape->dtype, source_row_stride_bytes,
            source_bytes) != NPU_DRV_OK) {
        return NPU_DRV_ERANGE;
    }
    destination = (uint8_t *)packed;
    input = (const uint8_t *)source;
    memset(destination, 0, packed_required);
    for (tile_row = 0u;
         tile_row < npu_direct_panel_tile_count(shape->m);
         tile_row++) {
        uint32_t tile_rows = shape->m - tile_row * NPU_DIRECT_PANEL_TILE;
        size_t group_bytes;
        uint32_t group;
        if (tile_rows > NPU_DIRECT_PANEL_TILE)
            tile_rows = NPU_DIRECT_PANEL_TILE;
        tile_base = (tile_base + 63u) & ~(size_t)63u;
        group_bytes = ((size_t)tile_rows * root_bytes + 7u) & ~(size_t)7u;
        for (group = 0u; group < (uint32_t)groups; group++) {
            uint32_t row;
            uint32_t lane_count = shape->dtype == NPU_DRV_DTYPE_INT4
                ? 16u : (shape->dtype == NPU_DRV_DTYPE_INT8 ? 4u : 1u);
            if (shape->b_int4 != 0u)
                lane_count = 8u;
            for (row = 0u; row < tile_rows; row++) {
                uint32_t source_row = tile_row * NPU_DIRECT_PANEL_TILE + row;
                size_t destination_offset = tile_base +
                    (size_t)group * group_bytes + (size_t)row * root_bytes;
                uint32_t lane;
                for (lane = 0u; lane < lane_count; lane++) {
                    uint32_t source_k = group * lane_count + lane;
                    if (source_k >= shape->k)
                        continue;
                    if (shape->dtype == NPU_DRV_DTYPE_INT4) {
                        uint8_t nibble = input[
                            (size_t)source_row * source_row_stride_bytes +
                            source_k / 2u
                        ];
                        nibble = (uint8_t)((nibble >>
                            (4u * (source_k & 1u))) & 0x0fu);
                        destination[destination_offset + lane / 2u] |=
                            (uint8_t)(nibble << (4u * (lane & 1u)));
                    } else {
                        memcpy(destination + destination_offset +
                                   (size_t)lane * element_bytes,
                               input + (size_t)source_row *
                                   source_row_stride_bytes +
                                   (size_t)source_k * element_bytes,
                               element_bytes);
                    }
                }
            }
        }
        tile_base += groups * group_bytes;
    }
    return NPU_DRV_OK;
}

int npu_direct_panel_pack_b(void *packed,
                            size_t packed_bytes,
                            const void *source,
                            size_t source_bytes,
                            size_t source_row_stride_bytes,
                            const npu_direct_panel_shape_t *shape)
{
    size_t packed_required;
    size_t element_bytes;
    size_t groups;
    size_t group_bytes;
    size_t tile_bytes;
    uint8_t *destination;
    const uint8_t *input;
    uint32_t tile_column;
    uint32_t group;

    if (packed == (void *)0 || source == (const void *)0 ||
        npu_direct_panel_validate(shape) != NPU_DRV_OK ||
        npu_direct_panel_group_count(shape, &groups) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    element_bytes = 0u;
    if (shape->b_int4 == 0u && shape->dtype != NPU_DRV_DTYPE_INT4 &&
        npu_direct_panel_element_bytes(shape->dtype, &element_bytes) !=
            NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    packed_required = npu_direct_panel_b_bytes(shape);
    if (shape->b_int4 != 0u)
        group_bytes = NPU_DIRECT_PANEL_B_INT8_GROUP_BYTES;
    else if (shape->dtype == NPU_DRV_DTYPE_INT4)
        group_bytes = NPU_DIRECT_PANEL_B_INT4_GROUP_BYTES;
    else if (shape->dtype == NPU_DRV_DTYPE_INT8)
        group_bytes = NPU_DIRECT_PANEL_B_INT8_GROUP_BYTES;
    else
        group_bytes = NPU_DIRECT_PANEL_B_INT16_GROUP_BYTES;
    if (npu_direct_panel_b_tile_bytes(shape, &tile_bytes) != NPU_DRV_OK) {
        return NPU_DRV_ERANGE;
    }
    if (packed_required == 0u || packed_bytes < packed_required ||
        npu_direct_panel_matrix_bytes(
            shape->k, shape->n,
            shape->b_int4 != 0u ? NPU_DRV_DTYPE_INT4 : shape->dtype,
            source_row_stride_bytes,
            source_bytes) != NPU_DRV_OK) {
        return NPU_DRV_ERANGE;
    }
    destination = (uint8_t *)packed;
    input = (const uint8_t *)source;
    memset(destination, 0, packed_required);
    for (tile_column = 0u;
         tile_column < npu_direct_panel_tile_count(shape->n);
         tile_column++) {
        size_t tile_base = (size_t)tile_column * tile_bytes;
        uint32_t lane_count = shape->dtype == NPU_DRV_DTYPE_INT4
            ? 16u : (shape->dtype == NPU_DRV_DTYPE_INT8 ? 4u : 1u);
        if (shape->b_int4 != 0u)
            lane_count = 8u;
        for (group = 0u; group < (uint32_t)groups; group++) {
            uint32_t lane;
            for (lane = 0u; lane < lane_count; lane++) {
                uint32_t source_k = group * lane_count + lane;
                uint32_t column;
                for (column = 0u; column < NPU_DIRECT_PANEL_TILE; column++) {
                    uint32_t source_column =
                        tile_column * NPU_DIRECT_PANEL_TILE + column;
                    size_t destination_offset;
                    if (shape->b_int4 != 0u) {
                        destination_offset = tile_base +
                            (size_t)group * group_bytes +
                            (size_t)lane * 8u + column / 2u;
                    } else if (shape->dtype == NPU_DRV_DTYPE_INT4) {
                        destination_offset = tile_base +
                            (size_t)group * group_bytes +
                            (size_t)column * 8u + lane / 2u;
                    } else if (shape->dtype == NPU_DRV_DTYPE_INT8) {
                        destination_offset = tile_base +
                            (size_t)group * group_bytes +
                            (size_t)lane * NPU_DIRECT_PANEL_TILE + column;
                    } else {
                        destination_offset = tile_base +
                            (size_t)group * group_bytes +
                            (size_t)(column / 4u) * 8u +
                            (size_t)(column % 4u) * element_bytes;
                    }
                    if (source_k < shape->k && source_column < shape->n) {
                        if (shape->b_int4 != 0u) {
                            uint8_t nibble = input[
                                (size_t)source_k * source_row_stride_bytes +
                                source_column / 2u
                            ];
                            nibble = (uint8_t)((nibble >>
                                (4u * (source_column & 1u))) & 0x0fu);
                            destination[destination_offset] |=
                                (uint8_t)(nibble <<
                                    (4u * (column & 1u)));
                        } else if (shape->dtype == NPU_DRV_DTYPE_INT4) {
                            uint8_t nibble = input[
                                (size_t)source_k * source_row_stride_bytes +
                                source_column / 2u
                            ];
                            nibble = (uint8_t)((nibble >>
                                (4u * (source_column & 1u))) & 0x0fu);
                            destination[destination_offset] |=
                                (uint8_t)(nibble << (4u * (lane & 1u)));
                        } else {
                            memcpy(destination + destination_offset,
                                   input + (size_t)source_k *
                                       source_row_stride_bytes +
                                       (size_t)source_column * element_bytes,
                                   element_bytes);
                        }
                    }
                }
            }
        }
    }
    return NPU_DRV_OK;
}

int npu_direct_panel_unpack_c(void *destination,
                              size_t destination_bytes,
                              size_t destination_row_stride_bytes,
                              const void *packed,
                              size_t packed_bytes,
                              npu_drv_dtype_t output_dtype,
                              const npu_direct_panel_shape_t *shape)
{
    size_t packed_required;
    size_t element_bytes;
    uint8_t *output;
    const uint8_t *input;
    uint32_t tile_row;
    uint32_t tile_column;

    if (destination == (void *)0 || packed == (const void *)0 ||
        npu_direct_panel_validate(shape) != NPU_DRV_OK ||
        npu_direct_panel_element_bytes(output_dtype, &element_bytes) !=
            NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    packed_required = npu_direct_panel_c_bytes(shape);
    if (packed_required == 0u || packed_bytes < packed_required ||
        npu_direct_panel_matrix_bytes(
            shape->m, shape->n, output_dtype,
            destination_row_stride_bytes, destination_bytes) != NPU_DRV_OK) {
        return NPU_DRV_ERANGE;
    }
    output = (uint8_t *)destination;
    input = (const uint8_t *)packed;
    for (tile_row = 0u;
         tile_row < npu_direct_panel_tile_count(shape->m);
         tile_row++) {
        for (tile_column = 0u;
             tile_column < npu_direct_panel_tile_count(shape->n);
             tile_column++) {
            size_t tile_base = ((size_t)tile_row *
                    npu_direct_panel_tile_count(shape->n) +
                    tile_column) * NPU_DIRECT_PANEL_C_TILE_BYTES;
            uint32_t row;
            for (row = 0u; row < NPU_DIRECT_PANEL_TILE; row++) {
                uint32_t column;
                for (column = 0u; column < NPU_DIRECT_PANEL_TILE; column++) {
                    size_t source_offset = tile_base +
                        ((size_t)(column / 2u) * 32u +
                         (size_t)row * 2u +
                         (size_t)(column % 2u)) * element_bytes;
                    uint32_t destination_row =
                        tile_row * NPU_DIRECT_PANEL_TILE + row;
                    uint32_t destination_column =
                        tile_column * NPU_DIRECT_PANEL_TILE + column;
                    size_t destination_offset =
                        (size_t)destination_row *
                        destination_row_stride_bytes +
                        (size_t)destination_column * element_bytes;
                    if (destination_row < shape->m &&
                        destination_column < shape->n) {
                        memcpy(output + destination_offset,
                               input + source_offset, element_bytes);
                    }
                }
            }
        }
    }
    return NPU_DRV_OK;
}

int npu_direct_panel_unpack_c_int32(void *destination,
                                    size_t destination_bytes,
                                    size_t destination_row_stride_bytes,
                                    const void *packed,
                                    size_t packed_bytes,
                                    const npu_direct_panel_shape_t *shape)
{
    return npu_direct_panel_unpack_c(
        destination, destination_bytes, destination_row_stride_bytes,
        packed, packed_bytes, NPU_DRV_DTYPE_INT32, shape);
}
