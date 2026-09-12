#include "npu_direct_panel.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "CHECK failed at %s:%d: %s\n", \
                __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static void set_int4(uint8_t *row, uint32_t index, int value)
{
    unsigned shift = 4u * (index & 1u);
    row[index / 2u] = (uint8_t)((row[index / 2u] & ~(0x0fu << shift)) |
        (((unsigned)value & 0x0fu) << shift));
}

static int test_int4_packed_layout(void)
{
    enum { m = 1, n = 16, k = 17, a_stride = 9, b_stride = 8 };
    npu_direct_panel_shape_t shape = {
        m, n, k, NPU_DRV_DTYPE_INT4, 0u
    };
    uint8_t a[m][a_stride];
    uint8_t b[k][b_stride];
    uint8_t packed_a[256];
    uint8_t packed_b[256];
    uint32_t inner;
    uint32_t column;

    memset(a, 0, sizeof(a));
    memset(b, 0, sizeof(b));
    CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_ERANGE);
    return 0;
    CHECK(npu_direct_panel_a_bytes(&shape) == sizeof(packed_a));
    CHECK(npu_direct_panel_b_bytes(&shape) == sizeof(packed_b));
    for (inner = 0u; inner < k; inner++) {
        set_int4(a[0], inner, (int)(inner & 15u) - 8);
        for (column = 0u; column < n; column++)
            set_int4(b[inner], column,
                     (int)((inner * 3u + column) & 15u) - 8);
    }
    CHECK(npu_direct_panel_pack_a(
              packed_a, sizeof(packed_a), a, sizeof(a), a_stride,
              &shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_pack_b(
              packed_b, sizeof(packed_b), b, sizeof(b), b_stride,
              &shape) == NPU_DRV_OK);
    for (inner = 0u; inner < k; inner++) {
        size_t a_offset = (size_t)(inner / 16u) * 128u +
            (inner % 16u) / 2u;
        unsigned a_shift = 4u * (inner & 1u);
        CHECK(((packed_a[a_offset] >> a_shift) & 0x0fu) ==
              ((inner + 8u) & 15u));
        for (column = 0u; column < n; column++) {
            size_t b_offset = (size_t)(inner / 16u) * 128u +
                (size_t)column * 8u + (inner % 16u) / 2u;
            unsigned b_shift = 4u * (inner & 1u);
            CHECK(((packed_b[b_offset] >> b_shift) & 0x0fu) ==
                  ((inner * 3u + column + 8u) & 15u));
        }
    }
    CHECK((packed_a[128] & 0xf0u) == 0u);
    CHECK(packed_a[8] == 0u);
    return 0;
}

static int test_int8_layout(void)
{
    enum { m = 32, n = 32, k = 5 };
    npu_direct_panel_shape_t shape = {
        m, n, k, NPU_DRV_DTYPE_INT8, 0u
    };
    int8_t a[m][k];
    int8_t b[k][n];
    int32_t c[m][n];
    uint8_t *packed_a;
    uint8_t *packed_b;
    uint8_t *packed_c;
    uint32_t row;
    uint32_t column;

    CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_a_bytes(&shape) == 512u);
    CHECK(npu_direct_panel_b_bytes(&shape) == 256u);
    CHECK(npu_direct_panel_c_bytes(&shape) == 4096u);
    packed_a = calloc(1u, npu_direct_panel_a_bytes(&shape));
    packed_b = calloc(1u, npu_direct_panel_b_bytes(&shape));
    packed_c = calloc(1u, npu_direct_panel_c_bytes(&shape));
    CHECK(packed_a != NULL && packed_b != NULL && packed_c != NULL);

    for (row = 0u; row < m; row++) {
        uint32_t inner;
        for (inner = 0u; inner < k; inner++) {
            a[row][inner] = (int8_t)(row * 7u + inner * 3u - 31);
        }
    }
    for (row = 0u; row < k; row++) {
        for (column = 0u; column < n; column++) {
            b[row][column] = (int8_t)(row * 5u - column * 2u + 19);
        }
    }
    CHECK(npu_direct_panel_pack_a(
              packed_a, npu_direct_panel_a_bytes(&shape), a, sizeof(a),
              sizeof(a[0]), &shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_pack_b(
              packed_b, npu_direct_panel_b_bytes(&shape), b, sizeof(b),
              sizeof(b[0]), &shape) == NPU_DRV_OK);

    for (row = 0u; row < m; row++) {
        uint32_t inner;
        for (inner = 0u; inner < k; inner++) {
            size_t offset = (size_t)(row / 16u) * 256u +
                (size_t)(inner / 4u) * 128u +
                (size_t)(row % 16u) * 8u + inner % 4u;
            CHECK((int8_t)packed_a[offset] == a[row][inner]);
        }
    }
    for (row = 0u; row < k; row++) {
        for (column = 0u; column < n; column++) {
            size_t offset = (size_t)(column / 16u) * 128u +
                (size_t)(row / 4u) * 64u +
                (size_t)(row % 4u) * 16u + column % 16u;
            CHECK((int8_t)packed_b[offset] == b[row][column]);
        }
    }
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < n; column++) {
            int32_t value = (int32_t)(row * 101u) - (int32_t)(column * 17u);
            size_t offset = ((size_t)(row / 16u) * 2u +
                             (column / 16u)) * 1024u +
                (size_t)((column % 16u) / 2u) * 128u +
                (size_t)(row % 16u) * 8u +
                (size_t)(column % 2u) * sizeof(value);
            memcpy(packed_c + offset, &value, sizeof(value));
        }
    }
    CHECK(npu_direct_panel_unpack_c_int32(
              c, sizeof(c), sizeof(c[0]), packed_c,
              npu_direct_panel_c_bytes(&shape), &shape) == NPU_DRV_OK);
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < n; column++) {
            CHECK(c[row][column] ==
                  (int32_t)(row * 101u) - (int32_t)(column * 17u));
        }
    }
    free(packed_c);
    free(packed_b);
    free(packed_a);
    return 0;
}

static int test_int16_layout_and_rejection(void)
{
    enum { m = 16, n = 16, k = 3 };
    npu_direct_panel_shape_t shape = {
        m, n, k, NPU_DRV_DTYPE_INT16, 0u
    };
    int16_t a[m][k];
    int16_t b[k][n];
    uint8_t packed_a[384];
    uint8_t packed_b[96];
    uint32_t row;
    uint32_t column;

    CHECK(npu_direct_panel_a_bytes(&shape) == sizeof(packed_a));
    CHECK(npu_direct_panel_b_bytes(&shape) == sizeof(packed_b));
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < k; column++) {
            a[row][column] = (int16_t)(row * 257u + column * 13u - 2000);
        }
    }
    for (row = 0u; row < k; row++) {
        for (column = 0u; column < n; column++) {
            b[row][column] = (int16_t)(row * 89u - column * 73u + 1000);
        }
    }
    CHECK(npu_direct_panel_pack_a(
              packed_a, sizeof(packed_a), a, sizeof(a), sizeof(a[0]),
              &shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_pack_b(
              packed_b, sizeof(packed_b), b, sizeof(b), sizeof(b[0]),
              &shape) == NPU_DRV_OK);
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < k; column++) {
            int16_t actual;
            size_t offset = (size_t)column * 128u + (size_t)row * 8u;
            memcpy(&actual, packed_a + offset, sizeof(actual));
            CHECK(actual == a[row][column]);
        }
    }
    for (row = 0u; row < k; row++) {
        for (column = 0u; column < n; column++) {
            int16_t actual;
            size_t offset = (size_t)row * 32u +
                (size_t)(column / 4u) * 8u +
                (size_t)(column % 4u) * sizeof(actual);
            memcpy(&actual, packed_b + offset, sizeof(actual));
            CHECK(actual == b[row][column]);
        }
    }
    shape.k = 1024u;
    CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_a_bytes(&shape) == 131072u);
    shape.m = 0u;
    CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_ERANGE);
    CHECK(npu_direct_panel_a_bytes(&shape) == 0u);
    return 0;
}

static int test_compact_a_layouts(void)
{
    {
        enum { m = 4, n = 16, k = 17, stride = 9 };
        npu_direct_panel_shape_t shape = {
            m, n, k, NPU_DRV_DTYPE_INT4, 0u
        };
        uint8_t source[m][stride];
        uint8_t packed[64];
        uint32_t row;
        uint32_t inner;
        CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_ERANGE);
        goto compact_int8;
        memset(source, 0, sizeof(source));
        CHECK(npu_direct_panel_compact_a_bytes(&shape) == sizeof(packed));
        for (row = 0u; row < m; row++)
            for (inner = 0u; inner < k; inner++)
                set_int4(source[row], inner, (int)(row + inner) - 8);
        CHECK(npu_direct_panel_pack_compact_a(
                  packed, sizeof(packed), source, sizeof(source), stride,
                  &shape) == NPU_DRV_OK);
        for (row = 0u; row < m; row++) {
            for (inner = 0u; inner < k; inner++) {
                size_t offset = (size_t)(inner / 16u) * 32u +
                    (size_t)row * 8u + (inner % 16u) / 2u;
                unsigned shift = 4u * (inner & 1u);
                CHECK(((packed[offset] >> shift) & 0x0fu) ==
                      ((row + inner + 8u) & 0x0fu));
            }
        }
    }
compact_int8:
    {
        enum { m = 17, n = 16, k = 5 };
        npu_direct_panel_shape_t shape = {
            m, n, k, NPU_DRV_DTYPE_INT8, 0u
        };
        int8_t source[m][k];
        uint8_t packed[144];
        uint32_t row;
        uint32_t inner;
        CHECK(npu_direct_panel_compact_a_bytes(&shape) == sizeof(packed));
        for (row = 0u; row < m; row++)
            for (inner = 0u; inner < k; inner++)
                source[row][inner] = (int8_t)(row * 7u + inner - 64u);
        CHECK(npu_direct_panel_pack_compact_a(
                  packed, sizeof(packed), source, sizeof(source),
                  sizeof(source[0]), &shape) == NPU_DRV_OK);
        for (row = 0u; row < m; row++) {
            size_t tile_base = row < 16u ? 0u : 128u;
            size_t tile_row = row % 16u;
            size_t group_bytes = row < 16u ? 64u : 8u;
            for (inner = 0u; inner < k; inner++) {
                size_t offset = tile_base +
                    (size_t)(inner / 4u) * group_bytes +
                    tile_row * 4u + inner % 4u;
                CHECK((int8_t)packed[offset] == source[row][inner]);
            }
        }
    }
    {
        enum { m = 5, n = 16, k = 3 };
        npu_direct_panel_shape_t shape = {
            m, n, k, NPU_DRV_DTYPE_INT16, 0u
        };
        int16_t source[m][k];
        uint8_t packed[48];
        uint32_t row;
        uint32_t inner;
        CHECK(npu_direct_panel_compact_a_bytes(&shape) == sizeof(packed));
        for (row = 0u; row < m; row++)
            for (inner = 0u; inner < k; inner++)
                source[row][inner] = (int16_t)(row * 257u + inner * 11u);
        CHECK(npu_direct_panel_pack_compact_a(
                  packed, sizeof(packed), source, sizeof(source),
                  sizeof(source[0]), &shape) == NPU_DRV_OK);
        for (row = 0u; row < m; row++) {
            for (inner = 0u; inner < k; inner++) {
                int16_t actual;
                size_t offset = (size_t)inner * 16u + row * 2u;
                memcpy(&actual, packed + offset, sizeof(actual));
                CHECK(actual == source[row][inner]);
            }
        }
    }
    return 0;
}

static int test_decode_m1_and_tail_columns(void)
{
    enum { m = 1, n = 19, k = 5 };
    npu_direct_panel_shape_t shape = {
        m, n, k, NPU_DRV_DTYPE_INT8, 0u
    };
    int8_t a[m][k];
    int8_t b[k][n];
    int32_t c[m][n];
    uint8_t packed_a[256];
    uint8_t packed_b[256];
    uint8_t packed_c[2048];
    uint32_t row;
    uint32_t column;

    CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_a_bytes(&shape) == sizeof(packed_a));
    CHECK(npu_direct_panel_b_bytes(&shape) == sizeof(packed_b));
    CHECK(npu_direct_panel_c_bytes(&shape) == sizeof(packed_c));
    for (column = 0u; column < k; column++)
        a[0][column] = (int8_t)(column * 3u - 7u);
    for (row = 0u; row < k; row++) {
        for (column = 0u; column < n; column++)
            b[row][column] = (int8_t)(row * 11u - column * 2u);
    }
    memset(packed_a, 0xa5, sizeof(packed_a));
    memset(packed_b, 0xa5, sizeof(packed_b));
    CHECK(npu_direct_panel_pack_a(
              packed_a, sizeof(packed_a), a, sizeof(a), sizeof(a[0]),
              &shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_pack_b(
              packed_b, sizeof(packed_b), b, sizeof(b), sizeof(b[0]),
              &shape) == NPU_DRV_OK);
    for (column = 0u; column < k; column++) {
        size_t offset = (size_t)(column / 4u) * 128u + column % 4u;
        CHECK((int8_t)packed_a[offset] == a[0][column]);
        CHECK(packed_a[offset + 8u] == 0u);
    }
    for (row = 0u; row < k; row++) {
        for (column = 0u; column < n; column++) {
            size_t offset = (size_t)(column / 16u) * 128u +
                (size_t)(row / 4u) * 64u +
                (size_t)(row % 4u) * 16u + column % 16u;
            CHECK((int8_t)packed_b[offset] == b[row][column]);
        }
        for (column = n; column < 32u; column++) {
            size_t offset = (size_t)(column / 16u) * 128u +
                (size_t)(row / 4u) * 64u +
                (size_t)(row % 4u) * 16u + column % 16u;
            CHECK(packed_b[offset] == 0u);
        }
    }

    memset(packed_c, 0, sizeof(packed_c));
    for (column = 0u; column < n; column++) {
        int32_t value = 1000 - (int32_t)column * 13;
        size_t offset = (size_t)(column / 16u) * 1024u +
            (size_t)((column % 16u) / 2u) * 128u +
            (size_t)(column % 2u) * sizeof(value);
        memcpy(packed_c + offset, &value, sizeof(value));
    }
    CHECK(npu_direct_panel_unpack_c_int32(
              c, sizeof(c), sizeof(c[0]), packed_c, sizeof(packed_c),
              &shape) == NPU_DRV_OK);
    for (column = 0u; column < n; column++)
        CHECK(c[0][column] == 1000 - (int32_t)column * 13);
    return 0;
}

static int test_int16_mn_tail_layout(void)
{
    enum { m = 17, n = 19, k = 3 };
    npu_direct_panel_shape_t shape = {
        m, n, k, NPU_DRV_DTYPE_INT16, 0u
    };
    int16_t a[m][k];
    int16_t b[k][n];
    int32_t c[m][n];
    uint8_t packed_a[768];
    uint8_t packed_b[224];
    uint8_t packed_c[4096];
    uint32_t row;
    uint32_t column;

    CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_a_bytes(&shape) == sizeof(packed_a));
    CHECK(npu_direct_panel_b_bytes(&shape) == sizeof(packed_b));
    CHECK(npu_direct_panel_c_bytes(&shape) == sizeof(packed_c));
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < k; column++)
            a[row][column] = (int16_t)(row * 37u + column * 11u - 400u);
    }
    for (row = 0u; row < k; row++) {
        for (column = 0u; column < n; column++)
            b[row][column] = (int16_t)(row * 43u - column * 17u + 200u);
    }
    memset(packed_a, 0xa5, sizeof(packed_a));
    memset(packed_b, 0xa5, sizeof(packed_b));
    CHECK(npu_direct_panel_pack_a(
              packed_a, sizeof(packed_a), a, sizeof(a), sizeof(a[0]),
              &shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_pack_b(
              packed_b, sizeof(packed_b), b, sizeof(b), sizeof(b[0]),
              &shape) == NPU_DRV_OK);
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < k; column++) {
            int16_t actual;
            size_t offset = (size_t)(row / 16u) * (k * 128u) +
                (size_t)column * 128u + (size_t)(row % 16u) * 8u;
            memcpy(&actual, packed_a + offset, sizeof(actual));
            CHECK(actual == a[row][column]);
        }
    }
    for (column = 0u; column < k; column++) {
        size_t offset = (size_t)k * 128u +
            (size_t)column * 128u + 8u;
        CHECK(packed_a[offset] == 0u && packed_a[offset + 1u] == 0u);
    }
    for (row = 0u; row < k; row++) {
        for (column = 0u; column < n; column++) {
            int16_t actual;
            size_t offset = (size_t)(column / 16u) * 128u +
                (size_t)row * 32u +
                (size_t)((column % 16u) / 4u) * 8u +
                (size_t)(column % 4u) * sizeof(actual);
            memcpy(&actual, packed_b + offset, sizeof(actual));
            CHECK(actual == b[row][column]);
        }
    }
    for (row = 0u; row < k; row++) {
        for (column = n; column < 32u; column++) {
            size_t offset = (size_t)(column / 16u) * 128u +
                (size_t)row * 32u +
                (size_t)((column % 16u) / 4u) * 8u +
                (size_t)(column % 4u) * sizeof(int16_t);
            CHECK(packed_b[offset] == 0u && packed_b[offset + 1u] == 0u);
        }
    }

    memset(packed_c, 0, sizeof(packed_c));
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < n; column++) {
            int32_t value = (int32_t)row * 1000 - (int32_t)column * 29;
            size_t offset = ((size_t)(row / 16u) * 2u +
                             column / 16u) * 1024u +
                (size_t)((column % 16u) / 2u) * 128u +
                (size_t)(row % 16u) * 8u +
                (size_t)(column % 2u) * sizeof(value);
            memcpy(packed_c + offset, &value, sizeof(value));
        }
    }
    CHECK(npu_direct_panel_unpack_c_int32(
              c, sizeof(c), sizeof(c[0]), packed_c, sizeof(packed_c),
              &shape) == NPU_DRV_OK);
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < n; column++)
            CHECK(c[row][column] ==
                  (int32_t)row * 1000 - (int32_t)column * 29);
    }
    return 0;
}

static int test_narrow_c_unpack(void)
{
    enum { m = 17, n = 19, k = 5 };
    npu_direct_panel_shape_t shape = {
        m, n, k, NPU_DRV_DTYPE_INT8, 0u
    };
    uint8_t packed_c[4096];
    int8_t output8[m][n];
    int16_t output16[m][n];
    uint32_t row;
    uint32_t column;

    memset(packed_c, 0, sizeof(packed_c));
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < n; column++) {
            size_t tile_base = ((size_t)(row / 16u) * 2u +
                                column / 16u) * 1024u;
            size_t scalar = (size_t)((column % 16u) / 2u) * 32u +
                (size_t)(row % 16u) * 2u + column % 2u;
            int8_t value = (int8_t)((int32_t)row * 3 - (int32_t)column);
            packed_c[tile_base + scalar] = (uint8_t)value;
        }
    }
    CHECK(npu_direct_panel_unpack_c(
              output8, sizeof(output8), sizeof(output8[0]), packed_c,
              sizeof(packed_c), NPU_DRV_DTYPE_INT8, &shape) == NPU_DRV_OK);
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < n; column++)
            CHECK(output8[row][column] ==
                  (int8_t)((int32_t)row * 3 - (int32_t)column));
    }

    memset(packed_c, 0, sizeof(packed_c));
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < n; column++) {
            size_t tile_base = ((size_t)(row / 16u) * 2u +
                                column / 16u) * 1024u;
            size_t scalar = (size_t)((column % 16u) / 2u) * 32u +
                (size_t)(row % 16u) * 2u + column % 2u;
            int16_t value = (int16_t)((int32_t)row * 257 -
                                      (int32_t)column * 13);
            memcpy(packed_c + tile_base + scalar * sizeof(value),
                   &value, sizeof(value));
        }
    }
    CHECK(npu_direct_panel_unpack_c(
              output16, sizeof(output16), sizeof(output16[0]), packed_c,
              sizeof(packed_c), NPU_DRV_DTYPE_INT16, &shape) == NPU_DRV_OK);
    for (row = 0u; row < m; row++) {
        for (column = 0u; column < n; column++)
            CHECK(output16[row][column] ==
                  (int16_t)((int32_t)row * 257 -
                            (int32_t)column * 13));
    }
    CHECK(npu_direct_panel_unpack_c(
              output8, sizeof(output8), sizeof(output8[0]), packed_c,
              sizeof(packed_c), NPU_DRV_DTYPE_INT4, &shape) ==
          NPU_DRV_EINVAL);
    return 0;
}

static int test_w4a8_layout(void)
{
    enum { m = 1, n = 16, k = 17, b_stride = 8 };
    npu_direct_panel_shape_t shape = {
        m, n, k, NPU_DRV_DTYPE_INT8, 1u
    };
    int8_t a[m][k];
    uint8_t b[k][b_stride];
    uint8_t packed_a[24];
    uint8_t packed_b[192];
    uint32_t inner;
    uint32_t column;

    memset(b, 0, sizeof(b));
    CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_a_bytes(&shape) == 384u);
    CHECK(npu_direct_panel_compact_a_bytes(&shape) == sizeof(packed_a));
    CHECK(npu_direct_panel_b_bytes(&shape) == sizeof(packed_b));
    for (inner = 0u; inner < k; inner++) {
        a[0][inner] = (int8_t)(inner * 17u - 128u);
        for (column = 0u; column < n; column++)
            set_int4(b[inner], column,
                     (int)((inner * 5u + column * 3u) & 15u) - 8);
    }
    CHECK(npu_direct_panel_pack_compact_a(
              packed_a, sizeof(packed_a), a, sizeof(a), sizeof(a[0]),
              &shape) == NPU_DRV_OK);
    CHECK(npu_direct_panel_pack_b(
              packed_b, sizeof(packed_b), b, sizeof(b), b_stride,
              &shape) == NPU_DRV_OK);
    for (inner = 0u; inner < k; inner++) {
        CHECK((int8_t)packed_a[(inner / 8u) * 8u + inner % 8u] ==
              a[0][inner]);
        for (column = 0u; column < n; column++) {
            size_t offset = (size_t)(inner / 8u) * 64u +
                (size_t)(inner % 8u) * 8u + column / 2u;
            unsigned shift = 4u * (column & 1u);
            CHECK(((packed_b[offset] >> shift) & 0x0fu) ==
                  ((inner * 5u + column * 3u + 8u) & 15u));
        }
    }
    shape.dtype = NPU_DRV_DTYPE_INT16;
    CHECK(npu_direct_panel_validate(&shape) == NPU_DRV_ERANGE);
    return 0;
}

int main(void)
{
    CHECK(test_int4_packed_layout() == 0);
    CHECK(test_decode_m1_and_tail_columns() == 0);
    CHECK(test_int16_mn_tail_layout() == 0);
    CHECK(test_narrow_c_unpack() == 0);
    CHECK(test_int8_layout() == 0);
    CHECK(test_int16_layout_and_rejection() == 0);
    CHECK(test_compact_a_layouts() == 0);
    CHECK(test_w4a8_layout() == 0);
    puts("npu_direct_panel tests: PASS");
    return 0;
}
