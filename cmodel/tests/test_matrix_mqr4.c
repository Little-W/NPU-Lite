#include "test_util.h"
#include "generated/qwen25_mqr4_fixture.h"
#include "npu_wire.h"

#include <math.h>
#include <string.h>

#define MQR4_TEST_L1_BYTES NPU_REF_L1_BYTES
#define MQR4_TEST_DDR_BYTES (1024u * 1024u)

#define MQR4_SOURCE_L1 0x1000u
#define MQR4_ACTIVATION_L1 0x2000u
#define MQR4_OUTPUT_L1 0x3000u
#define MQR4_SHIFT_L1 0x3100u
#define MQR4_OUTPUT_SCALE_L1 0x3200u
#define MQR4_WEIGHT_DDR 0x10000u
#define MQR4_PROFILE_DDR 0x20000u
#define MQR4_BIAS_DDR 0x21000u
#define MQR4_WIDE_DDR 0x22000u
#define MQR4_SHIFT_DDR 0x22400u
#define MQR4_OUTPUT_DDR 0x23000u
#define MQR4_V2_N 17u
#define MQR4_V2_WEIGHT_L1 0x10000u
#define MQR4_V2_PROFILE_L1 0x12000u
#define MQR4_V2_BIAS_L1 0x13000u
#define MQR4_V2_WIDE_L1 0x14000u
#define MQR4_V2_STATE_L1 0x15000u
#define MQR4_V2_SUMMARY_L1 0x15100u
#define MQR4_V2_OUTPUT_L1 0x15200u
#define MQR4_V2_SHIFT_L1 0x15300u
#define MQR4_V2_SCALE_L1 0x15400u
#define MQR4_EPILOGUE_CODE_L1 0x15600u
#define MQR4_EPILOGUE_WIDE_L1 0x15700u
#define MQR4_EPILOGUE_ONES_L1 0x15800u
#define MQR4_EPILOGUE_BIAS_L1 0x15900u
#define MQR4_EPILOGUE_ONES_DDR 0x24000u
#define MQR4_EPILOGUE_BIAS_DDR 0x24100u

typedef union {
    float value;
    uint32_t bits;
} mqr4_test_float_bits_t;

static uint8_t mqr4_test_l1[MQR4_TEST_L1_BYTES];
static uint8_t mqr4_test_ddr[MQR4_TEST_DDR_BYTES];
static npu_model_t mqr4_test_model;

static npu_matrix_mqr4_desc_t mqr4_test_desc(void);

static void mqr4_test_put_u32(uint8_t *memory, uint64_t address, uint32_t value)
{
    uint32_t byte;

    for (byte = 0u; byte < 4u; byte++) {
        memory[address + byte] = (uint8_t)(value >> (byte * 8u));
    }
}

static void mqr4_test_put_u16(uint8_t *memory, uint64_t address, uint16_t value)
{
    memory[address] = (uint8_t)value;
    memory[address + 1u] = (uint8_t)(value >> 8u);
}

static void mqr4_test_put_u64(uint8_t *memory, uint64_t address, uint64_t value)
{
    uint32_t byte;

    for (byte = 0u; byte < 8u; byte++) {
        memory[address + byte] = (uint8_t)(value >> (byte * 8u));
    }
}

static uint32_t mqr4_test_get_u32(
    const uint8_t *memory,
    uint64_t address)
{
    return (uint32_t)memory[address] |
        ((uint32_t)memory[address + 1u] << 8u) |
        ((uint32_t)memory[address + 2u] << 16u) |
        ((uint32_t)memory[address + 3u] << 24u);
}

static uint64_t mqr4_test_get_u64(
    const uint8_t *memory,
    uint64_t address)
{
    uint64_t value = 0u;
    uint32_t byte;

    for (byte = 0u; byte < 8u; byte++) {
        value |= (uint64_t)memory[address + byte] << (byte * 8u);
    }
    return value;
}

static void mqr4_test_fixed_point(
    double value, int32_t *multiplier, uint8_t *shift)
{
    double significand;
    int exponent;
    int64_t fixed;

    significand = frexp(value, &exponent);
    fixed = (int64_t)floor(significand * 2147483648.0 + 0.5);
    if (fixed == INT64_C(2147483648)) {
        fixed >>= 1;
        exponent++;
    }
    *multiplier = (int32_t)fixed;
    *shift = (uint8_t)(31 - exponent);
}

static float mqr4_test_fp32_mul(float left, float right)
{
    volatile float result = left * right;

    return result;
}

static int32_t mqr4_test_get_i16(
    const uint8_t *memory,
    uint64_t address)
{
    uint32_t raw = (uint32_t)memory[address] |
        ((uint32_t)memory[address + 1u] << 8u);

    return (raw & 0x8000u) != 0u
        ? -1 - (int32_t)(0xffffu - raw) : (int32_t)raw;
}

static float mqr4_test_source(uint32_t inner)
{
    int32_t value = (int32_t)((inner * 37u) % 101u) - 50;

    if (inner == 7u) {
        return 8.0f;
    }
    if (inner == 129u) {
        return -9.0f;
    }
    return (float)value / 16.0f;
}

static int mqr4_test_bias_epilogue(void)
{
    static const int16_t codes[5] = {
        INT16_MIN, -3, 0, 7, 30480
    };
    static const uint32_t biases[5] = {
        UINT32_C(0x3f800000), UINT32_C(0xc0000000),
        UINT32_C(0x3f000000), UINT32_C(0x40400000),
        UINT32_C(0xbe800000)
    };
    static const uint32_t expected[5] = {
        UINT32_C(0xc5fff800), UINT32_C(0xc0300000),
        UINT32_C(0x3f000000), UINT32_C(0x40980000),
        UINT32_C(0x45ee1e00)
    };
    npu_dma_desc_t dma = {0};
    npu_complex_desc_t complex = {0};
    uint64_t progress;
    uint32_t index;

    for (index = 0u; index < 5u; index++) {
        mqr4_test_put_u16(
            mqr4_test_l1, MQR4_EPILOGUE_CODE_L1 + index * 2u,
            (uint16_t)codes[index]);
        mqr4_test_put_u32(
            mqr4_test_ddr, MQR4_EPILOGUE_BIAS_DDR + index * 4u,
            biases[index]);
        mqr4_test_put_u32(
            mqr4_test_ddr, MQR4_EPILOGUE_ONES_DDR + index * 4u,
            UINT32_C(0x3f800000));
    }
    mqr4_test_put_u32(
        mqr4_test_l1, MQR4_V2_SCALE_L1, UINT32_C(0x3e800000));

    dma.rank = 1u;
    dma.src_space = NPU_SPACE_L1;
    dma.dst_space = NPU_SPACE_L1;
    dma.src_dtype = NPU_DTYPE_INT16;
    dma.dst_dtype = NPU_DTYPE_INT32;
    dma.convert_mode = NPU_DMA_SIGN_EXTEND;
    dma.src_addr = MQR4_EPILOGUE_CODE_L1;
    dma.dst_addr = MQR4_EPILOGUE_WIDE_L1;
    dma.src_region_bytes = 10u;
    dma.dst_region_bytes = 20u;
    dma.shape[0] = 5u;
    dma.burst_beats = NPU_REF_DMA_MAX_BURST_BEATS;
    dma.max_outstanding = NPU_REF_DMA_OUTSTANDING;
    TEST_CHECK_STATUS(
        npu_dma_execute(&mqr4_test_model, NPU_DMA_COPY_1D, &dma, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 20u);

    dma.src_space = NPU_SPACE_DDR;
    dma.src_dtype = NPU_DTYPE_INT32;
    dma.convert_mode = NPU_DMA_CONVERT_NONE;
    dma.src_addr = MQR4_EPILOGUE_ONES_DDR;
    dma.dst_addr = MQR4_EPILOGUE_ONES_L1;
    dma.src_region_bytes = 20u;
    dma.dst_region_bytes = 20u;
    TEST_CHECK_STATUS(
        npu_dma_execute(&mqr4_test_model, NPU_DMA_COPY_1D, &dma, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 20u);
    dma.src_addr = MQR4_EPILOGUE_BIAS_DDR;
    dma.dst_addr = MQR4_EPILOGUE_BIAS_L1;
    TEST_CHECK_STATUS(
        npu_dma_execute(&mqr4_test_model, NPU_DMA_COPY_1D, &dma, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 20u);

    complex.rows = 1u;
    complex.length = 5u;
    complex.valid_length = 5u;
    complex.function = NPU_FUNC_FP32_MAC;
    complex.round_mode = NPU_ROUND_NEAREST_EVEN;
    complex.overflow_mode = NPU_OVERFLOW_SATURATE;
    complex.src0 = test_tensor(
        NPU_DTYPE_INT32, MQR4_EPILOGUE_WIDE_L1, 20u, 24u);
    complex.src0.elem_stride_bytes = 4u;
    complex.src1 = test_tensor(
        NPU_DTYPE_INT32, MQR4_EPILOGUE_ONES_L1, 20u, 0u);
    complex.src1.elem_stride_bytes = 4u;
    complex.src2 = test_tensor(
        NPU_DTYPE_INT32, MQR4_V2_SCALE_L1, 16u, 16u);
    complex.src2.elem_stride_bytes = 4u;
    complex.dst = test_tensor(
        NPU_DTYPE_INT32, MQR4_EPILOGUE_BIAS_L1, 20u, 24u);
    complex.dst.elem_stride_bytes = 4u;
    complex.src1_broadcast = NPU_BROADCAST_FEATURE;
    complex.fp32_src0_i32 = 1u;
    complex.fp32_row_scale_enable = 1u;
    TEST_CHECK_STATUS(
        npu_complex_execute(
            &mqr4_test_model, NPU_COMPLEX_FP32_MAC,
            &complex, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 5u);
    for (index = 0u; index < 5u; index++) {
        TEST_CHECK(mqr4_test_get_u32(
                       mqr4_test_l1,
                       MQR4_EPILOGUE_BIAS_L1 + index * 4u) ==
                   expected[index]);
    }
    return 0;
}

static int32_t mqr4_test_weight(uint32_t inner, uint32_t column)
{
    return (int32_t)((inner * 7u + column * 5u + 3u) % 16u) - 8;
}

static void mqr4_test_pack_weight(
    uint32_t group,
    uint32_t inner,
    uint32_t column,
    int32_t value)
{
    uint64_t tile_count = (QWEN25_MQR4_FIXTURE_N + 15u) / 16u;
    uint64_t panel = (uint64_t)group * tile_count + column / 16u;
    uint64_t address = MQR4_WEIGHT_DDR + panel * 1024u +
        (uint64_t)(inner / 8u) * 64u + (uint64_t)(inner % 8u) * 8u +
        (column % 16u) / 2u;
    uint8_t nibble = (uint8_t)value & 0x0fu;

    if ((column & 1u) != 0u) {
        mqr4_test_ddr[address] =
            (uint8_t)((mqr4_test_ddr[address] & 0x0fu) | (nibble << 4u));
    } else {
        mqr4_test_ddr[address] =
            (uint8_t)((mqr4_test_ddr[address] & 0xf0u) | nibble);
    }
}

static void mqr4_test_build_fixture(void)
{
    static const float scales[2][3] = {
        {0.00375f, 0.0078125f, 0.011f},
        {0.0065f, 0.00425f, 0.00925f}
    };
    static const int8_t zero_points[2][3] = {
        {-1, 0, 2},
        {1, -2, 3}
    };
    static const float bias[3] = {0.125f, -0.5f, 1.75f};
    uint32_t group;
    uint32_t inner;
    uint32_t column;

    test_clear_bytes(mqr4_test_l1, sizeof(mqr4_test_l1));
    test_clear_bytes(mqr4_test_ddr, sizeof(mqr4_test_ddr));
    for (inner = 0u; inner < QWEN25_MQR4_FIXTURE_K; inner++) {
        mqr4_test_float_bits_t source;

        source.value = mqr4_test_source(inner);
        mqr4_test_put_u32(
            mqr4_test_l1, MQR4_SOURCE_L1 + (uint64_t)inner * 4u,
            source.bits);
    }
    for (group = 0u; group < 2u; group++) {
        for (inner = 0u; inner < NPU_MATRIX_MQR4_GROUP_SIZE; inner++) {
            for (column = 0u; column < QWEN25_MQR4_FIXTURE_N; column++) {
                mqr4_test_pack_weight(
                    group, inner, column,
                    mqr4_test_weight(
                        group * NPU_MATRIX_MQR4_GROUP_SIZE + inner, column));
            }
        }
    }
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR, NPU_MATRIX_MQR4_MAGIC);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 4u, NPU_MATRIX_MQR4_VERSION);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 8u,
        NPU_MATRIX_MQR4_GROUP_SIZE);
    mqr4_test_put_u32(mqr4_test_ddr, MQR4_PROFILE_DDR + 12u, 2u);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 16u,
        QWEN25_MQR4_FIXTURE_N);
    mqr4_test_put_u32(mqr4_test_ddr, MQR4_PROFILE_DDR + 20u, 1u);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 24u,
        QWEN25_MQR4_FIXTURE_CLIPPING_BITS);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 28u,
        NPU_MATRIX_MQR4_ENTRY_BYTES);
    for (group = 0u; group < 2u; group++) {
        for (column = 0u; column < QWEN25_MQR4_FIXTURE_N; column++) {
            mqr4_test_float_bits_t scale;
            uint64_t entry = MQR4_PROFILE_DDR +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                ((uint64_t)group * QWEN25_MQR4_FIXTURE_N + column) *
                    NPU_MATRIX_MQR4_ENTRY_BYTES;

            scale.value = scales[group][column];
            mqr4_test_put_u32(mqr4_test_ddr, entry, scale.bits);
            mqr4_test_ddr[entry + 4u] = (uint8_t)zero_points[group][column];
        }
    }
    for (column = 0u; column < QWEN25_MQR4_FIXTURE_N; column++) {
        mqr4_test_float_bits_t value;

        value.value = bias[column];
        mqr4_test_put_u32(
            mqr4_test_ddr, MQR4_BIAS_DDR + (uint64_t)column * 4u,
            value.bits);
    }
}


static void mqr4_test_pack_weight_n(
    uint32_t n, uint32_t group, uint32_t inner,
    uint32_t column, int32_t value)
{
    uint64_t tile_count = (n + 15u) / 16u;
    uint64_t panel = (uint64_t)group * tile_count + column / 16u;
    uint64_t address = MQR4_WEIGHT_DDR + panel * 1024u +
        (uint64_t)(inner / 8u) * 64u + (uint64_t)(inner % 8u) * 8u +
        (column % 16u) / 2u;
    uint8_t nibble = (uint8_t)value & 0x0fu;

    if ((column & 1u) != 0u) {
        mqr4_test_ddr[address] =
            (uint8_t)((mqr4_test_ddr[address] & 0x0fu) | (nibble << 4u));
    } else {
        mqr4_test_ddr[address] =
            (uint8_t)((mqr4_test_ddr[address] & 0xf0u) | nibble);
    }
}

static void mqr4_test_build_n17_fixture(void)
{
    uint32_t group;
    uint32_t inner;
    uint32_t column;

    mqr4_test_build_fixture();
    test_clear_bytes(&mqr4_test_ddr[MQR4_WEIGHT_DDR], 4096u);
    test_clear_bytes(&mqr4_test_ddr[MQR4_PROFILE_DDR], 512u);
    test_clear_bytes(&mqr4_test_ddr[MQR4_BIAS_DDR], 128u);
    for (group = 0u; group < 2u; group++) {
        for (inner = 0u; inner < NPU_MATRIX_MQR4_GROUP_SIZE; inner++) {
            for (column = 0u; column < MQR4_V2_N; column++) {
                mqr4_test_pack_weight_n(
                    MQR4_V2_N, group, inner, column,
                    mqr4_test_weight(
                        group * NPU_MATRIX_MQR4_GROUP_SIZE + inner, column));
            }
        }
    }
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR, NPU_MATRIX_MQR4_MAGIC);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 4u, NPU_MATRIX_MQR4_VERSION);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 8u,
        NPU_MATRIX_MQR4_GROUP_SIZE);
    mqr4_test_put_u32(mqr4_test_ddr, MQR4_PROFILE_DDR + 12u, 2u);
    mqr4_test_put_u32(mqr4_test_ddr, MQR4_PROFILE_DDR + 16u, MQR4_V2_N);
    mqr4_test_put_u32(mqr4_test_ddr, MQR4_PROFILE_DDR + 20u, 0u);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 24u,
        QWEN25_MQR4_FIXTURE_CLIPPING_BITS);
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR + 28u,
        NPU_MATRIX_MQR4_ENTRY_BYTES);
    for (group = 0u; group < 2u; group++) {
        for (column = 0u; column < MQR4_V2_N; column++) {
            mqr4_test_float_bits_t scale;
            uint64_t entry = MQR4_PROFILE_DDR +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                ((uint64_t)group * MQR4_V2_N + column) *
                    NPU_MATRIX_MQR4_ENTRY_BYTES;
            scale.value = 0.0035f + (float)group * 0.00125f +
                (float)(column % 7u) * 0.000375f;
            mqr4_test_put_u32(mqr4_test_ddr, entry, scale.bits);
            mqr4_test_ddr[entry + 4u] =
                (uint8_t)(int8_t)((int32_t)((group * 3u + column) % 7u) - 3);
        }
    }
}

static void mqr4_test_build_n17_dense_fixture(void)
{
    uint32_t group;
    uint32_t inner;
    uint32_t column;

    mqr4_test_build_n17_fixture();
    test_clear_bytes(&mqr4_test_ddr[MQR4_WEIGHT_DDR], 4096u);
    for (inner = 0u; inner < QWEN25_MQR4_FIXTURE_K; inner++) {
        mqr4_test_float_bits_t source;

        source.value = 127.0f;
        mqr4_test_put_u32(
            mqr4_test_l1, MQR4_SOURCE_L1 + (uint64_t)inner * 4u,
            source.bits);
    }
    for (group = 0u; group < 2u; group++) {
        for (column = 0u; column < MQR4_V2_N; column++) {
            uint64_t entry = MQR4_PROFILE_DDR +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                ((uint64_t)group * MQR4_V2_N + column) *
                    NPU_MATRIX_MQR4_ENTRY_BYTES;

            mqr4_test_put_u32(mqr4_test_ddr, entry, UINT32_C(0x3f800000));
            mqr4_test_ddr[entry + 4u] = (uint8_t)(int8_t)-8;
            for (inner = 0u; inner < NPU_MATRIX_MQR4_GROUP_SIZE; inner++) {
                mqr4_test_pack_weight_n(
                    MQR4_V2_N, group, inner, column, 7);
            }
        }
    }
}

static npu_matrix_mqr4_desc_t mqr4_test_n17_desc(void)
{
    npu_matrix_mqr4_desc_t desc = mqr4_test_desc();

    desc.n = MQR4_V2_N;
    desc.weights.region_bytes = 4096u;
    desc.output.region_bytes = MQR4_V2_N * 2u;
    desc.common_shifts.region_bytes = MQR4_V2_N;
    desc.wide_accumulators.region_bytes =
        MQR4_V2_N * NPU_MATRIX_MQR4_WIDE_BYTES;
    desc.profile_region_bytes = NPU_MATRIX_MQR4_HEADER_BYTES +
        2u * MQR4_V2_N * NPU_MATRIX_MQR4_ENTRY_BYTES;
    desc.bias_addr = 0u;
    desc.bias_region_bytes = 0u;
    return desc;
}

static void mqr4_test_stage_fixed_tile(
    uint32_t tile, uint32_t tile_columns, uint8_t compact)
{
    uint32_t group;
    uint32_t local_column;
    uint8_t base_shift = UINT8_MAX;
    uint32_t entry_bytes = compact != 0u
        ? NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES
        : NPU_MATRIX_MQR4_ENTRY_BYTES;
    uint32_t group_bytes = compact != 0u
        ? ((tile_columns + 1u) / 2u) * 8u
        : tile_columns * entry_bytes;

    if (compact != 0u) {
        for (group = 0u; group < 2u; group++) {
            for (local_column = 0u; local_column < tile_columns;
                 local_column++) {
                uint32_t global_column = tile * 16u + local_column;
                uint64_t source_entry = MQR4_PROFILE_DDR +
                    NPU_MATRIX_MQR4_HEADER_BYTES +
                    ((uint64_t)group * MQR4_V2_N + global_column) *
                        NPU_MATRIX_MQR4_ENTRY_BYTES;
                mqr4_test_float_bits_t scale;
                int32_t multiplier;
                uint8_t shift;

                scale.bits = mqr4_test_get_u32(
                    mqr4_test_ddr, source_entry);
                mqr4_test_fixed_point(scale.value, &multiplier, &shift);
                if (shift < base_shift) base_shift = shift;
            }
        }
    }

    for (group = 0u; group < 2u; group++) {
        uint64_t source_panel = MQR4_WEIGHT_DDR +
            ((uint64_t)group * 2u + tile) * 1024u;
        uint64_t target_panel = MQR4_V2_WEIGHT_L1 +
            (uint64_t)group * 1024u;

        (void)memcpy(&mqr4_test_l1[target_panel],
                     &mqr4_test_ddr[source_panel], 1024u);
    }
    test_clear_bytes(&mqr4_test_l1[MQR4_V2_PROFILE_L1],
                     NPU_MATRIX_MQR4_HEADER_BYTES + 2u * group_bytes);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1,
                      NPU_MATRIX_MQR4_MAGIC);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 4u,
                      compact != 0u
                          ? NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION
                          : NPU_MATRIX_MQR4_FIXED_PROFILE_VERSION);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 8u,
                      NPU_MATRIX_MQR4_GROUP_SIZE);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 12u, 2u);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 16u,
                      MQR4_V2_N);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 20u,
                      compact != 0u ? base_shift : 0u);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 28u,
                      entry_bytes);
    for (group = 0u; group < 2u; group++) {
        for (local_column = 0u; local_column < tile_columns;
             local_column++) {
            uint32_t global_column = tile * 16u + local_column;
            uint64_t source_entry = MQR4_PROFILE_DDR +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                ((uint64_t)group * MQR4_V2_N + global_column) *
                    NPU_MATRIX_MQR4_ENTRY_BYTES;
            uint64_t target_entry = MQR4_V2_PROFILE_L1 +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                (uint64_t)group * group_bytes +
                (uint64_t)local_column * entry_bytes;
            mqr4_test_float_bits_t scale;
            int32_t multiplier;
            uint8_t shift;

            scale.bits = mqr4_test_get_u32(mqr4_test_ddr, source_entry);
            mqr4_test_fixed_point(scale.value, &multiplier, &shift);
            if (compact != 0u) {
                uint32_t zero = mqr4_test_ddr[source_entry + 4u] & 0x0fu;
                uint32_t packed =
                    (((uint32_t)multiplier >> 7u) & UINT32_C(0x007fffff)) |
                    (zero << 24u) |
                    ((uint32_t)(shift - base_shift) << 28u);
                mqr4_test_put_u32(mqr4_test_l1, target_entry, packed);
            } else {
                mqr4_test_put_u32(mqr4_test_l1, target_entry,
                                  (uint32_t)multiplier);
                mqr4_test_l1[target_entry + 4u] = shift;
                mqr4_test_l1[target_entry + 5u] =
                    mqr4_test_ddr[source_entry + 4u];
            }
        }
    }
}

static int mqr4_test_tiled_n17_matches_monolithic(
    uint8_t minimum_output_shift, uint8_t compact)
{
    npu_matrix_mqr4_desc_t golden = mqr4_test_n17_desc();
    npu_matrix_mqr4_desc_t tiled;
    npu_matrix_mqr4_trace_t trace;
    int16_t expected[MQR4_V2_N];
    uint64_t progress;
    uint32_t column;
    uint32_t tile;
    uint32_t wide_bytes = compact != 0u
        ? NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES
        : NPU_MATRIX_MQR4_WIDE_BYTES;
    npu_complex_desc_t prep = {0};

    TEST_CHECK_STATUS(
        npu_matrix_mqr4_wide_dynamic_execute(
            &mqr4_test_model, &golden, &trace, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == MQR4_V2_N);
    for (column = 0u; column < MQR4_V2_N; column++) {
        expected[column] = (int16_t)mqr4_test_get_i16(
            mqr4_test_l1, MQR4_OUTPUT_L1 + (uint64_t)column * 2u);
    }

    test_clear_bytes(&mqr4_test_l1[MQR4_V2_OUTPUT_L1], 16u * 2u);
    test_clear_bytes(&mqr4_test_l1[MQR4_V2_WIDE_L1],
                     MQR4_V2_N * NPU_MATRIX_MQR4_WIDE_BYTES);
    test_clear_bytes(&mqr4_test_l1[MQR4_V2_STATE_L1],
                     NPU_MATRIX_MQR4_STATE_BYTES);
    test_clear_bytes(&mqr4_test_l1[MQR4_V2_SUMMARY_L1],
                     2u * NPU_MATRIX_MQR4_SUMMARY_BYTES);

    tiled = golden;
    tiled.descriptor_version = compact != 0u
        ? NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE
        : NPU_MATRIX_MQR4_DESC_VERSION_TILED;
    tiled.weights.space = NPU_SPACE_L1;
    tiled.weights.addr = MQR4_V2_WEIGHT_L1;
    tiled.profile_space = NPU_SPACE_L1;
    tiled.profile_addr = MQR4_V2_PROFILE_L1;
    tiled.bias_space = NPU_SPACE_L1;
    tiled.bias_addr = 0u;
    tiled.bias_region_bytes = 0u;
    tiled.output.space = NPU_SPACE_L1;
    tiled.output.addr = MQR4_V2_OUTPUT_L1;
    tiled.common_shifts.space = NPU_SPACE_L1;
    tiled.common_shifts.addr = MQR4_V2_SHIFT_L1;
    tiled.wide_accumulators.space = NPU_SPACE_L1;
    tiled.wide_accumulators.addr = MQR4_V2_WIDE_L1;
    tiled.output_scale_space = NPU_SPACE_L1;
    tiled.output_scale_addr = MQR4_V2_SCALE_L1;
    tiled.state = test_tensor(
        NPU_DTYPE_INT8, MQR4_V2_STATE_L1,
        NPU_MATRIX_MQR4_STATE_BYTES, NPU_MATRIX_MQR4_STATE_BYTES);
    tiled.summaries = test_tensor(
        NPU_DTYPE_INT32, MQR4_V2_SUMMARY_L1,
        2u * NPU_MATRIX_MQR4_SUMMARY_BYTES,
        2u * NPU_MATRIX_MQR4_SUMMARY_BYTES);
    tiled.total_tiles = 2u;

    mqr4_test_put_u32(
        mqr4_test_l1, MQR4_V2_STATE_L1,
        NPU_MATRIX_MQR4_STATE_MAGIC);
    mqr4_test_put_u32(
        mqr4_test_l1, MQR4_V2_STATE_L1 + 4u,
        NPU_MATRIX_MQR4_DESC_VERSION_TILED);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 8u, 0u);
    mqr4_test_put_u32(
        mqr4_test_l1, MQR4_V2_STATE_L1 + 12u,
        2u);
    mqr4_test_put_u32(
        mqr4_test_l1, MQR4_V2_STATE_L1 + 20u,
        QWEN25_MQR4_FIXTURE_CLIPPING_BITS);
    prep.rows = 1u;
    prep.length = QWEN25_MQR4_FIXTURE_K;
    prep.valid_length = QWEN25_MQR4_FIXTURE_K;
    prep.function = NPU_FUNC_DYNAMIC_A8;
    prep.round_mode = NPU_ROUND_NEAREST_EVEN;
    prep.overflow_mode = NPU_OVERFLOW_SATURATE;
    prep.src0 = golden.source;
    prep.src1 = tiled.state;
    prep.dst = tiled.activation_codes;
    TEST_CHECK_STATUS(
        npu_complex_execute(
            &mqr4_test_model, NPU_COMPLEX_DYNAMIC_A8,
            &prep, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == QWEN25_MQR4_FIXTURE_K);
    tiled.phase = NPU_MATRIX_MQR4_PHASE_PREP;
    tiled.tile_column_base = 0u;
    tiled.tile_columns = 16u;
    tiled.first_tile = 1u;
    tiled.last_tile = 0u;
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &tiled, &trace, &progress),
        NPU_STATUS_BAD_DESC);

    for (tile = 0u; tile < 2u; tile++) {
        uint32_t tile_columns = tile == 0u ? 16u : 1u;

        mqr4_test_stage_fixed_tile(tile, tile_columns, compact);
        tiled.weights.region_bytes = 2u * 1024u;
        tiled.profile_region_bytes = NPU_MATRIX_MQR4_HEADER_BYTES +
            2u * (compact != 0u
                ? ((tile_columns + 1u) / 2u) * 8u
                : tile_columns * NPU_MATRIX_MQR4_ENTRY_BYTES);
        tiled.output.region_bytes = (uint64_t)tile_columns * 2u;
        tiled.common_shifts.region_bytes = tile_columns;
        tiled.wide_accumulators.region_bytes =
            (uint64_t)tile_columns * wide_bytes;
        tiled.phase = NPU_MATRIX_MQR4_PHASE_ACCUM;
        tiled.tile_column_base = tile * 16u;
        tiled.tile_columns = tile_columns;
        tiled.first_tile = (uint8_t)(tile == 0u);
        tiled.last_tile = (uint8_t)(tile == 1u);
        TEST_CHECK_STATUS(
            npu_matrix_mqr4_tiled_execute(
                &mqr4_test_model, &tiled, &trace, &progress),
            NPU_STATUS_SUCCESS);
        (void)memcpy(&mqr4_test_ddr[MQR4_WIDE_DDR +
                                    (uint64_t)tile * 16u *
                                        wide_bytes],
                     &mqr4_test_l1[MQR4_V2_WIDE_L1],
                     (size_t)tile_columns * wide_bytes);
        (void)memcpy(&mqr4_test_ddr[MQR4_SHIFT_DDR + tile * 16u],
                     &mqr4_test_l1[MQR4_V2_SHIFT_L1], tile_columns);
    }
    tiled.phase = NPU_MATRIX_MQR4_PHASE_REDUCE;
    tiled.tile_column_base = 0u;
    tiled.tile_columns = 16u;
    tiled.first_tile = 1u;
    tiled.last_tile = 1u;
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &tiled, &trace, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(trace.output_shift >= minimum_output_shift);
    {
        mqr4_test_float_bits_t reduced_scale;

        reduced_scale.value = trace.output_scale;
        mqr4_test_put_u32(
            mqr4_test_l1, MQR4_V2_STATE_L1 + 60u,
            reduced_scale.bits | 1u);
        tiled.phase = NPU_MATRIX_MQR4_PHASE_FINAL;
        tiled.tile_column_base = 0u;
        tiled.tile_columns = 16u;
        tiled.first_tile = 1u;
        tiled.last_tile = 0u;
        TEST_CHECK_STATUS(
            npu_matrix_mqr4_tiled_execute(
                &mqr4_test_model, &tiled, &trace, &progress),
            NPU_STATUS_BAD_DESC);
        mqr4_test_put_u32(
            mqr4_test_l1, MQR4_V2_STATE_L1 + 60u,
            reduced_scale.bits);
    }
    for (tile = 0u; tile < 2u; tile++) {
        uint32_t tile_columns = tile == 0u ? 16u : 1u;

        mqr4_test_stage_fixed_tile(tile, tile_columns, compact);
        (void)memcpy(&mqr4_test_l1[MQR4_V2_WIDE_L1],
                     &mqr4_test_ddr[MQR4_WIDE_DDR +
                                    (uint64_t)tile * 16u *
                                        wide_bytes],
                     (size_t)tile_columns * wide_bytes);
        (void)memcpy(&mqr4_test_l1[MQR4_V2_SHIFT_L1],
                     &mqr4_test_ddr[MQR4_SHIFT_DDR + tile * 16u],
                     tile_columns);
        tiled.weights.region_bytes = 2u * 1024u;
        tiled.profile_region_bytes = NPU_MATRIX_MQR4_HEADER_BYTES +
            2u * tile_columns * (compact != 0u
                ? NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES
                : NPU_MATRIX_MQR4_ENTRY_BYTES);
        tiled.output.region_bytes = (uint64_t)tile_columns * 2u;
        tiled.common_shifts.region_bytes = tile_columns;
        tiled.wide_accumulators.region_bytes =
            (uint64_t)tile_columns * wide_bytes;
        tiled.phase = NPU_MATRIX_MQR4_PHASE_FINAL;
        tiled.tile_column_base = tile * 16u;
        tiled.tile_columns = tile_columns;
        tiled.first_tile = (uint8_t)(tile == 0u);
        tiled.last_tile = (uint8_t)(tile == 1u);
        TEST_CHECK_STATUS(
            npu_matrix_mqr4_tiled_execute(
                &mqr4_test_model, &tiled, &trace, &progress),
            NPU_STATUS_SUCCESS);
        for (column = 0u; column < tile_columns; column++) {
            TEST_CHECK((int16_t)mqr4_test_get_i16(
                mqr4_test_l1,
                MQR4_V2_OUTPUT_L1 + (uint64_t)column * 2u) ==
                expected[tile * 16u + column]);
        }
    }
    TEST_CHECK(mqr4_test_get_u32(
                   mqr4_test_l1, MQR4_V2_STATE_L1 + 56u) == 2u);
    TEST_CHECK(mqr4_test_l1[MQR4_V2_STATE_L1 + 29u] != 0u);
    {
        uint64_t previous_saturation = mqr4_test_model.perf.int_saturate_count;
        uint8_t saved_output_shift = mqr4_test_l1[MQR4_V2_STATE_L1 + 30u];
        uint32_t saved_output_scale = mqr4_test_get_u32(
            mqr4_test_l1, MQR4_V2_STATE_L1 + 60u);
        uint8_t row_shift = mqr4_test_l1[MQR4_V2_STATE_L1 + 29u];
        uint8_t activation_shift = mqr4_test_l1[MQR4_V2_STATE_L1 + 28u];
        mqr4_test_float_bits_t scale;
        /* Force a legal FINAL output narrowing; internal arithmetic still fits. */
        scale.value = ldexpf(1.0f, 1 - (int)row_shift - (int)activation_shift);
        mqr4_test_l1[MQR4_V2_STATE_L1 + 30u] = 1u;
        mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 60u, scale.bits);
        mqr4_test_l1[MQR4_V2_SHIFT_L1] = row_shift;
        npu_numeric_clear(&mqr4_test_model.numeric, 7u);
        mqr4_test_model.numeric_command_id = 0x55u;
        for (column = 0u; column < 2u; column++) {
            mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 56u, 1u);
            mqr4_test_put_u64(mqr4_test_l1, MQR4_V2_WIDE_L1,
                column == 0u ? UINT64_C(2147483647) : UINT64_C(0xffffffff80000000));
            if (compact == 0u)
                mqr4_test_put_u64(mqr4_test_l1, MQR4_V2_WIDE_L1 + 8u,
                    column == 0u ? 0u : UINT64_MAX);
            TEST_CHECK_STATUS(npu_matrix_mqr4_tiled_execute(
                &mqr4_test_model, &tiled, &trace, &progress), NPU_STATUS_SUCCESS);
            TEST_CHECK(progress == 1u);
            TEST_CHECK(mqr4_test_get_i16(mqr4_test_l1, MQR4_V2_OUTPUT_L1) ==
                (column == 0u ? 32767 : -32768));
        }
        TEST_CHECK(mqr4_test_model.numeric.status == NPU_NUMERIC_SATURATION);
        TEST_CHECK(mqr4_test_model.numeric.count[0] == 2u);
        TEST_CHECK(mqr4_test_model.numeric.first_command[0] == 0x2055u);
        TEST_CHECK(mqr4_test_model.perf.int_saturate_count == previous_saturation + 2u);
        /* Even the 128-bit compatibility image must obey RTL's signed64 domain. */
        mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 56u, 1u);
        mqr4_test_put_u64(mqr4_test_l1, MQR4_V2_WIDE_L1, INT64_MAX);
        if (compact == 0u) mqr4_test_put_u64(mqr4_test_l1, MQR4_V2_WIDE_L1 + 8u, 0u);
        mqr4_test_l1[MQR4_V2_SHIFT_L1] = (uint8_t)(row_shift - 1u);
        TEST_CHECK_STATUS(npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &tiled, &trace, &progress), NPU_STATUS_NUMERIC_EXCEPTION);
        TEST_CHECK(mqr4_test_model.numeric.count[1] == 1u);
        TEST_CHECK(mqr4_test_model.numeric.first_command[1] == 0x2055u);
        mqr4_test_stage_fixed_tile(1u, 1u, compact);
        tiled.phase = NPU_MATRIX_MQR4_PHASE_ACCUM;
        tiled.profile_region_bytes = 80u;
        mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 64u,
            mqr4_test_get_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 64u) |
                (compact != 0u ? (1u << 23u) : 1u));
        TEST_CHECK_STATUS(npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &tiled, &trace, &progress), NPU_STATUS_BAD_DESC);
        TEST_CHECK(mqr4_test_model.numeric.count[2] == 1u);
        TEST_CHECK(mqr4_test_model.numeric.first_command[2] == 0x2055u);
        mqr4_test_model.numeric_command_id = 0u;
        mqr4_test_l1[MQR4_V2_STATE_L1 + 30u] = saved_output_shift;
        mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 60u, saved_output_scale);
    }
    return 0;
}

static int mqr4_test_batch_rows_match_independent_rows(void)
{
    npu_matrix_mqr4_desc_t golden;
    npu_matrix_mqr4_desc_t batch;
    npu_matrix_mqr4_trace_t trace;
    npu_complex_desc_t dynamic = {0};
    enum { BATCH_ROWS = 4 };
    int16_t expected[BATCH_ROWS][QWEN25_MQR4_FIXTURE_N];
    uint32_t row;
    uint32_t group;
    uint32_t column;
    uint64_t progress;
    uint64_t profile_bytes;
    const uint32_t source_stride = QWEN25_MQR4_FIXTURE_K * 4u;
    const uint32_t code_stride = (QWEN25_MQR4_FIXTURE_K + 7u) & ~7u;
    const uint32_t output_stride =
        (QWEN25_MQR4_FIXTURE_N * 2u + 7u) & ~7u;
    const uint32_t shift_stride =
        (QWEN25_MQR4_FIXTURE_N + 7u) & ~7u;
    const uint32_t wide_stride =
        QWEN25_MQR4_FIXTURE_N * NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES;
    const uint32_t summary_stride = NPU_MATRIX_MQR4_SUMMARY_BYTES;

    mqr4_test_build_fixture();
    mqr4_test_put_u32(mqr4_test_ddr, MQR4_PROFILE_DDR + 20u, 0u);
    golden = mqr4_test_desc();
    golden.bias_addr = 0u;
    golden.bias_region_bytes = 0u;
    golden.source.region_bytes = source_stride;
    for (row = 1u; row < BATCH_ROWS; row++) {
        for (column = 0u; column < QWEN25_MQR4_FIXTURE_K; column++) {
            mqr4_test_float_bits_t word;
            word.bits = mqr4_test_get_u32(
                mqr4_test_l1, MQR4_SOURCE_L1 + (uint64_t)column * 4u);
            word.value *= (column % 2u == 0u ? 1.75f : -0.625f) * (float)row;
            mqr4_test_put_u32(mqr4_test_l1,
                MQR4_SOURCE_L1 + (uint64_t)row * source_stride +
                    (uint64_t)column * 4u, word.bits);
        }
    }
    for (row = 0u; row < BATCH_ROWS; row++) {
        npu_matrix_mqr4_desc_t reference = golden;

        reference.source.addr += (uint64_t)row * source_stride;
        reference.output.addr = MQR4_OUTPUT_L1 + (uint64_t)row * output_stride;
        reference.output.region_bytes = output_stride;
        reference.rows = 1u;
        TEST_CHECK_STATUS(
            npu_matrix_mqr4_wide_dynamic_execute(
                &mqr4_test_model, &reference, &trace, &progress),
            NPU_STATUS_SUCCESS);
        for (column = 0u; column < QWEN25_MQR4_FIXTURE_N; column++) {
            expected[row][column] = (int16_t)mqr4_test_get_i16(
                mqr4_test_l1, reference.output.addr + (uint64_t)column * 2u);
        }
    }

    batch = golden;
    batch.descriptor_version =
        NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH;
    batch.rows = BATCH_ROWS;
    batch.source.region_bytes = (uint64_t)BATCH_ROWS * source_stride;
    batch.activation_codes = test_tensor(
        NPU_DTYPE_INT8, MQR4_ACTIVATION_L1,
        (uint64_t)BATCH_ROWS * code_stride, (uint64_t)BATCH_ROWS * code_stride);
    batch.weights = test_tensor(
        NPU_DTYPE_INT4, MQR4_V2_WEIGHT_L1, 2u * 1024u, 2u * 1024u);
    batch.output = test_tensor(
        NPU_DTYPE_INT16, MQR4_V2_OUTPUT_L1,
        (uint64_t)BATCH_ROWS * output_stride, (uint64_t)BATCH_ROWS * output_stride);
    batch.common_shifts = test_tensor(
        NPU_DTYPE_INT8, MQR4_V2_SHIFT_L1,
        (uint64_t)BATCH_ROWS * shift_stride,
        (uint64_t)BATCH_ROWS * shift_stride);
    batch.wide_accumulators = test_tensor(
        NPU_DTYPE_INT32, MQR4_V2_WIDE_L1,
        (uint64_t)BATCH_ROWS * wide_stride, (uint64_t)BATCH_ROWS * wide_stride);
    batch.profile_space = NPU_SPACE_L1;
    batch.profile_addr = MQR4_V2_PROFILE_L1;
    batch.bias_space = NPU_SPACE_L1;
    batch.bias_addr = 0u;
    batch.bias_region_bytes = 0u;
    profile_bytes = NPU_MATRIX_MQR4_HEADER_BYTES +
        2u * QWEN25_MQR4_FIXTURE_N * NPU_MATRIX_MQR4_ENTRY_BYTES;
    batch.profile_region_bytes = profile_bytes;
    batch.state = test_tensor(
        NPU_DTYPE_INT8, MQR4_V2_STATE_L1,
        (uint64_t)BATCH_ROWS * NPU_MATRIX_MQR4_STATE_BYTES,
        (uint64_t)BATCH_ROWS * NPU_MATRIX_MQR4_STATE_BYTES);
    batch.summaries = test_tensor(
        NPU_DTYPE_INT32, MQR4_V2_SUMMARY_L1,
        (uint64_t)BATCH_ROWS * summary_stride, (uint64_t)BATCH_ROWS * summary_stride);
    batch.output_scale_space = NPU_SPACE_L1;
    batch.output_scale_addr = MQR4_V2_SCALE_L1;
    batch.output_scale_region_bytes = BATCH_ROWS * 4u;
    batch.tile_column_base = 0u;
    batch.tile_columns = QWEN25_MQR4_FIXTURE_N;
    batch.total_tiles = 1u;

    (void)memcpy(&mqr4_test_l1[MQR4_V2_WEIGHT_L1],
                 &mqr4_test_ddr[MQR4_WEIGHT_DDR], 2u * 1024u);
    test_clear_bytes(&mqr4_test_l1[MQR4_V2_PROFILE_L1], profile_bytes);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1,
                      NPU_MATRIX_MQR4_MAGIC);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 4u,
                      NPU_MATRIX_MQR4_FIXED_PROFILE_VERSION);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 8u,
                      NPU_MATRIX_MQR4_GROUP_SIZE);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 12u, 2u);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 16u,
                      QWEN25_MQR4_FIXTURE_N);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 20u, 0u);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_PROFILE_L1 + 28u,
                      NPU_MATRIX_MQR4_ENTRY_BYTES);
    for (group = 0u; group < 2u; group++) {
        for (column = 0u; column < QWEN25_MQR4_FIXTURE_N; column++) {
            uint64_t source_entry = MQR4_PROFILE_DDR +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                ((uint64_t)group * QWEN25_MQR4_FIXTURE_N + column) *
                    NPU_MATRIX_MQR4_ENTRY_BYTES;
            uint64_t target_entry = MQR4_V2_PROFILE_L1 +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                ((uint64_t)group * QWEN25_MQR4_FIXTURE_N + column) *
                    NPU_MATRIX_MQR4_ENTRY_BYTES;
            mqr4_test_float_bits_t scale;
            int32_t multiplier;
            uint8_t shift;

            scale.bits = mqr4_test_get_u32(mqr4_test_ddr, source_entry);
            mqr4_test_fixed_point(scale.value, &multiplier, &shift);
            mqr4_test_put_u32(
                mqr4_test_l1, target_entry, (uint32_t)multiplier);
            mqr4_test_l1[target_entry + 4u] = shift;
            mqr4_test_l1[target_entry + 5u] =
                mqr4_test_ddr[source_entry + 4u];
        }
    }

    for (row = 0u; row < BATCH_ROWS; row++) {
        uint64_t state_addr = batch.state.addr +
            (uint64_t)row * NPU_MATRIX_MQR4_STATE_BYTES;
        npu_tensor_t state = batch.state;

        state.addr = state_addr;
        state.region_bytes = NPU_MATRIX_MQR4_STATE_BYTES;
        mqr4_test_put_u32(
            mqr4_test_l1, state_addr, NPU_MATRIX_MQR4_STATE_MAGIC);
        mqr4_test_put_u32(
            mqr4_test_l1, state_addr + 4u,
            NPU_MATRIX_MQR4_DESC_VERSION_TILED);
        mqr4_test_put_u32(mqr4_test_l1, state_addr + 8u, 0u);
        mqr4_test_put_u32(mqr4_test_l1, state_addr + 12u, 1u);
        mqr4_test_put_u32(
            mqr4_test_l1, state_addr + 20u,
            QWEN25_MQR4_FIXTURE_CLIPPING_BITS);
        dynamic.rows = 1u;
        dynamic.length = QWEN25_MQR4_FIXTURE_K;
        dynamic.valid_length = QWEN25_MQR4_FIXTURE_K;
        dynamic.function = NPU_FUNC_DYNAMIC_A8;
        dynamic.round_mode = NPU_ROUND_NEAREST_EVEN;
        dynamic.overflow_mode = NPU_OVERFLOW_SATURATE;
        dynamic.src0 = batch.source;
        dynamic.src0.addr += (uint64_t)row * source_stride;
        dynamic.src0.region_bytes = source_stride;
        dynamic.src1 = state;
        dynamic.dst = batch.activation_codes;
        dynamic.dst.addr += (uint64_t)row * code_stride;
        dynamic.dst.region_bytes = code_stride;
        TEST_CHECK_STATUS(
            npu_complex_execute(
                &mqr4_test_model, NPU_COMPLEX_DYNAMIC_A8,
                &dynamic, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == QWEN25_MQR4_FIXTURE_K);
    }

    batch.phase = NPU_MATRIX_MQR4_PHASE_ACCUM;
    batch.first_tile = 1u;
    batch.last_tile = 1u;
    batch.output.region_bytes = 128u;
    batch.common_shifts.region_bytes = BATCH_ROWS * shift_stride;
    batch.wide_accumulators.region_bytes = BATCH_ROWS * wide_stride;
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &batch, &trace, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == BATCH_ROWS * QWEN25_MQR4_FIXTURE_N);

    batch.phase = NPU_MATRIX_MQR4_PHASE_REDUCE;
    batch.first_tile = 1u;
    batch.last_tile = 1u;
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &batch, &trace, &progress),
        NPU_STATUS_SUCCESS);
    batch.phase = NPU_MATRIX_MQR4_PHASE_FINAL;
    batch.first_tile = 1u;
    batch.last_tile = 1u;
    batch.output.region_bytes = (uint64_t)BATCH_ROWS * output_stride;
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &batch, &trace, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == BATCH_ROWS * QWEN25_MQR4_FIXTURE_N);
    for (row = 0u; row < BATCH_ROWS; row++) {
        for (column = 0u; column < QWEN25_MQR4_FIXTURE_N; column++) {
            TEST_CHECK(mqr4_test_get_i16(
                mqr4_test_l1, batch.output.addr +
                    (uint64_t)row * output_stride + (uint64_t)column * 2u) ==
                expected[row][column]);
        }
    }
    /* A descriptor points at tile-local column 16, not the start of N=19.
     * Preserve the preceding test's exact raw values and row scales while
     * changing row strides, so a whole-row region check cannot pass by luck. */
    {
        npu_matrix_mqr4_desc_t tail = batch;
        const uint32_t tail_wide = 0x51000u, tail_shift = 0x52000u;
        const uint32_t tail_output = 0x53000u, tail_state = 0x50000u;
        tail.n = 19u;
        tail.tile_column_base = 16u;
        tail.total_tiles = 2u;
        tail.first_tile = 0u;
        tail.last_tile = 1u;
        tail.wide_accumulators.addr = tail_wide;
        tail.wide_accumulators.region_bytes = 480u;
        tail.common_shifts.addr = tail_shift;
        tail.common_shifts.region_bytes = 75u;
        tail.output.addr = tail_output;
        tail.output.region_bytes = 126u;
        tail.state.addr = tail_state;
        tail.summaries.addr = 0x54000u;
        tail.summaries.region_bytes = BATCH_ROWS * 64u;
        (void)memset(mqr4_test_l1 + tail_output, 0xa5, 160u);
        for (row = 0u; row < BATCH_ROWS; row++) {
            (void)memcpy(mqr4_test_l1 + tail_state + row * 64u,
                         mqr4_test_l1 + batch.state.addr + row * 64u, 64u);
            mqr4_test_put_u32(mqr4_test_l1, tail_state + row * 64u + 12u, 2u);
            mqr4_test_put_u32(mqr4_test_l1, tail_state + row * 64u + 48u, 2u);
            mqr4_test_put_u32(mqr4_test_l1, tail_state + row * 64u + 52u, 2u);
            mqr4_test_put_u32(mqr4_test_l1, tail_state + row * 64u + 56u, 1u);
            (void)memcpy(mqr4_test_l1 + tail_wide + row * 152u,
                         mqr4_test_l1 + batch.wide_accumulators.addr + row * wide_stride,
                         QWEN25_MQR4_FIXTURE_N * 8u);
            (void)memcpy(mqr4_test_l1 + tail_shift + row * 24u,
                         mqr4_test_l1 + batch.common_shifts.addr + row * shift_stride,
                         QWEN25_MQR4_FIXTURE_N);
        }
        tail.wide_accumulators.region_bytes--;
        TEST_CHECK_STATUS(npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &tail, &trace, &progress), NPU_STATUS_BAD_DESC);
        tail.wide_accumulators.region_bytes++;
        TEST_CHECK_STATUS(npu_matrix_mqr4_tiled_execute(
            &mqr4_test_model, &tail, &trace, &progress), NPU_STATUS_SUCCESS);
        for (row = 0u; row < BATCH_ROWS; row++) {
            for (column = 0u; column < QWEN25_MQR4_FIXTURE_N; column++)
                TEST_CHECK(mqr4_test_get_i16(mqr4_test_l1,
                    tail_output + row * 40u + column * 2u) == expected[row][column]);
            TEST_CHECK(mqr4_test_l1[tail_output + row * 40u + 6u] == 0xa5u);
        }
    }
    return 0;
}

static npu_matrix_mqr4_desc_t mqr4_test_desc(void)
{
    npu_matrix_mqr4_desc_t desc = {0};

    desc.rows = 1u;
    desc.n = QWEN25_MQR4_FIXTURE_N;
    desc.k = QWEN25_MQR4_FIXTURE_K;
    desc.source = test_tensor(
        NPU_DTYPE_INT32, MQR4_SOURCE_L1,
        (uint64_t)QWEN25_MQR4_FIXTURE_K * 4u,
        QWEN25_MQR4_FIXTURE_K * 4u);
    desc.weights = test_tensor(NPU_DTYPE_INT4, MQR4_WEIGHT_DDR, 2048u, 0u);
    desc.weights.space = NPU_SPACE_DDR;
    desc.output = test_tensor(
        NPU_DTYPE_INT16, MQR4_OUTPUT_L1,
        QWEN25_MQR4_FIXTURE_N * 2u,
        QWEN25_MQR4_FIXTURE_N * 2u);
    desc.activation_codes = test_tensor(
        NPU_DTYPE_INT8, MQR4_ACTIVATION_L1,
        QWEN25_MQR4_FIXTURE_K, QWEN25_MQR4_FIXTURE_K);
    desc.common_shifts = test_tensor(
        NPU_DTYPE_INT8, MQR4_SHIFT_L1,
        QWEN25_MQR4_FIXTURE_N, QWEN25_MQR4_FIXTURE_N);
    desc.wide_accumulators = test_tensor(
        NPU_DTYPE_INT32, MQR4_WIDE_DDR,
        QWEN25_MQR4_FIXTURE_N * NPU_MATRIX_MQR4_WIDE_BYTES,
        QWEN25_MQR4_FIXTURE_N * NPU_MATRIX_MQR4_WIDE_BYTES);
    desc.wide_accumulators.space = NPU_SPACE_DDR;
    desc.profile_space = NPU_SPACE_DDR;
    desc.profile_addr = MQR4_PROFILE_DDR;
    desc.profile_region_bytes = NPU_MATRIX_MQR4_HEADER_BYTES +
        2u * QWEN25_MQR4_FIXTURE_N * NPU_MATRIX_MQR4_ENTRY_BYTES;
    desc.bias_space = NPU_SPACE_DDR;
    desc.bias_addr = MQR4_BIAS_DDR;
    desc.bias_region_bytes = QWEN25_MQR4_FIXTURE_N * 4u;
    desc.output_scale_space = NPU_SPACE_L1;
    desc.output_scale_addr = MQR4_OUTPUT_SCALE_L1;
    desc.output_scale_region_bytes = 4u;
    return desc;
}

static int mqr4_test_matches_cpu_v11(void)
{
    npu_matrix_mqr4_desc_t desc = mqr4_test_desc();
    npu_matrix_mqr4_trace_t trace;
    uint64_t progress;
    uint32_t index;

    TEST_CHECK_STATUS(
        npu_matrix_mqr4_wide_dynamic_execute(
            &mqr4_test_model, &desc, &trace, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == QWEN25_MQR4_FIXTURE_N);
    TEST_CHECK(trace.activation_scale ==
               QWEN25_MQR4_FIXTURE_ACTIVATION_SCALE);
    TEST_CHECK(trace.row_shift == QWEN25_MQR4_FIXTURE_ROW_SHIFT);
    TEST_CHECK(trace.output_shift == QWEN25_MQR4_FIXTURE_OUTPUT_SHIFT);
    TEST_CHECK(mqr4_test_get_u32(
        mqr4_test_l1, MQR4_OUTPUT_SCALE_L1) ==
        QWEN25_MQR4_FIXTURE_OUTPUT_SCALE_BITS);
    for (index = 0u; index < QWEN25_MQR4_FIXTURE_K; index++) {
        TEST_CHECK((int8_t)mqr4_test_l1[MQR4_ACTIVATION_L1 + index] ==
                   qwen25_mqr4_expected_activation[index]);
    }
    for (index = 0u; index < QWEN25_MQR4_FIXTURE_N; index++) {
        uint64_t address = MQR4_WIDE_DDR +
            (uint64_t)index * NPU_MATRIX_MQR4_WIDE_BYTES;

        TEST_CHECK(mqr4_test_l1[MQR4_SHIFT_L1 + index] ==
                   qwen25_mqr4_expected_common_shift[index]);
        TEST_CHECK(mqr4_test_get_u64(mqr4_test_ddr, address) ==
                   qwen25_mqr4_expected_wide_lo[index]);
        TEST_CHECK(mqr4_test_get_u64(mqr4_test_ddr, address + 8u) ==
                   qwen25_mqr4_expected_wide_hi[index]);
        TEST_CHECK(mqr4_test_get_i16(
            mqr4_test_l1, MQR4_OUTPUT_L1 + (uint64_t)index * 2u) ==
            qwen25_mqr4_expected_output[index]);
    }
    return 0;
}

static int mqr4_test_one_mib_boundary(void)
{
    npu_matrix_mqr4_desc_t desc = mqr4_test_desc();
    npu_matrix_mqr4_trace_t trace;
    uint64_t progress;

    desc.wide_accumulators.space = NPU_SPACE_L1;
    desc.wide_accumulators.addr = MQR4_TEST_L1_BYTES -
        QWEN25_MQR4_FIXTURE_N * NPU_MATRIX_MQR4_WIDE_BYTES;
    desc.output.space = NPU_SPACE_DDR;
    desc.output.addr = MQR4_OUTPUT_DDR;
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_wide_dynamic_execute(
            &mqr4_test_model, &desc, &trace, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(mqr4_test_get_i16(
        mqr4_test_ddr, MQR4_OUTPUT_DDR) ==
        qwen25_mqr4_expected_output[0]);
    desc.wide_accumulators.addr++;
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_wide_dynamic_execute(
            &mqr4_test_model, &desc, &trace, &progress),
        NPU_STATUS_ADDR_FAULT);
    return 0;
}

static int mqr4_test_static_descriptor(void)
{
    uint8_t command[NPU_WIRE_CMD_BYTES] = {0};
    uint8_t wire[NPU_WIRE_MATRIX_DESC_BYTES] = {0};
    npu_wire_limits_t limits;
    npu_wire_meta_t meta;
    npu_task_request_t request;
    npu_task_result_t result;
    uint64_t start_cycle;
    uint32_t tile_columns;
    uint64_t high =
        (UINT64_C(2) << 16u) |
        (UINT64_C(0xff) << 24u) |
        (UINT64_C(0xff) << 32u) |
        (UINT64_C(0xff) << 40u) |
        (UINT64_C(7) << 48u) |
        (UINT64_C(48) << 58u);

    mqr4_test_put_u64(command, 0u, UINT64_C(0x4000));
    mqr4_test_put_u64(command, 8u, high);
    wire[0] = 1u;
    wire[1] = (uint8_t)NPU_ENGINE_MATRIX;
    wire[2] = 0u;
    wire[3] = 1u;
    mqr4_test_put_u32(wire, 0x04u, 0x26u);
    mqr4_test_put_u64(wire, 0x08u, MQR4_SOURCE_L1);
    mqr4_test_put_u64(wire, 0x10u, MQR4_WEIGHT_DDR);
    mqr4_test_put_u64(wire, 0x18u, MQR4_PROFILE_DDR);
    mqr4_test_put_u64(wire, 0x20u, MQR4_OUTPUT_L1);
    mqr4_test_put_u64(wire, 0x28u, MQR4_ACTIVATION_L1);
    mqr4_test_put_u64(wire, 0x30u, MQR4_WIDE_DDR);
    mqr4_test_put_u32(wire, 0x38u, 0x10c2u);
    mqr4_test_put_u32(wire, 0x3cu, 0x1234u);
    mqr4_test_put_u32(wire, 0x40u, 1u);
    mqr4_test_put_u32(wire, 0x44u, QWEN25_MQR4_FIXTURE_N);
    mqr4_test_put_u32(wire, 0x48u, QWEN25_MQR4_FIXTURE_K);
    mqr4_test_put_u32(wire, 0x54u, QWEN25_MQR4_FIXTURE_N);
    mqr4_test_put_u64(wire, 0x60u,
                      QWEN25_MQR4_FIXTURE_K * 4u);
    mqr4_test_put_u64(wire, 0x68u, 2048u);
    mqr4_test_put_u64(
        wire, 0x70u, NPU_MATRIX_MQR4_HEADER_BYTES +
        2u * QWEN25_MQR4_FIXTURE_N * NPU_MATRIX_MQR4_ENTRY_BYTES);
    mqr4_test_put_u64(wire, 0x78u,
                      QWEN25_MQR4_FIXTURE_N * 2u);
    mqr4_test_put_u64(wire, 0x80u, QWEN25_MQR4_FIXTURE_K);
    mqr4_test_put_u64(
        wire, 0x88u,
        QWEN25_MQR4_FIXTURE_N * NPU_MATRIX_MQR4_WIDE_BYTES);
    mqr4_test_put_u64(wire, 0x90u, MQR4_SHIFT_L1);
    mqr4_test_put_u64(wire, 0x98u, MQR4_BIAS_DDR);
    mqr4_test_put_u64(wire, 0xa0u, MQR4_OUTPUT_SCALE_L1);
    mqr4_test_put_u32(wire, 0xa8u, QWEN25_MQR4_FIXTURE_N);
    mqr4_test_put_u32(wire, 0xacu,
                      QWEN25_MQR4_FIXTURE_N * 4u);
    mqr4_test_put_u32(wire, 0xb0u, 4u);
    mqr4_test_put_u32(wire, 0xb4u, 2u);

    npu_wire_limits_reference(&limits);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            command, sizeof(command), wire, sizeof(wire),
            &limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.cmd.inline_format == 0u);
    TEST_CHECK(request.cmd.compact_format == 1u);
    TEST_CHECK(request.cmd.opcode == NPU_MATRIX_MQR4_GEMM);
    TEST_CHECK(request.cmd.desc_addr == UINT64_C(0x4000));
    TEST_CHECK(request.desc.matrix_mqr4.n == QWEN25_MQR4_FIXTURE_N);
    TEST_CHECK(request.desc.matrix_mqr4.weights.space == NPU_SPACE_DDR);
    TEST_CHECK(request.desc.matrix_mqr4.source.space == NPU_SPACE_L1);
    TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) == 258u);
    request.desc.matrix_mqr4.descriptor_version =
        NPU_MATRIX_MQR4_DESC_VERSION_TILED;
    request.desc.matrix_mqr4.tile_columns = QWEN25_MQR4_FIXTURE_N;
    request.desc.matrix_mqr4.total_tiles = 1u;
    request.desc.matrix_mqr4.phase = NPU_MATRIX_MQR4_PHASE_ACCUM;
    TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) == 91u);
    request.desc.matrix_mqr4.phase = NPU_MATRIX_MQR4_PHASE_REDUCE;
    TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) == 56u);
    request.desc.matrix_mqr4.phase = NPU_MATRIX_MQR4_PHASE_FINAL;
    TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) == 107u);
    for (tile_columns = 1u; tile_columns <= 16u; tile_columns++) {
        uint64_t physical_batches = (tile_columns + 3u) / 4u;
        uint64_t scale_batches = tile_columns;
        uint64_t dot_cycles = 16u * physical_batches;
        uint64_t scale_cycles = scale_batches + 9u;
        request.desc.matrix_mqr4.tile_columns = tile_columns;
        request.desc.matrix_mqr4.phase = NPU_MATRIX_MQR4_PHASE_ACCUM;
        TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) ==
                   dot_cycles + scale_cycles +
                   (dot_cycles > scale_cycles ? dot_cycles : scale_cycles) +
                   47u);
        request.desc.matrix_mqr4.phase = NPU_MATRIX_MQR4_PHASE_FINAL;
        TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) ==
                   21u * scale_batches + 44u);
    }
    request.desc.matrix_mqr4.tile_columns = QWEN25_MQR4_FIXTURE_N;
    request.desc.matrix_mqr4.descriptor_version = 1u;
    request.desc.matrix_mqr4.phase = 0u;
    (void)memcpy(mqr4_test_ddr + 0x4000u, wire, sizeof(wire));
    start_cycle = mqr4_test_model.cycle;
    TEST_CHECK_STATUS(
        npu_model_submit_wire(
            &mqr4_test_model, UINT64_C(0x4000), high),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_model_execute_mqr4_functional(
            &mqr4_test_model, 7u, &result),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(result.status == NPU_STATUS_SUCCESS);
    TEST_CHECK(result.progress == QWEN25_MQR4_FIXTURE_N);
    TEST_CHECK(result.end_cycle - result.start_cycle == 258u);
    TEST_CHECK(mqr4_test_model.cycle - start_cycle == 258u);
    TEST_CHECK(npu_model_idle(&mqr4_test_model));
    wire[0x58u] = 1u;
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            command, sizeof(command), wire, sizeof(wire),
            &limits, &request, &meta),
        NPU_STATUS_BAD_SHAPE);
    return 0;
}

static int mqr4_test_continuation_command(void)
{
    uint8_t wire[NPU_WIRE_MATRIX_DESC_BYTES] = {0};
    uint64_t first_high;
    uint64_t continue_low;
    uint64_t continue_high;
    uint64_t inline_low;
    uint64_t inline_high;
    npu_task_slot_t *first = (npu_task_slot_t *)0;
    npu_task_slot_t *second = (npu_task_slot_t *)0;
    npu_task_slot_t *inline_task = (npu_task_slot_t *)0;
    uint32_t index;

    npu_model_reset(&mqr4_test_model);
    wire[0] = NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE;
    wire[1] = (uint8_t)NPU_ENGINE_MATRIX;
    wire[2] = 0u;
    wire[3] = 1u;
    mqr4_test_put_u64(wire, 0x08u, MQR4_SOURCE_L1);
    mqr4_test_put_u64(wire, 0x10u, MQR4_V2_WEIGHT_L1);
    mqr4_test_put_u64(wire, 0x18u, MQR4_V2_PROFILE_L1);
    mqr4_test_put_u64(wire, 0x20u, MQR4_V2_OUTPUT_L1);
    mqr4_test_put_u64(wire, 0x28u, MQR4_ACTIVATION_L1);
    mqr4_test_put_u64(wire, 0x30u, MQR4_V2_WIDE_L1);
    mqr4_test_put_u32(wire, 0x38u, 0x10c2u);
    mqr4_test_put_u32(wire, 0x40u, 1u);
    mqr4_test_put_u32(wire, 0x44u, 32u);
    mqr4_test_put_u32(wire, 0x48u, 256u);
    mqr4_test_put_u32(wire, 0x50u, 0u);
    mqr4_test_put_u32(wire, 0x54u, 16u);
    mqr4_test_put_u32(wire, 0x58u, NPU_MATRIX_MQR4_PHASE_ACCUM);
    mqr4_test_put_u32(wire, 0x5cu, 1u);
    mqr4_test_put_u64(wire, 0x60u, 1024u);
    mqr4_test_put_u64(wire, 0x68u, 2048u);
    mqr4_test_put_u64(wire, 0x70u, 192u);
    mqr4_test_put_u64(wire, 0x78u, 128u);
    mqr4_test_put_u64(wire, 0x80u, 256u);
    mqr4_test_put_u64(wire, 0x88u, 128u);
    mqr4_test_put_u64(wire, 0x90u, MQR4_V2_SHIFT_L1);
    mqr4_test_put_u64(wire, 0xa0u, MQR4_V2_SCALE_L1);
    mqr4_test_put_u32(wire, 0xa8u, 16u);
    mqr4_test_put_u32(wire, 0xb0u, 4u);
    mqr4_test_put_u64(wire, 0xb8u, MQR4_V2_STATE_L1);
    mqr4_test_put_u32(wire, 0xc0u, NPU_MATRIX_MQR4_STATE_BYTES);
    mqr4_test_put_u32(wire, 0xc4u, 2u);
    mqr4_test_put_u64(wire, 0xc8u, MQR4_V2_SUMMARY_L1);
    mqr4_test_put_u32(wire, 0xd0u, 64u);
    mqr4_test_put_u32(wire, 0xd4u, NPU_MATRIX_MQR4_SUMMARY_BYTES);
    (void)memcpy(mqr4_test_ddr + 0x4000u, wire, sizeof(wire));

    first_high =
        (UINT64_C(2) << 16u) |
        (UINT64_C(0xff) << 24u) |
        (UINT64_C(0xff) << 32u) |
        (UINT64_C(0xff) << 40u) |
        (UINT64_C(31) << 48u) |
        (UINT64_C(48) << 58u);
    TEST_CHECK_STATUS(
        npu_model_submit_wire(&mqr4_test_model, UINT64_C(0x4000), first_high),
        NPU_STATUS_SUCCESS);

    continue_low = UINT64_C(0x18000) |
        (UINT64_C(0x19000) << 20u) |
        (UINT64_C(0x17000) << 40u) |
        ((UINT64_C(0x16000) & UINT64_C(0xf)) << 60u);
    continue_high =
        (UINT64_C(0x16000) >> 4u) |
        (UINT64_C(2) << 16u) |
        (UINT64_C(0xff) << 24u) |
        (UINT64_C(0xff) << 32u) |
        (UINT64_C(0xff) << 40u) |
        (UINT64_C(32) << 48u) |
        (UINT64_C(54) << 58u);
    TEST_CHECK_STATUS(
        npu_model_submit_wire(&mqr4_test_model, continue_low, continue_high),
        NPU_STATUS_SUCCESS);

    for (index = 0u; index < mqr4_test_model.config.task_entries; index++) {
        if (mqr4_test_model.tasks[index].state == NPU_TASK_FREE) {
            continue;
        }
        if (mqr4_test_model.tasks[index].request.cmd.command_id == 31u) {
            first = &mqr4_test_model.tasks[index];
        } else if (mqr4_test_model.tasks[index].request.cmd.command_id == 32u) {
            second = &mqr4_test_model.tasks[index];
        }
    }
    TEST_CHECK(first != (npu_task_slot_t *)0);
    TEST_CHECK(second != (npu_task_slot_t *)0);
    TEST_CHECK(second->request.cmd.inline_format == 1u);
    TEST_CHECK(second->request.desc.matrix_mqr4.tile_column_base == 16u);
    TEST_CHECK(second->request.desc.matrix_mqr4.tile_columns == 16u);
    TEST_CHECK(second->request.desc.matrix_mqr4.first_tile == 0u);
    TEST_CHECK(second->request.desc.matrix_mqr4.last_tile == 1u);
    TEST_CHECK(second->request.desc.matrix_mqr4.weights.addr == 0x18000u);
    TEST_CHECK(second->request.desc.matrix_mqr4.profile_addr == 0x19000u);
    TEST_CHECK(second->request.desc.matrix_mqr4.wide_accumulators.addr == 0x17000u);
    TEST_CHECK(second->request.desc.matrix_mqr4.output.addr == 0x16000u);
    TEST_CHECK(second->request.desc.matrix_mqr4.common_shifts.addr ==
               MQR4_V2_SHIFT_L1 + 16u);
    TEST_CHECK(first->estimated_cycles == second->estimated_cycles + 35u);

    /* Field 55 rebuilds REDUCE tile0 from the retained ACCUM template. */
    inline_low = UINT64_C(0x18000) |
        (UINT64_C(0x19000) << 20u) |
        (UINT64_C(0x17000) << 40u) |
        ((UINT64_C(0x16000) & UINT64_C(0xf)) << 60u);
    inline_high = (UINT64_C(0x16000) >> 4u) |
        (UINT64_C(2) << 18u) |
        (UINT64_C(0xff) << 24u) |
        (UINT64_C(0xff) << 32u) |
        (UINT64_C(0xff) << 40u) |
        (UINT64_C(33) << 48u) |
        (UINT64_C(55) << 58u);
    TEST_CHECK_STATUS(
        npu_model_submit_wire(&mqr4_test_model, inline_low, inline_high),
        NPU_STATUS_SUCCESS);
    for (index = 0u; index < mqr4_test_model.config.task_entries; index++) {
        if (mqr4_test_model.tasks[index].state != NPU_TASK_FREE &&
            mqr4_test_model.tasks[index].request.cmd.command_id == 33u) {
            inline_task = &mqr4_test_model.tasks[index];
        }
    }
    TEST_CHECK(inline_task != (npu_task_slot_t *)0);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.phase ==
               NPU_MATRIX_MQR4_PHASE_REDUCE);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.tile_column_base == 0u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.tile_columns == 16u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.first_tile == 1u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.last_tile == 1u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.weights.addr == 0x18000u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.profile_addr == 0x19000u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.wide_accumulators.addr ==
               0x17000u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.output.addr == 0x16000u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.common_shifts.addr ==
               MQR4_V2_SHIFT_L1);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.profile_region_bytes ==
               192u);
    TEST_CHECK(inline_task->request.desc.matrix_mqr4.output.region_bytes ==
               32u);

    npu_model_reset(&mqr4_test_model);
    TEST_CHECK_STATUS(
        npu_model_submit_wire(&mqr4_test_model, continue_low, continue_high),
        NPU_STATUS_BAD_DESC);
    return 0;
}

static int mqr4_test_dynamic_a8_descriptor(void)
{
    uint8_t command[NPU_WIRE_CMD_BYTES] = {0};
    uint8_t wire[NPU_WIRE_COMPLEX_DESC_BYTES] = {0};
    npu_wire_limits_t limits;
    npu_wire_meta_t meta;
    npu_task_request_t request;
    npu_task_result_t result;
    uint64_t progress = 0u;
    uint64_t high =
        (UINT64_C(2) << 16u) |
        (UINT64_C(0xff) << 24u) |
        (UINT64_C(0xff) << 32u) |
        (UINT64_C(0xff) << 40u) |
        (UINT64_C(9) << 48u) |
        (UINT64_C(50) << 58u);

    test_clear_bytes(&mqr4_test_l1[MQR4_V2_STATE_L1],
                     NPU_MATRIX_MQR4_STATE_BYTES);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1,
                      NPU_MATRIX_MQR4_STATE_MAGIC);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 4u,
                      NPU_MATRIX_MQR4_DESC_VERSION_TILED);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 12u, 2u);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 20u,
                      QWEN25_MQR4_FIXTURE_CLIPPING_BITS);
    mqr4_test_put_u64(command, 0u, UINT64_C(0x4400));
    mqr4_test_put_u64(command, 8u, high);
    wire[0] = 1u;
    wire[1] = (uint8_t)NPU_ENGINE_COMPLEX;
    wire[2] = 0u;
    wire[3] = 1u;
    mqr4_test_put_u64(wire, 0x08u, MQR4_SOURCE_L1);
    mqr4_test_put_u64(wire, 0x10u, MQR4_V2_STATE_L1);
    mqr4_test_put_u64(wire, 0x20u, MQR4_ACTIVATION_L1);
    mqr4_test_put_u32(wire, 0x38u, UINT32_C(0x00011046));
    mqr4_test_put_u32(wire, 0x3cu, UINT32_C(0x12345678));
    mqr4_test_put_u32(wire, 0x40u, 1u);
    mqr4_test_put_u32(wire, 0x44u, QWEN25_MQR4_FIXTURE_K);
    mqr4_test_put_u32(wire, 0x48u, QWEN25_MQR4_FIXTURE_K);
    mqr4_test_put_u32(wire, 0x4cu, NPU_FUNC_DYNAMIC_A8);
    mqr4_test_put_u32(wire, 0x50u,
                      ((QWEN25_MQR4_FIXTURE_K + 1u) / 2u) * 8u);
    mqr4_test_put_u32(wire, 0x54u, NPU_MATRIX_MQR4_STATE_BYTES);
    mqr4_test_put_u32(wire, 0x5cu,
                      ((QWEN25_MQR4_FIXTURE_K + 7u) / 8u) * 8u);

    npu_wire_limits_reference(&limits);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(command, sizeof(command), wire, sizeof(wire),
                             &limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.cmd.opcode == NPU_COMPLEX_DYNAMIC_A8);
    TEST_CHECK(request.desc.complex.function == NPU_FUNC_DYNAMIC_A8);
    /* 两遍 FP32 读取、packed A8 写回及固定控制开销；L1 返回拍数随硬件配置。 */
    TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) ==
               335u + mqr4_test_model.config.l1_read_latency);
    TEST_CHECK_STATUS(
        npu_complex_execute(&mqr4_test_model, request.cmd.opcode,
                            &request.desc.complex, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == QWEN25_MQR4_FIXTURE_K);
    TEST_CHECK(mqr4_test_get_u32(
                   mqr4_test_l1, MQR4_V2_STATE_L1) ==
               NPU_MATRIX_MQR4_STATE_MAGIC);
    TEST_CHECK(mqr4_test_get_u32(
                   mqr4_test_l1, MQR4_V2_STATE_L1 + 8u) ==
               NPU_MATRIX_MQR4_STATE_A8_READY);
    TEST_CHECK(mqr4_test_get_u32(
                   mqr4_test_l1, MQR4_V2_STATE_L1 + 12u) == 2u);
    TEST_CHECK(mqr4_test_get_u32(
                   mqr4_test_l1, MQR4_V2_STATE_L1 + 20u) ==
               QWEN25_MQR4_FIXTURE_CLIPPING_BITS);

    /* The normal cmd128 frontend must fetch field-50's external Complex
     * descriptor from DDR, just as it does for field-48 Matrix MQR4.  The
     * direct npu_wire_decode_task check above cannot cover that integration
     * boundary. */
    test_clear_bytes(&mqr4_test_l1[MQR4_V2_STATE_L1],
                     NPU_MATRIX_MQR4_STATE_BYTES);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1,
                      NPU_MATRIX_MQR4_STATE_MAGIC);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 4u,
                      NPU_MATRIX_MQR4_DESC_VERSION_TILED);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 12u, 2u);
    mqr4_test_put_u32(mqr4_test_l1, MQR4_V2_STATE_L1 + 20u,
                      QWEN25_MQR4_FIXTURE_CLIPPING_BITS);
    (void)memcpy(mqr4_test_ddr + 0x4400u, wire, sizeof(wire));
    TEST_CHECK_STATUS(
        npu_model_submit_wire(
            &mqr4_test_model, UINT64_C(0x4400), high),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_model_run(&mqr4_test_model, UINT64_C(1000000)),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_model_query(&mqr4_test_model, 9u, 1, &result),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(result.status == NPU_STATUS_SUCCESS);
    TEST_CHECK(result.progress == QWEN25_MQR4_FIXTURE_K);

    /* INT8-source mode scans/scales eight lanes per 64-bit beat.  These cases
     * cover deployment clipping candidates, signed extrema, saturation and
     * the hardware reciprocal's nearest-even boundary.  The expected path
     * deliberately follows the RTL FP32 stages instead of algebraically
     * replacing them with one host-double expression. */
    {
        static const uint32_t clip_bits[5] = {
            UINT32_C(0x3f800000), UINT32_C(0x3f7ae148),
            UINT32_C(0x3f733333), UINT32_C(0x3f800000),
            UINT32_C(0x3f800000)
        };
        static const int8_t source_codes[5][8] = {
            {1, -1, 0, 1, -1, 0, 1, -1},
            {127, -127, 64, -64, 1, -1, 0, 32},
            {-128, 127, 64, -64, 1, -1, 0, 32},
            {2, -2, 1, -1, 0, 1, -1, 0},
            {20, -10, 7, -7, 1, -1, 0, 3}
        };
        static const double maxima[5] = {1.0, 127.0, 128.0, 2.0, 20.0};
        uint32_t scenario;

        mqr4_test_put_u64(wire, 0x08u, UINT64_C(0x16000));
        mqr4_test_put_u64(wire, 0x10u, UINT64_C(0x16100));
        mqr4_test_put_u64(wire, 0x20u, UINT64_C(0x16200));
        mqr4_test_put_u32(wire, 0x38u, UINT32_C(0x00011045));
        mqr4_test_put_u32(wire, 0x44u, 8u);
        mqr4_test_put_u32(wire, 0x48u, 8u);
        mqr4_test_put_u32(wire, 0x50u, 8u);
        mqr4_test_put_u32(wire, 0x5cu, 8u);
        for (scenario = 0u; scenario < 5u; scenario++) {
            uint32_t lane;
            int32_t code_multiplier;
            uint8_t code_shift;
            mqr4_test_float_bits_t clipping;
            float code_scale;
            mqr4_test_float_bits_t expected_scale;

            for (lane = 0u; lane < 8u; lane++) {
                mqr4_test_l1[0x16000u + lane] =
                    (uint8_t)source_codes[scenario][lane];
                mqr4_test_l1[0x16200u + lane] = UINT8_C(0x5a);
            }
            test_clear_bytes(&mqr4_test_l1[0x16100u],
                             NPU_MATRIX_MQR4_STATE_BYTES);
            mqr4_test_put_u32(mqr4_test_l1, 0x16100u,
                              NPU_MATRIX_MQR4_STATE_MAGIC);
            mqr4_test_put_u32(mqr4_test_l1, 0x16104u,
                              NPU_MATRIX_MQR4_DESC_VERSION_TILED);
            mqr4_test_put_u32(mqr4_test_l1, 0x1610cu, 1u);
            mqr4_test_put_u32(mqr4_test_l1, 0x16110u,
                              UINT32_C(0x3d000000));
            mqr4_test_put_u32(mqr4_test_l1, 0x16114u, clip_bits[scenario]);
            TEST_CHECK_STATUS(
                npu_wire_decode_task(command, sizeof(command), wire,
                                     sizeof(wire), &limits, &request, &meta),
                NPU_STATUS_SUCCESS);
            TEST_CHECK(request.desc.complex.src0.dtype == NPU_DTYPE_INT8);
            TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) ==
                       50u + mqr4_test_model.config.l1_read_latency);
            progress = 0u;
            TEST_CHECK_STATUS(
                npu_complex_execute(&mqr4_test_model, request.cmd.opcode,
                                    &request.desc.complex, &progress),
                NPU_STATUS_SUCCESS);
            TEST_CHECK(progress == 8u);
            clipping.bits = clip_bits[scenario];
            code_scale = mqr4_test_fp32_mul(
                (float)maxima[scenario], clipping.value);
            code_scale = mqr4_test_fp32_mul(
                code_scale, 0x1.020408p-7f);
            expected_scale.value = mqr4_test_fp32_mul(
                1.0f / 32.0f, code_scale);
            TEST_CHECK(mqr4_test_get_u32(mqr4_test_l1, 0x16110u) ==
                       expected_scale.bits);
            mqr4_test_fixed_point(
                (double)npu_reciprocal_approx(code_scale),
                &code_multiplier, &code_shift);
            for (lane = 0u; lane < 8u; lane++) {
                int64_t golden = npu_round_shift(
                    (int64_t)source_codes[scenario][lane] * code_multiplier,
                    code_shift, NPU_ROUND_NEAREST_EVEN);
                int32_t saturated = golden < -128 ? -128 :
                    golden > 127 ? 127 : (int32_t)golden;
                TEST_CHECK((int8_t)mqr4_test_l1[0x16200u + lane] ==
                           (int8_t)saturated);
            }
            if (scenario == 4u) {
                TEST_CHECK((int8_t)mqr4_test_l1[0x16201u] == -63);
            }
        }
    }

    /* A fetched descriptor is still decoded fail-closed. */
    mqr4_test_put_u32(wire, 0x38u, UINT32_C(0x00011047));
    (void)memcpy(mqr4_test_ddr + 0x4500u, wire, sizeof(wire));
    high &= ~(UINT64_C(0x3ff) << 48u);
    high |= UINT64_C(10) << 48u;
    TEST_CHECK_STATUS(
        npu_model_submit_wire(
            &mqr4_test_model, UINT64_C(0x4500), high),
        NPU_STATUS_BAD_DESC);
    return 0;
}

static int mqr4_test_rms_a8_descriptor(void)
{
    static const int16_t input_codes[8] = {1, -2, 3, -4, 5, -6, 7, -8};
    static const int8_t expected_codes[8] = {
        16, -32, 48, -64, 79, -95, 111, -127
    };
    int8_t dynamic_codes[8];
    const uint64_t source_addr = UINT64_C(0x17000);
    const uint64_t gamma_addr = UINT64_C(0x17100);
    const uint64_t state_addr = UINT64_C(0x17200);
    const uint64_t params_addr = UINT64_C(0x17240);
    const uint64_t destination_addr = UINT64_C(0x17300);
    uint8_t command[NPU_WIRE_CMD_BYTES] = {0};
    uint8_t wire[NPU_WIRE_COMPLEX_DESC_BYTES] = {0};
    npu_wire_limits_t limits;
    npu_wire_meta_t meta;
    npu_task_request_t request;
    mqr4_test_float_bits_t expected_scale;
    uint64_t progress = 0u;
    uint64_t high =
        (UINT64_C(2) << 16u) |
        (UINT64_C(0xff) << 24u) |
        (UINT64_C(0xff) << 32u) |
        (UINT64_C(0xff) << 40u) |
        (UINT64_C(11) << 48u) |
        (UINT64_C(50) << 58u);
    uint32_t index;

    for (index = 0u; index < 8u; index++) {
        mqr4_test_put_u16(
            mqr4_test_l1, source_addr + (uint64_t)index * 2u,
            (uint16_t)input_codes[index]);
        mqr4_test_put_u16(
            mqr4_test_l1, gamma_addr + (uint64_t)index * 2u, 2u);
        mqr4_test_l1[destination_addr + index] = UINT8_C(0x5a);
    }
    test_clear_bytes(&mqr4_test_l1[state_addr], 64u);
    mqr4_test_put_u32(mqr4_test_l1, state_addr,
                      NPU_MATRIX_MQR4_STATE_MAGIC);
    mqr4_test_put_u32(mqr4_test_l1, state_addr + 4u,
                      NPU_MATRIX_MQR4_DESC_VERSION_TILED);
    mqr4_test_put_u32(mqr4_test_l1, state_addr + 12u, 7u);
    mqr4_test_put_u32(mqr4_test_l1, state_addr + 20u,
                      UINT32_C(0x3f800000));
    test_clear_bytes(&mqr4_test_l1[params_addr], 64u);
    mqr4_test_put_u32(mqr4_test_l1, params_addr,
                      NPU_QNORM_PARAMS_MAGIC);
    mqr4_test_put_u32(mqr4_test_l1, params_addr + 4u,
                      UINT32_C(0x3e000000)); /* input scale 0.125 */
    mqr4_test_put_u32(mqr4_test_l1, params_addr + 8u,
                      UINT32_C(0x3e800000)); /* gamma scale 0.25 */
    mqr4_test_put_u32(mqr4_test_l1, params_addr + 16u,
                      UINT32_C(0x3f800000));
    mqr4_test_put_u32(mqr4_test_l1, params_addr + 20u,
                      UINT32_C(0x3727c5ac)); /* epsilon 1e-5 */

    mqr4_test_put_u64(command, 0u, UINT64_C(0x4800));
    mqr4_test_put_u64(command, 8u, high);
    wire[0] = 1u;
    wire[1] = (uint8_t)NPU_ENGINE_COMPLEX;
    wire[2] = 0u;
    wire[3] = 1u;
    mqr4_test_put_u64(wire, 0x08u, source_addr);
    mqr4_test_put_u64(wire, 0x10u, gamma_addr);
    mqr4_test_put_u64(wire, 0x18u, state_addr);
    mqr4_test_put_u64(wire, 0x20u, destination_addr);
    mqr4_test_put_u64(wire, 0x28u, params_addr);
    mqr4_test_put_u32(wire, 0x38u, UINT32_C(0x0001105f));
    mqr4_test_put_u32(wire, 0x3cu, UINT32_C(0x52534d41));
    mqr4_test_put_u32(wire, 0x40u, 1u);
    mqr4_test_put_u32(wire, 0x44u, 8u);
    mqr4_test_put_u32(wire, 0x48u, 8u);
    mqr4_test_put_u32(wire, 0x4cu, NPU_FUNC_RMS_A8);
    mqr4_test_put_u32(wire, 0x50u, 16u);
    mqr4_test_put_u32(wire, 0x54u, 16u);
    mqr4_test_put_u32(wire, 0x58u, 64u);
    mqr4_test_put_u32(wire, 0x5cu, 8u);

    npu_wire_limits_reference(&limits);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(command, sizeof(command), wire, sizeof(wire),
                             &limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.cmd.opcode == NPU_COMPLEX_DYNAMIC_A8);
    TEST_CHECK(request.desc.complex.function == NPU_FUNC_RMS_A8);
    TEST_CHECK(request.desc.complex.src2.addr == state_addr);
    TEST_CHECK(request.desc.complex.quant_params_addr == params_addr);
    TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) == 1085u);
    TEST_CHECK_STATUS(
        npu_complex_execute(&mqr4_test_model, request.cmd.opcode,
                            &request.desc.complex, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 8u);
    for (index = 0u; index < 8u; index++) {
        TEST_CHECK((int8_t)mqr4_test_l1[destination_addr + index] ==
                   expected_codes[index]);
        dynamic_codes[index] = (int8_t)mqr4_test_l1[destination_addr + index];
    }
    expected_scale.value = (float)(
        (1.0 / sqrt((204.0 * 0.125 * 0.125 / 8.0) + 1.0e-5)) *
        0.125 * 0.25 * 16.0 / 127.0);
    TEST_CHECK(mqr4_test_get_u32(mqr4_test_l1, state_addr + 16u) ==
               expected_scale.bits);
    TEST_CHECK(mqr4_test_get_u32(mqr4_test_l1, state_addr + 8u) ==
               NPU_MATRIX_MQR4_STATE_A8_READY);
    TEST_CHECK(mqr4_test_get_u32(mqr4_test_l1, state_addr + 12u) == 7u);

    /* Static-output mode uses the same fused RMS_A8 arithmetic but applies a
     * compiler-selected output scale instead of deriving one from this row.
     * Seeding it with the dynamic result scale should preserve the exact code
     * vector while keeping the static M4TS mode bit set with A8_READY. */
    {
        uint32_t dynamic_scale_bits =
            mqr4_test_get_u32(mqr4_test_l1, state_addr + 16u);
        test_clear_bytes(&mqr4_test_l1[state_addr], 64u);
        mqr4_test_put_u32(mqr4_test_l1, state_addr,
                          NPU_MATRIX_MQR4_STATE_MAGIC);
        mqr4_test_put_u32(mqr4_test_l1, state_addr + 4u,
                          NPU_MATRIX_MQR4_DESC_VERSION_TILED);
        mqr4_test_put_u32(mqr4_test_l1, state_addr + 8u,
                          NPU_RMS_A8_STATE_STATIC_OUTPUT_SCALE);
        mqr4_test_put_u32(mqr4_test_l1, state_addr + 12u, 7u);
        mqr4_test_put_u32(mqr4_test_l1, state_addr + 20u,
                          UINT32_C(0x3f800000));
        mqr4_test_put_u32(mqr4_test_l1, params_addr + 16u,
                          dynamic_scale_bits);
        (void)memset(&mqr4_test_l1[destination_addr], 0x5a, 8u);
        progress = 0u;
        TEST_CHECK_STATUS(
            npu_complex_execute(&mqr4_test_model, request.cmd.opcode,
                                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        TEST_CHECK(mqr4_test_get_u32(mqr4_test_l1, state_addr + 8u) ==
                   (NPU_RMS_A8_STATE_STATIC_OUTPUT_SCALE |
                    NPU_MATRIX_MQR4_STATE_A8_READY));
        TEST_CHECK(mqr4_test_get_u32(mqr4_test_l1, state_addr + 16u) ==
                   dynamic_scale_bits);
        for (index = 0u; index < 8u; index++) {
            TEST_CHECK((int8_t)mqr4_test_l1[destination_addr + index] ==
                       dynamic_codes[index]);
        }
    }
    return 0;
}

int test_matrix_mqr4(void)
{
    npu_config_t config;
    npu_matrix_mqr4_desc_t desc;
    npu_matrix_mqr4_trace_t trace;
    uint64_t progress;
    int line;

    npu_config_reference(&config);
    /* 固定周期 fixture 对应历史四 PE；新十六 PE 独立做 geometry 回归。 */
    config.matrix_physical_pes = 4u;
    TEST_CHECK(config.l1_bytes == MQR4_TEST_L1_BYTES);
    mqr4_test_build_fixture();
    TEST_CHECK_STATUS(
        npu_model_init(
            &mqr4_test_model, &config,
            mqr4_test_l1, sizeof(mqr4_test_l1),
            mqr4_test_ddr, sizeof(mqr4_test_ddr)),
        NPU_STATUS_SUCCESS);
    line = mqr4_test_bias_epilogue();
    if (line != 0) {
        return line;
    }
    line = mqr4_test_matches_cpu_v11();
    if (line != 0) {
        return line;
    }
    line = mqr4_test_one_mib_boundary();
    if (line != 0) {
        return line;
    }
    line = mqr4_test_static_descriptor();
    if (line != 0) {
        return line;
    }
    line = mqr4_test_continuation_command();
    if (line != 0) {
        return line;
    }
    line = mqr4_test_dynamic_a8_descriptor();
    if (line != 0) {
        return line;
    }
    line = mqr4_test_rms_a8_descriptor();
    if (line != 0) {
        return line;
    }
    mqr4_test_build_n17_fixture();
    line = mqr4_test_tiled_n17_matches_monolithic(0u, 0u);
    if (line != 0) {
        return line;
    }
    mqr4_test_build_n17_fixture();
    line = mqr4_test_tiled_n17_matches_monolithic(0u, 1u);
    if (line != 0) {
        return line;
    }
    mqr4_test_build_n17_dense_fixture();
    line = mqr4_test_tiled_n17_matches_monolithic(64u, 0u);
    if (line != 0) {
        return line;
    }
    mqr4_test_build_n17_dense_fixture();
    line = mqr4_test_tiled_n17_matches_monolithic(64u, 1u);
    if (line != 0) {
        return line;
    }
    /* 最大幅值在前列，但后列的 scale 更小（指数更大）。若扫描最大值
     * 时逐列提升公共指数，前列没有重对齐，归一化会错误并饱和。 */
    mqr4_test_build_n17_dense_fixture();
    {
        uint32_t group;
        uint32_t column;
        uint32_t inner;
        for (group = 0u; group < 2u; group++) {
            for (column = 0u; column < MQR4_V2_N; column++) {
                uint64_t entry = MQR4_PROFILE_DDR +
                    NPU_MATRIX_MQR4_HEADER_BYTES +
                    ((uint64_t)group * MQR4_V2_N + column) *
                        NPU_MATRIX_MQR4_ENTRY_BYTES;
                mqr4_test_put_u32(mqr4_test_ddr, entry,
                    column == 0u ? UINT32_C(0x3f800000)
                                 : UINT32_C(0x3f000000));
                for (inner = 0u; inner < NPU_MATRIX_MQR4_GROUP_SIZE; inner++)
                    mqr4_test_pack_weight_n(
                        MQR4_V2_N, group, inner, column,
                        column == 0u ? 7 : 0);
            }
        }
    }
    line = mqr4_test_tiled_n17_matches_monolithic(0u, 1u);
    if (line != 0) return line;
    line = mqr4_test_batch_rows_match_independent_rows();
    if (line != 0) {
        return line;
    }

    /* 128-PE/8-PV只改变执行组织；复用同一CPU v11数值golden和N17尾列门禁。 */
    config.matrix_physical_pes=128u;
    config.online_pv_lanes=8u;
    mqr4_test_build_fixture();
    TEST_CHECK_STATUS(npu_model_init(&mqr4_test_model,&config,
        mqr4_test_l1,sizeof(mqr4_test_l1),mqr4_test_ddr,sizeof(mqr4_test_ddr)),NPU_STATUS_SUCCESS);
    line=mqr4_test_matches_cpu_v11();
    if(line!=0)return line;
    mqr4_test_build_n17_dense_fixture();
    line=mqr4_test_tiled_n17_matches_monolithic(64u,1u);
    if(line!=0)return line;

    desc = mqr4_test_desc();
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR, UINT32_C(0x3152514d));
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_wide_dynamic_execute(
            &mqr4_test_model, &desc, &trace, &progress),
        NPU_STATUS_BAD_DESC);
    return 0;
}
