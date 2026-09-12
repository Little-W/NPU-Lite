#include "test_util.h"
#include "generated/qwen25_mqr4_fixture.h"
#include "npu_wire.h"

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
#define MQR4_OUTPUT_DDR 0x23000u

typedef union {
    float value;
    uint32_t bits;
} mqr4_test_float_bits_t;

static uint8_t mqr4_test_l1[MQR4_TEST_L1_BYTES];
static uint8_t mqr4_test_ddr[MQR4_TEST_DDR_BYTES];
static npu_model_t mqr4_test_model;

static void mqr4_test_put_u32(uint8_t *memory, uint64_t address, uint32_t value)
{
    uint32_t byte;

    for (byte = 0u; byte < 4u; byte++) {
        memory[address + byte] = (uint8_t)(value >> (byte * 8u));
    }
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
    TEST_CHECK(request.cmd.opcode == NPU_MATRIX_MQR4_GEMM);
    TEST_CHECK(request.cmd.desc_addr == UINT64_C(0x4000));
    TEST_CHECK(request.desc.matrix_mqr4.n == QWEN25_MQR4_FIXTURE_N);
    TEST_CHECK(request.desc.matrix_mqr4.weights.space == NPU_SPACE_DDR);
    TEST_CHECK(request.desc.matrix_mqr4.source.space == NPU_SPACE_L1);
    TEST_CHECK(npu_estimate_task_cycles(&mqr4_test_model, &request) == 194u);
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
    TEST_CHECK(result.end_cycle - result.start_cycle == 194u);
    TEST_CHECK(mqr4_test_model.cycle - start_cycle == 194u);
    TEST_CHECK(npu_model_idle(&mqr4_test_model));
    wire[0x58u] = 1u;
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            command, sizeof(command), wire, sizeof(wire),
            &limits, &request, &meta),
        NPU_STATUS_BAD_SHAPE);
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
    TEST_CHECK(config.l1_bytes == MQR4_TEST_L1_BYTES);
    mqr4_test_build_fixture();
    TEST_CHECK_STATUS(
        npu_model_init(
            &mqr4_test_model, &config,
            mqr4_test_l1, sizeof(mqr4_test_l1),
            mqr4_test_ddr, sizeof(mqr4_test_ddr)),
        NPU_STATUS_SUCCESS);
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

    desc = mqr4_test_desc();
    mqr4_test_put_u32(
        mqr4_test_ddr, MQR4_PROFILE_DDR, UINT32_C(0x3152514d));
    TEST_CHECK_STATUS(
        npu_matrix_mqr4_wide_dynamic_execute(
            &mqr4_test_model, &desc, &trace, &progress),
        NPU_STATUS_BAD_DESC);
    return 0;
}
