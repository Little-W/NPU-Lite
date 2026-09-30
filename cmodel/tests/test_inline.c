#include "test_util.h"

#include "npu_engine_cycle.h"
#include "npu_inline.h"
#include "npu_ts_cycle.h"
#include "npu_wire.h"
#include "generated/awq_mqr1_fixture.h"

#include <string.h>

#define INLINE_L1_BYTES NPU_REF_L1_BYTES
#define INLINE_DDR_BYTES 8192u

static uint8_t inline_l1[INLINE_L1_BYTES];
static uint8_t inline_ddr[INLINE_DDR_BYTES];

static void inline_payload_set(uint8_t payload[10],
                               uint32_t lsb,
                               uint32_t width,
                               uint64_t value)
{
    uint32_t bit;

    for (bit = 0u; bit < width; bit++) {
        uint32_t payload_bit = lsb + bit;
        uint8_t mask =
            (uint8_t)(1u << (payload_bit & 7u));

        if (((value >> bit) & UINT64_C(1)) != 0u) {
            payload[payload_bit >> 3u] |= mask;
        } else {
            payload[payload_bit >> 3u] &= (uint8_t)~mask;
        }
    }
}

static uint64_t inline_load_u64(const uint8_t *bytes)
{
    uint64_t value = 0u;
    uint32_t index;

    for (index = 0u; index < 8u; index++) {
        value |= (uint64_t)bytes[index] << (index * 8u);
    }
    return value;
}

static void inline_store_u64(uint8_t *bytes, uint64_t value)
{
    uint32_t index;

    for (index = 0u; index < 8u; index++) {
        bytes[index] = (uint8_t)(value >> (index * 8u));
    }
}

static npu_cmd_t inline_command(const uint8_t payload[10],
                                uint16_t command_id,
                                npu_engine_t engine,
                                uint8_t opcode,
                                npu_dtype_t dtype)
{
    npu_cmd_t cmd;

    (void)memset(&cmd, 0, sizeof(cmd));
    cmd.command_id = command_id;
    cmd.engine = engine;
    cmd.opcode = opcode;
    cmd.wait_event[0] = npu_event_none();
    cmd.wait_event[1] = npu_event_none();
    cmd.signal_event = npu_event_none();
    cmd.inline_payload_lo = inline_load_u64(payload);
    cmd.inline_payload_hi =
        (uint16_t)payload[8] |
        (uint16_t)((uint16_t)payload[9] << 8u);
    cmd.inline_format = 1u;
    cmd.inline_dtype = dtype;
    return cmd;
}

static void inline_wire(const npu_cmd_t *cmd,
                        uint8_t wire[NPU_WIRE_CMD_BYTES],
                        uint64_t *low,
                        uint64_t *high)
{
    npu_cmd_encode(cmd, low, high);
    inline_store_u64(&wire[0], *low);
    inline_store_u64(&wire[8], *high);
}

static int inline_test_opcode_table(void)
{
    static const uint8_t opcode[50] = {
        NPU_CTRL_NOP,
        NPU_CTRL_EVENT_SIGNAL,
        NPU_CTRL_EVENT_REARM,
        NPU_CTRL_EVENT_JOIN,
        NPU_CTRL_GLOBAL_FENCE,
        NPU_DMA_COPY_1D,
        NPU_DMA_COPY_ND,
        NPU_DMA_FILL,
        NPU_DMA_TRANSPOSE_2D,
        NPU_DMA_PACK,
        NPU_DMA_SPLIT,
        NPU_DMA_GATHER_ND,
        NPU_MATRIX_GEMM,
        NPU_MATRIX_BMM,
        NPU_MATRIX_GEMM_ACCUM,
        NPU_MATRIX_GEMM_ZERO,
        NPU_VECTOR_ADD,
        NPU_VECTOR_SUB,
        NPU_VECTOR_MUL,
        NPU_VECTOR_FMA,
        NPU_VECTOR_MAX,
        NPU_VECTOR_MIN,
        NPU_VECTOR_CMP,
        NPU_VECTOR_SELECT,
        NPU_VECTOR_CLAMP,
        NPU_VECTOR_RELU,
        NPU_COMPLEX_ACT,
        NPU_COMPLEX_SOFTMAX,
        NPU_COMPLEX_NORM,
        NPU_COMPLEX_ROPE,
        NPU_COMPLEX_STAT,
        NPU_COMPLEX_I2F,
        NPU_COMPLEX_ADD_RESCALE,
        NPU_MATRIX_GEMM_ZERO_LOCAL,
        NPU_MATRIX_GEMM_ACCUM_HOLD,
        NPU_MATRIX_DIRECT_GEMM,
        NPU_COMPLEX_MUL_RESCALE,
        NPU_COMPLEX_REQUANTIZE,
        NPU_COMPLEX_FP32_ADD,
        NPU_COMPLEX_FP32_SUM,
        NPU_COMPLEX_FP32_MAC,
        NPU_COMPLEX_FP32_REQUANTIZE,
        NPU_COMPLEX_ARGMAX,
        NPU_COMPLEX_FP32_REDUCE_MAC,
        NPU_CTRL_SET_WEIGHT_WINDOW,
        NPU_DMA_SCATTER_ND,
        NPU_CTRL_SET_KV_WINDOW,
        NPU_COMPLEX_MIXED_FMA,
        NPU_MATRIX_MQR4_GEMM,
        NPU_COMPLEX_ONLINE_SOFTMAX_PV
    };
    static const npu_engine_t engine[50] = {
        NPU_ENGINE_CONTROL,
        NPU_ENGINE_CONTROL,
        NPU_ENGINE_CONTROL,
        NPU_ENGINE_CONTROL,
        NPU_ENGINE_CONTROL,
        NPU_ENGINE_DMA,
        NPU_ENGINE_DMA,
        NPU_ENGINE_DMA,
        NPU_ENGINE_DMA,
        NPU_ENGINE_DMA,
        NPU_ENGINE_DMA,
        NPU_ENGINE_DMA,
        NPU_ENGINE_MATRIX,
        NPU_ENGINE_MATRIX,
        NPU_ENGINE_MATRIX,
        NPU_ENGINE_MATRIX,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_VECTOR,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_MATRIX,
        NPU_ENGINE_MATRIX,
        NPU_ENGINE_MATRIX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_CONTROL,
        NPU_ENGINE_DMA,
        NPU_ENGINE_CONTROL,
        NPU_ENGINE_COMPLEX,
        NPU_ENGINE_MATRIX,
        NPU_ENGINE_COMPLEX
    };
    uint32_t index;

    for (index = 0u; index < 50u; index++) {
        npu_engine_t decoded_engine = NPU_ENGINE_CONTROL;
        uint8_t decoded_opcode = 0u;
        uint8_t encoded_opcode = 0xffu;

        TEST_CHECK(
            npu_inline_opcode_decode(
                (uint8_t)index, &decoded_engine,
                &decoded_opcode) != 0);
        TEST_CHECK(decoded_engine == engine[index]);
        TEST_CHECK(decoded_opcode == opcode[index]);
        TEST_CHECK(
            npu_inline_opcode_encode(
                decoded_engine, decoded_opcode,
                &encoded_opcode) != 0);
        TEST_CHECK(encoded_opcode == index);
    }
    return 0;
}

static int inline_test_vector_and_header(npu_model_t *model,
                                         npu_wire_limits_t *limits)
{
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t encoded;
    npu_cmd_t decoded;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;
    uint32_t index;

    inline_payload_set(payload, 64u, 16u, 0x100u);
    inline_payload_set(payload, 48u, 16u, 0x110u);
    inline_payload_set(payload, 32u, 16u, 0u);
    inline_payload_set(payload, 16u, 16u, 0x120u);
    inline_payload_set(payload, 11u, 5u, 1u);
    inline_payload_set(payload, 6u, 5u, 3u);
    inline_payload_set(payload, 0u, 2u, NPU_OVERFLOW_WRAP);
    encoded = inline_command(
        payload, 0x155u, NPU_ENGINE_VECTOR,
        NPU_VECTOR_ADD, NPU_DTYPE_INT8);
    encoded.header_flags = (1u << 0) | (1u << 2) | (1u << 4);
    encoded.timeout_class = 2u;
    encoded.wait_event[0].id = 2u;
    encoded.wait_event[0].generation = 0u;
    encoded.signal_event.id = 7u;
    encoded.signal_event.generation = 0u;
    inline_wire(&encoded, wire, &low, &high);

    TEST_CHECK((high >> 63u) == 0u);
    TEST_CHECK(((high >> 58u) & 0x3fu) == 16u);
    TEST_CHECK(((high >> 48u) & 0x3ffu) == 0x155u);
    TEST_CHECK(((high >> 40u) & 0xffu) == 2u);
    TEST_CHECK(((high >> 32u) & 0xffu) == 0xffu);
    TEST_CHECK(((high >> 24u) & 0xffu) == 7u);
    TEST_CHECK(((high >> 20u) & 0x0fu) == 0x0bu);
    TEST_CHECK(((high >> 18u) & 0x03u) == 2u);
    TEST_CHECK(((high >> 16u) & 0x03u) == NPU_DTYPE_INT8);

    TEST_CHECK_STATUS(
        npu_cmd_decode(low, high, &decoded), NPU_STATUS_SUCCESS);
    TEST_CHECK(decoded.inline_format == 1u);
    TEST_CHECK(decoded.header_version == 0u);
    TEST_CHECK(decoded.engine == NPU_ENGINE_VECTOR);
    TEST_CHECK(decoded.opcode == NPU_VECTOR_ADD);
    TEST_CHECK(decoded.command_id == 0x155u);
    TEST_CHECK(decoded.wait_event[0].id == 2u);
    TEST_CHECK(decoded.wait_event[0].generation == 0u);
    TEST_CHECK(decoded.wait_event[1].id == NPU_EVENT_NONE_ID);
    TEST_CHECK(decoded.wait_event[1].generation ==
               NPU_EVENT_NONE_GENERATION);
    TEST_CHECK_STATUS(
        npu_cmd_decode(
            low,
            (high & ~(UINT64_C(0x3f) << 58u)) |
                (UINT64_C(49) << 58u),
            &decoded),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(decoded.engine == NPU_ENGINE_COMPLEX);
    TEST_CHECK(decoded.opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV);
    TEST_CHECK_STATUS(
        npu_cmd_decode(
            low,
            (high & ~(UINT64_C(0x3f) << 58u)) |
                (UINT64_C(50) << 58u),
            &decoded),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(decoded.engine == NPU_ENGINE_COMPLEX);
    TEST_CHECK(decoded.opcode == NPU_COMPLEX_DYNAMIC_A8);

    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc_bytes == NPU_WIRE_CMD_BYTES);
    TEST_CHECK(request.desc_version == NPU_INLINE_DESC_VERSION);
    TEST_CHECK(request.desc.vector.rows == 2u);
    TEST_CHECK(request.desc.vector.length == 4u);
    TEST_CHECK(request.desc.vector.broadcast2 == NPU_BROADCAST_NONE);
    TEST_CHECK(request.desc.vector.overflow_mode == NPU_OVERFLOW_WRAP);
    TEST_CHECK(request.desc.vector.src0.addr == 0x1000u);
    TEST_CHECK(request.desc.vector.src1.addr == 0x1100u);
    TEST_CHECK(request.desc.vector.dst.addr == 0x1200u);
    for (index = 0u; index < 8u; index++) {
        inline_l1[0x1000u + index] =
            index == 0u ? 127u : (uint8_t)(index + 1u);
        inline_l1[0x1100u + index] =
            index == 0u ? 1u : (uint8_t)(10u + index);
    }
    TEST_CHECK_STATUS(
        npu_vector_execute(
            model, request.cmd.opcode,
            &request.desc.vector, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 8u);
    for (index = 0u; index < 8u; index++) {
        TEST_CHECK(inline_l1[0x1200u + index] ==
                   (index == 0u ? 128u :
                    (uint8_t)(11u + index * 2u)));
    }

    inline_payload_set(payload, 0u, 2u, NPU_OVERFLOW_ERROR);
    encoded = inline_command(
        payload, 0x156u, NPU_ENGINE_VECTOR,
        NPU_VECTOR_ADD, NPU_DTYPE_INT8);
    inline_wire(&encoded, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_BAD_DESC);

    (void)memset(payload, 0, sizeof(payload));
    inline_payload_set(payload, 64u, 16u, 0x130u);
    inline_payload_set(payload, 48u, 16u, 0x140u);
    inline_payload_set(payload, 16u, 16u, 0x150u);
    inline_payload_set(payload, 11u, 5u, 1u);
    inline_payload_set(payload, 6u, 5u, 4u);
    encoded = inline_command(
        payload, 0x157u, NPU_ENGINE_VECTOR,
        NPU_VECTOR_MUL, NPU_DTYPE_INT4);
    inline_wire(&encoded, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.vector.src0.dtype == NPU_DTYPE_INT4);
    TEST_CHECK(request.desc.vector.src0.region_bytes == 6u);
    TEST_CHECK(request.desc.vector.src0.row_stride_bytes == 3u);
    TEST_CHECK(request.desc.vector.dst.dtype == NPU_DTYPE_INT32);
    TEST_CHECK(request.desc.vector.dst.row_stride_bytes == 20u);
    inline_l1[0x1300u] = 0xf8u;
    inline_l1[0x1301u] = 0x30u;
    inline_l1[0x1302u] = 0x07u;
    inline_l1[0x1303u] = 0xf8u;
    inline_l1[0x1304u] = 0x30u;
    inline_l1[0x1305u] = 0x07u;
    inline_l1[0x1400u] = 0x21u;
    inline_l1[0x1401u] = 0x43u;
    inline_l1[0x1402u] = 0x05u;
    inline_l1[0x1403u] = 0x21u;
    inline_l1[0x1404u] = 0x43u;
    inline_l1[0x1405u] = 0x05u;
    TEST_CHECK_STATUS(
        npu_vector_execute(
            model, request.cmd.opcode,
            &request.desc.vector, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 10u);
    TEST_CHECK(inline_l1[0x1500u] == 0xf8u);
    TEST_CHECK(inline_l1[0x1504u] == 0xfeu);
    TEST_CHECK(inline_l1[0x1510u] == 0x23u);
    TEST_CHECK(inline_l1[0x1514u] == 0xf8u);
    return 0;
}

static int inline_test_control(npu_model_t *model,
                               npu_wire_limits_t *limits)
{
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;

    inline_payload_set(payload, 76u, 4u, 0x0fu);
    cmd = inline_command(
        payload, 1u, NPU_ENGINE_CONTROL,
        NPU_CTRL_GLOBAL_FENCE, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.cmd.engine == NPU_ENGINE_CONTROL);
    TEST_CHECK(request.desc.control.engine_mask == 0x0fu);
    TEST_CHECK(request.desc.control.join_mode == 0u);

    (void)memset(payload, 0, sizeof(payload));
    inline_payload_set(payload, 72u, 8u, 0xa7u);
    cmd = inline_command(
        payload, 2u, NPU_ENGINE_CONTROL,
        NPU_CTRL_SET_KV_WINDOW, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.control.address_window == 0xa7u);

    (void)memset(payload, 0, sizeof(payload));
    inline_payload_set(payload, 72u, 8u, 0xffu);
    cmd = inline_command(
        payload, 2u, NPU_ENGINE_CONTROL,
        NPU_CTRL_SET_KV_WINDOW, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.control.address_window == 0xffu);

    (void)memset(payload, 0, sizeof(payload));
    for (uint8_t event_id = 0u; event_id < 4u; event_id++) {
        TEST_CHECK_STATUS(
            npu_event_reserve(model, event_id, 0u,
                              (uint16_t)(90u + event_id)),
            NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(
            npu_event_signal(
                model, (npu_event_ref_t){event_id, 0u},
                NPU_STATUS_SUCCESS),
            NPU_STATUS_SUCCESS);
    }
    cmd = inline_command(
        payload, 4u, NPU_ENGINE_CONTROL,
        NPU_CTRL_EVENT_REARM_RANGE, NPU_DTYPE_INT8);
    cmd.signal_event.id = 3u;
    cmd.signal_event.generation = 0u;
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_model_submit_wire(model, low, high),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_model_run(model, 100u), NPU_STATUS_SUCCESS);
    for (uint8_t event_id = 0u; event_id < 4u; event_id++) {
        TEST_CHECK(model->events[event_id].state == NPU_EVENT_FREE);
        TEST_CHECK(model->events[event_id].generation == 1u);
    }

    (void)memset(payload, 0, sizeof(payload));
    cmd = inline_command(
        payload, 5u, NPU_ENGINE_CONTROL,
        NPU_CTRL_EVENT_REARM, NPU_DTYPE_INT8);
    cmd.signal_event.id = 5u;
    cmd.signal_event.generation = 0u;
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_event_reserve(model, 5u, 0u, 99u),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_event_signal(
            model, (npu_event_ref_t){5u, 0u},
            NPU_STATUS_SUCCESS),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_model_submit_wire(model, low, high),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_model_run(model, 100u), NPU_STATUS_SUCCESS);
    TEST_CHECK(model->events[5u].state == NPU_EVENT_FREE);
    TEST_CHECK(model->events[5u].generation == 1u);

    TEST_CHECK_STATUS(
        npu_event_reserve(model, 6u, 0u, 100u),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_event_signal(
            model, (npu_event_ref_t){6u, 0u},
            NPU_STATUS_SUCCESS),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_event_reserve(model, 7u, 0u, 101u),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_event_signal(
            model, (npu_event_ref_t){7u, 0u},
            NPU_STATUS_SUCCESS),
        NPU_STATUS_SUCCESS);
    cmd = inline_command(
        payload, 6u, NPU_ENGINE_CONTROL,
        NPU_CTRL_EVENT_JOIN, NPU_DTYPE_INT8);
    cmd.wait_event[0].id = 6u;
    cmd.wait_event[0].generation = 0u;
    cmd.wait_event[1].id = 7u;
    cmd.wait_event[1].generation = 0u;
    cmd.signal_event.id = 5u;
    cmd.signal_event.generation = 0u;
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_model_submit_wire(model, low, high),
        NPU_STATUS_SUCCESS);
    TEST_CHECK_STATUS(
        npu_model_run(model, 100u), NPU_STATUS_SUCCESS);
    TEST_CHECK(model->events[5u].state == NPU_EVENT_SUCCESS);
    TEST_CHECK(model->events[5u].generation == 1u);
    return 0;
}

static int inline_test_frontend_response_id(npu_model_t *model)
{
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_host_inputs_t inputs;
    npu_host_outputs_t outputs;
    npu_cmd_t cmd = inline_command(
        payload, 0x2aau, NPU_ENGINE_CONTROL,
        NPU_CTRL_NOP, NPU_DTYPE_INT8);
    uint64_t low;
    uint64_t high;

    inline_wire(&cmd, wire, &low, &high);
    (void)memset(&inputs, 0, sizeof(inputs));
    inputs.core_reset_n = 1u;
    inputs.noc_reset_n = 1u;
    inputs.cmd_valid = 1u;
    inputs.cmd_data = low;
    inputs.cmd_first = 1u;
    npu_model_cycle_io(model, &inputs, &outputs);
    TEST_CHECK(outputs.cmd_ready != 0u);

    inputs.cmd_data = high;
    inputs.cmd_first = 0u;
    inputs.cmd_last = 1u;
    npu_model_cycle_io(model, &inputs, &outputs);
    TEST_CHECK(outputs.cmd_ready != 0u);

    (void)memset(&inputs, 0, sizeof(inputs));
    inputs.core_reset_n = 1u;
    inputs.noc_reset_n = 1u;
    npu_model_cycle_io(model, &inputs, &outputs);
    TEST_CHECK(outputs.cmd_rsp_valid != 0u);
    TEST_CHECK((outputs.cmd_rsp_data & UINT64_C(0x0fff)) ==
               UINT64_C(0x02aa));
    TEST_CHECK(((outputs.cmd_rsp_data >> 12u) & 0xffu) ==
               NPU_STATUS_SUCCESS);

    inputs.cmd_rsp_ready = 1u;
    npu_model_cycle_io(model, &inputs, &outputs);
    TEST_CHECK_STATUS(
        npu_model_run(model, 100u), NPU_STATUS_SUCCESS);
    return 0;
}

static int inline_test_dma(npu_model_t *model,
                           npu_wire_limits_t *limits)
{
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;
    uint32_t source_ref =
        UINT32_C(0x08000000) |
        UINT32_C(0x01000000) |
        UINT32_C(0x20);

    limits->gaddr_base[1] = 0x1000u;
    inline_ddr[0x1020u] = 0x11u;
    inline_ddr[0x1021u] = 0x22u;
    inline_ddr[0x1022u] = 0x33u;
    inline_ddr[0x1023u] = 0x44u;
    inline_payload_set(payload, 52u, 28u, source_ref);
    inline_payload_set(payload, 24u, 28u, 0x300u);
    inline_payload_set(payload, 4u, 20u, 4u);
    inline_payload_set(payload, 2u, 2u, NPU_DTYPE_INT8);
    cmd = inline_command(
        payload, 2u, NPU_ENGINE_DMA,
        NPU_DMA_COPY_1D, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.dma.src_space == NPU_SPACE_DDR);
    TEST_CHECK(request.desc.dma.src_addr == 0x1020u);
    TEST_CHECK(request.desc.dma.dst_addr == 0x300u);
    TEST_CHECK(request.desc.dma.burst_beats ==
               NPU_REF_DMA_MAX_BURST_BEATS);
    TEST_CHECK(meta.dma_burst_beats ==
               NPU_REF_DMA_MAX_BURST_BEATS);
    TEST_CHECK_STATUS(
        npu_dma_execute(
            model, request.cmd.opcode,
            &request.desc.dma, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 4u);
    TEST_CHECK(inline_l1[0x300u] == 0x11u);
    TEST_CHECK(inline_l1[0x301u] == 0x22u);
    TEST_CHECK(inline_l1[0x302u] == 0x33u);
    TEST_CHECK(inline_l1[0x303u] == 0x44u);

    /* A strided inline transpose replaces PACK-to-temp plus transpose. */
    (void)memset(payload, 0, sizeof(payload));
    source_ref = UINT32_C(0x4000);
    inline_payload_set(payload, 52u, 28u, source_ref);
    inline_payload_set(payload, 24u, 28u, UINT32_C(0x10000));
    inline_payload_set(payload, 16u, 8u, 16u);
    inline_payload_set(payload, 8u, 8u, 64u);
    inline_payload_set(payload, 6u, 2u, NPU_DTYPE_INT16);
    inline_payload_set(payload, 0u, 6u, 32u); /* 512-byte source stride */
    {
        uint32_t row;
        uint32_t column;
        for (row = 0u; row < 16u; row++) {
            for (column = 0u; column < 64u; column++) {
                uint32_t value = row * 64u + column;
                size_t source_offset = 0x4000u + row * 512u + column * 2u;
                inline_l1[source_offset] = (uint8_t)value;
                inline_l1[source_offset + 1u] = (uint8_t)(value >> 8u);
            }
        }
    }
    cmd = inline_command(
        payload, 13u, NPU_ENGINE_DMA,
        NPU_DMA_TRANSPOSE_2D, NPU_DTYPE_INT16);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.dma.shape[0] == 16u);
    TEST_CHECK(request.desc.dma.shape[1] == 64u);
    TEST_CHECK(request.desc.dma.src_stride_bytes[0] == 512u);
    TEST_CHECK(request.desc.dma.dst_stride_bytes[0] == 32u);
    TEST_CHECK(request.desc.dma.src_region_bytes == 7808u);
    TEST_CHECK(request.desc.dma.dst_region_bytes == 2048u);
    TEST_CHECK_STATUS(
        npu_dma_execute(
            model, request.cmd.opcode,
            &request.desc.dma, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 2048u);
    {
        uint32_t row;
        uint32_t column;
        for (row = 0u; row < 16u; row++) {
            for (column = 0u; column < 64u; column++) {
                uint32_t expected = row * 64u + column;
                size_t destination_offset =
                    0x10000u + column * 32u + row * 2u;
                uint32_t actual = inline_l1[destination_offset] |
                    ((uint32_t)inline_l1[destination_offset + 1u] << 8u);
                TEST_CHECK(actual == expected);
            }
        }
    }

    /* Strides smaller than a row are rejected by the inline decoder. */
    inline_payload_set(payload, 0u, 6u, 4u); /* 64 bytes < 128-byte row */
    cmd = inline_command(
        payload, 14u, NPU_ENGINE_DMA,
        NPU_DMA_TRANSPOSE_2D, NPU_DTYPE_INT16);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_BAD_DESC);

    (void)memset(payload, 0, sizeof(payload));
    source_ref = UINT32_C(0x08000000) |
                 UINT32_C(0x01000000) |
                 UINT32_C(0x20);
    inline_payload_set(payload, 52u, 28u, source_ref);
    inline_payload_set(payload, 24u, 28u, 0x300u);
    inline_payload_set(payload, 4u, 20u, 4u);
    inline_payload_set(payload, 2u, 2u, NPU_DTYPE_INT8);
    inline_payload_set(payload, 0u, 1u, 1u);
    cmd = inline_command(
        payload, 10u, NPU_ENGINE_DMA,
        NPU_DMA_COPY_1D, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_BAD_DESC);

    (void)memset(payload, 0, sizeof(payload));
    source_ref = UINT32_C(0x08000000) |
                 UINT32_C(0x01000000) |
                 UINT32_C(0x100);
    inline_l1[0x400u] = 1u;
    inline_l1[0x401u] = 0u;
    inline_l1[0x402u] = 0u;
    inline_l1[0x403u] = 0u;
    inline_l1[0x404u] = 0u;
    inline_l1[0x405u] = 0u;
    inline_l1[0x406u] = 0u;
    inline_l1[0x407u] = 0u;
    inline_ddr[0x1100u] = 0xa0u;
    inline_ddr[0x1101u] = 0xa1u;
    inline_ddr[0x1102u] = 0xa2u;
    inline_ddr[0x1103u] = 0xa3u;
    inline_ddr[0x1104u] = 0xb0u;
    inline_ddr[0x1105u] = 0xb1u;
    inline_ddr[0x1106u] = 0xb2u;
    inline_ddr[0x1107u] = 0xb3u;
    inline_payload_set(payload, 52u, 28u, source_ref);
    inline_payload_set(payload, 36u, 16u, 0x40u);
    inline_payload_set(payload, 20u, 16u, 0x50u);
    inline_payload_set(payload, 12u, 8u, 1u);
    inline_payload_set(payload, 0u, 12u, 3u);
    cmd = inline_command(
        payload, 11u, NPU_ENGINE_DMA,
        NPU_DMA_GATHER_ND, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.dma.index_addr == 0x400u);
    TEST_CHECK(request.desc.dma.dst_addr == 0x500u);
    TEST_CHECK(request.desc.dma.block_count == 2u);
    TEST_CHECK(request.desc.dma.block_bytes == 4u);
    TEST_CHECK_STATUS(
        npu_dma_execute(
            model, request.cmd.opcode,
            &request.desc.dma, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 8u);
    TEST_CHECK(inline_l1[0x500u] == 0xb0u);
    TEST_CHECK(inline_l1[0x503u] == 0xb3u);
    TEST_CHECK(inline_l1[0x504u] == 0xa0u);
    TEST_CHECK(inline_l1[0x507u] == 0xa3u);

    (void)memset(payload, 0, sizeof(payload));
    inline_l1[0x600u] = 0xc0u;
    inline_l1[0x601u] = 0xc1u;
    inline_l1[0x602u] = 0xc2u;
    inline_l1[0x603u] = 0xc3u;
    inline_l1[0x604u] = 0xd0u;
    inline_l1[0x605u] = 0xd1u;
    inline_l1[0x606u] = 0xd2u;
    inline_l1[0x607u] = 0xd3u;
    inline_l1[0x400u] = 2u;
    source_ref = UINT32_C(0x08000000) |
                 UINT32_C(0x01000000) |
                 UINT32_C(0x200);
    inline_payload_set(payload, 52u, 28u, source_ref);
    inline_payload_set(payload, 36u, 16u, 0x40u);
    inline_payload_set(payload, 20u, 16u, 0x60u);
    inline_payload_set(payload, 12u, 8u, 1u);
    inline_payload_set(payload, 0u, 12u, 3u);
    cmd = inline_command(
        payload, 12u, NPU_ENGINE_DMA,
        NPU_DMA_SCATTER_ND, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.dma.index_addr == 0x400u);
    TEST_CHECK(request.desc.dma.src_addr == 0x600u);
    TEST_CHECK(request.desc.dma.dst_addr == 0x1200u);
    TEST_CHECK_STATUS(
        npu_dma_execute(
            model, request.cmd.opcode,
            &request.desc.dma, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 8u);
    TEST_CHECK(inline_ddr[0x1208u] == 0xc0u);
    TEST_CHECK(inline_ddr[0x120bu] == 0xc3u);
    TEST_CHECK(inline_ddr[0x1200u] == 0xd0u);
    TEST_CHECK(inline_ddr[0x1203u] == 0xd3u);

    limits->gaddr_base[1] = 0u;
    return 0;
}

static int inline_test_matrix(npu_model_t *model,
                              npu_wire_limits_t *limits)
{
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;

    inline_payload_set(payload, 66u, 14u, 0x10u);
    inline_payload_set(payload, 52u, 14u, 0x20u);
    inline_payload_set(payload, 38u, 14u, 0x30u);
    inline_payload_set(payload, 20u, 6u, 0u);
    inline_payload_set(payload, 14u, 6u, 0u);
    inline_payload_set(payload, 8u, 6u, 0u);
    inline_payload_set(payload, 5u, 2u, NPU_DTYPE_INT8);
    inline_payload_set(payload, 0u, 5u, 5u);
    cmd = inline_command(
        payload, 3u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.inline_requant_enable == 1u);
    TEST_CHECK(request.desc.matrix.inline_requant_shift == 5);
    TEST_CHECK(request.desc.matrix.requant_addr == 0u);
    TEST_CHECK(request.desc.matrix.requant_count == 0u);
    inline_l1[0x400u] = 3u;
    inline_l1[0x800u] = 64u;
    TEST_CHECK_STATUS(
        npu_matrix_execute(
            model, request.cmd.opcode,
            &request.desc.matrix, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 1u);
    TEST_CHECK(inline_l1[0xc00u] == 6u);

    inline_payload_set(payload, 7u, 1u, 1u);
    cmd = inline_command(
        payload, 30u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_BAD_DESC);

    inline_payload_set(payload, 7u, 1u, 0u);
    cmd = inline_command(
        payload, 31u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_GEMM, NPU_DTYPE_INT16);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.b.dtype == NPU_DTYPE_INT16);

    cmd = inline_command(
        payload, 32u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_GEMM, NPU_DTYPE_INT4);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_DTYPE_UNSUPPORTED);
    return 0;
}

static int inline_test_direct_matrix(npu_model_t *model,
                                     npu_wire_limits_t *limits)
{
    enum {
        direct_m = 16u,
        direct_n = 16u,
        direct_k = 1024u,
        direct_a_addr = 0x10000u,
        direct_b_addr = 0x20000u,
        direct_c_addr = 0x28000u
    };
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;
    uint32_t row;
    uint32_t col;
    uint32_t k;

    inline_payload_set(payload, 66u, 14u, direct_a_addr >> 6u);
    inline_payload_set(payload, 52u, 14u, direct_b_addr >> 6u);
    inline_payload_set(payload, 38u, 14u, direct_c_addr >> 6u);
    inline_payload_set(payload, 32u, 6u, direct_m - 1u);
    inline_payload_set(payload, 26u, 6u, direct_n - 1u);
    inline_payload_set(payload, 12u, 14u, direct_k - 1u);
    cmd = inline_command(
        payload, 32u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.cmd.opcode == NPU_MATRIX_DIRECT_GEMM);
    TEST_CHECK(request.desc.matrix.direct_panel_layout == 1u);
    TEST_CHECK(request.desc.matrix.direct_accumulate_c == 0u);
    TEST_CHECK(request.desc.matrix.m == direct_m);
    TEST_CHECK(request.desc.matrix.n == direct_n);
    TEST_CHECK(request.desc.matrix.k == direct_k);
    TEST_CHECK(meta.matrix_a_pack_format == 7u);
    TEST_CHECK(meta.matrix_b_pack_format == 8u);
    TEST_CHECK(meta.matrix_c_pack_format == 11u);

    for (row = 0u; row < direct_m; row++) {
        for (k = 0u; k < direct_k; k++) {
            int32_t value = (int32_t)((row * 3u + k * 5u + 1u) % 13u) - 6;
            uint32_t address = direct_a_addr + (k / 4u) * 128u +
                row * 8u + k % 4u;

            inline_l1[address] = (uint8_t)value;
        }
    }
    for (k = 0u; k < direct_k; k++) {
        for (col = 0u; col < direct_n; col++) {
            int32_t value =
                (int32_t)((k * 7u + col * 2u + 3u) % 11u) - 5;
            uint32_t address = direct_b_addr + (k / 4u) * 64u +
                (k % 4u) * 16u + col;

            inline_l1[address] = (uint8_t)value;
        }
    }
    TEST_CHECK_STATUS(
        npu_matrix_execute(
            model, request.cmd.opcode, &request.desc.matrix, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == (uint64_t)direct_m * direct_n);
    for (row = 0u; row < direct_m; row++) {
        for (col = 0u; col < direct_n; col++) {
            int32_t expected = 0;
            uint32_t address;
            uint32_t raw;
            int32_t actual;

            for (k = 0u; k < direct_k; k++) {
                int32_t a =
                    (int32_t)((row * 3u + k * 5u + 1u) % 13u) - 6;
                int32_t b =
                    (int32_t)((k * 7u + col * 2u + 3u) % 11u) - 5;

                expected += a * b;
            }
            address = direct_c_addr + (col / 2u) * 128u + row * 8u +
                (col % 2u) * 4u;
            raw = (uint32_t)inline_l1[address] |
                ((uint32_t)inline_l1[address + 1u] << 8u) |
                ((uint32_t)inline_l1[address + 2u] << 16u) |
                ((uint32_t)inline_l1[address + 3u] << 24u);
            actual = (int32_t)raw;
            TEST_CHECK(actual == expected);
        }
    }

    inline_payload_set(payload, 0u, 1u, 1u);
    cmd = inline_command(
        payload, 33u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.direct_accumulate_c == 1u);
    TEST_CHECK_STATUS(
        npu_matrix_execute(
            model, request.cmd.opcode, &request.desc.matrix, &progress),
        NPU_STATUS_SUCCESS);
    for (row = 0u; row < direct_m; row++) {
        for (col = 0u; col < direct_n; col++) {
            int32_t expected = 0;
            uint32_t address;
            uint32_t raw;
            int32_t actual;

            for (k = 0u; k < direct_k; k++) {
                int32_t a =
                    (int32_t)((row * 3u + k * 5u + 1u) % 13u) - 6;
                int32_t b =
                    (int32_t)((k * 7u + col * 2u + 3u) % 11u) - 5;

                expected += a * b;
            }
            address = direct_c_addr + (col / 2u) * 128u + row * 8u +
                (col % 2u) * 4u;
            raw = (uint32_t)inline_l1[address] |
                ((uint32_t)inline_l1[address + 1u] << 8u) |
                ((uint32_t)inline_l1[address + 2u] << 16u) |
                ((uint32_t)inline_l1[address + 3u] << 24u);
            actual = (int32_t)raw;
            TEST_CHECK(actual == expected * 2);
        }
    }
    return 0;
}

static int inline_test_direct_matrix_int4_tail(
    npu_model_t *model,
    npu_wire_limits_t *limits)
{
    enum {
        direct_m = 1u,
        direct_n = 3u,
        direct_k = 17u,
        direct_a_addr = 0x30000u,
        direct_b_addr = 0x31000u,
        direct_c_addr = 0x32000u
    };
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;
    uint32_t col;
    uint32_t k;

    (void)memset(&inline_l1[direct_a_addr], 0, 256u);
    (void)memset(&inline_l1[direct_b_addr], 0, 256u);
    (void)memset(&inline_l1[direct_c_addr], 0, 1024u);
    inline_payload_set(payload, 66u, 14u, direct_a_addr >> 6u);
    inline_payload_set(payload, 52u, 14u, direct_b_addr >> 6u);
    inline_payload_set(payload, 38u, 14u, direct_c_addr >> 6u);
    inline_payload_set(payload, 32u, 6u, direct_m - 1u);
    inline_payload_set(payload, 26u, 6u, direct_n - 1u);
    inline_payload_set(payload, 12u, 14u, direct_k - 1u);
    cmd = inline_command(
        payload, 34u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT4);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.m == direct_m);
    TEST_CHECK(request.desc.matrix.n == direct_n);
    TEST_CHECK(request.desc.matrix.k == direct_k);
    TEST_CHECK(request.desc.matrix.a.dtype == NPU_DTYPE_INT4);

    for (k = 0u; k < direct_k; k++) {
        int32_t value = (int32_t)((k * 3u + 1u) % 15u) - 7;
        uint32_t address = direct_a_addr + (k / 16u) * 128u +
            (k % 16u) / 2u;
        uint8_t nibble = (uint8_t)value & 0x0fu;

        if ((k & 1u) == 0u) {
            inline_l1[address] =
                (uint8_t)((inline_l1[address] & 0xf0u) | nibble);
        } else {
            inline_l1[address] =
                (uint8_t)((inline_l1[address] & 0x0fu) | (nibble << 4u));
        }
    }
    for (k = 0u; k < direct_k; k++) {
        for (col = 0u; col < direct_n; col++) {
            int32_t value =
                (int32_t)((k * 5u + col * 2u + 3u) % 15u) - 7;
            uint32_t address = direct_b_addr + (k / 16u) * 128u +
                col * 8u + (k % 16u) / 2u;
            uint8_t nibble = (uint8_t)value & 0x0fu;

            if ((k & 1u) == 0u) {
                inline_l1[address] =
                    (uint8_t)((inline_l1[address] & 0xf0u) | nibble);
            } else {
                inline_l1[address] =
                    (uint8_t)((inline_l1[address] & 0x0fu) | (nibble << 4u));
            }
        }
    }
    TEST_CHECK_STATUS(
        npu_matrix_execute(
            model, request.cmd.opcode, &request.desc.matrix, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == (uint64_t)direct_m * direct_n);
    for (col = 0u; col < direct_n; col++) {
        int32_t expected = 0;
        uint32_t address;
        uint32_t raw;

        for (k = 0u; k < direct_k; k++) {
            int32_t a = (int32_t)((k * 3u + 1u) % 15u) - 7;
            int32_t b =
                (int32_t)((k * 5u + col * 2u + 3u) % 15u) - 7;
            expected += a * b;
        }
        address = direct_c_addr + (col / 2u) * 128u +
            (col % 2u) * 4u;
        raw = (uint32_t)inline_l1[address] |
            ((uint32_t)inline_l1[address + 1u] << 8u) |
            ((uint32_t)inline_l1[address + 2u] << 16u) |
            ((uint32_t)inline_l1[address + 3u] << 24u);
        TEST_CHECK((int32_t)raw == expected);
    }
    return 0;
}

static int inline_test_direct_matrix_int4_compact_a(
    npu_model_t *model,
    npu_wire_limits_t *limits)
{
    enum {
        direct_n = 3u,
        direct_k = 32u,
        direct_a_addr = 0x30000u,
        direct_b_addr = 0x31000u,
        direct_c_addr = 0x32000u
    };
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;
    uint32_t col;
    uint32_t k;

    (void)memset(&inline_l1[direct_a_addr], 0x11, direct_k / 2u);
    (void)memset(&inline_l1[direct_b_addr], 0, 256u);
    (void)memset(&inline_l1[direct_c_addr], 0, 64u);
    inline_payload_set(payload, 66u, 14u, direct_a_addr >> 6u);
    inline_payload_set(payload, 52u, 14u, direct_b_addr >> 6u);
    inline_payload_set(payload, 38u, 14u, direct_c_addr >> 6u);
    inline_payload_set(payload, 26u, 6u, direct_n - 1u);
    inline_payload_set(payload, 12u, 14u, direct_k - 1u);
    inline_payload_set(payload, 1u, 1u, 1u);
    inline_payload_set(payload, 2u, 1u, 1u);
    cmd = inline_command(
        payload, 35u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT4);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.direct_compact_a == 1u);
    TEST_CHECK(request.desc.matrix.direct_compact_c == 1u);
    TEST_CHECK(request.desc.matrix.a.region_bytes == direct_k / 2u);
    TEST_CHECK(request.desc.matrix.c.region_bytes == 64u);

    for (k = 0u; k < direct_k; k++) {
        for (col = 0u; col < direct_n; col++) {
            uint32_t address = direct_b_addr + (k / 16u) * 128u +
                col * 8u + (k % 16u) / 2u;
            if ((k & 1u) == 0u) {
                inline_l1[address] =
                    (uint8_t)((inline_l1[address] & 0xf0u) | 1u);
            } else {
                inline_l1[address] =
                    (uint8_t)((inline_l1[address] & 0x0fu) | 0x10u);
            }
        }
    }
    TEST_CHECK_STATUS(
        npu_matrix_execute(
            model, request.cmd.opcode, &request.desc.matrix, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == direct_n);
    for (col = 0u; col < direct_n; col++) {
        uint32_t address = direct_c_addr + col * 4u;
        uint32_t raw = (uint32_t)inline_l1[address] |
            ((uint32_t)inline_l1[address + 1u] << 8u) |
            ((uint32_t)inline_l1[address + 2u] << 16u) |
            ((uint32_t)inline_l1[address + 3u] << 24u);
        TEST_CHECK((int32_t)raw == (int32_t)direct_k);
    }

    /* The restored W4A4 path shares the Matrix MQR1 epilogue.  Use identity
     * affine entries so the three packed INT8 outputs remain 32. */
    {
        uint32_t profile_addr = limits->param_l1_base + 1u * 64u;

        (void)memset(&inline_l1[profile_addr], 0, 192u);
        inline_store_u64(&inline_l1[profile_addr],
                         UINT64_C(0x000000053152514d));
        inline_store_u64(&inline_l1[profile_addr + 8u], 0u);
        inline_store_u64(&inline_l1[profile_addr + 16u],
                         UINT64_C(0x0000007ffffffF80));
        inline_store_u64(&inline_l1[profile_addr + 24u],
                         UINT64_C(0x0000001000000020));
        inline_store_u64(&inline_l1[profile_addr + 32u], 64u);
        for (col = 0u; col < 16u; col++) {
            inline_store_u64(
                &inline_l1[profile_addr + 64u + col * 8u],
                UINT64_C(0x0020001e40000000));
        }
        inline_payload_set(payload, 6u, 6u, 1u);
        cmd = inline_command(
            payload, 35u, NPU_ENGINE_MATRIX,
            NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT4);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.matrix.requant_enable == 1u);
        TEST_CHECK_STATUS(
            npu_matrix_execute(
                model, request.cmd.opcode, &request.desc.matrix, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == direct_n);
        for (col = 0u; col < direct_n; col++) {
            TEST_CHECK((int8_t)inline_l1[direct_c_addr + col] ==
                       (int32_t)direct_k);
        }
    }
    return 0;
}

static int inline_test_direct_matrix_w4a8(
    npu_model_t *model,
    npu_wire_limits_t *limits)
{
    enum {
        direct_n = 3u,
        direct_k = 17u,
        direct_a_addr = 0x30000u,
        direct_b_addr = 0x31000u,
        direct_c_addr = 0x32000u,
        direct_scale_addr = 0x32400u,
        direct_acc_addr = 0x32800u
    };
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;
    uint32_t col;
    uint32_t k;
    const float block_scales[3] = {0.25f, 0.5f, 0.125f};
    float expected_scaled[direct_n] = {0.0f, 0.0f, 0.0f};

    (void)memset(&inline_l1[direct_a_addr], 0, 24u);
    (void)memset(&inline_l1[direct_b_addr], 0, 192u);
    (void)memset(&inline_l1[direct_c_addr], 0, 64u);
    inline_payload_set(payload, 66u, 14u, direct_a_addr >> 6u);
    inline_payload_set(payload, 52u, 14u, direct_b_addr >> 6u);
    inline_payload_set(payload, 38u, 14u, direct_c_addr >> 6u);
    inline_payload_set(payload, 26u, 6u, direct_n - 1u);
    inline_payload_set(payload, 12u, 14u, direct_k - 1u);
    inline_payload_set(payload, 1u, 1u, 1u);
    inline_payload_set(payload, 2u, 1u, 1u);
    inline_payload_set(payload, 3u, 1u, 1u);
    cmd = inline_command(
        payload, 36u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.a.dtype == NPU_DTYPE_INT8);
    TEST_CHECK(request.desc.matrix.b.dtype == NPU_DTYPE_INT4);
    TEST_CHECK(request.desc.matrix.direct_b_int4 == 1u);
    TEST_CHECK(request.desc.matrix.a.region_bytes == 24u);
    TEST_CHECK(request.desc.matrix.b.region_bytes == 192u);
    TEST_CHECK(meta.matrix_last_tile_valid_k == 1u);
    TEST_CHECK(meta.matrix_a_pack_format == 12u);
    TEST_CHECK(meta.matrix_b_pack_format == 13u);

    inline_payload_set(payload, 6u, 6u, 3u);
    cmd = inline_command(
        payload, 36u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.requant_enable == 1u);
    TEST_CHECK(request.desc.matrix.requant_addr ==
               (uint64_t)limits->param_l1_base + 3u * 64u);
    TEST_CHECK(request.desc.matrix.requant_count == 16u);
    TEST_CHECK(request.desc.matrix.requant_region_bytes == 192u);

    inline_payload_set(payload, 36u, 2u, 3u);
    inline_payload_set(payload, 30u, 2u, 0u);
    inline_payload_set(payload, 6u, 6u, 9u);
    cmd = inline_command(
        payload, 36u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.m == 1u);
    TEST_CHECK(request.desc.matrix.n == direct_n);
    TEST_CHECK(request.desc.matrix.requant_addr ==
               (uint64_t)limits->param_l1_base + 777u * 64u);

    /* Restore the legacy INT32 path for the existing arithmetic check. */
    inline_payload_set(payload, 36u, 2u, 0u);
    inline_payload_set(payload, 30u, 2u, 0u);
    inline_payload_set(payload, 6u, 6u, 0u);
    cmd = inline_command(
        payload, 36u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);

    for (k = 0u; k < direct_k; k++) {
        int32_t value = (int32_t)((k * 29u + 130u) & 0xffu) - 128;
        inline_l1[direct_a_addr + (k / 8u) * 8u + (k % 8u)] =
            (uint8_t)value;
        for (col = 0u; col < direct_n; col++) {
            int32_t weight =
                (int32_t)((k * 5u + col * 3u + 1u) & 0x0fu) - 8;
            uint32_t address = direct_b_addr + (k / 8u) * 64u +
                (k % 8u) * 8u + col / 2u;
            uint8_t nibble = (uint8_t)weight & 0x0fu;
            if ((col & 1u) == 0u) {
                inline_l1[address] =
                    (uint8_t)((inline_l1[address] & 0xf0u) | nibble);
            } else {
                inline_l1[address] =
                    (uint8_t)((inline_l1[address] & 0x0fu) | (nibble << 4u));
            }
        }
    }
    TEST_CHECK_STATUS(
        npu_matrix_execute(
            model, request.cmd.opcode, &request.desc.matrix, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == direct_n);
    for (col = 0u; col < direct_n; col++) {
        int32_t expected = 0;
        uint32_t address = direct_c_addr + col * 4u;
        uint32_t raw;
        for (k = 0u; k < direct_k; k++) {
            int32_t activation =
                (int32_t)((k * 29u + 130u) & 0xffu) - 128;
            int32_t weight =
                (int32_t)((k * 5u + col * 3u + 1u) & 0x0fu) - 8;
            expected += activation * weight;
        }
        raw = (uint32_t)inline_l1[address] |
            ((uint32_t)inline_l1[address + 1u] << 8u) |
            ((uint32_t)inline_l1[address + 2u] << 16u) |
            ((uint32_t)inline_l1[address + 3u] << 24u);
        TEST_CHECK((int32_t)raw == expected);
    }

    /* Exercise the hardware-visible MQR1 profile through Direct Matrix,
     * including affine zero-point correction and packed INT8 writeback. */
    {
        uint32_t profile_addr = limits->param_l1_base + 1u * 64u;
        int32_t activation_sum = 0;

        TEST_CHECK(sizeof(npu_test_awq_mqr1_record) == 192u);
        (void)memcpy(&inline_l1[profile_addr],
                     npu_test_awq_mqr1_record,
                     sizeof(npu_test_awq_mqr1_record));
        for (k = 0u; k < direct_k; k++) {
            activation_sum +=
                (int32_t)((k * 29u + 130u) & 0xffu) - 128;
        }
        inline_payload_set(payload, 6u, 6u, 1u);
        cmd = inline_command(
            payload, 36u, NPU_ENGINE_MATRIX,
            NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        (void)memset(&inline_l1[direct_c_addr], 0, 64u);
        TEST_CHECK_STATUS(
            npu_matrix_execute(
                model, request.cmd.opcode, &request.desc.matrix, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == direct_n);
        for (col = 0u; col < direct_n; col++) {
            int32_t dot = 0;
            int32_t weight_sum = 0;
            int32_t expected;

            for (k = 0u; k < direct_k; k++) {
                int32_t activation =
                    (int32_t)((k * 29u + 130u) & 0xffu) - 128;
                int32_t weight =
                    (int32_t)((k * 5u + col * 3u + 1u) & 0x0fu) - 8;
                dot += activation * weight;
                weight_sum += weight;
            }
            expected = dot + 2 * activation_sum + 3 * weight_sum +
                direct_k * 6 + 3;
            if (expected < -128) {
                expected = -128;
            } else if (expected > 127) {
                expected = 127;
            }
            TEST_CHECK((int8_t)inline_l1[direct_c_addr + col] == expected);
        }
    }

    /* Native Q4_0 scale application needs one INT32 row per 32-K block.
     * The Matrix command produces all rows in one task; a later Complex
     * FP32_MAC chain applies the original block scales. */
    (void)memset(payload, 0, sizeof(payload));
    (void)memset(&inline_l1[direct_a_addr], 0, 72u);
    (void)memset(&inline_l1[direct_b_addr], 0, 576u);
    (void)memset(&inline_l1[direct_c_addr], 0xa5, 192u);
    inline_payload_set(payload, 66u, 14u, direct_a_addr >> 6u);
    inline_payload_set(payload, 52u, 14u, direct_b_addr >> 6u);
    inline_payload_set(payload, 38u, 14u, direct_c_addr >> 6u);
    inline_payload_set(payload, 26u, 6u, direct_n - 1u);
    inline_payload_set(payload, 12u, 14u, 65u - 1u);
    inline_payload_set(payload, 1u, 1u, 1u);
    inline_payload_set(payload, 2u, 1u, 1u);
    inline_payload_set(payload, 3u, 1u, 1u);
    inline_payload_set(payload, 4u, 1u, 1u);
    cmd = inline_command(
        payload, 37u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.direct_q4_block_partials == 1u);
    TEST_CHECK(request.desc.matrix.c.region_bytes == 192u);
    for (k = 0u; k < 65u; k++) {
        int32_t value = (int32_t)((k * 29u + 130u) & 0xffu) - 128;
        inline_l1[direct_a_addr + (k / 8u) * 8u + (k % 8u)] =
            (uint8_t)value;
        for (col = 0u; col < direct_n; col++) {
            int32_t weight =
                (int32_t)((k * 5u + col * 3u + 1u) & 0x0fu) - 8;
            uint32_t address = direct_b_addr + (k / 8u) * 64u +
                (k % 8u) * 8u + col / 2u;
            uint8_t nibble = (uint8_t)weight & 0x0fu;
            if ((col & 1u) == 0u) {
                inline_l1[address] =
                    (uint8_t)((inline_l1[address] & 0xf0u) | nibble);
            } else {
                inline_l1[address] =
                    (uint8_t)((inline_l1[address] & 0x0fu) | (nibble << 4u));
            }
        }
    }
    TEST_CHECK_STATUS(
        npu_matrix_execute(
            model, request.cmd.opcode, &request.desc.matrix, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 3u * direct_n);
    for (uint32_t block = 0u; block < 3u; block++) {
        uint32_t begin = block * 32u;
        uint32_t end = begin + 32u < 65u ? begin + 32u : 65u;
        for (col = 0u; col < direct_n; col++) {
            int32_t expected = 0;
            uint32_t address = direct_c_addr + block * 64u + col * 4u;
            uint32_t raw;
            for (k = begin; k < end; k++) {
                int32_t activation =
                    (int32_t)((k * 29u + 130u) & 0xffu) - 128;
                int32_t weight =
                    (int32_t)((k * 5u + col * 3u + 1u) & 0x0fu) - 8;
                expected += activation * weight;
            }
            raw = (uint32_t)inline_l1[address] |
                ((uint32_t)inline_l1[address + 1u] << 8u) |
                ((uint32_t)inline_l1[address + 2u] << 16u) |
                ((uint32_t)inline_l1[address + 3u] << 24u);
            TEST_CHECK((int32_t)raw == expected);
            expected_scaled[col] += (float)expected * block_scales[block];
        }
        for (col = direct_n; col < 16u; col++) {
            uint32_t raw;
            uint32_t address = direct_c_addr + block * 64u + col * 4u;

            memcpy(&raw, &inline_l1[address], sizeof(raw));
            TEST_CHECK(raw == 0u);
        }
    }

    /* Apply all native FP16-derived Q4_0 block scales with one static
     * cross-row Complex reduction command. */
    (void)memset(&inline_l1[direct_scale_addr], 0, 192u);
    (void)memset(&inline_l1[direct_acc_addr], 0, 64u);
    for (uint32_t block = 0u; block < 3u; block++) {
        for (col = 0u; col < direct_n; col++) {
            memcpy(&inline_l1[direct_scale_addr + block * 64u + col * 4u],
                   &block_scales[block], sizeof(block_scales[block]));
        }
    }
    (void)memset(payload, 0, sizeof(payload));
    inline_payload_set(payload, 64u, 16u, direct_c_addr >> 4u);
    inline_payload_set(payload, 48u, 16u, direct_scale_addr >> 4u);
    inline_payload_set(payload, 32u, 16u, direct_acc_addr >> 4u);
    inline_payload_set(payload, 27u, 5u, 2u);
    inline_payload_set(payload, 19u, 8u, direct_n - 1u);
    inline_payload_set(payload, 0u, 19u, 1u);
    cmd = inline_command(
        payload, 38u, NPU_ENGINE_COMPLEX,
        NPU_COMPLEX_FP32_REDUCE_MAC, NPU_DTYPE_INT32);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.complex.fp32_src0_i32 == 1u);
    TEST_CHECK(request.desc.complex.dst.region_bytes == 64u);
    TEST_CHECK_STATUS(
        npu_complex_execute(
            model, request.cmd.opcode,
            &request.desc.complex, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 3u * direct_n);
    for (col = 0u; col < direct_n; col++) {
        float actual;

        memcpy(&actual, &inline_l1[direct_acc_addr + col * 4u],
               sizeof(actual));
        TEST_CHECK(actual == expected_scaled[col]);
    }
    return 0;
}

static int inline_test_direct_matrix_w6a8(
    npu_model_t *model,
    npu_wire_limits_t *limits)
{
    enum {
        direct_n = 3u,
        direct_k = 33u,
        direct_a_addr = 0x33000u,
        direct_b_addr = 0x34000u,
        direct_c_addr = 0x35000u
    };
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;
    uint32_t block;
    uint32_t col;
    uint32_t k;

    (void)memset(&inline_l1[direct_a_addr], 0, 72u);
    (void)memset(&inline_l1[direct_b_addr], 0, 576u);
    (void)memset(&inline_l1[direct_c_addr], 0xa5, 192u);
    inline_payload_set(payload, 66u, 14u, direct_a_addr >> 6u);
    inline_payload_set(payload, 52u, 14u, direct_b_addr >> 6u);
    inline_payload_set(payload, 38u, 14u, direct_c_addr >> 6u);
    inline_payload_set(payload, 26u, 6u, direct_n - 1u);
    inline_payload_set(payload, 12u, 14u, direct_k - 1u);
    inline_payload_set(payload, 1u, 1u, 1u);
    inline_payload_set(payload, 2u, 1u, 1u);
    inline_payload_set(payload, 5u, 1u, 1u);
    cmd = inline_command(
        payload, 39u, NPU_ENGINE_MATRIX,
        NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.matrix.a.dtype == NPU_DTYPE_INT8);
    TEST_CHECK(request.desc.matrix.b.dtype == NPU_DTYPE_INT8);
    TEST_CHECK(request.desc.matrix.direct_b_int4 == 0u);
    TEST_CHECK(request.desc.matrix.direct_b_q6 == 1u);
    TEST_CHECK(request.desc.matrix.direct_q4_block_partials == 0u);
    TEST_CHECK(request.desc.matrix.a.region_bytes == 72u);
    TEST_CHECK(request.desc.matrix.b.region_bytes == 576u);
    TEST_CHECK(request.desc.matrix.c.region_bytes == 192u);
    TEST_CHECK(meta.matrix_last_tile_valid_k == 1u);
    TEST_CHECK(meta.matrix_a_pack_format == 7u);
    TEST_CHECK(meta.matrix_b_pack_format == 8u);

    for (k = 0u; k < direct_k; k++) {
        int32_t activation =
            (int32_t)((k * 29u + 130u) & 0xffu) - 128;
        inline_l1[direct_a_addr + (k / 4u) * 8u + (k % 4u)] =
            (uint8_t)activation;
        for (col = 0u; col < direct_n; col++) {
            int32_t weight =
                (int32_t)((k * 13u + col * 11u + 7u) & 0x3fu) - 32;
            uint32_t address = direct_b_addr + (k / 4u) * 64u +
                (k % 4u) * 16u + col;
            /* The upper two bits are padding and must not affect Q6. */
            inline_l1[address] = (uint8_t)(0xc0u | ((uint32_t)weight & 0x3fu));
        }
    }
    TEST_CHECK_STATUS(
        npu_matrix_execute(
            model, request.cmd.opcode, &request.desc.matrix, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 3u * direct_n);
    for (block = 0u; block < 3u; block++) {
        uint32_t begin = block * 16u;
        uint32_t end = begin + 16u < direct_k ? begin + 16u : direct_k;
        for (col = 0u; col < direct_n; col++) {
            int32_t expected = 0;
            uint32_t address = direct_c_addr + block * 64u + col * 4u;
            uint32_t raw;
            for (k = begin; k < end; k++) {
                int32_t activation =
                    (int32_t)((k * 29u + 130u) & 0xffu) - 128;
                int32_t weight =
                    (int32_t)((k * 13u + col * 11u + 7u) & 0x3fu) - 32;
                expected += activation * weight;
            }
            memcpy(&raw, &inline_l1[address], sizeof(raw));
            TEST_CHECK((int32_t)raw == expected);
        }
        for (col = direct_n; col < 16u; col++) {
            uint32_t raw;
            uint32_t address = direct_c_addr + block * 64u + col * 4u;
            memcpy(&raw, &inline_l1[address], sizeof(raw));
            TEST_CHECK(raw == 0u);
        }
    }
    return 0;
}

static int inline_test_complex(npu_model_t *model,
                               npu_wire_limits_t *limits)
{
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    uint64_t low;
    uint64_t high;
    uint64_t progress;
    uint32_t act_meta =
        (1u << 17u) |
        ((uint32_t)NPU_DTYPE_INT8 << 7u);

    inline_payload_set(payload, 64u, 16u, 0x140u);
    inline_payload_set(payload, 48u, 16u, 0u);
    inline_payload_set(payload, 32u, 16u, 0x150u);
    inline_payload_set(payload, 27u, 5u, 0u);
    inline_payload_set(payload, 19u, 8u, 3u);
    inline_payload_set(payload, 0u, 19u, act_meta);
    cmd = inline_command(
        payload, 4u, NPU_ENGINE_COMPLEX,
        NPU_COMPLEX_ACT, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.complex.function == NPU_FUNC_TANH);
    inline_l1[0x1400u] = 0u;
    inline_l1[0x1401u] = 1u;
    inline_l1[0x1402u] = (uint8_t)-1;
    inline_l1[0x1403u] = 2u;
    TEST_CHECK_STATUS(
        npu_complex_execute(
            model, request.cmd.opcode,
            &request.desc.complex, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 4u);

    memset(payload, 0, sizeof(payload));
    inline_payload_set(payload, 64u, 16u, 0x1b0u);
    inline_payload_set(payload, 48u, 16u, 0x1b4u);
    inline_payload_set(payload, 32u, 16u, 0x1b8u);
    inline_payload_set(payload, 27u, 5u, 0u);
    inline_payload_set(payload, 19u, 8u, 3u);
    cmd = inline_command(
        payload, 4u, NPU_ENGINE_COMPLEX,
        NPU_COMPLEX_ROPE, NPU_DTYPE_INT16);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.complex.function == NPU_FUNC_ROPE);
    TEST_CHECK(request.desc.complex.src1.addr == 0x1b40u);
    inline_l1[0x1b00u] = 0xe8u;
    inline_l1[0x1b01u] = 0x03u;
    inline_l1[0x1b02u] = 0xd0u;
    inline_l1[0x1b03u] = 0x07u;
    inline_l1[0x1b04u] = 0xb8u;
    inline_l1[0x1b05u] = 0x0bu;
    inline_l1[0x1b06u] = 0xa0u;
    inline_l1[0x1b07u] = 0x0fu;
    inline_l1[0x1b40u] = 0xffu;
    inline_l1[0x1b41u] = 0x7fu;
    inline_l1[0x1b42u] = 0u;
    inline_l1[0x1b43u] = 0u;
    inline_l1[0x1b44u] = 0u;
    inline_l1[0x1b45u] = 0u;
    inline_l1[0x1b46u] = 0xffu;
    inline_l1[0x1b47u] = 0x7fu;
    TEST_CHECK_STATUS(
        npu_complex_execute(
            model, request.cmd.opcode,
            &request.desc.complex, &progress),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 4u);
    TEST_CHECK((int16_t)((uint16_t)inline_l1[0x1b80u] |
                         ((uint16_t)inline_l1[0x1b81u] << 8u)) == 1000);
    TEST_CHECK((int16_t)((uint16_t)inline_l1[0x1b82u] |
                         ((uint16_t)inline_l1[0x1b83u] << 8u)) == -4000);
    payload[0] = 1u;
    cmd = inline_command(
        payload, 4u, NPU_ENGINE_COMPLEX,
        NPU_COMPLEX_ROPE, NPU_DTYPE_INT16);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(
        npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta),
        NPU_STATUS_BAD_DESC);

    {
        npu_qadd_params_t params = {
            .magic = NPU_QADD_PARAMS_MAGIC,
            .input0_offset = 3,
            .input1_offset = -5,
            .output_offset = -7,
            .input0_multiplier = INT32_C(1073741824),
            .input1_multiplier = INT32_C(1073741824),
            .output_multiplier = INT32_C(1073741824),
            .input0_shift = -1,
            .input1_shift = 0,
            .output_shift = -16,
            .left_shift = 20,
            .activation_min = INT8_MIN,
            .activation_max = INT8_MAX,
        };
        uint32_t qadd_meta =
            (UINT32_C(0x0180) << 3u) |
            ((uint32_t)NPU_BROADCAST_SCALAR << 1u) | 1u;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x140u);
        inline_payload_set(payload, 48u, 16u, 0x141u);
        inline_payload_set(payload, 32u, 16u, 0x142u);
        inline_payload_set(payload, 27u, 5u, 1u);
        inline_payload_set(payload, 19u, 8u, 3u);
        inline_payload_set(payload, 0u, 19u, qadd_meta);
        cmd = inline_command(
            payload, 4u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_ADD_RESCALE, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.quantized_add == 1u);
        TEST_CHECK(request.desc.complex.quant_params_addr == 0x1800u);
        TEST_CHECK(request.desc.complex.src1_broadcast ==
                   NPU_BROADCAST_SCALAR);
        memcpy(&inline_l1[0x1800u], &params, sizeof(params));
        inline_l1[0x1400u] = (uint8_t)-10;
        inline_l1[0x1401u] = 3u;
        inline_l1[0x1402u] = 20u;
        inline_l1[0x1403u] = 127u;
        inline_l1[0x1404u] = (uint8_t)-20;
        inline_l1[0x1405u] = 0u;
        inline_l1[0x1406u] = 50u;
        inline_l1[0x1407u] = 100u;
        inline_l1[0x1410u] = 10u;
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        TEST_CHECK((int8_t)inline_l1[0x1420u] == -1);
        TEST_CHECK((int8_t)inline_l1[0x1421u] == 25);
        TEST_CHECK((int8_t)inline_l1[0x1422u] == 59);
        TEST_CHECK((int8_t)inline_l1[0x1423u] == 127);
        TEST_CHECK((int8_t)inline_l1[0x1424u] == -21);
        TEST_CHECK((int8_t)inline_l1[0x1425u] == 19);
        TEST_CHECK((int8_t)inline_l1[0x1426u] == 119);
        TEST_CHECK((int8_t)inline_l1[0x1427u] == 127);
    }
    {
        npu_qmul_params_t params = {
            .magic = NPU_QMUL_PARAMS_MAGIC,
            .output_multiplier = INT32_C(1073741824),
            .output_shift = 0,
            .activation_min = INT8_MIN,
            .activation_max = INT8_MAX,
        };
        uint32_t qmul_meta =
            (UINT32_C(0x0190) << 3u) |
            ((uint32_t)NPU_BROADCAST_SCALAR << 1u) | 1u;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x140u);
        inline_payload_set(payload, 48u, 16u, 0x141u);
        inline_payload_set(payload, 32u, 16u, 0x144u);
        inline_payload_set(payload, 27u, 5u, 1u);
        inline_payload_set(payload, 19u, 8u, 3u);
        inline_payload_set(payload, 0u, 19u, qmul_meta);
        cmd = inline_command(
            payload, 5u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_MUL_RESCALE, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.quantized_mul == 1u);
        TEST_CHECK(request.desc.complex.quant_params_addr == 0x1900u);
        TEST_CHECK(request.desc.complex.src1_broadcast ==
                   NPU_BROADCAST_SCALAR);
        memcpy(&inline_l1[0x1900u], &params, sizeof(params));
        inline_l1[0x1410u] = 10u;
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        TEST_CHECK((int8_t)inline_l1[0x1440u] == -50);
        TEST_CHECK((int8_t)inline_l1[0x1441u] == 15);
        TEST_CHECK((int8_t)inline_l1[0x1442u] == 100);
        TEST_CHECK((int8_t)inline_l1[0x1443u] == 127);
        TEST_CHECK((int8_t)inline_l1[0x1444u] == -100);
        TEST_CHECK((int8_t)inline_l1[0x1445u] == 0);
        TEST_CHECK((int8_t)inline_l1[0x1446u] == 127);
        TEST_CHECK((int8_t)inline_l1[0x1447u] == 127);
    }
    {
        static const int32_t source[8] = {
            -20, -5, -1, 0, 1, 5, 20, INT32_MAX
        };
        static const int8_t expected[8] = {
            -10, -5, -3, -3, -2, 0, 7, 10
        };
        npu_qrequant_params_t params = {
            .magic = NPU_QREQUANT_PARAMS_MAGIC,
            .output_offset = -3,
            .output_multiplier = INT32_C(1073741824),
            .output_shift = 0,
            .activation_min = -10,
            .activation_max = 10,
        };
        uint32_t qrequant_meta =
            (UINT32_C(0x0194) << 3u) |
            (UINT32_C(1) << 3u) |
            ((uint32_t)NPU_DTYPE_INT8 << 1u) | 1u;
        uint32_t index;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x150u);
        inline_payload_set(payload, 32u, 16u, 0x180u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 7u);
        inline_payload_set(payload, 0u, 19u, qrequant_meta);
        cmd = inline_command(
            payload, 6u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_REQUANTIZE, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.quantized_requant == 1u);
        TEST_CHECK(request.desc.complex.matrix_compact_a == 1u);
        TEST_CHECK(request.desc.complex.quant_params_addr == 0x1940u);
        TEST_CHECK(request.desc.complex.src0.dtype == NPU_DTYPE_INT32);
        TEST_CHECK(request.desc.complex.dst.dtype == NPU_DTYPE_INT8);
        TEST_CHECK(request.desc.complex.dst.row_stride_bytes == 16u);
        memcpy(&inline_l1[0x1500u], source, sizeof(source));
        memcpy(&inline_l1[0x1940u], &params, sizeof(params));
        memset(&inline_l1[0x1800u], 0xa5, 16u);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        for (index = 0u; index < 4u; index++) {
            TEST_CHECK((int8_t)inline_l1[0x1800u + index] == expected[index]);
            TEST_CHECK((int8_t)inline_l1[0x1808u + index] == expected[index + 4u]);
            TEST_CHECK(inline_l1[0x1804u + index] == 0xa5u);
            TEST_CHECK(inline_l1[0x180cu + index] == 0xa5u);
        }

        memset(&inline_l1[0x34000u], 0, 128u);
        memset(&inline_l1[0x35000u], 0, 64u);
        for (index = 0u; index < 8u; index++) {
            inline_l1[0x34000u + (index / 4u) * 64u +
                      (index % 4u) * 16u] = 1u;
        }
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 66u, 14u, 0x1800u >> 6u);
        inline_payload_set(payload, 52u, 14u, 0x34000u >> 6u);
        inline_payload_set(payload, 38u, 14u, 0x35000u >> 6u);
        inline_payload_set(payload, 12u, 14u, 7u);
        inline_payload_set(payload, 1u, 1u, 1u);
        inline_payload_set(payload, 2u, 1u, 1u);
        cmd = inline_command(
            payload, 7u, NPU_ENGINE_MATRIX,
            NPU_MATRIX_DIRECT_GEMM, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.matrix.direct_compact_a == 1u);
        TEST_CHECK_STATUS(
            npu_matrix_execute(
                model, request.cmd.opcode,
                &request.desc.matrix, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 1u);
        TEST_CHECK((int32_t)(
            (uint32_t)inline_l1[0x35000u] |
            ((uint32_t)inline_l1[0x35001u] << 8u) |
            ((uint32_t)inline_l1[0x35002u] << 16u) |
            ((uint32_t)inline_l1[0x35003u] << 24u)) == -6);
    }
    {
        static const int16_t source[10] = {
            2, -2, 6, -6, 14, 4, -4, 8, -8, 16
        };
        static const uint8_t expected[6] = {
            0xf1u, 0xd3u, 0x07u, 0xe2u, 0xc4u, 0x07u
        };
        npu_qrequant_params_t params = {
            .magic = NPU_QREQUANT_PARAMS_MAGIC,
            .output_offset = 0,
            .output_multiplier = INT32_C(1073741824),
            .output_shift = 0,
            .activation_min = -8,
            .activation_max = 7,
        };
        uint32_t qrequant_meta =
            (UINT32_C(0x01f0) << 3u) |
            ((uint32_t)NPU_DTYPE_INT4 << 1u) | 1u;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x1d0u);
        inline_payload_set(payload, 32u, 16u, 0x1e0u);
        inline_payload_set(payload, 27u, 5u, 1u);
        inline_payload_set(payload, 19u, 8u, 4u);
        inline_payload_set(payload, 0u, 19u, qrequant_meta);
        cmd = inline_command(
            payload, 7u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_REQUANTIZE, NPU_DTYPE_INT16);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.src0.row_stride_bytes == 10u);
        TEST_CHECK(request.desc.complex.dst.dtype == NPU_DTYPE_INT4);
        TEST_CHECK(request.desc.complex.dst.row_stride_bytes == 3u);
        memcpy(&inline_l1[0x1d00u], source, sizeof(source));
        memcpy(&inline_l1[0x1f00u], &params, sizeof(params));
        memset(&inline_l1[0x1e00u], 0xff, 8u);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 10u);
        TEST_CHECK(inline_l1[0x1e00u] == expected[0]);
        TEST_CHECK(inline_l1[0x1e01u] == expected[1]);
        TEST_CHECK(inline_l1[0x1e02u] == expected[2]);
        TEST_CHECK(inline_l1[0x1e03u] == expected[3]);
        TEST_CHECK(inline_l1[0x1e04u] == expected[4]);
        TEST_CHECK(inline_l1[0x1e05u] == expected[5]);
        TEST_CHECK(inline_l1[0x1e06u] == 0xffu);
    }
    {
        npu_qact_params_t params = {
            .magic = NPU_QACT_PARAMS_MAGIC,
            .input_scale_bits = UINT32_C(0x3f000000),
            .output_scale_bits = UINT32_C(0x3c000000),
            .input_zero_point = 10,
            .output_zero_point = -64,
            .input_clip_min_bits = UINT32_C(0xc1800000),
            .input_clip_max_bits = UINT32_C(0x41800000),
        };
        uint32_t qactivation_meta =
            (UINT32_C(0x0184) << 3u) |
            ((uint32_t)NPU_FUNC_SIGMOID << 1u) | 1u;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x140u);
        inline_payload_set(payload, 32u, 16u, 0x146u);
        inline_payload_set(payload, 27u, 5u, 1u);
        inline_payload_set(payload, 19u, 8u, 3u);
        inline_payload_set(payload, 0u, 19u, qactivation_meta);
        cmd = inline_command(
            payload, 5u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_ACT, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.quantized_activation == 1u);
        TEST_CHECK(request.desc.complex.quant_params_addr == 0x1840u);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_SIGMOID);
        memcpy(&inline_l1[0x1840u], &params, sizeof(params));
        inline_l1[0x1400u] = 2u;
        inline_l1[0x1401u] = 6u;
        inline_l1[0x1402u] = 10u;
        inline_l1[0x1403u] = 14u;
        inline_l1[0x1404u] = 18u;
        inline_l1[0x1405u] = 2u;
        inline_l1[0x1406u] = 6u;
        inline_l1[0x1407u] = 10u;
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        TEST_CHECK((int8_t)inline_l1[0x1460u] == -62);
        TEST_CHECK((int8_t)inline_l1[0x1461u] == -49);
        TEST_CHECK((int8_t)inline_l1[0x1462u] == 0);
        TEST_CHECK((int8_t)inline_l1[0x1463u] == 49);
        TEST_CHECK((int8_t)inline_l1[0x1464u] == 62);
        TEST_CHECK((int8_t)inline_l1[0x1465u] == -62);
        TEST_CHECK((int8_t)inline_l1[0x1466u] == -49);
        TEST_CHECK((int8_t)inline_l1[0x1467u] == 0);

        qactivation_meta =
            (UINT32_C(0x0184) << 3u) |
            ((uint32_t)NPU_FUNC_SILU << 1u) | UINT32_C(0x9);
        inline_payload_set(payload, 0u, 19u, qactivation_meta);
        cmd = inline_command(
            payload, 5u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_ACT, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_SILU_STREAM);
        TEST_CHECK(request.desc.complex.quant_params_addr == 0x1840u);
    }
    {
        npu_qsoftmax_params_t params = {
            .magic = NPU_QSOFTMAX_PARAMS_MAGIC,
            .input_scale_bits = UINT32_C(0x3e99999a),
            .output_scale_bits = UINT32_C(0x3b800000),
            .input_zero_point = -7,
            .output_zero_point = -128,
        };
        uint32_t qsoftmax_meta =
            (UINT32_C(0x0188) << 3u) | 1u;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x140u);
        inline_payload_set(payload, 32u, 16u, 0x148u);
        inline_payload_set(payload, 27u, 5u, 1u);
        inline_payload_set(payload, 19u, 8u, 3u);
        inline_payload_set(payload, 0u, 19u, qsoftmax_meta);
        cmd = inline_command(
            payload, 6u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_SOFTMAX, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.quantized_softmax == 1u);
        TEST_CHECK(request.desc.complex.quant_params_addr == 0x1880u);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_SOFTMAX);
        memcpy(&inline_l1[0x1880u], &params, sizeof(params));
        memset(&inline_l1[0x1400u], (uint8_t)-7, 8u);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        for (uint32_t index = 0u; index < 8u; index++) {
            TEST_CHECK((int8_t)inline_l1[0x1480u + index] == -64);
        }
    }
    {
        npu_qnorm_params_t params = {
            .magic = NPU_QNORM_PARAMS_MAGIC,
            .input_scale_bits = UINT32_C(0x3f800000),
            .gamma_scale_bits = UINT32_C(0x3f800000),
            .beta_scale_bits = UINT32_C(0x3f800000),
            .output_scale_bits = UINT32_C(0x3f800000),
            .epsilon_bits = UINT32_C(0x38d1b717),
            .input_zero_point = 5,
            .gamma_zero_point = 3,
            .beta_zero_point = -2,
            .output_zero_point = 10,
        };
        uint32_t qnorm_meta =
            (UINT32_C(0x018c) << 2u) | 1u;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x140u);
        inline_payload_set(payload, 48u, 16u, 0x150u);
        inline_payload_set(payload, 32u, 16u, 0x160u);
        inline_payload_set(payload, 19u, 8u, 1u);
        inline_payload_set(payload, 0u, 19u, qnorm_meta);
        cmd = inline_command(
            payload, 7u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_NORM, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.quantized_norm == 1u);
        TEST_CHECK(request.desc.complex.quant_params_addr == 0x18c0u);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_LAYERNORM);
        TEST_CHECK(request.desc.complex.src1.addr == 0x1500u);
        TEST_CHECK(request.desc.complex.src2.addr == 0x1540u);
        memcpy(&inline_l1[0x18c0u], &params, sizeof(params));
        inline_l1[0x1400u] = 4u;
        inline_l1[0x1401u] = 6u;
        inline_l1[0x1500u] = 4u;
        inline_l1[0x1501u] = 4u;
        inline_l1[0x1540u] = (uint8_t)-2;
        inline_l1[0x1541u] = (uint8_t)-2;
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 2u);
        TEST_CHECK((int8_t)inline_l1[0x1600u] == 9);
        TEST_CHECK((int8_t)inline_l1[0x1601u] == 11);
        params.reserved[0] = 1u;
        memcpy(&inline_l1[0x18c0u], &params, sizeof(params));
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_BAD_DESC);
    }
    {
        static const uint32_t raw_input[4] = {
            UINT32_C(0x3f800000), UINT32_C(0x3f800000),
            UINT32_C(0x3f800000), UINT32_C(0x3f800000)
        };
        static const uint32_t raw_gamma[4] = {
            UINT32_C(0x40000000), UINT32_C(0x40000000),
            UINT32_C(0x40000000), UINT32_C(0x40000000)
        };
        uint32_t value;
        uint32_t element;

        memcpy(&inline_l1[0x1680u], raw_input, sizeof(raw_input));
        memcpy(&inline_l1[0x16c0u], raw_gamma, sizeof(raw_gamma));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x168u);
        inline_payload_set(payload, 48u, 16u, 0x16cu);
        inline_payload_set(payload, 32u, 16u, 0x170u);
        inline_payload_set(payload, 19u, 8u, 3u);
        inline_payload_set(payload, 0u, 19u,
                           (UINT32_C(1) << 18u) | (UINT32_C(2) << 2u) | 2u);
        cmd = inline_command(
            payload, 8u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_NORM, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_RMSNORM);
        TEST_CHECK(request.desc.complex.fp32_src0_i32 == 1u);
        TEST_CHECK(request.desc.complex.src0_scale == 1.0f);
        TEST_CHECK(request.desc.complex.src1_scale == 1.0f);
        TEST_CHECK(request.desc.complex.dst_scale == 1.0f);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 4u);
        for (element = 0u; element < 4u; element++) {
            memcpy(&value, &inline_l1[0x1700u + element * 4u], sizeof(value));
            TEST_CHECK(value >= UINT32_C(0x3ff00000));
            TEST_CHECK(value <= UINT32_C(0x40000000));
        }

        /* Raw RMSNorm reuses meta[6:4] for slice roles.  A two-piece row
         * verifies that inline decode resets dst_scale to one instead of
         * treating that role as a legacy fixed-point exponent. */
        {
            static const uint8_t raw_roles[4] = {
                NPU_COMPLEX_SLICE_REDUCE0_PARTIAL,
                NPU_COMPLEX_SLICE_REDUCE0_FINAL,
                NPU_COMPLEX_SLICE_OUTPUT_PARTIAL,
                NPU_COMPLEX_SLICE_OUTPUT_FINAL,
            };
            uint32_t stage;

            memcpy(&inline_l1[0x1740u], raw_input, sizeof(raw_input));
            memcpy(&inline_l1[0x1750u], raw_input, sizeof(raw_input));
            memcpy(&inline_l1[0x1780u], raw_gamma, sizeof(raw_gamma));
            memcpy(&inline_l1[0x1790u], raw_gamma, sizeof(raw_gamma));
            memset(&inline_l1[0x17c0u], 0, 32u);
            progress = 0u;
            for (stage = 0u; stage < 4u; stage++) {
                uint32_t half = stage & 1u;
                uint32_t raw_meta = (UINT32_C(1) << 18u) |
                    ((uint32_t)raw_roles[stage] << 4u) |
                    (UINT32_C(2) << 2u) | 2u;

                memset(payload, 0, sizeof(payload));
                inline_payload_set(payload, 64u, 16u, 0x174u + half);
                inline_payload_set(payload, 48u, 16u, 0x178u + half);
                inline_payload_set(payload, 32u, 16u, 0x17cu + half);
                inline_payload_set(payload, 19u, 8u, 3u);
                inline_payload_set(payload, 0u, 19u, raw_meta);
                cmd = inline_command(
                    payload, (uint16_t)(9u + stage), NPU_ENGINE_COMPLEX,
                    NPU_COMPLEX_NORM, NPU_DTYPE_INT32);
                inline_wire(&cmd, wire, &low, &high);
                TEST_CHECK_STATUS(
                    npu_wire_decode_task(
                        wire, sizeof(wire), (const uint8_t *)0, 0u,
                        limits, &request, &meta),
                    NPU_STATUS_SUCCESS);
                TEST_CHECK(request.desc.complex.slice_role == raw_roles[stage]);
                TEST_CHECK(request.desc.complex.dst_scale == 1.0f);
                TEST_CHECK_STATUS(
                    npu_complex_execute(
                        model, request.cmd.opcode,
                        &request.desc.complex, &progress),
                    NPU_STATUS_SUCCESS);
            }
            TEST_CHECK(progress == 4u);
            for (element = 0u; element < 8u; element++) {
                memcpy(&value, &inline_l1[0x17c0u + element * 4u],
                       sizeof(value));
                TEST_CHECK(value >= UINT32_C(0x3ff00000));
                TEST_CHECK(value <= UINT32_C(0x40000000));
            }
        }

        /* Raw slice roles leave [15:7] reserved; reject a legacy scale bit. */
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x168u);
        inline_payload_set(payload, 48u, 16u, 0x16cu);
        inline_payload_set(payload, 32u, 16u, 0x170u);
        inline_payload_set(payload, 19u, 8u, 3u);
        inline_payload_set(payload, 0u, 19u,
                           (UINT32_C(1) << 18u) | (UINT32_C(2) << 2u) | 2u);
        inline_payload_set(payload, 7u, 1u, 1u);
        cmd = inline_command(
            payload, 13u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_NORM, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_BAD_DESC);
    }
    {
        static const uint8_t roles[6] = {
            NPU_COMPLEX_SLICE_REDUCE0_PARTIAL,
            NPU_COMPLEX_SLICE_REDUCE0_FINAL,
            NPU_COMPLEX_SLICE_REDUCE1_PARTIAL,
            NPU_COMPLEX_SLICE_REDUCE1_FINAL,
            NPU_COMPLEX_SLICE_OUTPUT_PARTIAL,
            NPU_COMPLEX_SLICE_OUTPUT_FINAL,
        };
        npu_qsoftmax_params_t params = {
            .magic = NPU_QSOFTMAX_PARAMS_MAGIC,
            .input_scale_bits = UINT32_C(0x3f800000),
            .output_scale_bits = UINT32_C(0x3c000000),
        };
        uint32_t stage;

        memcpy(&inline_l1[0x1900u], &params, sizeof(params));
        memset(&inline_l1[0x1a00u], 0, 16u);
        memset(&inline_l1[0x1a10u], 0, 16u);
        memset(&inline_l1[0x1b00u], 0, 16u);
        memset(&inline_l1[0x1b10u], 0, 16u);
        for (stage = 0u; stage < 6u; stage++) {
            uint32_t half = stage & 1u;
            uint32_t qsoftmax_meta =
                (UINT32_C(0x0190) << 3u) |
                ((uint32_t)roles[stage] << 1u) | 1u;

            memset(payload, 0, sizeof(payload));
            inline_payload_set(payload, 64u, 16u, 0x1a0u + half);
            inline_payload_set(payload, 32u, 16u, 0x1b0u + half);
            inline_payload_set(payload, 19u, 8u, 15u);
            inline_payload_set(payload, 0u, 19u, qsoftmax_meta);
            cmd = inline_command(
                payload, (uint16_t)(20u + stage), NPU_ENGINE_COMPLEX,
                NPU_COMPLEX_SOFTMAX, NPU_DTYPE_INT8);
            inline_wire(&cmd, wire, &low, &high);
            TEST_CHECK_STATUS(
                npu_wire_decode_task(
                    wire, sizeof(wire), (const uint8_t *)0, 0u,
                    limits, &request, &meta),
                NPU_STATUS_SUCCESS);
            TEST_CHECK(request.desc.complex.slice_role == roles[stage]);
            TEST_CHECK(request.desc.complex.quant_params_addr == 0x1900u);
            TEST_CHECK_STATUS(
                npu_complex_execute(
                    model, request.cmd.opcode,
                    &request.desc.complex, &progress),
                NPU_STATUS_SUCCESS);
            TEST_CHECK(progress == (stage >= 4u ? 16u : 0u));
        }
        for (stage = 0u; stage < 32u; stage++) {
            uint32_t address = stage < 16u
                ? 0x1b00u + stage : 0x1b10u + stage - 16u;
            TEST_CHECK((int8_t)inline_l1[address] == 4);
        }
        TEST_CHECK(model->cme_slice_active == 0u);
    }
    {
        static const uint8_t roles[4] = {
            NPU_COMPLEX_SLICE_REDUCE0_PARTIAL,
            NPU_COMPLEX_SLICE_REDUCE0_FINAL,
            NPU_COMPLEX_SLICE_OUTPUT_PARTIAL,
            NPU_COMPLEX_SLICE_OUTPUT_FINAL,
        };
        npu_qnorm_params_t params = {
            .magic = NPU_QNORM_PARAMS_MAGIC,
            .input_scale_bits = UINT32_C(0x3f800000),
            .gamma_scale_bits = UINT32_C(0x3f800000),
            .beta_scale_bits = 0u,
            .output_scale_bits = UINT32_C(0x3e800000),
            .epsilon_bits = UINT32_C(0x358637bd),
        };
        uint32_t stage;

        memcpy(&inline_l1[0x1940u], &params, sizeof(params));
        memset(&inline_l1[0x1c00u], 1, 16u);
        memset(&inline_l1[0x1c10u], 2, 16u);
        memset(&inline_l1[0x1d00u], 1, 16u);
        memset(&inline_l1[0x1d10u], 1, 16u);
        memset(&inline_l1[0x1e00u], 0, 16u);
        memset(&inline_l1[0x1e10u], 0, 16u);
        for (stage = 0u; stage < 4u; stage++) {
            uint32_t half = stage & 1u;
            uint32_t qnorm_meta = (UINT32_C(1) << 18u) |
                (UINT32_C(0x0194) << 2u) |
                ((uint32_t)roles[stage] << 1u) | 1u;

            memset(payload, 0, sizeof(payload));
            inline_payload_set(payload, 64u, 16u, 0x1c0u + half);
            inline_payload_set(payload, 48u, 16u, 0x1d0u + half);
            inline_payload_set(payload, 32u, 16u, 0x1e0u + half);
            inline_payload_set(payload, 19u, 8u, 15u);
            inline_payload_set(payload, 0u, 19u, qnorm_meta);
            cmd = inline_command(
                payload, (uint16_t)(30u + stage), NPU_ENGINE_COMPLEX,
                NPU_COMPLEX_NORM, NPU_DTYPE_INT8);
            inline_wire(&cmd, wire, &low, &high);
            TEST_CHECK_STATUS(
                npu_wire_decode_task(
                    wire, sizeof(wire), (const uint8_t *)0, 0u,
                    limits, &request, &meta),
                NPU_STATUS_SUCCESS);
            TEST_CHECK(request.desc.complex.slice_role == roles[stage]);
            TEST_CHECK(request.desc.complex.quant_params_addr == 0x1940u);
            TEST_CHECK_STATUS(
                npu_complex_execute(
                    model, request.cmd.opcode,
                    &request.desc.complex, &progress),
                NPU_STATUS_SUCCESS);
            TEST_CHECK(progress == (stage >= 2u ? 16u : 0u));
        }
        for (stage = 0u; stage < 16u; stage++) {
            TEST_CHECK((int8_t)inline_l1[0x1e00u + stage] == 3);
            TEST_CHECK((int8_t)inline_l1[0x1e10u + stage] == 5);
        }
        TEST_CHECK(model->cme_slice_active == 0u);
    }
    {
        static const uint32_t lhs[4] = {
            UINT32_C(0x3f800000), UINT32_C(0x3f000000),
            UINT32_C(0x7f800000), UINT32_C(0)
        };
        static const uint32_t rhs[4] = {
            UINT32_C(0x40000000), UINT32_C(0xbe800000),
            UINT32_C(0xff800000), UINT32_C(0)
        };
        static const uint32_t expected[3] = {
            UINT32_C(0x40400000), UINT32_C(0x3e800000),
            UINT32_C(0x7fc00000)
        };
        uint32_t value;
        uint32_t element;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x200u);
        inline_payload_set(payload, 48u, 16u, 0x204u);
        inline_payload_set(payload, 32u, 16u, 0x208u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 2u);
        cmd = inline_command(
            payload, 4u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_ADD, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_FP32_ADD);
        TEST_CHECK(request.desc.complex.src0.row_stride_bytes == 16u);
        TEST_CHECK(request.desc.complex.src1.row_stride_bytes == 16u);
        TEST_CHECK(request.desc.complex.dst.row_stride_bytes == 16u);
        memcpy(&inline_l1[0x2000u], lhs, sizeof(lhs));
        memcpy(&inline_l1[0x2040u], rhs, sizeof(rhs));
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 3u);
        for (element = 0u; element < 3u; element++) {
            memcpy(&value, &inline_l1[0x2080u + element * 4u],
                   sizeof(value));
            TEST_CHECK(value == expected[element]);
        }
    }
    {
        static const uint16_t lhs[8] = {
            0x3c00u, 0x4000u, 0x4200u, 0x4400u,
            0xbc00u, 0xc000u, 0x3800u, 0x0000u
        };
        static const uint16_t one[8] = {
            0x3c00u, 0x3c00u, 0x3c00u, 0x3c00u,
            0x3c00u, 0x3c00u, 0x3c00u, 0x3c00u
        };
        static const uint16_t add_expected[8] = {
            0x4000u, 0x4200u, 0x4400u, 0x4500u,
            0x0000u, 0xbc00u, 0x3e00u, 0x3c00u
        };
        uint16_t value;
        uint32_t element;

        memcpy(&inline_l1[0x2100u], lhs, sizeof(lhs));
        memcpy(&inline_l1[0x2140u], one, sizeof(one));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x210u);
        inline_payload_set(payload, 48u, 16u, 0x214u);
        inline_payload_set(payload, 32u, 16u, 0x218u);
        inline_payload_set(payload, 19u, 8u, 7u);
        cmd = inline_command(payload, 44u, NPU_ENGINE_COMPLEX,
                             NPU_COMPLEX_FP32_ADD, NPU_DTYPE_INT16);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta), NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(npu_complex_execute(
            model, request.cmd.opcode, &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        for (element = 0u; element < 8u; element++) {
            memcpy(&value, &inline_l1[0x2180u + element * 2u], 2u);
            TEST_CHECK(value == add_expected[element]);
        }

        memcpy(&inline_l1[0x21c0u], one, sizeof(one));
        memcpy(&inline_l1[0x2200u], one, sizeof(one));
        memcpy(&inline_l1[0x2240u], one, sizeof(one));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x21cu);
        inline_payload_set(payload, 48u, 16u, 0x220u);
        inline_payload_set(payload, 32u, 16u, 0x224u);
        inline_payload_set(payload, 19u, 8u, 7u);
        cmd = inline_command(payload, 45u, NPU_ENGINE_COMPLEX,
                             NPU_COMPLEX_FP32_MAC, NPU_DTYPE_INT16);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta), NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(npu_complex_execute(
            model, request.cmd.opcode, &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        for (element = 0u; element < 8u; element++) {
            memcpy(&value, &inline_l1[0x2240u + element * 2u], 2u);
            TEST_CHECK(value == 0x4000u);
        }

        memcpy(&inline_l1[0x2280u], one, sizeof(one));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x228u);
        inline_payload_set(payload, 32u, 16u, 0x22cu);
        inline_payload_set(payload, 19u, 8u, 7u);
        cmd = inline_command(payload, 46u, NPU_ENGINE_COMPLEX,
                             NPU_COMPLEX_FP32_SUM, NPU_DTYPE_INT16);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta), NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(npu_complex_execute(
            model, request.cmd.opcode, &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 1u);
        memcpy(&value, &inline_l1[0x22c0u], 2u);
        TEST_CHECK(value == 0x4800u);
    }
    {
        static const uint32_t a32[3] = {
            UINT32_C(0x3fc00000), UINT32_C(0xbf800000),
            UINT32_C(0x7f800000)
        };
        static const uint32_t b32[3] = {
            UINT32_C(0x40000000), UINT32_C(0x40400000), UINT32_C(0)
        };
        static const uint32_t c32[3] = {
            UINT32_C(0xbf000000), UINT32_C(0x3f800000),
            UINT32_C(0x3f800000)
        };
        static const uint32_t expected32[3] = {
            UINT32_C(0x40200000), UINT32_C(0xc0000000),
            UINT32_C(0x7fc00000)
        };
        static const uint16_t a16[8] = {
            0x3c00u, 0xbc00u, 0x7bffu, 0x7c00u,
            0x0001u, 0x3c00u, 0x4000u, 0x4200u
        };
        static const uint16_t b16[8] = {
            0x4000u, 0x4200u, 0x4000u, 0x0000u,
            0x3c00u, 0x3c00u, 0x4000u, 0x4400u
        };
        static const uint16_t c16[8] = {
            0x3800u, 0x3c00u, 0x0000u, 0x3c00u,
            0x0000u, 0xbc00u, 0xc000u, 0xc600u
        };
        static const uint16_t expected16[8] = {
            0x4100u, 0xc000u, 0x7c00u, 0x7e00u,
            0x0001u, 0x0000u, 0x4000u, 0x4600u
        };
        uint32_t element;
        uint32_t value32;
        uint16_t value16;

        memcpy(&inline_l1[0x2600u], a32, sizeof(a32));
        memcpy(&inline_l1[0x2640u], b32, sizeof(b32));
        memcpy(&inline_l1[0x2680u], c32, sizeof(c32));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x260u);
        inline_payload_set(payload, 48u, 16u, 0x264u);
        inline_payload_set(payload, 32u, 16u, 0x268u);
        inline_payload_set(payload, 19u, 8u, 2u);
        cmd = inline_command(payload, 40u, NPU_ENGINE_COMPLEX,
                             NPU_COMPLEX_MIXED_FMA, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta), NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_MIXED_FMA);
        TEST_CHECK(request.desc.complex.src0.row_stride_bytes == 16u);
        TEST_CHECK_STATUS(npu_complex_execute(
            model, request.cmd.opcode, &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 3u);
        for (element = 0u; element < 3u; element++) {
            memcpy(&value32, &inline_l1[0x2680u + element * 4u], 4u);
            TEST_CHECK(value32 == expected32[element]);
        }

        memcpy(&inline_l1[0x2700u], a16, sizeof(a16));
        memcpy(&inline_l1[0x2740u], b16, sizeof(b16));
        memcpy(&inline_l1[0x2780u], c16, sizeof(c16));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x270u);
        inline_payload_set(payload, 48u, 16u, 0x274u);
        inline_payload_set(payload, 32u, 16u, 0x278u);
        inline_payload_set(payload, 19u, 8u, 7u);
        cmd = inline_command(payload, 41u, NPU_ENGINE_COMPLEX,
                             NPU_COMPLEX_MIXED_FMA, NPU_DTYPE_INT16);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta), NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_MIXED_FMA);
        TEST_CHECK(request.desc.complex.src0.row_stride_bytes == 16u);
        TEST_CHECK_STATUS(npu_complex_execute(
            model, request.cmd.opcode, &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 8u);
        for (element = 0u; element < 8u; element++) {
            memcpy(&value16, &inline_l1[0x2780u + element * 2u], 2u);
            TEST_CHECK(value16 == expected16[element]);
        }
    }
    {
        static const int32_t a32[2] = {24, -16};
        static const int32_t b32[2] = {32, 48};
        static const int32_t c32[2] = {-8, 8};
        static const int32_t expected_q4[2] = {40, -40};
        static const int32_t i2f_q4[2] = {40, -8};
        static const uint32_t expected_i2f[2] = {
            UINT32_C(0x40200000), UINT32_C(0xbf000000)
        };
        uint32_t element;
        uint32_t value;

        memcpy(&inline_l1[0x2a00u], a32, sizeof(a32));
        memcpy(&inline_l1[0x2a40u], b32, sizeof(b32));
        memcpy(&inline_l1[0x2a80u], c32, sizeof(c32));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x2a0u);
        inline_payload_set(payload, 48u, 16u, 0x2a4u);
        inline_payload_set(payload, 32u, 16u, 0x2a8u);
        inline_payload_set(payload, 19u, 8u, 1u);
        inline_payload_set(payload, 0u, 19u,
                           1u | (1u << 1u) | (4u << 2u) | (4u << 7u));
        cmd = inline_command(payload, 42u, NPU_ENGINE_COMPLEX,
                             NPU_COMPLEX_MIXED_FMA, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta), NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.mixed_input_fixed == 1u);
        TEST_CHECK(request.desc.complex.mixed_output_fixed == 1u);
        TEST_CHECK(request.desc.complex.mixed_input_fraction_bits == 4u);
        TEST_CHECK(request.desc.complex.mixed_output_fraction_bits == 4u);
        TEST_CHECK_STATUS(npu_complex_execute(
            model, request.cmd.opcode, &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 2u);
        for (element = 0u; element < 2u; element++) {
            memcpy(&value, &inline_l1[0x2a80u + element * 4u], 4u);
            TEST_CHECK((int32_t)value == expected_q4[element]);
        }

        memcpy(&inline_l1[0x2ac0u], i2f_q4, sizeof(i2f_q4));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x2acu);
        inline_payload_set(payload, 32u, 16u, 0x2b0u);
        inline_payload_set(payload, 19u, 8u, 1u);
        inline_payload_set(payload, 0u, 19u, 4u);
        cmd = inline_command(payload, 43u, NPU_ENGINE_COMPLEX,
                             NPU_COMPLEX_I2F, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta), NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_I2F);
        TEST_CHECK(request.desc.complex.mixed_input_fraction_bits == 4u);
        TEST_CHECK_STATUS(npu_complex_execute(
            model, request.cmd.opcode, &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 2u);
        for (element = 0u; element < 2u; element++) {
            memcpy(&value, &inline_l1[0x2b00u + element * 4u], 4u);
            TEST_CHECK(value == expected_i2f[element]);
        }

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x2b0u);
        inline_payload_set(payload, 32u, 16u, 0x2b4u);
        inline_payload_set(payload, 19u, 8u, 1u);
        inline_payload_set(payload, 0u, 19u, 0x24u);
        cmd = inline_command(payload, 44u, NPU_ENGINE_COMPLEX,
                             NPU_COMPLEX_I2F, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
            wire, sizeof(wire), (const uint8_t *)0, 0u,
            limits, &request, &meta), NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.mixed_output_fixed == 1u);
        TEST_CHECK(request.desc.complex.mixed_output_fraction_bits == 4u);
        TEST_CHECK_STATUS(npu_complex_execute(
            model, request.cmd.opcode, &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 2u);
        for (element = 0u; element < 2u; element++) {
            memcpy(&value, &inline_l1[0x2b40u + element * 4u], 4u);
            TEST_CHECK((int32_t)value == i2f_q4[element]);
        }
    }
    {
        uint32_t one = UINT32_C(0x3f800000);
        uint32_t value;
        uint32_t element;

        for (element = 0u; element < 256u; element++) {
            memcpy(&inline_l1[0x2100u + element * 4u],
                   &one, sizeof(one));
        }
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x210u);
        inline_payload_set(payload, 32u, 16u, 0x250u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 255u);
        cmd = inline_command(
            payload, 5u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_SUM, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_FP32_SUM);
        TEST_CHECK(request.desc.complex.src0.row_stride_bytes == 1024u);
        TEST_CHECK(request.desc.complex.dst.row_stride_bytes == 8u);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 1u);
        memcpy(&value, &inline_l1[0x2500u], sizeof(value));
        TEST_CHECK(value == UINT32_C(0x43800000));

        inline_payload_set(payload, 19u, 8u, 127u);
        inline_payload_set(payload, 14u, 3u,
                           NPU_COMPLEX_SLICE_REDUCE0_PARTIAL);
        cmd = inline_command(
            payload, 6u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_SUM, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 0u);
        inline_payload_set(payload, 64u, 16u, 0x230u);
        inline_payload_set(payload, 14u, 3u,
                           NPU_COMPLEX_SLICE_REDUCE0_FINAL);
        cmd = inline_command(
            payload, 7u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_SUM, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 1u);
        memcpy(&value, &inline_l1[0x2500u], sizeof(value));
        TEST_CHECK(value == UINT32_C(0x43800000));
    }
    {
        static const uint32_t fp32_logits[6] = {
            UINT32_C(0x3f800000), UINT32_C(0x41100000),
            UINT32_C(0xc0000000), UINT32_C(0x41000000),
            UINT32_C(0x41100000), UINT32_C(0x40e00000)
        };
        uint32_t value;
        uint32_t element;

        memset(&inline_l1[0x3000u], (uint8_t)-5, 512u);
        inline_l1[0x3000u + 3u] = 120u;
        inline_l1[0x3000u + 6u] = 120u;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x300u);
        inline_payload_set(payload, 32u, 16u, 0x320u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 7u);
        cmd = inline_command(
            payload, 8u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_ARGMAX, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_ARGMAX);
        TEST_CHECK(request.desc.complex.dst.dtype == NPU_DTYPE_INT32);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 1u);
        memcpy(&value, &inline_l1[0x3200u], sizeof(value));
        TEST_CHECK(value == 3u);

        memset(&inline_l1[0x3600u], (uint8_t)-8, 256u);
        inline_l1[0x3600u + 64u + 5u] = 125u;
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x360u);
        inline_payload_set(payload, 32u, 16u, 0x370u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 39u);
        inline_payload_set(payload, 12u, 1u, 1u);
        cmd = inline_command(
            payload, 9u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_ARGMAX, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.matrix_tiled_c_input == 1u);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        memcpy(&value, &inline_l1[0x3700u], sizeof(value));
        TEST_CHECK(value == 21u);

        inline_l1[0x3000u + 100u] = 126u;
        inline_l1[0x3100u + 44u] = 127u;
        inline_l1[0x3100u + 45u] = 127u;
        for (element = 8u; element < 100u; element++) {
            if (element != 44u && element != 45u) {
                inline_l1[0x3100u + element] = (uint8_t)-5;
            }
        }
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x300u);
        inline_payload_set(payload, 32u, 16u, 0x320u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 255u);
        inline_payload_set(payload, 14u, 3u,
                           NPU_COMPLEX_SLICE_REDUCE0_PARTIAL);
        cmd = inline_command(
            payload, 9u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_ARGMAX, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 0u);

        inline_payload_set(payload, 64u, 16u, 0x310u);
        inline_payload_set(payload, 14u, 3u,
                           NPU_COMPLEX_SLICE_REDUCE0_FINAL);
        cmd = inline_command(
            payload, 10u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_ARGMAX, NPU_DTYPE_INT8);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 1u);
        memcpy(&value, &inline_l1[0x3200u], sizeof(value));
        TEST_CHECK(value == 300u);
        TEST_CHECK(model->cme_slice_active == 0u);

        memcpy(&inline_l1[0x3400u], fp32_logits,
               sizeof(fp32_logits));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x340u);
        inline_payload_set(payload, 32u, 16u, 0x350u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 5u);
        inline_payload_set(payload, 13u, 1u, 1u);
        cmd = inline_command(
            payload, 11u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_ARGMAX, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.fp32_argmax_input == 1u);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 1u);
        memcpy(&value, &inline_l1[0x3500u], sizeof(value));
        TEST_CHECK(value == 1u);
    }
    {
        static const int32_t lhs[4] = {-2, 4, 7, 0};
        static const uint32_t scale[4] = {
            UINT32_C(0x3f000000), UINT32_C(0x3f000000),
            UINT32_C(0x3f000000), UINT32_C(0)
        };
        static const uint32_t accumulator[4] = {
            UINT32_C(0x3f800000), UINT32_C(0x3f800000),
            UINT32_C(0x3f800000), UINT32_C(0)
        };
        static const uint32_t expected[3] = {
            UINT32_C(0), UINT32_C(0x40400000), UINT32_C(0x40900000)
        };
        uint32_t value;
        uint32_t element;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x260u);
        inline_payload_set(payload, 48u, 16u, 0x264u);
        inline_payload_set(payload, 32u, 16u, 0x268u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 2u);
        inline_payload_set(payload, 0u, 1u, 1u);
        cmd = inline_command(
            payload, 8u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_MAC, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_FP32_MAC);
        TEST_CHECK(request.desc.complex.fp32_src0_i32 == 1u);
        TEST_CHECK(request.desc.complex.src0.row_stride_bytes == 16u);
        TEST_CHECK(request.desc.complex.src1.row_stride_bytes == 16u);
        TEST_CHECK(request.desc.complex.dst.row_stride_bytes == 16u);
        memcpy(&inline_l1[0x2600u], lhs, sizeof(lhs));
        memcpy(&inline_l1[0x2640u], scale, sizeof(scale));
        memcpy(&inline_l1[0x2680u], accumulator, sizeof(accumulator));
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 3u);
        for (element = 0u; element < 3u; element++) {
            memcpy(&value, &inline_l1[0x2680u + element * 4u],
                   sizeof(value));
            TEST_CHECK(value == expected[element]);
        }
    }
    {
        static const int32_t lhs[4] = {-2, 4, 7, 0};
        static const uint32_t scale[4] = {
            UINT32_C(0x3f000000), UINT32_C(0x3f000000),
            UINT32_C(0x3f000000), UINT32_C(0)
        };
        static const uint32_t row_scale[4] = {
            UINT32_C(0x40000000), UINT32_C(0),
            UINT32_C(0), UINT32_C(0)
        };
        static const uint32_t garbage[4] = {
            UINT32_C(0x42c80000), UINT32_C(0x42c80000),
            UINT32_C(0x42c80000), UINT32_C(0)
        };
        static const uint32_t expected[3] = {
            UINT32_C(0xc0000000), UINT32_C(0x40800000),
            UINT32_C(0x40e00000)
        };
        uint32_t value;
        uint32_t element;

        memcpy(&inline_l1[0x2600u], lhs, sizeof(lhs));
        memcpy(&inline_l1[0x2640u], scale, sizeof(scale));
        memcpy(&inline_l1[0x2680u], garbage, sizeof(garbage));
        memcpy(&inline_l1[0x26c0u], row_scale, sizeof(row_scale));
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x260u);
        inline_payload_set(payload, 48u, 16u, 0x264u);
        inline_payload_set(payload, 32u, 16u, 0x268u);
        inline_payload_set(payload, 27u, 5u, 0u);
        inline_payload_set(payload, 19u, 8u, 2u);
        inline_payload_set(payload, 3u, 16u, 0x26cu);
        inline_payload_set(payload, 0u, 3u, 7u);
        cmd = inline_command(
            payload, 8u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_MUL_SCALE, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_FP32_MAC);
        TEST_CHECK(request.desc.complex.fp32_src0_i32 == 1u);
        TEST_CHECK(request.desc.complex.fp32_row_scale_enable == 1u);
        TEST_CHECK(request.desc.complex.src1_broadcast ==
                   NPU_BROADCAST_FEATURE);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 3u);
        for (element = 0u; element < 3u; element++) {
            memcpy(&value, &inline_l1[0x2680u + element * 4u],
                   sizeof(value));
            TEST_CHECK(value == expected[element]);
        }
    }
    {
        static const int32_t partials[12] = {
            -2, 4, 7, 0,
            6, -2, 1, 0,
            1, 1, -3, 0
        };
        static const uint32_t scales[12] = {
            UINT32_C(0x3f000000), UINT32_C(0x3f000000),
            UINT32_C(0x3f000000), UINT32_C(0),
            UINT32_C(0x3f800000), UINT32_C(0x40000000),
            UINT32_C(0x3e800000), UINT32_C(0),
            UINT32_C(0x40000000), UINT32_C(0x3f000000),
            UINT32_C(0x3f800000), UINT32_C(0)
        };
        static const uint32_t accumulator[4] = {
            UINT32_C(0x3f800000), UINT32_C(0x3f800000),
            UINT32_C(0x3f800000), UINT32_C(0)
        };
        static const uint32_t expected[3] = {
            UINT32_C(0x41000000), UINT32_C(0xbf000000),
            UINT32_C(0x3fe00000)
        };
        uint32_t value;
        uint32_t element;

        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x270u);
        inline_payload_set(payload, 48u, 16u, 0x280u);
        inline_payload_set(payload, 32u, 16u, 0x290u);
        inline_payload_set(payload, 27u, 5u, 2u);
        inline_payload_set(payload, 19u, 8u, 2u);
        inline_payload_set(payload, 0u, 1u, 1u);
        cmd = inline_command(
            payload, 9u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_REDUCE_MAC, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function == NPU_FUNC_FP32_MAC);
        TEST_CHECK(request.desc.complex.fp32_src0_i32 == 1u);
        TEST_CHECK(request.desc.complex.rows == 3u);
        TEST_CHECK(request.desc.complex.src0.row_stride_bytes == 64u);
        TEST_CHECK(request.desc.complex.src1.row_stride_bytes == 64u);
        TEST_CHECK(request.desc.complex.dst.region_bytes == 64u);
        for (uint32_t row = 0u; row < 3u; row++) {
            memcpy(&inline_l1[0x2700u + row * 64u],
                   &partials[row * 4u], 3u * sizeof(partials[0]));
            memcpy(&inline_l1[0x2800u + row * 64u],
                   &scales[row * 4u], 3u * sizeof(scales[0]));
        }
        memcpy(&inline_l1[0x2900u], accumulator, sizeof(accumulator));
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 9u);
        for (element = 0u; element < 3u; element++) {
            memcpy(&value, &inline_l1[0x2900u + element * 4u],
                   sizeof(value));
            TEST_CHECK(value == expected[element]);
        }
    }
    {
        static const uint32_t source[4] = {
            UINT32_C(0x3f800000), UINT32_C(0xbf800000),
            UINT32_C(0x40400000), UINT32_C(0)
        };
        static const int8_t expected[3] = {3, -1, 4};
        npu_qfp32_requant_params_t params;
        uint32_t element;

        memset(&params, 0, sizeof(params));
        params.magic = NPU_QFP32_REQUANT_PARAMS_MAGIC;
        params.output_scale_bits = UINT32_C(0x3f000000);
        params.output_zero_point = 1;
        params.activation_min = -2;
        params.activation_max = 4;
        memset(payload, 0, sizeof(payload));
        inline_payload_set(payload, 64u, 16u, 0x270u);
        inline_payload_set(payload, 32u, 16u, 0x280u);
        inline_payload_set(payload, 19u, 8u, 2u);
        inline_payload_set(payload, 3u, 16u, 0x2c0u);
        inline_payload_set(payload, 1u, 2u, NPU_DTYPE_INT8);
        inline_payload_set(payload, 0u, 1u, 1u);
        cmd = inline_command(
            payload, 9u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_REQUANTIZE, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.function ==
                   NPU_FUNC_FP32_REQUANTIZE);
        TEST_CHECK(request.desc.complex.quantized_fp32_requant == 1u);
        TEST_CHECK(request.desc.complex.src0.row_stride_bytes == 16u);
        TEST_CHECK(request.desc.complex.dst.row_stride_bytes == 3u);
        memcpy(&inline_l1[0x2700u], source, sizeof(source));
        memcpy(&inline_l1[0x2c00u], &params, sizeof(params));
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 3u);
        for (element = 0u; element < 3u; element++) {
            TEST_CHECK((int8_t)inline_l1[0x2800u + element] ==
                       expected[element]);
        }

        inline_payload_set(payload, 32u, 16u, 0x284u);
        inline_payload_set(payload, 1u, 2u, NPU_DTYPE_INT4);
        cmd = inline_command(
            payload, 10u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_REQUANTIZE, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.dst.dtype == NPU_DTYPE_INT4);
        TEST_CHECK(request.desc.complex.dst.row_stride_bytes == 2u);
        memset(&inline_l1[0x2840u], 0xff, 4u);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 3u);
        TEST_CHECK(inline_l1[0x2840u] == 0xf3u);
        TEST_CHECK(inline_l1[0x2841u] == 0x04u);
        TEST_CHECK(inline_l1[0x2842u] == 0xffu);

        inline_payload_set(payload, 32u, 16u, 0x288u);
        inline_payload_set(payload, 1u, 2u, NPU_DTYPE_INT8);
        inline_payload_set(payload, 3u, 1u, 1u);
        cmd = inline_command(
            payload, 11u, NPU_ENGINE_COMPLEX,
            NPU_COMPLEX_FP32_REQUANTIZE, NPU_DTYPE_INT32);
        inline_wire(&cmd, wire, &low, &high);
        TEST_CHECK_STATUS(
            npu_wire_decode_task(
                wire, sizeof(wire), (const uint8_t *)0, 0u,
                limits, &request, &meta),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(request.desc.complex.matrix_compact_a == 1u);
        TEST_CHECK(request.desc.complex.quant_params_addr == 0x2c00u);
        TEST_CHECK(request.desc.complex.dst.row_stride_bytes == 8u);
        memset(&inline_l1[0x2880u], 0xa5, 8u);
        TEST_CHECK_STATUS(
            npu_complex_execute(
                model, request.cmd.opcode,
                &request.desc.complex, &progress),
            NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 3u);
        for (element = 0u; element < 3u; element++) {
            TEST_CHECK((int8_t)inline_l1[0x2880u + element] ==
                       expected[element]);
        }
        for (element = 3u; element < 8u; element++) {
            TEST_CHECK(inline_l1[0x2880u + element] == 0xa5u);
        }
    }
    memset(payload, 0, sizeof(payload));
    inline_payload_set(payload, 64u, 16u, 0x280u);
    inline_payload_set(payload, 48u, 16u, 0x300u);
    inline_payload_set(payload, 32u, 16u, 0x380u);
    inline_payload_set(payload, 27u, 5u, 0u);
    inline_payload_set(payload, 19u, 8u, 1u);
    cmd = inline_command(payload, 49u, NPU_ENGINE_COMPLEX,
                         NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                         NPU_DTYPE_INT32);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(npu_wire_decode_task(
                          wire, sizeof(wire), (const uint8_t *)0, 0u,
                          limits, &request, &meta), NPU_STATUS_SUCCESS);
    TEST_CHECK(request.cmd.opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV);
    TEST_CHECK(request.desc.complex.function == NPU_FUNC_ONLINE_SOFTMAX_PV);
    TEST_CHECK(request.desc.complex.stats_mode ==
               NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE);
    TEST_CHECK(request.desc.complex.src1.row_stride_bytes == 256u);
    TEST_CHECK(request.desc.complex.dst.region_bytes ==
               NPU_ONLINE_SOFTMAX_PV_STATE_BYTES);
    TEST_CHECK(request.desc.complex.valid_length == 2u);
    /* Raw FP32 keeps zero metadata for a full chunk; a nonzero low seven-bit
     * field gives a short final chunk without changing its packed row. */
    inline_payload_set(payload, 0u, 19u, 1u);
    cmd = inline_command(payload, 49u, NPU_ENGINE_COMPLEX,
                         NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                         NPU_DTYPE_INT32);
    inline_wire(&cmd, wire, &low, &high);
    TEST_CHECK_STATUS(npu_wire_decode_task(
                          wire, sizeof(wire), (const uint8_t *)0, 0u,
                          limits, &request, &meta), NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.complex.online_int16 == 0u);
    TEST_CHECK(request.desc.complex.valid_length == 1u);
    /* The reusable-program patcher follows the same raw convention: a full
     * chunk writes zero and a partial chunk writes its actual valid count. */
    inline_payload_set(payload, 0u, 19u, 0u);
    cmd = inline_command(payload, 49u, NPU_ENGINE_COMPLEX,
                         NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                         NPU_DTYPE_INT32);
    inline_wire(&cmd, wire, &low, &high);
    {
        uint64_t patched_low = 0u;
        uint64_t patched_high = 0u;
        TEST_CHECK_STATUS(npu_program_context_patch_apply_valid_length(
                              low, high, 1u, 0,
                              &patched_low, &patched_high),
                          NPU_STATUS_SUCCESS);
        TEST_CHECK((patched_low & UINT64_C(0x7f)) == UINT64_C(1));
        TEST_CHECK(patched_high == high);
        TEST_CHECK_STATUS(npu_program_context_patch_apply_valid_length(
                              low, high, 2u, 0,
                              &patched_low, &patched_high),
                          NPU_STATUS_SUCCESS);
        TEST_CHECK((patched_low & UINT64_C(0x7f)) == 0u);
    }

    {
        npu_complex_desc_t online = {0};
        union { float value; uint32_t bits; } bits;
        float expected[NPU_ONLINE_SOFTMAX_PV_LANES] = {0.0f};
        float scores[4] = {1.0f, 2.0f, 0.0f, 3.0f};
        float values[4][NPU_ONLINE_SOFTMAX_PV_LANES];
        float denominator = 0.0f;
        float max_score = 3.0f;
        uint32_t score_index;
        uint32_t lane;

        for (score_index = 0u; score_index < 4u; score_index++) {
            for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
                values[score_index][lane] =
                    (float)((int32_t)(score_index + 1u) * (int32_t)lane - 7);
                bits.value = values[score_index][lane];
                memcpy(&inline_l1[0x3000u +
                       (uint64_t)score_index * 256u + (uint64_t)lane * 4u],
                       &bits.bits, sizeof(bits.bits));
            }
            bits.value = scores[score_index];
            memcpy(&inline_l1[0x2800u + (uint64_t)score_index * 4u],
                   &bits.bits, sizeof(bits.bits));
            denominator += npu_exp_approx(scores[score_index] - max_score);
            for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
                expected[lane] += npu_exp_approx(scores[score_index] - max_score) *
                    values[score_index][lane];
            }
        }
        for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++)
            expected[lane] *= npu_reciprocal_approx(denominator);
        online.rows = 1u;
        online.length = 2u;
        online.valid_length = 2u;
        online.function = NPU_FUNC_ONLINE_SOFTMAX_PV;
        online.src0 = (npu_tensor_t){NPU_SPACE_L1, NPU_DTYPE_INT32,
            0x2800u, 8u, 8u, 4u, 0u};
        online.src1 = (npu_tensor_t){NPU_SPACE_L1, NPU_DTYPE_INT32,
            0x3000u, 4u * 256u, 256u, 4u, 0u};
        online.dst = (npu_tensor_t){NPU_SPACE_L1, NPU_DTYPE_INT32,
            0x3800u, NPU_ONLINE_SOFTMAX_PV_STATE_BYTES, 4u, 4u, 0u};
        online.round_mode = NPU_ROUND_NEAREST_EVEN;
        online.overflow_mode = NPU_OVERFLOW_SATURATE;
        online.scale_mode = NPU_SCALE_NONE;
        online.stats_mode = NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE;
        TEST_CHECK_STATUS(npu_complex_execute(
                              model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                              &online, &progress), NPU_STATUS_SUCCESS);
        online.src0.addr += 8u;
        online.src1.addr += 2u * 256u;
        online.src0.region_bytes = 8u;
        online.src1.region_bytes = 2u * 256u;
        online.stats_mode = NPU_ONLINE_SOFTMAX_PV_UPDATE;
        TEST_CHECK_STATUS(npu_complex_execute(
                              model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                              &online, &progress), NPU_STATUS_SUCCESS);
        online.stats_mode = NPU_ONLINE_SOFTMAX_PV_FINAL;
        TEST_CHECK_STATUS(npu_complex_execute(
                              model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                              &online, &progress), NPU_STATUS_SUCCESS);
        for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
            memcpy(&bits.bits, &inline_l1[0x3800u +
                   NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET +
                   (uint64_t)lane * 4u], sizeof(bits.bits));
            TEST_CHECK(test_abs_float(bits.value - expected[lane]) < 1.0e-5f);
        }
    }
    /* The compact attention contract carries INT16 scores and V rows with
     * independent power-of-two scales in the 19-bit inline metadata. */
    {
        uint16_t score_codes[4] = {2u, 4u, 0u, 6u};
        uint16_t value_codes[4][NPU_ONLINE_SOFTMAX_PV_LANES];
        float expected_int16[NPU_ONLINE_SOFTMAX_PV_LANES] = {0.0f};
        float denominator_int16 = 0.0f;
        float scores_int16[4] = {1.0f, 2.0f, 0.0f, 3.0f};
        uint32_t score_index;
        uint32_t lane;
        uint32_t meta_bits_int16 =
            UINT32_C(2) |
            (UINT32_C(0x0f) << 7u) | (UINT32_C(0x3e) << 11u);
        uint8_t int16_payload[10] = {0};
        npu_cmd_t int16_cmd;
        npu_task_request_t int16_request;
        npu_wire_meta_t int16_meta;
        uint64_t int16_low;
        uint64_t int16_high;
        memset(&inline_l1[0x4000u], 0, 16u);
        memset(&inline_l1[0x5000u], 0, 4u * 128u);
        memset(&inline_l1[0x5800u], 0, NPU_ONLINE_SOFTMAX_PV_STATE_BYTES);
        for (score_index = 0u; score_index < 4u; score_index++) {
            memcpy(&inline_l1[0x4000u + score_index * 2u],
                   &score_codes[score_index], sizeof(uint16_t));
            for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
                value_codes[score_index][lane] =
                    (uint16_t)((int32_t)(score_index + 1u) *
                               (int32_t)lane - 7) * 4u;
                memcpy(&inline_l1[0x5000u + score_index * 128u + lane * 2u],
                       &value_codes[score_index][lane], sizeof(uint16_t));
            }
            if (score_index < 3u) {
                denominator_int16 +=
                    npu_exp_approx(scores_int16[score_index] - 2.0f);
                for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
                    expected_int16[lane] +=
                        npu_exp_approx(scores_int16[score_index] - 2.0f) *
                        ((float)(int16_t)value_codes[score_index][lane] * 0.25f);
                }
            }
        }
        for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++)
            expected_int16[lane] *= npu_reciprocal_approx(denominator_int16);
        inline_payload_set(int16_payload, 64u, 16u, 0x400u);
        inline_payload_set(int16_payload, 48u, 16u, 0x500u);
        inline_payload_set(int16_payload, 32u, 16u, 0x580u);
        inline_payload_set(int16_payload, 27u, 5u, 0u);
        inline_payload_set(int16_payload, 19u, 8u, 3u);
        inline_payload_set(int16_payload, 0u, 19u, meta_bits_int16);
        int16_cmd = inline_command(int16_payload, 49u, NPU_ENGINE_COMPLEX,
                                   NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                                   NPU_DTYPE_INT16);
        inline_wire(&int16_cmd, wire, &int16_low, &int16_high);
        TEST_CHECK_STATUS(npu_wire_decode_task(
                              wire, sizeof(wire), (const uint8_t *)0, 0u,
                              limits, &int16_request, &int16_meta),
                          NPU_STATUS_SUCCESS);
        TEST_CHECK(int16_request.desc.complex.online_int16 == 1u);
        TEST_CHECK(int16_request.desc.complex.valid_length == 3u);
        TEST_CHECK(int16_request.desc.complex.src0.row_stride_bytes == 16u);
        TEST_CHECK(int16_request.desc.complex.src1.row_stride_bytes == 128u);
        TEST_CHECK(int16_request.desc.complex.src0_scale == 0.5f);
        TEST_CHECK(int16_request.desc.complex.src1_scale == 0.25f);
        int16_request.desc.complex.stats_mode =
            NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE;
        TEST_CHECK_STATUS(npu_complex_execute(
                              model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                              &int16_request.desc.complex, &progress),
                          NPU_STATUS_SUCCESS);
        int16_request.desc.complex.stats_mode = NPU_ONLINE_SOFTMAX_PV_FINAL;
        TEST_CHECK_STATUS(npu_complex_execute(
                              model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                              &int16_request.desc.complex, &progress),
                          NPU_STATUS_SUCCESS);
        for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
            union { float value; uint32_t bits; } result_bits;
            memcpy(&result_bits.bits, &inline_l1[0x5800u +
                   NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET + lane * 4u],
                   sizeof(result_bits.bits));
            TEST_CHECK(test_abs_float(result_bits.value - expected_int16[lane]) <
                       1.0e-5f);
        }
    }
    return 0;
}

static int inline_test_engine_adapter(
    npu_model_t *functional_model,
    npu_wire_limits_t *limits)
{
    uint8_t payload[10] = {0};
    uint8_t wire[NPU_WIRE_CMD_BYTES];
    npu_cmd_t cmd;
    npu_engine_cycle_t adapter;
    npu_engine_cycle_inputs_t inputs;
    npu_engine_cycle_outputs_t outputs;
    uint64_t low;
    uint64_t high;
    uint64_t metadata;
    uint64_t response_data = 0u;
    uint64_t done_first = 0u;
    uint8_t response_pending = 0u;
    uint8_t response_tag = 0u;
    uint8_t request_count = 0u;
    uint8_t saw_last = 0u;
    uint32_t cycle;

    inline_payload_set(payload, 64u, 16u, 0x160u);
    inline_payload_set(payload, 48u, 16u, 0x161u);
    inline_payload_set(payload, 16u, 16u, 0x162u);
    inline_payload_set(payload, 6u, 5u, 3u);
    cmd = inline_command(
        payload, 10u, NPU_ENGINE_VECTOR,
        NPU_VECTOR_ADD, NPU_DTYPE_INT8);
    inline_wire(&cmd, wire, &low, &high);
    inline_l1[0x1600u] = 1u;
    inline_l1[0x1601u] = 2u;
    inline_l1[0x1602u] = 3u;
    inline_l1[0x1603u] = 4u;
    inline_l1[0x1610u] = 10u;
    inline_l1[0x1611u] = 20u;
    inline_l1[0x1612u] = 30u;
    inline_l1[0x1613u] = 40u;

    TEST_CHECK_STATUS(
        npu_engine_cycle_init(
            &adapter, functional_model,
            NPU_ENGINE_VECTOR, limits),
        NPU_STATUS_SUCCESS);
    (void)memset(&inputs, 0, sizeof(inputs));
    inputs.reset_n = 1u;
    inputs.eng_req_valid_i = 1u;
    metadata =
        UINT64_C(10) |
        ((uint64_t)NPU_VECTOR_ADD << 12u) |
        (UINT64_C(1) << 44u);
    inputs.eng_req_data_i = metadata;
    npu_engine_cycle_step(&adapter, &inputs, &outputs);
    TEST_CHECK(outputs.eng_req_ready_o == 1u);

    for (cycle = 0u; cycle < 128u; cycle++) {
        (void)memset(&inputs, 0, sizeof(inputs));
        inputs.reset_n = 1u;
        inputs.desc_rd_req_ready_i = 1u;
        inputs.eng_done_ready_i = 1u;
        if (response_pending != 0u) {
            inputs.desc_rd_rsp_valid_i = 1u;
            inputs.desc_rd_rsp_data_i = response_data;
            inputs.desc_rd_rsp_tag_i = response_tag;
            inputs.desc_rd_rsp_status_i = NPU_ENGINE_DESC_OK;
        }
        npu_engine_cycle_step(&adapter, &inputs, &outputs);
        response_pending = 0u;
        if (outputs.desc_rd_req_valid_o != 0u) {
            TEST_CHECK(outputs.desc_rd_word_o < 2u);
            response_data =
                outputs.desc_rd_word_o == 0u ? low : high;
            response_tag = outputs.desc_rd_req_tag_o;
            response_pending = 1u;
            request_count++;
        }
        if (outputs.eng_done_valid_o != 0u) {
            if (outputs.eng_done_first_o != 0u) {
                done_first = outputs.eng_done_data_o;
            }
            if (outputs.eng_done_last_o != 0u) {
                saw_last = 1u;
                break;
            }
        }
    }
    TEST_CHECK(request_count == 2u);
    TEST_CHECK(saw_last != 0u);
    TEST_CHECK(((done_first >> 12u) & 0xffu) ==
               NPU_STATUS_SUCCESS);
    TEST_CHECK(inline_l1[0x1620u] == 11u);
    TEST_CHECK(inline_l1[0x1621u] == 22u);
    TEST_CHECK(inline_l1[0x1622u] == 33u);
    TEST_CHECK(inline_l1[0x1623u] == 44u);
    return 0;
}

static int inline_test_ts_without_dfu(void)
{
    uint8_t payload[10] = {0};
    npu_cmd_t cmd;
    npu_ts_cycle_t model;
    npu_ts_cycle_inputs_t inputs;
    npu_ts_cycle_outputs_t outputs;
    const npu_ts_task_entry_t *task;
    uint64_t low;
    uint64_t high;
    uint32_t index;

    inline_payload_set(payload, 64u, 16u, 0x100u);
    inline_payload_set(payload, 48u, 16u, 0x110u);
    inline_payload_set(payload, 16u, 16u, 0x120u);
    cmd = inline_command(
        payload, 9u, NPU_ENGINE_VECTOR,
        NPU_VECTOR_ADD, NPU_DTYPE_INT8);
    npu_cmd_encode(&cmd, &low, &high);
    npu_ts_cycle_init(&model);

    (void)memset(&inputs, 0, sizeof(inputs));
    inputs.reset_n = 1u;
    inputs.cfe.valid = 1u;
    inputs.cfe.data = low;
    inputs.cfe.first = 1u;
    for (index = 0u; index < NPU_TS_ENGINE_COUNT; index++) {
        inputs.engine[index].quiescent = 1u;
    }
    npu_ts_cycle_step(&model, &inputs, &outputs);
    TEST_CHECK(outputs.cfe.ready == 1u);

    (void)memset(&inputs, 0, sizeof(inputs));
    inputs.reset_n = 1u;
    inputs.cfe.valid = 1u;
    inputs.cfe.data = high;
    inputs.cfe.last = 1u;
    for (index = 0u; index < NPU_TS_ENGINE_COUNT; index++) {
        inputs.engine[index].quiescent = 1u;
    }
    npu_ts_cycle_step(&model, &inputs, &outputs);
    TEST_CHECK(outputs.cfe.ready == 1u);
    TEST_CHECK(model.dfu.valid == 0u);
    task = npu_ts_cycle_find_task(&model, 9u);
    TEST_CHECK(task != (const npu_ts_task_entry_t *)0);
    TEST_CHECK(task->cmd.inline_format == 1u);
    TEST_CHECK(task->fetch_started == 1u);
    TEST_CHECK(task->state == NPU_TS_TASK_CHECK_DESC);
    TEST_CHECK(model.desc_slot[task->desc_slot].bytes ==
               NPU_WIRE_CMD_BYTES);
    TEST_CHECK(inline_load_u64(
                   &model.desc_slot[task->desc_slot].data[0]) ==
               low);
    TEST_CHECK(inline_load_u64(
                   &model.desc_slot[task->desc_slot].data[8]) ==
               high);
    for (index = 0u; index < 4u; index++) {
        (void)memset(&inputs, 0, sizeof(inputs));
        inputs.reset_n = 1u;
        npu_ts_cycle_step(&model, &inputs, &outputs);
        TEST_CHECK(outputs.dfu.req_valid == 0u);
        if (outputs.engine[
                NPU_ENGINE_VECTOR - NPU_ENGINE_DMA].req_valid != 0u) {
            TEST_CHECK(
                ((outputs.engine[
                      NPU_ENGINE_VECTOR - NPU_ENGINE_DMA].req_data >>
                  44u) &
                 1u) == 1u);
            return 0;
        }
    }
    TEST_CHECK(0);
    return 0;
}

static int inline_test_context_guard(void)
{
    uint64_t low;
    uint64_t high;
    uint8_t is_guard;
    uint8_t take;
    uint16_t skip;

    low = UINT64_C(17) | (UINT64_C(3) << 48u);
    high = ((uint64_t)NPU_CMD_FIELD_CONTEXT_GUARD << 58u) |
           (UINT64_C(1) << 16u);
    TEST_CHECK_STATUS(npu_program_context_guard_decode(
        low, high, 16u, 17u, &is_guard, &take, &skip), NPU_STATUS_SUCCESS);
    TEST_CHECK(is_guard == 1u && take == 1u && skip == 3u);
    /* Preserve compatibility with the legacy hand-written sentinel while
     * compiler-generated guards keep the reserved header slice clear. */
    high |= UINT64_C(0xffffff) << 24u;
    TEST_CHECK_STATUS(npu_program_context_guard_decode(
        low, high, 16u, 17u, &is_guard, &take, &skip), NPU_STATUS_SUCCESS);
    TEST_CHECK(is_guard == 1u && take == 1u && skip == 3u);
    TEST_CHECK_STATUS(npu_program_context_guard_decode(
        low, high, 17u, 18u, &is_guard, &take, &skip), NPU_STATUS_SUCCESS);
    TEST_CHECK(take == 0u);
    high &= ~(UINT64_C(3) << 14u);
    high |= UINT64_C(1) << 14u;
    TEST_CHECK_STATUS(npu_program_context_guard_decode(
        low, high, 17u, 18u, &is_guard, &take, &skip), NPU_STATUS_SUCCESS);
    TEST_CHECK(take == 0u);
    TEST_CHECK_STATUS(npu_program_context_guard_decode(
        low, high, 18u, 18u, &is_guard, &take, &skip), NPU_STATUS_SUCCESS);
    TEST_CHECK(take == 1u);
    TEST_CHECK_STATUS(npu_program_context_guard_decode(
        0u, 0u, 262143u, 262144u, &is_guard, &take, &skip),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(is_guard == 0u && take == 0u && skip == 0u);
    TEST_CHECK_STATUS(npu_program_context_guard_decode(
        low & ~(UINT64_C(0xffff) << 48u), high, 17u, 18u,
        &is_guard, &take, &skip), NPU_STATUS_BAD_DESC);
    TEST_CHECK_STATUS(npu_program_context_guard_decode(
        low, high, 262144u, 262145u, &is_guard, &take, &skip),
        NPU_STATUS_BAD_DESC);
    return 0;
}

static int inline_test_context_patch(void)
{
    uint64_t patch_low;
    uint64_t patch_high;
    uint64_t command_low;
    uint64_t command_high;
    uint64_t patched_low;
    uint64_t patched_high;
    uint32_t aref;
    uint8_t is_patch;
    uint8_t target;
    uint8_t wrap_log2;
    uint16_t stride;
    uint16_t body_commands;
    int32_t position_bias;
    uint8_t loop_kind;
    uint8_t chunk_log2;

    /* Loop metadata keeps one physical chunk body independent of the maximum
     * context.  Marker 3 is BEGIN; marker 4 is END. */
    patch_low = (uint64_t)NPU_CONTEXT_LOOP_MAGIC |
                (UINT64_C(7) << 32u) | (UINT64_C(418) << 48u);
    patch_high = ((uint64_t)NPU_CMD_FIELD_CONTEXT_GUARD << 58u) |
                 (UINT64_C(0x03) << 16u);
    TEST_CHECK_STATUS(npu_program_context_loop_decode(
        patch_low, patch_high, &loop_kind, &body_commands, &chunk_log2),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(loop_kind == NPU_CONTEXT_LOOP_BEGIN &&
               body_commands == 418u && chunk_log2 == 7u);
    patch_low = (uint64_t)NPU_CONTEXT_LOOP_MAGIC;
    patch_high = ((uint64_t)NPU_CMD_FIELD_CONTEXT_GUARD << 58u) |
                 (UINT64_C(0x04) << 16u);
    TEST_CHECK_STATUS(npu_program_context_loop_decode(
        patch_low, patch_high, &loop_kind, &body_commands, &chunk_log2),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(loop_kind == NPU_CONTEXT_LOOP_END && body_commands == 0u);

    patch_low = (uint64_t)NPU_CONTEXT_PATCH_MAGIC | (UINT64_C(15) << 32u) |
                (UINT64_C(512) << 48u);
    patch_high = ((uint64_t)NPU_CMD_FIELD_CONTEXT_GUARD << 58u) |
                 (UINT64_C(0x02) << 16u);
    TEST_CHECK_STATUS(npu_program_context_patch_decode(
        patch_low, patch_high, &is_patch, &target, &wrap_log2, &stride,
        &position_bias),
        NPU_STATUS_SUCCESS);
    TEST_CHECK(is_patch == 1u && target == NPU_CONTEXT_PATCH_TARGET_SRC0_AREF &&
               wrap_log2 == 15u && stride == 512u && position_bias == 0);

    aref = UINT32_C(0x0a00100);
    command_low = ((uint64_t)(aref & 0xfffu) << 52u);
    command_high = ((uint64_t)(aref >> 12u) & UINT64_C(0xffff)) |
                   (UINT64_C(0x01) << 16u) |
                   (UINT64_C(0x15) << 58u);
    TEST_CHECK_STATUS(npu_program_context_patch_apply(
        command_low, command_high, 3u, target, wrap_log2, stride,
        position_bias,
        &patched_low, &patched_high), NPU_STATUS_SUCCESS);
    TEST_CHECK(((patched_low >> 52u) & UINT64_C(0xfff)) ==
               UINT64_C(0x700));
    TEST_CHECK((patched_high & UINT64_C(0xfff)) == UINT64_C(0xa00));
    /* A wrapped position is intentionally reduced before the byte offset is
     * formed.  The same descriptor therefore remains valid after a KV-ring
     * turn instead of spuriously tripping the 24-bit address limit. */
    TEST_CHECK_STATUS(npu_program_context_patch_apply(
        command_low, command_high, UINT32_C(0x10000), target, wrap_log2, stride,
        position_bias,
        &patched_low, &patched_high), NPU_STATUS_SUCCESS);
    TEST_CHECK(((patched_low >> 52u) & UINT64_C(0xfff)) ==
               UINT64_C(0x100));
    TEST_CHECK_STATUS(npu_program_context_patch_apply(
        command_low, command_high, UINT32_C(0x10000), target, 0u, stride, 0,
        &patched_low, &patched_high), NPU_STATUS_ADDR_FAULT);
    /* A chunk-local relocation can point 128 tokens behind the current
     * position.  The signed bias is applied before ring wrapping. */
    patch_low |= (UINT64_C(0xFFFFFF80) & UINT64_C(0xff)) << 40u;
    patch_high |= ((UINT64_C(0x3fffff) >> 8u) << 2u);
    TEST_CHECK_STATUS(npu_program_context_patch_decode(
        patch_low, patch_high, &is_patch, &target, &wrap_log2, &stride,
        &position_bias), NPU_STATUS_SUCCESS);
    TEST_CHECK(position_bias == -128);
    TEST_CHECK_STATUS(npu_program_context_patch_apply(
        command_low, command_high, 128u, target, wrap_log2, stride,
        position_bias, &patched_low, &patched_high), NPU_STATUS_SUCCESS);
    TEST_CHECK(((patched_low >> 52u) & UINT64_C(0xfff)) == UINT64_C(0x100));
    TEST_CHECK_STATUS(npu_program_context_patch_apply(
        command_low, command_high, 64u, target, wrap_log2, stride,
        position_bias, &patched_low, &patched_high), NPU_STATUS_ADDR_FAULT);

    /* Target 2 patches only the compact INT16 ONLINE_SOFTMAX_PV metadata.
     * A 128-token chunk at runtime position 129 has two valid entries when
     * its relative bias is -128; a full chunk uses the zero sentinel. */
    patch_low = (uint64_t)NPU_CONTEXT_PATCH_MAGIC;
    patch_high = ((uint64_t)NPU_CMD_FIELD_CONTEXT_GUARD << 58u) |
                 (UINT64_C(0x02) << 16u) |
                 (uint64_t)NPU_CONTEXT_PATCH_TARGET_ONLINE_VALID_LENGTH;
    patch_low |= (UINT64_C(0xFFFFFF80) & UINT64_C(0xff)) << 40u;
    patch_high |= ((UINT64_C(0x3fffff) >> 8u) << 2u);
    TEST_CHECK_STATUS(npu_program_context_patch_decode(
        patch_low, patch_high, &is_patch, &target, &wrap_log2, &stride,
        &position_bias), NPU_STATUS_SUCCESS);
    TEST_CHECK(is_patch == 1u && target ==
               NPU_CONTEXT_PATCH_TARGET_ONLINE_VALID_LENGTH && stride == 0u &&
               position_bias == -128);
    command_low = (UINT64_C(7) << 19u) | UINT64_C(7); /* length = 8, INT16 */
    command_high = (UINT64_C(49) << 58u) | (UINT64_C(3) << 16u);
    TEST_CHECK_STATUS(npu_program_context_patch_apply_valid_length(
        command_low, command_high, 130u, position_bias,
        &patched_low, &patched_high), NPU_STATUS_SUCCESS);
    TEST_CHECK((patched_low & UINT64_C(0x7f)) == 1u);
    TEST_CHECK_STATUS(npu_program_context_patch_apply_valid_length(
        command_low, command_high, 256u, position_bias,
        &patched_low, &patched_high), NPU_STATUS_SUCCESS);
    TEST_CHECK((patched_low & UINT64_C(0x7f)) == 7u);
    command_high = (UINT64_C(49) << 58u) | (UINT64_C(1) << 16u);
    TEST_CHECK_STATUS(npu_program_context_patch_apply_valid_length(
        command_low, command_high, 130u, position_bias,
        &patched_low, &patched_high), NPU_STATUS_BAD_DESC);
    return 0;
}

int test_inline(void)
{
    npu_config_t config;
    npu_model_t model;
    npu_wire_limits_t limits;
    int line;

    test_clear_bytes(inline_l1, sizeof(inline_l1));
    test_clear_bytes(inline_ddr, sizeof(inline_ddr));
    npu_config_reference(&config);
    TEST_CHECK_STATUS(
        npu_model_init(
            &model, &config, inline_l1, sizeof(inline_l1),
            inline_ddr, sizeof(inline_ddr)),
        NPU_STATUS_SUCCESS);
    npu_wire_limits_reference(&limits);
    limits.gaddr_limit = sizeof(inline_ddr);

    line = inline_test_opcode_table();
    if (line != 0) {
        return line;
    }
    line = inline_test_vector_and_header(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_control(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_context_guard();
    if (line != 0) {
        return line;
    }
    line = inline_test_context_patch();
    if (line != 0) {
        return line;
    }
    line = inline_test_frontend_response_id(&model);
    if (line != 0) {
        return line;
    }
    line = inline_test_dma(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_matrix(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_direct_matrix(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_direct_matrix_int4_tail(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_direct_matrix_int4_compact_a(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_direct_matrix_w4a8(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_direct_matrix_w6a8(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_complex(&model, &limits);
    if (line != 0) {
        return line;
    }
    line = inline_test_engine_adapter(&model, &limits);
    if (line != 0) {
        return line;
    }
    return inline_test_ts_without_dfu();
}
