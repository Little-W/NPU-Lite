#include "npu_driver.h"

#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            fprintf(stderr, "%s:%d: check failed: %s\n",                    \
                    __FILE__, __LINE__, #condition);                         \
            return 1;                                                        \
        }                                                                    \
    } while (0)

typedef struct {
    uint64_t registers[128];
    uint64_t l1_words[16];
    uint64_t beats[NPU_DRV_CMD_FIFO_MAX_BURST_BEATS];
    uint8_t response_status[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    uint16_t response_command_id[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    uint8_t response_override[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    size_t beat_count;
    size_t response_index;
    size_t response_failure_index;
    uint32_t fifo_offset;
    uint32_t fixed_burst_count;
    int fixed_burst_result;
    uint32_t query_count;
    uint32_t mmio_read_count;
    uint32_t ack_busy_remaining;
    uint64_t ack_result;
    uint32_t cache_clean_count;
    uint32_t cache_invalidate_count;
    uint32_t write_barrier_count;
    uint32_t read_barrier_count;
    uint32_t relax_count;
    uint8_t last_control_operation;
    uint64_t last_control_rs1;
    uint64_t last_control_rs2;
} fake_platform_t;

static int fake_read64(void *context, uint32_t offset, uint64_t *value)
{
    fake_platform_t *fake = (fake_platform_t *)context;
    if ((offset & 7u) != 0u) {
        return -1;
    }
    if (offset >= NPU_DRV_L1BUF_HOST_WINDOW &&
        offset < NPU_DRV_L1BUF_HOST_WINDOW + sizeof(fake->l1_words)) {
        *value = fake->l1_words[
            (offset - NPU_DRV_L1BUF_HOST_WINDOW) / 8u];
        fake->mmio_read_count++;
        return 0;
    }
    if (offset / 8u >= 128u) return -1;
    *value = fake->registers[offset / 8u];
    fake->mmio_read_count++;
    return 0;
}

static int fake_write64(void *context,
                        uint32_t offset,
                        uint64_t value,
                        uint8_t strobe)
{
    fake_platform_t *fake = (fake_platform_t *)context;
    if ((offset & 7u) != 0u || strobe != NPU_DRV_FULL_WSTRB) {
        return -1;
    }
    if (offset >= NPU_DRV_L1BUF_HOST_WINDOW &&
        offset < NPU_DRV_L1BUF_HOST_WINDOW + sizeof(fake->l1_words)) {
        fake->l1_words[(offset - NPU_DRV_L1BUF_HOST_WINDOW) / 8u] = value;
        return 0;
    }
    if (offset / 8u >= 128u) return -1;
    fake->registers[offset / 8u] = value;
    return 0;
}

static int fake_submit_fixed_burst(void *context,
                                   uint32_t fifo_offset,
                                   const uint64_t *beats,
                                   size_t beat_count)
{
    fake_platform_t *fake = (fake_platform_t *)context;
    size_t index;

    if (beats == (const uint64_t *)0 ||
        fifo_offset != NPU_DRV_CMD_FIFO_DATA ||
        beat_count < NPU_DRV_CMD_FIFO_MIN_BURST_BEATS ||
        beat_count > NPU_DRV_CMD_FIFO_MAX_BURST_BEATS ||
        (beat_count & 1u) != 0u) {
        return -1;
    }
    fake->fifo_offset = fifo_offset;
    fake->beat_count = beat_count;
    fake->response_index = 0u;
    fake->fixed_burst_count++;
    for (index = 0u; index < beat_count; index++) {
        fake->beats[index] = beats[index];
    }
    return fake->fixed_burst_result;
}

static int fake_submit_response(void *context, uint64_t *value)
{
    fake_platform_t *fake = (fake_platform_t *)context;
    size_t command_count = fake->beat_count / NPU_DRV_CMD128_BEATS;
    size_t index = fake->response_index;
    uint16_t command_id;

    if (value == (uint64_t *)0 ||
        index >= command_count ||
        index == fake->response_failure_index) {
        return -1;
    }
    command_id = fake->response_override[index] != 0u
                     ? fake->response_command_id[index]
                     : (uint16_t)(
                           (fake->beats[
                                index * NPU_DRV_CMD128_BEATS + 1u] >>
                            48u) &
                           0x03ffu);
    *value = (uint64_t)command_id |
             ((uint64_t)fake->response_status[index] << 12u) |
             ((uint64_t)(NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS -
                         command_count)
              << 20u);
    fake->response_index++;
    return 0;
}

static int fake_control(void *context,
                        uint8_t operation,
                        uint64_t rs1,
                        uint64_t rs2,
                        uint64_t *rd)
{
    fake_platform_t *fake = (fake_platform_t *)context;

    fake->last_control_operation = operation;
    fake->last_control_rs1 = rs1;
    fake->last_control_rs2 = rs2;
    if (operation == NPU_DRV_CTL_QUERY &&
        rs2 == NPU_DRV_QUERY_ACK) {
        if (fake->ack_busy_remaining != 0u) {
            fake->ack_busy_remaining--;
            *rd = 1u;
        } else {
            *rd = fake->ack_result;
        }
        return 0;
    }
    if (operation == NPU_DRV_CTL_QUERY) {
        uint8_t state = fake->query_count == 0u
                            ? NPU_DRV_TASK_WAITING
                            : fake->query_count == 1u
                                  ? NPU_DRV_TASK_RUNNING
                                  : NPU_DRV_TASK_TERMINAL;
        fake->query_count++;
        *rd = (uint64_t)state | (rs1 << 12u);
        return 0;
    }
    if (operation == NPU_DRV_CTL_WAIT) {
        *rd = UINT64_C(2) | (UINT64_C(0x321) << 8u);
        return 0;
    }
    if (operation == NPU_DRV_CTL_FENCE) {
        *rd = 0u;
        return 0;
    }
    return -1;
}

static void fake_write_barrier(void *context)
{
    ((fake_platform_t *)context)->write_barrier_count++;
}

static void fake_read_barrier(void *context)
{
    ((fake_platform_t *)context)->read_barrier_count++;
}

static void fake_cache_clean(void *context,
                             const void *address,
                             size_t bytes)
{
    if (address != (const void *)0 && bytes != 0u) {
        ((fake_platform_t *)context)->cache_clean_count++;
    }
}

static void fake_cache_invalidate(void *context,
                                  void *address,
                                  size_t bytes)
{
    if (address != (void *)0 && bytes != 0u) {
        ((fake_platform_t *)context)->cache_invalidate_count++;
    }
}

static void fake_relax(void *context)
{
    ((fake_platform_t *)context)->relax_count++;
}

static void fake_platform_reset(fake_platform_t *fake)
{
    memset(fake, 0, sizeof(*fake));
    fake->response_failure_index = SIZE_MAX;
}

static npu_drv_platform_ops_t fake_operations(fake_platform_t *fake)
{
    npu_drv_platform_ops_t operations;
    memset(&operations, 0, sizeof(operations));
    operations.context = fake;
    operations.mmio_read64 = fake_read64;
    operations.mmio_write64 = fake_write64;
    operations.submit_fixed_burst = fake_submit_fixed_burst;
    operations.submit_response = fake_submit_response;
    operations.control_request = fake_control;
    operations.write_barrier = fake_write_barrier;
    operations.read_barrier = fake_read_barrier;
    operations.cache_clean = fake_cache_clean;
    operations.cache_invalidate = fake_cache_invalidate;
    operations.relax = fake_relax;
    return operations;
}

static npu_drv_cmd128_t make_command(uint16_t command_id, uint64_t payload)
{
    npu_drv_cmd_fields_t fields;
    npu_drv_cmd128_t command = {0u, 0u};

    memset(&fields, 0, sizeof(fields));
    fields.payload.lo = payload;
    fields.command_id = command_id;
    fields.opcode = NPU_DRV_OPCODE_DMA_COPY_1D;
    fields.dtype = NPU_DRV_DTYPE_INT8;
    fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
    fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
    fields.signal_event.id = NPU_DRV_EVENT_NONE;
    (void)npu_drv_cmd128_encode(&fields, &command);
    return command;
}

static int test_references_and_payload(void)
{
    npu_drv_payload80_t payload = {0u, 0u};
    uint32_t aref;
    uint16_t lref;

    CHECK(npu_drv_aref_encode(0u, 0u, 0x123456u, &aref) == NPU_DRV_OK);
    CHECK(aref == UINT32_C(0x00123456));
    CHECK(npu_drv_aref_encode(1u, 4u, 0x345678u, &aref) == NPU_DRV_OK);
    CHECK(aref == UINT32_C(0x0c345678));
    CHECK(npu_drv_aref_encode(0u, 1u, 0u, &aref) == NPU_DRV_EINVAL);
    CHECK(npu_drv_aref_encode(1u, 6u, 0u, &aref) == NPU_DRV_EINVAL);
    CHECK(npu_drv_lref_encode(0x3000u, 6u, 14u, &lref) == NPU_DRV_OK);
    CHECK(lref == 0xc0u);
    CHECK(npu_drv_lref_encode(0x3001u, 6u, 14u, &lref) == NPU_DRV_ERANGE);

    CHECK(npu_drv_dma_gather_nd_payload_encode(
              UINT32_C(0x0a000100),
              0x100u,
              0x200u,
              3u,
              64u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.lo == UINT64_C(0x100010002000203f));
    CHECK(payload.hi == UINT16_C(0xa000));
    CHECK(npu_drv_dma_scatter_nd_payload_encode(
              UINT32_C(0x0d000100),
              0x100u,
              0x200u,
              3u,
              64u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.lo == UINT64_C(0x100010002000203f));
    CHECK(payload.hi == UINT16_C(0xd000));
    CHECK(npu_drv_dma_gather_nd_payload_encode(
              UINT32_C(0x00000100),
              0x100u,
              0x200u,
              3u,
              64u,
              &payload) == NPU_DRV_EINVAL);

    CHECK(npu_drv_vector_add_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              3u,
              7u,
              NPU_DRV_BROADCAST_NONE,
              NPU_DRV_BROADCAST_FEATURE,
              NPU_DRV_ADD_WRAP,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 16u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 11u) & 0x1fu) == 2u);
    CHECK(((payload.lo >> 6u) & 0x1fu) == 6u);
    CHECK(((payload.lo >> 2u) & 0x3u) == NPU_DRV_BROADCAST_FEATURE);
    CHECK((payload.lo & 0x3u) == NPU_DRV_ADD_WRAP);
    CHECK(npu_drv_vector_add_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              1u,
              1u,
              NPU_DRV_BROADCAST_NONE,
              NPU_DRV_BROADCAST_NONE,
              (npu_drv_add_overflow_t)1,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_qadd_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              0x180u,
              2u,
              256u,
              NPU_DRV_BROADCAST_FEATURE,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 0xffu);
    CHECK(((payload.lo >> 3u) & 0xffffu) == 0x180u);
    CHECK(((payload.lo >> 1u) & 0x3u) == NPU_DRV_BROADCAST_FEATURE);
    CHECK((payload.lo & 1u) == 1u);
    CHECK(npu_drv_complex_qadd_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              0x181u,
              2u,
              8u,
              NPU_DRV_BROADCAST_NONE,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_qmul_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              0x180u,
              2u,
              256u,
              NPU_DRV_BROADCAST_SCALAR,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 3u) & 0xffffu) == 0x180u);
    CHECK(((payload.lo >> 1u) & 0x3u) == NPU_DRV_BROADCAST_SCALAR);
    CHECK(npu_drv_complex_requantize_payload_encode(
              0x100u,
              0x120u,
              0x180u,
              2u,
              256u,
              NPU_DRV_DTYPE_INT8,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 3u) & 0xffffu) == 0x180u);
    CHECK(((payload.lo >> 1u) & 0x3u) == NPU_DRV_DTYPE_INT8);
    CHECK((payload.lo & 1u) == 1u);
    CHECK(npu_drv_complex_requantize_layout_payload_encode(
              0x100u,
              0x120u,
              0x180u,
              1u,
              255u,
              NPU_DRV_DTYPE_INT8,
              1u,
              &payload) == NPU_DRV_OK);
    CHECK((((payload.lo >> 3u) & 0xffffu) & ~UINT64_C(1)) == 0x180u);
    CHECK(((payload.lo >> 3u) & 1u) == 1u);
    CHECK(npu_drv_complex_requantize_layout_payload_encode(
              0x100u,
              0x120u,
              0x180u,
              2u,
              255u,
              NPU_DRV_DTYPE_INT8,
              1u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_fp32_silu_payload_encode(
              0x100u, 0x120u, 1u, 7u, &payload) == NPU_DRV_OK);
    CHECK(payload.hi == 0x100u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK((payload.lo & UINT64_C(0x7ffff)) == UINT64_C(0x60102));
    CHECK(npu_drv_complex_fp32_silu_payload_encode(
              0u, 0u, 0u, 7u, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_qactivation_payload_encode(
              0x100u,
              0x120u,
              0x180u,
              2u,
              256u,
              NPU_DRV_ACT_SIGMOID,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 0xffu);
    CHECK(((payload.lo >> 3u) & 0xffffu) == 0x180u);
    CHECK(((payload.lo >> 1u) & 0x3u) == NPU_DRV_ACT_SIGMOID);
    CHECK((payload.lo & 1u) == 1u);
    CHECK(npu_drv_complex_qactivation_payload_encode(
              0x100u,
              0x120u,
              0x180u,
              1u,
              256u,
              NPU_DRV_ACT_SILU_STREAM,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 3u) & 0xfffcu) == 0x180u);
    CHECK(((payload.lo >> 1u) & 0x3u) == NPU_DRV_ACT_SILU);
    CHECK(((payload.lo >> 3u) & 1u) == 1u);
    CHECK(npu_drv_complex_qactivation_payload_encode(
              0x100u,
              0x120u,
              0x181u,
              2u,
              8u,
              NPU_DRV_ACT_TANH,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_rope_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              2u,
              256u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 0xffu);
    CHECK((payload.lo & 0x7ffffu) == 0u);
    CHECK(npu_drv_complex_rope_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              1u,
              7u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_fp32_add_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              2u,
              255u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 254u);
    CHECK((payload.lo & 0x7ffffu) == 0u);
    CHECK(npu_drv_complex_fp32_add_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              1u,
              257u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_mixed_fma_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              2u,
              255u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 254u);
    CHECK((payload.lo & 0x7ffffu) == 0u);
    CHECK(npu_drv_complex_mixed_fma_q_payload_encode(
              0x100u, 0x110u, 0x120u, 2u, 255u,
              1u, 1u, 4u, 7u, &payload) == NPU_DRV_OK);
    CHECK((payload.lo & 0x7ffffu) ==
          (UINT64_C(1) | (UINT64_C(1) << 1u) |
           (UINT64_C(4) << 2u) | (UINT64_C(7) << 7u)));
    CHECK(npu_drv_complex_mixed_fma_q_payload_encode(
              0x100u, 0x110u, 0x120u, 2u, 255u,
              2u, 0u, 0u, 0u, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_i2f_payload_encode(
              0x100u, 0x120u, 2u, 255u, 13u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 254u);
    CHECK((payload.lo & 0x7ffffu) == 13u);
    CHECK(npu_drv_complex_i2f_payload_encode(
              0x100u, 0x120u, 1u, 1u, 32u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_fp32_mac_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              2u,
              255u,
              1u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 254u);
    CHECK((payload.lo & 0x7ffffu) == 1u);
    CHECK(npu_drv_complex_fp32_mac_payload_encode(
              0x100u, 0x110u, 0x120u, 1u, 257u, 0u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_fp32_mac_payload_encode(
              0x100u, 0x110u, 0x120u, 1u, 1u, 2u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_fp32_reduce_mac_payload_encode(
              0x100u, 0x110u, 0x120u, 32u, 256u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 31u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 255u);
    CHECK((payload.lo & 0x7ffffu) == 1u);
    CHECK(npu_drv_complex_fp32_mac_row_scaled_payload_encode(
              0x100u,
              0x110u,
              0x130u,
              0x120u,
              2u,
              255u,
              1u,
              1u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 254u);
    CHECK((payload.lo & 0x7ffffu) == ((UINT64_C(0x130) << 3u) | 7u));
    CHECK(npu_drv_complex_fp32_mac_row_scaled_payload_encode(
              0x100u, 0x110u, 0x130u, 0x120u, 1u, 1u, 1u, 2u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_fp32_sum_payload_encode(
              0x100u,
              0x120u,
              1u,
              256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 0xffu);
    CHECK(((payload.lo >> 14u) & 0x7u) ==
          NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL);
    CHECK(npu_drv_complex_fp16_wide_sum_payload_encode(
              0x100u, 0x120u, 1u, 256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL, &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 13u) & 1u) == 1u);
    CHECK(((payload.lo >> 14u) & 7u) == NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL);
    CHECK(npu_drv_complex_fp16_wide_sum_payload_encode(
              0x100u, 0x120u, 2u, 256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_fp32_sum_payload_encode(
              0x100u,
              0x120u,
              2u,
              256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_qsoftmax_payload_encode(
              0x100u,
              0x120u,
              0x180u,
              2u,
              256u,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 0xffu);
    CHECK(((payload.lo >> 3u) & 0xffffu) == 0x180u);
    CHECK((payload.lo & 0x7u) == 1u);
    CHECK(npu_drv_complex_qsoftmax_payload_encode(
              0x100u,
              0x120u,
              0x181u,
              2u,
              8u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_qsoftmax_slice_payload_encode(
              0x100u,
              0x120u,
              0x180u,
              1u,
              256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 1u) & 0x07u) ==
          NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL);
    CHECK((((payload.lo >> 3u) & 0xffffu) & ~UINT64_C(3)) == 0x180u);
    CHECK(npu_drv_complex_qnorm_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              0x180u,
              2u,
              256u,
              NPU_DRV_NORM_RMSNORM,
              &payload) == NPU_DRV_OK);
    CHECK(payload.hi == UINT16_C(0x0100));
    CHECK(((payload.lo >> 48u) & 0xffffu) == 0x110u);
    CHECK(((payload.lo >> 32u) & 0xffffu) == 0x120u);
    CHECK(((payload.lo >> 27u) & 0x1fu) == 1u);
    CHECK(((payload.lo >> 19u) & 0xffu) == 0xffu);
    CHECK(((payload.lo >> 18u) & 1u) == NPU_DRV_NORM_RMSNORM);
    CHECK(((payload.lo >> 2u) & 0xffffu) == 0x180u);
    CHECK((payload.lo & 0x3u) == 1u);
    CHECK(npu_drv_complex_qnorm_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              0x181u,
              2u,
              8u,
              NPU_DRV_NORM_LAYERNORM,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_qnorm_slice_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              0x180u,
              1u,
              256u,
              NPU_DRV_NORM_RMSNORM,
              NPU_DRV_COMPLEX_SLICE_OUTPUT_FINAL,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 1u) & 0x07u) ==
          NPU_DRV_COMPLEX_SLICE_OUTPUT_FINAL);
    CHECK((((payload.lo >> 2u) & 0xffffu) & ~UINT64_C(3)) == 0x180u);
    CHECK(npu_drv_complex_qnorm_slice_payload_encode(
              0x100u,
              0x110u,
              0x120u,
              0x180u,
              1u,
              256u,
              NPU_DRV_NORM_RMSNORM,
              NPU_DRV_COMPLEX_SLICE_REDUCE1_FINAL,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_stat_slice_payload_encode(
              0x100u,
              0x120u,
              1u,
              256u,
              NPU_DRV_STAT_SUM,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 14u) & 0x07u) ==
          NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL);
    CHECK(npu_drv_complex_argmax_payload_encode(
              0x100u,
              0x120u,
              1u,
              256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 14u) & 0x07u) ==
          NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL);
    CHECK(npu_drv_complex_argmax_payload_encode(
              0x100u,
              0x120u,
              2u,
              256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_complex_fp32_argmax_payload_encode(
              0x100u,
              0x120u,
              1u,
              256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 13u) & 1u) == 1u);
    CHECK(((payload.lo >> 14u) & 0x07u) ==
          NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL);
    CHECK(npu_drv_complex_fp32_argmax_payload_encode(
              0x100u,
              0x120u,
              2u,
              256u,
              NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_dma_gather_nd_payload_encode(
              UINT32_C(0x0a000100),
              0x100u,
              0x200u,
              0u,
              64u,
              &payload) == NPU_DRV_EINVAL);

    memset(&payload, 0, sizeof(payload));
    CHECK(npu_drv_payload_field_set(&payload, 66u, 14u, 0x1234u) ==
          NPU_DRV_OK);
    CHECK(payload.hi == (uint16_t)(0x1234u << 2u));
    CHECK(npu_drv_payload_field_set(&payload, 18u, 6u, 7u) ==
          NPU_DRV_OK);
    CHECK(((payload.lo >> 18u) & 0x3fu) == 7u);
    CHECK(npu_drv_payload_field_set(&payload, 18u, 6u, 1u) ==
          NPU_DRV_EINVAL);
    CHECK(npu_drv_payload_field_set(&payload, 79u, 2u, 0u) ==
          NPU_DRV_EINVAL);

    CHECK(npu_drv_matrix_gemm_payload_encode(
              0x40u,
              NPU_DRV_DTYPE_INT8,
              0x80u,
              NPU_DRV_DTYPE_INT8,
              0xc0u,
              NPU_DRV_DTYPE_INT8,
              0x100u,
              2u,
              3u,
              4u,
              31u,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 26u) & 0xfffu) == 0x100u);
    CHECK(((payload.lo >> 20u) & 0x3fu) == 1u);
    CHECK(((payload.lo >> 14u) & 0x3fu) == 2u);
    CHECK(((payload.lo >> 8u) & 0x3fu) == 3u);
    CHECK(((payload.lo >> 7u) & 0x1u) == 0u);
    CHECK(((payload.lo >> 5u) & 0x3u) == NPU_DRV_DTYPE_INT8);
    CHECK((payload.lo & 0x1fu) == 31u);
    CHECK(payload.hi == (uint16_t)(0x40u << 2u));

    CHECK(npu_drv_matrix_bmm_payload_encode(
              0x40u,
              NPU_DRV_DTYPE_INT8,
              0x80u,
              NPU_DRV_DTYPE_INT8,
              0xc0u,
              NPU_DRV_DTYPE_INT8,
              5u,
              6u,
              7u,
              8u,
              5u,
              &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 32u) & 0x3fu) == 4u);
    CHECK(((payload.lo >> 26u) & 0x3fu) == 5u);
    CHECK(((payload.lo >> 20u) & 0x3fu) == 6u);
    CHECK(((payload.lo >> 14u) & 0x3fu) == 7u);
    CHECK(((payload.lo >> 13u) & 0x1u) == 0u);
    CHECK(((payload.lo >> 11u) & 0x3u) == NPU_DRV_DTYPE_INT8);
    CHECK(((payload.lo >> 6u) & 0x1fu) == 5u);
    CHECK((payload.lo & 0x3fu) == 0u);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT8,
              16u, 16u, 511u, 1u, &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 32u) & 0x3fu) == 15u);
    CHECK(((payload.lo >> 26u) & 0x3fu) == 15u);
    CHECK(((payload.lo >> 12u) & 0x3fffu) == 510u);
    CHECK((payload.lo & UINT64_C(0xfff)) == 1u);
    CHECK(payload.hi == (uint16_t)(0x40u << 2u));
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT8,
              8u, 16u, 5u, 0u, &payload) == NPU_DRV_OK);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT8,
              32u, 16u, 5u, 0u, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT8,
              16u, 16u, 16384u, 0u, &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 12u) & 0x3fffu) == 16383u);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT8,
              16u, 16u, 16385u, 0u, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT16,
              16u, 16u, 16384u, 0u, &payload) == NPU_DRV_OK);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT4,
              16u, 16u, 511u, 0u, &payload) == NPU_DRV_OK);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT4,
              16u, 16u, 512u, 0u, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode_ex(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT4,
              1u, 16u, 32u, 0u, 1u, 1u, &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 1u) & 1u) == 1u);
    CHECK(((payload.lo >> 2u) & 1u) == 1u);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode_ex(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT4,
              1u, 16u, 17u, 0u, 1u, 0u, &payload) == NPU_DRV_OK);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode_ex(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT8,
              1u, 16u, 32u, 0u, 1u, 0u, &payload) == NPU_DRV_OK);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode_ex(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT4,
              2u, 16u, 32u, 0u, 1u, 1u, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_direct_gemm_w4a8_payload_encode(
              0x40u, 0x80u, 0xc0u, 1u, 16u, 4864u,
              0u, 1u, 1u, &payload) == NPU_DRV_OK);
    CHECK(((payload.lo >> 3u) & 1u) == 1u);
    CHECK(((payload.lo >> 12u) & 0x3fffu) == 4863u);
    CHECK(npu_drv_matrix_direct_gemm_w4a8_block_partials_payload_encode(
              0x40u, 0x80u, 0xc0u, 16u, 65u, 1u, &payload) ==
          NPU_DRV_OK);
    CHECK(((payload.lo >> 4u) & 1u) == 1u);
    CHECK(((payload.lo >> 3u) & 1u) == 1u);
    CHECK(((payload.lo >> 2u) & 1u) == 1u);
    CHECK(npu_drv_matrix_direct_gemm_w6a8_block_partials_payload_encode(
              0x40u, 0x80u, 0xc0u, 16u, 2048u, 1u, &payload) ==
          NPU_DRV_OK);
    CHECK(((payload.lo >> 5u) & 1u) == 1u);
    CHECK(((payload.lo >> 4u) & 1u) == 0u);
    CHECK(((payload.lo >> 3u) & 1u) == 0u);
    CHECK(((payload.lo >> 2u) & 1u) == 1u);
    CHECK(((payload.lo >> 12u) & 0x3fffu) == 2047u);
    CHECK(npu_drv_matrix_direct_requant_profile_set(
              &payload, 17u) == NPU_DRV_OK);
    CHECK(((payload.lo >> 6u) & 0x3fu) == 17u);
    CHECK(npu_drv_matrix_direct_requant_profile_set(
              &payload, 0u) == NPU_DRV_OK);
    CHECK(((payload.lo >> 6u) & 0x3fu) == 0u);
    CHECK(npu_drv_matrix_direct_requant_profile_set(
              &payload, 777u) == NPU_DRV_OK);
    CHECK((((payload.lo >> 36u) & 0x3u) << 8u |
           ((payload.lo >> 30u) & 0x3u) << 6u |
           ((payload.lo >> 6u) & 0x3fu)) == 777u);
    CHECK(npu_drv_matrix_direct_requant_profile_set(
              &payload, 1024u) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_direct_gemm_w6a8_block_partials_payload_encode(
              0x40u, 0x80u, 0xc0u, 16u, 2049u, 1u, &payload) ==
          NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_direct_gemm_w4a8_payload_encode(
              0x40u, 0x80u, 0xc0u, 1u, 16u, 4865u,
              0u, 1u, 1u, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_direct_gemm_payload_encode(
              0x40u, 0x80u, 0xc0u, NPU_DRV_DTYPE_INT8,
              16u, 16u, 5u, 2u, &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_gemm_payload_encode(
              0x40u,
              NPU_DRV_DTYPE_INT8,
              0x80u,
              NPU_DRV_DTYPE_INT8,
              0xc0u,
              NPU_DRV_DTYPE_INT32,
              0u,
              8u,
              8u,
              8u,
              5u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_gemm_payload_encode(
              0x40u,
              NPU_DRV_DTYPE_RESERVED,
              0x80u,
              NPU_DRV_DTYPE_INT8,
              0xc0u,
              NPU_DRV_DTYPE_INT8,
              0u,
              8u,
              8u,
              8u,
              0u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_gemm_payload_encode(
              0x40u,
              NPU_DRV_DTYPE_INT8,
              0x80u,
              NPU_DRV_DTYPE_RESERVED,
              0xc0u,
              NPU_DRV_DTYPE_INT8,
              0u,
              8u,
              8u,
              8u,
              0u,
              &payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_matrix_gemm_payload_encode(
              0x40u,
              NPU_DRV_DTYPE_INT8,
              0x80u,
              NPU_DRV_DTYPE_INT8,
              0xc0u,
              NPU_DRV_DTYPE_RESERVED,
              0u,
              8u,
              8u,
              8u,
              0u,
              &payload) == NPU_DRV_EINVAL);
    return 0;
}

static int test_command(void)
{
    npu_drv_cmd_fields_t fields;
    npu_drv_cmd_fields_t decoded;
    npu_drv_cmd128_t command;
    uint64_t expected_high;

    CHECK(NPU_DRV_DTYPE_RESERVED == 0);
    CHECK(NPU_DRV_DTYPE_INT8 == 1);
    CHECK(NPU_DRV_DTYPE_INT32 == 2);
    CHECK(NPU_DRV_DTYPE_INT16 == 3);
    memset(&fields, 0, sizeof(fields));
    fields.payload.lo = UINT64_C(0x0123456789abcdef);
    fields.payload.hi = UINT16_C(0xabcd);
    fields.command_id = 0x345u;
    fields.opcode = NPU_DRV_OPCODE_COMPLEX_NORM;
    fields.dtype = NPU_DRV_DTYPE_INT16;
    fields.timeout_class = 2u;
    fields.header_flags =
        NPU_DRV_HEADER_IRQ_SUCCESS |
        NPU_DRV_HEADER_STRICT_NUMERIC |
        NPU_DRV_HEADER_ORDERED;
    fields.wait_event[0].id = 0x23u;
    fields.wait_event[1].id = 0x56u;
    fields.signal_event.id = 0x89u;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    expected_high =
        UINT64_C(0xabcd) |
        (UINT64_C(3) << 16u) |
        (UINT64_C(2) << 18u) |
        (UINT64_C(0xb) << 20u) |
        (UINT64_C(0x89) << 24u) |
        (UINT64_C(0x56) << 32u) |
        (UINT64_C(0x23) << 40u) |
        (UINT64_C(0x345) << 48u) |
        (UINT64_C(28) << 58u);
    CHECK(command.lo == fields.payload.lo);
    CHECK(command.hi == expected_high);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.payload.lo == fields.payload.lo);
    CHECK(decoded.payload.hi == fields.payload.hi);
    CHECK(decoded.command_id == fields.command_id);
    CHECK(decoded.opcode == fields.opcode);
    CHECK(decoded.dtype == fields.dtype);
    CHECK(decoded.wait_event[0].id == 0x23u);
    CHECK(decoded.signal_event.id == 0x89u);
    fields.opcode = NPU_DRV_OPCODE_COMPLEX_I2F;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 31u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_I2F);
    fields.opcode = NPU_DRV_OPCODE_COMPLEX_F2I;
    fields.payload.lo = 0x24u;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 31u);
    CHECK((command.lo & 0x3fu) == 0x24u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_F2I);
    fields.payload.lo = 0u;
    fields.opcode = NPU_DRV_OPCODE_COMPLEX_ADD_RESCALE;
    fields.signal_event.id = 0x88u;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 32u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_ADD_RESCALE);

    fields.opcode = NPU_DRV_OPCODE_DMA_GATHER_ND;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 11u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_DMA_GATHER_ND);

    fields.opcode = NPU_DRV_OPCODE_MATRIX_GEMM_ZERO_LOCAL;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 33u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_MATRIX_GEMM_ZERO_LOCAL);

    fields.opcode = NPU_DRV_OPCODE_MATRIX_GEMM_ACCUM_HOLD;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 34u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_MATRIX_GEMM_ACCUM_HOLD);

    fields.opcode = NPU_DRV_OPCODE_MATRIX_DIRECT_GEMM;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 35u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_MATRIX_DIRECT_GEMM);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_MUL_RESCALE;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 36u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_MUL_RESCALE);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_REQUANTIZE;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 37u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_REQUANTIZE);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_FP32_ADD;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 38u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_FP32_ADD);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_FP32_SUM;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 39u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_FP32_SUM);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_FP32_MAC;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 40u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_FP32_MAC);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_FP32_REQUANTIZE;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 41u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_FP32_REQUANTIZE);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_ARGMAX;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 42u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_ARGMAX);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_FP32_REDUCE_MAC;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 43u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_FP32_REDUCE_MAC);

    fields.opcode = NPU_DRV_OPCODE_CONTROL_SET_WEIGHT_WINDOW;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 44u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_CONTROL_SET_WEIGHT_WINDOW);

    fields.opcode = NPU_DRV_OPCODE_DMA_SCATTER_ND;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 45u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_DMA_SCATTER_ND);

    fields.opcode = NPU_DRV_OPCODE_CONTROL_SET_KV_WINDOW;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 46u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_CONTROL_SET_KV_WINDOW);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_MIXED_FMA;
    fields.dtype = NPU_DRV_DTYPE_INT16;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 47u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_MIXED_FMA);

    memset(&fields.payload, 0, sizeof(fields.payload));
    fields.opcode = NPU_DRV_OPCODE_MATRIX_MQR4_GEMM;
    fields.dtype = NPU_DRV_DTYPE_INT32;
    CHECK(npu_drv_mqr4_command_payload_encode(
              UINT64_C(0x12340), &fields.payload) == NPU_DRV_OK);
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 48u);
    CHECK(command.lo == UINT64_C(0x12340));
    CHECK((command.hi & UINT64_C(0x3ffff)) ==
          (UINT64_C(2) << 16u));
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_MATRIX_MQR4_GEMM);

    CHECK(npu_drv_mqr4_continue_payload_encode(
              0x16000u, 0x54000u, 0xe4080u, 0xe1020u,
              &fields.payload) == NPU_DRV_OK);
    fields.opcode = NPU_DRV_OPCODE_MATRIX_MQR4_CONTINUE;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 54u);
    CHECK((command.lo & UINT64_C(0xfffff)) == UINT64_C(0x16000));
    CHECK(((command.lo >> 20u) & UINT64_C(0xfffff)) == UINT64_C(0x54000));
    CHECK(((command.lo >> 40u) & UINT64_C(0xfffff)) == UINT64_C(0xe4080));
    CHECK((((command.lo >> 60u) | (command.hi << 4u)) &
           UINT64_C(0xfffff)) == UINT64_C(0xe1020));
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_MATRIX_MQR4_CONTINUE);
    CHECK(npu_drv_mqr4_continue_payload_encode(
              0u, 0x54000u, 0xe4080u, 0xe1020u,
              &fields.payload) == NPU_DRV_EINVAL);

    fields.opcode = NPU_DRV_OPCODE_MATRIX_MQR4_INLINE;
    fields.timeout_class = NPU_DRV_MQR4_PHASE_REDUCE;
    CHECK(npu_drv_mqr4_continue_payload_encode(
              0x18000u, 0x19000u, 0x17000u, 0x16000u,
              &fields.payload) == NPU_DRV_OK);
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 55u);
    CHECK(((command.hi >> 18u) & 0x3u) == NPU_DRV_MQR4_PHASE_REDUCE);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_MATRIX_MQR4_INLINE);

    memset(&fields.payload, 0, sizeof(fields.payload));
    fields.opcode = NPU_DRV_OPCODE_COMPLEX_ONLINE_SOFTMAX_PV;
    fields.dtype = NPU_DRV_DTYPE_INT32;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 49u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_ONLINE_SOFTMAX_PV);

    CHECK(npu_drv_mqr4_command_payload_encode(
              UINT64_C(0x12341), &fields.payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_external_desc_payload_encode(
              UINT64_C(0x10000000000), &fields.payload) == NPU_DRV_EINVAL);

    fields.dtype = (npu_drv_dtype_t)4;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_EINVAL);
    fields.dtype = NPU_DRV_DTYPE_INT16;
    command.hi &= ~(UINT64_C(0x3) << 16u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.dtype == NPU_DRV_DTYPE_INT4);

    fields.opcode = NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8;
    fields.dtype = NPU_DRV_DTYPE_INT32;
    CHECK(npu_drv_external_desc_payload_encode(
              UINT64_C(0x12400), &fields.payload) == NPU_DRV_OK);
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 50u);
    CHECK(command.lo == UINT64_C(0x12400));
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8);
    CHECK(npu_drv_dynamic_a8_inline_payload_encode(
              0x1000u, 0x2000u, 0x3000u, 128u,
              NPU_DRV_DTYPE_INT32, &fields.payload) == NPU_DRV_OK);
    CHECK((fields.payload.lo & UINT64_C(0xfffff)) == UINT64_C(0x1000));
    CHECK(((fields.payload.lo >> 20u) & UINT64_C(0xfffff)) == UINT64_C(0x2000));
    CHECK(((fields.payload.lo >> 40u) & UINT64_C(0xfffff)) == UINT64_C(0x3000));
    CHECK((((fields.payload.lo >> 60u) & UINT64_C(0xf)) |
           ((uint64_t)(fields.payload.hi & UINT16_C(0x1ff)) << 4u)) ==
          UINT64_C(128));
    CHECK(((fields.payload.hi >> 9u) & UINT16_C(0x3)) == NPU_DRV_DTYPE_INT32);
    fields.opcode = NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8_INLINE;
    fields.dtype = NPU_DRV_DTYPE_INT32;
    fields.timeout_class = 0u;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 56u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8_INLINE);
    CHECK(npu_drv_dynamic_a8_inline_payload_encode(
              0x1000u, 0x2001u, 0x3000u, 128u,
              NPU_DRV_DTYPE_INT32, &fields.payload) == NPU_DRV_EINVAL);
    CHECK(npu_drv_dynamic_a8_inline_payload_encode(
              0x1000u, 0x2000u, 0x3000u, 128u,
              NPU_DRV_DTYPE_INT4, &fields.payload) == NPU_DRV_EINVAL);
    fields.opcode = NPU_DRV_OPCODE_COMPLEX_FP32_MUL_SCALE;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 51u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_COMPLEX_FP32_MUL_SCALE);
    fields.opcode = NPU_DRV_OPCODE_CONTROL_EVENT_REARM_RANGE;
    fields.dtype = NPU_DRV_DTYPE_INT8;
    fields.payload.lo = 0u;
    fields.payload.hi = 0u;
    fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
    fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
    fields.signal_event.id = 3u;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_OK);
    CHECK(((command.hi >> 58u) & 0x3fu) == 52u);
    CHECK(npu_drv_cmd128_decode(&command, &decoded) == NPU_DRV_OK);
    CHECK(decoded.opcode == NPU_DRV_OPCODE_CONTROL_EVENT_REARM_RANGE);
    fields.opcode = (npu_drv_opcode_t)53;
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_EINVAL);
    fields.signal_event = fields.wait_event[0];
    CHECK(npu_drv_cmd128_encode(&fields, &command) == NPU_DRV_EINVAL);
    return 0;
}

static int test_mqr4_descriptor(void)
{
    npu_drv_mqr4_desc_fields_t fields;
    npu_drv_mqr4_descriptor_t descriptor;
    npu_drv_dynamic_a8_desc_fields_t dynamic_fields;
    npu_drv_dynamic_a8_descriptor_t dynamic_descriptor;
    npu_drv_rms_a8_desc_fields_t rms_fields;
    npu_drv_rms_a8_descriptor_t rms_descriptor;
    uint8_t state[NPU_DRV_MQR4_STATE_BYTES];

    memset(&fields, 0, sizeof(fields));
    fields.source_addr = 0x1000u;
    fields.weights_addr = 0x2000u;
    fields.profile_addr = 0x3000u;
    fields.output_addr = 0x4000u;
    fields.activation_codes_addr = 0x5000u;
    fields.wide_accumulators_addr = 0x6000u;
    fields.common_shifts_addr = 0x7000u;
    fields.bias_addr = 0x8000u;
    fields.output_scale_addr = 0x9000u;
    fields.source_bytes = 1024u;
    fields.weights_bytes = 2048u;
    fields.profile_bytes = 320u;
    fields.output_bytes = 32u;
    fields.activation_codes_bytes = 256u;
    fields.wide_accumulators_bytes = 256u;
    fields.common_shifts_bytes = 16u;
    fields.bias_bytes = 64u;
    fields.output_scale_bytes = 4u;
    fields.n = 16u;
    fields.k = 256u;
    fields.tile_columns = 16u;
    fields.operand_ddr_mask = 0x2eu;
    fields.extra_ddr_mask = 0x06u;
    CHECK(npu_drv_mqr4_descriptor_encode(
              &fields, &descriptor) == NPU_DRV_OK);
    CHECK(descriptor.bytes[0] == 1u && descriptor.bytes[1] == 2u);
    CHECK(descriptor.bytes[2] == 0u && descriptor.bytes[3] == 1u);
    CHECK(descriptor.bytes[0x38] == 0xc2u);
    CHECK(descriptor.bytes[0x39] == 0x10u);
    CHECK(descriptor.bytes[0x44] == 16u);
    CHECK(descriptor.bytes[0x45] == 0u);
    CHECK(descriptor.bytes[0x54] == 16u);
    CHECK(descriptor.bytes[0xb4] == 0x06u);
    fields.tile_columns = 8u;
    CHECK(npu_drv_mqr4_descriptor_encode(
              &fields, &descriptor) == NPU_DRV_EINVAL);

    fields.descriptor_version = NPU_DRV_MQR4_DESC_VERSION_TILED;
    fields.n = 17u;
    fields.tile_column_base = 16u;
    fields.tile_columns = 1u;
    fields.phase = NPU_DRV_MQR4_PHASE_FINAL;
    fields.first_tile = 0u;
    fields.last_tile = 1u;
    fields.operand_ddr_mask = 0u;
    fields.extra_ddr_mask = 0u;
    fields.weights_bytes = 4096u;
    fields.profile_bytes = 336u;
    fields.output_bytes = 34u;
    fields.wide_accumulators_bytes = 272u;
    fields.common_shifts_bytes = 17u;
    fields.bias_addr = 0u;
    fields.bias_bytes = 0u;
    fields.state_addr = 0xa000u;
    fields.state_bytes = NPU_DRV_MQR4_STATE_BYTES;
    fields.summary_addr = 0xa100u;
    fields.summary_bytes = 2u * NPU_DRV_MQR4_SUMMARY_BYTES;
    fields.summary_stride = NPU_DRV_MQR4_SUMMARY_BYTES;
    fields.total_tiles = 2u;
    CHECK(npu_drv_mqr4_descriptor_encode(
              &fields, &descriptor) == NPU_DRV_OK);
    CHECK(descriptor.bytes[0] == 2u);
    CHECK(descriptor.bytes[0x58] == NPU_DRV_MQR4_PHASE_FINAL);
    CHECK(descriptor.bytes[0x5c] == 2u);
    CHECK(descriptor.bytes[0xc0] == NPU_DRV_MQR4_STATE_BYTES);
    CHECK(descriptor.bytes[0xc4] == 2u);
    CHECK(descriptor.bytes[0xd0] == 64u);
    CHECK(descriptor.bytes[0xd4] == NPU_DRV_MQR4_SUMMARY_BYTES);
    fields.descriptor_version = NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE;
    fields.wide_accumulators_bytes = NPU_DRV_MQR4_COMPACT_WIDE_BYTES;
    CHECK(npu_drv_mqr4_descriptor_encode(
              &fields, &descriptor) == NPU_DRV_OK);
    CHECK(descriptor.bytes[0] ==
          NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE);
    fields.wide_accumulators_bytes =
        NPU_DRV_MQR4_COMPACT_WIDE_BYTES - 1u;
    CHECK(npu_drv_mqr4_descriptor_encode(
              &fields, &descriptor) == NPU_DRV_EINVAL);
    fields.descriptor_version =
        NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH;
    fields.rows = 2u;
    fields.source_bytes = 2048u;
    fields.activation_codes_bytes = 512u;
    fields.wide_accumulators_bytes = 272u;
    fields.common_shifts_bytes = 48u;
    fields.output_bytes = 80u;
    fields.output_scale_bytes = 8u;
    fields.state_bytes = 2u * NPU_DRV_MQR4_STATE_BYTES;
    fields.summary_bytes = 4u * NPU_DRV_MQR4_SUMMARY_BYTES;
    CHECK(npu_drv_mqr4_descriptor_encode(
              &fields, &descriptor) == NPU_DRV_OK);
    CHECK(descriptor.bytes[0] ==
          NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH);
    CHECK(descriptor.bytes[0x40] == 2u);
    fields.rows = 1u;
    CHECK(npu_drv_mqr4_descriptor_encode(
              &fields, &descriptor) == NPU_DRV_EINVAL);
    fields.descriptor_version = NPU_DRV_MQR4_DESC_VERSION_TILED;
    fields.wide_accumulators_bytes = 272u;
    fields.operand_ddr_mask = 1u;
    CHECK(npu_drv_mqr4_descriptor_encode(
              &fields, &descriptor) == NPU_DRV_EINVAL);

    memset(&dynamic_fields, 0, sizeof(dynamic_fields));
    dynamic_fields.source_addr = 0x1000u;
    dynamic_fields.state_addr = 0x2000u;
    dynamic_fields.destination_addr = 0x3000u;
    dynamic_fields.length = 256u;
    dynamic_fields.user_tag = 0x12345678u;
    dynamic_fields.source_dtype = NPU_DRV_DTYPE_INT32;
    CHECK(npu_drv_dynamic_a8_descriptor_encode(
              &dynamic_fields, &dynamic_descriptor) == NPU_DRV_OK);
    CHECK(dynamic_descriptor.bytes[0] == 1u &&
          dynamic_descriptor.bytes[1] == 4u);
    CHECK(dynamic_descriptor.bytes[0x38] == 0x46u &&
          dynamic_descriptor.bytes[0x39] == 0x10u &&
          dynamic_descriptor.bytes[0x3a] == 0x01u);
    CHECK(dynamic_descriptor.bytes[0x4c] == 24u);
    CHECK(dynamic_descriptor.bytes[0x50] == 0u &&
          dynamic_descriptor.bytes[0x51] == 4u);
    CHECK(dynamic_descriptor.bytes[0x54] == 64u);
    CHECK(dynamic_descriptor.bytes[0x5c] == 0u &&
          dynamic_descriptor.bytes[0x5d] == 1u);
    dynamic_fields.source_dtype = NPU_DRV_DTYPE_INT8;
    CHECK(npu_drv_dynamic_a8_descriptor_encode(
              &dynamic_fields, &dynamic_descriptor) == NPU_DRV_OK);
    CHECK(dynamic_descriptor.bytes[0x38] == 0x45u);
    CHECK(dynamic_descriptor.bytes[0x50] == 0u &&
          dynamic_descriptor.bytes[0x51] == 1u);
    /* 外部描述符携带完整 21-bit 地址；20-bit 紧凑指令不得静默截断。 */
    dynamic_fields.source_addr += UINT64_C(0x100000);
    dynamic_fields.state_addr += UINT64_C(0x100000);
    dynamic_fields.destination_addr += UINT64_C(0x100000);
    CHECK(npu_drv_dynamic_a8_descriptor_encode(
              &dynamic_fields, &dynamic_descriptor) == NPU_DRV_OK);
    CHECK(dynamic_descriptor.bytes[0x0a] == 0x10u);
    dynamic_fields.source_dtype = NPU_DRV_DTYPE_INT4;
    CHECK(npu_drv_dynamic_a8_descriptor_encode(
              &dynamic_fields, &dynamic_descriptor) == NPU_DRV_EINVAL);
    memset(&rms_fields, 0, sizeof(rms_fields));
    rms_fields.source_addr = 0x1000u;
    rms_fields.gamma_addr = 0x2000u;
    rms_fields.state_addr = 0x3000u;
    rms_fields.quant_params_addr = 0x3040u;
    rms_fields.destination_addr = 0x4000u;
    rms_fields.length = 896u;
    rms_fields.user_tag = UINT32_C(0x52534d41);
    CHECK(npu_drv_rms_a8_descriptor_encode(
              &rms_fields, &rms_descriptor) == NPU_DRV_OK);
    CHECK(rms_descriptor.bytes[0] == 1u &&
          rms_descriptor.bytes[1] == 4u);
    CHECK(rms_descriptor.bytes[0x38] == 0x5fu &&
          rms_descriptor.bytes[0x39] == 0x10u &&
          rms_descriptor.bytes[0x3a] == 0x01u);
    CHECK(rms_descriptor.bytes[0x4c] == 25u);
    CHECK(rms_descriptor.bytes[0x50] == 0u &&
          rms_descriptor.bytes[0x51] == 7u);
    CHECK(rms_descriptor.bytes[0x54] == 0u &&
          rms_descriptor.bytes[0x55] == 7u);
    CHECK(rms_descriptor.bytes[0x58] == 64u);
    CHECK(rms_descriptor.bytes[0x5c] == 0x80u &&
          rms_descriptor.bytes[0x5d] == 0x03u);
    rms_fields.source_addr += UINT64_C(0x100000);
    rms_fields.gamma_addr += UINT64_C(0x100000);
    rms_fields.state_addr += UINT64_C(0x100000);
    rms_fields.quant_params_addr += UINT64_C(0x100000);
    rms_fields.destination_addr += UINT64_C(0x100000);
    CHECK(npu_drv_rms_a8_descriptor_encode(
              &rms_fields, &rms_descriptor) == NPU_DRV_OK);
    CHECK(rms_descriptor.bytes[0x0a] == 0x10u);
    rms_fields.quant_params_addr++;
    CHECK(npu_drv_rms_a8_descriptor_encode(
              &rms_fields, &rms_descriptor) == NPU_DRV_EINVAL);
    CHECK(npu_drv_m4ts_state_init(
              2u, UINT32_C(0x3f7ae148), state) == NPU_DRV_OK);
    CHECK(state[0] == 'M' && state[1] == '4' &&
          state[2] == 'T' && state[3] == 'S');
    CHECK(state[4] == 2u && state[8] == 0u && state[12] == 2u);
    CHECK(state[20] == 0x48u && state[21] == 0xe1u &&
          state[22] == 0x7au && state[23] == 0x3fu);
    CHECK(npu_drv_m4ts_fixed_source_state_init(
              2u, UINT32_C(0x3f000000), UINT32_C(0x3f733333), state) ==
          NPU_DRV_OK);
    CHECK(state[16] == 0x00u && state[17] == 0x00u &&
          state[18] == 0x00u && state[19] == 0x3fu);
    CHECK(state[20] == 0x33u && state[21] == 0x33u &&
          state[22] == 0x73u && state[23] == 0x3fu);
    CHECK(npu_drv_m4ts_fixed_source_state_init(
              2u, 0u, UINT32_C(0x3f800000), state) == NPU_DRV_EINVAL);
    CHECK(npu_drv_m4ts_fixed_source_state_init(
              2u, UINT32_C(0xbf000000), UINT32_C(0x3f800000), state) ==
          NPU_DRV_EINVAL);
    CHECK(npu_drv_m4ts_fixed_source_state_init(
              2u, UINT32_C(0x7f800000), UINT32_C(0x3f800000), state) ==
          NPU_DRV_EINVAL);
    return 0;
}

static int test_fixed_burst_batch(void)
{
    fake_platform_t fake;
    npu_drv_platform_ops_t operations;
    npu_driver_t driver;
    npu_drv_cmd128_t commands[3];
    npu_drv_submit_result_t results[3];
    npu_drv_submit_batch_result_t summary;
    size_t index;

    fake_platform_reset(&fake);
    operations = fake_operations(&fake);
    CHECK(npu_drv_init(&driver, &operations) == NPU_DRV_OK);
    for (index = 0u; index < 3u; index++) {
        commands[index] = make_command(
            (uint16_t)(0x20u + index), UINT64_C(0x100) + index);
    }
    CHECK(npu_drv_submit_batch(
              &driver, commands, 3u, results, &summary) == NPU_DRV_OK);
    CHECK(fake.fixed_burst_count == 1u);
    CHECK(fake.beat_count == 6u);
    CHECK(fake.beats[0] == commands[0].lo);
    CHECK(fake.beats[1] == commands[0].hi);
    CHECK(summary.responses_received == 3u);
    CHECK(summary.first_failed_index == NPU_DRV_NO_FAILED_COMMAND);
    CHECK(fake.cache_clean_count == 0u);
    CHECK(fake.write_barrier_count == 1u);

    fake.response_status[1] = 3u;
    CHECK(npu_drv_submit_batch(
              &driver, commands, 3u, results, &summary) ==
          NPU_DRV_EDEVICE);
    CHECK(summary.first_failed_index == 1u);
    fake.response_status[1] = 0u;
    fake.response_override[2] = 1u;
    fake.response_command_id[2] = 0x55u;
    CHECK(npu_drv_submit_batch(
              &driver, commands, 3u, results, &summary) == NPU_DRV_EIO);
    CHECK(summary.first_failed_index == 2u);
    CHECK(npu_drv_submit_batch(
              &driver,
              commands,
              NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS + 1u,
              results,
              &summary) == NPU_DRV_ERANGE);
    return 0;
}

static int test_driver(void)
{
    uint8_t data[64] = {0u};
    fake_platform_t fake;
    npu_drv_platform_ops_t operations;
    npu_driver_t driver;
    npu_drv_cmd128_t command;
    npu_drv_submit_result_t submit;
    npu_drv_task_status_t task;
    npu_drv_event_result_t event_result;
    npu_drv_event_t event;
    npu_drv_global_address_config_t address_config;
    npu_drv_program_status_t program_status;
    uint64_t raw;
    uint64_t irq_status;
    uint64_t isa_features;
    uint32_t mmio_reads_before;

    fake_platform_reset(&fake);
    operations = fake_operations(&fake);
    CHECK(npu_drv_init(&driver, &operations) == NPU_DRV_OK);
    fake.registers[NPU_DRV_REG_ISA_FEATURE / 8u] = UINT64_C(0x1fe7);
    CHECK(npu_drv_require_isa_features(
              &driver,
              NPU_DRV_ISA_DMA_GATHER_ND | NPU_DRV_ISA_DMA_SCATTER_ND,
              &isa_features) == NPU_DRV_OK);
    CHECK(isa_features == UINT64_C(0x1fe7));
    CHECK(npu_drv_require_isa_features(
              &driver,
                  NPU_DRV_ISA_EXTERNAL_DESC_256 |
                  NPU_DRV_ISA_MQR4_V2 | NPU_DRV_ISA_DYNAMIC_A8,
              (uint64_t *)0) == NPU_DRV_OK);
    CHECK(npu_drv_require_isa_features(
              &driver, NPU_DRV_ISA_MQR4_INLINE,
              &isa_features) == NPU_DRV_OK);
    CHECK(npu_drv_require_isa_features(
              &driver, NPU_DRV_ISA_DYNAMIC_A8_INLINE,
              &isa_features) == NPU_DRV_OK);
    CHECK(npu_drv_set_timeout(&driver, 3u, 1000u) == NPU_DRV_OK);
    CHECK(fake.registers[
              (NPU_DRV_REG_TIMEOUT_BASE + 3u * 8u) / 8u] == 1000u);
    CHECK(npu_drv_l1_host_access_enable(&driver, 1u) == NPU_DRV_OK);
    CHECK(fake.registers[NPU_DRV_REG_L1_HOST_ACCESS_ENABLE / 8u] == 1u);
    CHECK(npu_drv_l1_host_access_enable(&driver, 2u) == NPU_DRV_EINVAL);
    CHECK(npu_drv_l1_write64(&driver, 0x40u, UINT64_C(0x0123456789abcdef)) ==
          NPU_DRV_OK);
    CHECK(npu_drv_l1_read64(&driver, 0x40u, &raw) == NPU_DRV_OK);
    CHECK(raw == UINT64_C(0x0123456789abcdef));
    CHECK(npu_drv_l1_read64(&driver, 0x44u, &raw) == NPU_DRV_EINVAL);
    CHECK(npu_drv_l1_read64(&driver, NPU_DRV_L1BUF_BYTES, &raw) ==
          NPU_DRV_ERANGE);
    CHECK(npu_drv_set_base(
              &driver, NPU_DRV_REG_INPUT_BASE, UINT64_C(0x400000)) ==
          NPU_DRV_OK);
    CHECK(npu_drv_set_base(
              &driver, NPU_DRV_REG_INPUT_BASE, UINT64_C(0x400001)) ==
          NPU_DRV_EINVAL);
    CHECK(npu_drv_set_base(
              &driver,
              NPU_DRV_REG_M_AXI_ADDR_LIMIT,
              UINT64_C(0x000000fffffffff8)) == NPU_DRV_OK);
    CHECK(npu_drv_set_base(
              &driver,
              NPU_DRV_REG_M_AXI_ADDR_LIMIT,
              UINT64_C(0x0000010000000000)) == NPU_DRV_ERANGE);
    CHECK(npu_drv_set_base(
              &driver,
              NPU_DRV_REG_PARAM_L1_LIMIT,
              UINT64_C(0x0000000000200000)) == NPU_DRV_OK);
    CHECK(npu_drv_set_base(
              &driver,
              NPU_DRV_REG_PARAM_L1_LIMIT,
              UINT64_C(0x0000000000200008)) == NPU_DRV_ERANGE);
    (void)memset(&address_config, 0, sizeof(address_config));
    address_config.gaddr_bases[1] = UINT64_C(0x00100000);
    address_config.gaddr_bases[2] = UINT64_C(0x00110000);
    address_config.gaddr_bases[3] = UINT64_C(0x00120000);
    address_config.gaddr_bases[4] = UINT64_C(0x00130000);
    address_config.gaddr_bases[5] = UINT64_C(0x00140000);
    address_config.region_bytes[1] = 0x1000u;
    address_config.region_bytes[2] = 0x2000u;
    address_config.region_bytes[3] = 0u;
    address_config.region_bytes[4] = 0x800u;
    address_config.region_bytes[5] = 0u;
    address_config.m_axi_addr_base = UINT64_C(0x00100000);
    address_config.m_axi_addr_limit = UINT64_C(0x00140ff8);
    CHECK(npu_drv_validate_global_address_config(&address_config) ==
          NPU_DRV_OK);
    CHECK(npu_drv_configure_global_addresses(
              &driver, &address_config) == NPU_DRV_OK);
    CHECK(fake.registers[NPU_DRV_REG_INPUT_BASE / 8u] ==
          address_config.gaddr_bases[1]);
    CHECK(fake.registers[NPU_DRV_REG_WEIGHT_BASE / 8u] ==
          address_config.gaddr_bases[2]);
    CHECK(fake.registers[NPU_DRV_REG_WORK_BASE / 8u] ==
          address_config.gaddr_bases[3]);
    CHECK(fake.registers[NPU_DRV_REG_OUTPUT_BASE / 8u] ==
          address_config.gaddr_bases[4]);
    CHECK(fake.registers[NPU_DRV_REG_KV_BASE / 8u] ==
          address_config.gaddr_bases[5]);
    CHECK(fake.registers[NPU_DRV_REG_M_AXI_ADDR_BASE / 8u] ==
          address_config.m_axi_addr_base);
    CHECK(fake.registers[NPU_DRV_REG_M_AXI_ADDR_LIMIT / 8u] ==
          address_config.m_axi_addr_limit);
    address_config.gaddr_bases[1] |= 1u;
    CHECK(npu_drv_validate_global_address_config(&address_config) ==
          NPU_DRV_EINVAL);
    address_config.gaddr_bases[1] &= ~UINT64_C(7);
    address_config.region_bytes[2] = (1u << 24) + 1u;
    CHECK(npu_drv_validate_global_address_config(&address_config) ==
          NPU_DRV_ERANGE);
    address_config.region_bytes[2] = 0x2000u;
    address_config.m_axi_addr_limit = UINT64_C(0x00110000);
    CHECK(npu_drv_validate_global_address_config(&address_config) ==
          NPU_DRV_ERANGE);
    CHECK(npu_drv_irq_enable(
              &driver, NPU_DRV_IRQ_DONE | NPU_DRV_IRQ_ERROR) ==
          NPU_DRV_OK);
    CHECK(fake.registers[NPU_DRV_REG_IRQ_MASK / 8u] ==
          NPU_DRV_IRQ_EXCEPTION);
    fake.registers[NPU_DRV_REG_IRQ_STATUS / 8u] =
        NPU_DRV_IRQ_DONE | NPU_DRV_IRQ_ERROR | UINT64_C(0x80);
    CHECK(npu_drv_irq_status(&driver, &irq_status) == NPU_DRV_OK);
    CHECK(irq_status == (NPU_DRV_IRQ_DONE | NPU_DRV_IRQ_ERROR));
    CHECK(npu_drv_start(&driver) == NPU_DRV_OK);
    CHECK(npu_drv_program_context_set(&driver, 262143u, 262144u) == NPU_DRV_OK);
    CHECK(fake.registers[NPU_DRV_REG_PROGRAM_CONTEXT / 8u] ==
          ((UINT64_C(262144) << 32u) | UINT64_C(262143)));
    CHECK(npu_drv_program_context_set(&driver, 15u, 17u) == NPU_DRV_EINVAL);
    CHECK(npu_drv_program_context_set(&driver, 262144u, 262145u) == NPU_DRV_EINVAL);
    CHECK(npu_drv_program_launch(
              &driver, UINT64_C(0x00150000), 12u) == NPU_DRV_OK);
    CHECK(fake.registers[NPU_DRV_REG_PROGRAM_ADDR / 8u] ==
          UINT64_C(0x00150000));
    CHECK(fake.registers[NPU_DRV_REG_PROGRAM_COMMAND_COUNT / 8u] == 12u);
    CHECK(fake.registers[NPU_DRV_REG_PROGRAM_CONTROL / 8u] ==
          NPU_DRV_PROGRAM_START);
    CHECK(npu_drv_program_launch(
              &driver, UINT64_C(0x00150008), 1u) == NPU_DRV_EINVAL);
    CHECK(npu_drv_program_launch(
              &driver, NPU_DRV_PHYS_ADDR_MASK - 15u, 2u) ==
          NPU_DRV_ERANGE);
    CHECK(npu_drv_program_status_ack(
              &driver, NPU_DRV_PROGRAM_STATUS_BUSY) == NPU_DRV_EINVAL);
    CHECK(npu_drv_program_status_ack(
              &driver, NPU_DRV_PROGRAM_STATUS_CLEAR_MASK) == NPU_DRV_OK);
    CHECK(fake.registers[NPU_DRV_REG_PROGRAM_STATUS / 8u] ==
          NPU_DRV_PROGRAM_STATUS_CLEAR_MASK);
    fake.registers[NPU_DRV_REG_PROGRAM_STATUS / 8u] =
        NPU_DRV_PROGRAM_STATUS_DONE |
        (UINT64_C(0x05) << 8u);
    fake.registers[NPU_DRV_REG_PROGRAM_SUBMITTED / 8u] = 12u;
    fake.registers[NPU_DRV_REG_PROGRAM_COMPLETED / 8u] = 12u;
    CHECK(npu_drv_program_status(&driver, &program_status) == NPU_DRV_OK);
    CHECK(program_status.done == 1u && program_status.busy == 0u &&
          program_status.error == 0u &&
          program_status.error_status == 0x05u &&
          program_status.submitted_count == 12u &&
          program_status.completed_count == 12u);
    CHECK(npu_drv_program_wait(
              &driver, 1u, &program_status) == NPU_DRV_OK);
    fake.registers[NPU_DRV_REG_PROGRAM_STATUS / 8u] =
        NPU_DRV_PROGRAM_STATUS_DONE | NPU_DRV_PROGRAM_STATUS_ERROR |
        (UINT64_C(0x06) << 8u);
    CHECK(npu_drv_program_wait(
              &driver, 1u, &program_status) == NPU_DRV_EDEVICE);
    fake.registers[NPU_DRV_REG_PROGRAM_STATUS / 8u] =
        NPU_DRV_PROGRAM_STATUS_BUSY;
    mmio_reads_before = fake.mmio_read_count;
    CHECK(npu_drv_program_wait(
              &driver, 2u, &program_status) == NPU_DRV_ETIMEOUT);
    CHECK(fake.mmio_read_count - mmio_reads_before == 2u);
    CHECK(npu_drv_program_clear(&driver) == NPU_DRV_OK);
    CHECK(fake.registers[NPU_DRV_REG_PROGRAM_CONTROL / 8u] ==
          NPU_DRV_PROGRAM_CLEAR);

    command = make_command(0x123u, UINT64_C(0x55aa));
    CHECK(npu_drv_submit(&driver, &command, &submit) == NPU_DRV_OK);
    CHECK(fake.fixed_burst_count == 1u);
    CHECK(fake.beat_count == 2u);
    CHECK(submit.command_id == 0x123u);
    CHECK(submit.fifo_free == 7u);
    CHECK(npu_drv_wait_task(
              &driver, 0x123u, 4u, &task) == NPU_DRV_OK);
    CHECK(task.state == NPU_DRV_TASK_TERMINAL);
    CHECK(fake.relax_count == 3u);
    CHECK(npu_drv_ack_task(&driver, 0x123u) == NPU_DRV_OK);
    fake.ack_busy_remaining = 2u;
    CHECK(npu_drv_ack_task_wait(
              &driver, 0x123u, 3u) == NPU_DRV_OK);
    CHECK(fake.relax_count == 5u);
    fake.ack_busy_remaining = 2u;
    CHECK(npu_drv_ack_task_wait(
              &driver, 0x123u, 2u) == NPU_DRV_ETIMEOUT);
    CHECK(fake.relax_count == 6u);
    fake.ack_busy_remaining = 0u;
    fake.ack_result = 2u;
    CHECK(npu_drv_ack_task(&driver, 0x123u) == NPU_DRV_EINVAL);
    fake.ack_result = 3u;
    CHECK(npu_drv_ack_task(&driver, 0x123u) == NPU_DRV_EIO);
    fake.ack_result = 0u;

    event.id = 4u;
    CHECK(npu_drv_wait_event(
              &driver, event, 100u, &event_result) == NPU_DRV_OK);
    CHECK(event_result.state == 2u);
    CHECK(event_result.producer_command_id == 0x321u);
    CHECK(fake.last_control_rs1 == 4u);
    CHECK(npu_drv_fence(&driver, 100u, &raw) == NPU_DRV_OK);
    CHECK(fake.last_control_operation == NPU_DRV_CTL_FENCE);
    CHECK(fake.last_control_rs1 == NPU_DRV_FENCE_ALL_ENGINES);

    CHECK(npu_drv_sync_for_device(&driver, data, sizeof(data)) ==
          NPU_DRV_OK);
    CHECK(npu_drv_sync_for_cpu(&driver, data, sizeof(data)) ==
          NPU_DRV_OK);
    CHECK(fake.cache_clean_count == 1u);
    CHECK(fake.cache_invalidate_count == 1u);
    CHECK(npu_drv_stop(&driver) == NPU_DRV_OK);
    CHECK(npu_drv_soft_reset(&driver) == NPU_DRV_OK);
    fake.registers[NPU_DRV_REG_CORE_STATUS / 8u] =
        NPU_DRV_CORE_STATUS_IDLE;
    CHECK(npu_drv_soft_reset_wait(&driver, 2u) == NPU_DRV_OK);
    fake.registers[NPU_DRV_REG_CORE_STATUS / 8u] =
        NPU_DRV_CORE_STATUS_SOFT_RESET_BUSY;
    CHECK(npu_drv_soft_reset_wait(&driver, 2u) == NPU_DRV_ETIMEOUT);
    CHECK(fake.relax_count == 8u);
    CHECK(npu_drv_irq_ack(&driver, NPU_DRV_IRQ_ALL) == NPU_DRV_OK);
    CHECK(npu_drv_fault_clear(&driver) == NPU_DRV_OK);
    return 0;
}

int main(void)
{
    CHECK(test_references_and_payload() == 0);
    CHECK(test_command() == 0);
    CHECK(test_mqr4_descriptor() == 0);
    CHECK(test_fixed_burst_batch() == 0);
    CHECK(test_driver() == 0);
    puts("npu_driver 128-bit instruction tests: PASS");
    return 0;
}
