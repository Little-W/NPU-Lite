#include "npu_tvm_runtime.h"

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

#define TEST_ARENA_BYTES 4096u
#define TEST_PHYSICAL_BASE UINT64_C(0x00100000)
#define TEST_OUTPUT_VALUE INT32_C(0x12345678)

typedef struct {
    _Alignas(NPU_TVM_RUNTIME_ARENA_ALIGNMENT)
        uint8_t arena[TEST_ARENA_BYTES];
    uint64_t registers[128];
    uint64_t beats[NPU_DRV_CMD_FIFO_MAX_BURST_BEATS];
    uint64_t configured_bases[NPU_TVM_RUNTIME_REGION_COUNT];
    size_t beat_count;
    size_t response_index;
    size_t requested_bytes;
    size_t requested_alignment;
    uint32_t alloc_count;
    uint32_t free_count;
    uint32_t lock_count;
    uint32_t unlock_count;
    uint32_t clean_count;
    uint32_t invalidate_count;
    uint32_t submit_count;
    uint32_t submit_count_at_first_status_query;
    uint32_t status_query_count;
    uint32_t ack_count;
    uint32_t ack_busy_remaining;
    uint32_t fence_count;
    uint32_t start_count;
    uint32_t stop_count;
    uint32_t reset_count;
    uint32_t fault_clear_count;
    uint32_t write_barrier_count;
    uint32_t read_barrier_count;
    uint8_t terminal_status;
    int fail_alloc;
    int fail_submit;
    int fail_lock;
    int payload_observed;
} fake_runtime_t;

static int fake_read64(void *context, uint32_t offset, uint64_t *value)
{
    fake_runtime_t *fake = (fake_runtime_t *)context;

    if (value == (uint64_t *)0 ||
        (offset & 7u) != 0u ||
        offset / 8u >=
            sizeof(fake->registers) / sizeof(fake->registers[0])) {
        return -1;
    }
    *value = fake->registers[offset / 8u];
    return 0;
}

static int fake_write64(void *context,
                        uint32_t offset,
                        uint64_t value,
                        uint8_t strobe)
{
    static const uint32_t base_registers[
        NPU_TVM_RUNTIME_REGION_COUNT] = {
        0u,
        NPU_DRV_REG_INPUT_BASE,
        NPU_DRV_REG_WEIGHT_BASE,
        NPU_DRV_REG_WORK_BASE,
        NPU_DRV_REG_OUTPUT_BASE,
        NPU_DRV_REG_KV_BASE
    };
    fake_runtime_t *fake = (fake_runtime_t *)context;
    uint32_t selector;

    if ((offset & 7u) != 0u ||
        offset / 8u >=
            sizeof(fake->registers) / sizeof(fake->registers[0]) ||
        strobe != NPU_DRV_FULL_WSTRB) {
        return -1;
    }
    fake->registers[offset / 8u] = value;
    for (selector = 1u;
         selector < NPU_TVM_RUNTIME_REGION_COUNT;
         selector++) {
        if (offset == base_registers[selector] && value != 0u) {
            fake->configured_bases[selector] = value;
        }
    }
    if (offset == NPU_DRV_REG_CORE_CONTROL) {
        if (value == NPU_DRV_CORE_START) {
            fake->start_count++;
        } else if (value == NPU_DRV_CORE_STOP) {
            fake->stop_count++;
        } else if (value == NPU_DRV_CORE_SOFT_RESET) {
            fake->reset_count++;
            fake->registers[NPU_DRV_REG_CORE_STATUS / 8u] =
                NPU_DRV_CORE_STATUS_IDLE;
        }
    } else if (offset == NPU_DRV_REG_FAULT_CLEAR && value == 1u) {
        fake->fault_clear_count++;
    }
    return 0;
}

static int fake_submit_fixed_burst(void *context,
                                   uint32_t fifo_offset,
                                   const uint64_t *beats,
                                   size_t beat_count)
{
    static const uint8_t expected_input[] = {1u, 2u, 3u, 4u};
    static const uint8_t expected_weight[] = {5u, 6u, 7u, 8u};
    fake_runtime_t *fake = (fake_runtime_t *)context;
    size_t input_offset;
    size_t weight_offset;

    if (fifo_offset != NPU_DRV_CMD_FIFO_DATA ||
        beats == (const uint64_t *)0 ||
        beat_count == 0u ||
        beat_count > NPU_DRV_CMD_FIFO_MAX_BURST_BEATS) {
        return -1;
    }
    fake->submit_count++;
    if (fake->fail_submit != 0) {
        return -1;
    }
    fake->beat_count = beat_count;
    fake->response_index = 0u;
    memcpy(fake->beats, beats, beat_count * sizeof(beats[0]));
    input_offset =
        (size_t)(fake->configured_bases[1] - TEST_PHYSICAL_BASE);
    weight_offset =
        (size_t)(fake->configured_bases[2] - TEST_PHYSICAL_BASE);
    if (input_offset + sizeof(expected_input) <= TEST_ARENA_BYTES &&
        weight_offset + sizeof(expected_weight) <= TEST_ARENA_BYTES &&
        memcmp(
            fake->arena + input_offset,
            expected_input,
            sizeof(expected_input)) == 0 &&
        memcmp(
            fake->arena + weight_offset,
            expected_weight,
            sizeof(expected_weight)) == 0) {
        fake->payload_observed = 1;
    }
    return 0;
}

static int fake_submit_response(void *context, uint64_t *value)
{
    fake_runtime_t *fake = (fake_runtime_t *)context;
    size_t command_count = fake->beat_count / NPU_DRV_CMD128_BEATS;
    uint16_t command_id;

    if (value == (uint64_t *)0 ||
        fake->response_index >= command_count) {
        return -1;
    }
    command_id = (uint16_t)(
        (fake->beats[
             fake->response_index * NPU_DRV_CMD128_BEATS + 1u] >>
         48u) &
        NPU_DRV_MAX_COMMAND_ID);
    *value = command_id;
    fake->response_index++;
    return 0;
}

static int fake_control(void *context,
                        uint8_t operation,
                        uint64_t rs1,
                        uint64_t rs2,
                        uint64_t *rd)
{
    fake_runtime_t *fake = (fake_runtime_t *)context;

    if (rd == (uint64_t *)0) {
        return -1;
    }
    if (operation == NPU_DRV_CTL_QUERY &&
        rs2 == NPU_DRV_QUERY_STATUS) {
        if (fake->status_query_count == 0u) {
            fake->submit_count_at_first_status_query =
                fake->submit_count;
        }
        fake->status_query_count++;
        *rd = NPU_DRV_TASK_TERMINAL |
              ((uint64_t)fake->terminal_status << 4u) |
              ((rs1 & UINT64_C(0x0fff)) << 12u);
        return 0;
    }
    if (operation == NPU_DRV_CTL_QUERY &&
        rs2 == NPU_DRV_QUERY_ACK) {
        fake->ack_count++;
        if (fake->ack_busy_remaining != 0u) {
            fake->ack_busy_remaining--;
            *rd = 1u;
        } else {
            *rd = 0u;
        }
        return 0;
    }
    if (operation == NPU_DRV_CTL_FENCE) {
        size_t output_offset =
            (size_t)(fake->configured_bases[4] - TEST_PHYSICAL_BASE);
        int32_t output = TEST_OUTPUT_VALUE;
        if (output_offset + sizeof(output) > TEST_ARENA_BYTES) {
            return -1;
        }
        memcpy(fake->arena + output_offset, &output, sizeof(output));
        fake->fence_count++;
        *rd = 0u;
        return 0;
    }
    return -1;
}

static void fake_write_barrier(void *context)
{
    ((fake_runtime_t *)context)->write_barrier_count++;
}

static void fake_read_barrier(void *context)
{
    ((fake_runtime_t *)context)->read_barrier_count++;
}

static void fake_cache_clean(void *context,
                             const void *address,
                             size_t bytes)
{
    fake_runtime_t *fake = (fake_runtime_t *)context;
    if (address != (const void *)0 && bytes != 0u) {
        fake->clean_count++;
    }
}

static void fake_cache_invalidate(void *context,
                                  void *address,
                                  size_t bytes)
{
    fake_runtime_t *fake = (fake_runtime_t *)context;
    if (address != (void *)0 && bytes != 0u) {
        fake->invalidate_count++;
    }
}

static int fake_arena_alloc(void *context,
                            size_t minimum_bytes,
                            size_t alignment,
                            npu_tvm_dma_arena_t *arena)
{
    fake_runtime_t *fake = (fake_runtime_t *)context;

    fake->alloc_count++;
    fake->requested_bytes = minimum_bytes;
    fake->requested_alignment = alignment;
    if (fake->fail_alloc != 0 ||
        arena == (npu_tvm_dma_arena_t *)0 ||
        minimum_bytes > sizeof(fake->arena)) {
        return -1;
    }
    arena->cpu_address = fake->arena;
    arena->physical_address = TEST_PHYSICAL_BASE;
    arena->bytes = sizeof(fake->arena);
    arena->allocation = fake;
    return 0;
}

static void fake_arena_free(void *context, npu_tvm_dma_arena_t *arena)
{
    fake_runtime_t *fake = (fake_runtime_t *)context;
    if (arena != (npu_tvm_dma_arena_t *)0 &&
        arena->allocation == fake) {
        fake->free_count++;
    }
}

static int fake_lock(void *context)
{
    fake_runtime_t *fake = (fake_runtime_t *)context;
    fake->lock_count++;
    return fake->fail_lock;
}

static void fake_unlock(void *context)
{
    ((fake_runtime_t *)context)->unlock_count++;
}

static npu_drv_platform_ops_t fake_driver_operations(
    fake_runtime_t *fake)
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
    return operations;
}

static npu_tvm_runtime_platform_t fake_runtime_platform(
    fake_runtime_t *fake,
    npu_driver_t *driver)
{
    npu_tvm_runtime_platform_t platform;
    memset(&platform, 0, sizeof(platform));
    platform.driver = driver;
    platform.context = fake;
    platform.arena_alloc = fake_arena_alloc;
    platform.arena_free = fake_arena_free;
    platform.lock = fake_lock;
    platform.unlock = fake_unlock;
    platform.task_poll_limit = 16u;
    platform.fence_max_cycles = 64u;
    return platform;
}

static npu_drv_cmd128_t make_command(uint16_t command_id)
{
    npu_drv_cmd_fields_t fields;
    npu_drv_cmd128_t command;

    memset(&fields, 0, sizeof(fields));
    memset(&command, 0, sizeof(command));
    fields.command_id = command_id;
    fields.opcode = NPU_DRV_OPCODE_DMA_COPY_1D;
    fields.dtype = NPU_DRV_DTYPE_INT8;
    fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
    fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
    fields.signal_event.id = NPU_DRV_EVENT_NONE;
    (void)npu_drv_cmd128_encode(&fields, &command);
    return command;
}

static npu_tvm_runtime_model_t make_model(
    const npu_drv_cmd128_t *command,
    const uint16_t *command_ids,
    const uint8_t *weights,
    const npu_tvm_runtime_binding_t *input,
    const npu_tvm_runtime_binding_t *output,
    const npu_tvm_runtime_batch_t *batch)
{
    npu_tvm_runtime_model_t model;

    memset(&model, 0, sizeof(model));
    model.abi_version = NPU_TVM_RUNTIME_ABI_VERSION;
    model.model_name = "mock_model";
    model.command_bytes =
        (const uint8_t *)(const void *)command;
    model.command_count = 1u;
    model.command_ids = command_ids;
    model.command_id_count = 1u;
    model.weights = weights;
    model.weight_bytes = 4u;
    model.weight_base_select = 2u;
    model.weight_region_offset = 0u;
    model.region_bytes[1] = 4u;
    model.region_bytes[2] = 4u;
    model.region_bytes[3] = 64u;
    model.region_bytes[4] = 4u;
    model.region_bytes[5] = 0u;
    model.inputs = input;
    model.input_count = 1u;
    model.outputs = output;
    model.output_count = 1u;
    model.batches = batch;
    model.batch_count = 1u;
    model.l1_base = 0x1000u;
    model.l1_bytes = 1u << 20u;
    model.l1_banks = 16u;
    model.ddr_region_capacity_bytes = 2u * 1024u * 1024u;
    model.task_entries = 16u;
    model.mt = 8u;
    model.kt = 16u;
    model.nt = 8u;
    model.base_mul_rows = 16u;
    model.base_mul_cols = 16u;
    return model;
}

static void make_bindings(npu_tvm_runtime_binding_t *input,
                          npu_tvm_runtime_binding_t *output)
{
    memset(input, 0, sizeof(*input));
    input->name = "input";
    input->base_select = 1u;
    input->dtype = NPU_DRV_DTYPE_INT8;
    input->rank = 2u;
    input->bytes = 4u;
    input->shape[0] = 1u;
    input->shape[1] = 4u;

    memset(output, 0, sizeof(*output));
    output->name = "output";
    output->base_select = 4u;
    output->dtype = NPU_DRV_DTYPE_INT32;
    output->rank = 2u;
    output->bytes = 4u;
    output->shape[0] = 1u;
    output->shape[1] = 1u;
}

static void make_tensors(DLTensor *input,
                         DLTensor *output,
                         uint8_t *input_storage,
                         int32_t *output_storage,
                         int64_t *input_shape,
                         int64_t *input_strides,
                         int64_t *output_shape)
{
    memset(input, 0, sizeof(*input));
    input->data = input_storage;
    input->device.device_type = kDLCPU;
    input->device.device_id = 0;
    input->ndim = 2;
    input->dtype.code = kDLInt;
    input->dtype.bits = 8u;
    input->dtype.lanes = 1u;
    input->shape = input_shape;
    input->strides = input_strides;
    input->byte_offset = 1u;

    memset(output, 0, sizeof(*output));
    output->data = output_storage;
    output->device.device_type = kDLCPU;
    output->device.device_id = 0;
    output->ndim = 2;
    output->dtype.code = kDLInt;
    output->dtype.bits = 32u;
    output->dtype.lanes = 1u;
    output->shape = output_shape;
}

static int test_success_and_validation(void)
{
    static const uint8_t weights[] = {5u, 6u, 7u, 8u};
    uint8_t input_storage[] = {99u, 1u, 2u, 3u, 4u};
    int32_t output_storage[2] = {0, 0};
    int64_t input_shape[] = {1, 4};
    int64_t input_strides[] = {4, 1};
    int64_t output_shape[] = {1, 1};
    fake_runtime_t fake;
    npu_drv_platform_ops_t operations;
    npu_tvm_runtime_platform_t platform;
    npu_driver_t driver;
    npu_drv_cmd128_t command = make_command(7u);
    uint16_t command_ids[] = {7u};
    npu_tvm_runtime_binding_t input_binding;
    npu_tvm_runtime_binding_t output_binding;
    npu_tvm_runtime_batch_t batch;
    npu_tvm_runtime_model_t model;
    DLTensor input;
    DLTensor output;
    DLTensor *inputs[] = {&input};
    DLTensor *outputs[] = {&output};

    memset(&fake, 0, sizeof(fake));
    operations = fake_driver_operations(&fake);
    CHECK(npu_drv_init(&driver, &operations) == NPU_DRV_OK);
    platform = fake_runtime_platform(&fake, &driver);
    make_bindings(&input_binding, &output_binding);
    memset(&batch, 0, sizeof(batch));
    batch.command_count = 1u;
    batch.host_sync_after = 1u;
    model = make_model(
        &command,
        command_ids,
        weights,
        &input_binding,
        &output_binding,
        &batch);
    make_tensors(
        &input,
        &output,
        input_storage,
        output_storage,
        input_shape,
        input_strides,
        output_shape);

    npu_tvm_runtime_unregister_platform();
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_ENOTSUP);
    CHECK(npu_tvm_runtime_register_platform(&platform) == NPU_DRV_OK);
    fake.ack_busy_remaining = 2u;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_OK);
    CHECK(output_storage[0] == TEST_OUTPUT_VALUE);
    CHECK(fake.requested_alignment ==
          NPU_TVM_RUNTIME_ARENA_ALIGNMENT);
    CHECK(fake.requested_bytes == 5u * 256u);
    CHECK(fake.alloc_count == 1u);
    CHECK(fake.free_count == 1u);
    CHECK(fake.lock_count == 1u);
    CHECK(fake.unlock_count == 1u);
    CHECK(fake.clean_count == 1u);
    CHECK(fake.invalidate_count == 1u);
    CHECK(fake.submit_count == 1u);
    CHECK(fake.status_query_count == 1u);
    CHECK(fake.ack_count == 3u);
    CHECK(fake.fence_count == 1u);
    CHECK(fake.start_count == 1u);
    CHECK(fake.stop_count == 1u);
    CHECK(fake.payload_observed == 1);
    CHECK(fake.registers[NPU_DRV_REG_INPUT_BASE / 8u] == 0u);
    CHECK(fake.registers[NPU_DRV_REG_WEIGHT_BASE / 8u] == 0u);
    CHECK(fake.registers[NPU_DRV_REG_WORK_BASE / 8u] == 0u);
    CHECK(fake.registers[NPU_DRV_REG_OUTPUT_BASE / 8u] == 0u);
    CHECK(fake.registers[NPU_DRV_REG_KV_BASE / 8u] == 0u);
    CHECK(fake.registers[NPU_DRV_REG_M_AXI_ADDR_BASE / 8u] == 0u);
    CHECK(fake.registers[NPU_DRV_REG_M_AXI_ADDR_LIMIT / 8u] == 0u);

    input_binding.dtype = NPU_DRV_DTYPE_INT4;
    input_binding.bytes = 4u;
    input_binding.shape[0] = 2u;
    input_binding.shape[1] = 3u;
    input.dtype.bits = 4u;
    input_shape[0] = 2;
    input_shape[1] = 3;
    input_strides[0] = 3;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_OK);
    input_binding.dtype = NPU_DRV_DTYPE_INT8;
    input_binding.bytes = 4u;
    input_binding.shape[0] = 1u;
    input_binding.shape[1] = 4u;
    input.dtype.bits = 8u;
    input_shape[0] = 1;
    input_shape[1] = 4;
    input_strides[0] = 4;

    input_binding.dtype = 4u;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_EINVAL);
    input_binding.dtype = NPU_DRV_DTYPE_INT8;
    model.abi_version++;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_ENOTSUP);
    model.abi_version = NPU_TVM_RUNTIME_ABI_VERSION;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 0, outputs, 1) == NPU_DRV_EINVAL);
    input_strides[1] = 2;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_EINVAL);
    input_strides[1] = 1;
    input_shape[0] = 2;
    input_shape[1] = 2;
    input_strides[0] = 2;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_EINVAL);
    input_shape[0] = 1;
    input_shape[1] = 4;
    input_strides[0] = 4;
    output.byte_offset = 2u;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_EINVAL);
    output.byte_offset = 0u;
    input_binding.region_offset = 2u;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_ERANGE);
    input_binding.region_offset = 0u;
    command_ids[0] = 8u;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_EINVAL);
    CHECK(fake.alloc_count == 2u);
    npu_tvm_runtime_unregister_platform();
    return 0;
}

static int test_multi_burst_sliding_outstanding_window(void)
{
    static const uint8_t weights[] = {5u, 6u, 7u, 8u};
    uint8_t input_storage[] = {99u, 1u, 2u, 3u, 4u};
    int32_t output_storage[2] = {0, 0};
    int64_t input_shape[] = {1, 4};
    int64_t input_strides[] = {4, 1};
    int64_t output_shape[] = {1, 1};
    fake_runtime_t fake;
    npu_drv_platform_ops_t operations;
    npu_tvm_runtime_platform_t platform;
    npu_driver_t driver;
    npu_drv_cmd128_t commands[18];
    uint16_t command_ids[18];
    npu_tvm_runtime_binding_t input_binding;
    npu_tvm_runtime_binding_t output_binding;
    npu_tvm_runtime_batch_t batches[3];
    npu_tvm_runtime_model_t model;
    DLTensor input;
    DLTensor output;
    DLTensor *inputs[] = {&input};
    DLTensor *outputs[] = {&output};
    uint32_t index;

    memset(&fake, 0, sizeof(fake));
    operations = fake_driver_operations(&fake);
    CHECK(npu_drv_init(&driver, &operations) == NPU_DRV_OK);
    platform = fake_runtime_platform(&fake, &driver);
    make_bindings(&input_binding, &output_binding);
    for (index = 0u; index < 18u; index++) {
        command_ids[index] = (uint16_t)(32u + index);
        commands[index] = make_command(command_ids[index]);
    }
    memset(batches, 0, sizeof(batches));
    batches[0].command_count = 8u;
    batches[1].command_offset = 8u;
    batches[1].command_count = 8u;
    batches[1].command_id_offset = 8u;
    batches[2].command_offset = 16u;
    batches[2].command_count = 2u;
    batches[2].command_id_offset = 16u;
    batches[2].host_sync_after = 1u;
    model = make_model(
        commands,
        command_ids,
        weights,
        &input_binding,
        &output_binding,
        batches);
    model.command_count = 18u;
    model.command_id_count = 18u;
    model.batch_count = 3u;
    model.task_entries = 16u;
    make_tensors(
        &input,
        &output,
        input_storage,
        output_storage,
        input_shape,
        input_strides,
        output_shape);

    CHECK(npu_tvm_runtime_register_platform(&platform) == NPU_DRV_OK);
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_OK);
    CHECK(fake.submit_count_at_first_status_query == 2u);
    CHECK(fake.submit_count == 4u);
    CHECK(fake.status_query_count == 18u);
    CHECK(fake.ack_count == 18u);
    CHECK(fake.fence_count == 1u);
    CHECK(output_storage[0] == TEST_OUTPUT_VALUE);
    npu_tvm_runtime_unregister_platform();
    return 0;
}

static int test_error_cleanup(void)
{
    static const uint8_t weights[] = {5u, 6u, 7u, 8u};
    uint8_t input_storage[] = {0u, 1u, 2u, 3u, 4u};
    int32_t output_storage[1] = {0};
    int64_t input_shape[] = {1, 4};
    int64_t input_strides[] = {4, 1};
    int64_t output_shape[] = {1, 1};
    fake_runtime_t fake;
    npu_drv_platform_ops_t operations;
    npu_tvm_runtime_platform_t platform;
    npu_driver_t driver;
    npu_drv_cmd128_t command = make_command(9u);
    uint16_t command_ids[] = {9u};
    npu_tvm_runtime_binding_t input_binding;
    npu_tvm_runtime_binding_t output_binding;
    npu_tvm_runtime_batch_t batch;
    npu_tvm_runtime_model_t model;
    DLTensor input;
    DLTensor output;
    DLTensor *inputs[] = {&input};
    DLTensor *outputs[] = {&output};

    memset(&fake, 0, sizeof(fake));
    operations = fake_driver_operations(&fake);
    CHECK(npu_drv_init(&driver, &operations) == NPU_DRV_OK);
    platform = fake_runtime_platform(&fake, &driver);
    make_bindings(&input_binding, &output_binding);
    memset(&batch, 0, sizeof(batch));
    batch.command_count = 1u;
    batch.host_sync_after = 1u;
    model = make_model(
        &command,
        command_ids,
        weights,
        &input_binding,
        &output_binding,
        &batch);
    make_tensors(
        &input,
        &output,
        input_storage,
        output_storage,
        input_shape,
        input_strides,
        output_shape);
    CHECK(npu_tvm_runtime_register_platform(&platform) == NPU_DRV_OK);

    fake.fail_alloc = 1;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_ENOMEM);
    CHECK(fake.lock_count == 1u);
    CHECK(fake.unlock_count == 1u);
    CHECK(fake.free_count == 0u);
    fake.fail_alloc = 0;

    fake.fail_submit = 1;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_EIO);
    CHECK(fake.alloc_count == 2u);
    CHECK(fake.free_count == 1u);
    CHECK(fake.start_count == 1u);
    CHECK(fake.stop_count == 1u);
    CHECK(fake.reset_count == 3u);
    CHECK(fake.fault_clear_count == 1u);
    CHECK(fake.registers[NPU_DRV_REG_INPUT_BASE / 8u] == 0u);
    CHECK(fake.registers[NPU_DRV_REG_M_AXI_ADDR_LIMIT / 8u] == 0u);
    fake.fail_submit = 0;

    fake.terminal_status = 3u;
    CHECK(npu_tvm_runtime_invoke(
              &model, inputs, 1, outputs, 1) == NPU_DRV_EDEVICE);
    CHECK(fake.ack_count == 1u);
    CHECK(fake.reset_count == 5u);
    CHECK(fake.fault_clear_count == 2u);
    CHECK(fake.free_count == 2u);
    CHECK(fake.lock_count == 3u);
    CHECK(fake.unlock_count == 3u);
    npu_tvm_runtime_unregister_platform();
    return 0;
}

static int test_platform_registration(void)
{
    fake_runtime_t fake;
    npu_drv_platform_ops_t operations;
    npu_tvm_runtime_platform_t platform;
    npu_driver_t driver;

    memset(&fake, 0, sizeof(fake));
    operations = fake_driver_operations(&fake);
    CHECK(npu_drv_init(&driver, &operations) == NPU_DRV_OK);
    platform = fake_runtime_platform(&fake, &driver);
    platform.arena_free = (npu_tvm_arena_free_fn)0;
    CHECK(npu_tvm_runtime_register_platform(&platform) ==
          NPU_DRV_EINVAL);
    platform = fake_runtime_platform(&fake, &driver);
    platform.unlock = (npu_tvm_runtime_unlock_fn)0;
    CHECK(npu_tvm_runtime_register_platform(&platform) ==
          NPU_DRV_EINVAL);
    operations.mmio_read64 = 0;
    CHECK(npu_drv_init(&driver, &operations) == NPU_DRV_OK);
    platform = fake_runtime_platform(&fake, &driver);
    CHECK(npu_tvm_runtime_register_platform(&platform) ==
          NPU_DRV_EINVAL);
    return 0;
}

int main(void)
{
    CHECK(test_platform_registration() == 0);
    CHECK(test_success_and_validation() == 0);
    CHECK(test_multi_burst_sliding_outstanding_window() == 0);
    CHECK(test_error_cleanup() == 0);
    puts("npu_tvm_runtime mock-driver tests: PASS");
    return 0;
}
