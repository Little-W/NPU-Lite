#include "tvm_soc_w4a8_matmul_cb714aab6bc3_model.h"
#include <npu_direct_panel.h>
#include <npu_generated_model.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>
_Static_assert(
    sizeof(tvm_soc_w4a8_matmul_cb714aab6bc3_model_cmd128_t) == NPU_DRV_CMD128_BYTES,
    "generated command record must be 16 bytes");

static const uint16_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_command_ids[4u] = {
    0u, 1u, 2u, 3u
};

static const npu_drv_cmd128_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_replay_rearm_commands[3u] = {
    { .lo = UINT64_C(0x0000000000000000), .hi = UINT64_C(0x0800ffff00010000) },
    { .lo = UINT64_C(0x0000000000000000), .hi = UINT64_C(0x0801ffff01010000) },
    { .lo = UINT64_C(0x0000000000000000), .hi = UINT64_C(0x0802ffff02010000) },
};

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_copy_memory(
    const npu_generated_model_platform_t *platform,
    void *destination,
    const void *source,
    size_t bytes)
{
    if (platform->copy_memory == NULL ||
        platform->copy_memory(
            platform->memory_context, destination, source, bytes) != 0) {
        return NPU_DRV_EIO;
    }
    return NPU_DRV_OK;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_fill_memory(
    const npu_generated_model_platform_t *platform,
    void *destination,
    uint8_t value,
    size_t bytes)
{
    if (platform->fill_memory == NULL ||
        platform->fill_memory(
            platform->memory_context, destination, value, bytes) != 0) {
        return NPU_DRV_EIO;
    }
    return NPU_DRV_OK;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_clear_addresses(npu_driver_t *driver)
{
    static const uint32_t registers[] = {
        NPU_DRV_REG_M_AXI_ADDR_BASE,
        NPU_DRV_REG_INPUT_BASE, NPU_DRV_REG_WEIGHT_BASE,
        NPU_DRV_REG_WORK_BASE, NPU_DRV_REG_OUTPUT_BASE,
        NPU_DRV_REG_KV_BASE, NPU_DRV_REG_M_AXI_ADDR_LIMIT
    };
    uint32_t index;
    int result = NPU_DRV_OK;

    for (index = 0u;
         index < sizeof(registers) / sizeof(registers[0]);
         index++) {
        if (npu_drv_set_base(driver, registers[index], 0u) != NPU_DRV_OK) {
            result = NPU_DRV_EIO;
        }
    }
    return result;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_configure_model_addresses(
    const npu_generated_model_session_t *session)
{
    const npu_generated_model_platform_t *platform;
    npu_drv_global_address_config_t address_config;

    if (session == NULL || session->platform == NULL ||
        session->platform->driver == NULL) {
        return NPU_DRV_EINVAL;
    }
    platform = session->platform;
    address_config = (npu_drv_global_address_config_t) {
        {UINT64_C(0), session->arena_physical + 0u, session->arena_physical + 256u, session->arena_physical + 512u, session->arena_physical + 1792u, session->arena_physical + 2816u},
        {0u, 256u, 192u, 1280u, 1024u, 0u},
        session->arena_physical,
        session->arena_physical + 3320u
    };
    return npu_drv_configure_global_addresses(
        platform->driver, &address_config);
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_wait_program(
    const npu_generated_model_platform_t *platform)
{
    npu_drv_program_status_t status;
    uint32_t poll_limit = platform->task_poll_limit == 0u
        ? NPU_GENERATED_DEFAULT_POLL_LIMIT : platform->task_poll_limit;
    uint32_t poll;
    int result;

    if (platform->wait_mode == NPU_GENERATED_WAIT_POLL) {
        return npu_drv_program_wait(
            platform->driver, poll_limit, &status);
    }
    for (poll = 0u; poll < poll_limit; poll++) {
        result = npu_drv_program_wait(platform->driver, 1u, &status);
        if (result != NPU_DRV_ETIMEOUT) {
            int ack_result = npu_drv_irq_ack(
                platform->driver, NPU_DRV_IRQ_ALL);
            return result == NPU_DRV_OK ? ack_result : result;
        }
        if (platform->wait_for_interrupt(
                platform->interrupt_context,
                NPU_DRV_PROGRAM_COMPLETION_ID) != 0) {
            return NPU_DRV_EIO;
        }
        result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    result = npu_drv_program_wait(platform->driver, 1u, &status);
    if (result == NPU_DRV_OK) {
        result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
    }
    return result;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_wait_and_ack(
    const npu_generated_model_platform_t *platform,
    uint16_t command_id)
{
    npu_drv_task_status_t status;
    uint32_t poll_limit = platform->task_poll_limit == 0u
        ? NPU_GENERATED_DEFAULT_POLL_LIMIT : platform->task_poll_limit;
    uint32_t poll;
    int result;

    if (platform->wait_mode == NPU_GENERATED_WAIT_POLL) {
        result = npu_drv_wait_task(
            platform->driver, command_id, poll_limit, &status);
        if (result != NPU_DRV_OK) {
            return result;
        }
    } else {
        for (poll = 0u; poll < poll_limit; poll++) {
            result = npu_drv_query_status(
                platform->driver, command_id, &status);
            if (result != NPU_DRV_OK) {
                return result;
            }
            if (status.state == NPU_DRV_TASK_TERMINAL) {
                result = npu_drv_irq_ack(
                    platform->driver, NPU_DRV_IRQ_ALL);
                if (result != NPU_DRV_OK) {
                    return result;
                }
                break;
            }
            if (platform->wait_for_interrupt(
                    platform->interrupt_context, command_id) != 0) {
                return NPU_DRV_EIO;
            }
            result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
            if (result != NPU_DRV_OK) {
                return result;
            }
        }
        if (poll == poll_limit) {
            return NPU_DRV_ETIMEOUT;
        }
    }
    result = npu_drv_ack_task_wait(
        platform->driver, command_id, poll_limit);
    if (result != NPU_DRV_OK) {
        return result;
    }
    return status.status == 0u ? NPU_DRV_OK : NPU_DRV_EDEVICE;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_resolve_device_range(
    const npu_generated_model_platform_t *platform,
    const void *address,
    size_t bytes,
    uint64_t *physical_address)
{
    if (platform == NULL || platform->resolve_physical_address == NULL ||
        address == NULL || physical_address == NULL || bytes == 0u ||
        bytes > (size_t)(NPU_DRV_PHYS_ADDR_MASK + UINT64_C(1)) ||
        platform->resolve_physical_address(
            platform->memory_context, address, bytes,
            physical_address) != 0 ||
        *physical_address > NPU_DRV_PHYS_ADDR_MASK ||
        (uint64_t)(bytes - 1u) >
            NPU_DRV_PHYS_ADDR_MASK - *physical_address) {
        return NPU_DRV_ENOTSUP;
    }
    return NPU_DRV_OK;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_configure_device_dma_addresses(
    const npu_generated_model_session_t *session,
    uint64_t source_physical,
    uint64_t destination_physical,
    uint32_t bytes,
    uint8_t has_source)
{
    npu_drv_global_address_config_t address_config = {0};
    uint64_t source_base;
    uint64_t destination_base;
    uint64_t minimum_address;
    uint64_t maximum_address;
    uint32_t source_offset;
    uint32_t destination_offset;
    uint32_t selector;

    if (session == NULL || session->platform == NULL ||
        session->platform->driver == NULL || bytes == 0u ||
        bytes > NPU_GENERATED_DEVICE_DMA_MAX_BYTES) {
        return NPU_DRV_EINVAL;
    }
    destination_base = destination_physical & ~UINT64_C(7);
    destination_offset = (uint32_t)(destination_physical - destination_base);
    if (destination_offset > NPU_DRV_GADDR_REGION_OFFSET_BYTES - bytes) {
        return NPU_DRV_ERANGE;
    }
    minimum_address = destination_base;
    maximum_address =
        (destination_physical + (uint64_t)bytes - UINT64_C(1)) &
        ~UINT64_C(7);
    source_base = destination_base;
    source_offset = 0u;
    if (has_source != 0u) {
        source_base = source_physical & ~UINT64_C(7);
        source_offset = (uint32_t)(source_physical - source_base);
        if (source_offset > NPU_DRV_GADDR_REGION_OFFSET_BYTES - bytes) {
            return NPU_DRV_ERANGE;
        }
        if (source_base < minimum_address) {
            minimum_address = source_base;
        }
        if (((source_physical + (uint64_t)bytes - UINT64_C(1)) &
             ~UINT64_C(7)) > maximum_address) {
            maximum_address =
                (source_physical + (uint64_t)bytes - UINT64_C(1)) &
                ~UINT64_C(7);
        }
    }
    for (selector = 1u; selector < NPU_DRV_GADDR_BASE_COUNT; selector++) {
        address_config.gaddr_bases[selector] = minimum_address;
    }
    if (has_source != 0u) {
        address_config.gaddr_bases[1] = source_base;
        address_config.region_bytes[1] = source_offset + bytes;
    }
    address_config.gaddr_bases[4] = destination_base;
    address_config.region_bytes[4] = destination_offset + bytes;
    address_config.m_axi_addr_base = minimum_address;
    address_config.m_axi_addr_limit = maximum_address;
    return npu_drv_configure_global_addresses(
        session->platform->driver, &address_config);
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit_device_copy(
    const npu_generated_model_platform_t *platform,
    uint32_t source_aref,
    uint32_t destination_aref,
    uint32_t bytes)
{
    npu_drv_cmd_fields_t fields = {0};
    npu_drv_cmd128_t command;
    npu_drv_submit_result_t response;
    npu_drv_submit_batch_result_t summary;
    int result;

    fields.command_id = (uint16_t)1023u;
    fields.opcode = NPU_DRV_OPCODE_DMA_COPY_1D;
    fields.dtype = NPU_DRV_DTYPE_INT8;
    fields.header_flags =
        platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT
        ? (uint8_t)(NPU_DRV_HEADER_IRQ_SUCCESS | NPU_DRV_HEADER_IRQ_ERROR)
        : 0u;
    fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
    fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
    fields.signal_event.id = NPU_DRV_EVENT_NONE;
    if (npu_drv_payload_field_set(
            &fields.payload, 52u, 28u, source_aref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            &fields.payload, 24u, 28u, destination_aref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            &fields.payload, 4u, 20u, bytes) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            &fields.payload, 2u, 2u, NPU_DRV_DTYPE_INT8) != NPU_DRV_OK ||
        npu_drv_cmd128_encode(&fields, &command) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    result = npu_drv_submit_batch(
        platform->driver, &command, 1u, &response, &summary);
    if (result != NPU_DRV_OK) {
        return result;
    }
    return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_wait_and_ack(
        platform, (uint16_t)1023u);
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit_device_fill(
    const npu_generated_model_platform_t *platform,
    uint32_t destination_aref,
    uint32_t bytes)
{
    npu_drv_cmd_fields_t fields = {0};
    npu_drv_cmd128_t command;
    npu_drv_submit_result_t response;
    npu_drv_submit_batch_result_t summary;
    int result;

    fields.command_id = (uint16_t)1023u;
    fields.opcode = NPU_DRV_OPCODE_DMA_FILL;
    fields.dtype = NPU_DRV_DTYPE_INT8;
    fields.header_flags =
        platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT
        ? (uint8_t)(NPU_DRV_HEADER_IRQ_SUCCESS | NPU_DRV_HEADER_IRQ_ERROR)
        : 0u;
    fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
    fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
    fields.signal_event.id = NPU_DRV_EVENT_NONE;
    if (npu_drv_payload_field_set(
            &fields.payload, 52u, 28u, destination_aref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            &fields.payload, 32u, 20u, bytes) != NPU_DRV_OK ||
        npu_drv_cmd128_encode(&fields, &command) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    result = npu_drv_submit_batch(
        platform->driver, &command, 1u, &response, &summary);
    if (result != NPU_DRV_OK) {
        return result;
    }
    return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_wait_and_ack(
        platform, (uint16_t)1023u);
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_try_device_dma_copy(
    npu_generated_model_session_t *session,
    void *destination,
    const void *source,
    size_t bytes,
    uint8_t source_device_owned)
{
    const npu_generated_model_platform_t *platform;
    uint64_t source_physical;
    uint64_t destination_physical;
    size_t transferred = 0u;
    int result;
    int restore_result;

    if (session == NULL || session->platform == NULL ||
        session->initialized == 0u || session->core_started == 0u ||
        session->addresses_configured == 0u || destination == NULL ||
        source == NULL || bytes < NPU_GENERATED_DEVICE_DMA_MIN_BYTES) {
        return NPU_DRV_ENOTSUP;
    }
    platform = session->platform;
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_resolve_device_range(
        platform, source, bytes, &source_physical);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_resolve_device_range(
        platform, destination, bytes, &destination_physical);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (source_physical == destination_physical) {
        return source_device_owned != 0u
            ? npu_drv_sync_for_cpu(platform->driver, destination, bytes)
            : npu_drv_sync_for_device(platform->driver, destination, bytes);
    }
    if ((source_physical < destination_physical &&
         destination_physical - source_physical < (uint64_t)bytes) ||
        (destination_physical < source_physical &&
         source_physical - destination_physical < (uint64_t)bytes)) {
        return NPU_DRV_ENOTSUP;
    }
    result = source_device_owned != 0u
        ? npu_drv_sync_for_cpu(platform->driver, (void *)(uintptr_t)source, bytes)
        : npu_drv_sync_for_device(platform->driver, source, bytes);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_sync_for_device(platform->driver, destination, bytes);
    if (result != NPU_DRV_OK) {
        return result;
    }
    while (transferred < bytes) {
        uint32_t chunk = (bytes - transferred) >
                (size_t)NPU_GENERATED_DEVICE_DMA_MAX_BYTES
            ? NPU_GENERATED_DEVICE_DMA_MAX_BYTES
            : (uint32_t)(bytes - transferred);
        uint32_t source_aref;
        uint32_t destination_aref;

        result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_configure_device_dma_addresses(
            session, source_physical + transferred,
            destination_physical + transferred, chunk, 1u);
        if (result != NPU_DRV_OK) {
            goto restore;
        }
        result = npu_drv_aref_encode(
            1u, 1u,
            (uint32_t)((source_physical + transferred) & UINT64_C(7)),
            &source_aref);
        if (result == NPU_DRV_OK) {
            result = npu_drv_aref_encode(
                1u, 4u,
                (uint32_t)((destination_physical + transferred) & UINT64_C(7)),
                &destination_aref);
        }
        if (result == NPU_DRV_OK) {
            result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit_device_copy(
                platform, source_aref, destination_aref, chunk);
        }
        if (result != NPU_DRV_OK) {
            goto restore;
        }
        transferred += (size_t)chunk;
    }
    result = NPU_DRV_OK;

restore:
    restore_result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_configure_model_addresses(session);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (restore_result != NPU_DRV_OK) {
        return restore_result;
    }
    return npu_drv_sync_for_cpu(platform->driver, destination, bytes);
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_copy_or_fallback(
    npu_generated_model_session_t *session,
    void *destination,
    const void *source,
    size_t bytes,
    uint8_t source_device_owned)
{
    const npu_generated_model_platform_t *platform;
    int result;

    if (session == NULL || session->platform == NULL) {
        return NPU_DRV_EINVAL;
    }
    platform = session->platform;
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_try_device_dma_copy(
        session, destination, source, bytes, source_device_owned);
    if (result == NPU_DRV_OK) {
        return NPU_DRV_OK;
    }
    if (result != NPU_DRV_ENOTSUP) {
        return result;
    }
    if (source_device_owned != 0u) {
        result = npu_drv_sync_for_cpu(
            platform->driver, (void *)(uintptr_t)source, bytes);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_copy_memory(platform, destination, source, bytes);
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_try_device_dma_fill(
    npu_generated_model_session_t *session,
    void *destination,
    size_t bytes)
{
    const npu_generated_model_platform_t *platform;
    size_t transferred = 0u;
    int result;
    int restore_result;

    if (session == NULL || session->platform == NULL ||
        session->core_started == 0u ||
        session->addresses_configured == 0u || destination == NULL ||
        bytes < NPU_GENERATED_DEVICE_DMA_MIN_BYTES ||
        session->arena_physical > NPU_DRV_PHYS_ADDR_MASK ||
        (uint64_t)(bytes - 1u) >
            NPU_DRV_PHYS_ADDR_MASK - session->arena_physical) {
        return NPU_DRV_ENOTSUP;
    }
    platform = session->platform;
    result = npu_drv_sync_for_device(platform->driver, destination, bytes);
    if (result != NPU_DRV_OK) {
        return result;
    }
    while (transferred < bytes) {
        uint32_t chunk = (bytes - transferred) >
                (size_t)NPU_GENERATED_DEVICE_DMA_MAX_BYTES
            ? NPU_GENERATED_DEVICE_DMA_MAX_BYTES
            : (uint32_t)(bytes - transferred);
        uint32_t destination_aref;

        result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_configure_device_dma_addresses(
            session, UINT64_C(0), session->arena_physical + transferred,
            chunk, 0u);
        if (result != NPU_DRV_OK) {
            goto restore;
        }
        result = npu_drv_aref_encode(
            1u, 4u,
            (uint32_t)((session->arena_physical + transferred) & UINT64_C(7)),
            &destination_aref);
        if (result == NPU_DRV_OK) {
            result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit_device_fill(
                platform, destination_aref, chunk);
        }
        if (result != NPU_DRV_OK) {
            goto restore;
        }
        transferred += (size_t)chunk;
    }
    result = NPU_DRV_OK;

restore:
    restore_result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_configure_model_addresses(session);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (restore_result != NPU_DRV_OK) {
        return restore_result;
    }
    return npu_drv_sync_for_cpu(platform->driver, destination, bytes);
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_fill_or_fallback(
    npu_generated_model_session_t *session,
    void *destination,
    size_t bytes)
{
    int result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_try_device_dma_fill(session, destination, bytes);

    if (result == NPU_DRV_ENOTSUP) {
        return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_fill_memory(
            session->platform, destination, UINT8_C(0), bytes);
    }
    return result;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit(
    const npu_generated_model_platform_t *platform,
    uint32_t command_offset,
    uint32_t command_count)
{
    npu_drv_cmd128_t commands[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_result_t responses[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_batch_result_t summary;
    uint32_t index;

    if (command_count == 0u ||
        command_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS ||
        command_offset > 4u - command_count) {
        return NPU_DRV_EINVAL;
    }
    for (index = 0u; index < command_count; index++) {
        commands[index].lo =
            tvm_soc_w4a8_matmul_cb714aab6bc3_model_commands[command_offset + index].low;
        commands[index].hi =
            tvm_soc_w4a8_matmul_cb714aab6bc3_model_commands[command_offset + index].high;
        if (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT) {
            commands[index].hi |=
                (uint64_t)(NPU_DRV_HEADER_IRQ_SUCCESS |
                           NPU_DRV_HEADER_IRQ_ERROR) << 20u;
        }
    }
    return npu_drv_submit_batch(
        platform->driver, commands, command_count, responses, &summary);
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit_range(
    const npu_generated_model_platform_t *platform,
    uint32_t command_offset,
    uint32_t command_count)
{
    while (command_count != 0u) {
        uint32_t burst_count = command_count;
        int result;

        if (burst_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {
            burst_count = NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS;
        }
        result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit(
            platform, command_offset, burst_count);
        if (result != NPU_DRV_OK) {
            return result;
        }
        command_offset += burst_count;
        command_count -= burst_count;
    }
    return NPU_DRV_OK;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_rearm_for_replay(
    const npu_generated_model_platform_t *platform)
{
    npu_drv_cmd128_t commands[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_result_t responses[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_batch_result_t summary;
    uint32_t command_offset = 0u;

    while (command_offset < 3u) {
        uint32_t burst_count = 3u - command_offset;
        uint32_t index;
        int result;

        if (burst_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {
            burst_count = NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS;
        }
        for (index = 0u; index < burst_count; index++) {
            commands[index] =
                tvm_soc_w4a8_matmul_cb714aab6bc3_generated_replay_rearm_commands[command_offset + index];
            if (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT) {
                commands[index].hi |=
                    (uint64_t)(NPU_DRV_HEADER_IRQ_SUCCESS |
                               NPU_DRV_HEADER_IRQ_ERROR) << 20u;
            }
        }
        result = npu_drv_submit_batch(
            platform->driver, commands, burst_count, responses, &summary);
        if (result != NPU_DRV_OK) {
            return result;
        }
        for (index = 0u; index < burst_count; index++) {
            result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_wait_and_ack(
                platform, (uint16_t)(command_offset + index));
            if (result != NPU_DRV_OK) {
                return result;
            }
        }
        command_offset += burst_count;
    }
    return NPU_DRV_OK;
}

static int tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(
    npu_generated_model_session_t *session,
    int result)
{
    const npu_generated_model_platform_t *platform;

    if (session == NULL) {
        return result == NPU_DRV_OK ? NPU_DRV_EINVAL : result;
    }
    platform = session->platform;
    if (platform == NULL || platform->driver == NULL) {
        (void)memset(session, 0, sizeof(*session));
        return result == NPU_DRV_OK ? NPU_DRV_EINVAL : result;
    }
    if (session->core_started != 0u) {
        int cleanup_result = npu_drv_stop(platform->driver);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
    }
    if (session->irq_enabled != 0u) {
        int cleanup_result = npu_drv_irq_enable(platform->driver, 0u);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
    }
    if (result != NPU_DRV_OK) {
        (void)npu_drv_soft_reset(platform->driver);
        (void)npu_drv_fault_clear(platform->driver);
    }
    if (session->addresses_configured != 0u) {
        int cleanup_result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_clear_addresses(platform->driver);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
    }
    (void)memset(session, 0, sizeof(*session));
    return result;
}

int32_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_deinit(npu_generated_model_session_t *session)
{
    if (session == NULL || session->initialized == 0u) {
        return NPU_DRV_EINVAL;
    }
    return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, NPU_DRV_OK);
}

int32_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_init(
    npu_generated_model_session_t *session,
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t supplied_arena_bytes)
{
    int result;

    if (session == NULL || session->platform != NULL ||
        session->arena_cpu != NULL || session->arena_physical != 0u ||
        session->arena_bytes != 0u || session->initialized != 0u ||
        session->core_started != 0u || session->irq_enabled != 0u ||
        session->addresses_configured != 0u || session->wait_mode != 0u ||
        session->program_mode != 0u || session->reserved[0] != 0u ||
        session->reserved[1] != 0u || platform == NULL ||
        platform->driver == NULL || platform->copy_memory == NULL ||
        platform->fill_memory == NULL || arena_cpu == NULL ||
        supplied_arena_bytes < 3328u ||
        ((uintptr_t)arena_cpu & 255u) != 0u ||
        (arena_physical & 255u) != 0u ||
        arena_physical > NPU_DRV_PHYS_ADDR_MASK ||
        3327u > NPU_DRV_PHYS_ADDR_MASK - arena_physical ||
        platform->wait_mode > NPU_GENERATED_WAIT_INTERRUPT ||
        platform->program_mode > NPU_GENERATED_PROGRAM_SEQUENCER ||
        platform->reserved[0] != 0u || platform->reserved[1] != 0u ||
        platform->reserved[2] != 0u || platform->reserved[3] != 0u ||
        platform->reserved[4] != 0u || platform->reserved[5] != 0u ||
        (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT &&
         platform->wait_for_interrupt == NULL)) {
        return NPU_DRV_EINVAL;
    }
    session->platform = platform;
    session->arena_cpu = arena_cpu;
    session->arena_physical = arena_physical;
    session->arena_bytes = supplied_arena_bytes;
    session->wait_mode = platform->wait_mode;
    session->program_mode = platform->program_mode;
    result = npu_drv_soft_reset_wait(
        platform->driver,
        platform->task_poll_limit == 0u
            ? NPU_GENERATED_DEFAULT_POLL_LIMIT
            : platform->task_poll_limit);
    if (result != NPU_DRV_OK) {
        return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
    }
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_configure_model_addresses(session);
    if (result != NPU_DRV_OK) {
        return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
    }
    session->addresses_configured = 1u;
    if (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT) {
        result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {
            return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
        }
        result = npu_drv_irq_enable(platform->driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {
            return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
        }
        session->irq_enabled = 1u;
    }
    result = npu_drv_start(platform->driver);
    if (result != NPU_DRV_OK) {
        return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
    }
    session->core_started = 1u;
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_fill_or_fallback(session, arena_cpu, 3328u);
    if (result != NPU_DRV_OK) {
        return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
    }
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_copy_memory(
        platform, arena_cpu + 256u,
        tvm_soc_w4a8_matmul_cb714aab6bc3_model_weights, 192u);
    if (result != NPU_DRV_OK) {
        return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
    }
    if (platform->program_mode == NPU_GENERATED_PROGRAM_SEQUENCER) {
        result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_copy_memory(
            platform, arena_cpu + 3072u,
            tvm_soc_w4a8_matmul_cb714aab6bc3_model_commands, 64u);
        if (result != NPU_DRV_OK) {
            return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
        }
    }
    result = npu_drv_sync_for_device(
        platform->driver, arena_cpu, 3328u);
    if (result != NPU_DRV_OK) {
        return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
    }
    session->initialized = 1u;
    return NPU_DRV_OK;
}

int32_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_run_token(
    npu_generated_model_session_t *session,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count)
{
    const npu_generated_model_platform_t *platform;
    uint8_t *arena_cpu;
    uint64_t arena_physical;
    uint32_t command_index = 0u;
    uint32_t next_command = 0u;
    int result = NPU_DRV_OK;

    (void)command_index;
    (void)next_command;

    if (session == NULL || session->initialized == 0u ||
        session->platform == NULL || session->arena_cpu == NULL ||
        session->core_started == 0u ||
        session->addresses_configured == 0u ||
        session->wait_mode != session->platform->wait_mode ||
        session->program_mode != session->platform->program_mode ||
        inputs == NULL || outputs == NULL ||
        input_count != 1u || output_count != 1u) {
        return NPU_DRV_EINVAL;
    }
    platform = session->platform;
    arena_cpu = session->arena_cpu;
    arena_physical = session->arena_physical;
    if (outputs[0u] == NULL) {
        return NPU_DRV_EINVAL;
    }
    if (inputs[0u] == NULL) {
        return NPU_DRV_EINVAL;
    }
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_copy_or_fallback(
        session, arena_cpu + 0u,
        inputs[0u], 256u, 0u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    const npu_direct_panel_shape_t direct_shape_0 = {
        16u, 16u, 16u, (npu_drv_dtype_t)1u, 1u
    };
    result = npu_direct_panel_pack_compact_a(
        arena_cpu + 512u,
        256u,
        arena_cpu + 0u,
        256u, 16u, &direct_shape_0);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_sync_for_device(
        platform->driver, arena_cpu + 0u,
        256u);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    result = npu_drv_sync_for_device(
        platform->driver, arena_cpu + 512u,
        256u);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    if (platform->program_mode == NPU_GENERATED_PROGRAM_SEQUENCER) {
        result = npu_drv_program_launch(
            platform->driver,
            arena_physical + 3072u,
            4u);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
        result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_wait_program(platform);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
    } else {
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit_range(platform, 0u, 4u);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    next_command = 4u;
    for (command_index = 0u;
         command_index < 4u;
         command_index++) {
        result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_wait_and_ack(
            platform, tvm_soc_w4a8_matmul_cb714aab6bc3_generated_command_ids[command_index]);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
        if (next_command < 4u) {
            result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_submit(platform, next_command, 1u);
            if (result != NPU_DRV_OK) {
                goto cleanup;
            }
            next_command++;
        }
    }
        {
            uint64_t fence_result;
            result = npu_drv_fence(
                platform->driver,
                platform->fence_max_cycles == 0u
                    ? NPU_GENERATED_DEFAULT_FENCE_CYCLES
                    : platform->fence_max_cycles,
                &fence_result);
        }
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
    }
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_rearm_for_replay(platform);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    const npu_direct_panel_shape_t restore_shape_0 = {
        16u, 16u, 16u, (npu_drv_dtype_t)1u, 0u
    };
    result = npu_drv_sync_for_cpu(
        platform->driver, arena_cpu + 768u,
        1024u);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    result = npu_direct_panel_unpack_c(
        arena_cpu + 1792u,
        1024u, 64u,
        arena_cpu + 768u,
        1024u, (npu_drv_dtype_t)2u,
        &restore_shape_0);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_copy_or_fallback(
        session, outputs[0u],
        arena_cpu + 1792u, 1024u, 0u);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }

cleanup:
    if (result != NPU_DRV_OK) {
        return tvm_soc_w4a8_matmul_cb714aab6bc3_generated_shutdown(session, result);
    }
    return NPU_DRV_OK;
}

int32_t tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry(
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t supplied_arena_bytes,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count)
{
    npu_generated_model_session_t session = {0};
    int result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_init(
        &session, platform, arena_cpu, arena_physical,
        supplied_arena_bytes);

    if (result == NPU_DRV_OK) {
        result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_run_token(
            &session, inputs, input_count, outputs, output_count);
    }
    if (session.initialized != 0u) {
        int cleanup_result = tvm_soc_w4a8_matmul_cb714aab6bc3_generated_entry_deinit(&session);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
    }
    return result;
}
