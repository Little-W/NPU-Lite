#include "tvm_soc_int4_matmul_6b8e054a1d77_model.h"
#include <npu_direct_panel.h>
#include <npu_generated_model.h>

#include <stddef.h>
#include <stdint.h>
_Static_assert(
    sizeof(tvm_soc_int4_matmul_6b8e054a1d77_model_cmd128_t) == NPU_DRV_CMD128_BYTES,
    "generated command record must be 16 bytes");

static const uint16_t tvm_soc_int4_matmul_6b8e054a1d77_generated_command_ids[4u] = {
    0u, 1u, 2u, 3u
};

static int tvm_soc_int4_matmul_6b8e054a1d77_generated_copy_memory(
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

static int tvm_soc_int4_matmul_6b8e054a1d77_generated_fill_memory(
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

static int tvm_soc_int4_matmul_6b8e054a1d77_generated_clear_addresses(npu_driver_t *driver)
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

static int tvm_soc_int4_matmul_6b8e054a1d77_generated_wait_program(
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
            return result;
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
    return npu_drv_program_wait(platform->driver, 1u, &status);
}

static int tvm_soc_int4_matmul_6b8e054a1d77_generated_wait_and_ack(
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

static int tvm_soc_int4_matmul_6b8e054a1d77_generated_submit(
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
            tvm_soc_int4_matmul_6b8e054a1d77_model_commands[command_offset + index].low;
        commands[index].hi =
            tvm_soc_int4_matmul_6b8e054a1d77_model_commands[command_offset + index].high;
        if (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT) {
            commands[index].hi |=
                (uint64_t)(NPU_DRV_HEADER_IRQ_SUCCESS |
                           NPU_DRV_HEADER_IRQ_ERROR) << 20u;
        }
    }
    return npu_drv_submit_batch(
        platform->driver, commands, command_count, responses, &summary);
}

static int tvm_soc_int4_matmul_6b8e054a1d77_generated_submit_range(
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
        result = tvm_soc_int4_matmul_6b8e054a1d77_generated_submit(
            platform, command_offset, burst_count);
        if (result != NPU_DRV_OK) {
            return result;
        }
        command_offset += burst_count;
        command_count -= burst_count;
    }
    return NPU_DRV_OK;
}

int32_t tvm_soc_int4_matmul_6b8e054a1d77_generated_entry(
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t arena_bytes,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count)
{
    npu_drv_global_address_config_t address_config = {
        {UINT64_C(0), arena_physical + 0u, arena_physical + 256u, arena_physical + 512u, arena_physical + 1792u, arena_physical + 2816u},
        {0u, 128u, 192u, 1152u, 1024u, 0u},
        arena_physical,
        arena_physical + 3320u
    };
    uint32_t command_index = 0u;
    uint32_t next_command = 0u;
    int addresses_configured = 0;
    int core_started = 0;
    int irq_enabled = 0;
    int result;

    (void)command_index;
    (void)next_command;

    if (platform == NULL || platform->driver == NULL ||
        platform->copy_memory == NULL || platform->fill_memory == NULL ||
        arena_cpu == NULL || arena_bytes < 3328u ||
        inputs == NULL || outputs == NULL ||
        input_count != 1u || output_count != 1u ||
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
    if (outputs[0u] == NULL) {
        return NPU_DRV_EINVAL;
    }
    result = tvm_soc_int4_matmul_6b8e054a1d77_generated_fill_memory(
        platform, arena_cpu, UINT8_C(0), 3328u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = tvm_soc_int4_matmul_6b8e054a1d77_generated_copy_memory(
        platform, arena_cpu + 256u,
        tvm_soc_int4_matmul_6b8e054a1d77_model_weights, 192u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (inputs[0u] == NULL) {
        return NPU_DRV_EINVAL;
    }
    result = tvm_soc_int4_matmul_6b8e054a1d77_generated_copy_memory(
        platform, arena_cpu + 0u,
        inputs[0u], 128u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    const npu_direct_panel_shape_t direct_shape_0 = {
        16u, 16u, 16u, (npu_drv_dtype_t)0u, 0u
    };
    result = npu_direct_panel_pack_compact_a(
        arena_cpu + 512u,
        128u,
        arena_cpu + 0u,
        128u, 8u, &direct_shape_0);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (platform->program_mode == NPU_GENERATED_PROGRAM_SEQUENCER) {
        result = tvm_soc_int4_matmul_6b8e054a1d77_generated_copy_memory(
            platform, arena_cpu + 3072u,
            tvm_soc_int4_matmul_6b8e054a1d77_model_commands, 64u);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    result = npu_drv_sync_for_device(
        platform->driver, arena_cpu, 3328u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_soft_reset_wait(
        platform->driver,
        platform->task_poll_limit == 0u
            ? NPU_GENERATED_DEFAULT_POLL_LIMIT
            : platform->task_poll_limit);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_configure_global_addresses(
        platform->driver, &address_config);
    if (result != NPU_DRV_OK) {
        return result;
    }
    addresses_configured = 1;
    if (platform->wait_mode == NPU_GENERATED_WAIT_INTERRUPT) {
        result = npu_drv_irq_ack(platform->driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
        result = npu_drv_irq_enable(platform->driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
        irq_enabled = 1;
    }
    result = npu_drv_start(platform->driver);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    core_started = 1;
    if (platform->program_mode == NPU_GENERATED_PROGRAM_SEQUENCER) {
        result = npu_drv_program_launch(
            platform->driver,
            arena_physical + 3072u,
            4u);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
        result = tvm_soc_int4_matmul_6b8e054a1d77_generated_wait_program(platform);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
    } else {
    result = tvm_soc_int4_matmul_6b8e054a1d77_generated_submit_range(platform, 0u, 4u);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    next_command = 4u;
    for (command_index = 0u;
         command_index < 4u;
         command_index++) {
        result = tvm_soc_int4_matmul_6b8e054a1d77_generated_wait_and_ack(
            platform, tvm_soc_int4_matmul_6b8e054a1d77_generated_command_ids[command_index]);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
        if (next_command < 4u) {
            result = tvm_soc_int4_matmul_6b8e054a1d77_generated_submit(platform, next_command, 1u);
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
    const npu_direct_panel_shape_t restore_shape_0 = {
        16u, 16u, 16u, (npu_drv_dtype_t)0u, 0u
    };
    result = npu_drv_sync_for_cpu(
        platform->driver, arena_cpu + 640u,
        1024u);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    result = npu_direct_panel_unpack_c(
        arena_cpu + 1792u,
        1024u, 64u,
        arena_cpu + 640u,
        1024u, (npu_drv_dtype_t)2u,
        &restore_shape_0);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    result = tvm_soc_int4_matmul_6b8e054a1d77_generated_copy_memory(
        platform, outputs[0u],
        arena_cpu + 1792u, 1024u);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }

cleanup:
    if (core_started != 0) {
        int cleanup_result = npu_drv_stop(platform->driver);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
    }
    if (irq_enabled != 0) {
        int cleanup_result = npu_drv_irq_enable(platform->driver, 0u);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
    }
    if (result != NPU_DRV_OK) {
        (void)npu_drv_soft_reset(platform->driver);
        (void)npu_drv_fault_clear(platform->driver);
    }
    if (addresses_configured != 0) {
        int cleanup_result = tvm_soc_int4_matmul_6b8e054a1d77_generated_clear_addresses(platform->driver);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
    }
    return result;
}
