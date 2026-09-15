#include "cmodel_driver_backend.h"

#include <stdint.h>
#include <string.h>

#define BACKEND_HANDSHAKE_LIMIT 100000u

static int backend_apply_global_addresses(
    npu_example_cmodel_backend_t *backend)
{
    return npu_model_set_global_address_config(
               &backend->model,
               backend->gaddr_bases,
               backend->m_axi_addr_base,
               backend->m_axi_addr_limit) == NPU_STATUS_SUCCESS
               ? 0
               : -1;
}

static int backend_mmio_read64(
    void *context,
    uint32_t offset,
    uint64_t *value)
{
    npu_example_cmodel_backend_t *backend =
        (npu_example_cmodel_backend_t *)context;

    if (backend == (npu_example_cmodel_backend_t *)0 ||
        value == (uint64_t *)0) {
        return -1;
    }
    switch (offset) {
    case NPU_DRV_REG_CORE_STATUS:
        *value = NPU_DRV_CORE_STATUS_IDLE;
        return 0;
    case NPU_DRV_REG_INPUT_BASE:
        *value = backend->gaddr_bases[1];
        return 0;
    case NPU_DRV_REG_WEIGHT_BASE:
        *value = backend->gaddr_bases[2];
        return 0;
    case NPU_DRV_REG_WORK_BASE:
        *value = backend->gaddr_bases[3];
        return 0;
    case NPU_DRV_REG_OUTPUT_BASE:
        *value = backend->gaddr_bases[4];
        return 0;
    case NPU_DRV_REG_KV_BASE:
        *value = backend->gaddr_bases[5];
        return 0;
    case NPU_DRV_REG_M_AXI_ADDR_BASE:
        *value = backend->m_axi_addr_base;
        return 0;
    case NPU_DRV_REG_M_AXI_ADDR_LIMIT:
        *value = backend->m_axi_addr_limit;
        return 0;
    case NPU_DRV_REG_IRQ_STATUS:
        *value = backend->irq_status;
        return 0;
    case NPU_DRV_REG_IRQ_MASK:
        *value = backend->irq_mask;
        return 0;
    default:
        return -1;
    }
}

static int backend_mmio_write64(
    void *context,
    uint32_t offset,
    uint64_t value,
    uint8_t strobe)
{
    npu_example_cmodel_backend_t *backend =
        (npu_example_cmodel_backend_t *)context;
    uint64_t previous;
    uint32_t selector = 0u;

    if (backend == (npu_example_cmodel_backend_t *)0 ||
        strobe != NPU_DRV_FULL_WSTRB) {
        return -1;
    }
    if (offset == NPU_DRV_REG_CORE_CONTROL) {
        if (value == NPU_DRV_CORE_SOFT_RESET) {
            npu_model_reset(&backend->model);
            return backend_apply_global_addresses(backend);
        }
        return value == NPU_DRV_CORE_START || value == NPU_DRV_CORE_STOP
                   ? 0
                   : -1;
    }
    if (offset == NPU_DRV_REG_FAULT_CLEAR) {
        return value == 1u ? 0 : -1;
    }
    if (offset == NPU_DRV_REG_IRQ_STATUS) {
        if ((value & ~NPU_DRV_IRQ_ALL) != 0u) {
            return -1;
        }
        backend->irq_status &= ~value;
        return 0;
    }
    if (offset == NPU_DRV_REG_IRQ_MASK) {
        if ((value & ~NPU_DRV_IRQ_ALL) != 0u) {
            return -1;
        }
        backend->irq_mask = value;
        return 0;
    }
    if ((value & 7u) != 0u ||
        (value & ~NPU_DRV_PHYS_ADDR_MASK) != 0u) {
        return -1;
    }
    switch (offset) {
    case NPU_DRV_REG_INPUT_BASE:
        selector = 1u;
        break;
    case NPU_DRV_REG_WEIGHT_BASE:
        selector = 2u;
        break;
    case NPU_DRV_REG_WORK_BASE:
        selector = 3u;
        break;
    case NPU_DRV_REG_OUTPUT_BASE:
        selector = 4u;
        break;
    case NPU_DRV_REG_KV_BASE:
        selector = 5u;
        break;
    case NPU_DRV_REG_M_AXI_ADDR_BASE:
        if (value > backend->m_axi_addr_limit) {
            return -1;
        }
        previous = backend->m_axi_addr_base;
        backend->m_axi_addr_base = value;
        if (backend_apply_global_addresses(backend) != 0) {
            backend->m_axi_addr_base = previous;
            return -1;
        }
        return 0;
    case NPU_DRV_REG_M_AXI_ADDR_LIMIT:
        if (value < backend->m_axi_addr_base) {
            return -1;
        }
        previous = backend->m_axi_addr_limit;
        backend->m_axi_addr_limit = value;
        if (backend_apply_global_addresses(backend) != 0) {
            backend->m_axi_addr_limit = previous;
            return -1;
        }
        return 0;
    default:
        return -1;
    }
    previous = backend->gaddr_bases[selector];
    backend->gaddr_bases[selector] = value;
    if (backend_apply_global_addresses(backend) != 0) {
        backend->gaddr_bases[selector] = previous;
        return -1;
    }
    return 0;
}

static void backend_idle_inputs(npu_host_inputs_t *inputs)
{
    (void)memset(inputs, 0, sizeof(*inputs));
    inputs->core_reset_n = 1u;
    inputs->noc_reset_n = 1u;
}

static int backend_queue_response(
    npu_example_cmodel_backend_t *backend,
    uint64_t response)
{
    size_t tail;

    if (backend->pending_response_count >=
        NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {
        return -1;
    }
    tail = (backend->pending_response_head +
            backend->pending_response_count) %
           NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS;
    backend->pending_response[tail] = response;
    backend->pending_response_count++;
    return 0;
}

static int backend_submit_fixed_burst(void *context,
                                      uint32_t fifo_offset,
                                      const uint64_t *beats,
                                      size_t beat_count)
{
    npu_example_cmodel_backend_t *backend =
        (npu_example_cmodel_backend_t *)context;
    npu_host_inputs_t inputs;
    npu_host_outputs_t outputs;
    size_t index;
    uint32_t cycle;

    if (backend == (npu_example_cmodel_backend_t *)0 ||
        beats == (const uint64_t *)0 ||
        fifo_offset != NPU_DRV_CMD_FIFO_DATA ||
        beat_count < NPU_DRV_CMD_FIFO_MIN_BURST_BEATS ||
        beat_count > NPU_DRV_CMD_FIFO_MAX_BURST_BEATS ||
        (beat_count & 1u) != 0u ||
        backend->pending_response_count >
            NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS ||
        beat_count / NPU_DRV_CMD128_BEATS >
            NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS -
                backend->pending_response_count) {
        return -1;
    }
    for (index = 0u; index < beat_count; index++) {
        for (cycle = 0u; cycle < BACKEND_HANDSHAKE_LIMIT; cycle++) {
            backend_idle_inputs(&inputs);
            inputs.cmd_rsp_ready = 1u;
            inputs.cmd_valid = 1u;
            inputs.cmd_data = beats[index];
            inputs.cmd_first =
                (uint8_t)((index & 1u) == 0u);
            inputs.cmd_last =
                (uint8_t)((index & 1u) != 0u);
            npu_model_cycle_io(&backend->model, &inputs, &outputs);
            if (outputs.cmd_rsp_valid != 0u &&
                backend_queue_response(
                    backend, outputs.cmd_rsp_data) != 0) {
                return -1;
            }
            if (outputs.cmd_ready != 0u) {
                backend->submitted_beats++;
                break;
            }
        }
        if (cycle == BACKEND_HANDSHAKE_LIMIT) {
            return -1;
        }
    }
    backend->submitted_bursts++;
    return 0;
}

static int backend_submit_response(void *context, uint64_t *value)
{
    npu_example_cmodel_backend_t *backend =
        (npu_example_cmodel_backend_t *)context;
    npu_host_inputs_t inputs;
    npu_host_outputs_t outputs;
    uint32_t cycle;

    if (backend == (npu_example_cmodel_backend_t *)0 ||
        value == (uint64_t *)0) {
        return -1;
    }
    if (backend->pending_response_count != 0u) {
        *value =
            backend->pending_response[backend->pending_response_head];
        backend->pending_response_head =
            (backend->pending_response_head + 1u) %
            NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS;
        backend->pending_response_count--;
        backend->responses++;
        return 0;
    }
    for (cycle = 0u; cycle < BACKEND_HANDSHAKE_LIMIT; cycle++) {
        backend_idle_inputs(&inputs);
        inputs.cmd_rsp_ready = 1u;
        npu_model_cycle_io(&backend->model, &inputs, &outputs);
        if (outputs.cmd_rsp_valid != 0u) {
            *value = outputs.cmd_rsp_data;
            backend->responses++;
            return 0;
        }
    }
    return -1;
}

static npu_task_state_t backend_task_state(
    const npu_example_cmodel_backend_t *backend,
    uint16_t command_id)
{
    uint32_t slot;

    for (slot = 0u; slot < backend->model.config.task_entries; slot++) {
        const npu_task_slot_t *task = &backend->model.tasks[slot];
        if (task->state != NPU_TASK_FREE &&
            task->request.cmd.command_id == command_id) {
            return task->state;
        }
    }
    return NPU_TASK_FREE;
}

static int backend_has_active_tasks(
    const npu_example_cmodel_backend_t *backend,
    uint8_t engine_mask)
{
    uint32_t slot;

    for (slot = 0u; slot < backend->model.config.task_entries; slot++) {
        const npu_task_slot_t *task = &backend->model.tasks[slot];
        npu_task_state_t state = task->state;
        uint8_t engine = (uint8_t)task->request.cmd.engine;
        uint8_t engine_bit =
            engine >= (uint8_t)NPU_ENGINE_DMA &&
                    engine <= (uint8_t)NPU_ENGINE_COMPLEX
                ? (uint8_t)(1u << (engine - 1u))
                : 0u;
        if ((state == NPU_TASK_WAITING || state == NPU_TASK_RUNNING) &&
            (engine_mask & engine_bit) != 0u) {
            return 1;
        }
    }
    return 0;
}

static int backend_query(npu_example_cmodel_backend_t *backend,
                         uint16_t command_id,
                         uint8_t selector,
                         uint64_t *value)
{
    npu_task_result_t result;
    npu_task_state_t state;
    npu_status_t status;

    state = backend_task_state(backend, command_id);
    status = npu_model_query(&backend->model, command_id, 0, &result);
    if (selector == NPU_DRV_QUERY_ACK) {
        if (state == NPU_TASK_FREE) {
            return -1;
        }
        status = npu_model_query(&backend->model, command_id, 1, &result);
        *value = (uint64_t)(uint8_t)status;
        return status == NPU_STATUS_SUCCESS ? 0 : -1;
    }
    if (state == NPU_TASK_FREE || status == NPU_STATUS_NOT_FOUND) {
        return -1;
    }
    if (selector == NPU_DRV_QUERY_STATUS) {
        *value = (uint64_t)(uint8_t)state |
                 ((uint64_t)(uint8_t)result.status << 4u) |
                 ((uint64_t)command_id << 12u);
    } else if (selector == NPU_DRV_QUERY_TAG_EVENT) {
        *value = (uint64_t)result.user_tag;
    } else if (selector == NPU_DRV_QUERY_FAULT_ADDR) {
        *value = result.fault_addr;
    } else if (selector == NPU_DRV_QUERY_PROGRESS) {
        *value = result.progress;
    } else if (selector == NPU_DRV_QUERY_ERROR_INFO) {
        *value = result.error_info;
    } else if (selector == NPU_DRV_QUERY_DONE_FLAGS) {
        *value = result.done_flags;
    } else {
        return -1;
    }
    return 0;
}

static int backend_wait_event(npu_example_cmodel_backend_t *backend,
                              uint16_t packed,
                              uint32_t max_cycles,
                              uint64_t *value)
{
    uint8_t event_id = (uint8_t)(packed & 0xffu);
    uint64_t elapsed = 0u;

    if (event_id >= NPU_EVENT_NUM ||
        (packed & UINT16_C(0xff00)) != 0u) {
        return -1;
    }
    for (;;) {
        const npu_event_entry_t *event = &backend->model.events[event_id];
        if (event->state == NPU_EVENT_SUCCESS ||
            event->state == NPU_EVENT_FAILED) {
            *value = (uint64_t)(uint8_t)event->state |
                     ((uint64_t)event->producer_task_id << 8u);
            return 0;
        }
        if (elapsed >= max_cycles) {
            return -1;
        }
        {
            uint64_t advanced = npu_model_step_to_event(
                &backend->model, (uint64_t)max_cycles - elapsed);
            if (advanced == 0u) {
                return -1;
            }
            elapsed += advanced;
        }
    }
}

static int backend_control_request(void *context,
                                   uint8_t operation,
                                   uint64_t rs1,
                                   uint64_t rs2,
                                   uint64_t *rd)
{
    npu_example_cmodel_backend_t *backend =
        (npu_example_cmodel_backend_t *)context;
    uint64_t elapsed;

    if (backend == (npu_example_cmodel_backend_t *)0 ||
        rd == (uint64_t *)0) {
        return -1;
    }
    if (operation == NPU_DRV_CTL_QUERY) {
        return backend_query(backend, (uint16_t)rs1, (uint8_t)rs2, rd);
    }
    if (operation == NPU_DRV_CTL_WAIT) {
        return backend_wait_event(
            backend, (uint16_t)rs1, (uint32_t)rs2, rd);
    }
    if (operation == NPU_DRV_CTL_FENCE) {
        if ((rs1 & ~(uint64_t)NPU_DRV_FENCE_ALL_ENGINES) != 0u) {
            return -1;
        }
        elapsed = 0u;
        for (;;) {
            if (!backend_has_active_tasks(backend, (uint8_t)rs1)) {
                *rd = 0u;
                return 0;
            }
            if (elapsed >= (uint32_t)rs2) {
                break;
            }
            {
                uint64_t advanced = npu_model_step_to_event(
                    &backend->model, (uint64_t)(uint32_t)rs2 - elapsed);
                if (advanced == 0u) {
                    break;
                }
                elapsed += advanced;
            }
        }
    }
    return -1;
}

static void backend_cache_clean(void *context,
                                const void *address,
                                size_t bytes)
{
    npu_example_cmodel_backend_t *backend =
        (npu_example_cmodel_backend_t *)context;
    if (address != (const void *)0 && bytes != 0u) {
        backend->cache_clean_calls++;
    }
}

static void backend_cache_invalidate(void *context,
                                     void *address,
                                     size_t bytes)
{
    npu_example_cmodel_backend_t *backend =
        (npu_example_cmodel_backend_t *)context;
    if (address != (void *)0 && bytes != 0u) {
        backend->cache_invalidate_calls++;
    }
}

static void backend_relax(void *context)
{
    npu_example_cmodel_backend_t *backend =
        (npu_example_cmodel_backend_t *)context;
    (void)npu_model_step_to_event(&backend->model, UINT32_MAX);
}

int npu_example_cmodel_backend_init(
    npu_example_cmodel_backend_t *backend,
    uint8_t *l1,
    size_t l1_bytes,
    uint8_t *system_memory,
    size_t system_memory_bytes)
{
    npu_config_t config;

    if (backend == (npu_example_cmodel_backend_t *)0) {
        return -1;
    }
    (void)memset(backend, 0, sizeof(*backend));
    npu_config_reference(&config);
    if (l1_bytes == 0u || l1_bytes > UINT32_MAX) {
        return -1;
    }
    config.l1_bytes = (uint32_t)l1_bytes;
    if (npu_model_init(
            &backend->model, &config,
            l1, l1_bytes,
            system_memory, system_memory_bytes) != NPU_STATUS_SUCCESS ||
        system_memory_bytes < 8u) {
        return -1;
    }
    backend->m_axi_addr_base = 0u;
    backend->m_axi_addr_limit =
        ((uint64_t)system_memory_bytes - 8u) & ~UINT64_C(7);
    backend->irq_mask = NPU_DRV_IRQ_ALL;
    return backend_apply_global_addresses(backend);
}

npu_drv_platform_ops_t
npu_example_cmodel_backend_operations(
    npu_example_cmodel_backend_t *backend)
{
    npu_drv_platform_ops_t operations;

    (void)memset(&operations, 0, sizeof(operations));
    operations.context = backend;
    operations.mmio_read64 = backend_mmio_read64;
    operations.mmio_write64 = backend_mmio_write64;
    operations.submit_fixed_burst = backend_submit_fixed_burst;
    operations.submit_response = backend_submit_response;
    operations.control_request = backend_control_request;
    operations.cache_clean = backend_cache_clean;
    operations.cache_invalidate = backend_cache_invalidate;
    operations.relax = backend_relax;
    return operations;
}

int npu_example_cmodel_configure_global_addresses(
    npu_driver_t *driver,
    const uint64_t gaddr_bases[NPU_DRV_GADDR_BASE_COUNT],
    const uint32_t region_bytes[NPU_DRV_GADDR_BASE_COUNT],
    uint64_t m_axi_addr_base,
    uint64_t m_axi_addr_limit)
{
    npu_drv_global_address_config_t config;
    uint32_t selector;

    if (gaddr_bases == (const uint64_t *)0 ||
        region_bytes == (const uint32_t *)0) {
        return -1;
    }
    (void)memset(&config, 0, sizeof(config));
    for (selector = 0u;
         selector < NPU_DRV_GADDR_BASE_COUNT;
         selector++) {
        config.gaddr_bases[selector] = gaddr_bases[selector];
        config.region_bytes[selector] = region_bytes[selector];
    }
    config.m_axi_addr_base = m_axi_addr_base;
    config.m_axi_addr_limit = m_axi_addr_limit;
    return npu_drv_configure_global_addresses(driver, &config) ==
                   NPU_DRV_OK
               ? 0
               : -1;
}
