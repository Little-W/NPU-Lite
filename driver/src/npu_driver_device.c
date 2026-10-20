#include "npu_driver_internal.h"

#include <string.h>

int npu_drv_init(npu_driver_t *driver,
                 const npu_drv_platform_ops_t *operations)
{
    if (driver == (npu_driver_t *)0 ||
        operations == (const npu_drv_platform_ops_t *)0) {
        return NPU_DRV_EINVAL;
    }
    memset(driver, 0, sizeof(*driver));
    driver->ops = *operations;
    return NPU_DRV_OK;
}

int npu_drv_reg_read(npu_driver_t *driver,
                     uint32_t offset,
                     uint64_t *value)
{
    if (driver == (npu_driver_t *)0 ||
        value == (uint64_t *)0 ||
        (offset & 7u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    if (driver->ops.mmio_read64 == (void *)0) {
        return NPU_DRV_ENOTSUP;
    }
    return npu_drv_internal_platform_result(
        driver->ops.mmio_read64(
            driver->ops.context, offset, value));
}

int npu_drv_reg_write(npu_driver_t *driver,
                      uint32_t offset,
                      uint64_t value)
{
    int result;

    if (driver == (npu_driver_t *)0 || (offset & 7u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    if (driver->ops.mmio_write64 == (void *)0) {
        return NPU_DRV_ENOTSUP;
    }
    result = driver->ops.mmio_write64(
        driver->ops.context, offset, value, NPU_DRV_FULL_WSTRB);
    return npu_drv_internal_platform_result(result);
}

int npu_drv_require_isa_features(npu_driver_t *driver,
                                 uint64_t required_features,
                                 uint64_t *observed_features)
{
    uint64_t available = 0u;
    int result = npu_drv_reg_read(
        driver, NPU_DRV_REG_ISA_FEATURE, &available);

    if (result != NPU_DRV_OK) {
        return result;
    }
    if (observed_features != (uint64_t *)0) {
        *observed_features = available;
    }
    return (required_features & ~available) == 0u
               ? NPU_DRV_OK : NPU_DRV_ENOTSUP;
}

int npu_drv_l1_host_access_enable(npu_driver_t *driver, uint8_t enable)
{
    if (enable > 1u) {
        return NPU_DRV_EINVAL;
    }
    return npu_drv_reg_write(
        driver, NPU_DRV_REG_L1_HOST_ACCESS_ENABLE, (uint64_t)enable);
}

static int npu_drv_l1_host_window_offset(uint32_t l1_byte_address,
                                         uint32_t *offset)
{
    if (offset == (uint32_t *)0 ||
        (l1_byte_address & 7u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    if (l1_byte_address > NPU_DRV_L1BUF_BYTES - 8u) {
        return NPU_DRV_ERANGE;
    }
    *offset = NPU_DRV_L1BUF_HOST_WINDOW + l1_byte_address;
    return NPU_DRV_OK;
}

int npu_drv_l1_read64(npu_driver_t *driver,
                      uint32_t l1_byte_address,
                      uint64_t *value)
{
    uint32_t offset;
    int result = npu_drv_l1_host_window_offset(l1_byte_address, &offset);

    if (result != NPU_DRV_OK) {
        return result;
    }
    return npu_drv_reg_read(driver, offset, value);
}

int npu_drv_l1_write64(npu_driver_t *driver,
                       uint32_t l1_byte_address,
                       uint64_t value)
{
    uint32_t offset;
    int result = npu_drv_l1_host_window_offset(l1_byte_address, &offset);

    if (result != NPU_DRV_OK) {
        return result;
    }
    return npu_drv_reg_write(driver, offset, value);
}

int npu_drv_set_timeout(npu_driver_t *driver,
                        uint8_t timeout_class,
                        uint32_t cycles)
{
    if (timeout_class >= 16u) {
        return NPU_DRV_ERANGE;
    }
    return npu_drv_reg_write(
        driver,
        NPU_DRV_REG_TIMEOUT_BASE + (uint32_t)timeout_class * 8u,
        cycles);
}

static int npu_drv_global_address_register(uint32_t offset)
{
    return offset == NPU_DRV_REG_INPUT_BASE ||
           offset == NPU_DRV_REG_WEIGHT_BASE ||
           offset == NPU_DRV_REG_WORK_BASE ||
           offset == NPU_DRV_REG_OUTPUT_BASE ||
           offset == NPU_DRV_REG_KV_BASE ||
           offset == NPU_DRV_REG_M_AXI_ADDR_BASE ||
           offset == NPU_DRV_REG_M_AXI_ADDR_LIMIT;
}

static int npu_drv_l1_address_register(uint32_t offset)
{
    return offset == NPU_DRV_REG_PARAM_L1_BASE ||
           offset == NPU_DRV_REG_PARAM_L1_LIMIT;
}

int npu_drv_set_base(npu_driver_t *driver,
                     uint32_t register_offset,
                     uint64_t address)
{
    if ((address & 7u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    if (npu_drv_global_address_register(register_offset)) {
        if ((address & ~NPU_DRV_PHYS_ADDR_MASK) != 0u) {
            return NPU_DRV_ERANGE;
        }
    } else if (npu_drv_l1_address_register(register_offset)) {
        /* LIMIT 为排他上限，可等于物理容量；BASE 必须是有效字节地址。 */
        const uint64_t maximum = register_offset == NPU_DRV_REG_PARAM_L1_LIMIT
            ? NPU_DRV_L1BUF_BYTES : NPU_DRV_L1_ADDR_MAX;
        if (address > maximum) {
            return NPU_DRV_ERANGE;
        }
    } else {
        return NPU_DRV_EINVAL;
    }
    return npu_drv_reg_write(driver, register_offset, address);
}

int npu_drv_validate_global_address_config(
    const npu_drv_global_address_config_t *config)
{
    uint32_t selector;

    if (config == (const npu_drv_global_address_config_t *)0) {
        return NPU_DRV_EINVAL;
    }
    if (config->gaddr_bases[0] != 0u ||
        config->region_bytes[0] != 0u ||
        (config->m_axi_addr_base & 7u) != 0u ||
        (config->m_axi_addr_limit & 7u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    if ((config->m_axi_addr_base & ~NPU_DRV_PHYS_ADDR_MASK) != 0u ||
        (config->m_axi_addr_limit & ~NPU_DRV_PHYS_ADDR_MASK) != 0u ||
        config->m_axi_addr_base > config->m_axi_addr_limit) {
        return NPU_DRV_ERANGE;
    }
    for (selector = 1u;
         selector < NPU_DRV_GADDR_BASE_COUNT;
         selector++) {
        uint64_t base = config->gaddr_bases[selector];
        uint64_t bytes = config->region_bytes[selector];

        if ((base & 7u) != 0u) {
            return NPU_DRV_EINVAL;
        }
        if ((base & ~NPU_DRV_PHYS_ADDR_MASK) != 0u ||
            bytes > NPU_DRV_GADDR_REGION_OFFSET_BYTES ||
            base < config->m_axi_addr_base ||
            base > config->m_axi_addr_limit ||
            bytes > config->m_axi_addr_limit - base + UINT64_C(8)) {
            return NPU_DRV_ERANGE;
        }
    }
    return NPU_DRV_OK;
}

int npu_drv_configure_global_addresses(
    npu_driver_t *driver,
    const npu_drv_global_address_config_t *config)
{
    static const uint32_t base_registers[
        NPU_DRV_GADDR_BASE_COUNT] = {
        0u,
        NPU_DRV_REG_INPUT_BASE,
        NPU_DRV_REG_WEIGHT_BASE,
        NPU_DRV_REG_WORK_BASE,
        NPU_DRV_REG_OUTPUT_BASE,
        NPU_DRV_REG_KV_BASE
    };
    uint32_t selector;
    int result = npu_drv_validate_global_address_config(config);

    if (result != NPU_DRV_OK) {
        return result;
    }
    if (driver == (npu_driver_t *)0) {
        return NPU_DRV_EINVAL;
    }

    /*
     * Lower the current range start before reducing the range end.  This
     * ordering also permits replacing a previously programmed range.
     */
    result = npu_drv_set_base(
        driver, NPU_DRV_REG_M_AXI_ADDR_BASE, 0u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    for (selector = 1u;
         selector < NPU_DRV_GADDR_BASE_COUNT;
         selector++) {
        result = npu_drv_set_base(
            driver, base_registers[selector], 0u);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    result = npu_drv_set_base(
        driver,
        NPU_DRV_REG_M_AXI_ADDR_LIMIT,
        config->m_axi_addr_limit);
    if (result != NPU_DRV_OK) {
        return result;
    }
    for (selector = 1u;
         selector < NPU_DRV_GADDR_BASE_COUNT;
         selector++) {
        result = npu_drv_set_base(
            driver,
            base_registers[selector],
            config->gaddr_bases[selector]);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    return npu_drv_set_base(
        driver,
        NPU_DRV_REG_M_AXI_ADDR_BASE,
        config->m_axi_addr_base);
}

int npu_drv_start(npu_driver_t *driver)
{
    return npu_drv_reg_write(
        driver, NPU_DRV_REG_CORE_CONTROL, NPU_DRV_CORE_START);
}

int npu_drv_stop(npu_driver_t *driver)
{
    return npu_drv_reg_write(
        driver, NPU_DRV_REG_CORE_CONTROL, NPU_DRV_CORE_STOP);
}

int npu_drv_soft_reset(npu_driver_t *driver)
{
    return npu_drv_reg_write(
        driver, NPU_DRV_REG_CORE_CONTROL, NPU_DRV_CORE_SOFT_RESET);
}

int npu_drv_soft_reset_wait(npu_driver_t *driver,
                            uint32_t max_poll_count)
{
    uint32_t poll_count;
    int result = npu_drv_soft_reset(driver);

    if (result != NPU_DRV_OK) {
        return result;
    }
    for (poll_count = 0u; poll_count <= max_poll_count; poll_count++) {
        uint64_t status;

        result = npu_drv_reg_read(
            driver, NPU_DRV_REG_CORE_STATUS, &status);
        if (result != NPU_DRV_OK) {
            return result;
        }
        if ((status & NPU_DRV_CORE_STATUS_SOFT_RESET_BUSY) == 0u &&
            (status & NPU_DRV_CORE_STATUS_IDLE) != 0u) {
            return NPU_DRV_OK;
        }
        if (poll_count != max_poll_count &&
            driver->ops.relax != (void *)0) {
            driver->ops.relax(driver->ops.context);
        }
    }
    return NPU_DRV_ETIMEOUT;
}

int npu_drv_irq_enable(npu_driver_t *driver, uint64_t mask)
{
    if ((mask & ~NPU_DRV_IRQ_ALL) != 0u) {
        return NPU_DRV_EINVAL;
    }
    return npu_drv_reg_write(
        driver, NPU_DRV_REG_IRQ_MASK, NPU_DRV_IRQ_ALL & ~mask);
}

int npu_drv_irq_status(npu_driver_t *driver, uint64_t *status)
{
    int result;

    result = npu_drv_reg_read(driver, NPU_DRV_REG_IRQ_STATUS, status);
    if (result != NPU_DRV_OK) {
        return result;
    }
    *status &= NPU_DRV_IRQ_ALL;
    return NPU_DRV_OK;
}

int npu_drv_irq_ack(npu_driver_t *driver, uint64_t mask)
{
    if ((mask & ~NPU_DRV_IRQ_ALL) != 0u) {
        return NPU_DRV_EINVAL;
    }
    return npu_drv_reg_write(driver, NPU_DRV_REG_IRQ_STATUS, mask);
}

int npu_drv_fault_clear(npu_driver_t *driver)
{
    return npu_drv_reg_write(driver, NPU_DRV_REG_FAULT_CLEAR, 1u);
}

int npu_drv_program_launch(npu_driver_t *driver,
                           uint64_t program_physical_address,
                           uint32_t command_count)
{
    uint64_t program_bytes;
    int result;

    if (driver == (npu_driver_t *)0 || command_count == 0u ||
        (program_physical_address & UINT64_C(0xf)) != 0u) {
        return NPU_DRV_EINVAL;
    }
    program_bytes = (uint64_t)command_count * NPU_DRV_CMD128_BYTES;
    if ((program_physical_address & ~NPU_DRV_PHYS_ADDR_MASK) != 0u ||
        program_bytes - 1u >
            NPU_DRV_PHYS_ADDR_MASK - program_physical_address) {
        return NPU_DRV_ERANGE;
    }
    result = npu_drv_reg_write(
        driver, NPU_DRV_REG_PROGRAM_ADDR, program_physical_address);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_reg_write(
        driver, NPU_DRV_REG_PROGRAM_COMMAND_COUNT, command_count);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (driver->ops.write_barrier != (void *)0) {
        driver->ops.write_barrier(driver->ops.context);
    }
    return npu_drv_reg_write(
        driver, NPU_DRV_REG_PROGRAM_CONTROL, NPU_DRV_PROGRAM_START);
}

int npu_drv_program_context_set(npu_driver_t *driver,
                                uint32_t position,
                                uint32_t valid_tokens)
{
    uint64_t context;

    if (driver == (npu_driver_t *)0 || valid_tokens == 0u ||
        valid_tokens > NPU_DRV_PROGRAM_CONTEXT_MAX_TOKENS ||
        position < valid_tokens - 1u) {
        return NPU_DRV_EINVAL;
    }
    context = ((uint64_t)valid_tokens << 32u) | position;
    return npu_drv_reg_write(driver, NPU_DRV_REG_PROGRAM_CONTEXT, context);
}

int npu_drv_program_status(npu_driver_t *driver,
                           npu_drv_program_status_t *status)
{
    uint64_t submitted;
    uint64_t completed;
    int result;

    if (driver == (npu_driver_t *)0 ||
        status == (npu_drv_program_status_t *)0) {
        return NPU_DRV_EINVAL;
    }
    result = npu_drv_reg_read(
        driver, NPU_DRV_REG_PROGRAM_STATUS, &status->raw);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_reg_read(
        driver, NPU_DRV_REG_PROGRAM_SUBMITTED, &submitted);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_reg_read(
        driver, NPU_DRV_REG_PROGRAM_COMPLETED, &completed);
    if (result != NPU_DRV_OK) {
        return result;
    }
    status->busy = (uint8_t)(status->raw & 1u);
    status->done = (uint8_t)((status->raw >> 1u) & 1u);
    status->error = (uint8_t)((status->raw >> 2u) & 1u);
    status->error_status = (uint8_t)((status->raw >> 8u) & 0xffu);
    status->submitted_count = (uint32_t)submitted;
    status->completed_count = (uint32_t)completed;
    return NPU_DRV_OK;
}

int npu_drv_program_status_ack(npu_driver_t *driver, uint64_t mask)
{
    if (driver == (npu_driver_t *)0 ||
        (mask & ~NPU_DRV_PROGRAM_STATUS_CLEAR_MASK) != 0u) {
        return NPU_DRV_EINVAL;
    }
    return npu_drv_reg_write(driver, NPU_DRV_REG_PROGRAM_STATUS, mask);
}

int npu_drv_program_wait(npu_driver_t *driver,
                         uint32_t poll_limit,
                         npu_drv_program_status_t *status)
{
    uint32_t poll;

    if (driver == (npu_driver_t *)0 ||
        status == (npu_drv_program_status_t *)0 || poll_limit == 0u) {
        return NPU_DRV_EINVAL;
    }
    status->submitted_count = 0u;
    status->completed_count = 0u;
    for (poll = 0u; poll < poll_limit; poll++) {
        uint64_t raw;
        int result = npu_drv_reg_read(
            driver, NPU_DRV_REG_PROGRAM_STATUS, &raw);

        if (result != NPU_DRV_OK) {
            return result;
        }
        status->raw = raw;
        status->busy = (uint8_t)(raw & 1u);
        status->done = (uint8_t)((raw >> 1u) & 1u);
        status->error = (uint8_t)((raw >> 2u) & 1u);
        status->error_status = (uint8_t)((raw >> 8u) & 0xffu);
        if ((raw & NPU_DRV_PROGRAM_STATUS_DONE) != 0u) {
            result = npu_drv_program_status(driver, status);
            if (result != NPU_DRV_OK) {
                return result;
            }
            if (driver->ops.read_barrier != (void *)0) {
                driver->ops.read_barrier(driver->ops.context);
            }
            return status->error == 0u ? NPU_DRV_OK : NPU_DRV_EDEVICE;
        }
        if (poll + 1u < poll_limit &&
            driver->ops.relax != (void *)0) {
            driver->ops.relax(driver->ops.context);
        }
    }
    return NPU_DRV_ETIMEOUT;
}

int npu_drv_program_clear(npu_driver_t *driver)
{
    return npu_drv_reg_write(
        driver, NPU_DRV_REG_PROGRAM_CONTROL, NPU_DRV_PROGRAM_CLEAR);
}
