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
        if ((address & ~NPU_DRV_L1_ADDR_MASK) != 0u) {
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
