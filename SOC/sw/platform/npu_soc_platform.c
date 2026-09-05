#include "npu_soc_platform.h"

#include "npu_soc.h"

#include <stddef.h>
#include <stdint.h>

enum {
    NPU_SOC_CTL_ARG0 = 0x020020u,
    NPU_SOC_CTL_ARG1 = 0x020028u,
    NPU_SOC_CTL_START = 0x020030u,
    NPU_SOC_CTL_STATUS = 0x020038u,
    NPU_SOC_CTL_RESULT = 0x020040u,
    NPU_SOC_CMD_ALIAS_WORD0 = 0x020080u,
    NPU_SOC_CMD_ALIAS_WORD1 = 0x020088u,
    NPU_SOC_CMD_ALIAS_SUBMIT = 0x020090u
};

static inline void npu_soc_fence(void)
{
    __asm__ volatile ("fence rw, rw" ::: "memory");
}

static volatile uint64_t *npu_soc_reg(npu_soc_platform_t *platform,
                                      uint32_t offset)
{
    return (volatile uint64_t *)(platform->npu_base + (uintptr_t)offset);
}

static int npu_soc_mmio_read64(void *context,
                               uint32_t offset,
                               uint64_t *value)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;

    if (platform == (npu_soc_platform_t *)0 || value == (uint64_t *)0 ||
        (offset & 7u) != 0u || offset >= NPU_SOC_APERTURE_BYTES) {
        return -1;
    }
    *value = *npu_soc_reg(platform, offset);
    return 0;
}

static int npu_soc_mmio_write64(void *context,
                                uint32_t offset,
                                uint64_t value,
                                uint8_t strobe)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;
    unsigned int lane;

    if (platform == (npu_soc_platform_t *)0 ||
        (offset & 7u) != 0u || offset >= NPU_SOC_APERTURE_BYTES ||
        strobe == 0u) {
        return -1;
    }
    if (strobe == UINT8_C(0xff)) {
        *npu_soc_reg(platform, offset) = value;
        return 0;
    }
    for (lane = 0u; lane < 8u; lane++) {
        if ((strobe & (UINT8_C(1) << lane)) != 0u) {
            volatile uint8_t *address =
                (volatile uint8_t *)(platform->npu_base + offset + lane);
            *address = (uint8_t)(value >> (lane * 8u));
        }
    }
    return 0;
}

static int npu_soc_submit_fixed_burst(void *context,
                                      uint32_t fifo_offset,
                                      const uint64_t *beats,
                                      size_t beat_count)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;
    size_t command;

    if (platform == (npu_soc_platform_t *)0 ||
        beats == (const uint64_t *)0 ||
        fifo_offset != NPU_DRV_CMD_FIFO_DATA ||
        beat_count < NPU_DRV_CMD_FIFO_MIN_BURST_BEATS ||
        beat_count > NPU_DRV_CMD_FIFO_MAX_BURST_BEATS ||
        (beat_count & 1u) != 0u) {
        return -1;
    }
    for (command = 0u; command < beat_count / 2u; command++) {
        *npu_soc_reg(platform, NPU_SOC_CMD_ALIAS_WORD0) =
            beats[command * 2u];
        *npu_soc_reg(platform, NPU_SOC_CMD_ALIAS_WORD1) =
            beats[command * 2u + 1u];
        npu_soc_fence();
        *npu_soc_reg(platform, NPU_SOC_CMD_ALIAS_SUBMIT) = UINT64_C(1);
    }
    return 0;
}

static int npu_soc_submit_response(void *context, uint64_t *value)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;

    if (platform == (npu_soc_platform_t *)0 || value == (uint64_t *)0) {
        return -1;
    }
    /* CMD_RSP holds the AXI read until a command response is available. */
    *value = *npu_soc_reg(platform, NPU_DRV_CMD_RSP_FIFO);
    return 0;
}

static int npu_soc_control_request(void *context,
                                   uint8_t operation,
                                   uint64_t rs1,
                                   uint64_t rs2,
                                   uint64_t *rd)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;
    uint32_t poll;

    if (platform == (npu_soc_platform_t *)0 || rd == (uint64_t *)0 ||
        operation < NPU_DRV_CTL_WAIT || operation > NPU_DRV_CTL_FENCE) {
        return -1;
    }
    *npu_soc_reg(platform, NPU_SOC_CTL_ARG0) = rs1;
    *npu_soc_reg(platform, NPU_SOC_CTL_ARG1) = rs2;
    npu_soc_fence();
    *npu_soc_reg(platform, NPU_SOC_CTL_START) = operation;
    for (poll = 0u; poll < platform->poll_limit; poll++) {
        uint64_t status = *npu_soc_reg(platform, NPU_SOC_CTL_STATUS);
        if ((status & UINT64_C(2)) != 0u) {
            if (((status >> 8u) & UINT64_C(0xff)) != 0u) {
                return -1;
            }
            *rd = *npu_soc_reg(platform, NPU_SOC_CTL_RESULT);
            return 0;
        }
    }
    return -1;
}

static void npu_soc_barrier(void *context)
{
    (void)context;
    npu_soc_fence();
}

static void npu_soc_cache_clean(void *context,
                                const void *address,
                                size_t bytes)
{
    (void)context;
    (void)address;
    (void)bytes;
    npu_soc_fence();
}

static void npu_soc_cache_invalidate(void *context,
                                     void *address,
                                     size_t bytes)
{
    (void)context;
    (void)address;
    (void)bytes;
    npu_soc_fence();
}

static void npu_soc_relax(void *context)
{
    (void)context;
    __asm__ volatile ("nop");
}

void npu_soc_platform_init(npu_soc_platform_t *platform,
                           npu_driver_t *driver,
                           uint32_t poll_limit)
{
    npu_drv_platform_ops_t operations = {0};

    platform->npu_base = (uintptr_t)NPU_SOC_BASE_ADDR;
    platform->poll_limit = poll_limit;
    operations.context = platform;
    operations.mmio_read64 = npu_soc_mmio_read64;
    operations.mmio_write64 = npu_soc_mmio_write64;
    operations.submit_fixed_burst = npu_soc_submit_fixed_burst;
    operations.submit_response = npu_soc_submit_response;
    operations.control_request = npu_soc_control_request;
    operations.write_barrier = npu_soc_barrier;
    operations.read_barrier = npu_soc_barrier;
    operations.cache_clean = npu_soc_cache_clean;
    operations.cache_invalidate = npu_soc_cache_invalidate;
    operations.relax = npu_soc_relax;
    (void)npu_drv_init(driver, &operations);
}
