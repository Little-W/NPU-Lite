/* Execute one Q25M4S1 package through the complete RV64/NPU SoC. */
#include "npu_driver.h"
#include "npu_soc_platform.h"
#include "uart.h"

#include <stddef.h>
#include <stdint.h>

#define PACKAGE_BASE UINT64_C(0x0000001000000000)
#define PACKAGE_MAGIC UINT64_C(0x003153344d353251)
#define PACKAGE_VERSION UINT32_C(1)
#define PACKAGE_HEADER_BYTES UINT32_C(256)
#define PACKAGE_FLAG_GOLDEN UINT32_C(4)
#define PACKAGE_FLAG_BATCH UINT32_C(8)
#define POLL_LIMIT UINT32_C(1000000000)

static npu_soc_platform_t platform;
static npu_driver_t driver;
static int application_errno;

void *memset(void *destination, int value, size_t bytes)
{
    uint8_t *output = (uint8_t *)destination;
    for (size_t index = 0u; index < bytes; ++index) output[index] = (uint8_t)value;
    return destination;
}

int *__errno(void) { return &application_errno; }

static void text(const char *value)
{
    while (*value != '\0') {
        (void)uart_write((UART_TypeDef *)(uintptr_t)UART0_BASE, (uint8_t)*value++);
    }
}

static void number(uint64_t value)
{
    char digits[20];
    uint32_t count = 0u;
    do { digits[count++] = (char)('0' + value % 10u); value /= 10u; }
    while (value != 0u);
    while (count != 0u)
        (void)uart_write((UART_TypeDef *)(uintptr_t)UART0_BASE,
                         (uint8_t)digits[--count]);
}

static void stop_failure(uint32_t step, uint32_t status)
{
    text("SOC_QWEN25_MQR4_FAIL step="); number(step);
    text(" status="); number(status); text("\n");
    for (;;) __asm__ volatile ("wfi");
}

void npu_smoke_trap(uint64_t cause, uint64_t pc)
{
    if (npu_soc_npu_irq_dispatch(&platform, cause) == NPU_DRV_OK) return;
    (void)pc;
    stop_failure(90u, (uint32_t)cause);
}

static uint32_t read32(const volatile uint8_t *base, uint64_t offset)
{
    return (uint32_t)base[offset] | ((uint32_t)base[offset + 1u] << 8u) |
        ((uint32_t)base[offset + 2u] << 16u) |
        ((uint32_t)base[offset + 3u] << 24u);
}

static uint64_t read64(const volatile uint8_t *base, uint64_t offset)
{
    uint64_t result = 0u;
    for (uint32_t byte = 0u; byte < 8u; ++byte)
        result |= (uint64_t)base[offset + byte] << (byte * 8u);
    return result;
}

static uint64_t align64(uint64_t value) { return (value + 63u) & ~UINT64_C(63); }

static uint64_t cycle_counter(void)
{
    uint64_t value;
    __asm__ volatile ("rdcycle %0" : "=r"(value));
    return value;
}

int main(void)
{
    const volatile uint8_t *package = (const volatile uint8_t *)(uintptr_t)PACKAGE_BASE;
    npu_drv_global_address_config_t addresses = {{0u}, {0u}, 0u, 0u};
    npu_drv_program_status_t program_status;
    uint64_t total_bytes, source_offset, source_bytes, weight_offset, weight_bytes;
    uint64_t work_offset, work_bytes, output_offset, output_bytes;
    uint64_t command_offset, command_bytes, golden_offset, scale_offset;
    uint32_t command_count, n, groups, tiles, ticket, rows;
    uint32_t batch;
    uint64_t started, elapsed;
    int result;

    (void)uart_init((UART_TypeDef *)(uintptr_t)UART0_BASE, 12500000u);
    (void)memset(&program_status, 0, sizeof(program_status));
    text("SOC_QWEN25_MQR4_START\n");
    if (read64(package, 0u) != PACKAGE_MAGIC ||
        read32(package, 8u) != PACKAGE_VERSION ||
        read32(package, 12u) != PACKAGE_HEADER_BYTES ||
        (read32(package, 16u) & PACKAGE_FLAG_GOLDEN) == 0u ||
        read64(package, 52u) != PACKAGE_BASE) stop_failure(1u, NPU_DRV_EINVAL);
    n = read32(package, 28u); groups = read32(package, 32u);
    tiles = read32(package, 36u); command_count = read32(package, 40u);
    batch = read32(package, 16u) & PACKAGE_FLAG_BATCH;
    rows = batch != 0u ? read32(package, 48u) : 1u;
    total_bytes = read64(package, 60u);
    source_offset = read64(package, 84u); source_bytes = read64(package, 92u);
    weight_offset = read64(package, 100u); weight_bytes = read64(package, 108u);
    work_offset = read64(package, 116u); work_bytes = read64(package, 124u);
    output_offset = read64(package, 132u); output_bytes = read64(package, 140u);
    command_offset = read64(package, 148u); command_bytes = read64(package, 156u);
    golden_offset = align64(command_offset + command_bytes);
    scale_offset = align64(
        align64(tiles * 64u +
                (uint64_t)groups * ((n + 1u) / 2u) *
                    (2u * NPU_DRV_MQR4_COMPACT_PROFILE_ENTRY_BYTES)) +
        NPU_DRV_MQR4_STATE_BYTES +
        (uint64_t)n * NPU_DRV_MQR4_COMPACT_WIDE_BYTES);
    scale_offset = align64(scale_offset + n);
    /* 批量扩展显式保存逐行 scale 地址；旧单行包仍使用原布局。 */
    if (batch != 0u) scale_offset = read64(package, 200u);
    if (n == 0u || rows == 0u || rows > 4u || command_count == 0u ||
        total_bytes < PACKAGE_HEADER_BYTES ||
        (batch != 0u && total_bytes > UINT64_C(0x1000000)) ||
        source_bytes != (uint64_t)read32(package, 24u) * 4u * rows ||
        output_bytes < (uint64_t)n * 2u * rows ||
        (batch == 0u && output_bytes != (uint64_t)n * 2u) ||
        command_bytes != (uint64_t)command_count * 16u ||
        golden_offset > total_bytes ||
        output_bytes + 4u * rows > total_bytes - golden_offset ||
        output_offset > total_bytes || output_bytes > total_bytes - output_offset ||
        command_offset > total_bytes || command_bytes > total_bytes - command_offset ||
        (batch != 0u && (scale_offset < work_offset ||
            scale_offset > output_offset || 4u * rows > output_offset - scale_offset)) ||
        (batch == 0u && scale_offset + 4u > work_bytes))
        stop_failure(2u, NPU_DRV_EINVAL);

    addresses.gaddr_bases[1] = PACKAGE_BASE + source_offset;
    addresses.gaddr_bases[2] = PACKAGE_BASE + weight_offset;
    addresses.gaddr_bases[3] = PACKAGE_BASE + work_offset;
    addresses.gaddr_bases[4] = PACKAGE_BASE + output_offset;
    addresses.gaddr_bases[5] = PACKAGE_BASE + work_offset;
    addresses.region_bytes[1] = source_bytes;
    addresses.region_bytes[2] = weight_bytes;
    addresses.region_bytes[3] = work_bytes;
    addresses.region_bytes[4] = output_bytes;
    addresses.region_bytes[5] = work_bytes;
    if (batch != 0u) {
        /* 测试编译器把所有 DMA AREF 转为同一包基址的偏移，CPU 无需搬运张量。 */
        for (uint32_t selector = 1u; selector <= 5u; ++selector) {
            addresses.gaddr_bases[selector] = PACKAGE_BASE;
            addresses.region_bytes[selector] = total_bytes;
        }
    }
    addresses.m_axi_addr_base = PACKAGE_BASE;
    addresses.m_axi_addr_limit = PACKAGE_BASE + total_bytes - 8u;
    npu_soc_platform_init(&platform, &driver, POLL_LIMIT);
    result = npu_soc_npu_irq_enable(&platform, &driver);
    if (result != NPU_DRV_OK) stop_failure(3u, (uint32_t)result);
    result = npu_drv_soft_reset_wait(&driver, POLL_LIMIT);
    if (result == NPU_DRV_OK) result = npu_drv_configure_global_addresses(&driver, &addresses);
    if (result == NPU_DRV_OK) result = npu_drv_start(&driver);
    if (result != NPU_DRV_OK) stop_failure(4u, (uint32_t)result);
    result = npu_soc_npu_irq_arm(&platform, &ticket);
    if (result != NPU_DRV_OK) stop_failure(5u, (uint32_t)result);
    started = cycle_counter();
    result = npu_drv_program_launch(&driver, PACKAGE_BASE + command_offset, command_count);
    if (result == NPU_DRV_OK)
        result = npu_soc_npu_irq_wait_program(&platform, ticket, &program_status);
    elapsed = cycle_counter() - started;
    if (result != NPU_DRV_OK || program_status.error != 0u ||
        program_status.submitted_count != command_count ||
        program_status.completed_count != command_count) {
        text("SOC_QWEN25_MQR4_PROGRAM status="); number(program_status.error_status);
        text(" submitted="); number(program_status.submitted_count);
        text(" completed="); number(program_status.completed_count); text("\n");
        stop_failure(6u, (uint32_t)result);
    }
    for (uint64_t byte = 0u; byte < output_bytes; ++byte) {
        if (package[output_offset + byte] != package[golden_offset + byte]) {
            text("SOC_QWEN25_MQR4_OUTPUT_MISMATCH byte="); number(byte);
            text(" actual="); number(package[output_offset + byte]);
            text(" expected="); number(package[golden_offset + byte]);
            text("\n");
            stop_failure(7u, (uint32_t)byte);
        }
    }
    for (uint32_t byte = 0u; byte < 4u * rows; ++byte) {
        if (package[(batch != 0u ? scale_offset : work_offset + scale_offset) + byte] !=
            package[golden_offset + output_bytes + byte])
            stop_failure(8u, byte);
    }
    (void)npu_soc_npu_irq_disable(&platform);
    text("SOC_QWEN25_MQR4_PASS commands="); number(command_count);
    text(" rows="); number(rows);
    text(" outputs="); number(n * rows); text(" cycles="); number(elapsed); text("\n");
    return 0;
}
