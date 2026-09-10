/*
 * Staged Qwen2.5 AWQ token validation on the complete RV64/NPU SoC.
 *
 * Each compiler-generated Linear segment runs through the hardware program
 * sequencer, DMA, L1BUF, Matrix array and fused requant path.  INT8 inputs
 * captured from the validated decode position replace only the operators not
 * yet present in this staged static program.  No tensor is copied by the CPU.
 */
#include "npu_driver.h"
#include "npu_soc_platform.h"
#include "uart.h"

#include <stddef.h>
#include <stdint.h>

#define QWEN25_PACKAGE_BASE UINT64_C(0x0000001000000000)
#define QWEN25_PACKAGE_MAGIC UINT64_C(0x0031475453353251)
#define QWEN25_PACKAGE_VERSION UINT32_C(1)
#define QWEN25_HEADER_BYTES UINT32_C(192)
#define QWEN25_RECORD_BYTES UINT32_C(72)
#define QWEN25_POLL_LIMIT UINT32_C(1000000000)
#define QWEN25_PROGRAM_POLL_INTERVAL UINT32_C(256)
#define QWEN25_FLAG_LM_HEAD UINT32_C(4)
#define QWEN25_FLAG_NPU_POSTPROCESS UINT32_C(8)
#define QWEN25_ARGMAX_RESULT_L1 UINT32_C(0x17fc0)

#ifndef QWEN25_STAGED_SEGMENT_LIMIT
#define QWEN25_STAGED_SEGMENT_LIMIT UINT32_C(0)
#endif

#ifndef QWEN25_USE_PROGRAM_IRQ
#define QWEN25_USE_PROGRAM_IRQ 1
#endif

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t record_bytes;
    uint32_t segment_count;
    uint32_t linear_count;
    uint32_t expected_token;
    uint32_t l1_activation;
    uint32_t l1_weight;
    uint32_t l1_output;
    uint32_t l1_param_base;
    uint32_t l1_param_limit;
    uint32_t tile_stride;
    uint64_t total_bytes;
    uint64_t table_offset;
    uint64_t commands_offset;
    uint64_t weights_offset;
    uint64_t parameters_offset;
    uint64_t activations_offset;
    uint8_t composition_sha256[32];
} qwen25_header_t;

typedef struct {
    uint64_t command_offset;
    uint32_t command_count;
    uint32_t linear_index;
    uint64_t weight_offset;
    uint32_t weight_bytes;
    uint32_t flags;
    uint64_t parameter_offset;
    uint32_t parameter_bytes;
    uint32_t activation_bytes;
    uint64_t activation_offset;
    uint32_t column_first;
    uint32_t column_stop;
    uint32_t output_l1;
    uint32_t segment_index;
} qwen25_segment_t;

_Static_assert(sizeof(qwen25_header_t) == 136u, "Qwen2.5 header ABI changed");
_Static_assert(sizeof(qwen25_segment_t) == QWEN25_RECORD_BYTES,
               "Qwen2.5 segment ABI changed");

static npu_soc_platform_t qwen25_platform;
static npu_driver_t qwen25_driver;
static int qwen25_errno;

void *memset(void *destination, int value, size_t bytes)
{
    uint8_t *output = (uint8_t *)destination;
    size_t index;
    for (index = 0u; index < bytes; ++index) {
        output[index] = (uint8_t)value;
    }
    return destination;
}

int *__errno(void)
{
    return &qwen25_errno;
}

static void puts_uart(const char *message)
{
    while (*message != '\0') {
        (void)uart_write((UART_TypeDef *)(uintptr_t)UART0_BASE,
                         (uint8_t)*message++);
    }
}

static void put_u64(uint64_t value)
{
    char digits[20];
    uint32_t count = 0u;
    do {
        digits[count++] = (char)('0' + value % 10u);
        value /= 10u;
    } while (value != 0u);
    while (count != 0u) {
        (void)uart_write((UART_TypeDef *)(uintptr_t)UART0_BASE,
                         (uint8_t)digits[--count]);
    }
}

static void fail(uint32_t step, int result)
{
    puts_uart("SOC_QWEN25_STAGED_FAIL step=");
    put_u64(step);
    puts_uart(" rc=");
    put_u64((uint32_t)result);
    puts_uart("\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

void npu_smoke_trap(uint64_t cause, uint64_t pc)
{
#if QWEN25_USE_PROGRAM_IRQ
    if (npu_soc_npu_irq_dispatch(&qwen25_platform, cause) == NPU_DRV_OK) {
        return;
    }
#endif
    (void)pc;
    puts_uart("SOC_QWEN25_STAGED_FAIL trap=");
    put_u64(cause);
    puts_uart("\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

static uint64_t cycle_counter(void);

#if !QWEN25_USE_PROGRAM_IRQ
static int wait_program_sparse(npu_drv_program_status_t *status)
{
    uint32_t poll;

    for (poll = 0u; poll < QWEN25_POLL_LIMIT; ++poll) {
        const uint64_t wait_until =
            cycle_counter() + QWEN25_PROGRAM_POLL_INTERVAL;
        int result = npu_drv_program_status(&qwen25_driver, status);
        if (result != NPU_DRV_OK) return result;
        if (status->done != 0u) {
            return status->error == 0u ? NPU_DRV_OK : NPU_DRV_EDEVICE;
        }
        while (cycle_counter() < wait_until) {
            __asm__ volatile ("nop");
        }
    }
    return NPU_DRV_ETIMEOUT;
}
#endif

static uint64_t cycle_counter(void)
{
    uint64_t value;
    __asm__ volatile ("rdcycle %0" : "=r"(value));
    return value;
}

static int run_segment(const qwen25_header_t *header,
                       const qwen25_segment_t *segment,
                       uint8_t reset_device)
{
    npu_drv_global_address_config_t addresses = {{0u}, {0u}, 0u, 0u};
    npu_drv_program_status_t status;
    uint32_t irq_ticket;
    int result;

    addresses.gaddr_bases[1] = QWEN25_PACKAGE_BASE + segment->activation_offset;
    addresses.gaddr_bases[2] = QWEN25_PACKAGE_BASE + segment->weight_offset;
    addresses.gaddr_bases[3] = QWEN25_PACKAGE_BASE + segment->parameter_offset;
    addresses.gaddr_bases[4] = QWEN25_PACKAGE_BASE;
    addresses.gaddr_bases[5] = QWEN25_PACKAGE_BASE;
    addresses.region_bytes[1] = segment->activation_bytes;
    addresses.region_bytes[2] = segment->weight_bytes;
    addresses.region_bytes[3] = segment->parameter_bytes;
    addresses.region_bytes[4] = 0u;
    addresses.region_bytes[5] = 0u;
    addresses.m_axi_addr_base = QWEN25_PACKAGE_BASE;
    addresses.m_axi_addr_limit = QWEN25_PACKAGE_BASE + header->total_bytes - 8u;

    if (reset_device != 0u) {
        result = npu_drv_soft_reset_wait(&qwen25_driver, QWEN25_POLL_LIMIT);
        if (result != NPU_DRV_OK) return result;
    }
    if (reset_device != 0u) {
        result = npu_drv_configure_global_addresses(&qwen25_driver, &addresses);
        if (result != NPU_DRV_OK) return result;
        result = npu_drv_set_base(
            &qwen25_driver, NPU_DRV_REG_PARAM_L1_BASE, header->l1_param_base);
        if (result != NPU_DRV_OK) return result;
        result = npu_drv_set_base(
            &qwen25_driver, NPU_DRV_REG_PARAM_L1_LIMIT, header->l1_param_limit);
        if (result != NPU_DRV_OK) return result;
        result = npu_drv_start(&qwen25_driver);
        if (result != NPU_DRV_OK) return result;
    } else {
        /* The package and M_AXI bounds are session invariant.  A completed
         * program has drained every task, so only the three relocatable
         * segment roots need to change before the next launch. */
        result = npu_drv_set_base(
            &qwen25_driver, NPU_DRV_REG_INPUT_BASE,
            addresses.gaddr_bases[1]);
        if (result != NPU_DRV_OK) return result;
        result = npu_drv_set_base(
            &qwen25_driver, NPU_DRV_REG_WEIGHT_BASE,
            addresses.gaddr_bases[2]);
        if (result != NPU_DRV_OK) return result;
        result = npu_drv_set_base(
            &qwen25_driver, NPU_DRV_REG_WORK_BASE,
            addresses.gaddr_bases[3]);
        if (result != NPU_DRV_OK) return result;
    }
#if QWEN25_USE_PROGRAM_IRQ
    result = npu_soc_npu_irq_arm(&qwen25_platform, &irq_ticket);
    if (result != NPU_DRV_OK) return result;
#else
    (void)irq_ticket;
#endif
    result = npu_drv_program_launch(
        &qwen25_driver,
        QWEN25_PACKAGE_BASE + segment->command_offset,
        segment->command_count);
    if (result != NPU_DRV_OK) return result;
#if QWEN25_USE_PROGRAM_IRQ
    result = npu_soc_npu_irq_wait_program(
        &qwen25_platform, irq_ticket, &status);
#else
    result = wait_program_sparse(&status);
#endif
    if (result != NPU_DRV_OK) {
        puts_uart("SOC_QWEN25_STAGED_PROGRAM_ERROR status=");
        put_u64(status.error_status);
        puts_uart(" submitted=");
        put_u64(status.submitted_count);
        puts_uart(" completed=");
        put_u64(status.completed_count);
        puts_uart("\n");
        return result;
    }
    if (status.submitted_count != segment->command_count ||
        status.completed_count != segment->command_count) {
        return NPU_DRV_EDEVICE;
    }
    return npu_drv_program_clear(&qwen25_driver);
}

static int read_npu_argmax(uint32_t *token)
{
    uint64_t word = 0u;
    int result = npu_drv_stop(&qwen25_driver);
    if (result != NPU_DRV_OK) return result;
    result = npu_drv_l1_host_access_enable(&qwen25_driver, 1u);
    if (result != NPU_DRV_OK) return result;
    result = npu_drv_l1_read64(&qwen25_driver, QWEN25_ARGMAX_RESULT_L1, &word);
    if (result != NPU_DRV_OK) return result;
    result = npu_drv_l1_host_access_enable(&qwen25_driver, 0u);
    if (result == NPU_DRV_OK) *token = (uint32_t)word;
    return result;
}

int main(void)
{
    const qwen25_header_t *header =
        (const qwen25_header_t *)(uintptr_t)QWEN25_PACKAGE_BASE;
    const qwen25_segment_t *segments;
    uint64_t started;
    uint64_t elapsed;
    uint32_t segment_index;
    uint32_t token = 0u;
    int result;

    /* Keep the existing SoC simulation UART contract: divisor 7, 8 cycles. */
    (void)uart_init((UART_TypeDef *)(uintptr_t)UART0_BASE, 12500000u);
    puts_uart("SOC_QWEN25_STAGED_START\n");
    if (header->magic != QWEN25_PACKAGE_MAGIC ||
        header->version != QWEN25_PACKAGE_VERSION ||
        header->header_bytes != QWEN25_HEADER_BYTES ||
        header->record_bytes != QWEN25_RECORD_BYTES ||
        header->segment_count == 0u || header->linear_count == 0u ||
        header->table_offset +
            (uint64_t)header->segment_count * header->record_bytes >
                header->commands_offset ||
        header->activations_offset >= header->total_bytes ||
        (header->total_bytes & 7u) != 0u) {
        fail(1u, NPU_DRV_EINVAL);
    }
    segments = (const qwen25_segment_t *)(uintptr_t)(
        QWEN25_PACKAGE_BASE + header->table_offset);
    npu_soc_platform_init(&qwen25_platform, &qwen25_driver, QWEN25_POLL_LIMIT);
#if QWEN25_USE_PROGRAM_IRQ
    result = npu_soc_npu_irq_enable(&qwen25_platform, &qwen25_driver);
    if (result != NPU_DRV_OK) fail(5u, result);
#endif
    started = cycle_counter();
    for (segment_index = 0u; segment_index < header->segment_count; ++segment_index) {
        const qwen25_segment_t *segment = &segments[segment_index];
        if (segment->segment_index != segment_index ||
            segment->command_count == 0u ||
            segment->command_offset + (uint64_t)segment->command_count * 16u >
                header->weights_offset ||
            segment->activation_offset + segment->activation_bytes >
                header->total_bytes ||
            segment->column_first >= segment->column_stop) {
            fail(2u, NPU_DRV_EINVAL);
        }
        result = run_segment(header, segment, (uint8_t)(segment_index == 0u));
        if (result != NPU_DRV_OK) {
            fail(1000u + segment_index, result);
        }
        if ((segment_index + 1u) % 100u == 0u) {
            puts_uart("SOC_QWEN25_STAGED_PROGRESS segments=");
            put_u64(segment_index + 1u);
            puts_uart(" cycles=");
            put_u64(cycle_counter() - started);
            puts_uart("\n");
        }
        if (QWEN25_STAGED_SEGMENT_LIMIT != 0u &&
            segment_index + 1u == QWEN25_STAGED_SEGMENT_LIMIT) {
            puts_uart("SOC_QWEN25_STAGED_IRQ_SMOKE segments=");
            put_u64(segment_index + 1u);
            puts_uart(" interrupts=");
            put_u64(qwen25_platform.npu_irq_sequence);
            puts_uart(" cycles=");
            put_u64(cycle_counter() - started);
            puts_uart("\nSOC_QWEN25_STAGED_PASS\n");
            return 0;
        }
    }
#if QWEN25_USE_PROGRAM_IRQ
    result = npu_soc_npu_irq_disable(&qwen25_platform);
    if (result != NPU_DRV_OK) fail(6u, result);
#endif
    result = read_npu_argmax(&token);
    if (result != NPU_DRV_OK) fail(3u, result);
    elapsed = cycle_counter() - started;
    puts_uart("SOC_QWEN25_STAGED_TOKEN token_id=");
    put_u64(token);
    puts_uart(" expected=");
    put_u64(header->expected_token);
    puts_uart(" cycles=");
    put_u64(elapsed);
    puts_uart("\n");
    if (token != header->expected_token) fail(4u, NPU_DRV_EDEVICE);
    puts_uart("SOC_QWEN25_STAGED_PASS\n");
    return 0;
}
