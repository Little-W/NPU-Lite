#include "npu_direct_panel.h"
#include "npu_driver.h"
#include "npu_soc.h"
#include "npu_soc_platform.h"

#include <stddef.h>
#include <stdint.h>

#define UART0_BASE_ADDR ((uintptr_t)UINT64_C(0x84004000))
#define UART_THR_OFFSET 0u
#define UART_DLL_OFFSET 0u
#define UART_DLM_OFFSET 4u
#define UART_LCR_OFFSET 12u
#define UART_LSR_OFFSET 20u

#define L1_A_ADDR UINT32_C(0x00000)
#define L1_B_ADDR UINT32_C(0x00080)
#define L1_C_ADDR UINT32_C(0x00100)

extern unsigned char __npu_dma_start[];
extern unsigned char __npu_dma_end[];

static uint8_t packed_a[128]
    __attribute__((section(".npu_dma.a"), aligned(256)));
static uint8_t packed_b[64]
    __attribute__((section(".npu_dma.b"), aligned(256)));
static uint8_t packed_c[1024]
    __attribute__((section(".npu_dma.c"), aligned(256)));

void *memset(void *destination, int value, size_t bytes)
{
    uint8_t *output = (uint8_t *)destination;
    size_t index;

    for (index = 0u; index < bytes; index++) {
        output[index] = (uint8_t)value;
    }
    return destination;
}

void *memcpy(void *destination, const void *source, size_t bytes)
{
    uint8_t *output = (uint8_t *)destination;
    const uint8_t *input = (const uint8_t *)source;
    size_t index;

    for (index = 0u; index < bytes; index++) {
        output[index] = input[index];
    }
    return destination;
}

static volatile uint32_t *uart_reg(uint32_t offset)
{
    return (volatile uint32_t *)(UART0_BASE_ADDR + offset);
}

static void uart_init(void)
{
    /* 100 MHz / (7 + 1): eight clock cycles per UART bit in simulation. */
    *uart_reg(UART_LCR_OFFSET) = UINT32_C(0x80);
    *uart_reg(UART_DLM_OFFSET) = 0u;
    *uart_reg(UART_DLL_OFFSET) = 7u;
    *uart_reg(8u) = UINT32_C(0xc6);
    *uart_reg(UART_LCR_OFFSET) = UINT32_C(0x03);
}

static void uart_putc(char character)
{
    while ((*uart_reg(UART_LSR_OFFSET) & UINT32_C(0x20)) == 0u) {
        __asm__ volatile ("nop");
    }
    *uart_reg(UART_THR_OFFSET) = (uint8_t)character;
}

static void uart_puts(const char *message)
{
    while (*message != '\0') {
        uart_putc(*message++);
    }
}

static void uart_hex_nibble(unsigned int value)
{
    uart_putc((char)(value < 10u ? '0' + value : 'A' + value - 10u));
}

static void fail(unsigned int code)
{
    uart_puts("SOC_NPU_SMOKE_FAIL:");
    uart_hex_nibble((code >> 4u) & 15u);
    uart_hex_nibble(code & 15u);
    uart_putc('\n');
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

void npu_smoke_trap(uint64_t cause, uint64_t pc)
{
    (void)pc;
    uart_puts("SOC_NPU_SMOKE_FAIL:TRAP:");
    uart_hex_nibble((unsigned int)(cause >> 4u) & 15u);
    uart_hex_nibble((unsigned int)cause & 15u);
    uart_putc('\n');
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

static int build_dma_copy(npu_drv_cmd128_t *command,
                          uint16_t command_id,
                          uint32_t source_ref,
                          uint32_t destination_ref,
                          uint32_t element_count,
                          npu_drv_dtype_t dtype)
{
    npu_drv_cmd_fields_t fields;

    memset(&fields, 0, sizeof(fields));
    fields.command_id = command_id;
    fields.opcode = NPU_DRV_OPCODE_DMA_COPY_1D;
    fields.dtype = dtype;
    fields.header_flags = NPU_DRV_HEADER_ORDERED |
                          NPU_DRV_HEADER_IRQ_SUCCESS |
                          NPU_DRV_HEADER_IRQ_ERROR;
    fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
    fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
    fields.signal_event.id = NPU_DRV_EVENT_NONE;
    if (npu_drv_payload_field_set(
            &fields.payload, 52u, 28u, source_ref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            &fields.payload, 24u, 28u, destination_ref) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            &fields.payload, 4u, 20u, element_count) != NPU_DRV_OK ||
        npu_drv_payload_field_set(
            &fields.payload, 2u, 2u, dtype) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    return npu_drv_cmd128_encode(&fields, command);
}

static int build_direct_gemm(npu_drv_cmd128_t *command,
                             uint16_t command_id)
{
    npu_drv_cmd_fields_t fields;
    uint16_t a_ref;
    uint16_t b_ref;
    uint16_t c_ref;

    memset(&fields, 0, sizeof(fields));
    if (npu_drv_lref_encode(L1_A_ADDR, 6u, 14u, &a_ref) != NPU_DRV_OK ||
        npu_drv_lref_encode(L1_B_ADDR, 6u, 14u, &b_ref) != NPU_DRV_OK ||
        npu_drv_lref_encode(L1_C_ADDR, 6u, 14u, &c_ref) != NPU_DRV_OK ||
        npu_drv_matrix_direct_gemm_payload_encode(
            a_ref, b_ref, c_ref, NPU_DRV_DTYPE_INT8,
            16u, 16u, 4u, 0u, &fields.payload) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    fields.command_id = command_id;
    fields.opcode = NPU_DRV_OPCODE_MATRIX_DIRECT_GEMM;
    fields.dtype = NPU_DRV_DTYPE_INT8;
    fields.header_flags = NPU_DRV_HEADER_ORDERED |
                          NPU_DRV_HEADER_STRICT_NUMERIC |
                          NPU_DRV_HEADER_IRQ_SUCCESS |
                          NPU_DRV_HEADER_IRQ_ERROR;
    fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
    fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
    fields.signal_event.id = NPU_DRV_EVENT_NONE;
    return npu_drv_cmd128_encode(&fields, command);
}

static int execute_command(npu_driver_t *driver,
                           const npu_drv_cmd128_t *command,
                           uint16_t command_id)
{
    npu_drv_submit_result_t submission;
    npu_drv_task_status_t status;
    volatile uint64_t *irq_status =
        (volatile uint64_t *)(NPU_SOC_BASE_ADDR + NPU_DRV_REG_IRQ_STATUS);
    uint32_t poll;
    int result = npu_drv_submit(driver, command, &submission);

    if (result != NPU_DRV_OK || submission.command_id != command_id ||
        submission.status != 0u) {
        return 1;
    }
    for (poll = 0u; poll < 1000000u; poll++) {
        if ((*irq_status & NPU_DRV_IRQ_ALL) != 0u) {
            break;
        }
    }
    if (poll == 1000000u ||
        npu_drv_query_status(driver, command_id, &status) != NPU_DRV_OK ||
        status.state != NPU_DRV_TASK_TERMINAL || status.status != 0u) {
        return 2;
    }
    if (npu_drv_ack_task(driver, command_id) != NPU_DRV_OK ||
        npu_drv_irq_ack(driver, NPU_DRV_IRQ_ALL) != NPU_DRV_OK) {
        return 3;
    }
    return 0;
}

int main(void)
{
    int8_t a[16][4];
    int8_t b[4][16];
    int32_t c[16][16];
    npu_direct_panel_shape_t shape = {
        16u, 16u, 4u, NPU_DRV_DTYPE_INT8
    };
    npu_soc_platform_t platform;
    npu_driver_t driver;
    npu_drv_global_address_config_t address_config;
    npu_drv_cmd128_t commands[4];
    uint32_t a_ddr;
    uint32_t b_ddr;
    uint32_t c_ddr;
    uint32_t a_l1;
    uint32_t b_l1;
    uint32_t c_l1;
    unsigned int row;
    unsigned int column;
    unsigned int inner;

    uart_init();
    uart_puts("SOC_NPU_SMOKE_BOOT\n");

    if ((uintptr_t)__npu_dma_start != (uintptr_t)UINT64_C(0x80106000) ||
        (uintptr_t)__npu_dma_end != (uintptr_t)UINT64_C(0x8010e000) ||
        ((uintptr_t)packed_a & 255u) != 0u ||
        ((uintptr_t)packed_b & 255u) != 0u ||
        ((uintptr_t)packed_c & 255u) != 0u) {
        fail(0x01u);
    }
    for (row = 0u; row < 16u; row++) {
        for (inner = 0u; inner < 4u; inner++) {
            a[row][inner] = (int8_t)((int)(row + inner) % 7 - 3);
        }
    }
    for (inner = 0u; inner < 4u; inner++) {
        for (column = 0u; column < 16u; column++) {
            b[inner][column] =
                (int8_t)((int)(inner * 3u + column) % 5 - 2);
        }
    }
    if (npu_direct_panel_pack_a(
            packed_a, sizeof(packed_a), a, sizeof(a), sizeof(a[0]),
            &shape) != NPU_DRV_OK ||
        npu_direct_panel_pack_b(
            packed_b, sizeof(packed_b), b, sizeof(b), sizeof(b[0]),
            &shape) != NPU_DRV_OK) {
        fail(0x02u);
    }
    memset(packed_c, 0xa5, sizeof(packed_c));

    npu_soc_platform_init(&platform, &driver, 1000000u);
    memset(&address_config, 0, sizeof(address_config));
    address_config.gaddr_bases[1] = (uintptr_t)packed_a;
    address_config.gaddr_bases[2] = (uintptr_t)packed_b;
    address_config.gaddr_bases[3] = (uintptr_t)packed_c;
    address_config.gaddr_bases[4] = (uintptr_t)packed_c;
    address_config.gaddr_bases[5] = (uintptr_t)packed_c;
    address_config.region_bytes[1] = sizeof(packed_a);
    address_config.region_bytes[2] = sizeof(packed_b);
    address_config.region_bytes[4] = sizeof(packed_c);
    address_config.m_axi_addr_base = (uintptr_t)__npu_dma_start;
    address_config.m_axi_addr_limit = (uintptr_t)__npu_dma_end - 8u;
    if (npu_drv_configure_global_addresses(
            &driver, &address_config) != NPU_DRV_OK ||
        npu_drv_start(&driver) != NPU_DRV_OK) {
        fail(0x03u);
    }

    if (npu_drv_aref_encode(1u, 1u, 0u, &a_ddr) != NPU_DRV_OK ||
        npu_drv_aref_encode(1u, 2u, 0u, &b_ddr) != NPU_DRV_OK ||
        npu_drv_aref_encode(1u, 4u, 0u, &c_ddr) != NPU_DRV_OK ||
        npu_drv_aref_encode(0u, 0u, L1_A_ADDR, &a_l1) != NPU_DRV_OK ||
        npu_drv_aref_encode(0u, 0u, L1_B_ADDR, &b_l1) != NPU_DRV_OK ||
        npu_drv_aref_encode(0u, 0u, L1_C_ADDR, &c_l1) != NPU_DRV_OK) {
        fail(0x04u);
    }
    if (build_dma_copy(&commands[0], 1u, a_ddr, a_l1,
                       sizeof(packed_a), NPU_DRV_DTYPE_INT8) != NPU_DRV_OK ||
        build_dma_copy(&commands[1], 2u, b_ddr, b_l1,
                       sizeof(packed_b), NPU_DRV_DTYPE_INT8) != NPU_DRV_OK ||
        build_direct_gemm(&commands[2], 3u) != NPU_DRV_OK ||
        build_dma_copy(&commands[3], 4u, c_l1, c_ddr,
                       256u, NPU_DRV_DTYPE_INT32) != NPU_DRV_OK) {
        fail(0x05u);
    }

    if (npu_drv_sync_for_device(&driver, packed_a, sizeof(packed_a)) !=
            NPU_DRV_OK ||
        npu_drv_sync_for_device(&driver, packed_b, sizeof(packed_b)) !=
            NPU_DRV_OK) {
        fail(0x06u);
    }
    for (inner = 0u; inner < 4u; inner++) {
        int command_result = execute_command(
            &driver, &commands[inner], (uint16_t)(inner + 1u));
        if (command_result != 0) {
            fail(0x10u + inner * 4u + (unsigned int)command_result);
        }
    }
    if (npu_drv_stop(&driver) != NPU_DRV_OK ||
        npu_drv_sync_for_cpu(&driver, packed_c, sizeof(packed_c)) !=
            NPU_DRV_OK ||
        npu_direct_panel_unpack_c_int32(
            c, sizeof(c), sizeof(c[0]), packed_c, sizeof(packed_c),
            &shape) != NPU_DRV_OK) {
        fail(0x20u);
    }
    for (row = 0u; row < 16u; row++) {
        for (column = 0u; column < 16u; column++) {
            int32_t expected = 0;
            for (inner = 0u; inner < 4u; inner++) {
                expected += (int32_t)a[row][inner] *
                            (int32_t)b[inner][column];
            }
            if (c[row][column] != expected) {
                fail(0x30u);
            }
        }
    }
    uart_puts("SOC_NPU_SMOKE_PASS\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}
