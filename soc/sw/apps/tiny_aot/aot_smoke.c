#include "npu_soc.h"
#include "npu_soc_platform.h"
#include "soc_dma.h"
#include "tvm_static_model_static_aot.h"

#include <stddef.h>
#include <stdint.h>

#define UART0_BASE_ADDR ((uintptr_t)UINT64_C(0x84004000))
#define UART_THR_OFFSET 0u
#define UART_DLL_OFFSET 0u
#define UART_DLM_OFFSET 4u
#define UART_LCR_OFFSET 12u
#define UART_LSR_OFFSET 20u
#define NPU_DMA_ARENA_BYTES (32u * 1024u)
#ifndef NPU_SMOKE_DDR_WORKSPACE
#define NPU_SMOKE_DDR_WORKSPACE 0
#endif

extern unsigned char __npu_dma_start[];
extern unsigned char __npu_dma_end[];

static uint8_t npu_dma_arena[NPU_DMA_ARENA_BYTES]
    __attribute__((section(".npu_dma.runtime"), aligned(256)));
static int8_t model_input[16][16];
static int32_t model_output[16][16];
static uint8_t soc_dma_source[48] __attribute__((aligned(8)));
static uint8_t soc_dma_destination[48] __attribute__((aligned(8)));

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

static void uart_hex32(uint32_t value)
{
    for (int shift = 28; shift >= 0; shift -= 4) {
        uart_hex_nibble((value >> shift) & 15u);
    }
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

static int8_t model_weight(unsigned int inner, unsigned int column)
{
    return (int8_t)((int)((inner * 5u + column * 3u) % 15u) - 7);
}

static int8_t model_input_value(unsigned int row, unsigned int inner)
{
    return model_input[row][inner];
}

int main(void)
{
    npu_soc_platform_t platform;
    npu_generated_model_platform_t generated_platform;
    npu_driver_t driver;
    npu_static_aot_tensor_t inputs[TVM_STATIC_MODEL_INPUT_COUNT];
    npu_static_aot_tensor_t outputs[TVM_STATIC_MODEL_OUTPUT_COUNT];
    void *workspace = NPU_SMOKE_DDR_WORKSPACE
        ? (void *)(uintptr_t)UINT64_C(0x1000010000)
        : (void *)npu_dma_arena;
    unsigned int row;
    unsigned int column;
    unsigned int inner;
    unsigned int byte_index;
    int32_t status;

    uart_init();
    uart_puts("SOC_NPU_AOT_BOOT\n");
    if ((uintptr_t)__npu_dma_start != (uintptr_t)npu_dma_arena ||
        (uintptr_t)__npu_dma_end - (uintptr_t)__npu_dma_start !=
            NPU_DMA_ARENA_BYTES ||
        ((uintptr_t)npu_dma_arena & 255u) != 0u) {
        fail(0x01u);
    }
    for (byte_index = 0u; byte_index < sizeof(soc_dma_source); byte_index++) {
        soc_dma_source[byte_index] = (uint8_t)(byte_index * 13u + 7u);
        soc_dma_destination[byte_index] = UINT8_C(0xa5);
    }
    if (soc_dma_copy(
            (uint64_t)(uintptr_t)&soc_dma_source[3],
            (uint64_t)(uintptr_t)&soc_dma_destination[5],
            37u, UINT32_C(10000)) != 0) {
        fail(0x03u);
    }
    for (byte_index = 0u; byte_index < 37u; byte_index++) {
        if (soc_dma_destination[byte_index + 5u] !=
            soc_dma_source[byte_index + 3u]) {
            fail(0x04u);
        }
    }
    uart_puts("SOC_GENERAL_DMA_PASS\n");
    for (row = 0u; row < 16u; row++) {
        for (inner = 0u; inner < 16u; inner++) {
            model_input[row][inner] =
                (int8_t)((int)((row + inner * 13u) % 255u) - 127);
        }
    }
    memset(model_output, 0xa5, sizeof(model_output));

    npu_soc_platform_init(&platform, &driver, UINT32_C(1000000));
    if (npu_soc_generated_model_bind(
            &platform, &driver, &generated_platform,
            workspace) != NPU_DRV_OK) {
        fail(0x02u);
    }
    inputs[0].data = model_input;
    inputs[0].bytes = sizeof(model_input);
    outputs[0].data = model_output;
    outputs[0].bytes = sizeof(model_output);
    status = tvm_static_model_run_generated(
        &generated_platform,
        inputs, TVM_STATIC_MODEL_INPUT_COUNT,
        outputs, TVM_STATIC_MODEL_OUTPUT_COUNT,
        workspace, sizeof(npu_dma_arena));
    if (status != 0) {
        fail(0x10u + ((unsigned int)(-status) & 15u));
    }

    for (row = 0u; row < 16u; row++) {
        for (column = 0u; column < 16u; column++) {
            int32_t expected = 0;
            for (inner = 0u; inner < 16u; inner++) {
                expected += (int32_t)model_input_value(row, inner) *
                            (int32_t)model_weight(inner, column);
            }
            if (model_output[row][column] != expected) {
                uart_puts("SOC_NPU_MISMATCH row="); uart_hex32(row);
                uart_puts(" col="); uart_hex32(column);
                uart_puts(" actual="); uart_hex32((uint32_t)model_output[row][column]);
                uart_puts(" expected="); uart_hex32((uint32_t)expected);
                uart_putc('\n');
                fail(0x30u);
            }
        }
    }
    uart_puts("SOC_NPU_AOT_PASS\n");
    uart_puts("SOC_NPU_SMOKE_PASS\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}
