/* Test-only RV64 transport test. No model inference or NPU throughput claim. */
#include "npu_token_uart.h"
#include "npu_soc_platform.h"
#include "uart.h"
#include "uart_smoke_tokens.h"

static void puts_uart(const char *s)
{
    while (*s) (void)uart_write((UART_TypeDef *)(uintptr_t)UART0_BASE, (uint8_t)*s++);
}
static int write_byte(void *context, uint8_t byte)
{
    (void)context;
    (void)uart_write((UART_TypeDef *)(uintptr_t)UART0_BASE, byte);
    return 0;
}
void npu_smoke_trap(uint64_t cause, uint64_t pc)
{
    (void)cause;
    (void)pc;
    puts_uart("SOC_QWEN25_CHAT_FAIL uart_text_smoke_trap\n");
    for (;;) __asm__ volatile ("wfi");
}
int main(void)
{
    const uint8_t *package = (const uint8_t *)(uintptr_t)UINT64_C(0x1000000000);
    const uint64_t table_offset = *(const uint64_t *)(const void *)(package + 120);
    const uint64_t kv_offset = *(const uint64_t *)(const void *)(package + 128);
    npu_token_bytes_t table;
    uint32_t i;
    (void)uart_init((UART_TypeDef *)(uintptr_t)UART0_BASE, 12500000u);
    if (npu_token_bytes_init(&table, package + table_offset, kv_offset - table_offset,
                            *(const uint32_t *)(const void *)(package + 32)) != 0) {
        puts_uart("SOC_QWEN25_CHAT_FAIL token_table_init\n");
        return 1;
    }
    puts_uart("SOC_QWEN25_CHAT_TURN_BEGIN turn=1 input_tokens=0 retained_before=0\n");
    for (i = 0; i < UART_SMOKE_TOKEN_COUNT; ++i) {
        npu_token_uart_event_t event = {1u, i, uart_smoke_tokens[i], i + 1u, 0u, 0u};
        if (npu_token_uart_emit(&table, &event, write_byte, 0) != 0) {
            puts_uart("SOC_QWEN25_CHAT_FAIL token_lookup\n");
            return 1;
        }
    }
    puts_uart("SOC_QWEN25_UART_TEXT_SMOKE_PASS no_model_inference=1\n");
    puts_uart("SOC_QWEN25_CHAT_EXIT\n");
    return 0;
}
