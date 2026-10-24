#ifndef NPU_TOKEN_UART_H
#define NPU_TOKEN_UART_H
#include "npu_token_bytes.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*npu_token_uart_write_t)(void *context, uint8_t byte);
typedef struct {
    uint32_t turn, index, token, context_length, overlapped;
    uint64_t program_cycles;
} npu_token_uart_event_t;

/* 输出OSC身份/长度头，再输出真实原始字节。调用者可与下一次NPU任务重叠。 */
int npu_token_uart_emit(const npu_token_bytes_t *table,
                        const npu_token_uart_event_t *event,
                        npu_token_uart_write_t write_byte, void *context);
#ifdef __cplusplus
}
#endif
#endif
