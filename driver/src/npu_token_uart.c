#include "npu_token_uart.h"

static int text(npu_token_uart_write_t write_byte, void *context, const char *value)
{
    while (*value != '\0') if (write_byte(context, (uint8_t)*value++) != 0) return -1;
    return 0;
}
static int number(npu_token_uart_write_t write_byte, void *context, uint64_t value)
{
    char digits[20];
    uint32_t count = 0;
    do {
        digits[count++] = (char)('0' + value % 10u);
        value /= 10u;
    } while (value != 0u);
    while (count != 0u)
        if (write_byte(context, (uint8_t)digits[--count]) != 0) return -1;
    return 0;
}
int npu_token_uart_emit(const npu_token_bytes_t *table,
                        const npu_token_uart_event_t *event,
                        npu_token_uart_write_t write_byte, void *context)
{
    const uint8_t *data;
    uint32_t count, index;
    uint64_t fields[7];
    if (event == NULL || write_byte == NULL || event->turn == 0u || event->overlapped > 1u ||
        npu_token_bytes_lookup(table, event->token, &data, &count) != 0) return -1;
    fields[0] = event->turn; fields[1] = event->index; fields[2] = event->token;
    fields[3] = event->context_length; fields[4] = event->program_cycles;
    fields[5] = event->overlapped; fields[6] = count;
    if (text(write_byte, context, "\033]777;Q25T;") != 0) return -1;
    for (index = 0; index < 7u; ++index) {
        if (number(write_byte, context, fields[index]) != 0 ||
            write_byte(context, index == 6u ? 7u : (uint8_t)';') != 0) return -1;
    }
    /* raw字节可以包含换行/ESC/BEL，也可能只是一段UTF-8 continuation。 */
    for (index = 0; index < count; ++index)
        if (write_byte(context, data[index]) != 0) return -1;
    return 0;
}
