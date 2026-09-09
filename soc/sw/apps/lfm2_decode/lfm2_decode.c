/*
 * LFM2 static-decode bare-metal entrypoint.
 *
 * The generated package descriptor names already mapped DDR artifacts.  This
 * source does not load or copy the command image, weights, embedding rows, KV
 * initialization, tokenizer, or intermediate tensors.  Its only model-side
 * CPU work is scalar token hand-off and immediate UART emission performed by
 * the generated token-stream helper.
 */
#include "lfm2_350m_decode_soc_package.h"
#include "lfm2_350m_decode_soc_runner.h"
#include "lfm2_350m_decode_token_stream.h"
#include "npu_soc_platform.h"

#ifndef LFM2_STATIC_POSITION_DISPATCH
#define LFM2_STATIC_POSITION_DISPATCH 0
#endif

#if LFM2_STATIC_POSITION_DISPATCH
#include "lfm2_350m_static_position_dispatch.h"
#endif

#include "uart.h"

#include <stddef.h>
#include <stdint.h>

#define LFM2_DECODE_POLL_LIMIT UINT32_C(1000000000)

static npu_soc_platform_t lfm2_platform;
static npu_driver_t lfm2_driver;
static int lfm2_errno;

#if LFM2_STATIC_POSITION_DISPATCH
/*
 * The generated selector owns the actual command addresses.  This wrapper
 * only advances the scalar position after a successful NPU program, so the
 * streaming helper can keep its existing immediate-UART token policy.
 */
typedef struct {
    lfm2_350m_decode_soc_session_t *session;
    uint32_t position;
} lfm2_static_position_stream_t;

static int32_t lfm2_run_static_position_token(
    void *context, uint32_t input_token, uint32_t *output_token)
{
    lfm2_static_position_stream_t *stream =
        (lfm2_static_position_stream_t *)context;
    int result;

    if (stream == NULL || stream->session == NULL || output_token == NULL ||
        stream->position > LFM2_350M_STATIC_POSITION_LAST) {
        return (int32_t)NPU_DRV_ERANGE;
    }
    result = lfm2_350m_static_position_run_token(
        stream->session, stream->position, input_token, output_token);
    if (result == NPU_DRV_OK) {
        ++stream->position;
    }
    return (int32_t)result;
}
#endif

/*
 * npu_drv_init clears its small platform-ops structure through libc memset.
 * The freestanding image supplies this byte loop solely for control metadata;
 * no model artifact or activation buffer is passed to it by this application.
 */
void *memset(void *destination, int value, size_t bytes)
{
    uint8_t *output = (uint8_t *)destination;
    size_t index;

    for (index = 0u; index < bytes; index++) {
        output[index] = (uint8_t)value;
    }
    return destination;
}

int *__errno(void)
{
    return &lfm2_errno;
}

static void lfm2_uart_puts(const char *message)
{
    while (*message != '\0') {
        (void)npu_soc_uart_write_byte((void *)0, (uint8_t)*message++);
    }
}

static void lfm2_uart_u32(uint32_t value)
{
    char digits[10];
    uint32_t count = 0u;

    do {
        digits[count++] = (char)('0' + value % 10u);
        value /= 10u;
    } while (value != 0u);
    while (count != 0u) {
        (void)npu_soc_uart_write_byte((void *)0, (uint8_t)digits[--count]);
    }
}

static void lfm2_fail(uint32_t step, int result)
{
    lfm2_uart_puts("SOC_LFM2_DECODE_FAIL step=");
    lfm2_uart_u32(step);
    lfm2_uart_puts(" rc=");
    lfm2_uart_u32((uint32_t)result);
    lfm2_uart_puts("\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

void npu_smoke_trap(uint64_t cause, uint64_t pc)
{
    (void)cause;
    (void)pc;
    lfm2_uart_puts("SOC_LFM2_DECODE_FAIL trap\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

int main(void)
{
    lfm2_350m_decode_soc_package_layout_t package;
    lfm2_350m_decode_soc_session_t session;
    uint32_t generated_tokens = 0u;
#if LFM2_STATIC_POSITION_DISPATCH
    lfm2_static_position_stream_t stream;
    uint32_t maximum_new_tokens;
#endif
    int result;

    (void)uart_init((UART_TypeDef *)(uintptr_t)UART0_BASE, 115200u);
    lfm2_uart_puts("SOC_LFM2_STATIC_DECODE_START\n");
    npu_soc_platform_init(&lfm2_platform, &lfm2_driver, LFM2_DECODE_POLL_LIMIT);
    result = lfm2_350m_decode_soc_package_layout(&package);
    if (result != NPU_DRV_OK) {
        lfm2_fail(1u, result);
    }
#if LFM2_STATIC_POSITION_DISPATCH
    /*
     * A fresh runner executes the NPU-only ShortConv state initializer.  A
     * continuous static stream must therefore start with the position-zero
     * variant; later-prefix artifacts need a distinct restore contract.
     */
    if (LFM2_350M_STATIC_POSITION_FIRST != 0u ||
        LFM2_350M_STATIC_POSITION_VARIANT_COUNT == 0u) {
        lfm2_fail(20u, NPU_DRV_EINVAL);
    }
    /* Must precede lfm2_350m_decode_soc_init: it programs the M_AXI limit. */
    result = lfm2_350m_static_position_extend_config(&package.npu);
    if (result != NPU_DRV_OK) {
        lfm2_fail(21u, result);
    }
#endif
    /* The package descriptor is scalar metadata; all payloads stay in DDR. */
    package.npu.driver = &lfm2_driver;
    package.npu.poll_limit = LFM2_DECODE_POLL_LIMIT;
    if (LFM2_350M_DECODE_SOC_FIXED_POSITION != 0 &&
        package.maximum_new_tokens != 1u) {
        lfm2_fail(2u, NPU_DRV_EINVAL);
    }
    if (package.tokenizer_physical_address == 0u ||
        package.tokenizer_bytes == 0u) {
        lfm2_fail(3u, NPU_DRV_EINVAL);
    }
    result = lfm2_350m_decode_soc_init(&session, &package.npu);
    if (result != NPU_DRV_OK) {
        lfm2_fail(4u, result);
    }
#if LFM2_STATIC_POSITION_DISPATCH
    stream.session = &session;
    stream.position = LFM2_350M_STATIC_POSITION_FIRST;
    maximum_new_tokens = LFM2_350M_STATIC_POSITION_VARIANT_COUNT;
    result = lfm2_350m_decode_generate_stream(
        &stream,
        lfm2_run_static_position_token,
        (const uint8_t *)(uintptr_t)package.tokenizer_physical_address,
        (size_t)package.tokenizer_bytes,
        (void *)0,
        npu_soc_uart_write_byte,
        package.initial_token_id,
        maximum_new_tokens,
        &generated_tokens);
#else
    result = lfm2_350m_decode_generate_stream(
        &session,
        lfm2_350m_decode_soc_run_token,
        (const uint8_t *)(uintptr_t)package.tokenizer_physical_address,
        (size_t)package.tokenizer_bytes,
        (void *)0,
        npu_soc_uart_write_byte,
        package.initial_token_id,
        package.maximum_new_tokens,
        &generated_tokens);
#endif
    if (result != 0) {
        (void)lfm2_350m_decode_soc_deinit(&session);
        lfm2_fail(5u, result);
    }
    result = lfm2_350m_decode_soc_deinit(&session);
    if (result != NPU_DRV_OK) {
        lfm2_fail(6u, result);
    }
    lfm2_uart_puts("\nSOC_LFM2_STATIC_DECODE_PASS tokens=");
    lfm2_uart_u32(generated_tokens);
#if LFM2_STATIC_POSITION_DISPATCH
    lfm2_uart_puts(" positions=0..");
    lfm2_uart_u32(LFM2_350M_STATIC_POSITION_LAST);
#else
    lfm2_uart_puts(" fixed_position=");
    lfm2_uart_u32((uint32_t)LFM2_350M_DECODE_SOC_FIXED_POSITION);
#endif
    lfm2_uart_puts("\n");
    return 0;
}
