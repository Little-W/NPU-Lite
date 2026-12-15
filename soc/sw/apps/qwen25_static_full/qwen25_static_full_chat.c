/* Final Qwen2.5 AWQ SoC session.  Q25FUL1 and reusable Q25FUL2 are accepted. */

#include "npu_driver.h"
#include "npu_token_bytes.h"
#include "npu_token_uart.h"
#include "npu_soc_platform.h"
#include "qwen25_rep_guard.h"
#include "qwen25_static_full_runtime.h"
#ifndef QWEN25_SOC_INTERACTIVE
#include "qwen25_three_turn_oracle.h"
#endif
#include "uart.h"

#include <stddef.h>
#include <stdint.h>

#define QWEN25_PACKAGE_BASE UINT64_C(0x0000001000000000)
#define QWEN25_POLL_LIMIT UINT32_C(1000000000)
#define QWEN25_PARAM_L1_BASE UINT32_C(0)
/* Q25FUL2 places per-layer quantization records across the full 1 MiB
 * L1BUF (for example, the first reusable REQUANTIZE record is at 0xB3500).
 * Keep the software guard aligned with the physical L1 aperture; the old
 * 64 KiB limit rejected valid reusable command graphs before execution. */
#define QWEN25_PARAM_L1_LIMIT UINT32_C(0x100000)
#define QWEN25_GADDR_WINDOW_BYTES UINT32_C(0x1000000)
#define QWEN25_NUMERIC_DEBUG_MAGIC UINT64_C(0x0031474244353251)
#define QWEN25_NUMERIC_DEBUG_VERSION UINT32_C(1)
#define QWEN25_NUMERIC_DEBUG_HEADER_BYTES UINT32_C(64)
#define QWEN25_NUMERIC_LAYER_OUTPUT_L1 UINT32_C(0xd7c00)
#define QWEN25_INLINE_EVENT_REARM_OPCODE UINT32_C(2)

typedef struct {
    npu_soc_platform_t soc;
    npu_driver_t driver;
    uint32_t host_access;
    uint32_t program_count;
    uint32_t expected_token;
    uint32_t expected_turn;
    uint32_t expected_index;
    uint32_t oracle_armed;
    uint32_t comparison_mode;
    const uint32_t *allowed_tokens;
    uint32_t allowed_token_count;
    uint32_t oracle_mismatch;
    uint32_t pending_uart_valid;
    uint32_t pending_uart_turn;
    uint32_t pending_uart_index;
    uint32_t pending_uart_token;
    uint32_t pending_uart_expected;
    uint32_t pending_uart_compare_mode;
    uint32_t pending_uart_context_length;
    uint32_t pending_uart_perf_valid;
    uint64_t pending_uart_program_cycles;
#ifdef QWEN25_SOC_INTERACTIVE
    npu_token_bytes_t token_bytes;
    uint32_t token_text_error;
#endif
} qwen25_device_t;

static qwen25_device_t device;
static int qwen25_errno;

/* The trap entry calls this application hook for machine-external IRQs.  The
 * NPU platform layer reads IRQ_STATUS, acknowledges the device and advances
 * the wait ticket; leaving the weak BSP handler in place would make launch
 * wait in WFI forever after the first program completion. */
void machine_external_interrupt_handler(void)
{
    (void)npu_soc_npu_irq_dispatch(&device.soc,
                                   NPU_SOC_MACHINE_EXTERNAL_CAUSE);
}

void *memset(void *destination, int value, size_t bytes)
{
    uint8_t *output = (uint8_t *)destination;
    size_t index;
    for (index = 0u; index < bytes; ++index) output[index] = (uint8_t)value;
    return destination;
}

int *__errno(void) { return &qwen25_errno; }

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

static uint64_t cycle_counter(void)
{
    uint64_t value;
    __asm__ volatile ("rdcycle %0" : "=r"(value));
    return value;
}

#ifndef QWEN25_SOC_INTERACTIVE
static const qwen25_oracle_text_record_t *oracle_text_record(uint32_t token)
{
    uint32_t first = 0u;
    uint32_t count = QWEN25_ORACLE_TEXT_RECORD_COUNT;
    while (count != 0u) {
        uint32_t step = count / 2u;
        uint32_t middle = first + step;
        uint32_t candidate = qwen25_oracle_text_records[middle].token_id;
        if (candidate < token) {
            first = middle + 1u;
            count -= step + 1u;
        } else {
            count = step;
        }
    }
    if (first < QWEN25_ORACLE_TEXT_RECORD_COUNT &&
        qwen25_oracle_text_records[first].token_id == token) {
        return &qwen25_oracle_text_records[first];
    }
    return (const qwen25_oracle_text_record_t *)0;
}
#endif

#ifdef QWEN25_SOC_INTERACTIVE
static int token_uart_byte(void *context, uint8_t byte)
{
    (void)context;
    (void)uart_write((UART_TypeDef *)(uintptr_t)UART0_BASE, byte);
    return 0;
}
#endif

static void flush_pending_uart(qwen25_device_t *current, uint32_t npu_inflight)
{
#ifdef QWEN25_SOC_INTERACTIVE
    if (current->pending_uart_valid == 0u) return;
    if (current->token_bytes.records != NULL) {
        npu_token_uart_event_t event = {
            current->pending_uart_turn, current->pending_uart_index,
            current->pending_uart_token, current->pending_uart_context_length,
            npu_inflight != 0u ? 1u : 0u, current->pending_uart_program_cycles
        };
        if (npu_token_uart_emit(&current->token_bytes, &event,
                                token_uart_byte, NULL) != 0) {
            current->token_text_error = 1u;
            puts_uart("SOC_QWEN25_CHAT_FAIL reason=token_byte_table token=");
            put_u64(current->pending_uart_token);
            puts_uart("\n");
        }
        current->pending_uart_valid = 0u;
        current->pending_uart_perf_valid = 0u;
        return;
    }
    /* 旧JSON tokenizer包仅保留host解码诊断，不计入UART文字性能验收。 */
    puts_uart("SOC_QWEN25_CHAT_TOKEN turn=");
    put_u64(current->pending_uart_turn);
    puts_uart(" index=");
    put_u64(current->pending_uart_index);
    puts_uart(" token=");
    put_u64(current->pending_uart_token);
    puts_uart(" context=");
    put_u64(current->pending_uart_context_length);
    puts_uart(" program_cycles=");
    put_u64(current->pending_uart_program_cycles);
    puts_uart(" overlapped_with_npu=");
    put_u64(npu_inflight != 0u ? 1u : 0u);
    puts_uart("\n");
    current->pending_uart_valid = 0u;
    current->pending_uart_perf_valid = 0u;
#else
    const qwen25_oracle_text_record_t *text;
    uint32_t byte;
    if (current->pending_uart_valid == 0u) return;
    if (current->pending_uart_perf_valid == 0u) current->oracle_mismatch = 1u;
    text = oracle_text_record(current->pending_uart_token);
    if (text != (const qwen25_oracle_text_record_t *)0) {
        for (byte = 0u; byte < text->byte_count; ++byte) {
            (void)uart_write(
                (UART_TypeDef *)(uintptr_t)UART0_BASE,
                qwen25_oracle_text_bytes[text->byte_offset + byte]);
        }
    }
    /* OSC 777 is a simulation telemetry sideband on the same UART wire.  The
     * Verilator terminal consumes it without rendering it, and timestamps the
     * last preceding visible byte.  A physical terminal that supports OSC
     * likewise keeps the control record out of the answer text. */
    puts_uart("\033]777;Q25;");
    put_u64(current->pending_uart_turn);
    puts_uart(";");
    put_u64(current->pending_uart_index);
    puts_uart(";");
    put_u64(current->pending_uart_token);
    puts_uart(";");
    put_u64(current->pending_uart_expected);
    puts_uart(";");
    put_u64(current->pending_uart_compare_mode);
    puts_uart(";");
    put_u64(npu_inflight != 0u ? 1u : 0u);
    puts_uart(";");
    put_u64(text != (const qwen25_oracle_text_record_t *)0
                ? text->byte_count : 0u);
    puts_uart(";");
    put_u64(current->pending_uart_context_length);
    puts_uart(";");
    put_u64(current->pending_uart_program_cycles);
    puts_uart("\a");
    current->pending_uart_valid = 0u;
    current->pending_uart_perf_valid = 0u;
#endif
}

#ifndef QWEN25_SOC_INTERACTIVE
static uint32_t package_load_u32(const uint8_t *source)
{
    return (uint32_t)source[0] | ((uint32_t)source[1] << 8u) |
           ((uint32_t)source[2] << 16u) | ((uint32_t)source[3] << 24u);
}

static uint64_t package_load_u64(const uint8_t *source)
{
    uint64_t value = 0u;
    uint32_t byte;
    for (byte = 0u; byte < 8u; ++byte) {
        value |= (uint64_t)source[byte] << (byte * 8u);
    }
    return value;
}

static uint32_t package_range_valid(uint64_t offset, uint64_t bytes,
                                    uint64_t total)
{
    return offset <= total && bytes <= total - offset;
}
#endif

static void fail(uint32_t step, uint32_t result)
{
#ifdef QWEN25_SOC_INTERACTIVE
    puts_uart("SOC_QWEN25_CHAT_FAIL step=");
#else
    puts_uart("SOC_QWEN25_FULL_FAIL step=");
#endif
    put_u64(step);
    puts_uart(" rc=");
    put_u64(result);
    puts_uart("\n");
    for (;;) __asm__ volatile ("wfi");
}

void npu_smoke_trap(uint64_t cause, uint64_t pc)
{
    if (npu_soc_npu_irq_dispatch(&device.soc, cause) == NPU_DRV_OK) return;
    (void)pc;
    fail(UINT32_C(9000), (uint32_t)cause);
}

static uint32_t configure_session(
    void *raw, uint64_t package_physical,
    const qwen25_full_package_header_t *package)
{
    qwen25_device_t *current = (qwen25_device_t *)raw;
    npu_drv_global_address_config_t addresses = {{0u}, {0u}, 0u, 0u};
    uint64_t offsets[6];
    uint32_t index;
    int result;

    offsets[0] = 0u;
    offsets[1] = package->embedding_offset;
    offsets[2] = package->weights_offset;
    offsets[3] = package->constants_offset;
    offsets[4] = package->initial_kv_offset;
    offsets[5] = package->tokenizer_offset;
    if (package_physical != QWEN25_PACKAGE_BASE ||
        package->embedding_offset >= package->weights_offset ||
        package->weights_offset >= package->constants_offset ||
        package->constants_offset >= package->tokenizer_offset ||
        package->tokenizer_offset >= package->initial_kv_offset ||
        package->total_bytes <= package->initial_kv_offset) {
        return 1u;
    }
#ifdef QWEN25_SOC_INTERACTIVE
    {
        const uint8_t *text_table = (const uint8_t *)(uintptr_t)(
            package_physical + package->tokenizer_offset);
        current->token_text_error = 0u;
        int loaded = npu_token_bytes_init(&current->token_bytes, text_table,
            package->initial_kv_offset - package->tokenizer_offset,
            package->vocabulary_size);
        /* 带新magic的损坏表必须报错；无表旧包明确保留诊断兼容模式。 */
        if (loaded != 0 && *(const uint64_t *)(const void *)text_table ==
                UINT64_C(0x00314b4f5455504e)) return 1u;
    }
#endif
    addresses.gaddr_bases[1] = package_physical + offsets[1];
    addresses.gaddr_bases[2] = package_physical + offsets[2];
    addresses.gaddr_bases[3] = package_physical + offsets[3];
    addresses.gaddr_bases[4] = package_physical + offsets[4];
    /* Q25FUL1 calls selector 5 ``tokenizer`` because its parameter image is
     * placed there.  Q25FUL2 keeps that header field for ABI compatibility,
     * but roots the 16 MiB-windowed selector at ``constants``.  Immutable
     * MQR4 profiles/states and the KV ring then share one SET_KV_WINDOW
     * address space; the compiler accounts for the tokenizer gap before the
     * ring instead of accidentally reading the zero-filled KV artifact as a
     * parameter record. */
    addresses.gaddr_bases[5] =
        package->magic == QWEN25_FULL_REUSABLE_PACKAGE_MAGIC
            ? package_physical + offsets[3]
            : package_physical + offsets[5];
    for (index = 1u; index <= 5u; ++index) {
        uint64_t stop;
        if (index == 1u) stop = offsets[2];
        else if (index == 2u) stop = offsets[3];
        else if (index == 3u) stop = offsets[5];
        else if (index == 4u) stop = package->total_bytes;
        else stop = offsets[4];
        uint64_t span;
        if (stop <= offsets[index]) return 1u;
        span = stop - offsets[index];
        if (package->magic == QWEN25_FULL_REUSABLE_PACKAGE_MAGIC && index == 5u) {
            /* Selector 5 is rooted at constants for Q25FUL2.  Its region
             * guard covers the immutable constants through the end of the
             * shared KV artifact; individual AREFs remain window-relative. */
            span = package->total_bytes - offsets[3];
        }
        /* AREF28 carries a 24-bit offset.  Weight/KV SET_WINDOW commands
         * advance the effective base between 16 MiB windows, while indexed
         * DMA operations (notably embedding gather) may legally reach beyond
         * the first window under the package-wide AXI range guard.  The
         * driver field describes one encoded address window, not the complete
         * backing object. */
        addresses.region_bytes[index] =
            span < QWEN25_GADDR_WINDOW_BYTES
                ? (uint32_t)span : QWEN25_GADDR_WINDOW_BYTES;
    }
    addresses.m_axi_addr_base = package_physical;
    addresses.m_axi_addr_limit = package_physical + package->total_bytes - 8u;
    result = npu_drv_soft_reset_wait(&current->driver, QWEN25_POLL_LIMIT);
    if (result != NPU_DRV_OK) return 1u;
    result = npu_drv_configure_global_addresses(&current->driver, &addresses);
    if (result != NPU_DRV_OK) return 1u;
    result = npu_drv_set_base(&current->driver, NPU_DRV_REG_PARAM_L1_BASE,
                              QWEN25_PARAM_L1_BASE);
    if (result != NPU_DRV_OK) return 1u;
    result = npu_drv_set_base(&current->driver, NPU_DRV_REG_PARAM_L1_LIMIT,
                              QWEN25_PARAM_L1_LIMIT);
    if (result != NPU_DRV_OK) return 1u;
    result = npu_drv_start(&current->driver);
    return result == NPU_DRV_OK ? 0u : 1u;
}

static uint32_t enter_host_access(qwen25_device_t *current)
{
    int result;
    if (current->host_access != 0u) return 0u;
    result = npu_drv_stop(&current->driver);
    if (result != NPU_DRV_OK) return 1u;
    result = npu_drv_l1_host_access_enable(&current->driver, 1u);
    if (result != NPU_DRV_OK) return 1u;
    current->host_access = 1u;
    return 0u;
}

static uint32_t write_l1_u32(void *raw, uint32_t address, uint32_t value)
{
    qwen25_device_t *current = (qwen25_device_t *)raw;
    uint64_t word;
    uint32_t aligned = address & ~UINT32_C(7);
    if ((address & 3u) != 0u || enter_host_access(current) != 0u ||
        npu_drv_l1_read64(&current->driver, aligned, &word) != NPU_DRV_OK) return 1u;
    if ((address & 4u) == 0u) word = (word & UINT64_C(0xffffffff00000000)) | value;
    else word = (word & UINT64_C(0x00000000ffffffff)) | ((uint64_t)value << 32u);
    return npu_drv_l1_write64(&current->driver, aligned, word) == NPU_DRV_OK ? 0u : 1u;
}

static uint32_t set_program_context(void *raw, uint32_t position,
                                    uint32_t valid_tokens)
{
    qwen25_device_t *current = (qwen25_device_t *)raw;
    return npu_drv_program_context_set(
               &current->driver, position, valid_tokens) == NPU_DRV_OK
               ? 0u : 1u;
}

static uint32_t launch_and_wait(void *raw, uint64_t command_address,
                                uint32_t command_count, uint64_t *cycles)
{
    qwen25_device_t *current = (qwen25_device_t *)raw;
    npu_drv_program_status_t status = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t ticket;
    uint64_t started;
    int result;
    if (current->host_access != 0u) {
        result = npu_drv_l1_host_access_enable(&current->driver, 0u);
        if (result != NPU_DRV_OK) return 1u;
        current->host_access = 0u;
        result = npu_drv_start(&current->driver);
        if (result != NPU_DRV_OK) return 1u;
    }
    result = npu_soc_npu_irq_arm(&current->soc, &ticket);
    if (result != NPU_DRV_OK) return 1u;
    started = cycle_counter();
    result = npu_drv_program_launch(&current->driver, command_address, command_count);
    if (result != NPU_DRV_OK) return 1u;
    /* The preceding token is already known, while this token's NPU program
     * has just started.  Emit it here so UART polling overlaps the accelerator
     * instead of extending the steady-state token interval. */
    flush_pending_uart(current, 1u);
    /* DONE is sticky and may describe an early drained prefix.  Keep the
     * wait in the interrupt helper so WFI leaves the NPU/DDR pipeline free to
     * drain; a tight post-IRQ MMIO loop can itself starve that path. */
    result = npu_soc_npu_irq_wait_program_count(
        &current->soc, ticket, command_count, &status);
    *cycles = cycle_counter() - started;
    /* The NPU counters are cumulative across launches.  Do not compare the
     * submitted total with this launch's command_count: after the first
     * position the total is expected to be larger.  The IRQ wait helper has
     * already checked this launch's baseline+command_count target. */
    if (result != NPU_DRV_OK || status.error != 0u ||
        status.completed_count != status.submitted_count) {
        puts_uart("SOC_QWEN25_PROGRAM_FAIL address=");
        put_u64(command_address);
        puts_uart(" commands=");
        put_u64(command_count);
        puts_uart(" driver_rc=");
        put_u64((uint32_t)result);
        puts_uart(" raw=");
        put_u64(status.raw);
        puts_uart(" error_status=");
        put_u64(status.error_status);
        puts_uart(" submitted=");
        put_u64(status.submitted_count);
        puts_uart(" completed=");
        put_u64(status.completed_count);
        puts_uart("\n");
        return 1u;
    }
#ifdef QWEN25_SOC_INTERACTIVE
    if (current->token_text_error != 0u) return 1u;
#endif
    current->program_count++;
    return npu_drv_program_clear(&current->driver) == NPU_DRV_OK ? 0u : 1u;
}

static uint32_t read_l1_u32(void *raw, uint32_t address, uint32_t *value)
{
    qwen25_device_t *current = (qwen25_device_t *)raw;
    uint64_t word;
    if ((address & 3u) != 0u || enter_host_access(current) != 0u ||
        npu_drv_l1_read64(&current->driver, address & ~UINT32_C(7), &word) !=
            NPU_DRV_OK) return 1u;
    *value = (address & 4u) == 0u ? (uint32_t)word : (uint32_t)(word >> 32u);
    return 0u;
}

static uint32_t read_pe_counters(void *raw, qwen25_full_pe_counters_t *value)
{
    (void)raw;
    /* PE telemetry is simulation-only and is sampled at UART phase markers
     * by tb_npu_rv64_soc_chat.  Keep the portable runtime counter monotonic. */
    value->active_cycles = 0u;
    value->issued_slots = 0u;
    value->occupied_slots = 0u;
    return 0u;
}

static void uart_token(void *raw, uint32_t turn, uint32_t index, uint32_t token)
{
    qwen25_device_t *current = (qwen25_device_t *)raw;
#ifndef QWEN25_SOC_INTERACTIVE
    if (current->oracle_armed == 0u || turn != current->expected_turn ||
        index != current->expected_index) {
        current->oracle_mismatch = 1u;
    } else if (current->comparison_mode == 1u && token != current->expected_token) {
        current->oracle_mismatch = 1u;
    } else if (current->comparison_mode == 2u) {
        uint32_t allowed = 0u;
        uint32_t slot;
        for (slot = 0u; slot < current->allowed_token_count; ++slot) {
            if (token == current->allowed_tokens[slot]) allowed = 1u;
        }
        if (allowed == 0u) current->oracle_mismatch = 1u;
    }
#endif
    /* Validation is immediate; only the UART transfer is deferred.  The next
     * launch flushes this one-entry queue while NPU execution is in flight.
     * A turn-ending token is explicitly flushed before its summary. */
    if (current->pending_uart_valid != 0u) flush_pending_uart(current, 0u);
    current->pending_uart_turn = turn;
    current->pending_uart_index = index;
    current->pending_uart_token = token;
#ifdef QWEN25_SOC_INTERACTIVE
    current->pending_uart_expected = token;
    current->pending_uart_compare_mode = 0u;
#else
    current->pending_uart_expected = current->expected_token;
    current->pending_uart_compare_mode = current->comparison_mode;
#endif
    current->pending_uart_perf_valid = 0u;
    current->pending_uart_valid = 1u;
}

#ifndef QWEN25_SOC_INTERACTIVE
static uint32_t is_eos(const qwen25_oracle_turn_t *oracle, uint32_t token)
{
    uint32_t index;
    for (index = 0u; index < oracle->eos_token_count; ++index) {
        if (token == oracle->eos_tokens[index]) return 1u;
    }
    return 0u;
}
#endif

#ifndef QWEN25_SOC_INTERACTIVE
static void phase_end(uint32_t turn, const char *phase, uint64_t wall_cycles,
                      uint64_t program_cycles, uint32_t programs,
                      const qwen25_full_session_t *session)
{
    puts_uart("SOC_QWEN25_FULL_PHASE_END turn=");
    put_u64(turn);
    puts_uart(" phase=");
    puts_uart(phase);
    puts_uart(" wall_cycles=");
    put_u64(wall_cycles);
    puts_uart(" program_cycles=");
    put_u64(program_cycles);
    puts_uart(" programs=");
    put_u64(programs);
    puts_uart(" retained_context=");
    put_u64(session->absolute_position);
    puts_uart(" kv_length=");
    put_u64(session->retained_token_count);
    puts_uart(" retained_first=");
    put_u64(session->retained_first_position);
    puts_uart("\n");
}
#endif

static void token_perf(qwen25_device_t *current, uint32_t turn, uint32_t index,
                       uint32_t context_length, uint64_t program_cycles)
{
    if (current->pending_uart_valid == 0u ||
        current->pending_uart_turn != turn ||
        current->pending_uart_index != index) {
        current->oracle_mismatch = 1u;
        return;
    }
    current->pending_uart_context_length = context_length;
    current->pending_uart_program_cycles = program_cycles;
    current->pending_uart_perf_valid = 1u;
}

#ifndef QWEN25_SOC_INTERACTIVE
static uint32_t numeric_package_has_layer_diagnostic(
    const qwen25_full_session_t *session)
{
    const uint64_t offset = session->package.position_table_offset +
                            session->package.position_record_bytes;
    if (!package_range_valid(offset, QWEN25_NUMERIC_DEBUG_HEADER_BYTES,
                             session->package.commands_offset)) {
        return 0u;
    }
    return package_load_u64(session->package_bytes + offset) ==
               QWEN25_NUMERIC_DEBUG_MAGIC &&
           package_load_u32(session->package_bytes + offset + 8u) ==
               QWEN25_NUMERIC_DEBUG_VERSION;
}

/* Execute the one-position numerical image at compiler-emitted layer
 * boundaries and compare every INT16 residual value with the CModel image.
 * This is a diagnostic path: repeated program stops and host L1 reads are not
 * used for the final throughput result. */
static uint32_t run_numeric_layer_diagnostic(qwen25_full_session_t *session,
                                             uint32_t input_token,
                                             uint32_t *output_token)
{
    const uint8_t *package = session->package_bytes;
    const qwen25_full_package_header_t *header = &session->package;
    const uint64_t record_offset = header->position_table_offset;
    const uint64_t debug_offset = record_offset + header->position_record_bytes;
    const uint8_t *record;
    const uint8_t *debug;
    uint64_t command_offset;
    uint64_t checkpoints_offset;
    uint64_t expected_offset;
    uint64_t expected_bytes;
    uint64_t probes_offset;
    uint64_t maximum_cycles;
    uint64_t total_cycles = 0u;
    uint32_t command_count;
    uint32_t layer_count;
    uint32_t hidden_size;
    uint32_t element_bytes;
    uint32_t probe_count;
    uint32_t command_start = 0u;
    uint32_t previous_checkpoint = 0u;
    uint32_t layer;
    uint32_t token;

    if (!package_range_valid(record_offset, header->position_record_bytes,
                             header->total_bytes) ||
        !package_range_valid(debug_offset, QWEN25_NUMERIC_DEBUG_HEADER_BYTES,
                             header->commands_offset)) {
        return QWEN25_FULL_EPACKAGE;
    }
    record = package + record_offset;
    debug = package + debug_offset;
    command_offset = package_load_u64(record + 8u);
    command_count = package_load_u32(record + 16u);
    maximum_cycles = package_load_u64(record + 24u);
    layer_count = package_load_u32(debug + 16u);
    hidden_size = package_load_u32(debug + 20u);
    element_bytes = package_load_u32(debug + 24u);
    probe_count = package_load_u32(debug + 28u);
    checkpoints_offset = package_load_u64(debug + 32u);
    expected_offset = package_load_u64(debug + 40u);
    expected_bytes = package_load_u64(debug + 48u);
    probes_offset = package_load_u64(debug + 56u);
    if (package_load_u64(debug) != QWEN25_NUMERIC_DEBUG_MAGIC ||
        package_load_u32(debug + 8u) != QWEN25_NUMERIC_DEBUG_VERSION ||
        package_load_u32(debug + 12u) != QWEN25_NUMERIC_DEBUG_HEADER_BYTES ||
        layer_count != header->layer_count || layer_count == 0u ||
        hidden_size == 0u || (hidden_size & 1u) != 0u || element_bytes != 2u ||
        probe_count > 1u ||
        expected_bytes != (uint64_t)layer_count * hidden_size * element_bytes ||
        command_offset != header->commands_offset || command_count == 0u ||
        !package_range_valid(checkpoints_offset, (uint64_t)layer_count * 4u,
                             header->commands_offset) ||
        !package_range_valid(expected_offset, expected_bytes,
                             header->commands_offset) ||
        (probe_count != 0u &&
         !package_range_valid(probes_offset, 32u, header->commands_offset))) {
        return QWEN25_FULL_EPACKAGE;
    }
    if (session->platform.write_l1_u32(session->platform.context,
                                       header->input_token_l1,
                                       input_token) != 0u) {
        return QWEN25_FULL_EDEVICE;
    }
    {
        uint32_t readback = 0u;
        if (session->platform.read_l1_u32(session->platform.context,
                                          header->input_token_l1,
                                          &readback) != 0u ||
            readback != input_token) {
            puts_uart("SOC_QWEN25_NUMERIC_INPUT_FAIL expected=");
            put_u64(input_token);
            puts_uart(" actual=");
            put_u64(readback);
            puts_uart(" l1_address=");
            put_u64(header->input_token_l1);
            puts_uart("\n");
            return QWEN25_FULL_EDEVICE;
        }
        puts_uart("SOC_QWEN25_NUMERIC_INPUT_PASS token=");
        put_u64(readback);
        puts_uart(" l1_address=");
        put_u64(header->input_token_l1);
        puts_uart("\n");
    }
    if (probe_count != 0u) {
        const uint8_t *probe = package + probes_offset;
        uint32_t command_end = package_load_u32(probe);
        uint32_t l1_address = package_load_u32(probe + 4u);
        uint32_t byte_count = package_load_u32(probe + 8u);
        uint64_t probe_expected_offset = package_load_u64(probe + 16u);
        uint64_t segment_cycles = 0u;
        uint32_t word;
        if (command_end == 0u || command_end > command_count ||
            byte_count == 0u || (byte_count & 3u) != 0u ||
            (l1_address & 3u) != 0u ||
            (uint64_t)l1_address + byte_count > 1024u * 1024u ||
            !package_range_valid(probe_expected_offset, byte_count,
                                 header->commands_offset) ||
            session->platform.launch_and_wait(
                session->platform.context,
                session->package_physical + command_offset,
                command_end, &segment_cycles) != 0u) {
            return QWEN25_FULL_EDEVICE;
        }
        total_cycles += segment_cycles;
        for (word = 0u; word < byte_count / 4u; ++word) {
            uint32_t actual;
            uint32_t expected = package_load_u32(
                package + probe_expected_offset + (uint64_t)word * 4u);
            if (session->platform.read_l1_u32(
                    session->platform.context, l1_address + word * 4u,
                    &actual) != 0u) {
                return QWEN25_FULL_EDEVICE;
            }
            if (actual != expected) {
                puts_uart("SOC_QWEN25_NUMERIC_PROBE_FAIL command_end=");
                put_u64(command_end);
                puts_uart(" l1_address=");
                put_u64(l1_address + word * 4u);
                puts_uart(" word=");
                put_u64(word);
                puts_uart(" expected=");
                put_u64(expected);
                puts_uart(" actual=");
                put_u64(actual);
                puts_uart(" program_cycles=");
                put_u64(total_cycles);
                puts_uart("\n");
                return QWEN25_FULL_ETOKEN;
            }
        }
        puts_uart("SOC_QWEN25_NUMERIC_PROBE_PASS command_end=");
        put_u64(command_end);
        puts_uart(" l1_address=");
        put_u64(l1_address);
        puts_uart(" bytes=");
        put_u64(byte_count);
        puts_uart(" program_cycles=");
        put_u64(total_cycles);
        puts_uart("\n");
        command_start = command_end;
    }
    for (layer = 0u; layer < layer_count; ++layer) {
        uint32_t checkpoint = package_load_u32(
            package + checkpoints_offset + (uint64_t)layer * 4u);
        uint32_t command_end = checkpoint + 1u;
        uint32_t skipped_rearms = 0u;
        uint64_t segment_cycles = 0u;
        uint32_t word;
        if (checkpoint >= command_count ||
            (layer != 0u && checkpoint <= previous_checkpoint)) {
            return QWEN25_FULL_EPACKAGE;
        }
        /* PROGRAM_CLEAR resets the Event table between diagnostic segments.
         * A normal unsplit program needs the compiler-emitted leading
         * EVENT_REARM barrier, while a freshly cleared table is already free.
         * Skip only the contiguous barrier at this artificial segment edge;
         * keep all later rearm operations in the layer unchanged. */
        while (command_start < command_end &&
               (package[command_offset + (uint64_t)command_start * 16u + 15u]
                    >> 2u) == QWEN25_INLINE_EVENT_REARM_OPCODE) {
            ++command_start;
            ++skipped_rearms;
        }
        if (command_end <= command_start ||
            session->platform.launch_and_wait(
                session->platform.context,
                session->package_physical + command_offset +
                    (uint64_t)command_start * 16u,
                command_end - command_start, &segment_cycles) != 0u) {
            return QWEN25_FULL_EDEVICE;
        }
        total_cycles += segment_cycles;
        for (word = 0u; word < (hidden_size + 1u) / 2u; ++word) {
            uint32_t actual;
            uint32_t expected = package_load_u32(
                package + expected_offset +
                ((uint64_t)layer * hidden_size * 2u) + (uint64_t)word * 4u);
            if (session->platform.read_l1_u32(
                    session->platform.context,
                    QWEN25_NUMERIC_LAYER_OUTPUT_L1 + word * 4u,
                    &actual) != 0u) {
                return QWEN25_FULL_EDEVICE;
            }
            if (actual != expected) {
                puts_uart("SOC_QWEN25_NUMERIC_LAYER_FAIL layer=");
                put_u64(layer);
                puts_uart(" command_end=");
                put_u64(command_end);
                puts_uart(" word=");
                put_u64(word);
                puts_uart(" expected=");
                put_u64(expected);
                puts_uart(" actual=");
                put_u64(actual);
                puts_uart(" program_cycles=");
                put_u64(total_cycles);
                puts_uart("\n");
                return QWEN25_FULL_ETOKEN;
            }
        }
        puts_uart("SOC_QWEN25_NUMERIC_LAYER_PASS layer=");
        put_u64(layer);
        puts_uart(" command_end=");
        put_u64(command_end);
        puts_uart(" skipped_rearms=");
        put_u64(skipped_rearms);
        puts_uart(" segment_cycles=");
        put_u64(segment_cycles);
        puts_uart(" program_cycles=");
        put_u64(total_cycles);
        puts_uart("\n");
        previous_checkpoint = checkpoint;
        command_start = command_end;
    }
    if (command_start < command_count) {
        uint64_t segment_cycles = 0u;
        uint32_t skipped_rearms = 0u;
        /* The final RMSNorm/LM-head/argmax range is another artificial
         * PROGRAM_CLEAR boundary.  Its compiler-emitted EVENT_REARM prefix
         * belongs to the preceding continuous program generation and is
         * invalid after the diagnostic clear, exactly like the prefixes at
         * the 23 earlier layer boundaries. */
        while (command_start < command_count &&
               (package[command_offset + (uint64_t)command_start * 16u + 15u]
                    >> 2u) == QWEN25_INLINE_EVENT_REARM_OPCODE) {
            ++command_start;
            ++skipped_rearms;
        }
        if (command_start == command_count) return QWEN25_FULL_EPACKAGE;
        if (session->platform.launch_and_wait(
                session->platform.context,
                session->package_physical + command_offset +
                    (uint64_t)command_start * 16u,
                command_count - command_start, &segment_cycles) != 0u) {
            return QWEN25_FULL_EDEVICE;
        }
        total_cycles += segment_cycles;
        puts_uart("SOC_QWEN25_NUMERIC_TAIL_PASS command_start=");
        put_u64(command_start);
        puts_uart(" skipped_rearms=");
        put_u64(skipped_rearms);
        puts_uart(" segment_cycles=");
        put_u64(segment_cycles);
        puts_uart(" program_cycles=");
        put_u64(total_cycles);
        puts_uart("\n");
    }
    if (total_cycles > maximum_cycles ||
        session->platform.read_l1_u32(session->platform.context,
                                      header->output_token_l1,
                                      &token) != 0u) {
        return total_cycles > maximum_cycles
                   ? QWEN25_FULL_ECYCLES : QWEN25_FULL_EDEVICE;
    }
    if (token >= header->vocabulary_size) return QWEN25_FULL_ETOKEN;
    session->absolute_position++;
    session->retained_token_count++;
    session->next_kv_write_slot =
        session->absolute_position % header->kv_capacity_tokens;
    session->total_cycles += total_cycles;
    session->turn_cycles += total_cycles;
    session->platform.uart_token(session->platform.context, session->turn_index,
                                 session->turn_token_index, token);
    session->turn_token_index++;
    *output_token = token;
    return QWEN25_FULL_OK;
}
#endif

#ifdef QWEN25_SOC_INTERACTIVE

#define QWEN25_CHAT_EOS_TOKEN UINT32_C(151645)
#define QWEN25_CHAT_MAX_NEW_TOKENS UINT32_C(4096)

static uint8_t uart_read_nonspace(void)
{
    uint8_t value;
    do {
        value = uart_read((UART_TypeDef *)(uintptr_t)UART0_BASE);
    } while (value == (uint8_t)' ' || value == (uint8_t)'\n' ||
             value == (uint8_t)'\r' || value == (uint8_t)'\t');
    return value;
}

static uint32_t uart_read_u32(uint32_t *value)
{
    uint8_t input = uart_read_nonspace();
    uint32_t parsed = 0u;
    uint32_t digits = 0u;
    while (input >= (uint8_t)'0' && input <= (uint8_t)'9') {
        uint32_t digit = (uint32_t)(input - (uint8_t)'0');
        if (parsed > (UINT32_MAX - digit) / 10u) return 1u;
        parsed = parsed * 10u + digit;
        digits++;
        input = uart_read((UART_TypeDef *)(uintptr_t)UART0_BASE);
    }
    if (digits == 0u || (input != (uint8_t)' ' && input != (uint8_t)'\n' &&
                         input != (uint8_t)'\r' && input != (uint8_t)'\t')) {
        return 1u;
    }
    *value = parsed;
    return 0u;
}

static void interactive_ready(const qwen25_full_session_t *session)
{
    puts_uart("SOC_QWEN25_CHAT_READY position_count=");
    put_u64(session->reusable_context != 0u
                ? session->package.kv_capacity_tokens
                : session->package.position_count);
    puts_uart(" retained_context=");
    put_u64(session->absolute_position);
    puts_uart(" kv_capacity=");
    put_u64(session->package.kv_capacity_tokens);
    puts_uart(" uart_text=");
    put_u64(device.token_bytes.records != NULL ? 1u : 0u);
    puts_uart("\n");
}

static uint32_t interactive_session_init(qwen25_full_session_t *session,
                                         const void *package,
                                         qwen25_full_platform_t *platform)
{
    device.pending_uart_valid = 0u;
    device.pending_uart_perf_valid = 0u;
    device.oracle_mismatch = 0u;
    return qwen25_full_session_init(
        session, package, QWEN25_PACKAGE_BASE, platform);
}

int main(void)
{
    const void *package = (const void *)(uintptr_t)QWEN25_PACKAGE_BASE;
    qwen25_full_platform_t platform;
    qwen25_full_session_t session;
    qwen25_rep_guard_t rep_guard;
    uint32_t result;

#ifndef QWEN25_CHAT_REP_GUARD_WINDOW
#define QWEN25_CHAT_REP_GUARD_WINDOW UINT32_C(0)
#endif
#ifndef QWEN25_CHAT_REP_GUARD_MAX_REPEAT
#define QWEN25_CHAT_REP_GUARD_MAX_REPEAT QWEN25_REP_GUARD_DEFAULT_MAX_REPEAT
#endif
    qwen25_rep_guard_init(&rep_guard, QWEN25_CHAT_REP_GUARD_WINDOW,
                          QWEN25_CHAT_REP_GUARD_MAX_REPEAT);

    (void)uart_init((UART_TypeDef *)(uintptr_t)UART0_BASE, 12500000u);
    npu_soc_platform_init(&device.soc, &device.driver, QWEN25_POLL_LIMIT);
    result = (uint32_t)npu_soc_npu_irq_enable(&device.soc, &device.driver);
    if (result != NPU_DRV_OK) fail(1u, result);
    platform.configure_session = configure_session;
    platform.write_l1_u32 = write_l1_u32;
    platform.set_program_context = set_program_context;
    platform.launch_and_wait = launch_and_wait;
    platform.read_l1_u32 = read_l1_u32;
    platform.read_pe_counters = read_pe_counters;
    platform.uart_token = uart_token;
    platform.context = &device;
    result = interactive_session_init(&session, package, &platform);
    if (result != QWEN25_FULL_OK) fail(2u, result);

    for (;;) {
        uint8_t command;
        interactive_ready(&session);
        command = uart_read_nonspace();
        if (command == (uint8_t)'X') {
            puts_uart("SOC_QWEN25_CHAT_EXIT\n");
            return 0;
        }
        if (command == (uint8_t)'C') {
            result = interactive_session_init(&session, package, &platform);
            if (result != QWEN25_FULL_OK) fail(3u, result);
            qwen25_rep_guard_reset_turn(&rep_guard);
            puts_uart("SOC_QWEN25_CHAT_CLEARED\n");
            continue;
        }
        if (command == (uint8_t)'R') {
            uint32_t window = 0u;
            uint32_t max_repeat = 0u;
            if (uart_read_u32(&window) != 0u ||
                uart_read_u32(&max_repeat) != 0u) {
                fail(19u, QWEN25_FULL_EINVAL);
            }
            qwen25_rep_guard_init(&rep_guard, window, max_repeat);
            puts_uart("SOC_QWEN25_CHAT_REP_GUARD_SET window=");
            put_u64(rep_guard.window);
            puts_uart(" max_repeat=");
            put_u64(rep_guard.max_repeat);
            puts_uart("\n");
            continue;
        }
        if (command == (uint8_t)'T') {
            uint32_t input_count;
            uint32_t maximum_new_tokens;
            uint32_t output = 0u;
            uint32_t generated = 0u;
            uint32_t index;
            uint32_t buffered_count = 0u;
            uint32_t cache_result = 0u;
            uint32_t buffered_tokens[64];
            uint32_t context_limit = qwen25_full_context_limit(&session);
            uint64_t turn_started;

            if (uart_read_u32(&input_count) != 0u ||
                uart_read_u32(&maximum_new_tokens) != 0u ||
                input_count == 0u ||
                maximum_new_tokens == 0u ||
                maximum_new_tokens > QWEN25_CHAT_MAX_NEW_TOKENS ||
                input_count > context_limit ||
                session.absolute_position > context_limit ||
                input_count > context_limit -
                                  session.absolute_position ||
                maximum_new_tokens - 1u >
                    context_limit -
                        session.absolute_position - input_count) {
                fail(10u, QWEN25_FULL_EPOSITION);
            }
            result = qwen25_full_begin_turn(&session);
            if (result != QWEN25_FULL_OK) fail(11u, result);
            qwen25_rep_guard_reset_turn(&rep_guard);
            turn_started = cycle_counter();
            puts_uart("SOC_QWEN25_CHAT_TURN_BEGIN turn=");
            put_u64(session.turn_index);
            puts_uart(" input_tokens=");
            put_u64(input_count);
            puts_uart(" retained_before=");
            put_u64(session.absolute_position);
            puts_uart("\n");

            /* Fixed-prefix packages may consume the exact cached prompt and
             * return its precomputed first token without replaying those
             * positions.  Other inputs retain the normal streaming prefill. */
            if (input_count <= 64u &&
                input_count == session.prefill_token_count) {
                for (index = 0u; index < input_count; ++index) {
                    puts_uart("SOC_QWEN25_CHAT_INPUT_READY index=");
                    put_u64(index);
                    puts_uart("\n");
                    if (uart_read_u32(&buffered_tokens[index]) != 0u ||
                        buffered_tokens[index] >= session.package.vocabulary_size) {
                        fail(12u, QWEN25_FULL_ETOKEN);
                    }
                }
                buffered_count = input_count;
                cache_result = qwen25_full_try_cached_prefill(
                    &session, buffered_tokens, input_count, &output);
                if (cache_result > 1u) fail(13u, cache_result);
                if (cache_result == 1u) {
                    puts_uart("SOC_QWEN25_CHAT_PREFILL_CACHE_HIT tokens=");
                    put_u64(input_count);
                    puts_uart(" next_token=");
                    put_u64(output);
                    puts_uart("\n");
                    token_perf(&device, session.turn_index, 0u,
                               session.absolute_position, 0u);
                    generated = 1u;
                }
            }

            if (cache_result == 0u) {
                for (index = 0u; index < input_count; ++index) {
                    uint32_t input_token;
                    uint64_t program_started;
                    if (index < buffered_count) {
                        input_token = buffered_tokens[index];
                    } else {
                        puts_uart("SOC_QWEN25_CHAT_INPUT_READY index=");
                        put_u64(index);
                        puts_uart("\n");
                        if (uart_read_u32(&input_token) != 0u ||
                            input_token >= session.package.vocabulary_size) {
                            fail(12u, QWEN25_FULL_ETOKEN);
                        }
                    }
                    program_started = session.turn_cycles;
                    result = index + 1u == input_count
                        ? qwen25_full_run_token(&session, input_token, 1u, &output)
                        : qwen25_full_prefill_token(&session, input_token);
                    if (result != QWEN25_FULL_OK) fail(13u, result);
                    if (index + 1u == input_count) {
                        token_perf(&device, session.turn_index, 0u,
                                   session.absolute_position,
                                   session.turn_cycles - program_started);
                        generated = 1u;
                    }
                }
            }

            if (generated > 0u && output != QWEN25_CHAT_EOS_TOKEN) {
                (void)qwen25_rep_guard_observe(&rep_guard, output);
            }
            while (generated < maximum_new_tokens &&
                   output != QWEN25_CHAT_EOS_TOKEN) {
                uint64_t program_started = session.turn_cycles;
                uint32_t rep_period;
                result = qwen25_full_run_token(
                    &session, output, 1u, &output);
                if (result != QWEN25_FULL_OK) fail(14u, result);
                token_perf(&device, session.turn_index, generated,
                           session.absolute_position,
                           session.turn_cycles - program_started);
                generated++;
                rep_period = qwen25_rep_guard_observe(&rep_guard, output);
                if (rep_period != 0u) {
                    puts_uart("SOC_QWEN25_CHAT_REP_GUARD_STOP turn=");
                    put_u64(session.turn_index);
                    puts_uart(" generated=");
                    put_u64(generated);
                    puts_uart(" period=");
                    put_u64(rep_period);
                    puts_uart("\n");
                    break;
                }
            }
            flush_pending_uart(&device, 0u);
            if (device.token_text_error != 0u) fail(16u, QWEN25_FULL_ETOKEN);
            result = qwen25_full_end_turn(&session);
            if (result != QWEN25_FULL_OK) fail(15u, result);
            puts_uart("SOC_QWEN25_CHAT_TURN_END turn=");
            put_u64(session.turn_index);
            puts_uart(" generated_tokens=");
            put_u64(generated);
            puts_uart(" stopped_on_eos=");
            put_u64(output == QWEN25_CHAT_EOS_TOKEN ? 1u : 0u);
            puts_uart(" retained_context=");
            put_u64(session.absolute_position);
            puts_uart(" kv_length=");
            put_u64(session.retained_token_count);
            puts_uart(" wall_cycles=");
            put_u64(cycle_counter() - turn_started);
            puts_uart(" npu_cycles=");
            put_u64(session.turn_cycles);
            puts_uart("\n");
            continue;
        }
        fail(20u, QWEN25_FULL_EINVAL);
    }
}

#else

int main(void)
{
    const void *package = (const void *)(uintptr_t)QWEN25_PACKAGE_BASE;
    qwen25_full_platform_t platform;
    qwen25_full_session_t session;
    uint32_t generated_total = 0u;
    uint32_t any_tie_diverged = 0u;
    uint32_t turn;
    uint32_t result;

    (void)uart_init((UART_TypeDef *)(uintptr_t)UART0_BASE, 12500000u);
    puts_uart("SOC_QWEN25_FULL_START required_positions=");
    put_u64(QWEN25_ORACLE_REQUIRED_POSITIONS);
    puts_uart(" generated_limit_total=");
    put_u64(QWEN25_ORACLE_GENERATED_LIMIT);
    puts_uart("\n");
    npu_soc_platform_init(&device.soc, &device.driver, QWEN25_POLL_LIMIT);
    result = (uint32_t)npu_soc_npu_irq_enable(&device.soc, &device.driver);
    if (result != NPU_DRV_OK) fail(1u, result);
    platform.configure_session = configure_session;
    platform.write_l1_u32 = write_l1_u32;
    platform.set_program_context = set_program_context;
    platform.launch_and_wait = launch_and_wait;
    platform.read_l1_u32 = read_l1_u32;
    platform.read_pe_counters = read_pe_counters;
    platform.uart_token = uart_token;
    platform.context = &device;
    result = qwen25_full_session_init(&session, package, QWEN25_PACKAGE_BASE, &platform);
    if (result != QWEN25_FULL_OK) fail(2u, result);
    /* A one-position package is the full numerical graph performance gate.
     * reserved0 contains the CModel-validated expected token.  This branch
     * cannot satisfy the three-turn preflight because that gate requires
     * 1129 position records and the official Top-K sampling manifest. */
    if (session.reusable_context == 0u &&
        session.package.position_count == 1u) {
        uint64_t started;
        uint32_t output = 0u;
        result = qwen25_full_begin_turn(&session);
        if (result != QWEN25_FULL_OK) fail(10u, result);
        puts_uart("SOC_QWEN25_FULL_TURN_BEGIN turn=1 prompt_tokens=1 expected_tokens=1 "
                  "retained_before=0 absolute_before=0 numeric_benchmark=1\n");
        device.expected_token = session.package.reserved0;
        device.expected_turn = 1u;
        device.expected_index = 0u;
        device.oracle_armed = 1u;
        device.comparison_mode = 1u;
        device.oracle_mismatch = 0u;
        started = cycle_counter();
        if (numeric_package_has_layer_diagnostic(&session)) {
            result = run_numeric_layer_diagnostic(
                &session, UINT32_C(151644), &output);
        } else {
            result = qwen25_full_run_token(
                &session, UINT32_C(151644), 1u, &output);
        }
        device.oracle_armed = 0u;
        if (result != QWEN25_FULL_OK || device.oracle_mismatch != 0u ||
            output != session.package.reserved0) {
            fail(11u, result == QWEN25_FULL_OK ? QWEN25_FULL_ETOKEN : result);
        }
        token_perf(&device, 1u, 0u, session.absolute_position,
                   session.turn_cycles);
        flush_pending_uart(&device, 0u);
        puts_uart("\n");
        phase_end(1u, "decode", cycle_counter() - started,
                  session.turn_cycles, 1u, &session);
        result = qwen25_full_end_turn(&session);
        if (result != QWEN25_FULL_OK) fail(12u, result);
        puts_uart("SOC_QWEN25_FULL_TURN_END turn=1 generated_tokens=1 "
                  "tie_diverged=0 retained_context=1 kv_length=1 programs=1 "
                  "numeric_benchmark=1\n");
        puts_uart("SOC_QWEN25_FULL_PASS generated_tokens=1 programs=1 "
                  "tie_diverged=0 retained_context=1 kv_length=1 "
                  "numeric_benchmark=1\n");
        for (;;) __asm__ volatile ("wfi");
    }
    /* A reusable Q25FUL2 has exactly one static command descriptor; its
     * position_count is not the number of executable positions.  The
     * persistent KV capacity is the bound for that graph.  Q25FUL1 remains
     * position-specialized and must still carry the full oracle schedule. */
    if ((session.reusable_context == 0u &&
         session.package.position_count < QWEN25_ORACLE_TIE_SAFE_POSITIONS) ||
        session.package.kv_capacity_tokens < QWEN25_ORACLE_TIE_SAFE_POSITIONS) {
        fail(3u, QWEN25_FULL_EPACKAGE);
    }

    for (turn = 0u; turn < QWEN25_ORACLE_TURN_COUNT; ++turn) {
        const qwen25_oracle_turn_t *oracle = &qwen25_oracle_turns[turn];
        uint64_t phase_started;
        uint64_t program_started;
        uint64_t first_token_cycles;
        uint64_t decode_cycles;
        uint64_t token_started;
        uint32_t program_count_started;
        uint32_t index;
        uint32_t output = 0u;
        uint32_t generated_this_turn = 0u;
        uint32_t tie_diverged = 0u;
        result = qwen25_full_begin_turn(&session);
        if (result != QWEN25_FULL_OK) fail(100u + turn, result);
        puts_uart("SOC_QWEN25_FULL_TURN_BEGIN turn=");
        put_u64(turn + 1u);
        puts_uart(" prompt_tokens=");
        put_u64(oracle->prompt_token_count);
        puts_uart(" expected_tokens=");
        put_u64(oracle->expected_token_count);
        puts_uart(" retained_before=");
        put_u64(session.retained_token_count);
        puts_uart(" absolute_before=");
        put_u64(session.absolute_position);
        puts_uart("\n");

        phase_started = cycle_counter();
        program_started = session.turn_cycles;
        program_count_started = device.program_count;
        for (index = 0u; index + 1u < oracle->prompt_token_count; ++index) {
            result = qwen25_full_prefill_token(&session, oracle->prompt_tokens[index]);
            if (result != QWEN25_FULL_OK) fail(1000u + session.absolute_position, result);
        }
        device.expected_token = oracle->expected_tokens[0];
        device.expected_turn = turn + 1u;
        device.expected_index = 0u;
        device.oracle_armed = 1u;
        device.comparison_mode = 1u;
        device.oracle_mismatch = 0u;
        first_token_cycles = session.turn_cycles;
        result = qwen25_full_run_token(
            &session, oracle->prompt_tokens[oracle->prompt_token_count - 1u],
            1u, &output);
        first_token_cycles = session.turn_cycles - first_token_cycles;
        device.oracle_armed = 0u;
        if (result != QWEN25_FULL_OK || device.oracle_mismatch != 0u ||
            output != oracle->expected_tokens[0]) {
            puts_uart("SOC_QWEN25_FULL_TOKEN_MISMATCH turn=");
            put_u64(turn + 1u);
            puts_uart(" expected=");
            put_u64(oracle->expected_tokens[0]);
            puts_uart(" actual=");
            put_u64(output);
            puts_uart(" result=");
            put_u64(result);
            puts_uart(" oracle_mismatch=");
            put_u64(device.oracle_mismatch);
            puts_uart(" program_cycles=");
            put_u64(first_token_cycles);
            puts_uart("\n");
            fail(2000u + turn, result == 0u ? QWEN25_FULL_ETOKEN : result);
        }
        token_perf(&device, turn + 1u, 0u, session.absolute_position,
                   first_token_cycles);
        generated_total++;
        generated_this_turn++;
        phase_end(turn + 1u, "prefill", cycle_counter() - phase_started,
                  session.turn_cycles - program_started,
                  device.program_count - program_count_started, &session);
        puts_uart("Qwen> ");

        phase_started = cycle_counter();
        program_started = session.turn_cycles;
        program_count_started = device.program_count;
        for (index = 1u;; ++index) {
            uint32_t comparison_mode = 1u;
            if (tie_diverged != 0u) comparison_mode = 3u;
            else if (index == oracle->tie_generated_index) comparison_mode = 2u;
            else if (index >= oracle->expected_token_count) {
                fail(3100u + generated_total, QWEN25_FULL_ETOKEN);
            }
            device.expected_token = index < oracle->expected_token_count
                ? oracle->expected_tokens[index] : UINT32_MAX;
            device.expected_turn = turn + 1u;
            device.expected_index = index;
            device.oracle_armed = 1u;
            device.comparison_mode = comparison_mode;
            device.allowed_tokens = oracle->tie_allowed_tokens;
            device.allowed_token_count = oracle->tie_allowed_token_count;
            device.oracle_mismatch = 0u;
            token_started = session.turn_cycles;
            result = qwen25_full_run_token(
                &session, output, 1u, &output);
            device.oracle_armed = 0u;
            if (result != QWEN25_FULL_OK || device.oracle_mismatch != 0u) {
                fail(3000u + generated_total,
                     result == 0u ? QWEN25_FULL_ETOKEN : result);
            }
            token_perf(&device, turn + 1u, index, session.absolute_position,
                       session.turn_cycles - token_started);
            generated_total++;
            generated_this_turn++;
            if (generated_total > QWEN25_ORACLE_GENERATED_LIMIT) {
                fail(4000u, QWEN25_FULL_ETOKEN);
            }
            if (comparison_mode == 2u &&
                output != oracle->expected_tokens[index]) {
                tie_diverged = 1u;
                any_tie_diverged = 1u;
            }
            if (tie_diverged != 0u) {
                if (is_eos(oracle, output) != 0u) break;
                if (generated_total == QWEN25_ORACLE_GENERATED_LIMIT) {
                    fail(4001u, QWEN25_FULL_ETOKEN);
                }
                continue;
            }
            if (index + 1u == oracle->expected_token_count) break;
        }
        flush_pending_uart(&device, 0u);
        puts_uart("\n");
        phase_end(turn + 1u, "decode", cycle_counter() - phase_started,
                  session.turn_cycles - program_started,
                  device.program_count - program_count_started, &session);
        decode_cycles = session.turn_cycles - program_started;
        result = qwen25_full_end_turn(&session);
        if (result != QWEN25_FULL_OK) fail(5000u + turn, result);
        puts_uart("SOC_QWEN25_FULL_TURN_END turn=");
        put_u64(turn + 1u);
        puts_uart(" generated_tokens=");
        put_u64(generated_this_turn);
        puts_uart(" tie_diverged=");
        put_u64(tie_diverged);
        puts_uart(" retained_context=");
        put_u64(session.absolute_position);
        puts_uart(" kv_length=");
        put_u64(session.retained_token_count);
        puts_uart(" irq=");
        put_u64(device.soc.npu_irq_sequence);
        puts_uart(" programs=");
        put_u64(device.program_count);
        puts_uart(" first_token_cycles=");
        put_u64(first_token_cycles);
        puts_uart(" decode_cycles=");
        put_u64(decode_cycles);
        puts_uart(" generation_cycles=");
        put_u64(first_token_cycles + decode_cycles);
        puts_uart("\n");
    }
    if ((any_tie_diverged == 0u && generated_total != UINT32_C(238)) ||
        device.program_count != session.absolute_position ||
        device.program_count > QWEN25_ORACLE_TIE_SAFE_POSITIONS) {
        fail(6000u, QWEN25_FULL_EPOSITION);
    }
    puts_uart("SOC_QWEN25_FULL_PASS generated_tokens=");
    put_u64(generated_total);
    puts_uart(" programs=");
    put_u64(device.program_count);
    puts_uart(" tie_diverged=");
    put_u64(any_tie_diverged);
    puts_uart(" retained_context=");
    put_u64(session.absolute_position);
    puts_uart(" kv_length=");
    put_u64(session.retained_token_count);
    puts_uart("\n");
    return 0;
}

#endif
