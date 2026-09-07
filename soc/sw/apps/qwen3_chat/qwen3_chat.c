#include "npu_soc.h"
#include "npu_soc_platform.h"
#include "npu_tvm_runtime.h"
#include "soc_dma.h"

#include <stddef.h>
#include <stdint.h>

/* Fixed high-DDR map. The package may use up to the next 1-GiB boundary;
 * mutable state starts at that boundary. */
#define QWEN_PACKAGE_BASE UINT64_C(0x0000001000000000)
#define QWEN_PACKAGE_MAX_BYTES UINT64_C(0x40000000)
#define QWEN_PACKAGE_BYTES QWEN_PACKAGE_MAX_BYTES
#define NPU_ARENA_BASE UINT64_C(0x0000001040000000)
#define NPU_ARENA_BYTES (1024u * 1024u)
#define CONSTANT_BYTES (128u * 1024u)
#define QUANT_BASE UINT64_C(0x0000001040100000)
#define RAW_OUTPUT_BASE UINT64_C(0x0000001040101000)
#define WORK_BASE UINT64_C(0x0000001040200000)
#define KV_BASE UINT64_C(0x0000001041000000)

#define SOC_DTCM_BASE UINT64_C(0x0000000080100000)
#define SOC_DTCM_LIMIT UINT64_C(0x0000000080110000)
#define SOC_DDR_BASE UINT64_C(0x0000001000000000)
#define SOC_DDR_LIMIT UINT64_C(0x0000001080000000)
#define SOC_DMA_MEMORY_MIN_BYTES 256u

#define UART0_BASE_ADDR UINT64_C(0x84004000)
#define UART_THR_OFFSET 0u
#define UART_DLL_OFFSET 0u
#define UART_DLM_OFFSET 4u
#define UART_LCR_OFFSET 12u
#define UART_LSR_OFFSET 20u

#define HEADER_BYTES 192u
#define TENSOR_RECORD_BYTES 112u
#define TEMPLATE_INDEX_BYTES 32u
#define TEMPLATE_HEADER_BYTES 128u
#define VOCAB_RECORD_BYTES 16u

#define HIDDEN_SIZE 1024u
#define INTERMEDIATE_SIZE 3072u
#define LAYER_COUNT 28u
#define HEAD_COUNT 16u
#define KV_HEAD_COUNT 8u
#define HEAD_DIM 128u
#define QUERY_WIDTH (HEAD_COUNT * HEAD_DIM)
#define KV_WIDTH (KV_HEAD_COUNT * HEAD_DIM)
#define VOCAB_SIZE 151936u
#define VOCAB_CHUNK 4096u
#define GROUP_SIZE 32u
#define PREFILL_ROWS 16u
#define MAX_CONTEXT_TOKENS 32u
#define MAX_NEW_TOKENS 8u
#define TEMPLATE_CACHE_COUNT 12u

#ifndef QWEN_CHAT_PROFILE_LAYER_LIMIT
#define QWEN_CHAT_PROFILE_LAYER_LIMIT 1u
#endif

#ifndef QWEN_CHAT_PROFILE_ROWS
#define QWEN_CHAT_PROFILE_ROWS 1u
#endif

#define TENSOR_PACKED_INT8 2u
#define TENSOR_PACKED_INT4 4u
#define TENSOR_DIRECT_INT8 6u
#define TENSOR_DIRECT_INT4 7u

#define VALUES ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x00000)))
#define NORMALIZED ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x10000)))
#define QUERY ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x20000)))
#define KEY ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x40000)))
#define VALUE ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x50000)))
#define CONTEXT ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x60000)))
#define PROJECTION ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x80000)))
#define GATE ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x90000)))
#define UP ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0xc0000)))
#define GAMMA ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0xf0000)))
#define COMPLEX_INPUT0 ((int16_t *)(uintptr_t)(WORK_BASE + UINT64_C(0x100000)))
#define COMPLEX_INPUT1 ((int16_t *)(uintptr_t)(WORK_BASE + UINT64_C(0x102000)))
#define COMPLEX_INPUT2 ((int16_t *)(uintptr_t)(WORK_BASE + UINT64_C(0x104000)))
#define COMPLEX_OUTPUT ((int16_t *)(uintptr_t)(WORK_BASE + UINT64_C(0x106000)))
#define COMPLEX_CONSTANTS ((uint8_t *)(uintptr_t)(WORK_BASE + UINT64_C(0x108000)))
#define COMPLEX_CONSTANT_CAPACITY (128u * 1024u)
#define LOGITS ((float *)(uintptr_t)(WORK_BASE + UINT64_C(0x130000)))

typedef struct {
    uint32_t kind;
    uint32_t rank;
    uint32_t shape[3];
    uint64_t data_offset;
    uint64_t bytes;
} tensor_view_t;

typedef struct {
    uint32_t offset;
    uint32_t bytes;
} segment_t;

typedef struct {
    uint32_t rows;
    uint32_t inner;
    uint32_t columns;
    uint32_t bits;
    uint32_t constant_bytes;
    uint32_t patch_count;
    uint64_t patch_offset;
    segment_t weight_segment;
    npu_tvm_runtime_binding_t input;
    npu_tvm_runtime_binding_t output;
    npu_tvm_runtime_model_t model;
} matrix_program_t;

typedef struct {
    uint32_t kind;
    uint32_t rows;
    uint32_t width;
    uint32_t constant_bytes;
    uint32_t segment_count;
    segment_t segments[2];
    uint32_t patch_count;
    uint64_t patch_offset;
    uint32_t input_count;
    npu_tvm_runtime_binding_t inputs[4];
    npu_tvm_runtime_binding_t output;
    npu_tvm_runtime_model_t model;
} complex_program_t;

static matrix_program_t template_cache[TEMPLATE_CACHE_COUNT];
static uint32_t template_cache_size;
static complex_program_t complex_cache[32];
static uint32_t complex_cache_size;
static npu_soc_platform_t npu_platform;
static npu_driver_t npu_driver;
static float activation_scales[PREFILL_ROWS];
static int32_t activation_scale_records[PREFILL_ROWS][4];
static float attention_scores[MAX_CONTEXT_TOKENS];
static uint32_t model_position;
static int baremetal_errno;
static uint32_t dma_memory_enabled;
static uint64_t soc_dma_copy_bytes;
static uint64_t soc_dma_fill_bytes;
static uint64_t cpu_copy_bytes;
static uint64_t cpu_fill_bytes;
static uint64_t dma_large_fallbacks;

#ifdef QWEN_CHAT_PROFILE_LAYERS
typedef struct {
    uint64_t q_projection;
    uint64_t k_projection;
    uint64_t v_projection;
    uint64_t q_norm_rope;
    uint64_t k_norm_rope;
    uint64_t kv_store;
    uint64_t attention_core;
    uint64_t o_projection;
    uint64_t gate_projection;
    uint64_t up_projection;
    uint64_t swiglu;
    uint64_t down_projection;
} layer_profile_t;

static layer_profile_t layer_profile;
#endif

int *__errno(void)
{
    return &baremetal_errno;
}

static int dma_memory_range_valid(const void *address, size_t bytes)
{
    const uint64_t first = (uint64_t)(uintptr_t)address;
    uint64_t last;

    if (bytes == 0u) {
        return 1;
    }
    if ((uint64_t)(bytes - 1u) > UINT64_MAX - first) {
        return 0;
    }
    last = first + (uint64_t)(bytes - 1u);
    return (first >= SOC_DTCM_BASE && last < SOC_DTCM_LIMIT) ||
           (first >= SOC_DDR_BASE && last < SOC_DDR_LIMIT);
}

void *memset(void *destination, int value, size_t bytes)
{
    uint8_t *out = (uint8_t *)destination;
    const uint8_t byte = (uint8_t)value;
    const uint64_t word = UINT64_C(0x0101010101010101) * byte;
    const size_t total_bytes = bytes;

    /* Matrix templates overwrite every live input, weight, packed-A,
     * packed-C and output byte.  Avoid clearing the complete 0.5-MiB arena
     * before each of the roughly ten thousand matrix calls per token. */
    if ((uintptr_t)destination == (uintptr_t)NPU_ARENA_BASE &&
        value == 0 && bytes > 4096u) {
        return destination;
    }

    if (dma_memory_enabled != 0u &&
        bytes >= SOC_DMA_MEMORY_MIN_BYTES && bytes <= UINT32_MAX &&
        dma_memory_range_valid(destination, bytes)) {
        if (soc_dma_fill((uint64_t)(uintptr_t)destination, byte,
                         (uint32_t)bytes, npu_platform.poll_limit) == 0) {
            soc_dma_fill_bytes += bytes;
            return destination;
        }
        ++dma_large_fallbacks;
    }

    while (bytes != 0u && ((uintptr_t)out & 7u) != 0u) {
        *out++ = byte;
        --bytes;
    }
    while (bytes >= 8u) {
        *(uint64_t *)(void *)out = word;
        out += 8;
        bytes -= 8u;
    }
    while (bytes-- != 0u) {
        *out++ = byte;
    }
    cpu_fill_bytes += total_bytes;
    return destination;
}

void *memcpy(void *destination, const void *source, size_t bytes)
{
    uint8_t *out = (uint8_t *)destination;
    const uint8_t *in = (const uint8_t *)source;
    const size_t total_bytes = bytes;

    if (destination == source) {
        return destination;
    }

    if (dma_memory_enabled != 0u &&
        bytes >= SOC_DMA_MEMORY_MIN_BYTES && bytes <= UINT32_MAX &&
        dma_memory_range_valid(destination, bytes) &&
        dma_memory_range_valid(source, bytes)) {
        if (soc_dma_copy((uint64_t)(uintptr_t)source,
                         (uint64_t)(uintptr_t)destination,
                         (uint32_t)bytes, npu_platform.poll_limit) == 0) {
            soc_dma_copy_bytes += bytes;
            return destination;
        }
        ++dma_large_fallbacks;
    }

    if ((((uintptr_t)out | (uintptr_t)in) & 7u) == 0u) {
        while (bytes >= 8u) {
            *(uint64_t *)(void *)out = *(const uint64_t *)(const void *)in;
            out += 8;
            in += 8;
            bytes -= 8u;
        }
    }
    while (bytes-- != 0u) {
        *out++ = *in++;
    }
    cpu_copy_bytes += total_bytes;
    return destination;
}

static volatile uint32_t *uart_reg(uint32_t offset)
{
    return (volatile uint32_t *)(uintptr_t)(UART0_BASE_ADDR + offset);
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

static void uart_u64(uint64_t value)
{
    char digits[21];
    uint32_t count = 0u;

    do {
        digits[count++] = (char)('0' + value % 10u);
        value /= 10u;
    } while (value != 0u);
    while (count != 0u) {
        uart_putc(digits[--count]);
    }
}

#ifndef QWEN_CHAT_PROFILE_ONLY
static void uart_fixed6(uint64_t millionths)
{
    uint64_t divisor = 100000u;
    while (divisor != 0u) {
        uart_putc((char)('0' + (millionths / divisor) % 10u));
        divisor /= 10u;
    }
}
#endif

static void fail(uint32_t code)
{
    uart_puts("SOC_QWEN_CHAT_FAIL:");
    uart_u64(code);
    uart_putc('\n');
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

void npu_smoke_trap(uint64_t cause, uint64_t pc)
{
    uart_puts("SOC_QWEN_CHAT_FAIL:TRAP cause=");
    uart_u64(cause);
    uart_puts(" pc=");
    uart_u64(pc);
    uart_putc('\n');
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

static uint64_t read_cycle(void)
{
    uint64_t value;
    __asm__ volatile ("csrr %0, cycle" : "=r"(value));
    return value;
}

static uint64_t aligned64(uint64_t value)
{
    return (value + 63u) & ~UINT64_C(63);
}

static const void *package_pointer(uint64_t offset)
{
    if (offset >= QWEN_PACKAGE_BYTES) {
        fail(10u);
    }
    return (const void *)(uintptr_t)(QWEN_PACKAGE_BASE + offset);
}

static uint64_t package_u64(uint64_t offset)
{
    return *(const volatile uint64_t *)package_pointer(offset);
}

static uint32_t package_u32(uint64_t offset)
{
    const uint64_t aligned = offset & ~UINT64_C(7);
    const uint32_t shift = (uint32_t)(offset & 7u) * 8u;
    return (uint32_t)(package_u64(aligned) >> shift);
}

static uint16_t package_u16(uint64_t offset)
{
    const uint64_t aligned = offset & ~UINT64_C(7);
    const uint32_t shift = (uint32_t)(offset & 7u) * 8u;
    return (uint16_t)(package_u64(aligned) >> shift);
}

static uint8_t package_u8(uint64_t offset)
{
    const uint64_t aligned = offset & ~UINT64_C(7);
    const uint32_t shift = (uint32_t)(offset & 7u) * 8u;
    return (uint8_t)(package_u64(aligned) >> shift);
}

static float package_bfloat16(uint64_t offset)
{
    union {
        uint32_t bits;
        float value;
    } decoded;
    decoded.bits = (uint32_t)package_u16(offset) << 16u;
    return decoded.value;
}

static tensor_view_t tensor(uint32_t index)
{
    const uint64_t table = package_u64(112u);
    const uint64_t row = table + (uint64_t)index * TENSOR_RECORD_BYTES;
    tensor_view_t result;
    result.kind = package_u32(row + 72u);
    result.rank = package_u32(row + 76u);
    result.shape[0] = package_u32(row + 80u);
    result.shape[1] = package_u32(row + 84u);
    result.shape[2] = package_u32(row + 88u);
    result.data_offset = package_u64(row + 96u);
    result.bytes = package_u64(row + 104u);
    if (result.rank == 0u || result.rank > 3u ||
        result.data_offset > QWEN_PACKAGE_BYTES ||
        result.bytes > QWEN_PACKAGE_BYTES - result.data_offset) {
        fail(11u);
    }
    return result;
}

static void load_binding(uint64_t row, npu_tvm_runtime_binding_t *binding)
{
    uint32_t index;
    memset(binding, 0, sizeof(*binding));
    binding->name = "tensor";
    binding->base_select = package_u8(row);
    binding->dtype = package_u8(row + 1u);
    binding->rank = package_u8(row + 2u);
    binding->region_offset = package_u32(row + 4u);
    binding->bytes = package_u32(row + 8u);
    for (index = 0u; index < NPU_TVM_RUNTIME_MAX_RANK; ++index) {
        binding->shape[index] = package_u32(row + 12u + index * 4u);
    }
}

static uint64_t template_panel_offset(uint64_t block)
{
    uint64_t cursor = aligned64(block + TEMPLATE_HEADER_BYTES);
    cursor = aligned64(cursor + (uint64_t)package_u32(block + 28u) * 16u);
    cursor = aligned64(cursor + (uint64_t)package_u32(block + 32u) * 2u);
    cursor = aligned64(cursor +
        (uint64_t)(package_u32(block + 36u) + package_u32(block + 40u)) * 32u);
    cursor = aligned64(cursor + (uint64_t)package_u32(block + 44u) * 16u);
    cursor = aligned64(cursor + (uint64_t)package_u32(block + 48u) * 8u);
    cursor = aligned64(cursor + (uint64_t)package_u32(block + 52u) * 8u);
    return cursor;
}

static void load_matrix_template(uint32_t index, matrix_program_t *program)
{
    const uint64_t table = package_u64(136u);
    const uint64_t entry = table + (uint64_t)index * TEMPLATE_INDEX_BYTES;
    const uint64_t block = package_u64(entry + 16u);
    uint64_t cursor;
    uint64_t bindings;
    uint64_t batches;
    uint64_t segments;
    uint64_t patches;
    uint64_t panels;
    uint32_t command_count;
    uint32_t id_count;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t batch_count;

    memset(program, 0, sizeof(*program));
    program->rows = package_u32(block);
    program->inner = package_u32(block + 4u);
    program->columns = package_u32(block + 8u);
    program->constant_bytes = package_u32(block + 16u);
    command_count = package_u32(block + 28u);
    id_count = package_u32(block + 32u);
    input_count = package_u32(block + 36u);
    output_count = package_u32(block + 40u);
    batch_count = package_u32(block + 44u);
    if (package_u32(block + 12u) != 0u || input_count != 1u ||
        output_count != 1u || package_u32(block + 48u) != 1u ||
        package_u32(block + 120u) != 1u || command_count != id_count ||
        program->constant_bytes > CONSTANT_BYTES) {
        fail(12u);
    }

    cursor = aligned64(block + TEMPLATE_HEADER_BYTES);
    program->model.command_bytes =
        (const uint8_t *)package_pointer(cursor);
    cursor = aligned64(cursor + (uint64_t)command_count * 16u);
    program->model.command_ids =
        (const uint16_t *)package_pointer(cursor);
    cursor = aligned64(cursor + (uint64_t)id_count * 2u);
    bindings = cursor;
    load_binding(bindings, &program->input);
    load_binding(bindings + 32u, &program->output);
    cursor = aligned64(cursor + 64u);
    batches = cursor;
    cursor = aligned64(cursor + (uint64_t)batch_count * 16u);
    segments = cursor;
    program->weight_segment.offset = package_u32(segments);
    program->weight_segment.bytes = package_u32(segments + 4u);
    cursor = aligned64(cursor + 8u);
    patches = cursor;
    program->patch_count = package_u32(block + 52u);
    program->patch_offset = patches;
    cursor = aligned64(cursor + (uint64_t)program->patch_count * 8u);
    panels = cursor;
    program->bits = package_u8(panels + 12u) == NPU_DRV_DTYPE_INT4 ? 4u : 8u;

    program->model.abi_version = NPU_TVM_RUNTIME_ABI_VERSION;
    program->model.model_name = "soc_qwen3_linear";
    program->model.command_count = command_count;
    program->model.command_id_count = id_count;
    program->model.weight_bytes = program->constant_bytes;
    program->model.weight_base_select = (uint8_t)package_u32(block + 20u);
    program->model.weight_region_offset = package_u32(block + 24u);
    for (index = 0u; index < NPU_TVM_RUNTIME_REGION_COUNT; ++index) {
        program->model.region_bytes[index] = package_u32(block + 96u + index * 4u);
    }
    program->model.inputs = &program->input;
    program->model.input_count = 1u;
    program->model.outputs = &program->output;
    program->model.output_count = 1u;
    program->model.direct_panels =
        (const npu_tvm_runtime_direct_panel_t *)package_pointer(panels);
    program->model.direct_panel_count = 1u;
    program->model.batches =
        (const npu_tvm_runtime_batch_t *)package_pointer(batches);
    program->model.batch_count = batch_count;
    program->model.l1_base = package_u32(block + 56u);
    program->model.l1_bytes = package_u32(block + 60u);
    program->model.l1_banks = package_u32(block + 64u);
    program->model.ddr_region_capacity_bytes = package_u32(block + 68u);
    program->model.task_entries = (uint16_t)package_u32(block + 72u);
    program->model.mt = (uint8_t)package_u32(block + 76u);
    program->model.kt = (uint8_t)package_u32(block + 80u);
    program->model.nt = (uint8_t)package_u32(block + 84u);
    program->model.base_mul_rows = (uint8_t)package_u32(block + 88u);
    program->model.base_mul_cols = (uint8_t)package_u32(block + 92u);
}

static matrix_program_t *matrix_template(uint32_t rows, uint32_t columns,
                                         uint32_t bits)
{
    uint32_t index;
    const uint32_t template_count = package_u32(108u);
    const uint64_t table = package_u64(136u);

    for (index = 0u; index < template_cache_size; ++index) {
        matrix_program_t *program = &template_cache[index];
        if (program->rows == rows && program->inner == GROUP_SIZE &&
            program->columns == columns && program->bits == bits) {
            return program;
        }
    }
    for (index = 0u; index < template_count; ++index) {
        const uint64_t entry = table + (uint64_t)index * TEMPLATE_INDEX_BYTES;
        const uint64_t block = package_u64(entry + 16u);
        const uint64_t panel = template_panel_offset(block);
        const uint32_t candidate_bits =
            package_u8(panel + 12u) == NPU_DRV_DTYPE_INT4 ? 4u : 8u;
        if (package_u32(entry) == rows &&
            package_u32(entry + 4u) == GROUP_SIZE &&
            package_u32(entry + 8u) == columns &&
            package_u32(entry + 12u) == 0u && candidate_bits == bits) {
            if (template_cache_size >= TEMPLATE_CACHE_COUNT) {
                fail(13u);
            }
            load_matrix_template(index, &template_cache[template_cache_size]);
            return &template_cache[template_cache_size++];
        }
    }
    fail(14u);
    return (matrix_program_t *)0;
}

static void load_complex_template(uint32_t template_index,
                                  complex_program_t *program)
{
    const uint64_t table = package_u64(136u);
    const uint64_t entry =
        table + (uint64_t)template_index * TEMPLATE_INDEX_BYTES;
    const uint64_t block = package_u64(entry + 16u);
    const uint64_t block_bytes = package_u64(entry + 24u);
    uint64_t cursor;
    uint64_t bindings;
    uint64_t batches;
    uint32_t command_count;
    uint32_t id_count;
    uint32_t batch_count;
    uint32_t index;

    memset(program, 0, sizeof(*program));
    program->rows = package_u32(block);
    program->width = package_u32(block + 4u);
    program->kind = package_u32(block + 12u);
    program->constant_bytes = package_u32(block + 16u);
    command_count = package_u32(block + 28u);
    id_count = package_u32(block + 32u);
    program->input_count = package_u32(block + 36u);
    batch_count = package_u32(block + 44u);
    program->segment_count = package_u32(block + 48u);
    program->patch_count = package_u32(block + 52u);
    if (program->kind == 0u || program->kind > 10u ||
        program->rows == 0u || program->rows > PREFILL_ROWS ||
        (program->kind != 9u && program->rows != 1u) ||
        package_u32(block + 8u) != program->width ||
        package_u32(block + 40u) != 1u ||
        package_u32(block + 120u) != 0u ||
        package_u32(block + 124u) != 0u ||
        command_count == 0u || command_count != id_count ||
        program->input_count == 0u || program->input_count > 4u ||
        (program->kind == 9u && program->input_count != 4u) ||
        (program->kind != 9u && program->input_count > 3u) ||
        program->segment_count > 2u ||
        program->constant_bytes > COMPLEX_CONSTANT_CAPACITY ||
        package_u32(entry) != program->rows ||
        package_u32(entry + 4u) != program->width ||
        package_u32(entry + 8u) != program->width ||
        package_u32(entry + 12u) != program->kind) {
        fail(21u);
    }

    cursor = aligned64(block + TEMPLATE_HEADER_BYTES);
    program->model.command_bytes =
        (const uint8_t *)package_pointer(cursor);
    cursor = aligned64(cursor + (uint64_t)command_count * 16u);
    program->model.command_ids =
        (const uint16_t *)package_pointer(cursor);
    cursor = aligned64(cursor + (uint64_t)id_count * 2u);
    bindings = cursor;
    for (index = 0u; index < program->input_count; ++index) {
        load_binding(bindings + (uint64_t)index * 32u,
                     &program->inputs[index]);
    }
    load_binding(bindings + (uint64_t)program->input_count * 32u,
                 &program->output);
    cursor = aligned64(cursor +
        (uint64_t)(program->input_count + 1u) * 32u);
    batches = cursor;
    cursor = aligned64(cursor + (uint64_t)batch_count * 16u);
    for (index = 0u; index < program->segment_count; ++index) {
        program->segments[index].offset = package_u32(cursor + index * 8u);
        program->segments[index].bytes = package_u32(cursor + index * 8u + 4u);
        if (program->segments[index].bytes != 64u ||
            program->segments[index].offset > program->constant_bytes ||
            64u > program->constant_bytes - program->segments[index].offset) {
            fail(22u);
        }
    }
    cursor = aligned64(cursor + (uint64_t)program->segment_count * 8u);
    program->patch_offset = cursor;
    cursor = aligned64(cursor + (uint64_t)program->patch_count * 8u);
    if (cursor > block + block_bytes) {
        fail(23u);
    }

    program->model.abi_version = NPU_TVM_RUNTIME_ABI_VERSION;
    program->model.model_name = "soc_qwen3_complex";
    program->model.command_count = command_count;
    program->model.command_id_count = id_count;
    program->model.weight_bytes = program->constant_bytes;
    program->model.weight_base_select = (uint8_t)package_u32(block + 20u);
    program->model.weight_region_offset = package_u32(block + 24u);
    for (index = 0u; index < NPU_TVM_RUNTIME_REGION_COUNT; ++index) {
        program->model.region_bytes[index] =
            package_u32(block + 96u + index * 4u);
    }
    program->model.inputs = program->inputs;
    program->model.input_count = program->input_count;
    program->model.outputs = &program->output;
    program->model.output_count = 1u;
    program->model.batches =
        (const npu_tvm_runtime_batch_t *)package_pointer(batches);
    program->model.batch_count = batch_count;
    program->model.l1_base = package_u32(block + 56u);
    program->model.l1_bytes = package_u32(block + 60u);
    program->model.l1_banks = package_u32(block + 64u);
    program->model.ddr_region_capacity_bytes = package_u32(block + 68u);
    program->model.task_entries = (uint16_t)package_u32(block + 72u);
    program->model.mt = (uint8_t)package_u32(block + 76u);
    program->model.kt = (uint8_t)package_u32(block + 80u);
    program->model.nt = (uint8_t)package_u32(block + 84u);
    program->model.base_mul_rows = (uint8_t)package_u32(block + 88u);
    program->model.base_mul_cols = (uint8_t)package_u32(block + 92u);
}

static complex_program_t *complex_template(uint32_t kind, uint32_t width,
                                           uint32_t rows)
{
    const uint32_t template_count = package_u32(108u);
    const uint64_t table = package_u64(136u);
    uint32_t index;

    for (index = 0u; index < complex_cache_size; ++index) {
        if (complex_cache[index].kind == kind &&
            complex_cache[index].width == width &&
            complex_cache[index].rows == rows) {
            return &complex_cache[index];
        }
    }
    for (index = 0u; index < template_count; ++index) {
        const uint64_t entry = table + (uint64_t)index * TEMPLATE_INDEX_BYTES;
        if (package_u32(entry) == rows &&
            package_u32(entry + 4u) == width &&
            package_u32(entry + 8u) == width &&
            package_u32(entry + 12u) == kind) {
            if (complex_cache_size >=
                sizeof(complex_cache) / sizeof(complex_cache[0])) {
                fail(24u);
            }
            load_complex_template(index, &complex_cache[complex_cache_size]);
            return &complex_cache[complex_cache_size++];
        }
    }
    fail(25u);
    return (complex_program_t *)0;
}

static int32_t round_nearest_even(float value)
{
    const float magnitude = value < 0.0f ? -value : value;
    int32_t rounded = (int32_t)magnitude;
    const float fraction = magnitude - (float)rounded;
    if (fraction > 0.5f || (fraction == 0.5f && (rounded & 1) != 0)) {
        ++rounded;
    }
    return value < 0.0f ? -rounded : rounded;
}

static uint32_t float_word(float value);

static void quantize_group(const float *source, uint32_t rows,
                           uint32_t source_inner, uint32_t group_start,
                           uint32_t bits, uint32_t template_rows)
{
    uint8_t *quantized = (uint8_t *)(uintptr_t)QUANT_BASE;
    const uint32_t row_bytes = bits == 4u ? GROUP_SIZE / 2u : GROUP_SIZE;
    const float limit = bits == 4u ? 7.0f : 127.0f;
    uint32_t row;

    memset(quantized, 0, (size_t)template_rows * row_bytes);
    memset(activation_scale_records, 0, sizeof(activation_scale_records));
    for (row = 0u; row < rows; ++row) {
        float maximum = 0.0f;
        uint32_t item;
        for (item = 0u; item < GROUP_SIZE; ++item) {
            float value = source[(size_t)row * source_inner + group_start + item];
            float magnitude = value < 0.0f ? -value : value;
            if (magnitude > maximum) {
                maximum = magnitude;
            }
        }
        activation_scales[row] = maximum == 0.0f ? 1.0f : maximum / limit;
        activation_scale_records[row][0] =
            (int32_t)float_word(activation_scales[row]);
        for (item = 0u; item < GROUP_SIZE; ++item) {
            const float scaled = source[(size_t)row * source_inner +
                group_start + item] / activation_scales[row];
            int32_t value = round_nearest_even(scaled);
            if (value < -(int32_t)limit) value = -(int32_t)limit;
            if (value > (int32_t)limit) value = (int32_t)limit;
            if (bits == 4u) {
                quantized[(size_t)row * row_bytes + item / 2u] |=
                    (uint8_t)(((uint32_t)value & 15u) << (4u * (item & 1u)));
            } else {
                quantized[(size_t)row * row_bytes + item] = (uint8_t)value;
            }
        }
    }
}

static int8_t packed_weight_value(const tensor_view_t *weight,
                                  uint32_t k, uint32_t n, uint32_t bits)
{
    const uint32_t columns = weight->shape[0];
    const uint64_t column_tiles = ((uint64_t)columns + 7u) / 8u;
    const uint64_t scalar =
        (((uint64_t)(k / 16u) * column_tiles + n / 8u) * 16u + k % 16u) *
        8u + n % 8u;
    if (bits == 4u) {
        const uint8_t nibble = (uint8_t)((package_u8(
            weight->data_offset + scalar / 2u) >> (4u * (scalar & 1u))) & 15u);
        return (int8_t)((nibble & 8u) != 0u ? nibble | 0xf0u : nibble);
    }
    return (int8_t)package_u8(weight->data_offset + scalar);
}

static uint64_t direct_group_bytes(uint32_t inner, uint32_t columns,
                                   uint32_t bits)
{
    const uint64_t groups = bits == 4u ? (inner + 15u) / 16u :
        (inner + 3u) / 4u;
    return ((uint64_t)columns + 15u) / 16u * groups *
        (bits == 4u ? 128u : 64u);
}

static void build_constant_image(matrix_program_t *program, uint8_t *constants,
                                 const tensor_view_t *weight,
                                 uint32_t group_start,
                                 uint32_t column_start)
{
    const uint32_t bits = program->bits;
    const uint32_t groups = (program->inner + 15u) / 16u;
    uint32_t k;

    memset(constants, 0, program->constant_bytes);
    if (weight->kind == TENSOR_DIRECT_INT4 ||
        weight->kind == TENSOR_DIRECT_INT8) {
        const uint64_t tile_bytes = bits == 4u ?
            (uint64_t)groups * 128u :
            (uint64_t)((program->inner + 3u) / 4u) * 64u;
        const uint64_t source_offset =
            (uint64_t)(group_start / GROUP_SIZE) *
                direct_group_bytes(GROUP_SIZE, weight->shape[0], bits) +
            (uint64_t)(column_start / 16u) * tile_bytes;
        if (group_start % GROUP_SIZE != 0u || column_start % 16u != 0u ||
            program->inner != GROUP_SIZE || program->columns % 16u != 0u ||
            program->weight_segment.bytes !=
                (uint64_t)(program->columns / 16u) * tile_bytes ||
            source_offset > weight->bytes ||
            program->weight_segment.bytes > weight->bytes - source_offset) {
            fail(15u);
        }
        memcpy(constants + program->weight_segment.offset,
               package_pointer(weight->data_offset + source_offset),
               program->weight_segment.bytes);
    } else {
        for (k = 0u; k < program->inner; ++k) {
            uint32_t n;
            for (n = 0u; n < program->columns; ++n) {
                const uint8_t value = (uint8_t)packed_weight_value(
                    weight, group_start + k, column_start + n, bits);
                uint64_t offset;
                if (bits == 4u) {
                    const uint32_t shift = 4u * (k & 1u);
                    offset = (uint64_t)(n / 16u) * groups * 128u +
                        (uint64_t)(k / 16u) * 128u +
                        (uint64_t)(n % 16u) * 8u + (k % 16u) / 2u;
                    constants[program->weight_segment.offset + offset] |=
                        (uint8_t)((value & 15u) << shift);
                } else {
                    offset = ((uint64_t)(n / 16u) *
                        ((program->inner + 3u) / 4u) + k / 4u) * 64u +
                        (uint64_t)(k % 4u) * 16u + n % 16u;
                    constants[program->weight_segment.offset + offset] = value;
                }
            }
        }
    }
    for (k = 0u; k < program->patch_count; ++k) {
        const uint64_t patch = program->patch_offset + (uint64_t)k * 8u;
        const uint32_t offset = package_u32(patch);
        if (offset >= program->constant_bytes) {
            fail(15u);
        }
        constants[offset] = package_u8(patch + 4u);
    }
}

static DLTensor make_tensor(void *data, int64_t *shape,
                            int32_t rank, uint8_t bits)
{
    DLTensor tensor_value;
    memset(&tensor_value, 0, sizeof(tensor_value));
    tensor_value.data = data;
    tensor_value.device.device_type = kDLCPU;
    tensor_value.device.device_id = 0;
    tensor_value.ndim = rank;
    tensor_value.dtype.code = kDLInt;
    tensor_value.dtype.bits = bits;
    tensor_value.dtype.lanes = 1u;
    tensor_value.shape = shape;
    return tensor_value;
}

static uint32_t float_word(float value)
{
    union {
        float value;
        uint32_t word;
    } encoded;
    encoded.value = value;
    return encoded.word;
}

static float quantize_complex_input(const float *source, uint32_t width,
                                    int32_t limit, int16_t *destination,
                                    int *all_zero)
{
    float maximum = 0.0f;
    float scale;
    uint32_t index;

    for (index = 0u; index < width; ++index) {
        const float value = source[index];
        const float magnitude = value < 0.0f ? -value : value;
        if (magnitude > maximum) maximum = magnitude;
    }
    *all_zero = maximum == 0.0f;
    scale = *all_zero ? 1.0f : maximum / (float)limit;
    for (index = 0u; index < width; ++index) {
        int32_t value = round_nearest_even(source[index] / scale);
        if (value < -limit) value = -limit;
        if (value > limit) value = limit;
        destination[index] = (int16_t)value;
    }
    return scale;
}

static void execute_complex_rows(uint32_t kind, uint32_t width, uint32_t rows,
                                 const void *const *sources,
                                 uint32_t source_count,
                                 const int32_t *parameters,
                                 uint32_t parameter_count,
                                 void *output)
{
    complex_program_t *program = complex_template(kind, width, rows);
    DLTensor input_tensors[4];
    DLTensor *input_pointers[4];
    int64_t input_shapes[4][NPU_TVM_RUNTIME_MAX_RANK];
    DLTensor output_tensor;
    DLTensor *output_pointer = &output_tensor;
    int64_t output_shape[NPU_TVM_RUNTIME_MAX_RANK];
    uint32_t index;
    int32_t status;

    if (source_count != program->input_count ||
        parameter_count != program->segment_count) {
        fail(26u);
    }
    memset(COMPLEX_CONSTANTS, 0, program->constant_bytes);
    for (index = 0u; index < program->patch_count; ++index) {
        const uint64_t row = program->patch_offset + (uint64_t)index * 8u;
        const uint32_t offset = package_u32(row);
        if (offset >= program->constant_bytes) fail(27u);
        COMPLEX_CONSTANTS[offset] = package_u8(row + 4u);
    }
    for (index = 0u; index < parameter_count; ++index) {
        memcpy(COMPLEX_CONSTANTS + program->segments[index].offset,
               parameters + index * 16u, 64u);
    }
    for (index = 0u; index < source_count; ++index) {
        uint32_t axis;
        for (axis = 0u; axis < program->inputs[index].rank; ++axis) {
            input_shapes[index][axis] =
                (int64_t)program->inputs[index].shape[axis];
        }
        input_tensors[index] = make_tensor(
            (void *)(uintptr_t)sources[index], input_shapes[index],
            program->inputs[index].rank,
            program->inputs[index].dtype == NPU_DRV_DTYPE_INT32 ? 32u : 16u);
        input_pointers[index] = &input_tensors[index];
    }
    for (index = 0u; index < program->output.rank; ++index) {
        output_shape[index] = (int64_t)program->output.shape[index];
    }
    output_tensor = make_tensor(
        output, output_shape, program->output.rank,
        program->output.dtype == NPU_DRV_DTYPE_INT32 ? 32u : 16u);
    program->model.weights = COMPLEX_CONSTANTS;
    status = npu_tvm_runtime_invoke(
        &program->model, input_pointers, (int32_t)source_count,
        &output_pointer, 1);
    program->model.weights = (const uint8_t *)0;
    if (status != NPU_DRV_OK) {
        fail(300u + (uint32_t)(-status));
    }
}

static void execute_complex(uint32_t kind, uint32_t width,
                            const void *const *sources,
                            uint32_t source_count,
                            const int32_t *parameters,
                            uint32_t parameter_count,
                            void *output)
{
    execute_complex_rows(kind, width, 1u, sources, source_count,
                         parameters, parameter_count, output);
}

static void execute_matrix_group(matrix_program_t *program,
                                 const tensor_view_t *weight,
                                 const tensor_view_t *scale,
                                 uint32_t rows, uint32_t result_columns,
                                 uint32_t group_start,
                                 uint32_t column_start, float *result)
{
    int64_t input_shape[2] = {
        (int64_t)program->input.shape[0],
        (int64_t)program->input.shape[1]
    };
    int64_t output_shape[2] = {
        (int64_t)program->output.shape[0],
        (int64_t)program->output.shape[1]
    };
    DLTensor input_tensor = make_tensor(
        (void *)(uintptr_t)QUANT_BASE, input_shape, 2, (uint8_t)program->bits);
    DLTensor output_tensor = make_tensor(
        (void *)(uintptr_t)RAW_OUTPUT_BASE, output_shape, 2, 32u);
    DLTensor *input_pointer = &input_tensor;
    DLTensor *output_pointer = &output_tensor;
    int32_t *raw = (int32_t *)(uintptr_t)RAW_OUTPUT_BASE;
    const uint32_t group_index = group_start / GROUP_SIZE;
    const uint64_t weight_arena_offset =
        ((uint64_t)program->model.region_bytes[NPU_TVM_RUNTIME_INPUT_REGION] +
         NPU_TVM_RUNTIME_ARENA_ALIGNMENT - 1u) &
        ~(uint64_t)(NPU_TVM_RUNTIME_ARENA_ALIGNMENT - 1u);
    uint8_t *constants = (uint8_t *)(uintptr_t)
        (NPU_ARENA_BASE + weight_arena_offset);
    const void *scaled_sources[4];
    const void *weight_scales;
    int32_t status;

    build_constant_image(
        program, constants, weight, group_start, column_start);
    program->model.weights = constants;
    status = npu_tvm_runtime_invoke(
        &program->model, &input_pointer, 1, &output_pointer, 1);
    if (status != NPU_DRV_OK) {
        fail(100u + (uint32_t)(-status));
    }
    if (rows == 0u || rows > program->rows ||
        (program->rows > 1u &&
         (program->columns != result_columns || column_start != 0u))) {
        fail(20u);
    }
    weight_scales = package_pointer(
        scale->data_offset +
        ((uint64_t)group_index * result_columns + column_start) * 4u);
    scaled_sources[0] = raw;
    scaled_sources[1] = weight_scales;
    scaled_sources[2] = activation_scale_records;
    scaled_sources[3] = result + column_start;
    execute_complex_rows(9u, program->columns, program->rows,
                         scaled_sources, 4u, (const int32_t *)0, 0u,
                         result + column_start);
}

static void linear(const float *source, uint32_t rows,
                   uint32_t weight_index, float *result)
{
    const tensor_view_t weight = tensor(weight_index);
    const tensor_view_t scale = tensor(weight_index + 1u);
    const uint32_t columns = weight.shape[0];
    const uint32_t inner = weight.shape[1];
    const uint32_t bits =
        (weight.kind == TENSOR_PACKED_INT4 ||
         weight.kind == TENSOR_DIRECT_INT4) ? 4u :
        ((weight.kind == TENSOR_PACKED_INT8 ||
          weight.kind == TENSOR_DIRECT_INT8) ? 8u : 0u);
    const uint32_t template_rows = rows == 1u ? 1u :
        ((rows + 15u) / 16u) * 16u;
    uint32_t group_start;

    if (rows == 0u || rows > PREFILL_ROWS || bits == 0u ||
        weight.rank != 2u || scale.kind != 3u || scale.rank != 2u ||
        inner % GROUP_SIZE != 0u || scale.shape[0] != inner / GROUP_SIZE ||
        scale.shape[1] != columns) {
        fail(16u);
    }
    memset(result, 0, (size_t)template_rows * columns * sizeof(float));
    for (group_start = 0u; group_start < inner; group_start += GROUP_SIZE) {
        uint32_t column_start;
        quantize_group(source, rows, inner, group_start, bits, template_rows);
        for (column_start = 0u; column_start < columns;) {
            uint32_t block = columns - column_start;
            matrix_program_t *program;
            if (block > 3072u) block = 3072u;
            program = matrix_template(template_rows, block, bits);
            execute_matrix_group(program, &weight, &scale, rows, columns,
                                 group_start, column_start, result);
            column_start += block;
        }
    }
}

static uint32_t layer_norm_index(uint32_t layer, uint32_t offset)
{
    return 1u + layer * 4u + offset;
}

static uint32_t layer_linear_index(uint32_t layer, uint32_t operation)
{
    return 114u + layer * 14u + operation * 2u;
}

static void rms_norm(const float *source, float *destination,
                     uint32_t rows, uint32_t width, uint32_t weight_index)
{
    const tensor_view_t weight = tensor(weight_index);
    const int32_t limit = width == 1024u ? 1448 :
        (width == 3072u ? 836 : (width == 128u ? 4095 : 0));
    int32_t parameters[16];
    const void *sources[2] = {COMPLEX_INPUT0, COMPLEX_INPUT1};
    float gamma_scale;
    float root_width;
    int gamma_zero;
    uint32_t item;
    uint32_t row;
    if (weight.kind != 1u || weight.rank != 1u ||
        weight.shape[0] != width || limit == 0) {
        fail(17u);
    }
    for (item = 0u; item < width; ++item) {
        GAMMA[item] = package_bfloat16(weight.data_offset + (uint64_t)item * 2u);
    }
    gamma_scale = quantize_complex_input(
        GAMMA, width, 32767, COMPLEX_INPUT1, &gamma_zero);
    root_width = width == 1024u ? 32.0f :
        (width == 3072u ? 55.42562584f : 11.31370831f);
    for (row = 0u; row < rows; ++row) {
        int input_zero;
        const float input_scale = quantize_complex_input(
            source + (size_t)row * width, width, limit,
            COMPLEX_INPUT0, &input_zero);
        const float output_scale = gamma_scale * root_width;
        memset(parameters, 0, sizeof(parameters));
        parameters[0] = (int32_t)UINT32_C(0x314d4e51);
        parameters[1] = (int32_t)float_word(input_scale);
        parameters[2] = (int32_t)float_word(gamma_scale);
        parameters[4] = (int32_t)float_word(output_scale);
        parameters[5] = (int32_t)float_word(1.0e-6f);
        execute_complex(5u, width, sources, 2u, parameters, 1u,
                        COMPLEX_OUTPUT);
        for (item = 0u; item < width; ++item) {
            destination[(size_t)row * width + item] =
                (float)COMPLEX_OUTPUT[item] * output_scale;
        }
    }
}

static void q31_from_float(float value, int32_t *multiplier, int32_t *shift)
{
    union {
        float value;
        uint32_t word;
    } encoded;
    uint32_t exponent;
    uint32_t mantissa;

    if (value <= 0.0f) {
        *multiplier = 0;
        *shift = 0;
        return;
    }
    encoded.value = value;
    exponent = (encoded.word >> 23u) & 255u;
    mantissa = encoded.word & UINT32_C(0x7fffff);
    if (exponent == 0u) {
        int32_t normalization = 0;
        while ((mantissa & UINT32_C(0x800000)) == 0u &&
               mantissa != 0u) {
            mantissa <<= 1u;
            ++normalization;
        }
        *shift = -125 - normalization;
    } else {
        mantissa |= UINT32_C(0x800000);
        *shift = (int32_t)exponent - 126;
    }
    if (*shift < -31) {
        *multiplier = 0;
        *shift = 0;
    } else if (*shift > 0) {
        fail(28u);
    } else {
        *multiplier = (int32_t)(mantissa << 7u);
    }
}

static void add_in_place(float *destination, const float *source,
                         uint32_t count)
{
    const void *sources[2] = {COMPLEX_INPUT0, COMPLEX_INPUT1};
    uint32_t start;
    if (count == 0u || count % HIDDEN_SIZE != 0u) fail(29u);
    for (start = 0u; start < count; start += HIDDEN_SIZE) {
        int32_t parameters[16];
        int32_t multiplier0;
        int32_t multiplier1;
        int32_t multiplier_out;
        int32_t shift0;
        int32_t shift1;
        int32_t shift_out;
        int zero0;
        int zero1;
        float scale0 = quantize_complex_input(
            destination + start, HIDDEN_SIZE, 32767,
            COMPLEX_INPUT0, &zero0);
        float scale1 = quantize_complex_input(
            source + start, HIDDEN_SIZE, 32767,
            COMPLEX_INPUT1, &zero1);
        float maximum_scale;
        float output_scale;
        uint32_t index;

        if (zero0 && !zero1) scale0 = scale1;
        if (zero1 && !zero0) scale1 = scale0;
        maximum_scale = scale0 > scale1 ? scale0 : scale1;
        output_scale = scale0 + scale1;
        q31_from_float(scale0 / (2.0f * maximum_scale),
                       &multiplier0, &shift0);
        q31_from_float(scale1 / (2.0f * maximum_scale),
                       &multiplier1, &shift1);
        q31_from_float((2.0f * maximum_scale) /
                       (32768.0f * output_scale),
                       &multiplier_out, &shift_out);
        memset(parameters, 0, sizeof(parameters));
        parameters[0] = (int32_t)UINT32_C(0x31444151);
        parameters[4] = multiplier0;
        parameters[5] = multiplier1;
        parameters[6] = multiplier_out;
        parameters[7] = shift0;
        parameters[8] = shift1;
        parameters[9] = shift_out;
        parameters[10] = 15;
        parameters[11] = -32768;
        parameters[12] = 32767;
        execute_complex(2u, HIDDEN_SIZE, sources, 2u,
                        parameters, 1u, COMPLEX_OUTPUT);
        for (index = 0u; index < HIDDEN_SIZE; ++index) {
            destination[start + index] =
                (float)COMPLEX_OUTPUT[index] * output_scale;
        }
    }
}

static void embedding(const uint32_t *tokens, uint32_t rows)
{
    const tensor_view_t table = tensor(0u);
    uint32_t row;
    if (table.kind != 1u || table.rank != 2u ||
        table.shape[0] != VOCAB_SIZE || table.shape[1] != HIDDEN_SIZE) {
        fail(18u);
    }
    for (row = 0u; row < rows; ++row) {
        uint32_t item;
        if (tokens[row] >= VOCAB_SIZE) fail(19u);
        for (item = 0u; item < HIDDEN_SIZE; ++item) {
            VALUES[(size_t)row * HIDDEN_SIZE + item] = package_bfloat16(
                table.data_offset +
                ((uint64_t)tokens[row] * HIDDEN_SIZE + item) * 2u);
        }
    }
}

static void head_norm_and_rope(float *values, uint32_t rows,
                               uint32_t heads, uint32_t norm_index)
{
    const tensor_view_t weight = tensor(norm_index);
    const tensor_view_t coefficients = tensor(package_u32(96u) - 1u);
    const void *sources[3] = {
        COMPLEX_INPUT0, COMPLEX_INPUT1, COMPLEX_INPUT2
    };
    int gamma_zero;
    float gamma_scale;
    float output_scale;
    uint32_t item;
    uint32_t row;

    if (weight.kind != 1u || weight.rank != 1u ||
        weight.shape[0] != HEAD_DIM ||
        coefficients.kind != 5u || coefficients.rank != 2u ||
        coefficients.shape[0] < model_position + rows ||
        coefficients.shape[1] != HEAD_DIM) {
        fail(31u);
    }
    for (item = 0u; item < HEAD_DIM; ++item) {
        GAMMA[item] = package_bfloat16(
            weight.data_offset + (uint64_t)item * 2u);
    }
    gamma_scale = quantize_complex_input(
        GAMMA, HEAD_DIM, 32767, COMPLEX_INPUT1, &gamma_zero);
    output_scale = gamma_scale * 16.0f;
    for (row = 0u; row < rows; ++row) {
        uint32_t head;
        const uint64_t coefficient_offset = coefficients.data_offset +
            (uint64_t)(model_position + row) * HEAD_DIM * 2u;
        for (item = 0u; item < HEAD_DIM; ++item) {
            COMPLEX_INPUT2[item] = (int16_t)package_u16(
                coefficient_offset + (uint64_t)item * 2u);
        }
        for (head = 0u; head < heads; ++head) {
            float *vector = values +
                ((size_t)row * heads + head) * HEAD_DIM;
            int32_t parameters[16];
            int input_zero;
            const float input_scale = quantize_complex_input(
                vector, HEAD_DIM, 4095, COMPLEX_INPUT0, &input_zero);
            memset(parameters, 0, sizeof(parameters));
            parameters[0] = (int32_t)UINT32_C(0x314d4e51);
            parameters[1] = (int32_t)float_word(input_scale);
            parameters[2] = (int32_t)float_word(gamma_scale);
            parameters[4] = (int32_t)float_word(output_scale);
            parameters[5] = (int32_t)float_word(1.0e-6f);
            execute_complex(8u, HEAD_DIM, sources, 3u,
                            parameters, 1u, COMPLEX_OUTPUT);
            for (item = 0u; item < HEAD_DIM; ++item) {
                vector[item] =
                    (float)COMPLEX_OUTPUT[item] * output_scale;
            }
        }
    }
}

static float *kv_pointer(uint32_t layer, uint32_t value_select,
                         uint32_t token_index)
{
    const uint64_t scalar =
        (((uint64_t)layer * 2u + value_select) * MAX_CONTEXT_TOKENS +
         token_index) * KV_WIDTH;
    return (float *)(uintptr_t)(KV_BASE + scalar * sizeof(float));
}

static void causal_softmax(uint32_t visible)
{
    const void *sources[1] = {COMPLEX_INPUT0};
    const uint32_t bucket = visible <= 16u ? 16u : 32u;
    uint32_t index;

    if (visible == 0u || visible > MAX_CONTEXT_TOKENS) fail(30u);
    for (index = 0u; index < bucket; ++index) {
        if (index < visible) {
            int32_t value = round_nearest_even(attention_scores[index] * 256.0f);
            if (value < -32767) value = -32767;
            if (value > 32767) value = 32767;
            COMPLEX_INPUT0[index] = (int16_t)value;
        } else {
            COMPLEX_INPUT0[index] = INT16_MIN;
        }
    }
    execute_complex(6u, bucket, sources, 1u,
                    (const int32_t *)0, 0u, COMPLEX_OUTPUT);
    for (index = 0u; index < visible; ++index) {
        attention_scores[index] = (float)COMPLEX_OUTPUT[index] / 32767.0f;
    }
}

static void attention(uint32_t layer, uint32_t rows)
{
    const uint32_t cache_tokens = model_position + rows;
    const float factor = 0.08838834764831845f;
    uint32_t row;
#ifdef QWEN_CHAT_PROFILE_LAYERS
    uint64_t profile_start = read_cycle();
#endif

    linear(NORMALIZED, rows, layer_linear_index(layer, 0u), QUERY);
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.q_projection = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    linear(NORMALIZED, rows, layer_linear_index(layer, 1u), KEY);
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.k_projection = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    linear(NORMALIZED, rows, layer_linear_index(layer, 2u), VALUE);
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.v_projection = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    head_norm_and_rope(
        QUERY, rows, HEAD_COUNT, layer_norm_index(layer, 2u));
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.q_norm_rope = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    head_norm_and_rope(
        KEY, rows, KV_HEAD_COUNT, layer_norm_index(layer, 3u));
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.k_norm_rope = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif

    for (row = 0u; row < rows; ++row) {
        memcpy(kv_pointer(layer, 0u, model_position + row),
               KEY + (size_t)row * KV_WIDTH,
               KV_WIDTH * sizeof(float));
        memcpy(kv_pointer(layer, 1u, model_position + row),
               VALUE + (size_t)row * KV_WIDTH,
               KV_WIDTH * sizeof(float));
    }
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.kv_store = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    memset(CONTEXT, 0, (size_t)rows * QUERY_WIDTH * sizeof(float));
    for (row = 0u; row < rows; ++row) {
        const uint32_t visible = model_position + row + 1u;
        uint32_t head;
        for (head = 0u; head < HEAD_COUNT; ++head) {
            const uint32_t kv_head = head / (HEAD_COUNT / KV_HEAD_COUNT);
            const float *q = QUERY +
                ((size_t)row * HEAD_COUNT + head) * HEAD_DIM;
            float *destination = CONTEXT +
                ((size_t)row * HEAD_COUNT + head) * HEAD_DIM;
            uint32_t token_index;
            for (token_index = 0u; token_index < visible; ++token_index) {
                const float *k = kv_pointer(layer, 0u, token_index) +
                    (size_t)kv_head * HEAD_DIM;
                float dot = 0.0f;
                uint32_t item;
                for (item = 0u; item < HEAD_DIM; ++item) {
                    dot += q[item] * k[item];
                }
                attention_scores[token_index] = dot * factor;
            }
            causal_softmax(visible);
            for (token_index = 0u; token_index < visible; ++token_index) {
                const float probability = attention_scores[token_index];
                const float *v = kv_pointer(layer, 1u, token_index) +
                    (size_t)kv_head * HEAD_DIM;
                uint32_t item;
                for (item = 0u; item < HEAD_DIM; ++item) {
                    destination[item] += probability * v[item];
                }
            }
        }
    }
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.attention_core = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    (void)cache_tokens;
    linear(CONTEXT, rows, layer_linear_index(layer, 3u), PROJECTION);
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.o_projection = read_cycle() - profile_start;
#endif
}

static void feed_forward(uint32_t layer, uint32_t rows)
{
    const void *sources[2] = {COMPLEX_INPUT0, COMPLEX_INPUT1};
    uint32_t row;
#ifdef QWEN_CHAT_PROFILE_LAYERS
    uint64_t profile_start = read_cycle();
#endif
    linear(NORMALIZED, rows, layer_linear_index(layer, 4u), GATE);
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.gate_projection = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    linear(NORMALIZED, rows, layer_linear_index(layer, 5u), UP);
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.up_projection = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    for (row = 0u; row < rows; ++row) {
        int32_t parameters[32];
        int32_t multiplier;
        int32_t shift;
        int gate_zero;
        int up_zero;
        const float gate_scale = quantize_complex_input(
            GATE + (size_t)row * INTERMEDIATE_SIZE,
            INTERMEDIATE_SIZE, 32767, COMPLEX_INPUT0, &gate_zero);
        const float up_scale = quantize_complex_input(
            UP + (size_t)row * INTERMEDIATE_SIZE,
            INTERMEDIATE_SIZE, 32767, COMPLEX_INPUT1, &up_zero);
        const float output_scale = gate_scale * up_scale * 32767.0f;
        uint32_t index;

        q31_from_float(1.0f / 32767.0f, &multiplier, &shift);
        memset(parameters, 0, sizeof(parameters));
        parameters[0] = (int32_t)UINT32_C(0x31544151);
        parameters[1] = (int32_t)float_word(gate_scale);
        parameters[2] = (int32_t)float_word(gate_scale);
        parameters[5] = (int32_t)float_word(-80.0f);
        parameters[6] = (int32_t)float_word(80.0f);
        parameters[16] = (int32_t)UINT32_C(0x314c4d51);
        parameters[20] = multiplier;
        parameters[21] = shift;
        parameters[22] = -32768;
        parameters[23] = 32767;
        execute_complex(4u, INTERMEDIATE_SIZE, sources, 2u,
                        parameters, 2u, COMPLEX_OUTPUT);
        for (index = 0u; index < INTERMEDIATE_SIZE; ++index) {
            GATE[(size_t)row * INTERMEDIATE_SIZE + index] =
                (float)COMPLEX_OUTPUT[index] * output_scale;
        }
    }
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.swiglu = read_cycle() - profile_start;
    profile_start = read_cycle();
#endif
    linear(GATE, rows, layer_linear_index(layer, 6u), PROJECTION);
#ifdef QWEN_CHAT_PROFILE_LAYERS
    layer_profile.down_projection = read_cycle() - profile_start;
#endif
}

#ifdef QWEN_CHAT_PROFILE_LAYERS
static void emit_layer_profile(uint32_t layer, uint32_t rows, uint64_t total,
                               uint64_t input_norm, uint64_t residual1,
                               uint64_t post_norm, uint64_t residual2,
                               uint64_t layer_dma_copy_bytes,
                               uint64_t layer_dma_fill_bytes,
                               uint64_t layer_cpu_copy_bytes,
                               uint64_t layer_cpu_fill_bytes,
                               uint64_t layer_dma_fallbacks)
{
    uart_puts("SOC_QWEN_LAYER_PROFILE:layer=");
    uart_u64(layer);
    uart_puts(" rows=");
    uart_u64(rows);
    uart_puts(" total=");
    uart_u64(total);
    uart_puts(" input_norm=");
    uart_u64(input_norm);
    uart_puts(" q=");
    uart_u64(layer_profile.q_projection);
    uart_puts(" k=");
    uart_u64(layer_profile.k_projection);
    uart_puts(" v=");
    uart_u64(layer_profile.v_projection);
    uart_puts(" q_norm_rope=");
    uart_u64(layer_profile.q_norm_rope);
    uart_puts(" k_norm_rope=");
    uart_u64(layer_profile.k_norm_rope);
    uart_puts(" kv_store=");
    uart_u64(layer_profile.kv_store);
    uart_puts(" attention_core=");
    uart_u64(layer_profile.attention_core);
    uart_puts(" o=");
    uart_u64(layer_profile.o_projection);
    uart_puts(" residual1=");
    uart_u64(residual1);
    uart_puts(" post_norm=");
    uart_u64(post_norm);
    uart_puts(" gate=");
    uart_u64(layer_profile.gate_projection);
    uart_puts(" up=");
    uart_u64(layer_profile.up_projection);
    uart_puts(" swiglu=");
    uart_u64(layer_profile.swiglu);
    uart_puts(" down=");
    uart_u64(layer_profile.down_projection);
    uart_puts(" residual2=");
    uart_u64(residual2);
    uart_puts(" soc_dma_copy_bytes=");
    uart_u64(layer_dma_copy_bytes);
    uart_puts(" soc_dma_fill_bytes=");
    uart_u64(layer_dma_fill_bytes);
    uart_puts(" cpu_copy_bytes=");
    uart_u64(layer_cpu_copy_bytes);
    uart_puts(" cpu_fill_bytes=");
    uart_u64(layer_cpu_fill_bytes);
    uart_puts(" dma_large_fallbacks=");
    uart_u64(layer_dma_fallbacks);
    uart_putc('\n');
}
#endif

static void report_memory_profile(void)
{
    uart_puts("SOC_QWEN_MEMORY_PROFILE:soc_dma_copy_bytes=");
    uart_u64(soc_dma_copy_bytes);
    uart_puts(" soc_dma_fill_bytes=");
    uart_u64(soc_dma_fill_bytes);
    uart_puts(" cpu_copy_bytes=");
    uart_u64(cpu_copy_bytes);
    uart_puts(" cpu_fill_bytes=");
    uart_u64(cpu_fill_bytes);
    uart_puts(" dma_large_fallbacks=");
    uart_u64(dma_large_fallbacks);
    uart_putc('\n');
}

static void transformer_layers(uint32_t rows, uint32_t layer_limit)
{
    uint32_t layer;

#ifdef QWEN_CHAT_PROFILE_LAYERS
    uart_puts("SOC_QWEN_PROFILE_BEGIN:rows=");
    uart_u64(rows);
    uart_putc('\n');
#endif
    for (layer = 0u; layer < layer_limit; ++layer) {
#ifdef QWEN_CHAT_PROFILE_LAYERS
        uint64_t stage_start;
        uint64_t layer_start;
        uint64_t input_norm;
        uint64_t residual1;
        uint64_t post_norm;
        uint64_t residual2;
        uint64_t layer_dma_copy_start;
        uint64_t layer_dma_fill_start;
        uint64_t layer_cpu_copy_start;
        uint64_t layer_cpu_fill_start;
        uint64_t layer_dma_fallback_start;
        memset(&layer_profile, 0, sizeof(layer_profile));
        layer_dma_copy_start = soc_dma_copy_bytes;
        layer_dma_fill_start = soc_dma_fill_bytes;
        layer_cpu_copy_start = cpu_copy_bytes;
        layer_cpu_fill_start = cpu_fill_bytes;
        layer_dma_fallback_start = dma_large_fallbacks;
        layer_start = read_cycle();
        stage_start = layer_start;
#endif
        rms_norm(VALUES, NORMALIZED, rows, HIDDEN_SIZE,
                 layer_norm_index(layer, 0u));
#ifdef QWEN_CHAT_PROFILE_LAYERS
        input_norm = read_cycle() - stage_start;
        stage_start = read_cycle();
#endif
        attention(layer, rows);
        add_in_place(VALUES, PROJECTION, rows * HIDDEN_SIZE);
#ifdef QWEN_CHAT_PROFILE_LAYERS
        residual1 = read_cycle() - stage_start -
            layer_profile.q_projection - layer_profile.k_projection -
            layer_profile.v_projection - layer_profile.q_norm_rope -
            layer_profile.k_norm_rope - layer_profile.kv_store -
            layer_profile.attention_core - layer_profile.o_projection;
        stage_start = read_cycle();
#endif
        rms_norm(VALUES, NORMALIZED, rows, HIDDEN_SIZE,
                 layer_norm_index(layer, 1u));
#ifdef QWEN_CHAT_PROFILE_LAYERS
        post_norm = read_cycle() - stage_start;
        stage_start = read_cycle();
#endif
        feed_forward(layer, rows);
        add_in_place(VALUES, PROJECTION, rows * HIDDEN_SIZE);
#ifdef QWEN_CHAT_PROFILE_LAYERS
        residual2 = read_cycle() - stage_start -
            layer_profile.gate_projection - layer_profile.up_projection -
            layer_profile.swiglu - layer_profile.down_projection;
        emit_layer_profile(layer, rows, read_cycle() - layer_start,
                           input_norm, residual1, post_norm, residual2,
                           soc_dma_copy_bytes - layer_dma_copy_start,
                           soc_dma_fill_bytes - layer_dma_fill_start,
                           cpu_copy_bytes - layer_cpu_copy_start,
                           cpu_fill_bytes - layer_cpu_fill_start,
                           dma_large_fallbacks - layer_dma_fallback_start);
#endif
    }
}

#ifndef QWEN_CHAT_PROFILE_ONLY
static uint32_t forward_argmax(const uint32_t *tokens, uint32_t rows)
{
    uint32_t maximum_token;
    uint32_t chunk;

    if (rows == 0u || rows > PREFILL_ROWS ||
        model_position + rows > MAX_CONTEXT_TOKENS) {
        fail(20u);
    }
    embedding(tokens, rows);
    transformer_layers(rows, LAYER_COUNT);
    rms_norm(VALUES + (size_t)(rows - 1u) * HIDDEN_SIZE,
             NORMALIZED, 1u, HIDDEN_SIZE, 113u);
    model_position += rows;

    for (chunk = 0u; chunk < (VOCAB_SIZE + VOCAB_CHUNK - 1u) / VOCAB_CHUNK;
         ++chunk) {
        const uint32_t start = chunk * VOCAB_CHUNK;
        linear(NORMALIZED, 1u, 506u + chunk * 2u, LOGITS + start);
    }
    {
        const void *sources[1] = {LOGITS};
        execute_complex(10u, VOCAB_SIZE, sources, 1u,
                        (const int32_t *)0, 0u, &maximum_token);
    }
    return maximum_token;
}

static int terminal_token(uint32_t token)
{
    return token == package_u32(80u) || token == package_u32(84u) ||
        token == package_u32(92u) || token == 151667u || token == 151668u;
}

static void emit_token(uint32_t token)
{
    const uint64_t table = package_u64(120u);
    const uint64_t row = table + (uint64_t)token * VOCAB_RECORD_BYTES;
    const uint64_t offset = package_u64(row);
    const uint32_t bytes = package_u32(row + 8u);
    const uint32_t flags = package_u32(row + 12u);
    uint32_t index;
    if ((flags & 1u) != 0u) return;
    for (index = 0u; index < bytes; ++index) {
        uart_putc((char)package_u8(offset + index));
    }
}

static void report_performance(uint64_t cycles, uint32_t tokens)
{
    const uint64_t seconds = cycles / UINT64_C(100000000);
    const uint64_t microseconds =
        (cycles % UINT64_C(100000000)) / UINT64_C(100);
    uint64_t rate_millionths = 0u;
    if (cycles != 0u) {
        rate_millionths = (uint64_t)tokens * UINT64_C(100000000) *
            UINT64_C(1000000) / cycles;
    }
    uart_puts("SOC_QWEN_CHAT_PERF:tokens=");
    uart_u64(tokens);
    uart_puts(" cycles=");
    uart_u64(cycles);
    uart_puts(" time_100mhz_s=");
    uart_u64(seconds);
    uart_putc('.');
    uart_fixed6(microseconds);
    uart_puts(" token_per_s=");
    uart_u64(rate_millionths / UINT64_C(1000000));
    uart_putc('.');
    uart_fixed6(rate_millionths % UINT64_C(1000000));
    uart_putc('\n');
}
#endif

#ifdef QWEN_CHAT_TEMPLATE_SMOKE
static uint32_t raw_output_hash(uint32_t count)
{
    const int32_t *values = (const int32_t *)(uintptr_t)RAW_OUTPUT_BASE;
    uint32_t hash = UINT32_C(2166136261);
    uint32_t index;
    for (index = 0u; index < count; ++index) {
        const uint32_t word = (uint32_t)values[index];
        uint32_t lane;
        for (lane = 0u; lane < 4u; ++lane) {
            hash ^= (uint8_t)(word >> (lane * 8u));
            hash *= UINT32_C(16777619);
        }
    }
    return hash;
}

static void run_template_smoke(void)
{
    const uint32_t token_id = 151643u;
    const tensor_view_t weight = tensor(114u);
    const tensor_view_t scale = tensor(115u);
    matrix_program_t *program;
    embedding(&token_id, 1u);
    rms_norm(VALUES, NORMALIZED, 1u, HIDDEN_SIZE, 1u);
    quantize_group(NORMALIZED, 1u, HIDDEN_SIZE, 0u, 4u, 1u);
    memset(GATE, 0, 384u * sizeof(float));
    program = matrix_template(1u, 384u, 4u);
    execute_matrix_group(
        program, &weight, &scale, 1u, weight.shape[0], 0u, 0u, GATE);
    if (raw_output_hash(384u) != UINT32_C(0xc2e89e2b)) {
        fail(200u);
    }
    report_memory_profile();
    uart_puts("SOC_QWEN_CHAT_TEMPLATE_SMOKE_PASS\n");
    uart_puts("SOC_QWEN_CHAT_PASS\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}
#endif

int main(void)
{
    static const uint32_t prompt_tokens[] = {
        151644u, 872u, 198u, 108386u, 151645u, 198u,
        151644u, 77091u, 198u, 151667u, 271u, 151668u, 271u
    };
    static const uint64_t expected_magic = UINT64_C(0x00544f4155504e51);
    uint32_t current_tokens[PREFILL_ROWS];
    uint32_t current_rows =
        (uint32_t)(sizeof(prompt_tokens) / sizeof(prompt_tokens[0]));
#ifndef QWEN_CHAT_PROFILE_ONLY
    uint32_t generated_tokens = 0u;
#endif
    uint32_t index;
#ifndef QWEN_CHAT_PROFILE_ONLY
    uint64_t cycle_start;
    uint64_t cycle_end;
#endif

    uart_init();
    uart_puts("SOC_QWEN_CHAT_BOOT\n");
    if (package_u64(0u) != expected_magic ||
        package_u32(8u) != HEADER_BYTES ||
        package_u64(16u) < HEADER_BYTES ||
        package_u64(16u) > QWEN_PACKAGE_MAX_BYTES ||
        package_u32(24u) != HIDDEN_SIZE ||
        package_u32(28u) != INTERMEDIATE_SIZE ||
        package_u32(32u) != LAYER_COUNT ||
        package_u32(36u) != HEAD_COUNT ||
        package_u32(40u) != KV_HEAD_COUNT ||
        package_u32(44u) != HEAD_DIM ||
        package_u32(48u) != VOCAB_SIZE ||
        package_u32(56u) != VOCAB_CHUNK ||
        package_u32(160u) != GROUP_SIZE) {
        fail(1u);
    }
    for (index = 0u; index < current_rows; ++index) {
        current_tokens[index] = prompt_tokens[index];
    }
    npu_soc_platform_init(&npu_platform, &npu_driver, UINT32_C(100000000));
    dma_memory_enabled = 1u;
    if (npu_soc_tvm_runtime_register(
            &npu_platform, &npu_driver,
            (void *)(uintptr_t)NPU_ARENA_BASE,
            NPU_ARENA_BYTES) != NPU_DRV_OK) {
        fail(2u);
    }

#ifdef QWEN_CHAT_TEMPLATE_SMOKE
    run_template_smoke();
#endif

#ifdef QWEN_CHAT_PROFILE_ONLY
    if (QWEN_CHAT_PROFILE_ROWS == 0u ||
        QWEN_CHAT_PROFILE_ROWS > current_rows ||
        QWEN_CHAT_PROFILE_LAYER_LIMIT == 0u ||
        QWEN_CHAT_PROFILE_LAYER_LIMIT > LAYER_COUNT) {
        fail(201u);
    }
    current_rows = QWEN_CHAT_PROFILE_ROWS;
    embedding(current_tokens, current_rows);
    transformer_layers(current_rows, QWEN_CHAT_PROFILE_LAYER_LIMIT);
    report_memory_profile();
    uart_puts("SOC_QWEN_CHAT_PROFILE_PASS\n");
    uart_puts("SOC_QWEN_CHAT_PASS\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
#else
    uart_puts("User: 你好\nSOC_QWEN_CHAT_PROGRESS:prefill\n");
    cycle_start = read_cycle();
    for (index = 0u; index < MAX_NEW_TOKENS; ++index) {
        uint32_t token;
        token = forward_argmax(current_tokens, current_rows);
        if (terminal_token(token)) {
            break;
        }
        if (index == 0u) {
            uart_puts("Qwen: ");
        }
        emit_token(token);
        ++generated_tokens;
        current_tokens[0] = token;
        current_rows = 1u;
    }
    cycle_end = read_cycle();
    uart_putc('\n');
    report_performance(cycle_end - cycle_start, generated_tokens);
    report_memory_profile();
    npu_soc_tvm_runtime_unregister(&npu_platform);
    uart_puts("SOC_QWEN_CHAT_PASS\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
#endif
}
