#include <stddef.h>
#include <stdint.h>
#include <math.h>

#define UART0_BASE_ADDR UINT64_C(0x84004000)
#define UART_THR_OFFSET 0u
#define UART_DLL_OFFSET 0u
#define UART_DLM_OFFSET 4u
#define UART_LCR_OFFSET 12u
#define UART_LSR_OFFSET 20u
#define QWEN_PACKAGE_BASE UINT64_C(0x0000001000000000)
#define QWEN_PACKAGE_BYTES UINT64_C(822013568)
#define QWEN_HEADER_BYTES 192u
#define QWEN_TENSOR_RECORD_BYTES 112u
#define FNV1A_OFFSET UINT32_C(2166136261)
#define FNV1A_PRIME UINT32_C(16777619)
#define QWEN_HIDDEN_SIZE 1024u

static float layer_values[QWEN_HIDDEN_SIZE];
static float layer_norm_weight[QWEN_HIDDEN_SIZE];
static int baremetal_errno;

/* Newlib libm references this hook even though valid RMSNorm inputs cannot
 * raise a domain error.  Keep the freestanding image independent of libc. */
int *__errno(void)
{
    return &baremetal_errno;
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

static void uart_hex32(uint32_t value)
{
    unsigned int shift;

    for (shift = 28u;; shift -= 4u) {
        unsigned int digit = (unsigned int)((value >> shift) & 15u);
        uart_putc((char)(digit < 10u ? '0' + digit : 'A' + digit - 10u));
        if (shift == 0u) {
            break;
        }
    }
}

static void fail(uint32_t code)
{
    uart_puts("SOC_QWEN_PACKAGE_FAIL:");
    uart_hex32(code);
    uart_putc('\n');
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

void npu_smoke_trap(uint64_t cause, uint64_t pc)
{
    (void)pc;
    uart_puts("SOC_QWEN_PACKAGE_FAIL:TRAP:");
    uart_hex32((uint32_t)cause);
    uart_putc('\n');
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

static uint64_t package_u64(uint64_t offset)
{
    const volatile uint64_t *address =
        (const volatile uint64_t *)(uintptr_t)(QWEN_PACKAGE_BASE + offset);
    return *address;
}

static uint32_t package_u32(uint64_t offset)
{
    uint64_t aligned = offset & ~UINT64_C(7);
    unsigned int shift = (unsigned int)(offset & UINT64_C(7)) * 8u;
    return (uint32_t)(package_u64(aligned) >> shift);
}

static uint32_t fnv1a_range(uint64_t offset, uint64_t bytes)
{
    uint32_t hash = FNV1A_OFFSET;
    uint64_t cursor;

    for (cursor = 0u; cursor < bytes; cursor += 8u) {
        uint64_t word = package_u64(offset + cursor);
        unsigned int lane;
        unsigned int lanes = (bytes - cursor < 8u) ?
            (unsigned int)(bytes - cursor) : 8u;
        for (lane = 0u; lane < lanes; lane++) {
            hash ^= (uint8_t)(word >> (lane * 8u));
            hash *= FNV1A_PRIME;
        }
    }
    return hash;
}

static float bfloat16_to_float(uint16_t value)
{
    union {
        uint32_t bits;
        float value;
    } decoded;

    decoded.bits = (uint32_t)value << 16u;
    return decoded.value;
}

static uint32_t float_bits(float value)
{
    union {
        float value;
        uint32_t bits;
    } encoded;

    encoded.value = value;
    return encoded.bits;
}

static uint32_t fnv1a_float_array(const float *values, uint32_t count)
{
    uint32_t hash = FNV1A_OFFSET;
    uint32_t index;

    for (index = 0u; index < count; index++) {
        uint32_t bits = float_bits(values[index]);
        unsigned int lane;
        for (lane = 0u; lane < 4u; lane++) {
            hash ^= (uint8_t)(bits >> (lane * 8u));
            hash *= FNV1A_PRIME;
        }
    }
    return hash;
}

static float layer0_input_rmsnorm(void)
{
    const uint64_t embedding_offset = UINT64_C(316671616);
    const uint64_t norm_offset = UINT64_C(317271680);
    double sum = 0.0;
    uint32_t index;
    float inverse;

    for (index = 0u; index < QWEN_HIDDEN_SIZE; index += 4u) {
        uint64_t embedding_word = package_u64(
            embedding_offset + (uint64_t)index * 2u);
        uint64_t norm_word = package_u64(
            norm_offset + (uint64_t)index * 2u);
        unsigned int lane;
        for (lane = 0u; lane < 4u; lane++) {
            float value = bfloat16_to_float(
                (uint16_t)(embedding_word >> (lane * 16u)));
            layer_values[index + lane] = value;
            layer_norm_weight[index + lane] = bfloat16_to_float(
                (uint16_t)(norm_word >> (lane * 16u)));
            sum += (double)value * (double)value;
        }
    }
    inverse = 1.0f / sqrtf(
        (float)(sum / (double)QWEN_HIDDEN_SIZE) + 1.0e-6f);
    for (index = 0u; index < QWEN_HIDDEN_SIZE; index++) {
        layer_values[index] *= inverse * layer_norm_weight[index];
    }
    return inverse;
}

static void checkpoint(const char *name, uint32_t value)
{
    uart_puts("SOC_QWEN_CHECKPOINT:");
    uart_puts(name);
    uart_putc(':');
    uart_hex32(value);
    uart_putc('\n');
}

int main(void)
{
    static const uint64_t expected_magic = UINT64_C(0x00544f4155504e51);
    uint64_t tensor_table_offset;
    uint32_t tensor_count;
    uint32_t kind_count[5] = {0u, 0u, 0u, 0u, 0u};
    uint32_t header_hash;
    uint32_t tensor_table_hash;
    uint32_t embedding_hash;
    uint32_t input_norm_hash;
    uint32_t q_weight_hash;
    uint32_t q_scale_hash;
    uint32_t gate_weight_hash;
    uint32_t rms_hash;
    float rms_inverse;
    uint32_t index;

    uart_init();
    uart_puts("SOC_QWEN_PACKAGE_BOOT\n");
    if (package_u64(0u) != expected_magic ||
        package_u32(8u) != QWEN_HEADER_BYTES ||
        package_u64(16u) != QWEN_PACKAGE_BYTES) {
        fail(UINT32_C(0x01));
    }
    if (package_u32(24u) != 1024u ||
        package_u32(28u) != 3072u ||
        package_u32(32u) != 28u ||
        package_u32(36u) != 16u ||
        package_u32(40u) != 8u ||
        package_u32(44u) != 128u ||
        package_u32(48u) != 151936u ||
        package_u32(52u) != 4u ||
        package_u32(160u) != 32u) {
        fail(UINT32_C(0x02));
    }
    tensor_count = package_u32(96u);
    tensor_table_offset = package_u64(112u);
    if (tensor_count != 582u || tensor_table_offset != 192u) {
        fail(UINT32_C(0x03));
    }

    for (index = 0u; index < tensor_count; index++) {
        uint64_t record = tensor_table_offset +
            (uint64_t)index * QWEN_TENSOR_RECORD_BYTES;
        uint32_t kind = package_u32(record + 72u);
        uint32_t rank = package_u32(record + 76u);
        uint64_t data_offset = package_u64(record + 96u);
        uint64_t data_bytes = package_u64(record + 104u);
        if (kind < 1u || kind > 4u || rank < 1u || rank > 3u ||
            data_bytes == 0u || (data_offset & 63u) != 0u ||
            data_offset > QWEN_PACKAGE_BYTES ||
            data_bytes > QWEN_PACKAGE_BYTES - data_offset) {
            fail(UINT32_C(0x1000) + index);
        }
        kind_count[kind]++;
    }
    if (kind_count[1] != 114u || kind_count[2] != 84u ||
        kind_count[3] != 234u || kind_count[4] != 150u) {
        fail(UINT32_C(0x04));
    }

    header_hash = fnv1a_range(0u, QWEN_HEADER_BYTES);
    tensor_table_hash = fnv1a_range(
        tensor_table_offset,
        (uint64_t)tensor_count * QWEN_TENSOR_RECORD_BYTES);
    embedding_hash = fnv1a_range(UINT64_C(316671616), UINT64_C(2048));
    input_norm_hash = fnv1a_range(UINT64_C(317271680), UINT64_C(2048));
    q_weight_hash = fnv1a_range(UINT64_C(317402752), UINT64_C(4096));
    q_scale_hash = fnv1a_range(UINT64_C(318451328), UINT64_C(4096));
    gate_weight_hash = fnv1a_range(UINT64_C(321334912), UINT64_C(4096));
    rms_inverse = layer0_input_rmsnorm();
    rms_hash = fnv1a_float_array(layer_values, QWEN_HIDDEN_SIZE);

    checkpoint("HEADER_FNV1A", header_hash);
    checkpoint("TENSOR_TABLE_FNV1A", tensor_table_hash);
    checkpoint("EMBED_TOKEN_151643_FNV1A", embedding_hash);
    checkpoint("LAYER0_INPUT_NORM_FNV1A", input_norm_hash);
    checkpoint("LAYER0_Q_INT4_HEAD_FNV1A", q_weight_hash);
    checkpoint("LAYER0_Q_SCALE_HEAD_FNV1A", q_scale_hash);
    checkpoint("LAYER0_GATE_INT8_HEAD_FNV1A", gate_weight_hash);
    checkpoint("LAYER0_RMS_INVERSE_BITS", float_bits(rms_inverse));
    checkpoint("LAYER0_RMS_OUTPUT_FNV1A", rms_hash);

    if (header_hash != UINT32_C(0x170bc826) ||
        tensor_table_hash != UINT32_C(0x1268f563) ||
        embedding_hash != UINT32_C(0x11d8a38f) ||
        input_norm_hash != UINT32_C(0xc599cfe3) ||
        q_weight_hash != UINT32_C(0x6e3ba92d) ||
        q_scale_hash != UINT32_C(0xc663119d) ||
        gate_weight_hash != UINT32_C(0x5063330e) ||
        float_bits(rms_inverse) != UINT32_C(0x41ffc018) ||
        rms_hash != UINT32_C(0xc4a8b0e2)) {
        fail(UINT32_C(0x05));
    }

    uart_puts("SOC_QWEN_PACKAGE_PASS\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}
