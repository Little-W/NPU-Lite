#include "npu_soc.h"
#include "npu_soc_platform.h"
#include "qwen3_q_checkpoint_model_static_aot.h"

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
#define NPU_DMA_ARENA_BYTES (32u * 1024u)

extern unsigned char __npu_dma_start[];
extern unsigned char __npu_dma_end[];

static float layer_values[QWEN_HIDDEN_SIZE];
static float layer_norm_weight[QWEN_HIDDEN_SIZE];
static uint8_t npu_dma_arena[NPU_DMA_ARENA_BYTES]
    __attribute__((section(".npu_dma.runtime"), aligned(256)));
static uint8_t q_group0_input[16];
static int32_t q_group0_output[16];
static int baremetal_errno;

/* Newlib libm references this hook even though valid RMSNorm inputs cannot
 * raise a domain error.  Keep the freestanding image independent of libc. */
int *__errno(void)
{
    return &baremetal_errno;
}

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

static uint32_t fnv1a_int32_array(const int32_t *values, uint32_t count)
{
    uint32_t hash = FNV1A_OFFSET;
    uint32_t index;

    for (index = 0u; index < count; index++) {
        uint32_t bits = (uint32_t)values[index];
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

static float quantize_q_group0(void)
{
    float maximum = 0.0f;
    float scale;
    uint32_t index;

    for (index = 0u; index < 32u; index++) {
        float magnitude = layer_values[index] < 0.0f ?
            -layer_values[index] : layer_values[index];
        if (magnitude > maximum) {
            maximum = magnitude;
        }
    }
    scale = maximum / 7.0f;
    for (index = 0u; index < 32u; index += 2u) {
        float scaled0 = layer_values[index] / scale;
        float scaled1 = layer_values[index + 1u] / scale;
        int32_t value0 = (int32_t)(scaled0 >= 0.0f ?
            scaled0 + 0.5f : scaled0 - 0.5f);
        int32_t value1 = (int32_t)(scaled1 >= 0.0f ?
            scaled1 + 0.5f : scaled1 - 0.5f);

        if (value0 < -7) value0 = -7;
        if (value0 > 7) value0 = 7;
        if (value1 < -7) value1 = -7;
        if (value1 > 7) value1 = 7;
        q_group0_input[index / 2u] =
            (uint8_t)((uint32_t)value0 & 0x0fu) |
            (uint8_t)(((uint32_t)value1 & 0x0fu) << 4u);
    }
    return scale;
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
    static const uint8_t expected_q_group0_input[16] = {
        0x70u, 0xd0u, 0x63u, 0xccu, 0x0fu, 0x1fu, 0xe3u, 0x3bu,
        0x2du, 0xe1u, 0x01u, 0xe0u, 0x10u, 0x41u, 0x3eu, 0x03u
    };
    static const int32_t expected_q_group0_output[16] = {
        19, 46, 37, -4, 23, -3, -41, -25,
        -4, 19, 22, 2, 58, -4, 6, -26
    };
    npu_soc_platform_t platform;
    npu_driver_t driver;
    npu_static_aot_tensor_t inputs[QWEN3_Q_CHECKPOINT_INPUT_COUNT];
    npu_static_aot_tensor_t outputs[QWEN3_Q_CHECKPOINT_OUTPUT_COUNT];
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
    uint32_t q_output_hash;
    float rms_inverse;
    float q_scale;
    int32_t status;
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
    q_scale = quantize_q_group0();

    checkpoint("HEADER_FNV1A", header_hash);
    checkpoint("TENSOR_TABLE_FNV1A", tensor_table_hash);
    checkpoint("EMBED_TOKEN_151643_FNV1A", embedding_hash);
    checkpoint("LAYER0_INPUT_NORM_FNV1A", input_norm_hash);
    checkpoint("LAYER0_Q_INT4_HEAD_FNV1A", q_weight_hash);
    checkpoint("LAYER0_Q_SCALE_HEAD_FNV1A", q_scale_hash);
    checkpoint("LAYER0_GATE_INT8_HEAD_FNV1A", gate_weight_hash);
    checkpoint("LAYER0_RMS_INVERSE_BITS", float_bits(rms_inverse));
    checkpoint("LAYER0_RMS_OUTPUT_FNV1A", rms_hash);
    checkpoint("LAYER0_Q_G0_A_SCALE_BITS", float_bits(q_scale));

    if (header_hash != UINT32_C(0x170bc826) ||
        tensor_table_hash != UINT32_C(0x1268f563) ||
        embedding_hash != UINT32_C(0x11d8a38f) ||
        input_norm_hash != UINT32_C(0xc599cfe3) ||
        q_weight_hash != UINT32_C(0x6e3ba92d) ||
        q_scale_hash != UINT32_C(0xc663119d) ||
        gate_weight_hash != UINT32_C(0x5063330e) ||
        float_bits(rms_inverse) != UINT32_C(0x41ffc018) ||
        rms_hash != UINT32_C(0xc4a8b0e2) ||
        float_bits(q_scale) != UINT32_C(0x3dea1a13)) {
        fail(UINT32_C(0x05));
    }
    for (index = 0u; index < sizeof(q_group0_input); index++) {
        if (q_group0_input[index] != expected_q_group0_input[index]) {
            fail(UINT32_C(0x06));
        }
    }
    if ((uintptr_t)__npu_dma_start != (uintptr_t)npu_dma_arena ||
        (uintptr_t)__npu_dma_end - (uintptr_t)__npu_dma_start !=
            NPU_DMA_ARENA_BYTES ||
        ((uintptr_t)npu_dma_arena & 255u) != 0u) {
        fail(UINT32_C(0x07));
    }

    memset(q_group0_output, 0xa5, sizeof(q_group0_output));
    npu_soc_platform_init(&platform, &driver, UINT32_C(1000000));
    if (npu_soc_tvm_runtime_register(
            &platform, &driver, npu_dma_arena,
            sizeof(npu_dma_arena)) != NPU_DRV_OK) {
        fail(UINT32_C(0x08));
    }
    inputs[0].data = q_group0_input;
    inputs[0].bytes = sizeof(q_group0_input);
    outputs[0].data = q_group0_output;
    outputs[0].bytes = sizeof(q_group0_output);
    status = qwen3_q_checkpoint_run(
        inputs, QWEN3_Q_CHECKPOINT_INPUT_COUNT,
        outputs, QWEN3_Q_CHECKPOINT_OUTPUT_COUNT,
        (void *)0, 0u);
    npu_soc_tvm_runtime_unregister(&platform);
    if (status != 0) {
        fail(UINT32_C(0x20) + ((uint32_t)(-status) & 0x0fu));
    }
    for (index = 0u; index < 16u; index++) {
        if (q_group0_output[index] != expected_q_group0_output[index]) {
            fail(UINT32_C(0x30) + index);
        }
    }
    q_output_hash = fnv1a_int32_array(q_group0_output, 16u);
    checkpoint("LAYER0_Q_G0_INT32_FNV1A", q_output_hash);
    if (q_output_hash != UINT32_C(0xf9e87bbd)) {
        fail(UINT32_C(0x40));
    }

    uart_puts("SOC_QWEN_PACKAGE_PASS\n");
    for (;;) {
        __asm__ volatile ("wfi");
    }
}
