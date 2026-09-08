#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_QUERY_L1 0x52800u
#define TEST_SCORE_L1 0xa0000u
#define TEST_PROBABILITY_L1 0xb0000u
#define TEST_CONTEXT_L1 0x57400u
#define TEST_QUERY_BYTES 1024u
#define TEST_CONTEXT_BYTES 1024u

static uint8_t *read_file(const char *path, size_t *bytes)
{
    FILE *stream = fopen(path, "rb");
    long size;
    uint8_t *data;

    if (stream == NULL || fseek(stream, 0, SEEK_END) != 0) return NULL;
    size = ftell(stream);
    if (size <= 0 || fseek(stream, 0, SEEK_SET) != 0) {
        fclose(stream);
        return NULL;
    }
    data = (uint8_t *)malloc((size_t)size);
    if (data == NULL || fread(data, 1, (size_t)size, stream) != (size_t)size) {
        free(data);
        fclose(stream);
        return NULL;
    }
    fclose(stream);
    *bytes = (size_t)size;
    return data;
}

static uint64_t load_u64(const uint8_t *source)
{
    uint64_t value = 0;
    uint32_t index;

    for (index = 0u; index < 8u; ++index) {
        value |= (uint64_t)source[index] << (index * 8u);
    }
    return value;
}

static int command_changes_address_window(const uint8_t *command)
{
    const uint8_t opcode = (uint8_t)(load_u64(command + 8u) >> 58u);
    return opcode == 44u || opcode == 46u;
}

static int run_commands(npu_model_t *model,
                        const npu_config_t *config,
                        const uint8_t *commands,
                        uint32_t command_count)
{
    uint32_t command_offset = 0u;

    while (command_offset < command_count) {
        uint32_t batch = command_count - command_offset;
        uint32_t index;

        if (batch > config->task_entries) batch = config->task_entries;
        if (command_changes_address_window(commands + command_offset * 16u)) {
            batch = 1u;
        } else {
            for (index = 1u; index < batch; ++index) {
                if (command_changes_address_window(
                        commands + (command_offset + index) * 16u)) {
                    batch = index;
                    break;
                }
            }
        }
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command =
                commands + (command_offset + index) * 16u;
            if (npu_model_submit_wire(
                    model, load_u64(command), load_u64(command + 8u)) !=
                NPU_STATUS_SUCCESS) {
                return -1;
            }
        }
        if (npu_model_run(model, UINT64_C(100000000)) != NPU_STATUS_SUCCESS) {
            return -1;
        }
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command =
                commands + (command_offset + index) * 16u;
            const uint16_t command_id =
                (uint16_t)((load_u64(command + 8u) >> 48u) & 0x3ffu);
            npu_task_result_t result;

            if (npu_model_query(model, command_id, 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "attention core command failed index=%" PRIu32
                        " id=%u status=%u fault=0x%" PRIx64 "\n",
                        command_offset + index, (unsigned)command_id,
                        (unsigned)result.status, result.fault_addr);
                return -1;
            }
        }
        command_offset += batch;
    }
    return 0;
}

int main(int argc, char **argv)
{
    size_t command_bytes = 0u;
    size_t weight_bytes = 0u;
    size_t kv_bytes = 0u;
    size_t query_bytes = 0u;
    size_t expected_bytes = 0u;
    uint8_t *commands;
    uint8_t *weights;
    uint8_t *kv;
    uint8_t *query;
    uint8_t *expected;
    uint8_t *ddr;
    uint8_t *l1;
    uint64_t bases[6] = {0};
    uint64_t kv_base;
    uint64_t ddr_bytes;
    uint32_t valid_tokens;
    uint32_t expected_probability;
    uint32_t row_stride;
    uint32_t command_count;
    uint32_t head;
    uint32_t token;
    npu_model_t model;
    npu_config_t config;

    if (argc != 8) return 2;
    commands = read_file(argv[1], &command_bytes);
    weights = read_file(argv[2], &weight_bytes);
    kv = read_file(argv[3], &kv_bytes);
    query = read_file(argv[4], &query_bytes);
    expected = read_file(argv[5], &expected_bytes);
    valid_tokens = (uint32_t)strtoul(argv[6], NULL, 0);
    expected_probability = (uint32_t)strtoul(argv[7], NULL, 0);
    kv_base = ((uint64_t)weight_bytes + 7u) & ~UINT64_C(7);
    ddr_bytes = kv_base + (uint64_t)kv_bytes + 8u;
    ddr = (uint8_t *)calloc(1u, (size_t)ddr_bytes);
    l1 = (uint8_t *)calloc(1u, TEST_L1_BYTES);
    if (commands == NULL || weights == NULL || kv == NULL || query == NULL ||
        expected == NULL || ddr == NULL || l1 == NULL ||
        command_bytes == 0u || command_bytes % 16u != 0u ||
        query_bytes != TEST_QUERY_BYTES ||
        expected_bytes != TEST_CONTEXT_BYTES ||
        valid_tokens == 0u || valid_tokens > 4096u ||
        expected_probability > 127u) {
        return 3;
    }
    row_stride = (valid_tokens + 15u) & ~15u;
    memcpy(ddr, weights, weight_bytes);
    memcpy(ddr + kv_base, kv, kv_bytes);
    memcpy(l1 + TEST_QUERY_L1, query, query_bytes);
    bases[2] = 0u;
    bases[5] = kv_base;

    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(&model, &config, l1, TEST_L1_BYTES, ddr,
                       (size_t)ddr_bytes) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0u, ddr_bytes - 8u) != NPU_STATUS_SUCCESS) {
        return 4;
    }
    command_count = (uint32_t)(command_bytes / 16u);
    if (run_commands(&model, &config, commands, command_count) != 0) return 5;

    for (head = 0u; head < 16u; ++head) {
        const uint8_t score = l1[TEST_SCORE_L1 + head * row_stride];
        for (token = 0u; token < valid_tokens; ++token) {
            if (l1[TEST_SCORE_L1 + head * row_stride + token] != score) {
                fprintf(stderr, "non-uniform QK row head=%" PRIu32 "\n", head);
                return 6;
            }
            if (l1[TEST_PROBABILITY_L1 + head * row_stride + token] !=
                    (uint8_t)expected_probability) {
                fprintf(stderr,
                        "softmax mismatch head=%" PRIu32 " token=%" PRIu32
                        " expected=%" PRIu32 " actual=%u\n",
                        head, token, expected_probability,
                        (unsigned)l1[
                            TEST_PROBABILITY_L1 + head * row_stride + token]);
                return 7;
            }
        }
    }
    if (memcmp(l1 + TEST_CONTEXT_L1, expected, TEST_CONTEXT_BYTES) != 0) {
        for (token = 0u; token < TEST_CONTEXT_BYTES; ++token) {
            if (l1[TEST_CONTEXT_L1 + token] != expected[token]) {
                fprintf(stderr,
                        "context mismatch element=%" PRIu32
                        " expected=%d actual=%d\n",
                        token, (int)(int8_t)expected[token],
                        (int)(int8_t)l1[TEST_CONTEXT_L1 + token]);
                break;
            }
        }
        return 8;
    }
    printf("LFM2 tiled Attention core: T=%" PRIu32
           " GQA QK/Softmax/PV exact, commands=%" PRIu32
           " cycles=%" PRIu64 "\n",
           valid_tokens, command_count, model.cycle);
    free(commands);
    free(weights);
    free(kv);
    free(query);
    free(expected);
    free(ddr);
    free(l1);
    return 0;
}
