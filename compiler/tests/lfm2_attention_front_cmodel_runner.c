#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_POSITION_L1 0x00000u
#define TEST_INPUT_L1 0x6a000u
#define TEST_QUERY_L1 0x52800u
#define TEST_KEY_L1 0x52c00u
#define TEST_VALUE_L1 0x50600u
#define TEST_QUERY_BYTES 1024u
#define TEST_KV_BYTES 512u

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
    for (index = 0; index < 8u; ++index) {
        value |= (uint64_t)source[index] << (index * 8u);
    }
    return value;
}

static int command_changes_address_window(const uint8_t *command)
{
    const uint8_t opcode = (uint8_t)(load_u64(command + 8u) >> 58u);
    return opcode == 44u || opcode == 46u;
}

int main(int argc, char **argv)
{
    size_t command_bytes = 0;
    size_t weight_bytes = 0;
    size_t kv_bytes = 0;
    size_t input_bytes = 0;
    size_t expected_query_bytes = 0;
    size_t expected_key_bytes = 0;
    size_t expected_value_bytes = 0;
    uint8_t *commands;
    uint8_t *weights;
    uint8_t *kv;
    uint8_t *input;
    uint8_t *expected_query;
    uint8_t *expected_key;
    uint8_t *expected_value;
    uint8_t *ddr;
    uint8_t *l1;
    uint64_t bases[6] = {0};
    uint64_t kv_base;
    uint64_t ddr_bytes;
    uint64_t key_offset;
    uint64_t value_offset;
    uint32_t position;
    uint32_t command_count;
    uint32_t command_offset = 0;
    npu_model_t model;
    npu_config_t config;

    if (argc != 11) return 2;
    commands = read_file(argv[1], &command_bytes);
    weights = read_file(argv[2], &weight_bytes);
    kv = read_file(argv[3], &kv_bytes);
    input = read_file(argv[4], &input_bytes);
    expected_query = read_file(argv[5], &expected_query_bytes);
    expected_key = read_file(argv[6], &expected_key_bytes);
    expected_value = read_file(argv[7], &expected_value_bytes);
    position = (uint32_t)strtoul(argv[8], NULL, 0);
    key_offset = strtoull(argv[9], NULL, 0);
    value_offset = strtoull(argv[10], NULL, 0);
    kv_base = ((uint64_t)weight_bytes + 7u) & ~UINT64_C(7);
    ddr_bytes = kv_base + (uint64_t)kv_bytes + 8u;
    ddr = (uint8_t *)calloc(1, (size_t)ddr_bytes);
    l1 = (uint8_t *)calloc(1, TEST_L1_BYTES);
    if (commands == NULL || weights == NULL || kv == NULL || input == NULL ||
        expected_query == NULL || expected_key == NULL ||
        expected_value == NULL || ddr == NULL || l1 == NULL ||
        command_bytes == 0u || command_bytes % 16u != 0u ||
        input_bytes != TEST_QUERY_BYTES ||
        expected_query_bytes != TEST_QUERY_BYTES ||
        expected_key_bytes != TEST_KV_BYTES ||
        expected_value_bytes != TEST_KV_BYTES ||
        key_offset + ((uint64_t)position + 1u) * TEST_KV_BYTES > kv_bytes ||
        value_offset + ((uint64_t)position + 1u) * TEST_KV_BYTES > kv_bytes)
        return 3;
    memcpy(ddr, weights, weight_bytes);
    memcpy(ddr + kv_base, kv, kv_bytes);
    memcpy(l1 + TEST_INPUT_L1, input, input_bytes);
    memcpy(l1 + TEST_POSITION_L1, &position, sizeof(position));
    bases[2] = 0u;
    bases[5] = kv_base;

    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(&model, &config, l1, TEST_L1_BYTES, ddr,
                       (size_t)ddr_bytes) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0u, ddr_bytes - 8u) != NPU_STATUS_SUCCESS)
        return 4;

    command_count = (uint32_t)(command_bytes / 16u);
    while (command_offset < command_count) {
        uint32_t batch = command_count - command_offset;
        uint32_t index;
        if (batch > config.task_entries) batch = config.task_entries;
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
        for (index = 0; index < batch; ++index) {
            const uint8_t *command =
                commands + (command_offset + index) * 16u;
            if (npu_model_submit_wire(
                    &model, load_u64(command), load_u64(command + 8u)) !=
                NPU_STATUS_SUCCESS) return 5;
        }
        if (npu_model_run(&model, UINT64_C(100000000)) != NPU_STATUS_SUCCESS)
            return 6;
        for (index = 0; index < batch; ++index) {
            const uint8_t *command =
                commands + (command_offset + index) * 16u;
            const uint16_t command_id =
                (uint16_t)((load_u64(command + 8u) >> 48) & 0x3ffu);
            npu_task_result_t result;
            if (npu_model_query(&model, command_id, 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "attention command failed index=%u id=%u status=%u "
                        "fault=0x%" PRIx64 "\n",
                        command_offset + index, (unsigned)command_id,
                        (unsigned)result.status, result.fault_addr);
                return 7;
            }
        }
        command_offset += batch;
    }
    if (memcmp(l1 + TEST_QUERY_L1, expected_query, TEST_QUERY_BYTES) != 0)
        return 8;
    if (memcmp(l1 + TEST_KEY_L1, expected_key, TEST_KV_BYTES) != 0)
        return 9;
    if (memcmp(l1 + TEST_VALUE_L1, expected_value, TEST_KV_BYTES) != 0)
        return 10;
    if (memcmp(ddr + kv_base + key_offset + (uint64_t)position * TEST_KV_BYTES,
               expected_key, TEST_KV_BYTES) != 0)
        return 11;
    if (memcmp(ddr + kv_base + value_offset + (uint64_t)position * TEST_KV_BYTES,
               expected_value, TEST_KV_BYTES) != 0)
        return 12;
    printf("LFM2 Attention front: Q=1024 K/V=512 exact, KV appended, "
           "commands=%u cycles=%" PRIu64 "\n", command_count, model.cycle);
    free(commands);
    free(weights);
    free(kv);
    free(input);
    free(expected_query);
    free(expected_key);
    free(expected_value);
    free(ddr);
    free(l1);
    return 0;
}
