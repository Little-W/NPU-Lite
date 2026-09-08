#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_INDEX_L1 0x00000u
#define TEST_OUTPUT_L1 0x07000u
#define TEST_OUTPUT_BYTES 1024u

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

int main(int argc, char **argv)
{
    size_t command_bytes = 0;
    size_t embedding_bytes = 0;
    size_t parameter_bytes = 0;
    size_t expected_bytes = 0;
    uint8_t *commands;
    uint8_t *embedding;
    uint8_t *parameters;
    uint8_t *expected;
    uint8_t *ddr;
    uint8_t *l1;
    size_t weight_base;
    size_t ddr_bytes;
    npu_model_t model;
    npu_config_t config;
    uint64_t bases[6] = {0};
    uint32_t command_count;
    uint32_t command_offset = 0;
    uint32_t token_id;

    if (argc != 6) return 2;
    commands = read_file(argv[1], &command_bytes);
    embedding = read_file(argv[2], &embedding_bytes);
    parameters = read_file(argv[3], &parameter_bytes);
    expected = read_file(argv[4], &expected_bytes);
    token_id = (uint32_t)strtoul(argv[5], NULL, 0);
    weight_base = (embedding_bytes + 63u) & ~(size_t)63u;
    ddr_bytes = (weight_base + parameter_bytes + 15u) & ~(size_t)7u;
    ddr = (uint8_t *)calloc(1, ddr_bytes);
    l1 = (uint8_t *)calloc(1, TEST_L1_BYTES);
    if (commands == NULL || embedding == NULL || parameters == NULL ||
        expected == NULL || ddr == NULL || l1 == NULL ||
        command_bytes % 16u != 0u || expected_bytes != TEST_OUTPUT_BYTES ||
        ddr_bytes < 8u) return 3;
    memcpy(ddr, embedding, embedding_bytes);
    memcpy(ddr + weight_base, parameters, parameter_bytes);
    memcpy(l1 + TEST_INDEX_L1, &token_id, sizeof(token_id));

    bases[2] = (uint64_t)weight_base;
    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(
            &model, &config, l1, TEST_L1_BYTES, ddr, ddr_bytes) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0, (uint64_t)(ddr_bytes - 8u)) !=
            NPU_STATUS_SUCCESS) return 4;

    command_count = (uint32_t)(command_bytes / 16u);
    while (command_offset < command_count) {
        uint32_t batch = command_count - command_offset;
        uint32_t index;
        if (batch > config.task_entries) batch = config.task_entries;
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
            uint16_t command_id =
                (uint16_t)((load_u64(command + 8u) >> 48) & 0x3ffu);
            npu_task_result_t result;
            if (npu_model_query(&model, command_id, 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) return 7;
        }
        command_offset += batch;
    }
    if (memcmp(l1 + TEST_OUTPUT_L1, expected, TEST_OUTPUT_BYTES) != 0) {
        uint32_t index;
        for (index = 0; index < TEST_OUTPUT_BYTES; ++index) {
            if (l1[TEST_OUTPUT_L1 + index] != expected[index]) {
                fprintf(stderr, "mismatch index=%u actual=%d expected=%d\n",
                        index, (int)(int8_t)l1[TEST_OUTPUT_L1 + index],
                        (int)(int8_t)expected[index]);
                break;
            }
        }
        return 8;
    }
    printf("LFM2 embedding-to-first-Norm: %u/%u outputs correct "
           "commands=%u cycles=%" PRIu64 "\n",
           TEST_OUTPUT_BYTES, TEST_OUTPUT_BYTES, command_count, model.cycle);
    free(commands);
    free(embedding);
    free(parameters);
    free(expected);
    free(ddr);
    free(l1);
    return 0;
}
