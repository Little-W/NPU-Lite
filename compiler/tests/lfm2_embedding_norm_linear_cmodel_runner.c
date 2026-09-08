#include "npu_cmodel.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_INDEX_L1 0x00000u
#define TEST_ACC_L1 0x40000u
#define TEST_OUTPUT_ELEMENTS 3072u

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
    size_t weight_bytes = 0;
    size_t expected_bytes = 0;
    uint8_t *commands;
    uint8_t *embedding;
    uint8_t *weights;
    uint8_t *expected_raw;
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
    uint32_t index;
    float maximum_error = 0.0f;

    if (argc != 6) return 2;
    commands = read_file(argv[1], &command_bytes);
    embedding = read_file(argv[2], &embedding_bytes);
    weights = read_file(argv[3], &weight_bytes);
    expected_raw = read_file(argv[4], &expected_bytes);
    token_id = (uint32_t)strtoul(argv[5], NULL, 0);
    weight_base = (embedding_bytes + 63u) & ~(size_t)63u;
    ddr_bytes = (weight_base + weight_bytes + 15u) & ~(size_t)7u;
    ddr = (uint8_t *)calloc(1, ddr_bytes);
    l1 = (uint8_t *)calloc(1, TEST_L1_BYTES);
    if (commands == NULL || embedding == NULL || weights == NULL ||
        expected_raw == NULL || ddr == NULL || l1 == NULL ||
        command_bytes % 16u != 0u || weight_bytes < 8u ||
        expected_bytes != TEST_OUTPUT_ELEMENTS * sizeof(float) ||
        ddr_bytes < 8u) return 3;
    memcpy(ddr, embedding, embedding_bytes);
    memcpy(ddr + weight_base, weights, weight_bytes);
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

    for (index = 0; index < TEST_OUTPUT_ELEMENTS; ++index) {
        float actual;
        float expected;
        float error;
        memcpy(&actual, l1 + TEST_ACC_L1 + index * sizeof(float), sizeof(float));
        memcpy(&expected, expected_raw + index * sizeof(float), sizeof(float));
        error = fabsf(actual - expected);
        if (error > maximum_error) maximum_error = error;
        if (error > 1.0e-4f) {
            fprintf(stderr,
                    "mismatch index=%u actual=%g expected=%g error=%g\n",
                    index, actual, expected, error);
            return 8;
        }
    }
    printf("LFM2 embedding-to-first-in-proj: %u/%u outputs correct "
           "commands=%u cycles=%" PRIu64 " max_error=%g\n",
           TEST_OUTPUT_ELEMENTS, TEST_OUTPUT_ELEMENTS, command_count,
           model.cycle, maximum_error);
    free(commands);
    free(embedding);
    free(weights);
    free(expected_raw);
    free(ddr);
    free(l1);
    return 0;
}
