#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_INPUT_FP32_L1 0x03000u
#define TEST_INPUT_INT8_L1 0x05000u
#define TEST_OUTPUT_FP32_L1 0x68000u
#define TEST_OUTPUT_INT8_L1 0x6a000u
#define TEST_STATE_L1 0x80000u
#define TEST_FP32_BYTES (1024u * 4u)
#define TEST_INT8_BYTES 1024u
#define TEST_STATE_BYTES (3u * 1024u * 4u)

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
    size_t weight_bytes = 0;
    size_t input_fp32_bytes = 0;
    size_t input_int8_bytes = 0;
    size_t expected_fp32_bytes = 0;
    size_t expected_int8_bytes = 0;
    size_t expected_state_bytes = 0;
    uint8_t *commands;
    uint8_t *weights;
    uint8_t *input_fp32;
    uint8_t *input_int8;
    uint8_t *expected_fp32;
    uint8_t *expected_int8;
    uint8_t *expected_state;
    uint8_t *l1;
    npu_model_t model;
    npu_config_t config;
    uint64_t bases[6] = {0};
    uint32_t command_count;
    uint32_t command_offset = 0;

    if (argc != 8) return 2;
    commands = read_file(argv[1], &command_bytes);
    weights = read_file(argv[2], &weight_bytes);
    input_fp32 = read_file(argv[3], &input_fp32_bytes);
    input_int8 = read_file(argv[4], &input_int8_bytes);
    expected_fp32 = read_file(argv[5], &expected_fp32_bytes);
    expected_int8 = read_file(argv[6], &expected_int8_bytes);
    expected_state = read_file(argv[7], &expected_state_bytes);
    l1 = (uint8_t *)calloc(1, TEST_L1_BYTES);
    if (commands == NULL || weights == NULL || input_fp32 == NULL ||
        input_int8 == NULL || expected_fp32 == NULL || expected_int8 == NULL ||
        expected_state == NULL || l1 == NULL || command_bytes % 16u != 0u ||
        weight_bytes < 8u || input_fp32_bytes != TEST_FP32_BYTES ||
        input_int8_bytes != TEST_INT8_BYTES ||
        expected_fp32_bytes != TEST_FP32_BYTES ||
        expected_int8_bytes != TEST_INT8_BYTES ||
        expected_state_bytes != TEST_STATE_BYTES)
        return 3;
    memcpy(l1 + TEST_INPUT_FP32_L1, input_fp32, input_fp32_bytes);
    memcpy(l1 + TEST_INPUT_INT8_L1, input_int8, input_int8_bytes);

    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(
            &model, &config, l1, TEST_L1_BYTES, weights, weight_bytes) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0, (uint64_t)(weight_bytes - 8u)) !=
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
    if (memcmp(l1 + TEST_OUTPUT_FP32_L1, expected_fp32,
               TEST_FP32_BYTES) != 0) return 8;
    if (memcmp(l1 + TEST_OUTPUT_INT8_L1, expected_int8,
               TEST_INT8_BYTES) != 0) return 9;
    if (memcmp(l1 + TEST_STATE_L1, expected_state, TEST_STATE_BYTES) != 0)
        return 10;
    printf("LFM2 reusable complete ShortConv layer: 1024/1024 FP32 and INT8 outputs plus "
           "3072/3072 state words correct commands=%u cycles=%" PRIu64 "\n",
           command_count, model.cycle);
    free(commands);
    free(weights);
    free(input_fp32);
    free(input_int8);
    free(expected_fp32);
    free(expected_int8);
    free(expected_state);
    free(l1);
    return 0;
}
