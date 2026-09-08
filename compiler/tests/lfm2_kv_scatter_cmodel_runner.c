#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_POSITION_L1 0x00000u
#define TEST_KEY_L1 0x01000u
#define TEST_VALUE_L1 0x02000u
#define TEST_RECORD_BYTES 512u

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
    uint8_t *commands;
    uint8_t *ddr;
    uint8_t *l1;
    uint64_t bases[6] = {0};
    uint64_t ddr_bytes;
    uint64_t key_offset;
    uint64_t value_offset;
    uint32_t position;
    uint32_t command_count;
    uint32_t index;
    npu_model_t model;
    npu_config_t config;

    if (argc != 6) return 2;
    ddr_bytes = strtoull(argv[2], NULL, 0);
    key_offset = strtoull(argv[3], NULL, 0);
    value_offset = strtoull(argv[4], NULL, 0);
    position = (uint32_t)strtoul(argv[5], NULL, 0);
    commands = read_file(argv[1], &command_bytes);
    ddr = (uint8_t *)calloc(1, (size_t)ddr_bytes + 8u);
    l1 = (uint8_t *)calloc(1, TEST_L1_BYTES);
    if (commands == NULL || ddr == NULL || l1 == NULL ||
        command_bytes < 32u || (command_bytes % 16u) != 0u ||
        key_offset + ((uint64_t)position + 1u) * TEST_RECORD_BYTES > ddr_bytes ||
        value_offset + ((uint64_t)position + 1u) * TEST_RECORD_BYTES > ddr_bytes)
        return 3;
    memcpy(l1 + TEST_POSITION_L1, &position, sizeof(position));
    for (index = 0; index < TEST_RECORD_BYTES; ++index) {
        l1[TEST_KEY_L1 + index] = (uint8_t)(index * 3u + 1u);
        l1[TEST_VALUE_L1 + index] = (uint8_t)(index * 5u + 7u);
    }

    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(
            &model, &config, l1, TEST_L1_BYTES, ddr, ddr_bytes + 8u) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(&model, bases, 0, ddr_bytes) !=
            NPU_STATUS_SUCCESS)
        return 4;
    command_count = (uint32_t)(command_bytes / 16u);
    for (index = 0; index < command_count; ++index) {
        const uint8_t *command = commands + index * 16u;
        if (npu_model_submit_wire(
                &model, load_u64(command), load_u64(command + 8u)) !=
                NPU_STATUS_SUCCESS ||
            npu_model_run(&model, UINT64_C(1000000)) != NPU_STATUS_SUCCESS)
            return 5;
    }
    for (index = 0; index < command_count; ++index) {
        const uint8_t *command = commands + index * 16u;
        const uint16_t command_id =
            (uint16_t)((load_u64(command + 8u) >> 48) & 0x3ffu);
        npu_task_result_t result;
        if (npu_model_query(&model, command_id, 1, &result) !=
                NPU_STATUS_SUCCESS ||
            result.status != NPU_STATUS_SUCCESS)
            return 7;
    }
    for (index = 0; index < TEST_RECORD_BYTES; ++index) {
        if (ddr[key_offset + (uint64_t)position * TEST_RECORD_BYTES + index] !=
                l1[TEST_KEY_L1 + index] ||
            ddr[value_offset + (uint64_t)position * TEST_RECORD_BYTES + index] !=
                l1[TEST_VALUE_L1 + index])
            return 8;
    }
    printf("LFM2 KV scatter: 1024/1024 bytes correct cycles=%" PRIu64 "\n",
           model.cycle);
    free(commands);
    free(ddr);
    free(l1);
    return 0;
}
