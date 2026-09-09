#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_DDR_BYTES 8u
#define TEST_SHORTCONV_STATE_BEGIN 0x80000u
#define TEST_SHORTCONV_STATE_END 0x9e000u
#define TEST_SENTINEL 0xa5u

static uint8_t *read_file(const char *path, size_t *bytes)
{
    FILE *stream = fopen(path, "rb");
    long size;
    uint8_t *data;

    if (stream == NULL || fseek(stream, 0, SEEK_END) != 0) {
        return NULL;
    }
    size = ftell(stream);
    if (size <= 0 || fseek(stream, 0, SEEK_SET) != 0) {
        fclose(stream);
        return NULL;
    }
    data = (uint8_t *)malloc((size_t)size);
    if (data == NULL ||
        fread(data, 1u, (size_t)size, stream) != (size_t)size) {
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
    uint64_t value = 0u;
    uint32_t index;

    for (index = 0u; index < 8u; ++index) {
        value |= (uint64_t)source[index] << (index * 8u);
    }
    return value;
}

int main(int argc, char **argv)
{
    size_t command_bytes = 0u;
    uint8_t *commands;
    uint8_t *ddr;
    uint8_t *l1;
    npu_model_t model;
    npu_config_t config;
    uint64_t bases[6] = {0u};
    uint32_t command_count;
    uint32_t index;

    if (argc != 2) {
        return 2;
    }
    commands = read_file(argv[1], &command_bytes);
    ddr = (uint8_t *)calloc(1u, TEST_DDR_BYTES);
    l1 = (uint8_t *)malloc(TEST_L1_BYTES);
    if (commands == NULL || ddr == NULL || l1 == NULL ||
        command_bytes == 0u || command_bytes % 16u != 0u) {
        free(commands);
        free(ddr);
        free(l1);
        return 3;
    }
    /* Test setup only: the NPU command image, not this host sentinel setup,
     * is responsible for clearing the designated ShortConv state ranges. */
    (void)memset(l1, TEST_SENTINEL, TEST_L1_BYTES);

    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(
            &model, &config, l1, TEST_L1_BYTES, ddr, TEST_DDR_BYTES) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(&model, bases, 0u, 0u) !=
            NPU_STATUS_SUCCESS) {
        free(commands);
        free(ddr);
        free(l1);
        return 4;
    }

    command_count = (uint32_t)(command_bytes / 16u);
    for (index = 0u; index < command_count; ++index) {
        const uint8_t *command = commands + (size_t)index * 16u;

        if (npu_model_submit_wire(
                &model, load_u64(command), load_u64(command + 8u)) !=
            NPU_STATUS_SUCCESS) {
            free(commands);
            free(ddr);
            free(l1);
            return 5;
        }
    }
    if (npu_model_run(&model, UINT64_C(1000000)) != NPU_STATUS_SUCCESS) {
        free(commands);
        free(ddr);
        free(l1);
        return 6;
    }
    for (index = 0u; index < command_count; ++index) {
        const uint8_t *command = commands + (size_t)index * 16u;
        uint16_t command_id =
            (uint16_t)((load_u64(command + 8u) >> 48) & 0x3ffu);
        npu_task_result_t result;

        if (npu_model_query(&model, command_id, 1, &result) !=
                NPU_STATUS_SUCCESS ||
            result.status != NPU_STATUS_SUCCESS) {
            free(commands);
            free(ddr);
            free(l1);
            return 7;
        }
    }
    for (index = 0u; index < TEST_L1_BYTES; ++index) {
        uint8_t expected = index >= TEST_SHORTCONV_STATE_BEGIN &&
                                   index < TEST_SHORTCONV_STATE_END
                               ? 0u
                               : TEST_SENTINEL;

        if (l1[index] != expected) {
            (void)fprintf(
                stderr,
                "L1 mismatch at 0x%05" PRIx32 ": actual=0x%02x expected=0x%02x\n",
                index,
                (unsigned int)l1[index],
                (unsigned int)expected);
            free(commands);
            free(ddr);
            free(l1);
            return 8;
        }
    }
    (void)printf(
        "LFM2 static decode state init: commands=%" PRIu32
        " cleared=%u preserved=%u cycles=%" PRIu64 "\n",
        command_count,
        TEST_SHORTCONV_STATE_END - TEST_SHORTCONV_STATE_BEGIN,
        TEST_L1_BYTES -
            (TEST_SHORTCONV_STATE_END - TEST_SHORTCONV_STATE_BEGIN),
        model.cycle);
    free(commands);
    free(ddr);
    free(l1);
    return 0;
}
