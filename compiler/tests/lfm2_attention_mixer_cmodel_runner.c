#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_POSITION_L1 0x00000u
#define TEST_INPUT_FP32_L1 0x68000u
#define TEST_INPUT_INT8_L1 0x6a000u
#define TEST_OUTPUT_FP32_L1 0x6b000u
#define TEST_OUTPUT_INT8_L1 0x6c000u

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
    uint64_t value = 0u;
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
            const uint8_t *command = commands + (command_offset + index) * 16u;
            if (npu_model_submit_wire(model, load_u64(command), load_u64(command + 8u)) !=
                NPU_STATUS_SUCCESS) return -1;
        }
        if (npu_model_run(model, UINT64_C(100000000)) != NPU_STATUS_SUCCESS) return -1;
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = commands + (command_offset + index) * 16u;
            const uint16_t command_id =
                (uint16_t)((load_u64(command + 8u) >> 48u) & 0x3ffu);
            npu_task_result_t result;

            if (npu_model_query(model, command_id, 1, &result) != NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "attention mixer command failed index=%" PRIu32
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
    size_t input_fp32_bytes = 0u;
    size_t input_int8_bytes = 0u;
    uint8_t *commands;
    uint8_t *weights;
    uint8_t *kv;
    uint8_t *input_fp32;
    uint8_t *input_int8;
    uint8_t *ddr;
    uint8_t *l1;
    uint64_t bases[6] = {0u};
    uint64_t kv_base;
    uint64_t ddr_bytes;
    uint32_t position;
    uint32_t command_count;
    npu_model_t model;
    npu_config_t config;

    if (argc != 7) return 2;
    commands = read_file(argv[1], &command_bytes);
    weights = read_file(argv[2], &weight_bytes);
    kv = read_file(argv[3], &kv_bytes);
    input_fp32 = read_file(argv[4], &input_fp32_bytes);
    input_int8 = read_file(argv[5], &input_int8_bytes);
    position = (uint32_t)strtoul(argv[6], NULL, 0);
    kv_base = ((uint64_t)weight_bytes + 7u) & ~UINT64_C(7);
    ddr_bytes = kv_base + (uint64_t)kv_bytes + 8u;
    ddr = (uint8_t *)calloc(1u, (size_t)ddr_bytes);
    l1 = (uint8_t *)calloc(1u, TEST_L1_BYTES);
    if (commands == NULL || weights == NULL || kv == NULL || input_fp32 == NULL ||
        input_int8 == NULL || ddr == NULL || l1 == NULL || command_bytes == 0u ||
        command_bytes % 16u != 0u || input_fp32_bytes != 4096u ||
        input_int8_bytes != 1024u) return 3;
    memcpy(ddr, weights, weight_bytes);
    memcpy(ddr + kv_base, kv, kv_bytes);
    memcpy(l1 + TEST_INPUT_FP32_L1, input_fp32, input_fp32_bytes);
    memcpy(l1 + TEST_INPUT_INT8_L1, input_int8, input_int8_bytes);
    memcpy(l1 + TEST_POSITION_L1, &position, sizeof(position));
    bases[2] = 0u;
    bases[5] = kv_base;

    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(&model, &config, l1, TEST_L1_BYTES, ddr,
                       (size_t)ddr_bytes) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(&model, bases, 0u, ddr_bytes - 8u) !=
            NPU_STATUS_SUCCESS) return 4;
    command_count = (uint32_t)(command_bytes / 16u);
    if (run_commands(&model, &config, commands, command_count) != 0) return 5;
    if (memcmp(l1 + TEST_OUTPUT_FP32_L1, input_fp32, input_fp32_bytes) == 0 ||
        memcmp(l1 + TEST_OUTPUT_INT8_L1, input_int8, input_int8_bytes) == 0) {
        fprintf(stderr, "attention mixer did not update both residual outputs\n");
        return 6;
    }
    printf("LFM2 Attention mixer: commands=%" PRIu32
           " cycles=%" PRIu64 " residuals-updated\n",
           command_count, model.cycle);
    free(commands);
    free(weights);
    free(kv);
    free(input_fp32);
    free(input_int8);
    free(ddr);
    free(l1);
    return 0;
}
