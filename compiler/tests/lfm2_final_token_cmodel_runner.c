#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define TEST_FINAL_RESIDUAL_L1 0x60000u
#define TEST_LM_HEAD_LOGITS_L1 0x68000u
#define TEST_NEXT_TOKEN_L1 0xa8000u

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

/* Inline commands resolve an Event generation at submission.  Just like a
 * mutable address-window control, EVENT_REARM must therefore run and retire
 * alone before the following batch is submitted. */
static int is_submission_barrier(const uint8_t *command)
{
    const uint8_t opcode = (uint8_t)(load_u64(command + 8u) >> 58u);
    return opcode == 2u || opcode == 44u || opcode == 46u;
}

static int write_file_exact(const char *path, const uint8_t *data, size_t bytes)
{
    FILE *stream;
    size_t written;
    int close_status;

    if (path == NULL || data == NULL || bytes == 0u) return -1;
    stream = fopen(path, "wb");
    if (stream == NULL) return -1;
    written = fwrite(data, 1u, bytes, stream);
    close_status = fclose(stream);
    return written == bytes && close_status == 0 ? 0 : -1;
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
        if (is_submission_barrier(commands + command_offset * 16u)) {
            batch = 1u;
        } else {
            for (index = 1u; index < batch; ++index) {
                if (is_submission_barrier(
                        commands + (command_offset + index) * 16u)) {
                    batch = index;
                    break;
                }
            }
        }
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = commands + (command_offset + index) * 16u;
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
            const uint8_t *command = commands + (command_offset + index) * 16u;
            const uint16_t command_id =
                (uint16_t)((load_u64(command + 8u) >> 48u) & 0x3ffu);
            npu_task_result_t result;

            if (npu_model_query(model, command_id, 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "final-token command failed index=%" PRIu32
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
    size_t residual_bytes = 0u;
    uint8_t *commands;
    uint8_t *weights;
    uint8_t *residual;
    uint8_t *ddr;
    uint8_t *l1;
    uint64_t bases[6] = {0u};
    uint32_t expected_token;
    uint32_t actual_token;
    npu_model_t model;
    npu_config_t config;

    if (argc != 5 && argc != 6) return 2;
    commands = read_file(argv[1], &command_bytes);
    weights = read_file(argv[2], &weight_bytes);
    residual = read_file(argv[3], &residual_bytes);
    expected_token = (uint32_t)strtoul(argv[4], NULL, 0);
    ddr = (uint8_t *)calloc(1u, weight_bytes + 8u);
    l1 = (uint8_t *)calloc(1u, TEST_L1_BYTES);
    if (commands == NULL || weights == NULL || residual == NULL || ddr == NULL ||
        l1 == NULL || command_bytes == 0u || command_bytes % 16u != 0u ||
        residual_bytes == 0u ||
        TEST_FINAL_RESIDUAL_L1 + residual_bytes > TEST_L1_BYTES) {
        return 3;
    }
    memcpy(ddr, weights, weight_bytes);
    memcpy(l1 + TEST_FINAL_RESIDUAL_L1, residual, residual_bytes);
    bases[2] = 0u;

    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(&model, &config, l1, TEST_L1_BYTES, ddr,
                       weight_bytes + 8u) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0u, weight_bytes) != NPU_STATUS_SUCCESS) {
        return 4;
    }
    if (run_commands(&model, &config, commands,
                     (uint32_t)(command_bytes / 16u)) != 0) {
        return 5;
    }
    memcpy(&actual_token, l1 + TEST_NEXT_TOKEN_L1, sizeof(actual_token));
    if (actual_token != expected_token) {
        fprintf(stderr, "expected token=%" PRIu32 " actual=%" PRIu32 "\n",
                expected_token, actual_token);
        return 6;
    }
    if (argc == 6 &&
        write_file_exact(argv[5], l1 + TEST_LM_HEAD_LOGITS_L1,
                         TEST_NEXT_TOKEN_L1 - TEST_LM_HEAD_LOGITS_L1) != 0) {
        return 7;
    }
    printf("LFM2 final token tail: token=%" PRIu32
           " commands=%zu cycles=%" PRIu64
           " dma_read_bytes=%" PRIu64
           " dma_write_bytes=%" PRIu64
           " dma_active=%" PRIu64
           " dma_compute_overlap=%" PRIu64
           " matrix_complex_overlap=%" PRIu64 "\n",
           actual_token, command_bytes / 16u, model.cycle,
           model.perf.dma_read_bytes,
           model.perf.dma_write_bytes,
           model.perf.dma_active_cycles,
           model.perf.dma_compute_overlap_cycles,
           model.perf.matrix_complex_overlap_cycles);
    free(commands);
    free(weights);
    free(residual);
    free(ddr);
    free(l1);
    return 0;
}
