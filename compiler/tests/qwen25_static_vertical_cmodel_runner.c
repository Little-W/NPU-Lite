/* Execute the activation-replay-free Qwen2.5 embedding -> Norm -> q_proj slice. */

#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L1_BYTES (1024u * 1024u)
#define TOKEN_INDEX_L1 0x10000u
#define NORM_OUTPUT_L1 0x1000u
#define Q_OUTPUT_L1 0x50000u
#define K_OUTPUT_L1 0x50e00u
#define V_OUTPUT_L1 0x51000u
#define HIDDEN 896u
#define KV_WIDTH 128u
#define CMD_BYTES 16u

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
    if (data == NULL || fread(data, 1u, (size_t)size, stream) != (size_t)size) {
        free(data);
        fclose(stream);
        return NULL;
    }
    fclose(stream);
    *bytes = (size_t)size;
    return data;
}

static int write_file(const char *path, const uint8_t *data, size_t bytes)
{
    FILE *stream = fopen(path, "wb");
    int status = -1;
    if (stream != NULL && fwrite(data, 1u, bytes, stream) == bytes &&
        fclose(stream) == 0) status = 0;
    else if (stream != NULL) fclose(stream);
    return status;
}

static uint64_t load_u64(const uint8_t *source)
{
    uint64_t value = 0u;
    uint32_t index;
    for (index = 0u; index < 8u; ++index)
        value |= (uint64_t)source[index] << (index * 8u);
    return value;
}

static size_t align64(size_t value) { return (value + 63u) & ~(size_t)63u; }

static void read_compact_i16(const uint8_t *l1, size_t base,
                             uint8_t *output, uint32_t elements)
{
    uint32_t index;
    for (index = 0u; index < elements; ++index) {
        size_t source = base + (size_t)(index / 16u) * 64u +
                        (size_t)(index % 16u) * 2u;
        output[index * 2u] = l1[source];
        output[index * 2u + 1u] = l1[source + 1u];
    }
}

int main(int argc, char **argv)
{
    uint8_t *commands = NULL, *embedding = NULL, *weights = NULL;
    uint8_t *parameters = NULL, *constants = NULL, *ddr = NULL, *l1 = NULL;
    uint8_t norm[HIDDEN], q_output[HIDDEN * 2u];
    uint8_t k_output[KV_WIDTH * 2u], v_output[KV_WIDTH * 2u];
    size_t command_bytes = 0u, embedding_bytes = 0u, weight_bytes = 0u;
    size_t parameter_bytes = 0u, constant_bytes = 0u;
    size_t weight_base, parameter_base, constant_base, ddr_bytes;
    uint64_t bases[6] = {0u};
    npu_config_t config;
    npu_model_t model;
    uint32_t token_id, command_count, command_start, index;
    int exit_code = 1;

    if (argc != 11) {
        fprintf(stderr, "usage: runner CMD EMBED WEIGHT PARAM CONST TOKEN NORM_OUT Q_OUT K_OUT V_OUT\n");
        return 2;
    }
    commands = read_file(argv[1], &command_bytes);
    embedding = read_file(argv[2], &embedding_bytes);
    weights = read_file(argv[3], &weight_bytes);
    parameters = read_file(argv[4], &parameter_bytes);
    constants = read_file(argv[5], &constant_bytes);
    token_id = (uint32_t)strtoul(argv[6], NULL, 0);
    if (commands == NULL || embedding == NULL || weights == NULL ||
        parameters == NULL || constants == NULL || command_bytes % CMD_BYTES != 0u ||
        embedding_bytes != (size_t)151936u * HIDDEN || constant_bytes != HIDDEN + 64u) {
        fprintf(stderr, "cannot load vertical slice images\n");
        goto cleanup;
    }
    weight_base = align64(embedding_bytes);
    parameter_base = align64(weight_base + weight_bytes);
    constant_base = align64(parameter_base + parameter_bytes);
    ddr_bytes = align64(constant_base + constant_bytes + 8u);
    ddr = (uint8_t *)calloc(1u, ddr_bytes);
    l1 = (uint8_t *)calloc(1u, L1_BYTES);
    if (ddr == NULL || l1 == NULL) {
        fprintf(stderr, "cannot allocate vertical slice memory\n");
        goto cleanup;
    }
    memcpy(ddr, embedding, embedding_bytes);
    memcpy(ddr + weight_base, weights, weight_bytes);
    memcpy(ddr + parameter_base, parameters, parameter_bytes);
    memcpy(ddr + constant_base, constants, constant_bytes);
    memcpy(l1 + TOKEN_INDEX_L1, &token_id, sizeof(token_id));
    bases[1] = 0u;
    bases[2] = (uint64_t)weight_base;
    bases[3] = (uint64_t)parameter_base;
    bases[4] = (uint64_t)constant_base;

    npu_config_reference(&config);
    config.l1_bytes = L1_BYTES;
    if (npu_model_init(&model, &config, l1, L1_BYTES, ddr, ddr_bytes) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(&model, bases, 0u, ddr_bytes - 8u) != NPU_STATUS_SUCCESS) {
        fprintf(stderr, "cannot initialize vertical slice CModel\n");
        goto cleanup;
    }
    command_count = (uint32_t)(command_bytes / CMD_BYTES);
    for (command_start = 0u; command_start < command_count;) {
        uint32_t batch = command_count - command_start;
        if (batch > config.task_entries) batch = config.task_entries;
        if (batch > NPU_MAX_TASKS) batch = NPU_MAX_TASKS;
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = commands + (size_t)(command_start + index) * CMD_BYTES;
            npu_status_t status = npu_model_submit_wire(&model, load_u64(command), load_u64(command + 8u));
            if (status != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "submit failed command=%u status=%u\n", command_start + index, (unsigned)status);
                goto cleanup;
            }
        }
        if (npu_model_run(&model, UINT64_C(1000000000)) != NPU_STATUS_SUCCESS) {
            fprintf(stderr, "vertical slice timed out cycles=%" PRIu64 "\n", model.cycle);
            goto cleanup;
        }
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = commands + (size_t)(command_start + index) * CMD_BYTES;
            uint16_t command_id = (uint16_t)((load_u64(command + 8u) >> 48u) & UINT64_C(0x3ff));
            npu_task_result_t result = {0};
            npu_status_t status = npu_model_query(&model, command_id, 1, &result);
            if (status != NPU_STATUS_SUCCESS || result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "task failed command=%u id=%u query=%u status=%u fault=0x%" PRIx64 " error=0x%" PRIx32 "\n",
                        command_start + index, (unsigned)command_id, (unsigned)status,
                        (unsigned)result.status, result.fault_addr, result.error_info);
                goto cleanup;
            }
        }
        command_start += batch;
    }
    memcpy(norm, l1 + NORM_OUTPUT_L1, HIDDEN);
    read_compact_i16(l1, Q_OUTPUT_L1, q_output, HIDDEN);
    read_compact_i16(l1, K_OUTPUT_L1, k_output, KV_WIDTH);
    read_compact_i16(l1, V_OUTPUT_L1, v_output, KV_WIDTH);
    if (write_file(argv[7], norm, sizeof(norm)) != 0 ||
        write_file(argv[8], q_output, sizeof(q_output)) != 0 ||
        write_file(argv[9], k_output, sizeof(k_output)) != 0 ||
        write_file(argv[10], v_output, sizeof(v_output)) != 0) {
        fprintf(stderr, "cannot write vertical slice outputs\n");
        goto cleanup;
    }
    printf("QWEN25_STATIC_VERTICAL_CMODEL_PASS token=%u commands=%u cycles=%" PRIu64
           " core_active=%" PRIu64 " dma_active=%" PRIu64 " matrix_mac_active=%" PRIu64 "\n",
           token_id, command_count, model.cycle, model.perf.core_active_cycles,
           model.perf.dma_active_cycles, model.perf.matrix_mac_active_cycles);
    exit_code = 0;

cleanup:
    free(commands);
    free(embedding);
    free(weights);
    free(parameters);
    free(constants);
    free(ddr);
    free(l1);
    return exit_code;
}
