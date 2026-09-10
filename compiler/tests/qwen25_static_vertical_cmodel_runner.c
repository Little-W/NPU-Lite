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
#define Q_ROPE_L1 0x52800u
#define K_ROPE_L1 0x53200u
#define KV_INDEX_L1 0x53480u
#define ATTENTION_SCORE_L1 0x54300u
#define ATTENTION_PROBABILITY_L1 0x54700u
#define ATTENTION_CONTEXT_L1 0x54c00u
#define O_PROJ_OUTPUT_L1 0x56000u
#define O_PROJ_INT8_L1 0x57000u
#define POST_ATTENTION_RESIDUAL_L1 0x57800u
#define POST_NORM_OUTPUT_L1 0x59800u
#define GATE_RAW_L1 0x60000u
#define UP_RAW_L1 0x65000u
#define GATE_INT8_L1 0x70000u
#define UP_INT8_L1 0x71400u
#define SILU_INT8_L1 0x72800u
#define FFN_PRODUCT_INT8_L1 0x74000u
#define DOWN_RAW_L1 0x76000u
#define DOWN_INT8_L1 0x77800u
#define LAYER0_OUTPUT_L1 0x77c00u
#define HIDDEN 896u
#define KV_WIDTH 128u
#define QUERY_HEADS 14u
#define INTERMEDIATE 4864u
#define ATTENTION_SCORE_BYTES (QUERY_HEADS * 64u)
#define KV_BYTES (16u * 1024u * 1024u)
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
    uint8_t *constants = NULL, *ddr = NULL, *l1 = NULL;
    uint8_t norm[HIDDEN], q_output[HIDDEN * 2u];
    uint8_t k_output[KV_WIDTH * 2u], v_output[KV_WIDTH * 2u];
    uint8_t q_rope[HIDDEN * 2u], k_rope[KV_WIDTH * 2u];
    uint8_t kv_pair[KV_WIDTH * 4u];
    size_t command_bytes = 0u, embedding_bytes = 0u, weight_bytes = 0u;
    size_t constant_bytes = 0u;
    size_t weight_base, constant_base, kv_base, ddr_bytes;
    uint64_t bases[6] = {0u};
    npu_config_t config;
    npu_model_t model;
    uint32_t token_id, command_count, command_start, index;
    int exit_code = 1;

    if (argc != 13 && argc != 16 && argc != 19 && argc != 29) {
        fprintf(stderr, "usage: runner CMD EMBED WEIGHT CONST TOKEN NORM Q K V QROPE KROPE KVPAIR [SCORE PROB CONTEXT [O_RAW O_INT8 RESIDUAL [POSTNORM GATE_RAW GATE_I8 UP_RAW UP_I8 SILU PRODUCT DOWN_RAW DOWN_I8 OUTPUT]]]\n");
        return 2;
    }
    commands = read_file(argv[1], &command_bytes);
    embedding = read_file(argv[2], &embedding_bytes);
    weights = read_file(argv[3], &weight_bytes);
    constants = read_file(argv[4], &constant_bytes);
    token_id = (uint32_t)strtoul(argv[5], NULL, 0);
    if (commands == NULL || embedding == NULL || weights == NULL ||
        constants == NULL || command_bytes % CMD_BYTES != 0u ||
        embedding_bytes != (size_t)151936u * HIDDEN || constant_bytes < HIDDEN + 200u) {
        fprintf(stderr, "cannot load vertical slice images\n");
        goto cleanup;
    }
    weight_base = align64(embedding_bytes);
    constant_base = align64(weight_base + weight_bytes);
    kv_base = align64(constant_base + constant_bytes);
    ddr_bytes = align64(kv_base + KV_BYTES + 8u);
    ddr = (uint8_t *)calloc(1u, ddr_bytes);
    l1 = (uint8_t *)calloc(1u, L1_BYTES);
    if (ddr == NULL || l1 == NULL) {
        fprintf(stderr, "cannot allocate vertical slice memory\n");
        goto cleanup;
    }
    memcpy(ddr, embedding, embedding_bytes);
    memcpy(ddr + weight_base, weights, weight_bytes);
    memcpy(ddr + constant_base, constants, constant_bytes);
    memcpy(l1 + TOKEN_INDEX_L1, &token_id, sizeof(token_id));
    bases[1] = 0u;
    bases[2] = (uint64_t)weight_base;
    bases[3] = (uint64_t)constant_base;
    bases[4] = (uint64_t)kv_base;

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
    memcpy(q_rope, l1 + Q_ROPE_L1, sizeof(q_rope));
    memcpy(k_rope, l1 + K_ROPE_L1, sizeof(k_rope));
    {
        uint32_t key_index = 0u, value_index = 0u;
        memcpy(&key_index, l1 + KV_INDEX_L1, sizeof(key_index));
        memcpy(&value_index, l1 + KV_INDEX_L1 + 4u, sizeof(value_index));
        if ((uint64_t)value_index * KV_WIDTH * 2u + KV_WIDTH * 2u > KV_BYTES) {
            fprintf(stderr, "KV output index is outside runner ring\n");
            goto cleanup;
        }
        memcpy(kv_pair, ddr + kv_base + (size_t)key_index * KV_WIDTH * 2u,
               KV_WIDTH * 2u);
        memcpy(kv_pair + KV_WIDTH * 2u,
               ddr + kv_base + (size_t)value_index * KV_WIDTH * 2u,
               KV_WIDTH * 2u);
    }
    if (write_file(argv[6], norm, sizeof(norm)) != 0 ||
        write_file(argv[7], q_output, sizeof(q_output)) != 0 ||
        write_file(argv[8], k_output, sizeof(k_output)) != 0 ||
        write_file(argv[9], v_output, sizeof(v_output)) != 0 ||
        write_file(argv[10], q_rope, sizeof(q_rope)) != 0 ||
        write_file(argv[11], k_rope, sizeof(k_rope)) != 0 ||
        write_file(argv[12], kv_pair, sizeof(kv_pair)) != 0) {
        fprintf(stderr, "cannot write vertical slice outputs\n");
        goto cleanup;
    }
    if (argc >= 16 &&
        (write_file(argv[13], l1 + ATTENTION_SCORE_L1,
                    ATTENTION_SCORE_BYTES) != 0 ||
         write_file(argv[14], l1 + ATTENTION_PROBABILITY_L1,
                    ATTENTION_SCORE_BYTES) != 0 ||
         write_file(argv[15], l1 + ATTENTION_CONTEXT_L1, HIDDEN) != 0)) {
        fprintf(stderr, "cannot write position-zero Attention outputs\n");
        goto cleanup;
    }
    if (argc >= 19) {
        uint8_t o_output[HIDDEN * 2u];
        read_compact_i16(l1, O_PROJ_OUTPUT_L1, o_output, HIDDEN);
        if (write_file(argv[16], o_output, sizeof(o_output)) != 0 ||
            write_file(argv[17], l1 + O_PROJ_INT8_L1, HIDDEN) != 0 ||
            write_file(argv[18], l1 + POST_ATTENTION_RESIDUAL_L1, HIDDEN) != 0) {
            fprintf(stderr, "cannot write o_proj/residual outputs\n");
            goto cleanup;
        }
    }
    if (argc == 29) {
        uint8_t *gate_output = (uint8_t *)malloc(INTERMEDIATE * 2u);
        uint8_t *up_output = (uint8_t *)malloc(INTERMEDIATE * 2u);
        uint8_t down_output[HIDDEN * 2u];
        if (gate_output == NULL || up_output == NULL) {
            free(gate_output);
            free(up_output);
            fprintf(stderr, "cannot allocate FFN output buffers\n");
            goto cleanup;
        }
        read_compact_i16(l1, GATE_RAW_L1, gate_output, INTERMEDIATE);
        read_compact_i16(l1, UP_RAW_L1, up_output, INTERMEDIATE);
        read_compact_i16(l1, DOWN_RAW_L1, down_output, HIDDEN);
        if (write_file(argv[19], l1 + POST_NORM_OUTPUT_L1, HIDDEN) != 0 ||
            write_file(argv[20], gate_output, INTERMEDIATE * 2u) != 0 ||
            write_file(argv[21], l1 + GATE_INT8_L1, INTERMEDIATE) != 0 ||
            write_file(argv[22], up_output, INTERMEDIATE * 2u) != 0 ||
            write_file(argv[23], l1 + UP_INT8_L1, INTERMEDIATE) != 0 ||
            write_file(argv[24], l1 + SILU_INT8_L1, INTERMEDIATE) != 0 ||
            write_file(argv[25], l1 + FFN_PRODUCT_INT8_L1, INTERMEDIATE) != 0 ||
            write_file(argv[26], down_output, HIDDEN * 2u) != 0 ||
            write_file(argv[27], l1 + DOWN_INT8_L1, HIDDEN) != 0 ||
            write_file(argv[28], l1 + LAYER0_OUTPUT_L1, HIDDEN) != 0) {
            free(gate_output);
            free(up_output);
            fprintf(stderr, "cannot write layer-0 FFN outputs\n");
            goto cleanup;
        }
        free(gate_output);
        free(up_output);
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
    free(constants);
    free(ddr);
    free(l1);
    return exit_code;
}
