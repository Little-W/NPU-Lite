/*
 * Bytewise CModel checkpoint runner for the real position-zero LFM2 image.
 *
 * It intentionally executes one CModel/L1/DDR session through the embedding,
 * fixed-position handoff, complete layer 0, and complete layer 1.  The state
 * initializer is run exactly once before the command prefix.  Layer 1 then
 * reads the layer-0 residual directly from L1, using the same ping-pong ABI as
 * the deployed static token program.
 *
 * Usage:
 *   lfm2_p0_two_shortconv_layers_cmodel_runner <state-init.cmd128>
 *       <position0.cmd128> <embedding.bin> <weights.bin> <kv-rope.bin>
 *       <token> <expected-l0-fp32> <expected-l0-int8> <expected-l0-state>
 *       <expected-l1-fp32> <expected-l1-int8> <expected-l1-state>
 */

#include "npu_cmodel.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define ADDRESS_WINDOW_BYTES (16u * 1024u * 1024u)
#define COMMAND_BYTES 16u
#define P0_LAYER0_END_COMMANDS 4407u
#define P0_LAYER1_END_COMMANDS 8803u
#define LAYER0_FP32_L1 0x68000u
#define LAYER0_INT8_L1 0x6a000u
#define LAYER0_STATE_L1 0x80000u
#define LAYER1_FP32_L1 0x69000u
#define LAYER1_INT8_L1 0x6a400u
#define LAYER1_STATE_L1 0x83000u
#define FP32_BYTES (1024u * 4u)
#define INT8_BYTES 1024u
#define STATE_BYTES (3u * 1024u * 4u)
#define MAX_BATCH_IDS NPU_MAX_TASKS

static int file_size(const char *path, size_t *bytes)
{
    FILE *stream;
    long end;

    if (path == NULL || bytes == NULL) return -1;
    stream = fopen(path, "rb");
    if (stream == NULL || fseek(stream, 0L, SEEK_END) != 0) {
        if (stream != NULL) fclose(stream);
        return -1;
    }
    end = ftell(stream);
    if (fclose(stream) != 0 || end <= 0L) return -1;
    *bytes = (size_t)end;
    return 0;
}

static int read_file_exact(const char *path, uint8_t *destination, size_t bytes)
{
    FILE *stream;
    size_t received;
    int trailing;

    if (path == NULL || destination == NULL || bytes == 0u) return -1;
    stream = fopen(path, "rb");
    if (stream == NULL) return -1;
    received = fread(destination, 1u, bytes, stream);
    trailing = fgetc(stream);
    if (fclose(stream) != 0 || received != bytes || trailing != EOF) return -1;
    return 0;
}

static uint8_t *read_file(const char *path, size_t *bytes)
{
    uint8_t *data;

    if (file_size(path, bytes) != 0) return NULL;
    data = (uint8_t *)malloc(*bytes);
    if (data == NULL || read_file_exact(path, data, *bytes) != 0) {
        free(data);
        return NULL;
    }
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

static int parse_u32(const char *text, uint32_t *value)
{
    char *end = NULL;
    unsigned long parsed;

    if (text == NULL || value == NULL || *text == '\0') return -1;
    errno = 0;
    parsed = strtoul(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' || parsed > UINT32_MAX) {
        return -1;
    }
    *value = (uint32_t)parsed;
    return 0;
}

static int checked_align_up(uint64_t value, uint64_t alignment,
                            uint64_t *aligned)
{
    uint64_t remainder;

    if (aligned == NULL || alignment == 0u) return -1;
    remainder = value % alignment;
    if (remainder == 0u) {
        *aligned = value;
        return 0;
    }
    if (value > UINT64_MAX - (alignment - remainder)) return -1;
    *aligned = value + (alignment - remainder);
    return 0;
}

static int checked_add(uint64_t left, uint64_t right, uint64_t *sum)
{
    if (sum == NULL || left > UINT64_MAX - right) return -1;
    *sum = left + right;
    return 0;
}

static int decode_command(const uint8_t *command, npu_cmd_t *decoded)
{
    if (command == NULL || decoded == NULL) return -1;
    return npu_cmd_decode(load_u64(command), load_u64(command + 8u), decoded) ==
                   NPU_STATUS_SUCCESS
               ? 0
               : -1;
}

static int is_submission_barrier(const npu_cmd_t *command)
{
    return command->engine == NPU_ENGINE_CONTROL &&
           (command->opcode == NPU_CTRL_SET_WEIGHT_WINDOW ||
            command->opcode == NPU_CTRL_SET_KV_WINDOW ||
            command->opcode == NPU_CTRL_EVENT_REARM);
}

static int run_commands(npu_model_t *model, const npu_config_t *config,
                        const uint8_t *commands, uint32_t command_count,
                        const char *phase)
{
    uint32_t command_offset = 0u;

    if (model == NULL || config == NULL || commands == NULL ||
        command_count == 0u || phase == NULL) return -1;
    while (command_offset < command_count) {
        npu_cmd_t first;
        uint32_t batch;
        uint16_t batch_ids[MAX_BATCH_IDS];
        uint32_t index;

        if (decode_command(commands + (size_t)command_offset * COMMAND_BYTES,
                           &first) != 0) {
            fprintf(stderr, "%s: cannot decode command=%" PRIu32 "\n", phase,
                    command_offset);
            return -1;
        }
        batch = command_count - command_offset;
        if (batch > config->task_entries) batch = config->task_entries;
        if (batch > MAX_BATCH_IDS) return -1;
        if (is_submission_barrier(&first)) {
            batch = 1u;
        } else {
            for (index = 1u; index < batch; ++index) {
                npu_cmd_t candidate;

                if (decode_command(
                        commands + (size_t)(command_offset + index) * COMMAND_BYTES,
                        &candidate) != 0) {
                    fprintf(stderr, "%s: cannot decode command=%" PRIu32 "\n",
                            phase, command_offset + index);
                    return -1;
                }
                if (is_submission_barrier(&candidate)) {
                    batch = index;
                    break;
                }
            }
        }
        if (batch == 0u) return -1;
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command =
                commands + (size_t)(command_offset + index) * COMMAND_BYTES;
            npu_cmd_t decoded;
            uint32_t earlier;

            if (decode_command(command, &decoded) != 0) return -1;
            for (earlier = 0u; earlier < index; ++earlier) {
                if (batch_ids[earlier] == decoded.command_id) {
                    fprintf(stderr,
                            "%s: command ID reused before acknowledgement "
                            "command=%" PRIu32 " id=%u\n",
                            phase, command_offset + index,
                            (unsigned)decoded.command_id);
                    return -1;
                }
            }
            if (npu_model_submit_wire(model, load_u64(command),
                                      load_u64(command + 8u)) !=
                NPU_STATUS_SUCCESS) {
                fprintf(stderr, "%s: submit failed command=%" PRIu32
                                " id=%u\n",
                        phase, command_offset + index, (unsigned)decoded.command_id);
                return -1;
            }
            batch_ids[index] = decoded.command_id;
        }
        if (npu_model_run(model, UINT64_C(1000000000)) != NPU_STATUS_SUCCESS) {
            fprintf(stderr, "%s: run timed out command=%" PRIu32 "\n", phase,
                    command_offset);
            return -1;
        }
        for (index = 0u; index < batch; ++index) {
            npu_task_result_t result = {0};

            if (npu_model_query(model, batch_ids[index], 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "%s: task failed command=%" PRIu32
                        " id=%u status=%u fault=0x%" PRIx64 " error=0x%" PRIx32
                        "\n",
                        phase, command_offset + index,
                        (unsigned)batch_ids[index], (unsigned)result.status,
                        result.fault_addr, result.error_info);
                return -1;
            }
        }
        if (!npu_model_idle(model)) {
            fprintf(stderr, "%s: model is not idle command=%" PRIu32 "\n",
                    phase, command_offset);
            return -1;
        }
        command_offset += batch;
    }
    return 0;
}

static int check_checkpoint(const uint8_t *l1, uint32_t fp32_addr,
                            uint32_t int8_addr, uint32_t state_addr,
                            const uint8_t *expected_fp32,
                            const uint8_t *expected_int8,
                            const uint8_t *expected_state,
                            const char *name)
{
    if (memcmp(l1 + fp32_addr, expected_fp32, FP32_BYTES) != 0) {
        fprintf(stderr, "%s: FP32 checkpoint mismatch\n", name);
        return -1;
    }
    if (memcmp(l1 + int8_addr, expected_int8, INT8_BYTES) != 0) {
        fprintf(stderr, "%s: INT8 checkpoint mismatch\n", name);
        return -1;
    }
    if (memcmp(l1 + state_addr, expected_state, STATE_BYTES) != 0) {
        fprintf(stderr, "%s: ShortConv state checkpoint mismatch\n", name);
        return -1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    size_t state_init_bytes = 0u;
    size_t program_bytes = 0u;
    size_t embedding_bytes = 0u;
    size_t weight_bytes = 0u;
    size_t kv_bytes = 0u;
    size_t expected_l0_fp32_bytes = 0u;
    size_t expected_l0_int8_bytes = 0u;
    size_t expected_l0_state_bytes = 0u;
    size_t expected_l1_fp32_bytes = 0u;
    size_t expected_l1_int8_bytes = 0u;
    size_t expected_l1_state_bytes = 0u;
    uint8_t *state_init = NULL;
    uint8_t *program = NULL;
    uint8_t *embedding = NULL;
    uint8_t *weights = NULL;
    uint8_t *kv = NULL;
    uint8_t *expected_l0_fp32 = NULL;
    uint8_t *expected_l0_int8 = NULL;
    uint8_t *expected_l0_state = NULL;
    uint8_t *expected_l1_fp32 = NULL;
    uint8_t *expected_l1_int8 = NULL;
    uint8_t *expected_l1_state = NULL;
    uint8_t *ddr = NULL;
    uint8_t *l1 = NULL;
    uint64_t weight_root;
    uint64_t after_weights;
    uint64_t kv_root;
    uint64_t ddr_bytes64;
    uint64_t bases[6] = {0u};
    npu_config_t config;
    npu_model_t model;
    uint32_t token;
    uint64_t layer0_cycles;
    int exit_code = 1;

    if (argc != 13 || parse_u32(argv[6], &token) != 0) {
        fprintf(stderr,
                "usage: %s <state-init.cmd128> <position0.cmd128> "
                "<embedding.bin> <weights.bin> <kv-rope.bin> <token> "
                "<expected-l0-fp32> <expected-l0-int8> <expected-l0-state> "
                "<expected-l1-fp32> <expected-l1-int8> <expected-l1-state>\n",
                argv[0]);
        return 2;
    }
    state_init = read_file(argv[1], &state_init_bytes);
    program = read_file(argv[2], &program_bytes);
    embedding = read_file(argv[3], &embedding_bytes);
    weights = read_file(argv[4], &weight_bytes);
    kv = read_file(argv[5], &kv_bytes);
    expected_l0_fp32 = read_file(argv[7], &expected_l0_fp32_bytes);
    expected_l0_int8 = read_file(argv[8], &expected_l0_int8_bytes);
    expected_l0_state = read_file(argv[9], &expected_l0_state_bytes);
    expected_l1_fp32 = read_file(argv[10], &expected_l1_fp32_bytes);
    expected_l1_int8 = read_file(argv[11], &expected_l1_int8_bytes);
    expected_l1_state = read_file(argv[12], &expected_l1_state_bytes);
    if (state_init == NULL || program == NULL || embedding == NULL ||
        weights == NULL || kv == NULL || expected_l0_fp32 == NULL ||
        expected_l0_int8 == NULL || expected_l0_state == NULL ||
        expected_l1_fp32 == NULL || expected_l1_int8 == NULL ||
        expected_l1_state == NULL || state_init_bytes % COMMAND_BYTES != 0u ||
        program_bytes < (size_t)P0_LAYER1_END_COMMANDS * COMMAND_BYTES ||
        embedding_bytes % 8u != 0u || weight_bytes % 8u != 0u ||
        kv_bytes % 8u != 0u || expected_l0_fp32_bytes != FP32_BYTES ||
        expected_l0_int8_bytes != INT8_BYTES ||
        expected_l0_state_bytes != STATE_BYTES ||
        expected_l1_fp32_bytes != FP32_BYTES ||
        expected_l1_int8_bytes != INT8_BYTES ||
        expected_l1_state_bytes != STATE_BYTES) {
        fprintf(stderr, "invalid p0 image or checkpoint size\n");
        goto cleanup;
    }
    if (checked_align_up((uint64_t)embedding_bytes, ADDRESS_WINDOW_BYTES,
                         &weight_root) != 0 ||
        checked_add(weight_root, (uint64_t)weight_bytes, &after_weights) != 0 ||
        checked_align_up(after_weights, ADDRESS_WINDOW_BYTES, &kv_root) != 0 ||
        checked_add(kv_root, (uint64_t)kv_bytes, &ddr_bytes64) != 0 ||
        checked_add(ddr_bytes64, 8u, &ddr_bytes64) != 0 ||
        ddr_bytes64 > SIZE_MAX) {
        fprintf(stderr, "DDR image layout overflows host address space\n");
        goto cleanup;
    }
    ddr = (uint8_t *)calloc(1u, (size_t)ddr_bytes64);
    l1 = (uint8_t *)calloc(1u, TEST_L1_BYTES);
    if (ddr == NULL || l1 == NULL) {
        fprintf(stderr, "cannot allocate CModel images\n");
        goto cleanup;
    }
    memcpy(ddr, embedding, embedding_bytes);
    memcpy(ddr + (size_t)weight_root, weights, weight_bytes);
    memcpy(ddr + (size_t)kv_root, kv, kv_bytes);
    memcpy(l1, &token, sizeof(token));
    bases[1] = 0u;
    bases[2] = weight_root;
    bases[3] = kv_root;
    bases[4] = kv_root;
    bases[5] = kv_root;
    npu_config_reference(&config);
    config.l1_bytes = TEST_L1_BYTES;
    if (npu_model_init(&model, &config, l1, TEST_L1_BYTES, ddr,
                       (size_t)ddr_bytes64) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0u, (ddr_bytes64 - 8u) & ~UINT64_C(7)) !=
            NPU_STATUS_SUCCESS) {
        fprintf(stderr, "cannot initialize CModel address map\n");
        goto cleanup;
    }
    if (run_commands(&model, &config, state_init,
                     (uint32_t)(state_init_bytes / COMMAND_BYTES),
                     "state-init") != 0 ||
        run_commands(&model, &config, program, P0_LAYER0_END_COMMANDS,
                     "p0-layer0") != 0 ||
        check_checkpoint(l1, LAYER0_FP32_L1, LAYER0_INT8_L1, LAYER0_STATE_L1,
                         expected_l0_fp32, expected_l0_int8, expected_l0_state,
                         "p0-layer0") != 0) {
        goto cleanup;
    }
    layer0_cycles = model.cycle;
    if (run_commands(&model, &config,
                     program + (size_t)P0_LAYER0_END_COMMANDS * COMMAND_BYTES,
                     P0_LAYER1_END_COMMANDS - P0_LAYER0_END_COMMANDS,
                     "p0-layer1") != 0 ||
        check_checkpoint(l1, LAYER1_FP32_L1, LAYER1_INT8_L1, LAYER1_STATE_L1,
                         expected_l1_fp32, expected_l1_int8, expected_l1_state,
                         "p0-layer1") != 0 ||
        model.perf.cmd_accepted !=
            (uint64_t)(state_init_bytes / COMMAND_BYTES) +
                P0_LAYER1_END_COMMANDS ||
        model.perf.task_success != model.perf.cmd_accepted ||
        model.perf.task_failed != 0u || !npu_model_idle(&model)) {
        fprintf(stderr, "invalid completed p0 layer prefix\n");
        goto cleanup;
    }
    printf("LFM2 p0 continuous layers 0-1: layer0 and layer1 1024/1024 "
           "FP32/INT8 plus 3072/3072 state words correct "
           "state_init=%zu layer0_commands=%u layer1_commands=%u "
           "through_layer0_cycles=%" PRIu64 " total_cycles=%" PRIu64 "\n",
           state_init_bytes / COMMAND_BYTES, P0_LAYER0_END_COMMANDS,
           P0_LAYER1_END_COMMANDS - P0_LAYER0_END_COMMANDS, layer0_cycles,
           model.cycle);
    exit_code = 0;

cleanup:
    free(state_init);
    free(program);
    free(embedding);
    free(weights);
    free(kv);
    free(expected_l0_fp32);
    free(expected_l0_int8);
    free(expected_l0_state);
    free(expected_l1_fp32);
    free(expected_l1_int8);
    free(expected_l1_state);
    free(ddr);
    free(l1);
    return exit_code;
}
