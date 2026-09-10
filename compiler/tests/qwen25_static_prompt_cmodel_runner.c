/* Execute consecutive position-specialized programs with one persistent KV ring. */

#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L1_BYTES (1536u * 1024u)
#define TOKEN_INDEX_L1 0x10000u
#define ARGMAX_RESULT_L1 0xe0000u
#define LAYER_OUTPUT_L1 0xd7c00u
#define HIDDEN 896u
#define LAYERS 24u
#define WINDOW_BYTES (16u * 1024u * 1024u)
#define CMD_BYTES 16u
#define RECORD_BYTES 16u
#define DYNAMIC_INPUT_TOKEN UINT32_MAX
#define SET_WEIGHT_WINDOW_OPCODE 44u
#define EVENT_REARM_OPCODE 2u

static uint8_t *read_file(const char *path, size_t *bytes)
{
    FILE *stream = fopen(path, "rb");
    long size;
    uint8_t *data;
    if (stream == NULL || fseek(stream, 0, SEEK_END) != 0) return NULL;
    size = ftell(stream);
    if (size <= 0 || fseek(stream, 0, SEEK_SET) != 0) { fclose(stream); return NULL; }
    data = (uint8_t *)malloc((size_t)size);
    if (data == NULL || fread(data, 1u, (size_t)size, stream) != (size_t)size) {
        free(data); fclose(stream); return NULL;
    }
    fclose(stream); *bytes = (size_t)size; return data;
}

static uint64_t load_u64(const uint8_t *source)
{
    uint64_t value = 0u;
    uint32_t index;
    for (index = 0u; index < 8u; ++index) value |= (uint64_t)source[index] << (index * 8u);
    return value;
}

static uint32_t load_u32(const uint8_t *source)
{
    return (uint32_t)source[0] | ((uint32_t)source[1] << 8u) |
           ((uint32_t)source[2] << 16u) | ((uint32_t)source[3] << 24u);
}

static uint32_t opcode_field(const uint8_t *command)
{
    return (uint32_t)(load_u64(command + 8u) >> 58u) & 0x3fu;
}

static size_t align64(size_t value) { return (value + 63u) & ~(size_t)63u; }

static int write_file(const char *path, const uint8_t *data, size_t bytes)
{
    FILE *stream;
    int failed;
    if (path == NULL || path[0] == '\0') return 0;
    stream = fopen(path, "wb");
    if (stream == NULL) return 1;
    failed = fwrite(data, 1u, bytes, stream) != bytes;
    if (fclose(stream) != 0) failed = 1;
    return failed;
}

static int run_program(npu_model_t *model, const npu_config_t *config,
                       const uint8_t *commands, uint32_t command_count,
                       uint64_t *cycles, const uint8_t *checkpoints,
                       uint8_t *layer_outputs)
{
    uint32_t command_start;
    uint32_t next_checkpoint = 0u;
    const char *command_dump_path = getenv("QWEN25_CMODEL_COMMAND_L1_DUMP");
    const char *command_dump_index_text =
        getenv("QWEN25_CMODEL_COMMAND_L1_DUMP_INDEX");
    uint32_t command_dump_index = UINT32_MAX;
    uint64_t started = model->cycle;
    if (checkpoints != NULL && command_dump_path != NULL &&
        command_dump_path[0] != '\0' && command_dump_index_text != NULL &&
        command_dump_index_text[0] != '\0') {
        char *end = NULL;
        unsigned long parsed = strtoul(command_dump_index_text, &end, 0);
        if (end != command_dump_index_text && *end == '\0' &&
            parsed < command_count) {
            command_dump_index = (uint32_t)parsed;
        }
    }
    for (command_start = 0u; command_start < command_count;) {
        uint32_t batch = command_count - command_start;
        uint32_t index;
        if (batch > config->task_entries) batch = config->task_entries;
        if (batch > NPU_MAX_TASKS) batch = NPU_MAX_TASKS;
        if (checkpoints != NULL && next_checkpoint < LAYERS) {
            uint32_t checkpoint = load_u32(checkpoints + next_checkpoint * 4u);
            if (checkpoint >= command_start && checkpoint < command_start + batch)
                batch = checkpoint - command_start + 1u;
        }
        if (command_dump_index >= command_start &&
            command_dump_index < command_start + batch) {
            batch = command_dump_index - command_start + 1u;
        }
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = commands + (size_t)(command_start + index) * CMD_BYTES;
            uint32_t opcode = opcode_field(command);
            if (opcode == SET_WEIGHT_WINDOW_OPCODE ||
                opcode == EVENT_REARM_OPCODE) {
                batch = index == 0u ? 1u : index;
                break;
            }
        }
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = commands + (size_t)(command_start + index) * CMD_BYTES;
            npu_status_t status = npu_model_submit_wire(
                model, load_u64(command), load_u64(command + 8u));
            if (status != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "submit failed command=%u status=%u\n",
                        command_start + index, (unsigned)status);
                return 1;
            }
        }
        if (npu_model_run(model, UINT64_C(1000000000)) != NPU_STATUS_SUCCESS) {
            fprintf(stderr, "prompt program timed out command=%u cycles=%" PRIu64 "\n",
                    command_start, model->cycle);
            return 1;
        }
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = commands + (size_t)(command_start + index) * CMD_BYTES;
            uint16_t id = (uint16_t)((load_u64(command + 8u) >> 48u) & 0x3ffu);
            npu_task_result_t result = {0};
            npu_status_t status = npu_model_query(model, id, 1, &result);
            if (status != NPU_STATUS_SUCCESS || result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "task failed command=%u id=%u query=%u status=%u fault=0x%" PRIx64
                        " error=0x%" PRIx32 "\n",
                        command_start + index, (unsigned)id, (unsigned)status,
                        (unsigned)result.status, result.fault_addr, result.error_info);
                return 1;
            }
        }
        command_start += batch;
        if (command_dump_index != UINT32_MAX &&
            command_start == command_dump_index + 1u) {
            if (write_file(command_dump_path, model->l1, L1_BYTES) != 0) {
                fprintf(stderr, "cannot write command L1 checkpoint\n");
                return 1;
            }
            command_dump_index = UINT32_MAX;
        }
        if (checkpoints != NULL && next_checkpoint < LAYERS &&
            command_start == load_u32(checkpoints + next_checkpoint * 4u) + 1u) {
            memcpy(layer_outputs + next_checkpoint * HIDDEN * 2u,
                   model->l1 + LAYER_OUTPUT_L1, HIDDEN * 2u);
            if (next_checkpoint == 0u &&
                write_file(getenv("QWEN25_CMODEL_LAYER0_L1_DUMP"),
                           model->l1, L1_BYTES) != 0) {
                fprintf(stderr, "cannot write layer-0 L1 checkpoint\n");
                return 1;
            }
            ++next_checkpoint;
        }
    }
    if (checkpoints != NULL && next_checkpoint != LAYERS) {
        fprintf(stderr, "did not reach every layer checkpoint\n");
        return 1;
    }
    *cycles = model->cycle - started;
    return 0;
}

int main(int argc, char **argv)
{
    uint8_t *commands = NULL, *embedding = NULL, *weights = NULL;
    uint8_t *parameters = NULL, *records = NULL, *ddr = NULL, *l1 = NULL;
    uint8_t *checkpoints = NULL, *layer_outputs = NULL;
    size_t command_bytes = 0u, embedding_bytes = 0u, weight_bytes = 0u;
    size_t parameter_bytes = 0u, record_bytes = 0u;
    size_t weight_base, parameter_base, ddr_bytes;
    uint64_t bases[6] = {0u};
    npu_config_t config;
    npu_model_t model;
    uint64_t prompt_cycles = 0u, decode_cycles = 0u;
    uint32_t position_count, position, output_token = 0u;
    uint32_t prompt_positions = 0u, decode_positions = 0u;
    int exit_code = 1;

    size_t checkpoint_bytes = 0u;
    if (argc != 7 && argc != 9) {
        fprintf(stderr, "usage: runner CMD EMBED WEIGHT PARAM_KV RECORDS KV_OFFSET [CHECKPOINTS OUTPUT]\n");
        return 2;
    }
    commands = read_file(argv[1], &command_bytes);
    embedding = read_file(argv[2], &embedding_bytes);
    weights = read_file(argv[3], &weight_bytes);
    parameters = read_file(argv[4], &parameter_bytes);
    records = read_file(argv[5], &record_bytes);
    if (argc == 9) {
        checkpoints = read_file(argv[7], &checkpoint_bytes);
        layer_outputs = (uint8_t *)malloc(LAYERS * HIDDEN * 2u);
    }
    if (commands == NULL || embedding == NULL || weights == NULL ||
        parameters == NULL || records == NULL || command_bytes % CMD_BYTES != 0u ||
        record_bytes % RECORD_BYTES != 0u || embedding_bytes != (size_t)151936u * HIDDEN ||
        (argc == 9 && (checkpoints == NULL || layer_outputs == NULL ||
                       checkpoint_bytes != LAYERS * 4u))) {
        fprintf(stderr, "cannot load prompt bundle\n"); goto cleanup;
    }
    position_count = (uint32_t)(record_bytes / RECORD_BYTES);
    weight_base = align64(embedding_bytes);
    parameter_base = align64(weight_base + weight_bytes);
    ddr_bytes = align64(parameter_base + parameter_bytes + 8u);
    ddr = (uint8_t *)calloc(1u, ddr_bytes);
    l1 = (uint8_t *)calloc(1u, L1_BYTES);
    if (ddr == NULL || l1 == NULL) goto cleanup;
    memcpy(ddr, embedding, embedding_bytes);
    memcpy(ddr + weight_base, weights, weight_bytes);
    memcpy(ddr + parameter_base, parameters, parameter_bytes);
    bases[1] = 0u;
    bases[2] = (uint64_t)weight_base;
    bases[3] = (uint64_t)(weight_base + 16u * WINDOW_BYTES);
    bases[5] = (uint64_t)parameter_base;
    {
        uint64_t kv_offset = strtoull(argv[6], NULL, 0);
        if (kv_offset >= parameter_bytes) {
            fprintf(stderr, "invalid KV file offset\n"); goto cleanup;
        }
        bases[4] = (uint64_t)parameter_base + kv_offset;
    }

    npu_config_reference(&config);
    config.l1_bytes = L1_BYTES;
    if (npu_model_init(&model, &config, l1, L1_BYTES, ddr, ddr_bytes) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(&model, bases, 0u, ddr_bytes - 8u) !=
            NPU_STATUS_SUCCESS) {
        fprintf(stderr, "cannot initialize prompt CModel\n"); goto cleanup;
    }
    for (position = 0u; position < position_count; ++position) {
        const uint8_t *record = records + (size_t)position * RECORD_BYTES;
        uint64_t offset = load_u64(record);
        uint32_t count = load_u32(record + 8u);
        uint32_t encoded_input = load_u32(record + 12u);
        uint32_t input_token = encoded_input;
        int dynamic_input = encoded_input == DYNAMIC_INPUT_TOKEN;
        uint64_t cycles;
        if (offset > command_bytes || (uint64_t)count * CMD_BYTES > command_bytes - offset) {
            fprintf(stderr, "invalid prompt record position=%u\n", position); goto cleanup;
        }
        if (dynamic_input) {
            if (position == 0u || output_token >= 151936u) {
                fprintf(stderr, "invalid dynamic input position=%u token=%u\n",
                        position, output_token);
                goto cleanup;
            }
            input_token = output_token;
            if (decode_positions == 0u) {
                printf("QWEN25_CMODEL_GENERATED_TOKEN index=0 token=%u source=prompt\n",
                       input_token);
            }
        }
        memcpy(l1 + TOKEN_INDEX_L1, &input_token, sizeof(input_token));
        if (run_program(&model, &config, commands + offset, count, &cycles,
                        argc == 9 && position + 1u == position_count ? checkpoints : NULL,
                        layer_outputs) != 0) goto cleanup;
        memcpy(&output_token, l1 + ARGMAX_RESULT_L1, sizeof(output_token));
        if (dynamic_input) {
            decode_cycles += cycles;
            ++decode_positions;
        } else {
            prompt_cycles += cycles;
            ++prompt_positions;
        }
        printf("QWEN25_PROMPT_POSITION position=%u input=%u output=%u commands=%u "
               "dynamic_input=%u cycles=%" PRIu64 " cumulative=%" PRIu64 "\n",
               position, input_token, output_token, count,
               (unsigned)dynamic_input, cycles, prompt_cycles + decode_cycles);
        if (dynamic_input) {
            printf("QWEN25_CMODEL_GENERATED_TOKEN index=%u token=%u source=decode\n",
                   decode_positions, output_token);
        }
        fflush(stdout);
    }
    if (decode_positions == 0u) {
        printf("QWEN25_CMODEL_GENERATED_TOKEN index=0 token=%u source=prompt\n",
               output_token);
    }
    printf("QWEN25_STATIC_PROMPT_CMODEL_PASS positions=%u output=%u "
           "cycles=%" PRIu64 " prompt_positions=%u decode_positions=%u "
           "generated_tokens=%u prefill_cycles=%" PRIu64
           " decode_cycles=%" PRIu64 " core_active=%" PRIu64 " dma_active=%" PRIu64
           " matrix_mac_active=%" PRIu64 "\n",
           position_count, output_token, prompt_cycles + decode_cycles,
           prompt_positions, decode_positions, decode_positions + 1u,
           prompt_cycles, decode_cycles,
           model.perf.core_active_cycles, model.perf.dma_active_cycles,
           model.perf.matrix_mac_active_cycles);
    if (argc == 9) {
        FILE *output = fopen(argv[8], "wb");
        if (output == NULL || fwrite(&output_token, 1u, 4u, output) != 4u ||
            fwrite(layer_outputs, 1u, LAYERS * HIDDEN * 2u, output) !=
                LAYERS * HIDDEN * 2u ||
            fclose(output) != 0) {
            if (output != NULL) fclose(output);
            fprintf(stderr, "cannot write prompt checkpoints\n");
            goto cleanup;
        }
    }
    exit_code = 0;

cleanup:
    free(commands); free(embedding); free(weights); free(parameters);
    free(records); free(checkpoints); free(layer_outputs); free(ddr); free(l1);
    return exit_code;
}
