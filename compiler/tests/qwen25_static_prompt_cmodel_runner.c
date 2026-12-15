/* Execute consecutive position-specialized programs with one persistent KV ring.
 *
 * The optional ``--session`` mode is a line-oriented process ABI for the chat
 * frontend.  It retains the CModel, its L1 image, DDR image and KV ring after
 * every completed position.  The host supplies only a uint32 token per line:
 *
 *   HOST_TOKEN <id>  write a tokenizer/ChatML token at the next position
 *   FEEDBACK_TOKEN   write the previous Argmax token at the next position
 *   QUIT             close the resident session cleanly
 */

#include "npu_cmodel.h"

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L1_BYTES (1024u * 1024u)
#define TOKEN_INDEX_L1 0xFFFF0u
#define ARGMAX_RESULT_L1 0xe0000u
#define LAYER_OUTPUT_L1 0xd7c00u
#define HIDDEN 896u
#define LAYERS 24u
#define WINDOW_BYTES (16u * 1024u * 1024u)
#define CMD_BYTES 16u
#define RECORD_BYTES 16u
#define DYNAMIC_INPUT_TOKEN UINT32_MAX
#define SET_WEIGHT_WINDOW_OPCODE 44u
#define SET_KV_WINDOW_OPCODE 46u
#define EVENT_REARM_OPCODE 2u
#define EVENT_REARM_RANGE_OPCODE 52u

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

static uint16_t command_id_field(const uint8_t *command)
{
    return (uint16_t)((load_u64(command + 8u) >> 48u) & 0x3ffu);
}

/* Keep the task FIFO populated through ordinary command ranges.  Window/event
 * controls remain explicit barriers below, while this path lets the persistent
 * decoder program overlap command admission with active DMA/Matrix work. */
static int run_streaming_range(npu_model_t *model, const uint8_t *commands,
                               uint32_t command_start, uint32_t command_count,
                               uint64_t max_cycles)
{
    uint32_t pending_commands[NPU_MAX_TASKS];
    uint32_t pending_count = 0u;
    uint32_t submitted = 0u;
    uint64_t start_cycle = model->cycle;

    while (submitted < command_count || pending_count != 0u) {
        while (submitted < command_count &&
               pending_count < model->config.task_entries) {
            uint32_t absolute = command_start + submitted;
            const uint8_t *command = commands + (size_t)absolute * CMD_BYTES;
            npu_status_t status = npu_model_submit_wire(
                model, load_u64(command), load_u64(command + 8u));
            if (status == NPU_STATUS_BUSY) break;
            if (status != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "submit failed command=%u status=%u\n",
                        absolute, (unsigned)status);
                return 1;
            }
            pending_commands[pending_count++] = absolute;
            ++submitted;
        }
        if (pending_count == 0u) {
            fprintf(stderr, "stream feeder made no progress command=%u\n",
                    command_start + submitted);
            return 1;
        }
        (void)npu_model_step_to_event(
            model, max_cycles - (model->cycle - start_cycle) + 1u);
        if (model->cycle - start_cycle > max_cycles) {
            fprintf(stderr, "stream range timed out command=%u cycles=%" PRIu64 "\n",
                    command_start + submitted, model->cycle);
            return 1;
        }
        {
            uint32_t pending = 0u;
            while (pending < pending_count) {
                uint32_t absolute = pending_commands[pending];
                const uint8_t *command = commands + (size_t)absolute * CMD_BYTES;
                npu_task_result_t result = {0};
                npu_status_t status = npu_model_query(
                    model, command_id_field(command), 1, &result);
                if (status == NPU_STATUS_BUSY) {
                    ++pending;
                    continue;
                }
                if (status != NPU_STATUS_SUCCESS ||
                    result.status != NPU_STATUS_SUCCESS) {
                    fprintf(stderr,
                            "task failed command=%u id=%u query=%u status=%u "
                            "fault=0x%" PRIx64 " error=0x%" PRIx32 "\n",
                            absolute, (unsigned)command_id_field(command),
                            (unsigned)status, (unsigned)result.status,
                            result.fault_addr, result.error_info);
                    return 1;
                }
                pending_commands[pending] = pending_commands[--pending_count];
            }
        }
    }
    return 0;
}

static size_t align64(size_t value) { return (value + 63u) & ~(size_t)63u; }

static int run_program(npu_model_t *model, const npu_config_t *config,
                       const uint8_t *commands, uint32_t command_count,
                       uint64_t *cycles, const uint8_t *checkpoints,
                       uint8_t *layer_outputs, uint32_t position,
                       uint32_t valid_tokens);

static int flush_progress(void)
{
    if (fflush(stdout) == 0) return 0;
    fputs("cannot flush CModel session progress\n", stderr);
    return 1;
}

/* Return 0 for a host token, 1 for feedback, 2 for QUIT and -1 for malformed
 * input.  Keep the protocol deliberately scalar: tokenization, text decoding
 * and sampling policy remain in the frontend, while the CModel owns all NPU
 * state. */
static int parse_session_request(char *line, uint32_t vocabulary,
                                 uint32_t *token)
{
    const char host_prefix[] = "HOST_TOKEN ";
    char *cursor;
    char *end = NULL;
    unsigned long value;

    if (line == NULL || token == NULL || vocabulary == 0u) return -1;
    cursor = line;
    while (*cursor == ' ' || *cursor == '\t') ++cursor;
    if (strcmp(cursor, "QUIT") == 0) return 2;
    if (strcmp(cursor, "FEEDBACK_TOKEN") == 0) return 1;
    if (strncmp(cursor, host_prefix, sizeof(host_prefix) - 1u) != 0) return -1;
    cursor += sizeof(host_prefix) - 1u;
    if (*cursor == '\0') return -1;
    errno = 0;
    value = strtoul(cursor, &end, 0);
    if (errno != 0 || end == cursor || *end != '\0' || value >= vocabulary) {
        return -1;
    }
    *token = (uint32_t)value;
    return 0;
}

static int run_resident_session(npu_model_t *model, const npu_config_t *config,
                                const uint8_t *commands, size_t command_bytes,
                                const uint8_t *records, uint32_t position_count,
                                uint8_t *l1)
{
    char request[96];
    uint32_t position = 0u;
    uint32_t previous_output = 0u;
    int have_previous_output = 0;

    if (model == NULL || config == NULL || commands == NULL || records == NULL ||
        l1 == NULL || position_count == 0u) {
        return 1;
    }
    printf("QWEN25_CMODEL_SESSION_READY positions=%u absolute_position=0 "
           "protocol=HOST_TOKEN_FEEDBACK_TOKEN\n", position_count);
    if (flush_progress() != 0) return 1;
    while (fgets(request, sizeof(request), stdin) != NULL) {
        const uint8_t *record;
        uint64_t offset;
        uint32_t count;
        uint32_t input = 0u;
        uint64_t cycles;
        npu_perf_t perf_before;
        int action;
        const char *source;
        size_t length = strlen(request);

        while (length != 0u &&
               (request[length - 1u] == '\n' || request[length - 1u] == '\r')) {
            request[--length] = '\0';
        }
        action = parse_session_request(request, 151936u, &input);
        if (action == 2) {
            printf("QWEN25_CMODEL_SESSION_END positions=%u cycles=%" PRIu64 "\n",
                   position, model->cycle);
            return flush_progress();
        }
        if (action < 0) {
            fprintf(stderr, "invalid session request: %s\n", request);
            return 1;
        }
        if (position >= position_count) {
            fprintf(stderr, "session position capacity exhausted position=%u capacity=%u\n",
                    position, position_count);
            return 1;
        }
        if (action == 1) {
            if (!have_previous_output) {
                fputs("FEEDBACK_TOKEN requested before an NPU output\n", stderr);
                return 1;
            }
            input = previous_output;
            source = "feedback";
        } else {
            source = "host";
        }
        record = records + (size_t)position * RECORD_BYTES;
        offset = load_u64(record);
        count = load_u32(record + 8u);
        if (offset > command_bytes || count == 0u ||
            (uint64_t)count * CMD_BYTES > command_bytes - offset) {
            fprintf(stderr, "invalid session record position=%u\n", position);
            return 1;
        }
        memcpy(l1 + TOKEN_INDEX_L1, &input, sizeof(input));
        perf_before = model->perf;
        if (run_program(model, config, commands + offset, count, &cycles,
                        NULL, NULL, position, position + 1u) != 0) {
            return 1;
        }
        memcpy(&previous_output, l1 + ARGMAX_RESULT_L1, sizeof(previous_output));
        if (previous_output >= 151936u) {
            fprintf(stderr, "invalid Argmax token position=%u token=%u\n",
                    position, previous_output);
            return 1;
        }
        printf("QWEN25_CMODEL_SESSION_STEP position=%u source=%s input=%u "
               "output=%u cycles=%" PRIu64 " cumulative=%" PRIu64 "\n",
               position, source, input, previous_output, cycles, model->cycle);
        printf("QWEN25_CMODEL_SESSION_PERF position=%u core_active=%" PRIu64
               " dma_active=%" PRIu64 " dma_read_bytes=%" PRIu64
               " dma_write_bytes=%" PRIu64 " dma_read_transactions=%" PRIu64
               " dma_compute_overlap=%" PRIu64 " matrix_mac_active=%" PRIu64
               " matrix_accum_active=%" PRIu64 " complex_fp_active=%" PRIu64
               " l1_bank_stall=%" PRIu64 " matrix_operand_stall=%" PRIu64
               "\n",
               position,
               model->perf.core_active_cycles - perf_before.core_active_cycles,
               model->perf.dma_active_cycles - perf_before.dma_active_cycles,
               model->perf.dma_read_bytes - perf_before.dma_read_bytes,
               model->perf.dma_write_bytes - perf_before.dma_write_bytes,
               model->perf.dma_stream_read_transactions
                   - perf_before.dma_stream_read_transactions,
               model->perf.dma_compute_overlap_cycles
                   - perf_before.dma_compute_overlap_cycles,
               model->perf.matrix_mac_active_cycles
                   - perf_before.matrix_mac_active_cycles,
               model->perf.matrix_accum_active_cycles
                   - perf_before.matrix_accum_active_cycles,
               model->perf.cme_fp_active_cycles - perf_before.cme_fp_active_cycles,
               model->perf.l1_bank_stall_cycles
                   - perf_before.l1_bank_stall_cycles,
               model->perf.matrix_operand_stall_cycles
                   - perf_before.matrix_operand_stall_cycles);
        if (flush_progress() != 0) return 1;
        ++position;
        have_previous_output = 1;
    }
    if (ferror(stdin)) {
        fputs("cannot read CModel session request\n", stderr);
        return 1;
    }
    printf("QWEN25_CMODEL_SESSION_END positions=%u cycles=%" PRIu64 " eof=1\n",
           position, model->cycle);
    return flush_progress();
}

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
                       uint8_t *layer_outputs, uint32_t position,
                       uint32_t valid_tokens)
{
    uint32_t command_start;
    uint32_t next_checkpoint = 0u;
    const char *command_dump_path = getenv("QWEN25_CMODEL_COMMAND_L1_DUMP");
    const char *command_dump_index_text =
        getenv("QWEN25_CMODEL_COMMAND_L1_DUMP_INDEX");
    uint32_t command_dump_index = UINT32_MAX;
    uint64_t started = model->cycle;
    int stream_submit = getenv("QWEN25_CMODEL_BATCH_DRAIN") == NULL;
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
        uint8_t is_guard;
        uint8_t take_guard;
        uint16_t skip_commands;
        const uint8_t *first = commands + (size_t)command_start * CMD_BYTES;
        npu_status_t guard_status = npu_program_context_guard_decode(
            load_u64(first), load_u64(first + 8u), position, valid_tokens,
            &is_guard, &take_guard, &skip_commands);
        if (guard_status != NPU_STATUS_SUCCESS) {
            fprintf(stderr, "invalid context guard command=%u\n", command_start);
            return 1;
        }
        if (is_guard != 0u) {
            if (checkpoints != NULL || command_dump_index == command_start) {
                fputs("context guards are incompatible with indexed checkpoints\n",
                      stderr);
                return 1;
            }
            if ((uint32_t)skip_commands > command_count - command_start - 1u) {
                fprintf(stderr, "context guard exceeds program command=%u skip=%u\n",
                        command_start, (unsigned)skip_commands);
                return 1;
            }
            command_start += 1u + (take_guard != 0u ? skip_commands : 0u);
            continue;
        }
        if (!stream_submit && batch > config->task_entries)
            batch = config->task_entries;
        if (!stream_submit && batch > NPU_MAX_TASKS) batch = NPU_MAX_TASKS;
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
            uint8_t scan_is_guard;
            uint8_t scan_take;
            uint16_t scan_skip;
            if (npu_program_context_guard_decode(
                    load_u64(command), load_u64(command + 8u), position,
                    valid_tokens, &scan_is_guard, &scan_take, &scan_skip) !=
                NPU_STATUS_SUCCESS) {
                fprintf(stderr, "invalid context guard command=%u\n",
                        command_start + index);
                return 1;
            }
            if (scan_is_guard != 0u) {
                batch = index;
                break;
            }
            if (opcode == SET_WEIGHT_WINDOW_OPCODE ||
                opcode == SET_KV_WINDOW_OPCODE ||
                opcode == EVENT_REARM_OPCODE ||
                opcode == EVENT_REARM_RANGE_OPCODE) {
                batch = index == 0u ? 1u : index;
                break;
            }
        }
        if (batch == 0u) continue;
        if (stream_submit) {
            if (run_streaming_range(model, commands, command_start, batch,
                                    UINT64_C(1000000000)) != 0) {
                return 1;
            }
        } else {
            for (index = 0u; index < batch; ++index) {
                const uint8_t *command = commands +
                    (size_t)(command_start + index) * CMD_BYTES;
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
                const uint8_t *command = commands +
                    (size_t)(command_start + index) * CMD_BYTES;
                uint16_t id = command_id_field(command);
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
    uint64_t previous_core_active = 0u, previous_dma_active = 0u;
    uint64_t previous_matrix_mac = 0u, previous_complex_active = 0u;
    uint64_t previous_ddr_read_bytes = 0u;
    uint32_t position_count, position, output_token = 0u;
    uint32_t prompt_positions = 0u, decode_positions = 0u;
    int session_mode = argc == 8 && strcmp(argv[7], "--session") == 0;
    int exit_code = 1;

    size_t checkpoint_bytes = 0u;
    if (!session_mode && argc != 7 && argc != 9) {
        fprintf(stderr, "usage: runner CMD EMBED WEIGHT PARAM_KV RECORDS KV_OFFSET "
                "[CHECKPOINTS OUTPUT]\n"
                "       runner CMD EMBED WEIGHT PARAM_KV RECORDS KV_OFFSET --session\n");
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
    if (session_mode) {
        if (run_resident_session(&model, &config, commands, command_bytes,
                                 records, position_count, l1) != 0) {
            goto cleanup;
        }
        exit_code = 0;
        goto cleanup;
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
                        layer_outputs, position, position + 1u) != 0) goto cleanup;
        memcpy(&output_token, l1 + ARGMAX_RESULT_L1, sizeof(output_token));
        if (dynamic_input) {
            decode_cycles += cycles;
            ++decode_positions;
        } else {
            prompt_cycles += cycles;
            ++prompt_positions;
        }
        printf("QWEN25_PROMPT_POSITION position=%u input=%u output=%u commands=%u "
               "dynamic_input=%u cycles=%" PRIu64 " cumulative=%" PRIu64
               " core_active=%" PRIu64 " dma_active=%" PRIu64
               " matrix_mac_active=%" PRIu64 " complex_active=%" PRIu64
               " ddr_read_bytes=%" PRIu64 "\n",
               position, input_token, output_token, count,
               (unsigned)dynamic_input, cycles, prompt_cycles + decode_cycles,
               model.perf.core_active_cycles - previous_core_active,
               model.perf.dma_active_cycles - previous_dma_active,
               model.perf.matrix_mac_active_cycles - previous_matrix_mac,
               model.perf.cme_fp_active_cycles - previous_complex_active,
               model.perf.dma_stream_read_bytes - previous_ddr_read_bytes);
        previous_core_active = model.perf.core_active_cycles;
        previous_dma_active = model.perf.dma_active_cycles;
        previous_matrix_mac = model.perf.matrix_mac_active_cycles;
        previous_complex_active = model.perf.cme_fp_active_cycles;
        previous_ddr_read_bytes = model.perf.dma_stream_read_bytes;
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
