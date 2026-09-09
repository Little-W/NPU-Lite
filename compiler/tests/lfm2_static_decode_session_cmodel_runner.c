/*
 * End-to-end CModel runner for a bounded sequence of position-specialized
 * LFM2 static decode programs.
 *
 * Usage:
 *   lfm2_static_decode_session_cmodel_runner <state-init.cmd128>
 *       <embedding.bin> <weights.bin> <kv.bin> <prompt-token-list>
 *       <next-token-l1-address> <vocabulary-size> <position0.cmd128>
 *       [<position1.cmd128> ...] [--stop-token <id> ...]
 *
 * ``prompt-token-list`` is a non-empty comma-separated list of uint32 token
 * IDs.  Program zero consumes its first ID, program one consumes the second
 * ID, and so on.  After the supplied prompt has been consumed, the previous
 * Argmax result is fed back as the next input.  The runner keeps one CModel,
 * one L1 image and one DDR image alive for the whole sequence: the NPU-only
 * ShortConv initializer runs exactly once and KV/ShortConv state must survive
 * every position program.
 *
 * The program intentionally reports raw IDs only.  The generated tokenizer
 * stream is responsible for UTF-8 decoding in a deployment; a Python chat
 * harness can use the same tokenizer image to render the STEP records.
 */

#include "npu_cmodel.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_L1_BYTES (1024u * 1024u)
#define ADDRESS_WINDOW_BYTES (16u * 1024u * 1024u)
#define COMMAND_BYTES 16u
#define TOKEN_SENTINEL UINT32_C(0xffffffff)
#define MAX_BATCH_IDS NPU_MAX_TASKS
#define MAX_STOP_TOKENS 16u

typedef struct {
    uint64_t weight_window_commands;
    uint64_t kv_window_commands;
    uint64_t event_rearm_commands;
    uint64_t batches;
    uint64_t isolated_window_batches;
    uint64_t isolated_rearm_batches;
} run_stats_t;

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

static int parse_token_list(const char *text, uint32_t vocabulary_size,
                            uint32_t **tokens, uint32_t *count)
{
    const char *cursor = text;
    uint32_t *parsed = NULL;
    uint32_t capacity = 0u;
    uint32_t used = 0u;

    if (text == NULL || tokens == NULL || count == NULL || *text == '\0' ||
        vocabulary_size == 0u) {
        return -1;
    }
    while (*cursor != '\0') {
        char *end = NULL;
        unsigned long value;
        uint32_t *expanded;

        if (*cursor == ',') goto fail;
        errno = 0;
        value = strtoul(cursor, &end, 0);
        if (errno != 0 || end == cursor || value >= vocabulary_size ||
            (*end != '\0' && *end != ',')) {
            goto fail;
        }
        if (used == capacity) {
            uint32_t next_capacity;

            if (capacity > UINT32_MAX / 2u) {
                goto fail;
            }
            next_capacity = capacity == 0u ? 8u : capacity * 2u;
            expanded = (uint32_t *)realloc(parsed,
                                           (size_t)next_capacity * sizeof(*parsed));
            if (expanded == NULL) goto fail;
            parsed = expanded;
            capacity = next_capacity;
        }
        parsed[used++] = (uint32_t)value;
        if (*end == '\0') break;
        cursor = end + 1;
        if (*cursor == '\0') goto fail;
    }
    *tokens = parsed;
    *count = used;
    return 0;

fail:
    free(parsed);
    return -1;
}

static int is_stop_token(uint32_t token, const uint32_t *stop_tokens,
                         uint32_t stop_count)
{
    uint32_t index;

    for (index = 0u; index < stop_count; ++index) {
        if (token == stop_tokens[index]) return 1;
    }
    return 0;
}

/* The chat frontend reads this runner through a pipe.  stdout becomes fully
 * buffered in that case, so every machine-readable progress record must be
 * committed before the next position image can take minutes to execute. */
static int emit_progress(const char *format, ...)
{
    va_list arguments;
    int written;

    va_start(arguments, format);
    written = vfprintf(stdout, format, arguments);
    va_end(arguments);
    if (written < 0 || fflush(stdout) != 0) {
        fputs("cannot flush LFM static session progress\n", stderr);
        return -1;
    }
    return 0;
}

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

static uint64_t load_u64(const uint8_t *source)
{
    uint64_t value = 0u;
    uint32_t index;

    for (index = 0u; index < 8u; ++index) {
        value |= (uint64_t)source[index] << (index * 8u);
    }
    return value;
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

static int is_window_switch(const npu_cmd_t *command)
{
    return command->engine == NPU_ENGINE_CONTROL &&
           (command->opcode == NPU_CTRL_SET_WEIGHT_WINDOW ||
            command->opcode == NPU_CTRL_SET_KV_WINDOW);
}

/* Inline cmd128 carries only Event IDs.  A window root or Event generation is
 * resolved when the command enters the scheduler, so these controls need a
 * submit/run/query boundary before the following command is admitted. */
static int is_submission_barrier(const npu_cmd_t *command)
{
    return is_window_switch(command) ||
           (command->engine == NPU_ENGINE_CONTROL &&
            command->opcode == NPU_CTRL_EVENT_REARM);
}

static void report_command_context(const char *prefix, const char *phase,
                                   uint32_t position,
                                   uint32_t command_offset)
{
    if (position == UINT32_MAX) {
        fprintf(stderr,
                "%s: phase=%s command=%" PRIu32,
                prefix, phase, command_offset);
    } else {
        fprintf(stderr,
                "%s: phase=%s position=%" PRIu32 " command=%" PRIu32,
                prefix, phase, position, command_offset);
    }
}

static void report_task_failure(const char *phase, uint32_t position,
                                uint32_t command_offset,
                                const npu_task_result_t *result)
{
    report_command_context("LFM static session task failed", phase, position,
                           command_offset);
    fprintf(stderr, " id=%u status=%u fault=0x%" PRIx64 " error=0x%" PRIx32
                    "\n",
            (unsigned)result->command_id, (unsigned)result->status,
            result->fault_addr, result->error_info);
}

static void add_stats(run_stats_t *total, const run_stats_t *increment)
{
    total->weight_window_commands += increment->weight_window_commands;
    total->kv_window_commands += increment->kv_window_commands;
    total->event_rearm_commands += increment->event_rearm_commands;
    total->batches += increment->batches;
    total->isolated_window_batches += increment->isolated_window_batches;
    total->isolated_rearm_batches += increment->isolated_rearm_batches;
}

static int run_commands(npu_model_t *model, const npu_config_t *config,
                        const uint8_t *commands, uint32_t command_count,
                        const char *phase, uint32_t position,
                        run_stats_t *stats)
{
    uint32_t command_offset = 0u;

    if (model == NULL || config == NULL || commands == NULL || phase == NULL ||
        stats == NULL || command_count == 0u) {
        return -1;
    }
    memset(stats, 0, sizeof(*stats));
    while (command_offset < command_count) {
        npu_cmd_t first;
        uint32_t batch;
        uint16_t batch_ids[MAX_BATCH_IDS];
        uint32_t index;
        int first_is_barrier;

        if (decode_command(commands + (size_t)command_offset * COMMAND_BYTES,
                           &first) != 0) {
            report_command_context("cannot decode", phase, position,
                                   command_offset);
            fputc('\n', stderr);
            return -1;
        }
        first_is_barrier = is_submission_barrier(&first);
        batch = command_count - command_offset;
        if (batch > config->task_entries) batch = config->task_entries;
        if (batch > MAX_BATCH_IDS) return -1;
        if (first_is_barrier) {
            batch = 1u;
            if (is_window_switch(&first)) {
                stats->isolated_window_batches++;
            } else {
                stats->isolated_rearm_batches++;
            }
        } else {
            for (index = 1u; index < batch; ++index) {
                npu_cmd_t candidate;

                if (decode_command(
                        commands + (size_t)(command_offset + index) * COMMAND_BYTES,
                        &candidate) != 0) {
                    report_command_context("cannot decode", phase, position,
                                           command_offset + index);
                    fputc('\n', stderr);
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
            npu_status_t status;
            uint32_t earlier;

            if (decode_command(command, &decoded) != 0) return -1;
            for (earlier = 0u; earlier < index; ++earlier) {
                if (batch_ids[earlier] == decoded.command_id) {
                    report_command_context(
                        "command ID reused before acknowledgement", phase,
                        position, command_offset + index);
                    fprintf(stderr, " id=%u\n", (unsigned)decoded.command_id);
                    return -1;
                }
            }
            status = npu_model_submit_wire(
                model, load_u64(command), load_u64(command + 8u));
            if (status != NPU_STATUS_SUCCESS) {
                report_command_context("submit failed", phase, position,
                                       command_offset + index);
                fprintf(stderr, " id=%u status=%u\n", (unsigned)decoded.command_id,
                        (unsigned)status);
                return -1;
            }
            batch_ids[index] = decoded.command_id;
            if (decoded.engine == NPU_ENGINE_CONTROL &&
                decoded.opcode == NPU_CTRL_SET_WEIGHT_WINDOW) {
                stats->weight_window_commands++;
            }
            if (decoded.engine == NPU_ENGINE_CONTROL &&
                decoded.opcode == NPU_CTRL_SET_KV_WINDOW) {
                stats->kv_window_commands++;
            }
            if (decoded.engine == NPU_ENGINE_CONTROL &&
                decoded.opcode == NPU_CTRL_EVENT_REARM) {
                stats->event_rearm_commands++;
            }
        }
        if (npu_model_run(model, UINT64_C(1000000000)) != NPU_STATUS_SUCCESS) {
            report_command_context("run timed out", phase, position,
                                   command_offset);
            fputc('\n', stderr);
            return -1;
        }
        for (index = 0u; index < batch; ++index) {
            npu_task_result_t result = {0};
            npu_status_t status = npu_model_query(model, batch_ids[index], 1,
                                                  &result);

            if (status != NPU_STATUS_SUCCESS || result.status != NPU_STATUS_SUCCESS) {
                report_task_failure(phase, position, command_offset + index,
                                    &result);
                return -1;
            }
        }
        if (!npu_model_idle(model)) {
            report_command_context("model is not idle after batch", phase,
                                   position, command_offset);
            fputc('\n', stderr);
            return -1;
        }
        stats->batches++;
        command_offset += batch;
    }
    return 0;
}

static int load_command_image(const char *path, uint8_t **commands,
                              uint32_t *command_count)
{
    size_t bytes;
    uint8_t *image;

    if (path == NULL || commands == NULL || command_count == NULL ||
        file_size(path, &bytes) != 0 || bytes == 0u ||
        bytes % COMMAND_BYTES != 0u || bytes / COMMAND_BYTES > UINT32_MAX) {
        return -1;
    }
    image = (uint8_t *)malloc(bytes);
    if (image == NULL || read_file_exact(path, image, bytes) != 0) {
        free(image);
        return -1;
    }
    *commands = image;
    *command_count = (uint32_t)(bytes / COMMAND_BYTES);
    return 0;
}

int main(int argc, char **argv)
{
    const char *state_init_path;
    const char *embedding_path;
    const char *weight_path;
    const char *kv_path;
    const char *token_text;
    size_t embedding_bytes = 0u;
    size_t weight_bytes = 0u;
    size_t kv_bytes = 0u;
    uint32_t output_token_l1;
    uint32_t vocabulary_size;
    uint32_t *prompt_tokens = NULL;
    uint32_t prompt_count = 0u;
    const char **program_paths = NULL;
    uint32_t program_count = 0u;
    uint32_t stop_tokens[MAX_STOP_TOKENS];
    uint32_t stop_count = 0u;
    uint64_t weight_root;
    uint64_t after_weights;
    uint64_t kv_root;
    uint64_t ddr_bytes64;
    uint8_t *state_init = NULL;
    uint32_t state_init_count = 0u;
    uint8_t *ddr = NULL;
    uint8_t *l1 = NULL;
    uint64_t bases[6] = {0u};
    npu_config_t config;
    npu_model_t model;
    run_stats_t total_stats = {0};
    uint64_t total_command_count = 0u;
    uint32_t last_output = TOKEN_SENTINEL;
    int exit_code = 1;
    uint32_t position;
    uint32_t executed_program_count = 0u;
    int stopped = 0;

    if (argc < 9) {
        fprintf(stderr,
                "usage: %s <state-init.cmd128> <embedding.bin> <weights.bin> "
                "<kv.bin> <prompt-token-list> <next-token-l1-address> "
                "<vocabulary-size> <position0.cmd128> "
                "[<position1.cmd128> ...] [--stop-token <id> ...]\n",
                argv[0]);
        return 2;
    }
    state_init_path = argv[1];
    embedding_path = argv[2];
    weight_path = argv[3];
    kv_path = argv[4];
    token_text = argv[5];
    if (parse_u32(argv[6], &output_token_l1) != 0 ||
        parse_u32(argv[7], &vocabulary_size) != 0 || vocabulary_size == 0u ||
        output_token_l1 % 4u != 0u ||
        output_token_l1 > TEST_L1_BYTES - sizeof(uint32_t) ||
        parse_token_list(token_text, vocabulary_size, &prompt_tokens,
                         &prompt_count) != 0) {
        fprintf(stderr, "invalid scalar handoff or prompt token list\n");
        return 2;
    }
    program_paths = (const char **)calloc((size_t)(argc - 8), sizeof(*program_paths));
    if (program_paths == NULL) {
        fprintf(stderr, "cannot allocate position-program list\n");
        goto cleanup;
    }
    {
        int argument_index;

        for (argument_index = 8; argument_index < argc; ++argument_index) {
            if (strcmp(argv[argument_index], "--stop-token") == 0) {
                if (argument_index + 1 >= argc || stop_count >= MAX_STOP_TOKENS ||
                    parse_u32(argv[++argument_index], &stop_tokens[stop_count]) != 0 ||
                    stop_tokens[stop_count] >= vocabulary_size) {
                    fprintf(stderr, "invalid --stop-token argument\n");
                    goto cleanup;
                }
                stop_count++;
            } else {
                program_paths[program_count++] = argv[argument_index];
            }
        }
    }
    if (program_count < prompt_count) {
        fprintf(stderr,
                "need at least one position program for every prompt token\n");
        goto cleanup;
    }
    if (file_size(embedding_path, &embedding_bytes) != 0 ||
        file_size(weight_path, &weight_bytes) != 0 ||
        file_size(kv_path, &kv_bytes) != 0 || embedding_bytes % 8u != 0u ||
        weight_bytes % 8u != 0u || kv_bytes % 8u != 0u ||
        load_command_image(state_init_path, &state_init, &state_init_count) != 0) {
        fprintf(stderr, "invalid static decode image\n");
        goto cleanup;
    }
    if (checked_align_up((uint64_t)embedding_bytes, ADDRESS_WINDOW_BYTES,
                         &weight_root) != 0 ||
        checked_add(weight_root, (uint64_t)weight_bytes, &after_weights) != 0 ||
        checked_align_up(after_weights, ADDRESS_WINDOW_BYTES, &kv_root) != 0 ||
        checked_add(kv_root, (uint64_t)kv_bytes, &ddr_bytes64) != 0 ||
        checked_add(ddr_bytes64, 8u, &ddr_bytes64) != 0 || ddr_bytes64 > SIZE_MAX) {
        fprintf(stderr, "DDR image layout overflows host address space\n");
        goto cleanup;
    }
    ddr = (uint8_t *)calloc(1u, (size_t)ddr_bytes64);
    l1 = (uint8_t *)calloc(1u, TEST_L1_BYTES);
    if (ddr == NULL || l1 == NULL ||
        read_file_exact(embedding_path, ddr, embedding_bytes) != 0 ||
        read_file_exact(weight_path, ddr + (size_t)weight_root, weight_bytes) != 0 ||
        read_file_exact(kv_path, ddr + (size_t)kv_root, kv_bytes) != 0) {
        fprintf(stderr, "cannot allocate or load static decode images\n");
        goto cleanup;
    }
    bases[1] = 0u;
    bases[2] = weight_root;
    /* Selectors 3/4 are unused by this image but must remain legal roots. */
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
    {
        run_stats_t state_stats;
        uint64_t before = model.cycle;

        if (run_commands(&model, &config, state_init, state_init_count,
                         "state-init", UINT32_MAX, &state_stats) != 0) {
            goto cleanup;
        }
        add_stats(&total_stats, &state_stats);
        total_command_count += state_init_count;
        if (emit_progress(
                "LFM2 static decode session CModel STATE_INIT: commands=%" PRIu32
                " cycles=%" PRIu64 "\n",
                state_init_count, model.cycle - before) != 0) {
            goto cleanup;
        }
    }
    for (position = 0u; position < program_count; ++position) {
        const char *program_path = program_paths[position];
        uint8_t *program = NULL;
        uint32_t program_commands = 0u;
        run_stats_t step_stats;
        uint64_t before = model.cycle;
        uint32_t input_token = position < prompt_count
                                   ? prompt_tokens[position]
                                   : last_output;
        const char *source = position < prompt_count ? "prompt" : "feedback";
        uint32_t output_token;

        if (input_token == TOKEN_SENTINEL || input_token >= vocabulary_size ||
            load_command_image(program_path, &program, &program_commands) != 0) {
            fprintf(stderr, "cannot load position=%" PRIu32 " command image\n",
                    position);
            free(program);
            goto cleanup;
        }
        memcpy(l1, &input_token, sizeof(input_token));
        memcpy(l1 + output_token_l1, &(uint32_t){TOKEN_SENTINEL},
               sizeof(uint32_t));
        if (run_commands(&model, &config, program, program_commands,
                         "token", position, &step_stats) != 0) {
            free(program);
            goto cleanup;
        }
        memcpy(&output_token, l1 + output_token_l1, sizeof(output_token));
        free(program);
        if (output_token == TOKEN_SENTINEL || output_token >= vocabulary_size) {
            fprintf(stderr,
                    "invalid completed position=%" PRIu32 " token=%" PRIu32 "\n",
                    position, output_token);
            goto cleanup;
        }
        add_stats(&total_stats, &step_stats);
        total_command_count += program_commands;
        last_output = output_token;
        if (emit_progress(
                "LFM2 static decode session CModel STEP: position=%" PRIu32
                " source=%s input=%" PRIu32 " output=%" PRIu32
                " commands=%" PRIu32 " cycles=%" PRIu64 "\n",
                position, source, input_token, output_token, program_commands,
                model.cycle - before) != 0) {
            goto cleanup;
        }
        executed_program_count = position + 1u;
        if (position + 1u >= prompt_count &&
            is_stop_token(output_token, stop_tokens, stop_count)) {
            stopped = 1;
            break;
        }
    }
    if (model.perf.cmd_accepted != total_command_count ||
        model.perf.task_success != total_command_count ||
        model.perf.task_failed != 0u || !npu_model_idle(&model)) {
        fprintf(stderr,
                "invalid completed session: accepted=%" PRIu64
                " success=%" PRIu64 " failed=%" PRIu64
                " expected=%" PRIu64 "\n",
                model.perf.cmd_accepted, model.perf.task_success,
                model.perf.task_failed, total_command_count);
        goto cleanup;
    }
    if (emit_progress(
            "LFM2 static decode session CModel PASS: prompt_tokens=%" PRIu32
            " generated_tokens=%" PRIu32 " programs=%" PRIu32
            " available_programs=%" PRIu32 " stopped=%d"
            " commands=%" PRIu64 " cycles=%" PRIu64 " batches=%" PRIu64
            " weight_windows=%" PRIu64 " kv_windows=%" PRIu64
            " event_rearms=%" PRIu64 "\n",
            prompt_count, executed_program_count - prompt_count + 1u,
            executed_program_count, program_count, stopped,
            total_command_count, model.cycle, total_stats.batches,
            total_stats.weight_window_commands, total_stats.kv_window_commands,
            total_stats.event_rearm_commands) != 0) {
        goto cleanup;
    }
    exit_code = 0;

cleanup:
    free(state_init);
    free(prompt_tokens);
    free(program_paths);
    free(ddr);
    free(l1);
    return exit_code;
}
