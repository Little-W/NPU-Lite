/*
 * End-to-end CModel gate for one fixed-position LFM2 static decode image.
 *
 * Usage:
 *   lfm2_static_decode_cmodel_runner <cmd128> <embedding.bin> <weights.bin>
 *       <kv.bin> <input-token> <next-token-l1-address> <vocabulary-size>
 *
 * The three external images are mapped into distinct relocatable GADDR
 * regions exactly as a deployed static program expects:
 *
 *   selector input  (1): native Q6_K embedding records
 *   selector weight (2): packed model constants, with SET_WEIGHT_WINDOW
 *   selector kv     (5): persistent KV storage, with SET_KV_WINDOW
 *
 * This is deliberately not an assembler-only check.  It submits and retires
 * every command, validates every task result, verifies all command IDs are
 * acknowledged before reuse, and checks that Argmax overwrote the sentinel at
 * the advertised host-L1 scalar result address with a vocabulary-valid token.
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
#define TOKEN_SENTINEL UINT32_C(0xffffffff)
#define MAX_BATCH_IDS NPU_MAX_TASKS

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

static int write_file_exact(const char *path, const uint8_t *source, size_t bytes)
{
    FILE *stream;
    size_t written;
    int close_status;

    if (path == NULL || source == NULL || bytes == 0u) return -1;
    stream = fopen(path, "wb");
    if (stream == NULL) return -1;
    written = fwrite(source, 1u, bytes, stream);
    close_status = fclose(stream);
    return written == bytes && close_status == 0 ? 0 : -1;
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

/* Inline cmd128 carries only an Event ID.  Its generation is resolved when
 * the command enters the scheduler, so an EVENT_REARM must be submitted,
 * executed and ACKed before any following command can be admitted.  This
 * mirrors the static Program Sequencer's documented barrier behavior. */
static int is_submission_barrier(const npu_cmd_t *command)
{
    return is_window_switch(command) ||
           (command->engine == NPU_ENGINE_CONTROL &&
            command->opcode == NPU_CTRL_EVENT_REARM);
}

static void report_task_failure(uint32_t command_offset,
                                const npu_task_result_t *result)
{
    fprintf(stderr,
            "LFM static decode task failed: command=%" PRIu32
            " id=%u status=%u fault=0x%" PRIx64
            " error=0x%" PRIx32 "\n",
            command_offset, (unsigned)result->command_id,
            (unsigned)result->status, result->fault_addr, result->error_info);
}

/*
 * Inline commands resolve relocatable addresses and Event generations at
 * submit time.  Window controls and EVENT_REARM therefore need a hard
 * submit/run/query boundary: a command after SET_WEIGHT_WINDOW would retain
 * the old DDR root, while a command after EVENT_REARM would retain the old
 * Event generation.  Command IDs are acknowledged at every batch boundary
 * before their compiler-managed modulo-1024 reuse.
 */
static int run_commands(npu_model_t *model, const npu_config_t *config,
                        const uint8_t *commands, uint32_t command_count,
                        run_stats_t *stats)
{
    uint32_t command_offset = 0u;

    if (model == NULL || config == NULL || commands == NULL || stats == NULL) {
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
            fprintf(stderr, "cannot decode command=%" PRIu32 "\n", command_offset);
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
                    fprintf(stderr, "cannot decode command=%" PRIu32 "\n",
                            command_offset + index);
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
                    fprintf(stderr,
                            "command ID %u reused before acknowledgement at "
                            "command=%" PRIu32 "\n",
                            (unsigned)decoded.command_id, command_offset + index);
                    return -1;
                }
            }
            status = npu_model_submit_wire(
                model, load_u64(command), load_u64(command + 8u));
            if (status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "submit failed: command=%" PRIu32 " id=%u status=%u\n",
                        command_offset + index, (unsigned)decoded.command_id,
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
            fprintf(stderr, "run timed out after command=%" PRIu32 "\n",
                    command_offset);
            return -1;
        }
        for (index = 0u; index < batch; ++index) {
            npu_task_result_t result = {0};
            npu_status_t status = npu_model_query(model, batch_ids[index], 1,
                                                  &result);

            if (status != NPU_STATUS_SUCCESS || result.status != NPU_STATUS_SUCCESS) {
                report_task_failure(command_offset + index, &result);
                return -1;
            }
        }
        if (!npu_model_idle(model)) {
            fprintf(stderr, "model is not idle after batch at command=%" PRIu32 "\n",
                    command_offset);
            return -1;
        }
        stats->batches++;
        command_offset += batch;
        if (command_offset == command_count ||
            command_offset / 4096u !=
                (command_offset - batch) / 4096u) {
            fprintf(stderr,
                    "LFM static decode CModel progress: commands=%" PRIu32
                    "/%" PRIu32 " cycles=%" PRIu64 "\n",
                    command_offset, command_count, model->cycle);
            fflush(stderr);
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *command_path;
    const char *embedding_path;
    const char *weight_path;
    const char *kv_path;
    const char *dump_path = NULL;
    size_t command_bytes = 0u;
    size_t embedding_bytes = 0u;
    size_t weight_bytes = 0u;
    size_t kv_bytes = 0u;
    uint32_t input_token;
    uint32_t output_token_l1;
    uint32_t vocabulary_size;
    uint32_t dump_l1_addr = 0u;
    uint32_t dump_bytes = 0u;
    uint64_t weight_root;
    uint64_t after_weights;
    uint64_t kv_root;
    uint64_t ddr_bytes64;
    uint8_t *commands = NULL;
    uint8_t *ddr = NULL;
    uint8_t *l1 = NULL;
    uint64_t bases[6] = {0u};
    npu_config_t config;
    npu_model_t model;
    run_stats_t stats;
    uint32_t actual_token;
    int exit_code = 1;

    if (argc != 8 && argc != 11) {
        fprintf(stderr,
                "usage: %s <cmd128> <embedding.bin> <weights.bin> <kv.bin> "
                "<input-token> <next-token-l1-address> <vocabulary-size> "
                "[<dump-path> <dump-l1-address> <dump-bytes>]\n",
                argv[0]);
        return 2;
    }
    command_path = argv[1];
    embedding_path = argv[2];
    weight_path = argv[3];
    kv_path = argv[4];
    if (parse_u32(argv[5], &input_token) != 0 ||
        parse_u32(argv[6], &output_token_l1) != 0 ||
        parse_u32(argv[7], &vocabulary_size) != 0 || vocabulary_size == 0u ||
        input_token >= vocabulary_size || output_token_l1 % 4u != 0u ||
        output_token_l1 > TEST_L1_BYTES - sizeof(uint32_t)) {
        fprintf(stderr, "invalid scalar handoff argument\n");
        return 2;
    }
    if (argc == 11) {
        dump_path = argv[8];
        if (parse_u32(argv[9], &dump_l1_addr) != 0 ||
            parse_u32(argv[10], &dump_bytes) != 0 || dump_bytes == 0u ||
            dump_l1_addr > TEST_L1_BYTES - dump_bytes) {
            fprintf(stderr, "invalid L1 dump range\n");
            return 2;
        }
    }
    if (file_size(command_path, &command_bytes) != 0 ||
        file_size(embedding_path, &embedding_bytes) != 0 ||
        file_size(weight_path, &weight_bytes) != 0 ||
        file_size(kv_path, &kv_bytes) != 0 || command_bytes == 0u ||
        command_bytes % COMMAND_BYTES != 0u || embedding_bytes % 8u != 0u ||
        weight_bytes % 8u != 0u || kv_bytes % 8u != 0u) {
        fprintf(stderr, "invalid command, embedding, weight, or KV image size\n");
        return 3;
    }
    if (command_bytes / COMMAND_BYTES > UINT32_MAX ||
        checked_align_up((uint64_t)embedding_bytes, ADDRESS_WINDOW_BYTES,
                         &weight_root) != 0 ||
        checked_add(weight_root, (uint64_t)weight_bytes, &after_weights) != 0 ||
        checked_align_up(after_weights, ADDRESS_WINDOW_BYTES, &kv_root) != 0 ||
        checked_add(kv_root, (uint64_t)kv_bytes, &ddr_bytes64) != 0 ||
        checked_add(ddr_bytes64, 8u, &ddr_bytes64) != 0 ||
        ddr_bytes64 > SIZE_MAX) {
        fprintf(stderr, "DDR image layout overflows host address space\n");
        return 3;
    }

    commands = (uint8_t *)malloc(command_bytes);
    ddr = (uint8_t *)calloc(1u, (size_t)ddr_bytes64);
    l1 = (uint8_t *)calloc(1u, TEST_L1_BYTES);
    if (commands == NULL || ddr == NULL || l1 == NULL ||
        read_file_exact(command_path, commands, command_bytes) != 0 ||
        read_file_exact(embedding_path, ddr, embedding_bytes) != 0 ||
        read_file_exact(weight_path, ddr + (size_t)weight_root, weight_bytes) != 0 ||
        read_file_exact(kv_path, ddr + (size_t)kv_root, kv_bytes) != 0) {
        fprintf(stderr, "cannot allocate or load static decode images\n");
        goto cleanup;
    }
    memcpy(l1, &input_token, sizeof(input_token));
    memcpy(l1 + output_token_l1, &(uint32_t){TOKEN_SENTINEL},
           sizeof(uint32_t));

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
    if (run_commands(&model, &config, commands,
                     (uint32_t)(command_bytes / COMMAND_BYTES), &stats) != 0) {
        goto cleanup;
    }
    memcpy(&actual_token, l1 + output_token_l1, sizeof(actual_token));
    if (actual_token == TOKEN_SENTINEL || actual_token >= vocabulary_size ||
        model.perf.cmd_accepted != command_bytes / COMMAND_BYTES ||
        model.perf.task_success != command_bytes / COMMAND_BYTES ||
        model.perf.task_failed != 0u) {
        fprintf(stderr,
                "invalid completed decode: token=%" PRIu32
                " accepted=%" PRIu64 " success=%" PRIu64
                " failed=%" PRIu64 "\n",
                actual_token, model.perf.cmd_accepted, model.perf.task_success,
                model.perf.task_failed);
        goto cleanup;
    }
    if (dump_path != NULL &&
        write_file_exact(dump_path, l1 + dump_l1_addr, dump_bytes) != 0) {
        fprintf(stderr, "cannot write requested L1 dump\n");
        goto cleanup;
    }
    printf("LFM2 static decode CModel PASS: token=%" PRIu32
           " commands=%zu cycles=%" PRIu64 " batches=%" PRIu64
           " weight_windows=%" PRIu64 " kv_windows=%" PRIu64
           " isolated_windows=%" PRIu64 "\n",
           actual_token, command_bytes / COMMAND_BYTES, model.cycle,
           stats.batches, stats.weight_window_commands, stats.kv_window_commands,
           stats.isolated_window_batches);
    printf("LFM2 static decode CModel barriers: event_rearms=%" PRIu64
           " isolated_rearms=%" PRIu64 "\n",
           stats.event_rearm_commands, stats.isolated_rearm_batches);
    printf("LFM2 static decode CModel perf: core_active=%" PRIu64
           " dma_read_bytes=%" PRIu64 " dma_write_bytes=%" PRIu64
           " dma_stream_read_bytes=%" PRIu64
           " dma_stream_read_transactions=%" PRIu64
           " dma_stream_read_estimated_cycles=%" PRIu64
           " dma_scalar_read_bytes=%" PRIu64
           " dma_scalar_read_estimated_cycles=%" PRIu64
           " dma_scalar_write_bytes=%" PRIu64
           " dma_scalar_write_estimated_cycles=%" PRIu64
           " dma_l1_source_estimated_cycles=%" PRIu64
           " dma_l1_destination_estimated_cycles=%" PRIu64
           " dma_element_estimated_cycles=%" PRIu64
           " dma_fixed_estimated_cycles=%" PRIu64
           " dma_active=%" PRIu64 " dma_compute_overlap=%" PRIu64
           " dma_stall=%" PRIu64 " l1_bank_stall=%" PRIu64
           " matrix_mac=%" PRIu64 " matrix_accum=%" PRIu64
           " matrix_complex_overlap=%" PRIu64
           " matrix_hazard_stall=%" PRIu64
           " matrix_operand_stall=%" PRIu64 " complex=%" PRIu64
           " vector=%" PRIu64 " complex_l1_stall=%" PRIu64 "\n",
           model.perf.core_active_cycles, model.perf.dma_read_bytes,
           model.perf.dma_write_bytes,
           model.perf.dma_stream_read_bytes,
           model.perf.dma_stream_read_transactions,
           model.perf.dma_stream_read_estimated_cycles,
           model.perf.dma_scalar_read_bytes,
           model.perf.dma_scalar_read_estimated_cycles,
           model.perf.dma_scalar_write_bytes,
           model.perf.dma_scalar_write_estimated_cycles,
           model.perf.dma_l1_source_estimated_cycles,
           model.perf.dma_l1_destination_estimated_cycles,
           model.perf.dma_element_estimated_cycles,
           model.perf.dma_fixed_estimated_cycles,
           model.perf.dma_active_cycles,
           model.perf.dma_compute_overlap_cycles, model.perf.dma_stall_cycles,
           model.perf.l1_bank_stall_cycles, model.perf.matrix_mac_active_cycles,
           model.perf.matrix_accum_active_cycles,
           model.perf.matrix_complex_overlap_cycles,
           model.perf.matrix_hazard_stall_cycles,
           model.perf.matrix_operand_stall_cycles, model.perf.cme_fp_active_cycles,
           model.perf.ive_active_cycles, model.perf.cme_l1_stall_cycles);
    exit_code = 0;

cleanup:
    free(commands);
    free(ddr);
    free(l1);
    return exit_code;
}
