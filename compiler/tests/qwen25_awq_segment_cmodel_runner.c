/* Execute one compiler-generated Qwen2.5 AWQ W4A8 Linear segment in CModel.
 *
 * The Python test supplies exact byte ranges from composition.json.  Runtime
 * activations and all static weights/parameters are mapped to distinct GADDR
 * roots, then the original cmd128 stream is submitted without rewriting.
 */

#include "npu_cmodel.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L1_BYTES (1024u * 1024u)
#define REGION_BYTES (1024u * 1024u)
#define DDR_BYTES (5u * REGION_BYTES)
#define CMD_BYTES 16u
#define DEFAULT_OUTPUT_L1_BASE 0x50000u

static int parse_u64(const char *text, uint64_t *value)
{
    char *end = NULL;
    unsigned long long parsed;
    if (text == NULL || value == NULL || *text == '\0') return -1;
    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') return -1;
    *value = (uint64_t)parsed;
    return 0;
}

static int read_range(const char *path, uint64_t offset, uint8_t *destination,
                      size_t bytes)
{
    FILE *stream;
    int status = -1;
    if (path == NULL || destination == NULL || bytes == 0u ||
        offset > (uint64_t)LONG_MAX) return -1;
    stream = fopen(path, "rb");
    if (stream == NULL) return -1;
    if (fseek(stream, (long)offset, SEEK_SET) == 0 &&
        fread(destination, 1u, bytes, stream) == bytes) {
        status = 0;
    }
    if (fclose(stream) != 0) status = -1;
    return status;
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
    uint64_t command_offset, command_bytes, weight_offset, weight_bytes;
    uint64_t parameter_offset, parameter_bytes, activation_bytes, output_bytes;
    uint64_t output_l1_base = DEFAULT_OUTPUT_L1_BASE;
    uint64_t output_element_bytes = 1u;
    uint64_t activation_l1_base = UINT64_MAX;
    uint8_t *commands = NULL;
    uint8_t *expected = NULL;
    uint8_t *l1 = NULL;
    uint8_t *ddr = NULL;
    uint64_t bases[6] = {0u, 0u, REGION_BYTES, 2u * REGION_BYTES,
                         3u * REGION_BYTES, 4u * REGION_BYTES};
    npu_config_t config;
    npu_model_t model;
    uint32_t command_count, command_start, index;
    int exit_code = 1;

    if ((argc != 14 && argc != 16 && argc != 17) ||
        parse_u64(argv[2], &command_offset) != 0 ||
        parse_u64(argv[3], &command_bytes) != 0 ||
        parse_u64(argv[5], &weight_offset) != 0 ||
        parse_u64(argv[6], &weight_bytes) != 0 ||
        parse_u64(argv[8], &parameter_offset) != 0 ||
        parse_u64(argv[9], &parameter_bytes) != 0 ||
        parse_u64(argv[11], &activation_bytes) != 0 ||
        parse_u64(argv[13], &output_bytes) != 0 ||
        (argc >= 16 &&
         (parse_u64(argv[14], &output_l1_base) != 0 ||
          parse_u64(argv[15], &output_element_bytes) != 0)) ||
        (argc == 17 && parse_u64(argv[16], &activation_l1_base) != 0) ||
        command_bytes == 0u || command_bytes % CMD_BYTES != 0u ||
        command_bytes > SIZE_MAX || weight_bytes > REGION_BYTES ||
        parameter_bytes > REGION_BYTES || activation_bytes > REGION_BYTES ||
        output_bytes > REGION_BYTES ||
        output_l1_base >= L1_BYTES ||
        (activation_l1_base != UINT64_MAX &&
         (activation_l1_base >= L1_BYTES ||
          activation_bytes > L1_BYTES - activation_l1_base)) ||
        (output_element_bytes != 1u && output_element_bytes != 2u) ||
        output_bytes >
            ((L1_BYTES - output_l1_base) / 64u) *
                (16u * output_element_bytes)) {
        fprintf(stderr, "invalid qwen25 AWQ CModel runner arguments\n");
        return 2;
    }
    commands = (uint8_t *)malloc((size_t)command_bytes);
    expected = (uint8_t *)malloc((size_t)output_bytes);
    l1 = (uint8_t *)calloc(1u, L1_BYTES);
    ddr = (uint8_t *)calloc(1u, DDR_BYTES);
    if (commands == NULL || expected == NULL || l1 == NULL || ddr == NULL ||
        read_range(argv[1], command_offset, commands, (size_t)command_bytes) != 0 ||
        read_range(argv[4], weight_offset, ddr + bases[2], (size_t)weight_bytes) != 0 ||
        read_range(argv[7], parameter_offset, ddr + bases[3],
                   (size_t)parameter_bytes) != 0 ||
        read_range(argv[10], 0u, ddr + bases[1], (size_t)activation_bytes) != 0 ||
        read_range(argv[12], 0u, expected, (size_t)output_bytes) != 0) {
        fprintf(stderr, "cannot allocate or load qwen25 AWQ segment images\n");
        goto cleanup;
    }
    if (activation_l1_base != UINT64_MAX) {
        memcpy(l1 + activation_l1_base, ddr + bases[1],
               (size_t)activation_bytes);
    }

    npu_config_reference(&config);
    config.l1_bytes = L1_BYTES;
    if (npu_model_init(&model, &config, l1, L1_BYTES, ddr, DDR_BYTES) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0u, DDR_BYTES - 8u) != NPU_STATUS_SUCCESS) {
        fprintf(stderr, "cannot initialize qwen25 AWQ CModel\n");
        goto cleanup;
    }
    command_count = (uint32_t)(command_bytes / CMD_BYTES);
    for (command_start = 0u; command_start < command_count;) {
        uint32_t batch = command_count - command_start;
        if (batch > config.task_entries) batch = config.task_entries;
        if (batch > NPU_MAX_TASKS) batch = NPU_MAX_TASKS;
        for (index = 0u; index < batch; ++index) {
            uint32_t command_index = command_start + index;
            const uint8_t *command =
                commands + (size_t)command_index * CMD_BYTES;
            npu_status_t status = npu_model_submit_wire(
                &model, load_u64(command), load_u64(command + 8u));
            if (status != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "submit failed command=%u status=%u\n",
                        command_index, (unsigned)status);
                goto cleanup;
            }
        }
        if (npu_model_run(&model, UINT64_C(1000000000)) !=
            NPU_STATUS_SUCCESS) {
            fprintf(stderr, "segment run timed out cycles=%" PRIu64 "\n",
                    model.cycle);
            goto cleanup;
        }
        for (index = 0u; index < batch; ++index) {
            uint32_t command_index = command_start + index;
            const uint8_t *command =
                commands + (size_t)command_index * CMD_BYTES;
            uint16_t command_id = (uint16_t)(
                (load_u64(command + 8u) >> 48u) & UINT64_C(0x3ff));
            npu_task_result_t result = {0};
            npu_status_t status =
                npu_model_query(&model, command_id, 1, &result);
            if (status != NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "task failed command=%u id=%u query=%u status=%u "
                        "fault=0x%" PRIx64 " error=0x%" PRIx32 "\n",
                        command_index, (unsigned)command_id, (unsigned)status,
                        (unsigned)result.status, result.fault_addr,
                        result.error_info);
                goto cleanup;
            }
        }
        command_start += batch;
    }
    for (index = 0u; index < (uint32_t)output_bytes; ++index) {
        uint64_t tile_payload_bytes = 16u * output_element_bytes;
        uint8_t actual = l1[output_l1_base +
                            (index / tile_payload_bytes) * 64u +
                            index % tile_payload_bytes];
        if (actual != expected[index]) {
            fprintf(stderr,
                    "output mismatch byte=%u actual=%d expected=%d\n",
                    index, (int)(int8_t)actual, (int)(int8_t)expected[index]);
            goto cleanup;
        }
    }
    printf("QWEN25_AWQ_SEGMENT_CMODEL_PASS commands=%u outputs=%" PRIu64
           " cycles=%" PRIu64 " core_active=%" PRIu64
           " dma_active=%" PRIu64 " matrix_mac_active=%" PRIu64 "\n",
           command_count, output_bytes, model.cycle,
           model.perf.core_active_cycles, model.perf.dma_active_cycles,
           model.perf.matrix_mac_active_cycles);
    exit_code = 0;

cleanup:
    free(commands);
    free(expected);
    free(l1);
    free(ddr);
    return exit_code;
}
