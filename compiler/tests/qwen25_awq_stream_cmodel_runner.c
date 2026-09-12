/* Persistent binary-protocol runner for Qwen2.5 AWQ composition segments. */

#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L1_BYTES (1024u * 1024u)
#define REGION_BYTES (1024u * 1024u)
#define DDR_BYTES (5u * REGION_BYTES)
#define INDEX_HEADER_BYTES 16u
#define INDEX_RECORD_BYTES 48u
#define REQUEST_BYTES 16u
#define RESPONSE_BYTES 136u
#define REQUEST_MAGIC UINT32_C(0x31525751)  /* QWR1 */
#define RESPONSE_MAGIC UINT32_C(0x31535051) /* QPS1 */

typedef struct {
    uint8_t *data;
    size_t bytes;
} file_image_t;

static uint32_t load_u32(const uint8_t *source)
{
    return (uint32_t)source[0] | ((uint32_t)source[1] << 8u) |
           ((uint32_t)source[2] << 16u) | ((uint32_t)source[3] << 24u);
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

static void store_u32(uint8_t *destination, uint32_t value)
{
    uint32_t index;
    for (index = 0u; index < 4u; ++index) {
        destination[index] = (uint8_t)(value >> (index * 8u));
    }
}

static void store_u64(uint8_t *destination, uint64_t value)
{
    uint32_t index;
    for (index = 0u; index < 8u; ++index) {
        destination[index] = (uint8_t)(value >> (index * 8u));
    }
}

static int read_exact(FILE *stream, uint8_t *destination, size_t bytes)
{
    size_t offset = 0u;
    while (offset < bytes) {
        size_t count = fread(destination + offset, 1u, bytes - offset, stream);
        if (count == 0u) return -1;
        offset += count;
    }
    return 0;
}

static int write_exact(FILE *stream, const uint8_t *source, size_t bytes)
{
    return fwrite(source, 1u, bytes, stream) == bytes ? 0 : -1;
}

static int load_file(const char *path, file_image_t *image)
{
    FILE *stream;
    long size;
    if (path == NULL || image == NULL) return -1;
    stream = fopen(path, "rb");
    if (stream == NULL || fseek(stream, 0L, SEEK_END) != 0) {
        if (stream != NULL) fclose(stream);
        return -1;
    }
    size = ftell(stream);
    if (size <= 0L || fseek(stream, 0L, SEEK_SET) != 0) {
        fclose(stream);
        return -1;
    }
    image->data = (uint8_t *)malloc((size_t)size);
    image->bytes = (size_t)size;
    if (image->data == NULL) {
        fclose(stream);
        return -1;
    }
    if (read_exact(stream, image->data, image->bytes) != 0) {
        fclose(stream);
        free(image->data);
        image->data = NULL;
        image->bytes = 0u;
        return -1;
    }
    if (fclose(stream) != 0) {
        free(image->data);
        image->data = NULL;
        image->bytes = 0u;
        return -1;
    }
    return 0;
}

static int range_valid(uint64_t offset, uint32_t bytes, size_t limit)
{
    return offset <= limit && bytes <= limit - (size_t)offset;
}

static int run_segment(npu_model_t *model, npu_config_t *config, uint8_t *l1,
                       uint8_t *ddr, const uint8_t *commands,
                       uint32_t command_bytes, const uint8_t *weights,
                       uint32_t weight_bytes, const uint8_t *parameters,
                       uint32_t parameter_bytes, const uint8_t *activation,
                       uint32_t activation_bytes, uint8_t *output,
                       uint32_t activation_l1_base,
                       uint32_t output_l1_base, uint32_t output_column_start,
                       uint32_t output_elements, uint32_t output_element_bytes)
{
    uint64_t bases[6] = {0u, 0u, REGION_BYTES, 2u * REGION_BYTES,
                         3u * REGION_BYTES, 4u * REGION_BYTES};
    uint32_t command_count = command_bytes / 16u;
    uint32_t command_start;
    memset(l1, 0, L1_BYTES);
    memset(ddr, 0, DDR_BYTES);
    memcpy(l1 + activation_l1_base, activation, activation_bytes);
    memcpy(ddr + bases[1], activation, activation_bytes);
    memcpy(ddr + bases[2], weights, weight_bytes);
    memcpy(ddr + bases[3], parameters, parameter_bytes);
    if (npu_model_init(model, config, l1, L1_BYTES, ddr, DDR_BYTES) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(model, bases, 0u, DDR_BYTES - 8u) !=
            NPU_STATUS_SUCCESS) return 10;
    for (command_start = 0u; command_start < command_count;) {
        uint32_t batch = command_count - command_start;
        uint32_t index;
        if (batch > config->task_entries) batch = config->task_entries;
        if (batch > NPU_MAX_TASKS) batch = NPU_MAX_TASKS;
        for (index = 0u; index < batch; ++index) {
            uint32_t command_index = command_start + index;
            const uint8_t *command = commands + (size_t)command_index * 16u;
            npu_status_t submit_status = npu_model_submit_wire(
                model, load_u64(command), load_u64(command + 8u));
            if (submit_status != NPU_STATUS_SUCCESS) {
                return 20 + (int)submit_status;
            }
        }
        if (npu_model_run(model, UINT64_C(1000000000)) != NPU_STATUS_SUCCESS)
            return 30;
        for (index = 0u; index < batch; ++index) {
            uint32_t command_index = command_start + index;
            const uint8_t *command = commands + (size_t)command_index * 16u;
            uint16_t command_id = (uint16_t)(
                (load_u64(command + 8u) >> 48u) & UINT64_C(0x3ff));
            npu_task_result_t result = {0};
            if (npu_model_query(model, command_id, 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) return 40 + result.status;
        }
        command_start += batch;
    }
    for (command_start = 0u; command_start < output_elements; ++command_start) {
        uint32_t column = output_column_start + command_start;
        uint32_t tile = column / 16u;
        uint32_t lane = column % 16u;
        uint32_t byte;
        for (byte = 0u; byte < output_element_bytes; ++byte) {
            output[command_start * output_element_bytes + byte] =
                l1[output_l1_base + tile * 64u +
                   lane * output_element_bytes + byte];
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    file_image_t command_image = {0}, weight_image = {0};
    file_image_t parameter_image = {0}, index_image = {0};
    uint8_t *l1 = NULL, *ddr = NULL, *activation = NULL, *output = NULL;
    npu_config_t config;
    npu_model_t model;
    uint32_t segment_count;
    uint32_t activation_l1_base;
    unsigned long ddr_read_latency;
    char *latency_end = NULL;
    int exit_code = 1;

    if (argc != 6 || load_file(argv[1], &command_image) != 0 ||
        load_file(argv[2], &weight_image) != 0 ||
        load_file(argv[3], &parameter_image) != 0 ||
        load_file(argv[4], &index_image) != 0 ||
        index_image.bytes < INDEX_HEADER_BYTES ||
        memcmp(index_image.data, "QWIX1\0\0\0", 8u) != 0) {
        fprintf(stderr, "cannot load Qwen2.5 CModel stream artifacts\n");
        goto cleanup;
    }
    ddr_read_latency = strtoul(argv[5], &latency_end, 10);
    if (latency_end == argv[5] || *latency_end != '\0' ||
        ddr_read_latency == 0u || ddr_read_latency > UINT16_MAX) {
        fprintf(stderr, "invalid CModel DDR read latency\n");
        goto cleanup;
    }
    segment_count = load_u32(index_image.data + 8u);
    activation_l1_base = load_u32(index_image.data + 12u);
    if (index_image.bytes != INDEX_HEADER_BYTES +
            (size_t)segment_count * INDEX_RECORD_BYTES ||
        activation_l1_base > L1_BYTES) {
        fprintf(stderr, "invalid Qwen2.5 CModel stream index\n");
        goto cleanup;
    }
    l1 = (uint8_t *)malloc(L1_BYTES);
    ddr = (uint8_t *)malloc(DDR_BYTES);
    activation = (uint8_t *)malloc(REGION_BYTES);
    output = (uint8_t *)malloc(REGION_BYTES);
    if (l1 == NULL || ddr == NULL || activation == NULL || output == NULL) {
        fprintf(stderr, "cannot allocate Qwen2.5 CModel stream buffers\n");
        goto cleanup;
    }
    npu_config_reference(&config);
    config.l1_bytes = L1_BYTES;
    config.ddr_read_latency = (uint16_t)ddr_read_latency;
    for (;;) {
        uint8_t request[REQUEST_BYTES];
        uint8_t response[RESPONSE_BYTES] = {0};
        uint32_t segment_index, activation_bytes, requested_output_bytes;
        const uint8_t *record;
        uint64_t command_offset, weight_offset, parameter_offset;
        uint32_t command_bytes, weight_bytes, parameter_bytes;
        uint32_t column_start, column_stop, output_bytes;
        uint32_t output_elements, output_element_bytes;
        uint32_t output_l1_base;
        int status;
        size_t first = fread(request, 1u, REQUEST_BYTES, stdin);
        if (first == 0u && feof(stdin)) {
            exit_code = 0;
            break;
        }
        if (first != REQUEST_BYTES || load_u32(request) != REQUEST_MAGIC) {
            fprintf(stderr, "invalid Qwen2.5 CModel stream request\n");
            break;
        }
        segment_index = load_u32(request + 4u);
        activation_bytes = load_u32(request + 8u);
        requested_output_bytes = load_u32(request + 12u);
        if (segment_index >= segment_count || activation_bytes == 0u ||
            activation_bytes > REGION_BYTES ||
            activation_bytes > L1_BYTES - activation_l1_base ||
            requested_output_bytes > REGION_BYTES ||
            read_exact(stdin, activation, activation_bytes) != 0) {
            fprintf(stderr, "invalid Qwen2.5 CModel segment request fields\n");
            break;
        }
        record = index_image.data + INDEX_HEADER_BYTES +
                 (size_t)segment_index * INDEX_RECORD_BYTES;
        command_offset = load_u64(record);
        command_bytes = load_u32(record + 8u);
        weight_offset = load_u64(record + 12u);
        weight_bytes = load_u32(record + 20u);
        parameter_offset = load_u64(record + 24u);
        parameter_bytes = load_u32(record + 32u);
        column_start = load_u32(record + 36u);
        column_stop = load_u32(record + 40u);
        output_l1_base = load_u32(record + 44u);
        output_elements = column_stop >= column_start
            ? column_stop - column_start : UINT32_MAX;
        output_element_bytes = output_elements != 0u &&
            requested_output_bytes % output_elements == 0u
            ? requested_output_bytes / output_elements : 0u;
        output_bytes = requested_output_bytes;
        status = (
            command_bytes == 0u || command_bytes % 16u != 0u ||
            column_stop > REGION_BYTES ||
            output_l1_base > L1_BYTES ||
            column_stop / 16u > (L1_BYTES - output_l1_base) / 64u ||
            (output_element_bytes != 1u && output_element_bytes != 2u) ||
            weight_bytes > REGION_BYTES || parameter_bytes > REGION_BYTES ||
            !range_valid(command_offset, command_bytes, command_image.bytes) ||
            !range_valid(weight_offset, weight_bytes, weight_image.bytes) ||
            !range_valid(parameter_offset, parameter_bytes, parameter_image.bytes)
        ) ? 2 : run_segment(
            &model, &config, l1, ddr, command_image.data + command_offset,
            command_bytes, weight_image.data + weight_offset, weight_bytes,
            parameter_image.data + parameter_offset, parameter_bytes,
            activation, activation_bytes, output, activation_l1_base,
            output_l1_base,
            column_start, output_elements, output_element_bytes);
        store_u32(response, RESPONSE_MAGIC);
        store_u32(response + 4u, (uint32_t)status);
        store_u32(response + 8u, output_bytes);
        store_u32(response + 12u, command_bytes / 16u);
        if (status == 0) {
            store_u64(response + 16u, model.cycle);
            store_u64(response + 24u, model.perf.core_active_cycles);
            store_u64(response + 32u, model.perf.dma_active_cycles);
            store_u64(response + 40u, model.perf.matrix_mac_active_cycles);
            store_u64(response + 48u, model.perf.dma_stream_read_bytes);
            store_u64(response + 56u, model.perf.dma_stream_read_transactions);
            store_u64(response + 64u, model.perf.dma_stream_read_estimated_cycles);
            store_u64(response + 72u, model.perf.dma_scalar_read_bytes);
            store_u64(response + 80u, model.perf.dma_scalar_read_estimated_cycles);
            store_u64(response + 88u, model.perf.dma_scalar_write_bytes);
            store_u64(response + 96u, model.perf.dma_scalar_write_estimated_cycles);
            store_u64(response + 104u, model.perf.dma_l1_source_estimated_cycles);
            store_u64(response + 112u, model.perf.dma_l1_destination_estimated_cycles);
            store_u64(response + 120u, model.perf.dma_element_estimated_cycles);
            store_u64(response + 128u, model.perf.dma_fixed_estimated_cycles);
        }
        if (write_exact(stdout, response, sizeof(response)) != 0 ||
            (status == 0 && write_exact(stdout, output, output_bytes) != 0) ||
            fflush(stdout) != 0) {
            fprintf(stderr, "cannot write Qwen2.5 CModel stream response\n");
            break;
        }
    }

cleanup:
    free(command_image.data);
    free(weight_image.data);
    free(parameter_image.data);
    free(index_image.data);
    free(l1);
    free(ddr);
    free(activation);
    free(output);
    return exit_code;
}
