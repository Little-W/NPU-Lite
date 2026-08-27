#include "npu_cmodel.h"

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DDR_BYTES (2u * 1024u * 1024u)
#define DEFAULT_L1_BYTES (256u * 1024u)
#define MAX_L1_BYTES (1u * 1024u * 1024u)
#define MAX_INPUTS 8u
#define MAX_OUTPUTS 8u
#define MAX_COMMANDS 1024u
#define MAX_BATCHES 128u
#define RUN_CYCLES UINT64_C(10000000)

typedef struct {
    uint64_t address;
    const char *path;
} input_spec_t;

typedef struct {
    uint64_t address;
    size_t bytes;
} output_spec_t;

typedef struct {
    uint64_t low;
    uint64_t high;
} command_t;

static void usage(const char *program)
{
    (void)fprintf(
        stderr,
        "usage: %s --l1-bytes BYTES --commands FILE --batches FILE "
        "--weights FILE "
        "--weight-address ADDR --input-base ADDR --weight-base ADDR "
        "--work-base ADDR --output-base ADDR --kv-base ADDR "
        "--address-base ADDR --address-limit ADDR "
        "[--input ADDR:FILE]... "
        "[--output ADDR:BYTES]... --expected FILE --l1-trace FILE\n",
        program);
}

static int parse_u64(const char *text, uint64_t *value)
{
    char *end = (char *)0;
    unsigned long long parsed;

    if (text == (const char *)0 || value == (uint64_t *)0) {
        return -1;
    }
    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return -1;
    }
    *value = (uint64_t)parsed;
    return 0;
}

static int parse_input(char *text, input_spec_t *spec)
{
    char *separator;

    separator = strchr(text, ':');
    if (separator == (char *)0) {
        return -1;
    }
    *separator = '\0';
    if (parse_u64(text, &spec->address) != 0 ||
        separator[1] == '\0') {
        return -1;
    }
    spec->path = separator + 1;
    return 0;
}

static int parse_output(char *text, output_spec_t *spec)
{
    char *separator;
    uint64_t bytes;

    separator = strchr(text, ':');
    if (separator == (char *)0) {
        return -1;
    }
    *separator = '\0';
    if (parse_u64(text, &spec->address) != 0 ||
        parse_u64(separator + 1, &bytes) != 0 ||
        bytes == 0u || bytes > SIZE_MAX) {
        return -1;
    }
    spec->bytes = (size_t)bytes;
    return 0;
}

static int read_file(const char *path, uint8_t **content, size_t *bytes)
{
    FILE *stream;
    long length;
    uint8_t *buffer;

    stream = fopen(path, "rb");
    if (stream == (FILE *)0) {
        return -1;
    }
    if (fseek(stream, 0, SEEK_END) != 0) {
        (void)fclose(stream);
        return -1;
    }
    length = ftell(stream);
    if (length < 0 || fseek(stream, 0, SEEK_SET) != 0) {
        (void)fclose(stream);
        return -1;
    }
    buffer = (uint8_t *)malloc(length == 0 ? 1u : (size_t)length);
    if (buffer == (uint8_t *)0) {
        (void)fclose(stream);
        return -1;
    }
    if (length != 0 &&
        fread(buffer, 1u, (size_t)length, stream) != (size_t)length) {
        free(buffer);
        (void)fclose(stream);
        return -1;
    }
    if (fclose(stream) != 0) {
        free(buffer);
        return -1;
    }
    *content = buffer;
    *bytes = (size_t)length;
    return 0;
}

static int load_region(uint8_t *ddr,
                       uint64_t address,
                       const char *path,
                       size_t *loaded_bytes)
{
    uint8_t *content;
    size_t bytes;

    if (read_file(path, &content, &bytes) != 0 ||
        address > DDR_BYTES || bytes > DDR_BYTES - (size_t)address) {
        return -1;
    }
    (void)memcpy(&ddr[(size_t)address], content, bytes);
    free(content);
    if (loaded_bytes != (size_t *)0) {
        *loaded_bytes = bytes;
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *command_path = (const char *)0;
    const char *batch_path = (const char *)0;
    const char *weight_path = (const char *)0;
    const char *expected_path = (const char *)0;
    const char *l1_trace_path = (const char *)0;
    uint64_t weight_address = 0u;
    uint64_t gaddr_bases[6] = {0u};
    uint64_t address_base = 0u;
    uint64_t address_limit = 0u;
    uint64_t l1_bytes_u64 = DEFAULT_L1_BYTES;
    size_t l1_bytes;
    input_spec_t inputs[MAX_INPUTS];
    output_spec_t outputs[MAX_OUTPUTS];
    size_t input_count = 0u;
    size_t output_count = 0u;
    uint8_t *command_bytes = (uint8_t *)0;
    uint8_t *batch_bytes = (uint8_t *)0;
    size_t command_byte_count = 0u;
    size_t batch_count = 0u;
    size_t command_count;
    uint8_t *l1;
    uint8_t *ddr;
    npu_model_t *model;
    npu_config_t config;
    size_t command_offset = 0u;
    size_t batch;
    FILE *expected_stream;
    FILE *l1_trace_stream = (FILE *)0;
    int result = 1;

    for (int index = 1; index < argc; index++) {
        if (strcmp(argv[index], "--l1-bytes") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &l1_bytes_u64) != 0 ||
                l1_bytes_u64 < 8u ||
                l1_bytes_u64 > MAX_L1_BYTES ||
                (l1_bytes_u64 & UINT64_C(7)) != 0u) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--commands") == 0 &&
            index + 1 < argc) {
            command_path = argv[++index];
        } else if (
            strcmp(argv[index], "--batches") == 0 && index + 1 < argc) {
            batch_path = argv[++index];
        } else if (
            strcmp(argv[index], "--weights") == 0 && index + 1 < argc) {
            weight_path = argv[++index];
        } else if (
            strcmp(argv[index], "--weight-address") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &weight_address) != 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--input-base") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &gaddr_bases[1]) != 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--weight-base") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &gaddr_bases[2]) != 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--work-base") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &gaddr_bases[3]) != 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--output-base") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &gaddr_bases[4]) != 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--kv-base") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &gaddr_bases[5]) != 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--address-base") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &address_base) != 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--address-limit") == 0 &&
            index + 1 < argc) {
            if (parse_u64(argv[++index], &address_limit) != 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (
            strcmp(argv[index], "--input") == 0 && index + 1 < argc &&
            input_count < MAX_INPUTS) {
            if (parse_input(argv[++index], &inputs[input_count]) != 0) {
                usage(argv[0]);
                return 2;
            }
            input_count++;
        } else if (
            strcmp(argv[index], "--output") == 0 && index + 1 < argc &&
            output_count < MAX_OUTPUTS) {
            if (parse_output(argv[++index], &outputs[output_count]) != 0) {
                usage(argv[0]);
                return 2;
            }
            output_count++;
        } else if (
            strcmp(argv[index], "--expected") == 0 && index + 1 < argc) {
            expected_path = argv[++index];
        } else if (
            strcmp(argv[index], "--l1-trace") == 0 && index + 1 < argc) {
            l1_trace_path = argv[++index];
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (command_path == (const char *)0 ||
        batch_path == (const char *)0 ||
        weight_path == (const char *)0 ||
        expected_path == (const char *)0 ||
        l1_trace_path == (const char *)0 ||
        output_count == 0u) {
        usage(argv[0]);
        return 2;
    }
    l1_bytes = (size_t)l1_bytes_u64;

    if (read_file(
            command_path, &command_bytes, &command_byte_count) != 0 ||
        read_file(batch_path, &batch_bytes, &batch_count) != 0 ||
        command_byte_count == 0u ||
        command_byte_count % sizeof(command_t) != 0u ||
        batch_count == 0u || batch_count > MAX_BATCHES) {
        (void)fprintf(stderr, "invalid command or batch file\n");
        goto cleanup_files;
    }
    command_count = command_byte_count / sizeof(command_t);
    if (command_count > MAX_COMMANDS) {
        (void)fprintf(stderr, "too many commands\n");
        goto cleanup_files;
    }

    l1 = (uint8_t *)calloc(l1_bytes, 1u);
    ddr = (uint8_t *)calloc(DDR_BYTES, 1u);
    model = (npu_model_t *)calloc(1u, sizeof(*model));
    if (l1 == (uint8_t *)0 || ddr == (uint8_t *)0 ||
        model == (npu_model_t *)0) {
        (void)fprintf(stderr, "allocation failed\n");
        free(l1);
        free(ddr);
        free(model);
        goto cleanup_files;
    }

    if (load_region(ddr, weight_address, weight_path, (size_t *)0) != 0) {
        (void)fprintf(stderr, "weight image does not fit in DDR\n");
        goto cleanup_model;
    }
    for (size_t index = 0u; index < input_count; index++) {
        if (load_region(
                ddr, inputs[index].address, inputs[index].path,
                (size_t *)0) != 0) {
            (void)fprintf(stderr, "input %zu does not fit in DDR\n", index);
            goto cleanup_model;
        }
    }

    npu_config_reference(&config);
    config.l1_bytes = l1_bytes;
    config.task_entries = 8u;
    if (npu_model_init(
            model, &config, l1, l1_bytes, ddr, DDR_BYTES) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            model,
            gaddr_bases,
            address_base,
            address_limit) != NPU_STATUS_SUCCESS) {
        (void)fprintf(stderr, "npu_model_init failed\n");
        goto cleanup_model;
    }
    l1_trace_stream = fopen(l1_trace_path, "wb");
    if (l1_trace_stream == (FILE *)0) {
        (void)fprintf(stderr, "cannot open L1 trace output\n");
        goto cleanup_model;
    }

    for (batch = 0u; batch < batch_count; batch++) {
        size_t batch_commands = batch_bytes[batch];

        if (batch_commands == 0u || batch_commands > 8u ||
            command_offset + batch_commands > command_count) {
            (void)fprintf(stderr, "invalid batch %zu\n", batch);
            goto cleanup_model;
        }
        for (size_t item = 0u; item < batch_commands; item++) {
            command_t command;
            npu_status_t status;
            size_t byte_offset =
                (command_offset + item) * sizeof(command_t);

            (void)memcpy(
                &command, &command_bytes[byte_offset], sizeof(command));
            status = npu_model_submit_wire(
                model, command.low, command.high);
            if (status != NPU_STATUS_SUCCESS) {
                (void)fprintf(
                    stderr,
                    "submit failed: batch=%zu item=%zu status=%u\n",
                    batch,
                    item,
                    (unsigned)status);
                goto cleanup_model;
            }
        }
        if (npu_model_run(model, RUN_CYCLES) != NPU_STATUS_SUCCESS) {
            (void)fprintf(stderr, "batch %zu did not finish\n", batch);
            goto cleanup_model;
        }
        for (size_t item = 0u; item < batch_commands; item++) {
            command_t command;
            npu_task_result_t task_result;
            uint16_t command_id;
            size_t byte_offset =
                (command_offset + item) * sizeof(command_t);

            (void)memcpy(
                &command, &command_bytes[byte_offset], sizeof(command));
            (void)memset(&task_result, 0, sizeof(task_result));
            command_id =
                (uint16_t)((command.high >> 48u) & UINT64_C(0x3ff));
            if (npu_model_query(
                    model, command_id, 0, &task_result) !=
                    NPU_STATUS_SUCCESS ||
                task_result.status != NPU_STATUS_SUCCESS ||
                npu_model_query(
                    model, command_id, 1, &task_result) !=
                    NPU_STATUS_SUCCESS) {
                (void)fprintf(
                    stderr,
                    "task failed: batch=%zu command_id=%u status=%u\n",
                    batch,
                    (unsigned)command_id,
                    (unsigned)task_result.status);
                goto cleanup_model;
            }
        }
        if (fwrite(l1, 1u, l1_bytes, l1_trace_stream) != l1_bytes) {
            (void)fprintf(stderr, "cannot write L1 trace batch %zu\n", batch);
            goto cleanup_model;
        }
        command_offset += batch_commands;
    }
    if (command_offset != command_count) {
        (void)fprintf(stderr, "batch file does not cover all commands\n");
        goto cleanup_model;
    }
    if (fclose(l1_trace_stream) != 0) {
        l1_trace_stream = (FILE *)0;
        (void)fprintf(stderr, "cannot close L1 trace output\n");
        goto cleanup_model;
    }
    l1_trace_stream = (FILE *)0;

    expected_stream = fopen(expected_path, "wb");
    if (expected_stream == (FILE *)0) {
        (void)fprintf(stderr, "cannot open expected output\n");
        goto cleanup_model;
    }
    for (size_t index = 0u; index < output_count; index++) {
        if (outputs[index].address > DDR_BYTES ||
            outputs[index].bytes >
                DDR_BYTES - (size_t)outputs[index].address ||
            fwrite(
                &ddr[(size_t)outputs[index].address],
                1u,
                outputs[index].bytes,
                expected_stream) != outputs[index].bytes) {
            (void)fprintf(stderr, "cannot write output %zu\n", index);
            (void)fclose(expected_stream);
            goto cleanup_model;
        }
    }
    if (fclose(expected_stream) != 0) {
        (void)fprintf(stderr, "cannot close expected output\n");
        goto cleanup_model;
    }

    (void)printf(
        "reference_pass commands=%zu batches=%zu inputs=%zu outputs=%zu\n",
        command_count,
        batch_count,
        input_count,
        output_count);
    result = 0;

cleanup_model:
    if (l1_trace_stream != (FILE *)0) {
        (void)fclose(l1_trace_stream);
    }
    free(l1);
    free(ddr);
    free(model);
cleanup_files:
    free(command_bytes);
    free(batch_bytes);
    return result;
}
