#include "cmodel_driver_backend.h"
#include "large_transformer_fixture.h"
#include "model_model.h"
#include "npu_driver.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MODEL_DDR_BYTES
#define MODEL_DDR_BYTES MODEL_MODEL_SYSTEM_MEMORY_BYTES
#endif
#define MODEL_L1_BYTES MODEL_MODEL_L1_BYTES
#define RTL_FIXTURE_PATH_BYTES 4096u

#define CHECK(call)                                                        \
    do {                                                                   \
        int check_result = (call);                                         \
        if (check_result != 0) {                                           \
            (void)fprintf(                                                 \
                stderr,                                                    \
                "failure:%s:%d rc=%d expression=%s\n",                    \
                __FILE__,                                                  \
                __LINE__,                                                  \
                check_result,                                              \
                #call);                                                    \
            return 1;                                                      \
        }                                                                  \
    } while (0)

typedef struct {
    uint32_t elements;
    uint32_t exact;
    uint32_t within_limit;
    uint32_t maximum_error;
    uint32_t saturation_count;
    uint32_t expected_nonzero;
    uint32_t actual_nonzero;
    uint32_t expected_unique;
    uint32_t actual_unique;
    uint64_t absolute_error_sum;
    uint64_t expected_energy;
    uint64_t actual_energy;
    double squared_error_sum;
    int32_t minimum;
    int32_t maximum;
    uint64_t expected_hash;
    uint64_t actual_hash;
} output_metrics_t;

static uint8_t model_l1[MODEL_L1_BYTES];
static uint8_t model_ddr[MODEL_DDR_BYTES];
static npu_example_cmodel_backend_t model_backend;

static int address_span_valid(uint64_t address, size_t bytes)
{
    return address <= MODEL_DDR_BYTES &&
           bytes <= MODEL_DDR_BYTES - (size_t)address;
}

static uint64_t fnv1a64_append(uint64_t hash, uint8_t value)
{
    hash ^= value;
    hash *= UINT64_C(1099511628211);
    return hash;
}

static uint64_t fnv1a64_bytes(
    const uint8_t *values, uint32_t count)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    uint32_t index;

    for (index = 0u; index < count; index++) {
        hash = fnv1a64_append(hash, values[index]);
    }
    return hash;
}

static size_t dtype_storage_bytes(uint8_t dtype, size_t elements)
{
    if (dtype == NPU_DRV_DTYPE_INT4) {
        return (elements + 1u) / 2u;
    }
    if (dtype == NPU_DRV_DTYPE_INT8) {
        return elements;
    }
    if (dtype == NPU_DRV_DTYPE_INT16) {
        return elements * 2u;
    }
    return 0u;
}

static int store_fixed_values(uint8_t *destination,
                              size_t destination_bytes,
                              uint8_t dtype,
                              const int32_t *values,
                              size_t elements)
{
    size_t index;

    if (destination == (uint8_t *)0 ||
        values == (const int32_t *)0 ||
        dtype_storage_bytes(dtype, elements) != destination_bytes) {
        return -1;
    }
    (void)memset(destination, 0, destination_bytes);
    for (index = 0u; index < elements; index++) {
        int32_t value = values[index];

        if (value < LT_DTYPE_MIN || value > LT_DTYPE_MAX) {
            return -1;
        }
        if (dtype == NPU_DRV_DTYPE_INT4) {
            uint8_t nibble = (uint8_t)value & UINT8_C(0x0f);

            if ((index & 1u) == 0u) {
                destination[index / 2u] =
                    (destination[index / 2u] & UINT8_C(0xf0)) |
                    nibble;
            } else {
                destination[index / 2u] =
                    (destination[index / 2u] & UINT8_C(0x0f)) |
                    (uint8_t)(nibble << 4u);
            }
        } else if (dtype == NPU_DRV_DTYPE_INT8) {
            destination[index] = (uint8_t)value;
        } else if (dtype == NPU_DRV_DTYPE_INT16) {
            uint16_t bits = (uint16_t)value;

            destination[index * 2u] = (uint8_t)bits;
            destination[index * 2u + 1u] = (uint8_t)(bits >> 8u);
        } else {
            return -1;
        }
    }
    return 0;
}

static int load_fixed_values(const uint8_t *source,
                             size_t source_bytes,
                             uint8_t dtype,
                             int32_t *values,
                             size_t elements)
{
    size_t index;

    if (source == (const uint8_t *)0 ||
        values == (int32_t *)0 ||
        dtype_storage_bytes(dtype, elements) != source_bytes) {
        return -1;
    }
    for (index = 0u; index < elements; index++) {
        if (dtype == NPU_DRV_DTYPE_INT4) {
            uint8_t nibble = (index & 1u) == 0u
                                  ? source[index / 2u] & UINT8_C(0x0f)
                                  : source[index / 2u] >> 4u;

            values[index] = (nibble & UINT8_C(0x08)) != 0u
                                ? (int32_t)nibble - 16
                                : (int32_t)nibble;
        } else if (dtype == NPU_DRV_DTYPE_INT8) {
            values[index] = (int32_t)(int8_t)source[index];
        } else if (dtype == NPU_DRV_DTYPE_INT16) {
            uint16_t bits =
                (uint16_t)source[index * 2u] |
                (uint16_t)((uint16_t)source[index * 2u + 1u] << 8u);

            values[index] = (int32_t)(int16_t)bits;
        } else {
            return -1;
        }
    }
    return 0;
}

static uint64_t fnv1a64_fixed(
    const int32_t *values, uint32_t count)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    uint32_t index;

    for (index = 0u; index < count; index++) {
        uint32_t bits = (uint32_t)values[index];
        uint32_t byte;

        for (byte = 0u; byte < 4u; byte++) {
            hash = fnv1a64_append(
                hash, (uint8_t)(bits >> (byte * 8u)));
        }
    }
    return hash;
}

static uint32_t operation_engine_count(const char *engine)
{
    uint32_t count = 0u;
    uint32_t index;

    if (engine == (const char *)0) {
        return 0u;
    }
    for (index = 0u; index < MODEL_MODEL_OPERATION_COUNT; index++) {
        const char *operation_engine =
            model_model_operations[index].engine;

        if (operation_engine != (const char *)0 &&
            strcmp(operation_engine, engine) == 0) {
            count++;
        }
    }
    return count;
}

static uint32_t operation_name_prefix_count(const char *prefix)
{
    size_t prefix_bytes;
    uint32_t count = 0u;
    uint32_t index;

    if (prefix == (const char *)0) {
        return 0u;
    }
    prefix_bytes = strlen(prefix);
    for (index = 0u; index < MODEL_MODEL_OPERATION_COUNT; index++) {
        const char *name = model_model_operations[index].name;

        if (name != (const char *)0 &&
            strncmp(name, prefix, prefix_bytes) == 0) {
            count++;
        }
    }
    return count;
}

static int validate_program_layout(void)
{
    uint16_t command_id_use_count[NPU_DRV_MAX_COMMAND_ID + 1u];
    uint8_t batch_command_id_seen[NPU_DRV_MAX_COMMAND_ID + 1u];
    uint32_t expected_offset = 0u;
    uint32_t reused_command_ids = 0u;
    uint32_t index;
    uint32_t batch;

    if (MODEL_MODEL_COMMAND_COUNT == 0u ||
        MODEL_MODEL_COMMAND_BATCH_COUNT == 0u ||
        MODEL_MODEL_BATCH_COMMAND_ID_COUNT !=
            MODEL_MODEL_COMMAND_COUNT) {
        return -1;
    }
    (void)memset(command_id_use_count, 0,
                 sizeof(command_id_use_count));
    for (batch = 0u;
         batch < MODEL_MODEL_COMMAND_BATCH_COUNT;
         batch++) {
        uint32_t offset =
            model_model_command_batches[batch].command_id_offset;
        uint32_t count =
            model_model_command_batches[batch].command_count;

        if (offset != expected_offset ||
            count == 0u ||
            count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS ||
            offset > MODEL_MODEL_BATCH_COMMAND_ID_COUNT ||
            count > MODEL_MODEL_BATCH_COMMAND_ID_COUNT - offset) {
            return -1;
        }
        (void)memset(batch_command_id_seen, 0,
                     sizeof(batch_command_id_seen));
        for (index = 0u; index < count; index++) {
            uint32_t command_index = offset + index;
            uint16_t command_id =
                model_model_batch_command_ids[command_index];
            npu_drv_cmd128_t command;
            npu_drv_cmd_fields_t fields;

            command.lo = model_model_commands[command_index].low;
            command.hi = model_model_commands[command_index].high;
            if (command_id > NPU_DRV_MAX_COMMAND_ID ||
                batch_command_id_seen[command_id] != 0u ||
                npu_drv_cmd128_decode(
                    &command, &fields) != NPU_DRV_OK ||
                fields.command_id != command_id) {
                return -1;
            }
            batch_command_id_seen[command_id] = 1u;
            if (command_id_use_count[command_id] != 0u) {
                reused_command_ids++;
            }
            if (command_id_use_count[command_id] != UINT16_MAX) {
                command_id_use_count[command_id]++;
            }
        }
        expected_offset += count;
    }
    if (expected_offset != MODEL_MODEL_BATCH_COMMAND_ID_COUNT) {
        return -1;
    }
    if (MODEL_MODEL_COMMAND_COUNT > NPU_DRV_MAX_COMMAND_ID + 1u &&
        reused_command_ids == 0u) {
        return -1;
    }
    return 0;
}

static int command_at_index(uint32_t command_index,
                            npu_drv_cmd128_t *command)
{
    if (command == (npu_drv_cmd128_t *)0 ||
        command_index >= MODEL_MODEL_COMMAND_COUNT) {
        return -1;
    }
    command->lo = model_model_commands[command_index].low;
    command->hi = model_model_commands[command_index].high;
    return 0;
}

static int command_image_fnv1a64(uint64_t *hash_out)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    uint32_t batch;
    uint32_t written = 0u;

    if (hash_out == (uint64_t *)0) {
        return -1;
    }
    for (batch = 0u;
         batch < MODEL_MODEL_COMMAND_BATCH_COUNT;
         batch++) {
        uint32_t begin =
            model_model_command_batches[batch].command_id_offset;
        uint32_t count =
            model_model_command_batches[batch].command_count;
        uint32_t index;

        for (index = 0u; index < count; index++) {
            npu_drv_cmd128_t command;
            uint32_t byte;

            if (command_at_index(begin + index, &command) != 0) {
                return -1;
            }
            for (byte = 0u; byte < 8u; byte++) {
                hash = fnv1a64_append(
                    hash,
                    (uint8_t)(command.lo >> (byte * 8u)));
            }
            for (byte = 0u; byte < 8u; byte++) {
                hash = fnv1a64_append(
                    hash,
                    (uint8_t)(command.hi >> (byte * 8u)));
            }
            written++;
        }
    }
    if (written != MODEL_MODEL_COMMAND_COUNT) {
        return -1;
    }
    *hash_out = hash;
    return 0;
}

static int make_fixture_path(char *path,
                             size_t path_bytes,
                             const char *directory,
                             const char *name)
{
    int length;

    if (path == (char *)0 ||
        path_bytes == 0u ||
        directory == (const char *)0 ||
        directory[0] == '\0' ||
        name == (const char *)0 ||
        name[0] == '\0') {
        return -1;
    }
    length = snprintf(path, path_bytes, "%s/%s", directory, name);
    if (length < 0 || (size_t)length >= path_bytes) {
        return -1;
    }
    return 0;
}

static int write_byte_hex_file(const char *path,
                               const uint8_t *values,
                               size_t bytes)
{
    FILE *file;
    size_t index;

    if (path == (const char *)0 ||
        values == (const uint8_t *)0 ||
        bytes == 0u) {
        return -1;
    }
    file = fopen(path, "w");
    if (file == (FILE *)0) {
        return -1;
    }
    for (index = 0u; index < bytes; index++) {
        if (fprintf(file, "%02x\n", (unsigned)values[index]) < 0) {
            (void)fclose(file);
            return -1;
        }
    }
    if (fclose(file) != 0) {
        return -1;
    }
    return 0;
}

static int write_command_hex_file(const char *path)
{
    FILE *file;
    uint32_t batch;
    uint32_t written = 0u;

    if (path == (const char *)0) {
        return -1;
    }
    file = fopen(path, "w");
    if (file == (FILE *)0) {
        return -1;
    }
    for (batch = 0u;
         batch < MODEL_MODEL_COMMAND_BATCH_COUNT;
         batch++) {
        uint32_t begin =
            model_model_command_batches[batch].command_id_offset;
        uint32_t count =
            model_model_command_batches[batch].command_count;
        uint32_t index;

        for (index = 0u; index < count; index++) {
            npu_drv_cmd128_t command;

            if (command_at_index(begin + index, &command) != 0 ||
                fprintf(
                    file,
                    "%016llx%016llx\n",
                    (unsigned long long)command.hi,
                    (unsigned long long)command.lo) < 0) {
                (void)fclose(file);
                return -1;
            }
            written++;
        }
    }
    if (written != MODEL_MODEL_COMMAND_COUNT ||
        fclose(file) != 0) {
        return -1;
    }
    return 0;
}

static int write_batch_hex_file(const char *path)
{
    FILE *file;
    uint32_t batch;

    if (path == (const char *)0) {
        return -1;
    }
    file = fopen(path, "w");
    if (file == (FILE *)0) {
        return -1;
    }
    for (batch = 0u;
         batch < MODEL_MODEL_COMMAND_BATCH_COUNT;
         batch++) {
        uint32_t count =
            model_model_command_batches[batch].command_count;

        if (count == 0u ||
            count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS ||
            fprintf(file, "%02x\n", (unsigned)count) < 0) {
            (void)fclose(file);
            return -1;
        }
    }
    if (fclose(file) != 0) {
        return -1;
    }
    return 0;
}

static int write_rtl_fixture_manifest(const char *path)
{
    const model_model_binding_t *input = &model_model_inputs[0];
    const model_model_binding_t *probe = &model_model_outputs[0];
    const model_model_binding_t *logits =
        &model_model_outputs[LT_OUTPUT_COUNT - 1u];
    const uint8_t *probe_values = &model_ddr[probe->ddr_addr];
    const uint8_t *logit_values = &model_ddr[logits->ddr_addr];
    uint32_t dma_operations = 0u;
    uint32_t matrix_operations = 0u;
    uint32_t vector_operations = 0u;
    uint32_t complex_operations = 0u;
    uint32_t control_operations = 0u;
    uint32_t adjacent_matrix_pairs = 0u;
    uint32_t longest_matrix_run = 0u;
    uint32_t matrix_run = 0u;
    uint32_t operation;
    uint64_t command_hash;
    FILE *file;

    if (path == (const char *)0 ||
        command_image_fnv1a64(&command_hash) != 0) {
        return -1;
    }
    for (operation = 0u;
         operation < MODEL_MODEL_OPERATION_COUNT;
         operation++) {
        const char *engine =
            model_model_operations[operation].engine;

        if (strcmp(engine, "dma") == 0) {
            dma_operations++;
            matrix_run = 0u;
        } else if (strcmp(engine, "matrix") == 0) {
            matrix_operations++;
            if (matrix_run != 0u) {
                adjacent_matrix_pairs++;
            }
            matrix_run++;
            if (matrix_run > longest_matrix_run) {
                longest_matrix_run = matrix_run;
            }
        } else if (strcmp(engine, "vector") == 0) {
            vector_operations++;
            matrix_run = 0u;
        } else if (strcmp(engine, "complex") == 0) {
            complex_operations++;
            matrix_run = 0u;
        } else if (strcmp(engine, "control") == 0) {
            control_operations++;
            matrix_run = 0u;
        } else {
            return -1;
        }
    }
    file = fopen(path, "w");
    if (file == (FILE *)0) {
        return -1;
    }
    if (fprintf(
            file,
            "{\n"
            "  \"format_version\": 1,\n"
            "  \"model_profile\": \"%s\",\n"
            "  \"parameters\": %u,\n"
            "  \"tokens\": %u,\n"
            "  \"width\": %u,\n"
            "  \"heads\": %u,\n"
            "  \"head_width\": %u,\n"
            "  \"ffn_width\": %u,\n"
            "  \"estimated_macs\": %llu,\n"
            "  \"command_bits\": 128,\n"
            "  \"command_count\": %u,\n"
            "  \"commands_fnv1a64\": \"%016llx\",\n"
            "  \"batch_count\": %u,\n"
            "  \"dma_command_count\": %u,\n"
            "  \"l1_load_task_count\": %u,\n"
            "  \"l1_reload_task_count\": %u,\n"
            "  \"l1_spill_task_count\": %u,\n"
            "  \"weight_bytes\": %u,\n"
            "  \"weight_ddr\": %llu,\n"
            "  \"input_base\": %llu,\n"
            "  \"weight_base\": %llu,\n"
            "  \"work_base\": %llu,\n"
            "  \"work_bytes\": %u,\n"
            "  \"output_base\": %llu,\n"
            "  \"output_region_bytes\": %u,\n"
            "  \"kv_base\": %llu,\n"
            "  \"kv_bytes\": %u,\n"
            "  \"input_region_bytes\": %u,\n"
            "  \"weight_region_bytes\": %u,\n"
            "  \"work_region_bytes\": %u,\n"
            "  \"kv_region_bytes\": %u,\n"
            "  \"m_axi_addr_base\": %llu,\n"
            "  \"m_axi_addr_limit\": %llu,\n"
            "  \"physical_base_source\": \"generated_c_config\",\n"
            "  \"weights_fnv1a64\": \"%016llx\",\n"
            "  \"l1_bytes\": %u,\n"
            "  \"l1_allocation_end\": %u,\n"
            "  \"l1_headroom_bytes\": %u,\n"
            "  \"system_memory_bytes\": %u,\n"
            "  \"input_ddr\": %llu,\n"
            "  \"input_bytes\": %u,\n"
            "  \"input_fnv1a64\": \"%016llx\",\n"
            "  \"probe_ddr\": %llu,\n"
            "  \"probe_bytes\": %u,\n"
            "  \"probe_fnv1a64\": \"%016llx\",\n"
            "  \"logits_ddr\": %llu,\n"
            "  \"logits_bytes\": %u,\n"
            "  \"logits_fnv1a64\": \"%016llx\",\n"
            "  \"dma_operations\": %u,\n"
            "  \"matrix_operations\": %u,\n"
            "  \"vector_operations\": %u,\n"
            "  \"complex_operations\": %u,\n"
            "  \"control_operations\": %u,\n"
            "  \"adjacent_matrix_pairs\": %u,\n"
            "  \"longest_matrix_run\": %u,\n"
            "  \"commands_file\": \"commands.hex\",\n"
            "  \"batches_file\": \"batches.hex\",\n"
            "  \"weights_file\": \"weights.hex\",\n"
            "  \"input_file\": \"input.hex\",\n"
            "  \"probe_file\": \"expected_encoder.hex\",\n"
            "  \"logits_file\": \"expected_logits.hex\"\n"
            "}\n",
            LT_STRESS_PROFILE,
            (unsigned)LT_TOTAL_PARAMETERS,
            (unsigned)LT_TOKENS,
            (unsigned)LT_WIDTH,
            (unsigned)LT_HEADS,
            (unsigned)LT_HEAD_WIDTH,
            (unsigned)LT_FFN_WIDTH,
            (unsigned long long)LT_ESTIMATED_MACS,
            (unsigned)MODEL_MODEL_COMMAND_COUNT,
            (unsigned long long)command_hash,
            (unsigned)MODEL_MODEL_COMMAND_BATCH_COUNT,
            (unsigned)operation_engine_count("dma"),
            (unsigned)operation_name_prefix_count("__l1_load_"),
            (unsigned)operation_name_prefix_count("__l1_reload_"),
            (unsigned)operation_name_prefix_count("__l1_spill_"),
            (unsigned)MODEL_MODEL_WEIGHT_BYTES,
            (unsigned long long)MODEL_MODEL_WEIGHT_BASE_DDR,
            (unsigned long long)MODEL_MODEL_INPUT_BASE,
            (unsigned long long)MODEL_MODEL_WEIGHT_BASE,
            (unsigned long long)MODEL_MODEL_WORK_BASE,
            (unsigned)MODEL_MODEL_WORK_REGION_BYTES,
            (unsigned long long)MODEL_MODEL_OUTPUT_BASE,
            (unsigned)MODEL_MODEL_OUTPUT_REGION_BYTES,
            (unsigned long long)MODEL_MODEL_KV_BASE,
            (unsigned)MODEL_MODEL_KV_REGION_BYTES,
            (unsigned)model_model_config.gaddr_region_bytes[1],
            (unsigned)model_model_config.gaddr_region_bytes[2],
            (unsigned)model_model_config.gaddr_region_bytes[3],
            (unsigned)model_model_config.gaddr_region_bytes[5],
            (unsigned long long)MODEL_MODEL_M_AXI_ADDR_BASE,
            (unsigned long long)MODEL_MODEL_M_AXI_ADDR_LIMIT,
            (unsigned long long)fnv1a64_bytes(
                model_model_weights,
                MODEL_MODEL_WEIGHT_BYTES),
            (unsigned)MODEL_L1_BYTES,
            (unsigned)MODEL_MODEL_L1_ALLOCATION_END,
            (unsigned)MODEL_MODEL_L1_HEADROOM_BYTES,
            (unsigned)MODEL_DDR_BYTES,
            (unsigned long long)input->ddr_addr,
            (unsigned)input->bytes,
            (unsigned long long)fnv1a64_bytes(
                &model_ddr[input->ddr_addr], input->bytes),
            (unsigned long long)probe->ddr_addr,
            (unsigned)probe->bytes,
            (unsigned long long)fnv1a64_bytes(
                probe_values, probe->bytes),
            (unsigned long long)logits->ddr_addr,
            (unsigned)logits->bytes,
            (unsigned long long)fnv1a64_bytes(
                logit_values, logits->bytes),
            (unsigned)dma_operations,
            (unsigned)matrix_operations,
            (unsigned)vector_operations,
            (unsigned)complex_operations,
            (unsigned)control_operations,
            (unsigned)adjacent_matrix_pairs,
            (unsigned)longest_matrix_run) < 0) {
        (void)fclose(file);
        return -1;
    }
    if (fclose(file) != 0) {
        return -1;
    }
    return 0;
}

static int write_rtl_fixture(const char *directory)
{
    const model_model_binding_t *probe = &model_model_outputs[0];
    const model_model_binding_t *logits =
        &model_model_outputs[LT_OUTPUT_COUNT - 1u];
    char commands_path[RTL_FIXTURE_PATH_BYTES];
    char batches_path[RTL_FIXTURE_PATH_BYTES];
    char weights_path[RTL_FIXTURE_PATH_BYTES];
    char input_path[RTL_FIXTURE_PATH_BYTES];
    char probe_path[RTL_FIXTURE_PATH_BYTES];
    char logits_path[RTL_FIXTURE_PATH_BYTES];
    char manifest_path[RTL_FIXTURE_PATH_BYTES];

    if (directory == (const char *)0 || directory[0] == '\0') {
        return 0;
    }
    if (make_fixture_path(
            commands_path, sizeof(commands_path),
            directory, "commands.hex") != 0 ||
        make_fixture_path(
            batches_path, sizeof(batches_path),
            directory, "batches.hex") != 0 ||
        make_fixture_path(
            weights_path, sizeof(weights_path),
            directory, "weights.hex") != 0 ||
        make_fixture_path(
            input_path, sizeof(input_path),
            directory, "input.hex") != 0 ||
        make_fixture_path(
            probe_path, sizeof(probe_path),
            directory, "expected_encoder.hex") != 0 ||
        make_fixture_path(
            logits_path, sizeof(logits_path),
            directory, "expected_logits.hex") != 0 ||
        make_fixture_path(
            manifest_path, sizeof(manifest_path),
            directory, "manifest.json") != 0 ||
        write_command_hex_file(commands_path) != 0 ||
        write_batch_hex_file(batches_path) != 0 ||
        write_byte_hex_file(
            weights_path,
            model_model_weights,
            MODEL_MODEL_WEIGHT_BYTES) != 0 ||
        write_byte_hex_file(
            input_path,
            &model_ddr[model_model_inputs[0].ddr_addr],
            model_model_inputs[0].bytes) != 0 ||
        write_byte_hex_file(
            probe_path,
            &model_ddr[probe->ddr_addr],
            probe->bytes) != 0 ||
        write_byte_hex_file(
            logits_path,
            &model_ddr[logits->ddr_addr],
            logits->bytes) != 0 ||
        write_rtl_fixture_manifest(manifest_path) != 0) {
        return -1;
    }
    (void)printf(
        "rtl_fixture=%s commands=%u batches=%u weights=%u "
        "probe=%u logits=%u\n",
        directory,
        (unsigned)MODEL_MODEL_COMMAND_COUNT,
        (unsigned)MODEL_MODEL_COMMAND_BATCH_COUNT,
        (unsigned)MODEL_MODEL_WEIGHT_BYTES,
        (unsigned)probe->bytes,
        (unsigned)logits->bytes);
    return 0;
}

static int initialize_images(void)
{
    const model_model_binding_t *input;

    if (MODEL_MODEL_INPUT_COUNT != 1u ||
        MODEL_MODEL_OUTPUT_COUNT != LT_OUTPUT_COUNT ||
        model_model_config.commands != model_model_commands ||
        model_model_config.command_count != MODEL_MODEL_COMMAND_COUNT ||
        model_model_config.weights != model_model_weights ||
        model_model_config.weight_bytes != MODEL_MODEL_WEIGHT_BYTES ||
        model_model_config.command_format == (const char *)0 ||
        strcmp(model_model_config.command_format, "cmd128") != 0 ||
        !address_span_valid(
            MODEL_MODEL_WEIGHT_BASE_DDR,
            (size_t)MODEL_MODEL_WEIGHT_BYTES)) {
        return -1;
    }
    input = &model_model_inputs[0];
    if (input->dtype != LT_MODEL_DTYPE ||
        input->rank != 3u ||
        input->shape[0] != 1u ||
        input->shape[1] != LT_TOKENS ||
        input->shape[2] != LT_WIDTH ||
        input->bytes != dtype_storage_bytes(
                            input->dtype, LT_INPUT_ELEMENTS) ||
        !address_span_valid(input->ddr_addr, input->bytes)) {
        return -1;
    }
    (void)memset(model_l1, 0, sizeof(model_l1));
    (void)memset(model_ddr, 0, sizeof(model_ddr));
    (void)memcpy(
        &model_ddr[MODEL_MODEL_WEIGHT_BASE_DDR],
        model_model_weights,
        (size_t)MODEL_MODEL_WEIGHT_BYTES);
    if (store_fixed_values(
        &model_ddr[input->ddr_addr],
        input->bytes,
        input->dtype,
        lt_input_fixed,
        LT_INPUT_ELEMENTS) != 0) {
        return -1;
    }
    return 0;
}

static int submit_batch(npu_driver_t *driver,
                        uint32_t batch_index,
                        uint32_t begin,
                        uint32_t end,
                        int verbose)
{
    npu_drv_cmd128_t
        commands[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_result_t
        results[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_batch_result_t summary;
    size_t count;
    size_t index;
    int rc;

    if (end < begin || end > MODEL_MODEL_BATCH_COMMAND_ID_COUNT) {
        return -1;
    }
    count = (size_t)(end - begin);
    if (count == 0u ||
        count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {
        return -1;
    }
    for (index = 0u; index < count; index++) {
        uint32_t command_index = begin + (uint32_t)index;
        if (command_at_index(
                command_index, &commands[index]) != 0) {
            return -1;
        }
    }
    rc = npu_drv_submit_batch(
        driver, commands, count, results, &summary);
    if (verbose != 0) {
        (void)printf(
            "command_batch[%u] commands=%u responses=%u rc=%d\n",
            (unsigned)batch_index,
            (unsigned)count,
            (unsigned)summary.responses_received,
            rc);
    }
    if (rc != NPU_DRV_OK ||
        summary.burst_completed == 0u ||
        summary.responses_received != count ||
        summary.first_failed_index != NPU_DRV_NO_FAILED_COMMAND) {
        return -1;
    }
    for (index = 0u; index < count; index++) {
        if (results[index].status != NPU_STATUS_SUCCESS) {
            return -1;
        }
    }
    return 0;
}

static int wait_and_ack_batch(npu_driver_t *driver,
                              uint32_t begin,
                              uint32_t end)
{
    uint32_t index;

    for (index = begin; index < end; index++) {
        uint16_t command_id =
            model_model_batch_command_ids[index];
        npu_drv_task_status_t waited;
        npu_drv_task_status_t queried;

        (void)memset(&waited, 0, sizeof(waited));
        (void)memset(&queried, 0, sizeof(queried));
        if (npu_drv_wait_task(
                driver, command_id, 1000000u, &waited) != NPU_DRV_OK ||
            npu_drv_query_status(
                driver, command_id, &queried) != NPU_DRV_OK ||
            waited.state != NPU_DRV_TASK_TERMINAL ||
            queried.state != NPU_DRV_TASK_TERMINAL ||
            waited.status != NPU_STATUS_SUCCESS ||
            queried.status != NPU_STATUS_SUCCESS) {
            return -1;
        }
    }
    for (index = begin; index < end; index++) {
        if (npu_drv_ack_task(
                driver,
                model_model_batch_command_ids[index]) != NPU_DRV_OK) {
            return -1;
        }
    }
    return 0;
}

static int run_commands(npu_driver_t *driver)
{
    uint32_t batch;

    if (MODEL_MODEL_BATCH_COMMAND_ID_COUNT !=
        MODEL_MODEL_COMMAND_COUNT) {
        return -1;
    }
    for (batch = 0u;
         batch < MODEL_MODEL_COMMAND_BATCH_COUNT;
         batch++) {
        uint32_t begin =
            model_model_command_batches[batch].command_id_offset;
        uint32_t end =
            begin +
            model_model_command_batches[batch].command_count;
        int verbose =
            batch < 3u ||
            batch + 3u >= MODEL_MODEL_COMMAND_BATCH_COUNT;

        if (submit_batch(
                driver, batch, begin, end, verbose) != 0 ||
            wait_and_ack_batch(driver, begin, end) != 0) {
            return -1;
        }
    }
    return 0;
}

static int execute_model(void)
{
    const model_model_binding_t *input = &model_model_inputs[0];
    npu_drv_platform_ops_t operations;
    npu_driver_t driver;
    uint64_t fence_result = 0u;
    uint32_t output;

    if (validate_program_layout() != 0 ||
        initialize_images() != 0 ||
        npu_example_cmodel_backend_init(
            &model_backend,
            model_l1,
            sizeof(model_l1),
            model_ddr,
            sizeof(model_ddr)) != 0) {
        return -1;
    }
    operations = npu_example_cmodel_backend_operations(&model_backend);
    if (npu_drv_init(&driver, &operations) != NPU_DRV_OK ||
        npu_example_cmodel_configure_global_addresses(
            &driver,
            model_model_config.gaddr_bases,
            model_model_config.gaddr_region_bytes,
            model_model_config.m_axi_addr_base,
            model_model_config.m_axi_addr_limit) != 0 ||
        npu_drv_sync_for_device(
            &driver,
            &model_ddr[MODEL_MODEL_WEIGHT_BASE_DDR],
            (size_t)MODEL_MODEL_WEIGHT_BYTES) != NPU_DRV_OK ||
        npu_drv_sync_for_device(
            &driver,
            &model_ddr[input->ddr_addr],
            input->bytes) != NPU_DRV_OK ||
        run_commands(&driver) != 0 ||
        npu_drv_fence(
            &driver, 1000000u, &fence_result) != NPU_DRV_OK) {
        return -1;
    }
    if (fence_result != 0u) {
        return -1;
    }
    for (output = 0u; output < MODEL_MODEL_OUTPUT_COUNT; output++) {
        const model_model_binding_t *binding =
            &model_model_outputs[output];

        if (binding->dtype != LT_MODEL_DTYPE ||
            !address_span_valid(binding->ddr_addr, binding->bytes) ||
            npu_drv_sync_for_cpu(
                &driver,
                &model_ddr[binding->ddr_addr],
                binding->bytes) != NPU_DRV_OK) {
            return -1;
        }
    }
    if (model_backend.pending_response_count != 0u ||
        model_backend.submitted_bursts !=
            MODEL_MODEL_COMMAND_BATCH_COUNT ||
        model_backend.submitted_beats !=
            MODEL_MODEL_COMMAND_COUNT * NPU_DRV_CMD128_BEATS ||
        model_backend.responses != MODEL_MODEL_COMMAND_COUNT ||
        model_backend.cache_clean_calls != 2u ||
        model_backend.cache_invalidate_calls !=
            MODEL_MODEL_OUTPUT_COUNT) {
        return -1;
    }
    return 0;
}

static void print_fixed_prefix(const char *name,
                               const int32_t *values,
                               uint32_t count)
{
    uint32_t shown = count < 32u ? count : 32u;
    uint32_t index;

    (void)printf("%s first_%u=[", name, (unsigned)shown);
    for (index = 0u; index < shown; index++) {
        (void)printf(
            "%s%d", index == 0u ? "" : ",", (int)values[index]);
    }
    (void)printf("]\n");
}

static int validate_binding(uint32_t index)
{
    const model_model_binding_t *binding;
    uint32_t expected_last_dimension;

    if (index >= MODEL_MODEL_OUTPUT_COUNT) {
        return -1;
    }
    binding = &model_model_outputs[index];
    expected_last_dimension =
        index < LT_ENCODER_BLOCKS ? LT_WIDTH : LT_OUTPUT_FEATURES;
    if (binding->dtype != LT_MODEL_DTYPE ||
        binding->rank != 3u ||
        binding->shape[0] != 1u ||
        binding->shape[1] != LT_TOKENS ||
        binding->shape[2] != expected_last_dimension ||
        binding->bytes != dtype_storage_bytes(
                              binding->dtype,
                              lt_output_elements[index]) ||
        !address_span_valid(binding->ddr_addr, binding->bytes)) {
        return -1;
    }
    return 0;
}

static int compare_output(uint32_t output,
                          output_metrics_t *metrics)
{
    const model_model_binding_t *binding;
    int32_t actual[LT_PROBE_ELEMENTS];
    const int32_t *expected;
    uint8_t expected_seen[
        (uint32_t)(LT_DTYPE_MAX - LT_DTYPE_MIN + 1)];
    uint8_t actual_seen[
        (uint32_t)(LT_DTYPE_MAX - LT_DTYPE_MIN + 1)];
    uint32_t elements;
    uint32_t index;

    if (metrics == (output_metrics_t *)0 ||
        validate_binding(output) != 0) {
        return -1;
    }
    binding = &model_model_outputs[output];
    expected = lt_expected_output[output];
    elements = lt_output_elements[output];
    if (elements > LT_PROBE_ELEMENTS ||
        load_fixed_values(
            &model_ddr[binding->ddr_addr],
            binding->bytes,
            binding->dtype,
            actual,
            elements) != 0) {
        return -1;
    }
    (void)memset(metrics, 0, sizeof(*metrics));
    (void)memset(expected_seen, 0, sizeof(expected_seen));
    (void)memset(actual_seen, 0, sizeof(actual_seen));
    metrics->minimum = INT32_MAX;
    metrics->maximum = INT32_MIN;
    for (index = 0u; index < elements; index++) {
        int32_t value = (int32_t)actual[index];
        int32_t difference = value - (int32_t)expected[index];
        uint32_t magnitude =
            (uint32_t)(difference < 0 ? -difference : difference);

        metrics->elements++;
        metrics->exact += magnitude == 0u ? 1u : 0u;
        metrics->within_limit +=
            magnitude <= lt_max_error_lsb[output] ? 1u : 0u;
        if (magnitude > metrics->maximum_error) {
            metrics->maximum_error = magnitude;
        }
        metrics->absolute_error_sum += magnitude;
        metrics->squared_error_sum +=
            (double)difference * (double)difference;
        metrics->expected_nonzero += expected[index] != 0 ? 1u : 0u;
        metrics->actual_nonzero += value != 0 ? 1u : 0u;
        expected_seen[
            (uint32_t)(expected[index] - LT_DTYPE_MIN)] = 1u;
        actual_seen[
            (uint32_t)(value - LT_DTYPE_MIN)] = 1u;
        metrics->expected_energy +=
            (uint64_t)((int32_t)expected[index] *
                       (int32_t)expected[index]);
        metrics->actual_energy +=
            (uint64_t)(value * value);
        metrics->saturation_count +=
            value == LT_DTYPE_MIN ||
                    value == LT_DTYPE_MAX
                ? 1u
                : 0u;
        if (value < metrics->minimum) {
            metrics->minimum = value;
        }
        if (value > metrics->maximum) {
            metrics->maximum = value;
        }
    }
    for (index = 0u;
         index < (uint32_t)(LT_DTYPE_MAX - LT_DTYPE_MIN + 1);
         index++) {
        metrics->expected_unique += expected_seen[index] != 0u ? 1u : 0u;
        metrics->actual_unique += actual_seen[index] != 0u ? 1u : 0u;
    }
    metrics->expected_hash = fnv1a64_fixed(expected, elements);
    metrics->actual_hash = fnv1a64_fixed(actual, elements);
    print_fixed_prefix("  Keras_fixed", expected, elements);
    print_fixed_prefix("  CModel_fixed", actual, elements);
    (void)printf(
        "%s elements=%u exact=%u/%u within_%u_lsb=%u/%u "
        "max_abs_error_lsb=%u mae_lsb=%.7f rmse_lsb=%.7f "
        "range=[%d,%d] saturation=%u nonzero=%u/%u "
        "unique=%u/%u energy=%llu/%llu expected_hash=%016llx "
        "actual_hash=%016llx\n",
        lt_output_name[output],
        (unsigned)metrics->elements,
        (unsigned)metrics->exact,
        (unsigned)metrics->elements,
        (unsigned)lt_max_error_lsb[output],
        (unsigned)metrics->within_limit,
        (unsigned)metrics->elements,
        (unsigned)metrics->maximum_error,
        (double)metrics->absolute_error_sum /
            (double)metrics->elements,
        sqrt(
            metrics->squared_error_sum /
            (double)metrics->elements),
        (int)metrics->minimum,
        (int)metrics->maximum,
        (unsigned)metrics->saturation_count,
        (unsigned)metrics->actual_nonzero,
        (unsigned)metrics->expected_nonzero,
        (unsigned)metrics->actual_unique,
        (unsigned)metrics->expected_unique,
        (unsigned long long)metrics->actual_energy,
        (unsigned long long)metrics->expected_energy,
        (unsigned long long)metrics->expected_hash,
        (unsigned long long)metrics->actual_hash);
    return 0;
}

static int write_result(const char *path,
                        const output_metrics_t *metrics,
                        int passed)
{
    FILE *file;
    uint32_t output;

    if (path == (const char *)0 || path[0] == '\0') {
        return 0;
    }
    file = fopen(path, "w");
    if (file == (FILE *)0) {
        return -1;
    }
    (void)fprintf(
        file,
        "{\n"
        "  \"format_version\": 1,\n"
        "  \"passed\": %s,\n"
        "  \"parameters\": %u,\n"
        "  \"tokens\": %u,\n"
        "  \"width\": %u,\n"
        "  \"ffn_width\": %u,\n"
        "  \"encoder_blocks\": %u,\n"
        "  \"weight_bytes\": %u,\n"
        "  \"command_count\": %u,\n"
        "  \"command_id_capacity\": %u,\n"
        "  \"command_ids_reused_after_host_ack\": %s,\n"
        "  \"command_batch_count\": %u,\n"
        "  \"dma_command_count\": %u,\n"
        "  \"l1_load_task_count\": %u,\n"
        "  \"l1_reload_task_count\": %u,\n"
        "  \"l1_spill_task_count\": %u,\n"
        "  \"l1_bytes\": %u,\n"
        "  \"l1_allocation_end\": %u,\n"
        "  \"l1_headroom_bytes\": %u,\n"
        "  \"m_axi_addr_base\": %llu,\n"
        "  \"m_axi_addr_limit\": %llu,\n"
        "  \"submitted_beats\": %llu,\n"
        "  \"cmodel_cycles\": %llu,\n"
        "  \"outputs\": [\n",
        passed != 0 ? "true" : "false",
        (unsigned)LT_TOTAL_PARAMETERS,
        (unsigned)LT_TOKENS,
        (unsigned)LT_WIDTH,
        (unsigned)LT_FFN_WIDTH,
        (unsigned)LT_ENCODER_BLOCKS,
        (unsigned)MODEL_MODEL_WEIGHT_BYTES,
        (unsigned)MODEL_MODEL_COMMAND_COUNT,
        (unsigned)MODEL_MODEL_COMMAND_ID_CAPACITY,
        MODEL_MODEL_COMMAND_IDS_REUSED_AFTER_HOST_ACK != 0u
            ? "true" : "false",
        (unsigned)MODEL_MODEL_COMMAND_BATCH_COUNT,
        (unsigned)operation_engine_count("dma"),
        (unsigned)operation_name_prefix_count("__l1_load_"),
        (unsigned)operation_name_prefix_count("__l1_reload_"),
        (unsigned)operation_name_prefix_count("__l1_spill_"),
        (unsigned)MODEL_L1_BYTES,
        (unsigned)MODEL_MODEL_L1_ALLOCATION_END,
        (unsigned)MODEL_MODEL_L1_HEADROOM_BYTES,
        (unsigned long long)MODEL_MODEL_M_AXI_ADDR_BASE,
        (unsigned long long)MODEL_MODEL_M_AXI_ADDR_LIMIT,
        (unsigned long long)model_backend.submitted_beats,
        (unsigned long long)model_backend.model.cycle);
    for (output = 0u; output < LT_OUTPUT_COUNT; output++) {
        double mae =
            (double)metrics[output].absolute_error_sum /
            (double)metrics[output].elements;
        double rmse = sqrt(
            metrics[output].squared_error_sum /
            (double)metrics[output].elements);

        (void)fprintf(
            file,
            "    {\"name\": \"%s\", \"elements\": %u, "
            "\"exact\": %u, \"within_limit\": %u, "
            "\"maximum_error_lsb\": %u, \"mae_lsb\": %.9g, "
            "\"rmse_lsb\": %.9g, \"saturation_count\": %u, "
            "\"actual_nonzero\": %u, \"expected_nonzero\": %u, "
            "\"actual_unique\": %u, \"expected_unique\": %u, "
            "\"actual_energy\": %llu, \"expected_energy\": %llu}%s\n",
            lt_output_name[output],
            (unsigned)metrics[output].elements,
            (unsigned)metrics[output].exact,
            (unsigned)metrics[output].within_limit,
            (unsigned)metrics[output].maximum_error,
            mae,
            rmse,
            (unsigned)metrics[output].saturation_count,
            (unsigned)metrics[output].actual_nonzero,
            (unsigned)metrics[output].expected_nonzero,
            (unsigned)metrics[output].actual_unique,
            (unsigned)metrics[output].expected_unique,
            (unsigned long long)metrics[output].actual_energy,
            (unsigned long long)metrics[output].expected_energy,
            output + 1u == LT_OUTPUT_COUNT ? "" : ",");
    }
    (void)fprintf(file, "  ]\n}\n");
    if (fclose(file) != 0) {
        return -1;
    }
    return 0;
}

int main(void)
{
    output_metrics_t metrics[LT_OUTPUT_COUNT];
    const char *result_path = getenv("LARGE_TRANSFORMER_RESULT");
    const char *rtl_fixture_path =
        getenv("LARGE_TRANSFORMER_RTL_DIR");
    uint32_t output;
    int passed = 1;

    (void)printf(
        "large_transformer_scale parameters=%u "
        "input=[1,%u,%u] blocks=%u heads=%u head_width=%u "
        "ffn_width=%u logits=[1,%u,%u]\n",
        (unsigned)LT_TOTAL_PARAMETERS,
        (unsigned)LT_TOKENS,
        (unsigned)LT_WIDTH,
        (unsigned)LT_ENCODER_BLOCKS,
        (unsigned)LT_HEADS,
        (unsigned)LT_HEAD_WIDTH,
        (unsigned)LT_FFN_WIDTH,
        (unsigned)LT_TOKENS,
        (unsigned)LT_OUTPUT_FEATURES);
    (void)printf(
        "large_transformer_matrices projection=(M=%u,N=%u,K=%u) "
        "ffn_expand=(M=%u,N=%u,K=%u) "
        "ffn_contract=(M=%u,N=%u,K=%u)\n",
        (unsigned)LT_TOKENS,
        (unsigned)LT_WIDTH,
        (unsigned)LT_WIDTH,
        (unsigned)LT_TOKENS,
        (unsigned)LT_FFN_WIDTH,
        (unsigned)LT_WIDTH,
        (unsigned)LT_TOKENS,
        (unsigned)LT_WIDTH,
        (unsigned)LT_FFN_WIDTH);
    (void)printf(
        "compiled_program commands=%u batches=%u weight_bytes=%u "
        "command_id_capacity=%u command_id_reuse=%u "
        "l1_end=%u l1_headroom=%u l1_bytes=%u system_memory_bytes=%u "
        "dma=%u loads=%u reloads=%u spills=%u\n",
        (unsigned)MODEL_MODEL_COMMAND_COUNT,
        (unsigned)MODEL_MODEL_COMMAND_BATCH_COUNT,
        (unsigned)MODEL_MODEL_WEIGHT_BYTES,
        (unsigned)MODEL_MODEL_COMMAND_ID_CAPACITY,
        (unsigned)MODEL_MODEL_COMMAND_IDS_REUSED_AFTER_HOST_ACK,
        (unsigned)MODEL_MODEL_L1_ALLOCATION_END,
        (unsigned)MODEL_MODEL_L1_HEADROOM_BYTES,
        (unsigned)MODEL_L1_BYTES,
        (unsigned)MODEL_DDR_BYTES,
        (unsigned)operation_engine_count("dma"),
        (unsigned)operation_name_prefix_count("__l1_load_"),
        (unsigned)operation_name_prefix_count("__l1_reload_"),
        (unsigned)operation_name_prefix_count("__l1_spill_"));
    print_fixed_prefix(
        "input_fixed", lt_input_fixed, LT_INPUT_ELEMENTS);
    (void)printf(
        "input dtype=%s elements=%u hash=%016llx "
        "Q%u_scale=%.9f\n",
        LT_DTYPE_NAME,
        (unsigned)LT_INPUT_ELEMENTS,
        (unsigned long long)fnv1a64_fixed(
            lt_input_fixed, LT_INPUT_ELEMENTS),
        (unsigned)LT_FRACTION_BITS,
        1.0 / (double)(UINT32_C(1) << LT_FRACTION_BITS));

    CHECK(execute_model());
    for (output = 0u; output < LT_OUTPUT_COUNT; output++) {
        double mae;
        uint32_t maximum_saturation;

        CHECK(compare_output(output, &metrics[output]));
        maximum_saturation =
            LT_MODEL_DTYPE == NPU_DRV_DTYPE_INT4
                ? metrics[output].elements / 4u
                : 0u;
        mae =
            (double)metrics[output].absolute_error_sum /
            (double)metrics[output].elements;
        if (metrics[output].within_limit !=
                metrics[output].elements ||
            mae > lt_mae_limit_lsb[output] ||
            metrics[output].actual_nonzero * 4u <
                metrics[output].expected_nonzero * 3u ||
            metrics[output].actual_unique * 2u <
                metrics[output].expected_unique ||
            metrics[output].actual_energy * UINT64_C(4) <
                metrics[output].expected_energy ||
            metrics[output].actual_energy >
                metrics[output].expected_energy * UINT64_C(4) ||
            metrics[output].saturation_count >
                maximum_saturation) {
            passed = 0;
        }
    }
    if (passed != 0) {
        CHECK(write_rtl_fixture(rtl_fixture_path));
    }
    (void)printf(
        "device_activity bursts=%llu beats=%llu responses=%llu "
        "cycles=%llu cache_clean=%llu cache_invalidate=%llu\n",
        (unsigned long long)model_backend.submitted_bursts,
        (unsigned long long)model_backend.submitted_beats,
        (unsigned long long)model_backend.responses,
        (unsigned long long)model_backend.model.cycle,
        (unsigned long long)model_backend.cache_clean_calls,
        (unsigned long long)model_backend.cache_invalidate_calls);
    CHECK(write_result(result_path, metrics, passed));
    if (MODEL_L1_BYTES == 32768u) {
        (void)printf(
            "LARGE_TRANSFORMER_FINITE_L1_CMODEL_E2E_%s "
            "commands=%u dma=%u cycles=%llu\n",
            passed != 0 ? "PASS" : "FAIL",
            (unsigned)MODEL_MODEL_COMMAND_COUNT,
            (unsigned)operation_engine_count("dma"),
            (unsigned long long)model_backend.model.cycle);
    }
    (void)printf(
        "LARGE_TRANSFORMER_E2E_%s result=%s\n",
        passed != 0 ? "PASS" : "FAIL",
        result_path == (const char *)0 ? "stdout_only" : result_path);
    return passed != 0 ? 0 : 1;
}
