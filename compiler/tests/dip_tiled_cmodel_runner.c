#include "dip_model.h"
#include "npu_cmodel.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef TEST_ROWS
#error "TEST_ROWS must be defined"
#endif

#ifndef TEST_REDUCTION
#error "TEST_REDUCTION must be defined"
#endif

#ifndef TEST_COLUMNS
#error "TEST_COLUMNS must be defined"
#endif

#ifndef TEST_DTYPE_BITS
#error "TEST_DTYPE_BITS must be defined"
#endif

#define TEST_INPUT_ELEMENTS (TEST_ROWS * TEST_REDUCTION)
#define TEST_OUTPUT_ELEMENTS (TEST_ROWS * TEST_COLUMNS)
#define TEST_INPUT_BYTES (TEST_INPUT_ELEMENTS * (TEST_DTYPE_BITS / 8u))
#define TEST_OUTPUT_BYTES (TEST_OUTPUT_ELEMENTS * 4u)

static uint8_t test_l1[DIP_MODEL_L1_BYTES];
static uint8_t test_memory[DIP_MODEL_SYSTEM_MEMORY_BYTES];
static npu_model_t test_model;

static int32_t input_value(uint32_t row, uint32_t reduction)
{
    return (int32_t)((row * 7u + reduction * 3u) % 13u) - 6;
}

static int32_t weight_value(uint32_t reduction, uint32_t column)
{
    return (int32_t)((reduction * 5u + column * 3u) % 7u) - 3;
}

static void store_input(uint8_t *destination, uint32_t index, int32_t value)
{
#if TEST_DTYPE_BITS == 8
    destination[index] = (uint8_t)(int8_t)value;
#elif TEST_DTYPE_BITS == 16
    uint16_t encoded = (uint16_t)(int16_t)value;
    destination[index * 2u] = (uint8_t)encoded;
    destination[index * 2u + 1u] = (uint8_t)(encoded >> 8);
#else
#error "TEST_DTYPE_BITS must be 8 or 16"
#endif
}

static int32_t load_output(const uint8_t *source, uint32_t index)
{
    uint32_t encoded =
        (uint32_t)source[index * 4u] |
        ((uint32_t)source[index * 4u + 1u] << 8) |
        ((uint32_t)source[index * 4u + 2u] << 16) |
        ((uint32_t)source[index * 4u + 3u] << 24);

    return (int32_t)encoded;
}

static int run_command_batches(void)
{
    uint32_t batch_index;
    uint32_t program_offset = 0u;

    for (batch_index = 0u;
         batch_index < DIP_MODEL_COMMAND_BATCH_COUNT;
         batch_index++) {
        const dip_model_command_batch_t *batch =
            &dip_model_command_batches[batch_index];
        uint32_t command_index;

        if (batch->command_count == 0u ||
            batch->command_count > DIP_MODEL_TASK_ENTRIES ||
            batch->command_id_offset != program_offset ||
            program_offset > DIP_MODEL_COMMAND_COUNT ||
            batch->command_count >
                DIP_MODEL_COMMAND_COUNT - program_offset ||
            program_offset > DIP_MODEL_BATCH_COMMAND_ID_COUNT ||
            batch->command_count >
                DIP_MODEL_BATCH_COMMAND_ID_COUNT - program_offset) {
            return -1;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            uint32_t command_offset =
                program_offset + command_index;
            const dip_model_cmd128_t *command =
                &dip_model_commands[command_offset];
            uint16_t command_id =
                dip_model_batch_command_ids[command_offset];
            npu_cmd_t decoded;

            if (npu_cmd_decode(
                    command->low, command->high, &decoded) !=
                    NPU_STATUS_SUCCESS ||
                decoded.command_id != command_id ||
                npu_model_submit_wire(
                    &test_model, command->low, command->high) !=
                    NPU_STATUS_SUCCESS) {
                return -1;
            }
        }
        if (npu_model_run(&test_model, UINT64_C(10000000)) !=
                NPU_STATUS_SUCCESS) {
            return -1;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            uint16_t command_id = dip_model_batch_command_ids[
                batch->command_id_offset + command_index];
            npu_task_result_t result;

            if (npu_model_query(
                    &test_model, command_id, 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                return -1;
            }
        }
        program_offset += batch->command_count;
    }
    return program_offset == DIP_MODEL_COMMAND_COUNT &&
           program_offset == DIP_MODEL_BATCH_COMMAND_ID_COUNT
               ? 0
               : -1;
}

int main(void)
{
    const dip_model_binding_t *input = &dip_model_inputs[0];
    const dip_model_binding_t *output = &dip_model_outputs[0];
    npu_config_t config;
    uint32_t row;
    uint32_t column;

    if (DIP_MODEL_INPUT_COUNT != 1u ||
        DIP_MODEL_OUTPUT_COUNT != 1u ||
        input->bytes != TEST_INPUT_BYTES ||
        output->bytes != TEST_OUTPUT_BYTES ||
        input->ddr_addr + input->bytes > sizeof(test_memory) ||
        output->ddr_addr + output->bytes > sizeof(test_memory) ||
        DIP_MODEL_WEIGHT_BASE_DDR + DIP_MODEL_WEIGHT_BYTES >
            sizeof(test_memory)) {
        return 1;
    }

    (void)memset(test_l1, 0, sizeof(test_l1));
    (void)memset(test_memory, 0, sizeof(test_memory));
    (void)memcpy(
        &test_memory[DIP_MODEL_WEIGHT_BASE_DDR],
        dip_model_weights,
        DIP_MODEL_WEIGHT_BYTES);
    for (row = 0u; row < TEST_ROWS; row++) {
        uint32_t reduction;

        for (reduction = 0u;
             reduction < TEST_REDUCTION;
             reduction++) {
            uint32_t index = row * TEST_REDUCTION + reduction;

            store_input(
                &test_memory[input->ddr_addr],
                index,
                input_value(row, reduction));
        }
    }

    npu_config_reference(&config);
    config.l1_bytes = DIP_MODEL_L1_BYTES;
    config.l1_banks = DIP_MODEL_L1_BANKS;
    config.mt = DIP_MODEL_MT;
    config.kt = DIP_MODEL_KT;
    config.nt = DIP_MODEL_NT;
    config.task_entries = DIP_MODEL_TASK_ENTRIES;
    if (npu_model_init(
            &test_model,
            &config,
            test_l1,
            sizeof(test_l1),
            test_memory,
            sizeof(test_memory)) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &test_model,
            dip_model_config.gaddr_bases,
            dip_model_config.m_axi_addr_base,
            dip_model_config.m_axi_addr_limit) !=
            NPU_STATUS_SUCCESS ||
        run_command_batches() != 0) {
        return 1;
    }

    for (row = 0u; row < TEST_ROWS; row++) {
        for (column = 0u; column < TEST_COLUMNS; column++) {
            int32_t expected = 0;
            uint32_t reduction;
            uint32_t index = row * TEST_COLUMNS + column;
            int32_t actual = load_output(
                &test_memory[output->ddr_addr], index);

            for (reduction = 0u;
                 reduction < TEST_REDUCTION;
                 reduction++) {
                expected += input_value(row, reduction) *
                            weight_value(reduction, column);
            }
            if (actual != expected) {
                (void)fprintf(
                    stderr,
                    "element (%u, %u): expected=%d actual=%d\n",
                    row,
                    column,
                    (int)expected,
                    (int)actual);
                return 1;
            }
        }
    }
    return 0;
}
