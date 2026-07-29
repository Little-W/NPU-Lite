#include "array_model.h"
#include "npu_cmodel.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef EXPECT_BASE_ROWS
#error "EXPECT_BASE_ROWS must be defined"
#endif

#ifndef EXPECT_BASE_COLS
#error "EXPECT_BASE_COLS must be defined"
#endif

#define TEST_ROWS 64u
#define TEST_REDUCTION 16u
#define TEST_COLUMNS 64u
#define TEST_INPUT_ELEMENTS (TEST_ROWS * TEST_REDUCTION)
#define TEST_OUTPUT_ELEMENTS (TEST_ROWS * TEST_COLUMNS)

static uint8_t test_l1[ARRAY_MODEL_L1_BYTES];
static uint8_t test_memory[ARRAY_MODEL_SYSTEM_MEMORY_BYTES];
static npu_model_t test_model;

static int8_t input_value(uint32_t row, uint32_t reduction)
{
    return (int8_t)(
        (int32_t)((row * 7u + reduction * 3u) % 17u) - 8);
}

static int8_t expected_value(uint32_t row, uint32_t column)
{
    int32_t positive = input_value(row, column % TEST_REDUCTION);
    int32_t negative =
        input_value(row, (column + 5u) % TEST_REDUCTION);

    return (int8_t)(2 * positive - negative);
}

static int run_command_batches(void)
{
    uint32_t batch_index;
    uint32_t program_offset = 0u;

    for (batch_index = 0u;
         batch_index < ARRAY_MODEL_COMMAND_BATCH_COUNT;
         batch_index++) {
        const array_model_command_batch_t *batch =
            &array_model_command_batches[batch_index];
        uint32_t command_index;

        if (batch->command_count == 0u ||
            batch->command_count > ARRAY_MODEL_TASK_ENTRIES ||
            batch->command_id_offset != program_offset ||
            program_offset > ARRAY_MODEL_COMMAND_COUNT ||
            batch->command_count >
                ARRAY_MODEL_COMMAND_COUNT - program_offset ||
            program_offset > ARRAY_MODEL_BATCH_COMMAND_ID_COUNT ||
            batch->command_count >
                ARRAY_MODEL_BATCH_COMMAND_ID_COUNT - program_offset) {
            return -1;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            uint32_t command_offset =
                program_offset + command_index;
            const array_model_cmd128_t *command =
                &array_model_commands[command_offset];
            uint16_t command_id =
                array_model_batch_command_ids[command_offset];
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
            uint16_t command_id = array_model_batch_command_ids[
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
    return program_offset == ARRAY_MODEL_COMMAND_COUNT &&
           program_offset == ARRAY_MODEL_BATCH_COMMAND_ID_COUNT
               ? 0
               : -1;
}

int main(void)
{
    const array_model_binding_t *input = &array_model_inputs[0];
    const array_model_binding_t *output = &array_model_outputs[0];
    npu_config_t config;
    uint32_t row;
    uint32_t column;

    if (ARRAY_MODEL_BASE_MUL_ROWS != EXPECT_BASE_ROWS ||
        ARRAY_MODEL_BASE_MUL_COLS != EXPECT_BASE_COLS ||
        ARRAY_MODEL_INPUT_COUNT != 1u ||
        ARRAY_MODEL_OUTPUT_COUNT != 1u ||
        input->bytes != TEST_INPUT_ELEMENTS ||
        output->bytes != TEST_OUTPUT_ELEMENTS ||
        input->ddr_addr + input->bytes > sizeof(test_memory) ||
        output->ddr_addr + output->bytes > sizeof(test_memory) ||
        ARRAY_MODEL_WEIGHT_BASE_DDR + ARRAY_MODEL_WEIGHT_BYTES >
            sizeof(test_memory)) {
        return 1;
    }

    (void)memset(test_l1, 0, sizeof(test_l1));
    (void)memset(test_memory, 0, sizeof(test_memory));
    (void)memcpy(
        &test_memory[ARRAY_MODEL_WEIGHT_BASE_DDR],
        array_model_weights,
        ARRAY_MODEL_WEIGHT_BYTES);
    for (row = 0u; row < TEST_ROWS; row++) {
        uint32_t reduction;

        for (reduction = 0u;
             reduction < TEST_REDUCTION;
             reduction++) {
            uint32_t index = row * TEST_REDUCTION + reduction;

            test_memory[input->ddr_addr + index] =
                (uint8_t)input_value(row, reduction);
        }
    }

    npu_config_reference(&config);
    config.l1_bytes = ARRAY_MODEL_L1_BYTES;
    config.l1_banks = ARRAY_MODEL_L1_BANKS;
    config.mt = ARRAY_MODEL_MT;
    config.kt = ARRAY_MODEL_KT;
    config.nt = ARRAY_MODEL_NT;
    config.task_entries = ARRAY_MODEL_TASK_ENTRIES;
    if (npu_model_init(
            &test_model,
            &config,
            test_l1,
            sizeof(test_l1),
            test_memory,
            sizeof(test_memory)) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &test_model,
            array_model_config.gaddr_bases,
            array_model_config.m_axi_addr_base,
            array_model_config.m_axi_addr_limit) !=
            NPU_STATUS_SUCCESS ||
        run_command_batches() != 0) {
        return 1;
    }

    for (row = 0u; row < TEST_ROWS; row++) {
        for (column = 0u; column < TEST_COLUMNS; column++) {
            uint32_t index = row * TEST_COLUMNS + column;
            int8_t expected = expected_value(row, column);
            int8_t actual =
                (int8_t)test_memory[output->ddr_addr + index];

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
