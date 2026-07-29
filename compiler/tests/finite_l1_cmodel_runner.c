#include "npu_cmodel.h"
#include "segment_model.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define TEST_ROWS 64u
#define TEST_COLUMNS 256u
#define TEST_ELEMENTS (TEST_ROWS * TEST_COLUMNS)

static uint8_t test_l1[SEGMENT_MODEL_L1_BYTES];
static uint8_t test_ddr[SEGMENT_MODEL_SYSTEM_MEMORY_BYTES];
static npu_model_t test_model;

static int run_command_batches(void)
{
    uint32_t batch_index;
    uint32_t program_offset = 0u;

    for (batch_index = 0u;
         batch_index < SEGMENT_MODEL_COMMAND_BATCH_COUNT;
         batch_index++) {
        const segment_model_command_batch_t *batch =
            &segment_model_command_batches[batch_index];
        uint32_t command_index;

        if (batch->command_count == 0u ||
            batch->command_count > SEGMENT_MODEL_TASK_ENTRIES ||
            batch->command_id_offset != program_offset ||
            program_offset > SEGMENT_MODEL_COMMAND_COUNT ||
            batch->command_count >
                SEGMENT_MODEL_COMMAND_COUNT - program_offset ||
            program_offset > SEGMENT_MODEL_BATCH_COMMAND_ID_COUNT ||
            batch->command_count >
                SEGMENT_MODEL_BATCH_COMMAND_ID_COUNT - program_offset) {
            return -1;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            const segment_model_cmd128_t *command;
            npu_cmd_t decoded;
            uint32_t command_offset = program_offset + command_index;
            uint16_t command_id = segment_model_batch_command_ids[
                command_offset];

            command = &segment_model_commands[command_offset];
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
            npu_task_result_t result;
            uint16_t command_id = segment_model_batch_command_ids[
                batch->command_id_offset + command_index];

            if (npu_model_query(
                    &test_model, command_id, 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                return -1;
            }
        }
        program_offset += batch->command_count;
    }
    return program_offset == SEGMENT_MODEL_COMMAND_COUNT &&
           program_offset == SEGMENT_MODEL_BATCH_COMMAND_ID_COUNT
               ? 0
               : -1;
}

int main(void)
{
    const segment_model_binding_t *input = &segment_model_inputs[0];
    const segment_model_binding_t *output = &segment_model_outputs[0];
    npu_config_t config;
    uint32_t index;

    if (SEGMENT_MODEL_INPUT_COUNT != 1u ||
        SEGMENT_MODEL_OUTPUT_COUNT != 1u ||
        input->bytes != TEST_ELEMENTS ||
        output->bytes != TEST_ELEMENTS ||
        input->ddr_addr + input->bytes > sizeof(test_ddr) ||
        output->ddr_addr + output->bytes > sizeof(test_ddr) ||
        SEGMENT_MODEL_WEIGHT_BASE_DDR + SEGMENT_MODEL_WEIGHT_BYTES >
            sizeof(test_ddr)) {
        return 1;
    }

    (void)memset(test_l1, 0, sizeof(test_l1));
    (void)memset(test_ddr, 0, sizeof(test_ddr));
    (void)memcpy(
        &test_ddr[SEGMENT_MODEL_WEIGHT_BASE_DDR],
        segment_model_weights,
        SEGMENT_MODEL_WEIGHT_BYTES);
    for (index = 0u; index < TEST_ELEMENTS; index++) {
        int8_t value = (int8_t)((int32_t)(index % 17u) - 8);

        test_ddr[input->ddr_addr + index] = (uint8_t)value;
    }

    npu_config_reference(&config);
    config.l1_bytes = SEGMENT_MODEL_L1_BYTES;
    config.l1_banks = SEGMENT_MODEL_L1_BANKS;
    config.mt = SEGMENT_MODEL_MT;
    config.kt = SEGMENT_MODEL_KT;
    config.nt = SEGMENT_MODEL_NT;
    config.task_entries = SEGMENT_MODEL_TASK_ENTRIES;
    if (npu_model_init(
            &test_model,
            &config,
            test_l1,
            sizeof(test_l1),
            test_ddr,
            sizeof(test_ddr)) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &test_model,
            segment_model_config.gaddr_bases,
            segment_model_config.m_axi_addr_base,
            segment_model_config.m_axi_addr_limit) != NPU_STATUS_SUCCESS) {
        return 1;
    }

    if (run_command_batches() != 0) {
        return 1;
    }

    for (index = 0u; index < TEST_ELEMENTS; index++) {
        int8_t input_value =
            (int8_t)test_ddr[input->ddr_addr + index];
        int8_t expected = input_value > 0 ? input_value : 0;
        int8_t actual =
            (int8_t)test_ddr[output->ddr_addr + index];

        if (actual != expected) {
            (void)fprintf(
                stderr,
                "element %u: input=%d expected=%d actual=%d\n",
                index,
                (int)input_value,
                (int)expected,
                (int)actual);
            return 1;
        }
    }
    return 0;
}
