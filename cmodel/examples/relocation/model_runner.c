#include "cmodel_driver_backend.h"
#include "model_model.h"
#include "npu_driver.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define TEST_DDR_BYTES (2u * 1024u * 1024u)

static uint8_t test_l1[NPU_REF_L1_BYTES];
static uint8_t test_ddr[TEST_DDR_BYTES];
static npu_example_cmodel_backend_t backend;

static int command_for_id(uint16_t command_id,
                          npu_drv_cmd128_t *command)
{
    uint32_t index;

    for (index = 0u; index < MODEL_MODEL_COMMAND_COUNT; index++) {
        npu_drv_cmd_fields_t fields;

        command->lo = model_model_commands[index].low;
        command->hi = model_model_commands[index].high;
        if (npu_drv_cmd128_decode(command, &fields) != NPU_DRV_OK) {
            return -1;
        }
        if (fields.command_id == command_id) {
            return 0;
        }
    }
    return -1;
}

static int run_batches(npu_driver_t *driver)
{
    uint32_t batch;

    for (batch = 0u;
         batch < MODEL_MODEL_COMMAND_BATCH_COUNT;
         batch++) {
        const model_model_command_batch_t *metadata =
            &model_model_command_batches[batch];
        npu_drv_cmd128_t
            commands[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
        npu_drv_submit_result_t
            results[NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
        npu_drv_submit_batch_result_t summary;
        uint32_t index;

        if (metadata->command_count == 0u ||
            metadata->command_count >
                NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {
            return -1;
        }
        for (index = 0u;
             index < metadata->command_count;
             index++) {
            uint16_t command_id = model_model_batch_command_ids[
                metadata->command_id_offset + index];
            if (command_for_id(command_id, &commands[index]) != 0) {
                return -1;
            }
        }
        if (npu_drv_submit_batch(
                driver,
                commands,
                metadata->command_count,
                results,
                &summary) != NPU_DRV_OK ||
            summary.responses_received != metadata->command_count) {
            return -1;
        }
        for (index = 0u;
             index < metadata->command_count;
             index++) {
            uint16_t command_id = model_model_batch_command_ids[
                metadata->command_id_offset + index];
            npu_drv_task_status_t status;

            if (results[index].status != NPU_DRV_OK ||
                npu_drv_wait_task(
                    driver, command_id, 1000000u, &status) !=
                    NPU_DRV_OK ||
                status.status != NPU_DRV_OK ||
                npu_drv_ack_task_wait(
                    driver, command_id, 1000000u) != NPU_DRV_OK) {
                return -1;
            }
        }
    }
    return 0;
}

static uint64_t command_hash(void)
{
    uint64_t hash = UINT64_C(1469598103934665603);
    uint32_t command;

    for (command = 0u; command < MODEL_MODEL_COMMAND_COUNT; command++) {
        uint64_t words[2] = {
            model_model_commands[command].low,
            model_model_commands[command].high
        };
        uint32_t word;

        for (word = 0u; word < 2u; word++) {
            uint32_t byte;

            for (byte = 0u; byte < 8u; byte++) {
                hash ^= (uint8_t)(words[word] >> (byte * 8u));
                hash *= UINT64_C(1099511628211);
            }
        }
    }
    return hash;
}

int main(void)
{
    static const int8_t input[8] = {
        1, -2, 3, -4, 5, -6, 7, -8
    };
    static const int8_t expected[8] = {
        11, 18, -27, 36, 55, -66, 77, -88
    };
    const model_model_binding_t *input_binding =
        &model_model_inputs[0];
    const model_model_binding_t *output_binding =
        &model_model_outputs[0];
    npu_drv_platform_ops_t operations;
    npu_driver_t driver;
    uint64_t fence_result;
    uint32_t index;

    if (MODEL_MODEL_INPUT_COUNT != 1u ||
        MODEL_MODEL_OUTPUT_COUNT != 1u ||
        MODEL_MODEL_WEIGHT_BASE_DDR + MODEL_MODEL_WEIGHT_BYTES >
            TEST_DDR_BYTES ||
        input_binding->ddr_addr + input_binding->bytes >
            TEST_DDR_BYTES ||
        output_binding->ddr_addr + output_binding->bytes >
            TEST_DDR_BYTES) {
        return 1;
    }
    (void)memset(test_l1, 0, sizeof(test_l1));
    (void)memset(test_ddr, 0, sizeof(test_ddr));
    (void)memcpy(
        &test_ddr[MODEL_MODEL_WEIGHT_BASE_DDR],
        model_model_weights,
        MODEL_MODEL_WEIGHT_BYTES);
    (void)memcpy(
        &test_ddr[input_binding->ddr_addr],
        input,
        sizeof(input));
    if (npu_example_cmodel_backend_init(
            &backend,
            test_l1,
            sizeof(test_l1),
            test_ddr,
            sizeof(test_ddr)) != 0) {
        return 1;
    }
    operations = npu_example_cmodel_backend_operations(&backend);
    if (npu_drv_init(&driver, &operations) != NPU_DRV_OK ||
        npu_example_cmodel_configure_global_addresses(
            &driver,
            model_model_config.gaddr_bases,
            model_model_config.gaddr_region_bytes,
            model_model_config.m_axi_addr_base,
            model_model_config.m_axi_addr_limit) != 0 ||
        run_batches(&driver) != 0 ||
        npu_drv_fence(&driver, 1000000u, &fence_result) != NPU_DRV_OK ||
        fence_result != 0u) {
        return 1;
    }
    for (index = 0u; index < 8u; index++) {
        if ((int8_t)test_ddr[
                output_binding->ddr_addr + index] != expected[index]) {
            return 1;
        }
    }
    (void)printf(
        "PASS command_hash=%016llx output=",
        (unsigned long long)command_hash());
    for (index = 0u; index < 8u; index++) {
        (void)printf(
            "%s%d",
            index == 0u ? "" : ",",
            (int)(int8_t)test_ddr[
                output_binding->ddr_addr + index]);
    }
    (void)printf("\n");
    return 0;
}
