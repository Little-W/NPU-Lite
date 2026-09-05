#include "mul_model.h"
#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef TEST_INPUT_BITS
#error "TEST_INPUT_BITS must be defined"
#endif

#if TEST_INPUT_BITS != 4 && TEST_INPUT_BITS != 8 && TEST_INPUT_BITS != 16
#error "TEST_INPUT_BITS must be 4, 8 or 16"
#endif

#define TEST_ELEMENTS 16u
#define TEST_INPUT_BYTES (TEST_ELEMENTS * TEST_INPUT_BITS / 8u)
#define TEST_OUTPUT_BYTES (TEST_ELEMENTS * 4u)

static uint8_t test_l1[MUL_MODEL_L1_BYTES];
static uint8_t test_memory[MUL_MODEL_SYSTEM_MEMORY_BYTES];
static npu_model_t test_model;

#if TEST_INPUT_BITS == 4
static const int8_t test_left[TEST_ELEMENTS] = {
    -8, 7, -6, 5, -4, 3, -2, 1,
    6, -7, 4, -5, 2, -3, 7, -8,
};

static const int8_t test_right[TEST_ELEMENTS] = {
    -8, -7, 6, -5, 4, -3, 2, -1,
    -6, 7, -4, 5, -2, 3, -7, 7,
};
#elif TEST_INPUT_BITS == 8
static const int8_t test_left[TEST_ELEMENTS] = {
    -128, 127, -100, 99, -64, 63, -7, 11,
    42, -55, 80, -90, 3, -4, 120, -121,
};

static const int8_t test_right[TEST_ELEMENTS] = {
    -128, -127, 100, -99, 64, -63, 9, -13,
    -42, 55, -80, 90, -5, 6, -120, 121,
};
#else
static const int16_t test_left[TEST_ELEMENTS] = {
    30000, -32768, 25000, -24576,
    16384, -16000, 12345, -23456,
    32767, -30000, 22222, -11111,
    4096, -8192, 1024, -2048,
};

static const int16_t test_right[TEST_ELEMENTS] = {
    30000, -32768, -25000, 24576,
    -16384, 16000, -12345, 23456,
    -32768, 30000, -22222, 11111,
    -4096, 8192, -1024, 2048,
};

static void store_i16(uint8_t *destination, int16_t value)
{
    uint16_t bits = (uint16_t)value;

    destination[0] = (uint8_t)bits;
    destination[1] = (uint8_t)(bits >> 8);
}
#endif

static int32_t load_i32(const uint8_t *source)
{
    uint32_t bits = (uint32_t)source[0] |
                    ((uint32_t)source[1] << 8) |
                    ((uint32_t)source[2] << 16) |
                    ((uint32_t)source[3] << 24);

    return (int32_t)bits;
}

static int32_t expected_product(uint32_t index)
{
#if TEST_INPUT_BITS == 4 || TEST_INPUT_BITS == 8
    return (int32_t)test_left[index] *
           (int32_t)test_right[index];
#else
    return (int32_t)test_left[index] *
           (int32_t)test_right[index];
#endif
}

static void populate_input(
    const mul_model_binding_t *left,
    const mul_model_binding_t *right)
{
    uint32_t index;

    for (index = 0u; index < TEST_ELEMENTS; index++) {
#if TEST_INPUT_BITS == 4
        uint32_t shift = (index & 1u) * 4u;
        uint32_t byte = index / 2u;

        test_memory[left->ddr_addr + byte] |=
            (uint8_t)(((uint8_t)test_left[index] & 0x0fu) << shift);
        test_memory[right->ddr_addr + byte] |=
            (uint8_t)(((uint8_t)test_right[index] & 0x0fu) << shift);
#elif TEST_INPUT_BITS == 8
        test_memory[left->ddr_addr + index] =
            (uint8_t)test_left[index];
        test_memory[right->ddr_addr + index] =
            (uint8_t)test_right[index];
#else
        store_i16(
            &test_memory[left->ddr_addr + index * 2u],
            test_left[index]);
        store_i16(
            &test_memory[right->ddr_addr + index * 2u],
            test_right[index]);
#endif
    }
}

static int run_command_batches(void)
{
    uint32_t batch_index;
    uint32_t program_offset = 0u;

    for (batch_index = 0u;
         batch_index < MUL_MODEL_COMMAND_BATCH_COUNT;
         batch_index++) {
        const mul_model_command_batch_t *batch =
            &mul_model_command_batches[batch_index];
        uint32_t command_index;

        if (batch->command_count == 0u ||
            batch->command_count > MUL_MODEL_TASK_ENTRIES ||
            batch->command_id_offset != program_offset ||
            program_offset > MUL_MODEL_COMMAND_COUNT ||
            batch->command_count >
                MUL_MODEL_COMMAND_COUNT - program_offset ||
            program_offset > MUL_MODEL_BATCH_COMMAND_ID_COUNT ||
            batch->command_count >
                MUL_MODEL_BATCH_COMMAND_ID_COUNT - program_offset) {
            return -1;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            uint32_t command_offset =
                program_offset + command_index;
            const mul_model_cmd128_t *command =
                &mul_model_commands[command_offset];
            uint16_t command_id =
                mul_model_batch_command_ids[command_offset];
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
        if (npu_model_run(&test_model, UINT64_C(1000000)) !=
            NPU_STATUS_SUCCESS) {
            return -1;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            uint16_t command_id = mul_model_batch_command_ids[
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
    return program_offset == MUL_MODEL_COMMAND_COUNT &&
           program_offset == MUL_MODEL_BATCH_COMMAND_ID_COUNT
               ? 0
               : -1;
}

int main(void)
{
    const mul_model_binding_t *left = &mul_model_inputs[0];
    const mul_model_binding_t *right = &mul_model_inputs[1];
    const mul_model_binding_t *output = &mul_model_outputs[0];
    npu_config_t config;
    uint32_t wide_product_count = 0u;
    uint32_t index;

    if (MUL_MODEL_INPUT_COUNT != 2u ||
        MUL_MODEL_OUTPUT_COUNT != 1u ||
        left->bytes != TEST_INPUT_BYTES ||
        right->bytes != TEST_INPUT_BYTES ||
        output->bytes != TEST_OUTPUT_BYTES ||
        left->ddr_addr + left->bytes > sizeof(test_memory) ||
        right->ddr_addr + right->bytes > sizeof(test_memory) ||
        output->ddr_addr + output->bytes > sizeof(test_memory) ||
        MUL_MODEL_WEIGHT_BASE_DDR + MUL_MODEL_WEIGHT_BYTES >
            sizeof(test_memory)) {
        return 1;
    }

    (void)memset(test_l1, 0, sizeof(test_l1));
    (void)memset(test_memory, 0, sizeof(test_memory));
    (void)memcpy(
        &test_memory[MUL_MODEL_WEIGHT_BASE_DDR],
        mul_model_weights,
        MUL_MODEL_WEIGHT_BYTES);
    populate_input(left, right);

    npu_config_reference(&config);
    config.l1_bytes = MUL_MODEL_L1_BYTES;
    config.l1_banks = MUL_MODEL_L1_BANKS;
    config.mt = MUL_MODEL_MT;
    config.kt = MUL_MODEL_KT;
    config.nt = MUL_MODEL_NT;
    config.task_entries = MUL_MODEL_TASK_ENTRIES;
    if (npu_model_init(
            &test_model,
            &config,
            test_l1,
            sizeof(test_l1),
            test_memory,
            sizeof(test_memory)) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &test_model,
            mul_model_config.gaddr_bases,
            mul_model_config.m_axi_addr_base,
            mul_model_config.m_axi_addr_limit) !=
            NPU_STATUS_SUCCESS ||
        run_command_batches() != 0) {
        return 1;
    }

    for (index = 0u; index < TEST_ELEMENTS; index++) {
        int32_t expected = expected_product(index);
        int32_t actual = load_i32(
            &test_memory[output->ddr_addr + index * 4u]);

#if TEST_INPUT_BITS == 4
        if (expected < -8 || expected > 7) {
#elif TEST_INPUT_BITS == 8
        if (expected < INT8_MIN || expected > INT8_MAX) {
#else
        if (expected < INT16_MIN || expected > INT16_MAX) {
#endif
            wide_product_count++;
        }
        if (actual != expected) {
            (void)fprintf(
                stderr,
                "INT%u output[%u]: expected=%" PRId32
                " actual=%" PRId32 "\n",
                TEST_INPUT_BITS,
                index,
                expected,
                actual);
            return 1;
        }
    }
    if (wide_product_count == 0u) {
        (void)fprintf(
            stderr,
            "INT%u test data did not exercise widened products\n",
            TEST_INPUT_BITS);
        return 1;
    }

    (void)printf(
        "INT%u widening Mul: %u/%u INT32 products correct; "
        "first=%" PRId32 "\n",
        TEST_INPUT_BITS,
        TEST_ELEMENTS,
        TEST_ELEMENTS,
        load_i32(&test_memory[output->ddr_addr]));
    return 0;
}
