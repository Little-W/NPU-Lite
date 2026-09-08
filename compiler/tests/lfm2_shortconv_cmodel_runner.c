#include "shortconv_model.h"
#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define TEST_TILES 4u
#define TEST_ROWS 3u
#define TEST_WIDTH 256u

static uint8_t test_l1[SHORTCONV_MODEL_L1_BYTES];
static uint8_t test_memory[SHORTCONV_MODEL_SYSTEM_MEMORY_BYTES];
static uint8_t expected_conv[TEST_TILES * TEST_WIDTH * 4u];
static npu_model_t test_model;

static const shortconv_model_binding_t *find_binding(
    const shortconv_model_binding_t *bindings,
    uint32_t count,
    const char *name)
{
    uint32_t index;

    for (index = 0u; index < count; index++) {
        if (strcmp(bindings[index].name, name) == 0) {
            return &bindings[index];
        }
    }
    return NULL;
}

static void store_i32(uint8_t *destination, int32_t value)
{
    uint32_t bits = (uint32_t)value;

    destination[0] = (uint8_t)bits;
    destination[1] = (uint8_t)(bits >> 8);
    destination[2] = (uint8_t)(bits >> 16);
    destination[3] = (uint8_t)(bits >> 24);
}

static uint32_t load_u32(const uint8_t *source)
{
    return (uint32_t)source[0] |
           ((uint32_t)source[1] << 8) |
           ((uint32_t)source[2] << 16) |
           ((uint32_t)source[3] << 24);
}

static uint32_t float_bits(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static int run_command_batches(void)
{
    uint32_t batch_index;
    uint32_t program_offset = 0u;

    for (batch_index = 0u;
         batch_index < SHORTCONV_MODEL_COMMAND_BATCH_COUNT;
         batch_index++) {
        const shortconv_model_command_batch_t *batch =
            &shortconv_model_command_batches[batch_index];
        uint32_t command_index;

        if (batch->command_count == 0u ||
            batch->command_count > SHORTCONV_MODEL_TASK_ENTRIES ||
            batch->command_id_offset != program_offset ||
            program_offset > SHORTCONV_MODEL_COMMAND_COUNT ||
            batch->command_count >
                SHORTCONV_MODEL_COMMAND_COUNT - program_offset) {
            return -1;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            uint32_t command_offset = program_offset + command_index;
            const shortconv_model_cmd128_t *command =
                &shortconv_model_commands[command_offset];
            uint16_t command_id =
                shortconv_model_batch_command_ids[command_offset];
            npu_cmd_t decoded;

            if (npu_cmd_decode(command->low, command->high, &decoded) !=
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
            uint16_t command_id = shortconv_model_batch_command_ids[
                batch->command_id_offset + command_index];
            npu_task_result_t result;

            if (npu_model_query(&test_model, command_id, 1, &result) !=
                    NPU_STATUS_SUCCESS ||
                result.status != NPU_STATUS_SUCCESS) {
                return -1;
            }
        }
        program_offset += batch->command_count;
    }
    return program_offset == SHORTCONV_MODEL_COMMAND_COUNT ? 0 : -1;
}

static void populate_inputs(
    const shortconv_model_binding_t *state,
    const shortconv_model_binding_t *b_gate,
    const shortconv_model_binding_t *c_gate,
    const shortconv_model_binding_t *x_gate)
{
    uint32_t tile;
    uint32_t row;
    uint32_t column;

    for (tile = 0u; tile < TEST_TILES; tile++) {
        for (row = 0u; row < TEST_ROWS; row++) {
            for (column = 0u; column < TEST_WIDTH; column++) {
                int32_t value = (int32_t)(
                    (row == 0u ? 100u : row == 1u ? 10u : 20u) +
                    tile + column % 16u);
                uint32_t element =
                    (tile * TEST_ROWS + row) * TEST_WIDTH + column;
                store_i32(
                    &test_memory[state->ddr_addr + element * 4u], value);
            }
        }
        for (column = 0u; column < TEST_WIDTH; column++) {
            int8_t value = (int8_t)(30u + tile + column % 16u);
            uint32_t element = tile * TEST_WIDTH + column;
            test_memory[b_gate->ddr_addr + element] = 1u;
            test_memory[c_gate->ddr_addr + element] = 1u;
            test_memory[x_gate->ddr_addr + element] = (uint8_t)value;
        }
    }
}

int main(int argc, char **argv)
{
    const shortconv_model_binding_t *state = find_binding(
        shortconv_model_inputs, SHORTCONV_MODEL_INPUT_COUNT, "state");
    const shortconv_model_binding_t *b_gate = find_binding(
        shortconv_model_inputs, SHORTCONV_MODEL_INPUT_COUNT, "b_gate");
    const shortconv_model_binding_t *c_gate = find_binding(
        shortconv_model_inputs, SHORTCONV_MODEL_INPUT_COUNT, "c_gate");
    const shortconv_model_binding_t *x_gate = find_binding(
        shortconv_model_inputs, SHORTCONV_MODEL_INPUT_COUNT, "x_gate");
    const shortconv_model_binding_t *next_state = find_binding(
        shortconv_model_outputs,
        SHORTCONV_MODEL_OUTPUT_COUNT,
        "next_state");
    const shortconv_model_binding_t *conv_fp32 = find_binding(
        shortconv_model_outputs,
        SHORTCONV_MODEL_OUTPUT_COUNT,
        "conv_fp32");
    const shortconv_model_binding_t *output_int8 = find_binding(
        shortconv_model_outputs,
        SHORTCONV_MODEL_OUTPUT_COUNT,
        "output_int8");
    npu_config_t config;
    uint32_t tile;
    uint32_t row;
    uint32_t column;

    if (argc < 1 || argc > 2) {
        return 1;
    }
    if (argc == 2) {
        FILE *stream = fopen(argv[1], "rb");
        int extra;

        if (stream == NULL ||
            fread(expected_conv, 1u, sizeof(expected_conv), stream) !=
                sizeof(expected_conv)) {
            if (stream != NULL) {
                fclose(stream);
            }
            return 1;
        }
        extra = fgetc(stream);
        fclose(stream);
        if (extra != EOF) {
            return 1;
        }
    }

    if (state == NULL || b_gate == NULL || c_gate == NULL ||
        x_gate == NULL || next_state == NULL ||
        conv_fp32 == NULL || output_int8 == NULL ||
        SHORTCONV_MODEL_WEIGHT_BASE_DDR + SHORTCONV_MODEL_WEIGHT_BYTES >
            sizeof(test_memory)) {
        return 1;
    }

    memset(test_l1, 0, sizeof(test_l1));
    memset(test_memory, 0, sizeof(test_memory));
    memcpy(
        &test_memory[SHORTCONV_MODEL_WEIGHT_BASE_DDR],
        shortconv_model_weights,
        SHORTCONV_MODEL_WEIGHT_BYTES);
    populate_inputs(state, b_gate, c_gate, x_gate);

    npu_config_reference(&config);
    config.l1_bytes = SHORTCONV_MODEL_L1_BYTES;
    config.l1_banks = SHORTCONV_MODEL_L1_BANKS;
    config.mt = SHORTCONV_MODEL_MT;
    config.kt = SHORTCONV_MODEL_KT;
    config.nt = SHORTCONV_MODEL_NT;
    config.task_entries = SHORTCONV_MODEL_TASK_ENTRIES;
    if (npu_model_init(
            &test_model,
            &config,
            test_l1,
            sizeof(test_l1),
            test_memory,
            sizeof(test_memory)) != NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &test_model,
            shortconv_model_config.gaddr_bases,
            shortconv_model_config.m_axi_addr_base,
            shortconv_model_config.m_axi_addr_limit) != NPU_STATUS_SUCCESS ||
        run_command_batches() != 0) {
        return 1;
    }

    for (tile = 0u; tile < TEST_TILES; tile++) {
        for (row = 0u; row < TEST_ROWS; row++) {
            for (column = 0u; column < TEST_WIDTH; column++) {
                int32_t expected = (int32_t)(
                    (row == 0u ? 10u : row == 1u ? 20u : 30u) +
                    tile + column % 16u);
                uint32_t element =
                    (tile * TEST_ROWS + row) * TEST_WIDTH + column;
                int32_t actual = (int32_t)load_u32(
                    &test_memory[next_state->ddr_addr + element * 4u]);
                if (actual != expected) {
                    fprintf(
                        stderr,
                        "state[%" PRIu32 "][%" PRIu32 "][%" PRIu32
                        "]: expected=%" PRId32 " actual=%" PRId32 "\n",
                        tile,
                        row,
                        column,
                        expected,
                        actual);
                    return 1;
                }
            }
        }
        for (column = 0u; column < TEST_WIDTH; column++) {
            int32_t expected = (int32_t)(
                20u + 2u * tile + 2u * (column % 16u));
            uint32_t element = tile * TEST_WIDTH + column;
            uint32_t expected_bits = argc == 2
                ? load_u32(&expected_conv[element * 4u])
                : float_bits((float)expected);
            uint32_t actual_bits = load_u32(
                &test_memory[conv_fp32->ddr_addr + element * 4u]);
            int8_t quantized = (int8_t)test_memory[
                output_int8->ddr_addr + element];

            if (actual_bits != expected_bits ||
                (argc == 1 && quantized != (int8_t)(expected / 2))) {
                fprintf(
                    stderr,
                    "conv[%" PRIu32 "][%" PRIu32 "]: expected_bits=0x%08"
                    PRIx32 " actual_bits=0x%08" PRIx32 " quant=%" PRId8
                    "\n",
                    tile,
                    column,
                    expected_bits,
                    actual_bits,
                    quantized);
                return 1;
            }
        }
    }

    printf(
        argc == 2
            ? "LFM2 real ShortConv core: %u/%u channels correct; commands=%u "
              "cycles=%" PRIu64 "\n"
            : "LFM2 full ShortConv core: %u/%u channels correct; commands=%u "
              "cycles=%" PRIu64 "\n",
        TEST_TILES * TEST_WIDTH,
        TEST_TILES * TEST_WIDTH,
        SHORTCONV_MODEL_COMMAND_COUNT,
        test_model.cycle);
    return 0;
}
