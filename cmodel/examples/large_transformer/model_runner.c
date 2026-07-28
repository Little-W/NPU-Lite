#include "cmodel_driver_backend.h"
#include "large_transformer_fixture.h"
#include "model_model.h"
#include "npu_driver.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEL_DDR_BYTES (2u * 1024u * 1024u)
#define MODEL_L1_BYTES NPU_REF_L1_BYTES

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

static uint64_t fnv1a64(const int8_t *values, uint32_t count)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    uint32_t index;

    for (index = 0u; index < count; index++) {
        hash ^= (uint8_t)values[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int validate_program_layout(void)
{
    uint8_t command_seen[MODEL_MODEL_COMMAND_COUNT];
    uint8_t batch_seen[MODEL_MODEL_COMMAND_COUNT];
    uint32_t expected_offset = 0u;
    uint32_t index;
    uint32_t batch;

    if (MODEL_MODEL_COMMAND_COUNT == 0u ||
        MODEL_MODEL_COMMAND_COUNT > 1024u ||
        MODEL_MODEL_COMMAND_BATCH_COUNT == 0u ||
        MODEL_MODEL_BATCH_COMMAND_ID_COUNT !=
            MODEL_MODEL_COMMAND_COUNT) {
        return -1;
    }
    (void)memset(command_seen, 0, sizeof(command_seen));
    (void)memset(batch_seen, 0, sizeof(batch_seen));
    for (index = 0u; index < MODEL_MODEL_COMMAND_COUNT; index++) {
        npu_drv_cmd128_t command;
        npu_drv_cmd_fields_t fields;

        command.lo = model_model_commands[index].low;
        command.hi = model_model_commands[index].high;
        if (npu_drv_cmd128_decode(&command, &fields) != NPU_DRV_OK ||
            fields.command_id >= MODEL_MODEL_COMMAND_COUNT ||
            command_seen[fields.command_id] != 0u) {
            return -1;
        }
        command_seen[fields.command_id] = 1u;
    }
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
        for (index = 0u; index < count; index++) {
            uint16_t command_id =
                model_model_batch_command_ids[offset + index];

            if (command_id >= MODEL_MODEL_COMMAND_COUNT ||
                batch_seen[command_id] != 0u) {
                return -1;
            }
            batch_seen[command_id] = 1u;
        }
        expected_offset += count;
    }
    if (expected_offset != MODEL_MODEL_BATCH_COMMAND_ID_COUNT) {
        return -1;
    }
    for (index = 0u; index < MODEL_MODEL_COMMAND_COUNT; index++) {
        if (command_seen[index] == 0u || batch_seen[index] == 0u) {
            return -1;
        }
    }
    return 0;
}

static int command_for_id(uint16_t command_id, npu_drv_cmd128_t *command)
{
    uint32_t index;

    if (command == (npu_drv_cmd128_t *)0) {
        return -1;
    }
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
    if (input->dtype != NPU_DRV_DTYPE_INT8 ||
        input->rank != 3u ||
        input->shape[0] != 1u ||
        input->shape[1] != LT_TOKENS ||
        input->shape[2] != LT_WIDTH ||
        input->bytes != LT_INPUT_ELEMENTS ||
        !address_span_valid(input->ddr_addr, input->bytes)) {
        return -1;
    }
    (void)memset(model_l1, 0, sizeof(model_l1));
    (void)memset(model_ddr, 0, sizeof(model_ddr));
    (void)memcpy(
        &model_ddr[MODEL_MODEL_WEIGHT_BASE_DDR],
        model_model_weights,
        (size_t)MODEL_MODEL_WEIGHT_BYTES);
    (void)memcpy(
        &model_ddr[input->ddr_addr],
        lt_input_int8,
        LT_INPUT_ELEMENTS);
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
        uint16_t command_id =
            model_model_batch_command_ids[
                begin + (uint32_t)index];
        if (command_for_id(command_id, &commands[index]) != 0) {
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

        if (binding->dtype != NPU_DRV_DTYPE_INT8 ||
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

static void print_i8_prefix(const char *name,
                            const int8_t *values,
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
    if (binding->dtype != NPU_DRV_DTYPE_INT8 ||
        binding->rank != 3u ||
        binding->shape[0] != 1u ||
        binding->shape[1] != LT_TOKENS ||
        binding->shape[2] != expected_last_dimension ||
        binding->bytes != lt_output_elements[index] ||
        !address_span_valid(binding->ddr_addr, binding->bytes)) {
        return -1;
    }
    return 0;
}

static int compare_output(uint32_t output,
                          output_metrics_t *metrics)
{
    const model_model_binding_t *binding;
    const int8_t *actual;
    const int8_t *expected;
    uint8_t expected_seen[256];
    uint8_t actual_seen[256];
    uint32_t elements;
    uint32_t index;

    if (metrics == (output_metrics_t *)0 ||
        validate_binding(output) != 0) {
        return -1;
    }
    binding = &model_model_outputs[output];
    actual = (const int8_t *)&model_ddr[binding->ddr_addr];
    expected = lt_expected_output[output];
    elements = lt_output_elements[output];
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
            (uint32_t)((int32_t)expected[index] + 128)] = 1u;
        actual_seen[(uint32_t)(value + 128)] = 1u;
        metrics->expected_energy +=
            (uint64_t)((int32_t)expected[index] *
                       (int32_t)expected[index]);
        metrics->actual_energy +=
            (uint64_t)(value * value);
        metrics->saturation_count +=
            value == -128 || value == 127 ? 1u : 0u;
        if (value < metrics->minimum) {
            metrics->minimum = value;
        }
        if (value > metrics->maximum) {
            metrics->maximum = value;
        }
    }
    for (index = 0u; index < 256u; index++) {
        metrics->expected_unique += expected_seen[index] != 0u ? 1u : 0u;
        metrics->actual_unique += actual_seen[index] != 0u ? 1u : 0u;
    }
    metrics->expected_hash = fnv1a64(expected, elements);
    metrics->actual_hash = fnv1a64(actual, elements);
    print_i8_prefix("  Keras_INT8", expected, elements);
    print_i8_prefix("  CModel_INT8", actual, elements);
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
        "  \"command_batch_count\": %u,\n"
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
        (unsigned)MODEL_MODEL_COMMAND_BATCH_COUNT,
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
        "l1_bytes=%u ddr_bytes=%u\n",
        (unsigned)MODEL_MODEL_COMMAND_COUNT,
        (unsigned)MODEL_MODEL_COMMAND_BATCH_COUNT,
        (unsigned)MODEL_MODEL_WEIGHT_BYTES,
        (unsigned)MODEL_L1_BYTES,
        (unsigned)MODEL_DDR_BYTES);
    print_i8_prefix(
        "input_INT8", lt_input_int8, LT_INPUT_ELEMENTS);
    (void)printf(
        "input elements=%u hash=%016llx Q%u_scale=%.9f\n",
        (unsigned)LT_INPUT_ELEMENTS,
        (unsigned long long)fnv1a64(
            lt_input_int8, LT_INPUT_ELEMENTS),
        (unsigned)LT_FRACTION_BITS,
        1.0 / (double)(UINT32_C(1) << LT_FRACTION_BITS));

    CHECK(execute_model());
    for (output = 0u; output < LT_OUTPUT_COUNT; output++) {
        double mae;

        CHECK(compare_output(output, &metrics[output]));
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
            metrics[output].saturation_count != 0u) {
            passed = 0;
        }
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
    (void)printf(
        "LARGE_TRANSFORMER_E2E_%s result=%s\n",
        passed != 0 ? "PASS" : "FAIL",
        result_path == (const char *)0 ? "stdout_only" : result_path);
    return passed != 0 ? 0 : 1;
}
