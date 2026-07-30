#include "tvm_static_model_static_aot.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>

enum {
    ROWS = 32,
    COLUMNS = 128,
    ELEMENTS = ROWS * COLUMNS
};

static float input_data[ELEMENTS];
static float output_data[ELEMENTS];
_Alignas(TVM_STATIC_MODEL_WORKSPACE_ALIGNMENT)
static uint8_t workspace[TVM_STATIC_MODEL_WORKSPACE_BYTES];

int main(void)
{
    npu_static_aot_tensor_t inputs[TVM_STATIC_MODEL_INPUT_COUNT];
    npu_static_aot_tensor_t outputs[TVM_STATIC_MODEL_OUTPUT_COUNT];
    uint32_t correct = 0u;
    uint32_t row;

    for (row = 0u; row < ROWS; ++row) {
        uint32_t column;
        for (column = 0u; column < COLUMNS; ++column) {
            int32_t pattern = (int32_t)((row * 17u + column * 13u) % 41u);
            input_data[row * COLUMNS + column] =
                ((float)pattern - 20.0f) * 0.125f;
        }
    }

    inputs[0].data = input_data;
    inputs[0].bytes = sizeof(input_data);
    outputs[0].data = output_data;
    outputs[0].bytes = sizeof(output_data);
    if (tvm_static_model_run(
            inputs,
            TVM_STATIC_MODEL_INPUT_COUNT,
            outputs,
            TVM_STATIC_MODEL_OUTPUT_COUNT,
            workspace,
            sizeof(workspace)) != 0) {
        (void)fprintf(stderr, "static model execution failed\n");
        return 1;
    }

    for (row = 0u; row < ROWS; ++row) {
        float maximum = input_data[row * COLUMNS];
        float exponential_sum = 0.0f;
        float square_sum = 0.0f;
        float probabilities[COLUMNS];
        uint32_t column;
        for (column = 1u; column < COLUMNS; ++column) {
            float value = input_data[row * COLUMNS + column];
            if (value > maximum) {
                maximum = value;
            }
        }
        for (column = 0u; column < COLUMNS; ++column) {
            float value = expf(
                input_data[row * COLUMNS + column] - maximum);
            probabilities[column] = value;
            exponential_sum += value;
        }
        for (column = 0u; column < COLUMNS; ++column) {
            probabilities[column] /= exponential_sum;
            square_sum += probabilities[column] * probabilities[column];
        }
        for (column = 0u; column < COLUMNS; ++column) {
            float weight = 0.5f + (float)column / 127.0f;
            float expected = probabilities[column] *
                (1.0f / sqrtf(square_sum / 128.0f + 1.0e-5f)) *
                weight;
            float actual = output_data[row * COLUMNS + column];
            if (fabsf(actual - expected) <= 2.0e-5f) {
                ++correct;
            }
        }
    }

    (void)printf(
        "%u/%u large CPU outputs correct\n",
        correct,
        (uint32_t)ELEMENTS);
    return correct == ELEMENTS ? 0 : 2;
}
