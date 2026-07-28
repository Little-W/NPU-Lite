#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static float npu_dpi_f32_add(float lhs, float rhs)
{
    volatile float result = lhs + rhs;
    return result;
}

static float npu_dpi_f32_sub(float lhs, float rhs)
{
    volatile float result = lhs - rhs;
    return result;
}

static float npu_dpi_f32_mul(float lhs, float rhs)
{
    volatile float result = lhs * rhs;
    return result;
}

static float npu_dpi_f32_div(float lhs, float rhs)
{
    volatile float result = lhs / rhs;
    return result;
}

static int npu_dpi_round_nearest_even(float value)
{
    float magnitude = fabsf(value);
    float integer_part = floorf(magnitude);
    float fraction = npu_dpi_f32_sub(magnitude, integer_part);
    int rounded = (int)integer_part;

    if (fraction > 0.5f ||
        (fraction == 0.5f && (rounded & 1) != 0)) {
        rounded++;
    }
    return value < 0.0f ? -rounded : rounded;
}

static int npu_dpi_encode_int8(float value, float scale)
{
    int encoded =
        npu_dpi_round_nearest_even(npu_dpi_f32_div(value, scale));

    if (encoded < -128) {
        return -128;
    }
    if (encoded > 127) {
        return 127;
    }
    return encoded;
}

int npu_dpi_gru_update_lane(int z_q,
                            int r_q,
                            int candidate_x_q,
                            int candidate_h_q,
                            int h_previous_q,
                            int *h_current_q)
{
    float update_gate;
    float reset_gate;
    float candidate_argument;
    float candidate;
    float previous_state;
    float retained_state;
    float candidate_state;
    float current_state;

    if (h_current_q == (int *)0) {
        return -1;
    }
    update_gate = npu_dpi_f32_mul((float)z_q, 1.0f / 128.0f);
    reset_gate = npu_dpi_f32_mul((float)r_q, 1.0f / 128.0f);
    candidate_argument = npu_dpi_f32_add(
        (float)candidate_x_q,
        npu_dpi_f32_mul(reset_gate, (float)candidate_h_q));
    candidate_argument =
        npu_dpi_f32_mul(candidate_argument, 0.25f);
    candidate = tanhf(candidate_argument);
    previous_state = npu_dpi_f32_mul((float)h_previous_q, 0.25f);
    retained_state = npu_dpi_f32_mul(update_gate, previous_state);
    candidate_state = npu_dpi_f32_mul(
        npu_dpi_f32_sub(1.0f, update_gate), candidate);
    current_state =
        npu_dpi_f32_add(retained_state, candidate_state);
    *h_current_q = npu_dpi_encode_int8(current_state, 0.25f);
    return 0;
}

int npu_dpi_lstm_update_lane(int input_gate_q,
                             int forget_gate_q,
                             int candidate_q,
                             int output_gate_q,
                             int cell_previous_q,
                             int *cell_current_q,
                             int *hidden_current_q)
{
    float input_gate;
    float forget_gate;
    float candidate;
    float output_gate;
    float previous_cell;
    float retained_cell;
    float candidate_cell;
    float current_cell;
    float current_hidden;

    if (cell_current_q == (int *)0 ||
        hidden_current_q == (int *)0) {
        return -1;
    }
    input_gate =
        npu_dpi_f32_mul((float)input_gate_q, 1.0f / 128.0f);
    forget_gate =
        npu_dpi_f32_mul((float)forget_gate_q, 1.0f / 128.0f);
    candidate =
        npu_dpi_f32_mul((float)candidate_q, 1.0f / 128.0f);
    output_gate =
        npu_dpi_f32_mul((float)output_gate_q, 1.0f / 128.0f);
    previous_cell =
        npu_dpi_f32_mul((float)cell_previous_q, 0.25f);
    retained_cell = npu_dpi_f32_mul(forget_gate, previous_cell);
    candidate_cell = npu_dpi_f32_mul(input_gate, candidate);
    current_cell =
        npu_dpi_f32_add(retained_cell, candidate_cell);
    current_hidden =
        npu_dpi_f32_mul(output_gate, tanhf(current_cell));
    *cell_current_q = npu_dpi_encode_int8(current_cell, 0.25f);
    *hidden_current_q = npu_dpi_encode_int8(current_hidden, 0.25f);
    return 0;
}

#ifdef __cplusplus
}
#endif
