/*
 * Scalar DPI reference for the CPU portion of the compact TVM model tests.
 *
 * File format, all little-endian:
 *
 *   byte  0..7   magic "TVMCPU01"
 *   byte  8..39  eight uint32_t values:
 *                 model_kind, steps, hidden, npu_rows, npu_cols,
 *                 final_count, payload_i32_count, reserved
 *   byte 40..     payload_i32_count signed int32_t values
 *
 * model_kind values are 1=Transformer, 2=RNN, 3=GRU, 4=LSTM, and 5=CNN.
 * The NPU-output upload has npu_rows * npu_cols signed INT32 values.  The
 * fixture producer uploads those values one at a time with
 * tvm_dpi_model_set_npu_output().  Values may be uploaded in any order.
 *
 * Payload layouts:
 *
 *   Transformer: qkv_bias[3H], output_weight[H][H], output_bias[H]
 *   RNN:         bias[H], recurrent_weight[H][H]
 *   GRU:         bias[3H], recurrent_weight[3][H][H]
 *   LSTM:        bias[4H], recurrent_weight[4][H][H]
 *   CNN:         bias[O]
 *                optionally followed by raw_image[3][3], raw_kernel[4][O]
 *
 * Matrix storage is row-major.  For recurrent matrices, the first index is
 * the previous hidden feature and the second index is the destination feature.
 * GRU gates are z, r, n.  LSTM gates are i, f, g, o.  CNN stores each 2x2
 * kernel element first and the output channel second, matching the im2col
 * matrix weight layout.  It uploads raw 2x2 convolution results in four
 * raster-order rows and applies bias plus ReLU.
 * When CNN source image and kernel data are present, the helper recomputes
 * all four convolution positions and rejects any disagreement with the NPU
 * output before it produces the final values.
 *
 * The floating calculations intentionally follow the compact fixture rules:
 * QKV, recurrent preactivations, and gates use a divisor of 16; Transformer
 * output projection uses a divisor of 4; recurrent/Transformer final values
 * are rounded after multiplication by 256.  The helper uses roundf, expf,
 * tanhf, and sqrtf so it remains independent of Python and framework code.
 *
 * DPI API (all action functions return 0 on success and a negative error on
 * failure):
 *
 *   int tvm_dpi_model_reset(void);
 *   int tvm_dpi_model_load(const char *path);
 *   int tvm_dpi_model_set_npu_output(int index, int value);
 *   int tvm_dpi_model_run(void);
 *   int tvm_dpi_model_kind(void);
 *   int tvm_dpi_model_reference_bytes(void);
 *   int tvm_dpi_model_get_output_checked(int index, int *value);
 *   int tvm_dpi_model_output_count(void);
 *   int tvm_dpi_model_npu_output_count(void);
 *   int tvm_dpi_model_last_error(void);
 *   int tvm_dpi_model_cnn_source_validated(void);
 *
 * tvm_dpi_model_get_output() is a convenience form for simple SystemVerilog
 * imports.  Since a valid result can be negative, callers that need an
 * unambiguous status must use tvm_dpi_model_get_output_checked() or inspect
 * tvm_dpi_model_last_error().
 */

#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TVM_DPI_MODEL_MAGIC_SIZE 8u
#define TVM_DPI_MODEL_HEADER_U32_COUNT 8u
#define TVM_DPI_MODEL_MAX_STEPS 256u
#define TVM_DPI_MODEL_MAX_HIDDEN 256u
#define TVM_DPI_MODEL_MAX_NPU_WORDS \
    (TVM_DPI_MODEL_MAX_STEPS * 3u * TVM_DPI_MODEL_MAX_HIDDEN)
#define TVM_DPI_MODEL_MAX_PAYLOAD_WORDS 300000u
#define TVM_DPI_MODEL_MAX_OUTPUT_WORDS \
    (TVM_DPI_MODEL_MAX_STEPS * 2u * TVM_DPI_MODEL_MAX_HIDDEN)
#define TVM_DPI_MODEL_MAX_ATTENTION_WORDS \
    (TVM_DPI_MODEL_MAX_STEPS * TVM_DPI_MODEL_MAX_STEPS)

#define TVM_DPI_MODEL_TRANSFORMER 1u
#define TVM_DPI_MODEL_RNN 2u
#define TVM_DPI_MODEL_GRU 3u
#define TVM_DPI_MODEL_LSTM 4u
#define TVM_DPI_MODEL_CNN 5u

#define TVM_DPI_MODEL_OK 0
#define TVM_DPI_MODEL_ERR_NOT_LOADED (-1)
#define TVM_DPI_MODEL_ERR_IO (-2)
#define TVM_DPI_MODEL_ERR_FORMAT (-3)
#define TVM_DPI_MODEL_ERR_RANGE (-4)
#define TVM_DPI_MODEL_ERR_ARGUMENT (-5)
#define TVM_DPI_MODEL_ERR_INCOMPLETE (-6)
#define TVM_DPI_MODEL_ERR_NOT_RUN (-7)
#define TVM_DPI_MODEL_ERR_NPU_MISMATCH (-8)
#define TVM_DPI_MODEL_ERR_NUMERIC (-9)

static uint32_t g_model_kind;
static uint32_t g_steps;
static uint32_t g_hidden;
static uint32_t g_npu_rows;
static uint32_t g_npu_cols;
static uint32_t g_final_count;
static uint32_t g_payload_count;
static uint32_t g_npu_count;
static uint32_t g_output_count;
static int g_loaded;
static int g_has_run;
static int g_last_error;
static int g_cnn_source_validated;

static int32_t g_payload[TVM_DPI_MODEL_MAX_PAYLOAD_WORDS];
static int32_t g_npu_output[TVM_DPI_MODEL_MAX_NPU_WORDS];
static uint8_t g_npu_written[TVM_DPI_MODEL_MAX_NPU_WORDS];
static int32_t g_output[TVM_DPI_MODEL_MAX_OUTPUT_WORDS];

static float g_attention[TVM_DPI_MODEL_MAX_ATTENTION_WORDS];
static float g_context[TVM_DPI_MODEL_MAX_STEPS * TVM_DPI_MODEL_MAX_HIDDEN];
static float g_state_h[TVM_DPI_MODEL_MAX_HIDDEN];
static float g_state_c[TVM_DPI_MODEL_MAX_HIDDEN];
static float g_state_next[TVM_DPI_MODEL_MAX_HIDDEN];
static float g_gate_0[TVM_DPI_MODEL_MAX_HIDDEN];
static float g_gate_1[TVM_DPI_MODEL_MAX_HIDDEN];
static float g_gate_2[TVM_DPI_MODEL_MAX_HIDDEN];
static float g_gate_3[TVM_DPI_MODEL_MAX_HIDDEN];

static int set_error(int error)
{
    g_last_error = error;
    return error;
}

static int checked_product_u32(uint32_t left, uint32_t right, uint32_t *result)
{
    uint64_t product = (uint64_t)left * (uint64_t)right;
    if (product > UINT32_MAX) {
        return TVM_DPI_MODEL_ERR_RANGE;
    }
    *result = (uint32_t)product;
    return TVM_DPI_MODEL_OK;
}

static int read_u32_le(FILE *file, uint32_t *value)
{
    unsigned char bytes[4];
    if (fread(bytes, 1u, sizeof(bytes), file) != sizeof(bytes)) {
        return TVM_DPI_MODEL_ERR_IO;
    }
    *value = (uint32_t)bytes[0] |
             ((uint32_t)bytes[1] << 8) |
             ((uint32_t)bytes[2] << 16) |
             ((uint32_t)bytes[3] << 24);
    return TVM_DPI_MODEL_OK;
}

static int valid_model_kind(uint32_t model_kind)
{
    return model_kind >= TVM_DPI_MODEL_TRANSFORMER &&
           model_kind <= TVM_DPI_MODEL_CNN;
}

static int expected_payload_count(uint32_t *expected, uint32_t *cnn_full)
{
    uint64_t hidden = (uint64_t)g_hidden;
    uint64_t value;

    switch (g_model_kind) {
    case TVM_DPI_MODEL_TRANSFORMER:
        value = 4u * hidden + hidden * hidden;
        break;
    case TVM_DPI_MODEL_RNN:
        value = hidden + hidden * hidden;
        break;
    case TVM_DPI_MODEL_GRU:
        value = 3u * hidden + 3u * hidden * hidden;
        break;
    case TVM_DPI_MODEL_LSTM:
        value = 4u * hidden + 4u * hidden * hidden;
        break;
    case TVM_DPI_MODEL_CNN:
        value = hidden;
        if (cnn_full != 0) {
            uint64_t full = hidden + 9u + 4u * hidden;
            if (full > UINT32_MAX) {
                return TVM_DPI_MODEL_ERR_RANGE;
            }
            *cnn_full = (uint32_t)full;
        }
        break;
    default:
        return TVM_DPI_MODEL_ERR_FORMAT;
    }
    if (value > UINT32_MAX) {
        return TVM_DPI_MODEL_ERR_RANGE;
    }
    *expected = (uint32_t)value;
    return TVM_DPI_MODEL_OK;
}

static int validate_loaded_header(uint32_t reserved)
{
    uint32_t expected_payload;
    uint32_t cnn_full_payload = 0u;
    uint32_t expected_npu_count;
    uint64_t expected_final;
    int result;

    if (!valid_model_kind(g_model_kind) || reserved != 0u ||
        g_steps == 0u || g_hidden == 0u ||
        g_steps > TVM_DPI_MODEL_MAX_STEPS ||
        g_hidden > TVM_DPI_MODEL_MAX_HIDDEN ||
        g_npu_rows == 0u || g_npu_cols == 0u) {
        return TVM_DPI_MODEL_ERR_FORMAT;
    }
    result = checked_product_u32(g_npu_rows, g_npu_cols, &expected_npu_count);
    if (result != TVM_DPI_MODEL_OK ||
        expected_npu_count > TVM_DPI_MODEL_MAX_NPU_WORDS ||
        g_final_count == 0u ||
        g_final_count > TVM_DPI_MODEL_MAX_OUTPUT_WORDS ||
        g_payload_count > TVM_DPI_MODEL_MAX_PAYLOAD_WORDS) {
        return TVM_DPI_MODEL_ERR_RANGE;
    }
    g_npu_count = expected_npu_count;
    result = expected_payload_count(&expected_payload, &cnn_full_payload);
    if (result != TVM_DPI_MODEL_OK) {
        return result;
    }
    switch (g_model_kind) {
    case TVM_DPI_MODEL_TRANSFORMER:
        expected_final = (uint64_t)g_steps * (uint64_t)g_hidden;
        if (g_npu_rows != g_steps || g_npu_cols != 3u * g_hidden ||
            (uint64_t)g_final_count != expected_final ||
            g_payload_count != expected_payload) {
            return TVM_DPI_MODEL_ERR_FORMAT;
        }
        break;
    case TVM_DPI_MODEL_RNN:
        expected_final = (uint64_t)g_steps * (uint64_t)g_hidden;
        if (g_npu_rows != g_steps || g_npu_cols != g_hidden ||
            (uint64_t)g_final_count != expected_final ||
            g_payload_count != expected_payload) {
            return TVM_DPI_MODEL_ERR_FORMAT;
        }
        break;
    case TVM_DPI_MODEL_GRU:
        expected_final = (uint64_t)g_steps * (uint64_t)g_hidden;
        if (g_npu_rows != g_steps || g_npu_cols != 3u * g_hidden ||
            (uint64_t)g_final_count != expected_final ||
            g_payload_count != expected_payload) {
            return TVM_DPI_MODEL_ERR_FORMAT;
        }
        break;
    case TVM_DPI_MODEL_LSTM:
        expected_final = 2u * (uint64_t)g_steps * (uint64_t)g_hidden;
        if (g_npu_rows != g_steps || g_npu_cols != 4u * g_hidden ||
            (uint64_t)g_final_count != expected_final ||
            g_payload_count != expected_payload) {
            return TVM_DPI_MODEL_ERR_FORMAT;
        }
        break;
    case TVM_DPI_MODEL_CNN:
        expected_final = (uint64_t)g_npu_rows * (uint64_t)g_hidden;
        if ((uint64_t)g_npu_rows != (uint64_t)g_steps * (uint64_t)g_steps ||
            g_npu_cols != g_hidden ||
            (uint64_t)g_final_count != expected_final ||
            (g_payload_count != expected_payload &&
             g_payload_count != cnn_full_payload)) {
            return TVM_DPI_MODEL_ERR_FORMAT;
        }
        break;
    default:
        return TVM_DPI_MODEL_ERR_FORMAT;
    }
    return TVM_DPI_MODEL_OK;
}

static float sigmoidf_stable(float value)
{
    if (value >= 0.0f) {
        return 1.0f / (1.0f + expf(-value));
    }
    {
        float exponent = expf(value);
        return exponent / (1.0f + exponent);
    }
}

static int rounded_i32(float value, int32_t *result)
{
    float rounded;
    if (value != value) {
        return TVM_DPI_MODEL_ERR_NUMERIC;
    }
    rounded = roundf(value);
    if (rounded >= 2147483520.0f) {
        *result = INT32_MAX;
    } else if (rounded <= -2147483648.0f) {
        *result = INT32_MIN;
    } else {
        *result = (int32_t)rounded;
    }
    return TVM_DPI_MODEL_OK;
}

static float npu_plus_bias(uint32_t npu_index, uint32_t bias_index)
{
    return (float)g_npu_output[npu_index] + (float)g_payload[bias_index];
}

static float recurrent_dot(uint32_t base,
                           uint32_t destination,
                           const float *source)
{
    float result = 0.0f;
    uint32_t source_index;
    for (source_index = 0u; source_index < g_hidden; ++source_index) {
        result += source[source_index] *
                  (float)g_payload[base + source_index * g_hidden + destination];
    }
    return result;
}

static int run_transformer(void)
{
    uint32_t row;
    uint32_t column;
    uint32_t feature;
    uint32_t output_weight_base = 3u * g_hidden;
    uint32_t output_bias_base = output_weight_base + g_hidden * g_hidden;
    float attention_scale = sqrtf((float)g_hidden);

    if (attention_scale <= 0.0f) {
        return TVM_DPI_MODEL_ERR_NUMERIC;
    }
    for (row = 0u; row < g_steps; ++row) {
        float row_max = 0.0f;
        for (column = 0u; column < g_steps; ++column) {
            float score = 0.0f;
            for (feature = 0u; feature < g_hidden; ++feature) {
                float query = npu_plus_bias(
                    row * g_npu_cols + feature,
                    feature
                ) / 16.0f;
                float key = npu_plus_bias(
                    column * g_npu_cols + g_hidden + feature,
                    g_hidden + feature
                ) / 16.0f;
                score += query * key;
            }
            score /= attention_scale;
            g_attention[row * g_steps + column] = score;
            if (column == 0u || score > row_max) {
                row_max = score;
            }
        }
        {
            float probability_sum = 0.0f;
            for (column = 0u; column < g_steps; ++column) {
                float probability = expf(
                    g_attention[row * g_steps + column] - row_max
                );
                g_attention[row * g_steps + column] = probability;
                probability_sum += probability;
            }
            if (probability_sum <= 0.0f || probability_sum != probability_sum) {
                return TVM_DPI_MODEL_ERR_NUMERIC;
            }
            for (column = 0u; column < g_steps; ++column) {
                g_attention[row * g_steps + column] /= probability_sum;
            }
        }
    }
    for (row = 0u; row < g_steps; ++row) {
        for (feature = 0u; feature < g_hidden; ++feature) {
            float context = 0.0f;
            for (column = 0u; column < g_steps; ++column) {
                float value = npu_plus_bias(
                    column * g_npu_cols + 2u * g_hidden + feature,
                    2u * g_hidden + feature
                ) / 16.0f;
                context += g_attention[row * g_steps + column] * value;
            }
            g_context[row * g_hidden + feature] = context;
        }
    }
    for (row = 0u; row < g_steps; ++row) {
        for (column = 0u; column < g_hidden; ++column) {
            float projected = 0.0f;
            int result;
            for (feature = 0u; feature < g_hidden; ++feature) {
                projected += g_context[row * g_hidden + feature] *
                             (float)g_payload[
                                 output_weight_base + feature * g_hidden + column
                             ];
            }
            projected = projected / 4.0f +
                        (float)g_payload[output_bias_base + column];
            result = rounded_i32(projected * 256.0f,
                                 &g_output[row * g_hidden + column]);
            if (result != TVM_DPI_MODEL_OK) {
                return result;
            }
        }
    }
    g_output_count = g_final_count;
    return TVM_DPI_MODEL_OK;
}

static int run_rnn(void)
{
    uint32_t step;
    uint32_t feature;
    uint32_t recurrent_base = g_hidden;

    for (feature = 0u; feature < g_hidden; ++feature) {
        g_state_h[feature] = 0.0f;
    }
    for (step = 0u; step < g_steps; ++step) {
        for (feature = 0u; feature < g_hidden; ++feature) {
            float preactivation = npu_plus_bias(
                step * g_npu_cols + feature,
                feature
            ) + recurrent_dot(recurrent_base, feature, g_state_h);
            g_state_next[feature] = tanhf(preactivation / 16.0f);
        }
        for (feature = 0u; feature < g_hidden; ++feature) {
            int result;
            g_state_h[feature] = g_state_next[feature];
            result = rounded_i32(g_state_h[feature] * 256.0f,
                                 &g_output[step * g_hidden + feature]);
            if (result != TVM_DPI_MODEL_OK) {
                return result;
            }
        }
    }
    g_output_count = g_final_count;
    return TVM_DPI_MODEL_OK;
}

static int run_gru(void)
{
    uint32_t step;
    uint32_t feature;
    uint32_t recurrent_base = 3u * g_hidden;
    uint32_t gate_stride = g_hidden * g_hidden;

    for (feature = 0u; feature < g_hidden; ++feature) {
        g_state_h[feature] = 0.0f;
    }
    for (step = 0u; step < g_steps; ++step) {
        for (feature = 0u; feature < g_hidden; ++feature) {
            float update = npu_plus_bias(
                step * g_npu_cols + feature,
                feature
            ) + recurrent_dot(recurrent_base, feature, g_state_h);
            float reset = npu_plus_bias(
                step * g_npu_cols + g_hidden + feature,
                g_hidden + feature
            ) + recurrent_dot(recurrent_base + gate_stride,
                              feature,
                              g_state_h);
            g_gate_0[feature] = sigmoidf_stable(update / 16.0f);
            g_gate_1[feature] = sigmoidf_stable(reset / 16.0f);
        }
        for (feature = 0u; feature < g_hidden; ++feature) {
            float candidate_input = npu_plus_bias(
                step * g_npu_cols + 2u * g_hidden + feature,
                2u * g_hidden + feature
            );
            float candidate_recurrent = 0.0f;
            uint32_t source;
            for (source = 0u; source < g_hidden; ++source) {
                candidate_recurrent +=
                    (g_gate_1[source] * g_state_h[source]) *
                    (float)g_payload[
                        recurrent_base + 2u * gate_stride +
                        source * g_hidden + feature
                    ];
            }
            g_gate_2[feature] = tanhf(
                (candidate_input + candidate_recurrent) / 16.0f
            );
        }
        for (feature = 0u; feature < g_hidden; ++feature) {
            int result;
            g_state_next[feature] =
                (1.0f - g_gate_0[feature]) * g_gate_2[feature] +
                g_gate_0[feature] * g_state_h[feature];
            g_state_h[feature] = g_state_next[feature];
            result = rounded_i32(g_state_h[feature] * 256.0f,
                                 &g_output[step * g_hidden + feature]);
            if (result != TVM_DPI_MODEL_OK) {
                return result;
            }
        }
    }
    g_output_count = g_final_count;
    return TVM_DPI_MODEL_OK;
}

static int run_lstm(void)
{
    uint32_t step;
    uint32_t feature;
    uint32_t recurrent_base = 4u * g_hidden;
    uint32_t gate_stride = g_hidden * g_hidden;

    for (feature = 0u; feature < g_hidden; ++feature) {
        g_state_h[feature] = 0.0f;
        g_state_c[feature] = 0.0f;
    }
    for (step = 0u; step < g_steps; ++step) {
        for (feature = 0u; feature < g_hidden; ++feature) {
            float input_gate = npu_plus_bias(
                step * g_npu_cols + feature,
                feature
            ) + recurrent_dot(recurrent_base, feature, g_state_h);
            float forget_gate = npu_plus_bias(
                step * g_npu_cols + g_hidden + feature,
                g_hidden + feature
            ) + recurrent_dot(recurrent_base + gate_stride,
                              feature,
                              g_state_h);
            float cell_candidate = npu_plus_bias(
                step * g_npu_cols + 2u * g_hidden + feature,
                2u * g_hidden + feature
            ) + recurrent_dot(recurrent_base + 2u * gate_stride,
                              feature,
                              g_state_h);
            float output_gate = npu_plus_bias(
                step * g_npu_cols + 3u * g_hidden + feature,
                3u * g_hidden + feature
            ) + recurrent_dot(recurrent_base + 3u * gate_stride,
                              feature,
                              g_state_h);
            g_gate_0[feature] = sigmoidf_stable(input_gate / 16.0f);
            g_gate_1[feature] = sigmoidf_stable(forget_gate / 16.0f);
            g_gate_2[feature] = tanhf(cell_candidate / 16.0f);
            g_gate_3[feature] = sigmoidf_stable(output_gate / 16.0f);
        }
        for (feature = 0u; feature < g_hidden; ++feature) {
            int result;
            g_state_c[feature] = g_gate_1[feature] * g_state_c[feature] +
                                 g_gate_0[feature] * g_gate_2[feature];
            g_state_h[feature] = g_gate_3[feature] * tanhf(g_state_c[feature]);
            result = rounded_i32(g_state_h[feature] * 256.0f,
                                 &g_output[(2u * step) * g_hidden + feature]);
            if (result != TVM_DPI_MODEL_OK) {
                return result;
            }
            result = rounded_i32(g_state_c[feature] * 256.0f,
                                 &g_output[(2u * step + 1u) * g_hidden + feature]);
            if (result != TVM_DPI_MODEL_OK) {
                return result;
            }
        }
    }
    g_output_count = g_final_count;
    return TVM_DPI_MODEL_OK;
}

static int run_cnn(void)
{
    uint32_t output_channel;
    uint32_t position;
    uint32_t expected_payload;
    uint32_t full_payload = 0u;
    int result;

    result = expected_payload_count(&expected_payload, &full_payload);
    if (result != TVM_DPI_MODEL_OK) {
        return result;
    }
    g_cnn_source_validated = 0;
    if (g_payload_count == full_payload) {
        uint32_t image_base = g_hidden;
        uint32_t kernel_base = image_base + 9u;
        for (position = 0u; position < 4u; ++position) {
            uint32_t y = position / 2u;
            uint32_t x = position % 2u;
            for (output_channel = 0u;
                 output_channel < g_hidden;
                 ++output_channel) {
                int64_t raw = 0;
                uint32_t ky;
                uint32_t kx;
                for (ky = 0u; ky < 2u; ++ky) {
                    for (kx = 0u; kx < 2u; ++kx) {
                        int32_t image = g_payload[
                            image_base + (y + ky) * 3u + (x + kx)
                        ];
                        int32_t kernel = g_payload[
                            kernel_base + (ky * 2u + kx) * g_hidden +
                            output_channel
                        ];
                        raw += (int64_t)image * (int64_t)kernel;
                    }
                }
                if (raw != (int64_t)g_npu_output[
                               position * g_hidden + output_channel
                           ]) {
                    return TVM_DPI_MODEL_ERR_NPU_MISMATCH;
                }
            }
        }
        g_cnn_source_validated = 1;
    } else if (g_payload_count != expected_payload) {
        return TVM_DPI_MODEL_ERR_FORMAT;
    }
    for (position = 0u; position < g_npu_rows; ++position) {
        for (output_channel = 0u;
             output_channel < g_hidden;
             ++output_channel) {
            int64_t value = (int64_t)g_npu_output[
                                position * g_hidden + output_channel
                            ] +
                            (int64_t)g_payload[output_channel];
            if (value <= 0) {
                g_output[position * g_hidden + output_channel] = 0;
            } else if (value >= INT32_MAX) {
                g_output[position * g_hidden + output_channel] = INT32_MAX;
            } else {
                g_output[position * g_hidden + output_channel] = (int32_t)value;
            }
        }
    }
    g_output_count = g_final_count;
    return TVM_DPI_MODEL_OK;
}

int tvm_dpi_model_reset(void)
{
    uint32_t index;
    g_model_kind = 0u;
    g_steps = 0u;
    g_hidden = 0u;
    g_npu_rows = 0u;
    g_npu_cols = 0u;
    g_final_count = 0u;
    g_payload_count = 0u;
    g_npu_count = 0u;
    g_output_count = 0u;
    g_loaded = 0;
    g_has_run = 0;
    g_last_error = TVM_DPI_MODEL_OK;
    g_cnn_source_validated = 0;
    for (index = 0u; index < TVM_DPI_MODEL_MAX_NPU_WORDS; ++index) {
        g_npu_written[index] = 0u;
    }
    return TVM_DPI_MODEL_OK;
}

int tvm_dpi_model_load(const char *path)
{
    FILE *file;
    unsigned char magic[TVM_DPI_MODEL_MAGIC_SIZE];
    static const unsigned char expected_magic[TVM_DPI_MODEL_MAGIC_SIZE] = {
        'T', 'V', 'M', 'C', 'P', 'U', '0', '1'
    };
    uint32_t header[TVM_DPI_MODEL_HEADER_U32_COUNT];
    uint32_t index;
    int result;
    int extra;

    if (path == 0) {
        return set_error(TVM_DPI_MODEL_ERR_ARGUMENT);
    }
    tvm_dpi_model_reset();
    file = fopen(path, "rb");
    if (file == 0) {
        return set_error(TVM_DPI_MODEL_ERR_IO);
    }
    if (fread(magic, 1u, sizeof(magic), file) != sizeof(magic)) {
        fclose(file);
        return set_error(TVM_DPI_MODEL_ERR_IO);
    }
    for (index = 0u; index < TVM_DPI_MODEL_MAGIC_SIZE; ++index) {
        if (magic[index] != expected_magic[index]) {
            fclose(file);
            return set_error(TVM_DPI_MODEL_ERR_FORMAT);
        }
    }
    for (index = 0u; index < TVM_DPI_MODEL_HEADER_U32_COUNT; ++index) {
        result = read_u32_le(file, &header[index]);
        if (result != TVM_DPI_MODEL_OK) {
            fclose(file);
            return set_error(result);
        }
    }
    g_model_kind = header[0];
    g_steps = header[1];
    g_hidden = header[2];
    g_npu_rows = header[3];
    g_npu_cols = header[4];
    g_final_count = header[5];
    g_payload_count = header[6];
    result = validate_loaded_header(header[7]);
    if (result != TVM_DPI_MODEL_OK) {
        fclose(file);
        return set_error(result);
    }
    for (index = 0u; index < g_payload_count; ++index) {
        uint32_t word;
        result = read_u32_le(file, &word);
        if (result != TVM_DPI_MODEL_OK) {
            fclose(file);
            return set_error(result);
        }
        g_payload[index] = (int32_t)word;
    }
    extra = fgetc(file);
    fclose(file);
    if (extra != EOF) {
        return set_error(TVM_DPI_MODEL_ERR_FORMAT);
    }
    g_loaded = 1;
    g_last_error = TVM_DPI_MODEL_OK;
    return TVM_DPI_MODEL_OK;
}

int tvm_dpi_model_set_npu_output(int index, int value)
{
    if (!g_loaded) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_LOADED);
    }
    if (index < 0 || (uint32_t)index >= g_npu_count) {
        return set_error(TVM_DPI_MODEL_ERR_RANGE);
    }
    g_npu_output[(uint32_t)index] = (int32_t)value;
    g_npu_written[(uint32_t)index] = 1u;
    g_has_run = 0;
    g_last_error = TVM_DPI_MODEL_OK;
    return TVM_DPI_MODEL_OK;
}

int tvm_dpi_model_run(void)
{
    uint32_t index;
    int result;

    if (!g_loaded) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_LOADED);
    }
    for (index = 0u; index < g_npu_count; ++index) {
        if (g_npu_written[index] == 0u) {
            return set_error(TVM_DPI_MODEL_ERR_INCOMPLETE);
        }
    }
    g_has_run = 0;
    g_output_count = 0u;
    switch (g_model_kind) {
    case TVM_DPI_MODEL_TRANSFORMER:
        result = run_transformer();
        break;
    case TVM_DPI_MODEL_RNN:
        result = run_rnn();
        break;
    case TVM_DPI_MODEL_GRU:
        result = run_gru();
        break;
    case TVM_DPI_MODEL_LSTM:
        result = run_lstm();
        break;
    case TVM_DPI_MODEL_CNN:
        result = run_cnn();
        break;
    default:
        result = TVM_DPI_MODEL_ERR_FORMAT;
        break;
    }
    if (result != TVM_DPI_MODEL_OK) {
        return set_error(result);
    }
    g_has_run = 1;
    g_last_error = TVM_DPI_MODEL_OK;
    return TVM_DPI_MODEL_OK;
}

int tvm_dpi_model_kind(void)
{
    if (!g_loaded) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_LOADED);
    }
    return (int)g_model_kind;
}

int tvm_dpi_model_reference_bytes(void)
{
    uint64_t bytes;

    if (!g_loaded) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_LOADED);
    }
    bytes = TVM_DPI_MODEL_MAGIC_SIZE +
            TVM_DPI_MODEL_HEADER_U32_COUNT * sizeof(uint32_t) +
            (uint64_t)g_payload_count * sizeof(int32_t);
    if (bytes > (uint64_t)INT_MAX) {
        return set_error(TVM_DPI_MODEL_ERR_RANGE);
    }
    return (int)bytes;
}

int tvm_dpi_model_get_output_checked(int index, int *value)
{
    if (value == 0) {
        return set_error(TVM_DPI_MODEL_ERR_ARGUMENT);
    }
    if (!g_loaded) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_LOADED);
    }
    if (!g_has_run) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_RUN);
    }
    if (index < 0 || (uint32_t)index >= g_output_count) {
        return set_error(TVM_DPI_MODEL_ERR_RANGE);
    }
    *value = (int)g_output[(uint32_t)index];
    g_last_error = TVM_DPI_MODEL_OK;
    return TVM_DPI_MODEL_OK;
}

int tvm_dpi_model_get_output(int index)
{
    int value = 0;
    int result = tvm_dpi_model_get_output_checked(index, &value);
    if (result != TVM_DPI_MODEL_OK) {
        return result;
    }
    return value;
}

int tvm_dpi_model_output_count(void)
{
    if (!g_loaded) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_LOADED);
    }
    if (!g_has_run) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_RUN);
    }
    g_last_error = TVM_DPI_MODEL_OK;
    return (int)g_output_count;
}

int tvm_dpi_model_npu_output_count(void)
{
    if (!g_loaded) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_LOADED);
    }
    g_last_error = TVM_DPI_MODEL_OK;
    return (int)g_npu_count;
}

int tvm_dpi_model_last_error(void)
{
    return g_last_error;
}

int tvm_dpi_model_cnn_source_validated(void)
{
    if (!g_loaded) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_LOADED);
    }
    if (!g_has_run) {
        return set_error(TVM_DPI_MODEL_ERR_NOT_RUN);
    }
    g_last_error = TVM_DPI_MODEL_OK;
    return g_cnn_source_validated;
}

#ifdef __cplusplus
}
#endif
