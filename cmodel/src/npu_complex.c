#include "npu_internal.h"
#include "npu_engine_data_cycle.h"
#include "npu_exact_requant.h"

#include <limits.h>
#include <math.h>
#include <string.h>

typedef union {
    float value;
    uint32_t bits;
} npu_complex_float_bits_t;

typedef struct {
    uint64_t low;
    uint32_t high;
} npu_u96_t;

static npu_status_t npu_complex_dynamic_a8_validate(
    const npu_model_t *model, const npu_complex_desc_t *desc);
static npu_status_t npu_complex_dynamic_a8(
    npu_model_t *model, const npu_complex_desc_t *desc, uint64_t *progress);
static npu_status_t npu_complex_rms_a8_validate(
    const npu_model_t *model, const npu_complex_desc_t *desc);
static npu_status_t npu_complex_rms_a8(
    npu_model_t *model, const npu_complex_desc_t *desc, uint64_t *progress);

static npu_status_t npu_complex_positive_fixed_point(
    double value, int32_t *multiplier, uint8_t *shift)
{
    double significand;
    int exponent;
    int fixed_shift;
    int64_t fixed_multiplier;

    if (multiplier == (int32_t *)0 || shift == (uint8_t *)0 ||
        !isfinite(value) || value <= 0.0) {
        return NPU_STATUS_BAD_DESC;
    }
    significand = frexp(value, &exponent);
    fixed_multiplier = (int64_t)floor(
        significand * 2147483648.0 + 0.5);
    if (fixed_multiplier == INT64_C(2147483648)) {
        fixed_multiplier >>= 1;
        exponent++;
    }
    fixed_shift = 31 - exponent;
    if (fixed_multiplier < 1 || fixed_multiplier > INT32_MAX ||
        fixed_shift < 1 || fixed_shift > 63) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    *multiplier = (int32_t)fixed_multiplier;
    *shift = (uint8_t)fixed_shift;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_qadd_params_load(
    const npu_model_t *model,
    uint64_t address,
    npu_qadd_params_t *params)
{
    uint32_t words[NPU_QADD_PARAMS_BYTES / 4u];
    uint32_t index;
    npu_status_t status;

    if (params == (npu_qadd_params_t *)0 ||
        (address & 63u) != 0u ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, address,
                                NPU_QADD_PARAMS_BYTES)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (index = 0u; index < NPU_QADD_PARAMS_BYTES / 4u; index++) {
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     address + (uint64_t)index * 4u,
                                     &words[index]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    memcpy(params, words, sizeof(*params));
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_qmul_params_load(
    const npu_model_t *model,
    uint64_t address,
    npu_qmul_params_t *params)
{
    uint32_t words[NPU_QMUL_PARAMS_BYTES / 4u];
    uint32_t index;
    npu_status_t status;

    if (params == (npu_qmul_params_t *)0 ||
        (address & 63u) != 0u ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, address,
                                NPU_QMUL_PARAMS_BYTES)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (index = 0u; index < NPU_QMUL_PARAMS_BYTES / 4u; index++) {
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     address + (uint64_t)index * 4u,
                                     &words[index]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    memcpy(params, words, sizeof(*params));
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_qrequant_params_load(
    const npu_model_t *model,
    uint64_t address,
    npu_qrequant_params_t *params)
{
    uint32_t words[NPU_QREQUANT_PARAMS_BYTES / 4u];
    uint32_t index;
    npu_status_t status;

    if (params == (npu_qrequant_params_t *)0 ||
        (address & 63u) != 0u ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, address,
                                NPU_QREQUANT_PARAMS_BYTES)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (index = 0u; index < NPU_QREQUANT_PARAMS_BYTES / 4u; index++) {
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     address + (uint64_t)index * 4u,
                                     &words[index]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    memcpy(params, words, sizeof(*params));
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_qfp32_requant_params_load(
    const npu_model_t *model,
    uint64_t address,
    npu_qfp32_requant_params_t *params)
{
    uint32_t words[NPU_QFP32_REQUANT_PARAMS_BYTES / 4u];
    uint32_t index;
    npu_status_t status;

    if (params == (npu_qfp32_requant_params_t *)0 ||
        (address & 63u) != 0u ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, address,
                                NPU_QFP32_REQUANT_PARAMS_BYTES)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (index = 0u;
         index < NPU_QFP32_REQUANT_PARAMS_BYTES / 4u;
         index++) {
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     address + (uint64_t)index * 4u,
                                     &words[index]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    memcpy(params, words, sizeof(*params));
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_qact_params_load(
    const npu_model_t *model,
    uint64_t address,
    npu_qact_params_t *params)
{
    uint32_t words[NPU_QACT_PARAMS_BYTES / 4u];
    uint32_t index;
    npu_status_t status;

    if (params == (npu_qact_params_t *)0 ||
        (address & 63u) != 0u ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, address,
                                NPU_QACT_PARAMS_BYTES)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (index = 0u; index < NPU_QACT_PARAMS_BYTES / 4u; index++) {
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     address + (uint64_t)index * 4u,
                                     &words[index]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    memcpy(params, words, sizeof(*params));
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_qsoftmax_params_load(
    const npu_model_t *model,
    uint64_t address,
    npu_qsoftmax_params_t *params)
{
    uint32_t words[NPU_QSOFTMAX_PARAMS_BYTES / 4u];
    uint32_t index;
    npu_status_t status;

    if (params == (npu_qsoftmax_params_t *)0 ||
        (address & 63u) != 0u ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, address,
                                NPU_QSOFTMAX_PARAMS_BYTES)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (index = 0u; index < NPU_QSOFTMAX_PARAMS_BYTES / 4u; index++) {
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     address + (uint64_t)index * 4u,
                                     &words[index]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    memcpy(params, words, sizeof(*params));
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_qnorm_params_load(
    const npu_model_t *model,
    uint64_t address,
    npu_qnorm_params_t *params)
{
    uint32_t words[NPU_QNORM_PARAMS_BYTES / 4u];
    uint32_t index;
    npu_status_t status;

    if (params == (npu_qnorm_params_t *)0 ||
        (address & 63u) != 0u ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, address,
                                NPU_QNORM_PARAMS_BYTES)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    for (index = 0u; index < NPU_QNORM_PARAMS_BYTES / 4u; index++) {
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     address + (uint64_t)index * 4u,
                                     &words[index]);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    memcpy(params, words, sizeof(*params));
    return NPU_STATUS_SUCCESS;
}

static int32_t npu_qadd_rounding_high_mul(int32_t left, int32_t right)
{
    int64_t product;
    int64_t nudge;

    if (left == INT32_MIN && right == INT32_MIN) {
        return INT32_MAX;
    }
    product = (int64_t)left * right;
    nudge = product >= 0 ? INT64_C(1) << 30
                         : 1 - (INT64_C(1) << 30);
    return (int32_t)((product + nudge) / (INT64_C(1) << 31));
}

static int32_t npu_qadd_rounding_divide_by_pot(int32_t value,
                                               uint32_t exponent)
{
    uint32_t mask;
    uint32_t remainder;
    uint32_t threshold;
    int64_t divisor;
    int64_t quotient;

    if (exponent == 0u) {
        return value;
    }
    mask = (UINT32_C(1) << exponent) - 1u;
    remainder = (uint32_t)value & mask;
    threshold = (mask >> 1u) + (value < 0 ? 1u : 0u);
    divisor = INT64_C(1) << exponent;
    if (value >= 0) {
        quotient = (int64_t)value / divisor;
    } else {
        quotient = -((-((int64_t)value) + divisor - 1) / divisor);
    }
    return (int32_t)(quotient + (remainder > threshold ? 1 : 0));
}

static int32_t npu_qadd_multiply(int32_t value,
                                 int32_t multiplier,
                                 int32_t shift)
{
    return npu_qadd_rounding_divide_by_pot(
        npu_qadd_rounding_high_mul(value, multiplier),
        (uint32_t)-shift);
}

static int32_t npu_qmul_multiply(int32_t value,
                                 int32_t multiplier,
                                 int32_t shift)
{
    if (shift > 0) {
        value = (int32_t)((int64_t)value * (INT64_C(1) << shift));
        shift = 0;
    }
    return npu_qadd_multiply(value, multiplier, shift);
}

static int npu_qadd_params_valid(const npu_qadd_params_t *params,
                                 npu_dtype_t dtype)
{
    int32_t value_min;
    int32_t value_max;
    int32_t input_offset_min;
    int32_t input_offset_max;

    if (params->magic != NPU_QADD_PARAMS_MAGIC ||
        params->reserved[0] != 0u || params->reserved[1] != 0u ||
        params->reserved[2] != 0u ||
        params->input0_multiplier < 0 ||
        params->input1_multiplier < 0 ||
        params->output_multiplier < 0 ||
        (params->input0_shift == 0 &&
         params->input0_multiplier > (INT32_C(1) << 30)) ||
        (params->input1_shift == 0 &&
         params->input1_multiplier > (INT32_C(1) << 30)) ||
        params->input0_shift < -31 || params->input0_shift > 0 ||
        params->input1_shift < -31 || params->input1_shift > 0 ||
        params->output_shift < -31 || params->output_shift > 0) {
        return 0;
    }
    if (dtype == NPU_DTYPE_INT8) {
        value_min = INT8_MIN;
        value_max = INT8_MAX;
        input_offset_min = -INT8_MAX;
        input_offset_max = -INT8_MIN;
        if (params->left_shift != 20) {
            return 0;
        }
    } else if (dtype == NPU_DTYPE_INT16) {
        value_min = INT16_MIN;
        value_max = INT16_MAX;
        input_offset_min = -INT16_MAX;
        input_offset_max = -INT16_MIN;
        if (params->left_shift != 15) {
            return 0;
        }
    } else {
        return 0;
    }
    return params->input0_offset >= input_offset_min &&
           params->input0_offset <= input_offset_max &&
           params->input1_offset >= input_offset_min &&
           params->input1_offset <= input_offset_max &&
           params->output_offset >= value_min &&
           params->output_offset <= value_max &&
           params->activation_min >= value_min &&
           params->activation_max <= value_max &&
           params->activation_min <= params->activation_max;
}

static int npu_qmul_params_valid(const npu_qmul_params_t *params,
                                 npu_dtype_t dtype)
{
    int32_t value_min;
    int32_t value_max;
    int32_t input_offset_min;
    int32_t input_offset_max;
    int32_t maximum_shift;
    uint32_t index;

    if (params->magic != NPU_QMUL_PARAMS_MAGIC ||
        params->output_multiplier < 0 ||
        params->output_shift < -31) {
        return 0;
    }
    for (index = 0u; index < 8u; index++) {
        if (params->reserved[index] != 0u) {
            return 0;
        }
    }
    if (dtype == NPU_DTYPE_INT8) {
        value_min = INT8_MIN;
        value_max = INT8_MAX;
        input_offset_min = -INT8_MAX;
        input_offset_max = -INT8_MIN;
        maximum_shift = 15;
    } else if (dtype == NPU_DTYPE_INT16) {
        value_min = INT16_MIN;
        value_max = INT16_MAX;
        input_offset_min = 0;
        input_offset_max = 0;
        maximum_shift = 0;
        if (params->output_offset != 0) {
            return 0;
        }
    } else {
        return 0;
    }
    return params->output_shift <= maximum_shift &&
           params->input0_offset >= input_offset_min &&
           params->input0_offset <= input_offset_max &&
           params->input1_offset >= input_offset_min &&
           params->input1_offset <= input_offset_max &&
           params->output_offset >= value_min &&
           params->output_offset <= value_max &&
           params->activation_min >= value_min &&
           params->activation_max <= value_max &&
           params->activation_min <= params->activation_max;
}

static int npu_qrequant_params_valid(
    const npu_qrequant_params_t *params,
    npu_dtype_t input_dtype,
    npu_dtype_t dtype)
{
    int32_t value_min;
    int32_t value_max;
    uint32_t index;

    if (params->magic != NPU_QREQUANT_PARAMS_MAGIC ||
        params->output_multiplier < 0 ||
        params->output_shift < -31 ||
        (input_dtype == NPU_DTYPE_INT8 && params->output_shift > 23) ||
        (input_dtype == NPU_DTYPE_INT16 && params->output_shift > 15) ||
        (input_dtype == NPU_DTYPE_INT32 && params->output_shift > 0) ||
        (input_dtype != NPU_DTYPE_INT8 &&
         input_dtype != NPU_DTYPE_INT16 &&
         input_dtype != NPU_DTYPE_INT32)) {
        return 0;
    }
    for (index = 0u; index < 10u; index++) {
        if (params->reserved[index] != 0u) {
            return 0;
        }
    }
    if (dtype == NPU_DTYPE_INT4) {
        value_min = -8;
        value_max = 7;
    } else if (dtype == NPU_DTYPE_INT8) {
        value_min = INT8_MIN;
        value_max = INT8_MAX;
    } else if (dtype == NPU_DTYPE_INT16) {
        value_min = INT16_MIN;
        value_max = INT16_MAX;
    } else {
        return 0;
    }
    return params->output_offset >= value_min &&
           params->output_offset <= value_max &&
           params->activation_min >= value_min &&
           params->activation_max <= value_max &&
           params->activation_min <= params->activation_max;
}

static int npu_qfp32_requant_params_valid(
    const npu_qfp32_requant_params_t *params,
    npu_dtype_t dtype)
{
    npu_complex_float_bits_t output_scale;
    int32_t value_min;
    int32_t value_max;
    uint32_t index;

    if ((params->magic != NPU_QFP32_REQUANT_PARAMS_MAGIC &&
         params->magic != NPU_QFP32_REQUANT_EXACT_PARAMS_MAGIC) ||
        params->output_layout != 0u) {
        return 0;
    }
    for (index = 0u; index < 10u; index++) {
        if (params->reserved[index] != 0u) {
            return 0;
        }
    }
    if (dtype == NPU_DTYPE_INT4) {
        value_min = -8;
        value_max = 7;
    } else if (dtype == NPU_DTYPE_INT8) {
        value_min = INT8_MIN;
        value_max = INT8_MAX;
    } else if (dtype == NPU_DTYPE_INT16) {
        value_min = INT16_MIN;
        value_max = INT16_MAX;
    } else {
        return 0;
    }
    output_scale.bits = params->output_scale_bits;
    return output_scale.value > 0.0f &&
           (output_scale.bits & UINT32_C(0x7f800000)) !=
               UINT32_C(0x7f800000) &&
           params->output_zero_point >= value_min &&
           params->output_zero_point <= value_max &&
           params->activation_min >= value_min &&
           params->activation_max <= value_max &&
           params->activation_min <= params->activation_max;
}

static int npu_qact_params_valid(const npu_model_t *model,
                                 const npu_qact_params_t *params,
                                 npu_dtype_t dtype)
{
    npu_complex_float_bits_t input_scale;
    npu_complex_float_bits_t output_scale;
    npu_complex_float_bits_t clip_min;
    npu_complex_float_bits_t clip_max;
    int32_t value_min;
    int32_t value_max;
    uint32_t index;

    /* QLT1 keeps QACT words 0..6 and may use word 7 for a static L1 LUT. */
    if (params->magic != NPU_QACT_PARAMS_MAGIC &&
        params->magic != NPU_QACT_LUT_PARAMS_MAGIC) {
        return 0;
    }
    if ((params->magic == NPU_QACT_PARAMS_MAGIC && params->lut_addr != 0u) ||
        (params->magic == NPU_QACT_LUT_PARAMS_MAGIC &&
         params->lut_addr != 0u &&
         (((params->lut_addr & 7u) != 0u) ||
          params->lut_addr > model->l1_size ||
          model->l1_size - params->lut_addr < 256u))) {
        return 0;
    }
    for (index = 0u; index < 8u; index++) {
        if (params->reserved[index] != 0u) {
            return 0;
        }
    }
    if (dtype == NPU_DTYPE_INT8) {
        value_min = INT8_MIN;
        value_max = INT8_MAX;
    } else if (dtype == NPU_DTYPE_INT16) {
        value_min = INT16_MIN;
        value_max = INT16_MAX;
    } else {
        return 0;
    }
    input_scale.bits = params->input_scale_bits;
    output_scale.bits = params->output_scale_bits;
    clip_min.bits = params->input_clip_min_bits;
    clip_max.bits = params->input_clip_max_bits;
    return input_scale.value > 0.0f && output_scale.value > 0.0f &&
           (input_scale.bits & 0x7f800000u) != 0x7f800000u &&
           (output_scale.bits & 0x7f800000u) != 0x7f800000u &&
           (clip_min.bits & 0x7f800000u) != 0x7f800000u &&
           (clip_max.bits & 0x7f800000u) != 0x7f800000u &&
           clip_min.value < clip_max.value &&
           params->input_zero_point >= value_min &&
           params->input_zero_point <= value_max &&
           params->output_zero_point >= value_min &&
           params->output_zero_point <= value_max;
}

static int npu_qsoftmax_params_valid(
    const npu_qsoftmax_params_t *params,
    npu_dtype_t dtype)
{
    npu_complex_float_bits_t input_scale;
    npu_complex_float_bits_t output_scale;
    int32_t value_min;
    int32_t value_max;
    uint32_t index;

    if (params->magic != NPU_QSOFTMAX_PARAMS_MAGIC) {
        return 0;
    }
    for (index = 0u; index < 11u; index++) {
        if (params->reserved[index] != 0u) {
            return 0;
        }
    }
    if (dtype == NPU_DTYPE_INT8) {
        value_min = INT8_MIN;
        value_max = INT8_MAX;
    } else if (dtype == NPU_DTYPE_INT16) {
        value_min = INT16_MIN;
        value_max = INT16_MAX;
    } else {
        return 0;
    }
    input_scale.bits = params->input_scale_bits;
    output_scale.bits = params->output_scale_bits;
    return input_scale.value > 0.0f && output_scale.value > 0.0f &&
           (input_scale.bits & 0x7f800000u) != 0x7f800000u &&
           (output_scale.bits & 0x7f800000u) != 0x7f800000u &&
           params->input_zero_point >= value_min &&
           params->input_zero_point <= value_max &&
           params->output_zero_point >= value_min &&
           params->output_zero_point <= value_max;
}

static int npu_qnorm_params_valid(
    const npu_qnorm_params_t *params,
    npu_dtype_t dtype,
    npu_function_t function)
{
    npu_complex_float_bits_t input_scale;
    npu_complex_float_bits_t gamma_scale;
    npu_complex_float_bits_t beta_scale;
    npu_complex_float_bits_t output_scale;
    npu_complex_float_bits_t epsilon;
    int32_t value_min;
    int32_t value_max;
    uint32_t index;

    if (params->magic != NPU_QNORM_PARAMS_MAGIC) {
        return 0;
    }
    for (index = 0u; index < 6u; index++) {
        if (params->reserved[index] != 0u) {
            return 0;
        }
    }
    if (dtype == NPU_DTYPE_INT8) {
        value_min = INT8_MIN;
        value_max = INT8_MAX;
    } else if (dtype == NPU_DTYPE_INT16) {
        value_min = INT16_MIN;
        value_max = INT16_MAX;
    } else {
        return 0;
    }
    input_scale.bits = params->input_scale_bits;
    gamma_scale.bits = params->gamma_scale_bits;
    beta_scale.bits = params->beta_scale_bits;
    output_scale.bits = params->output_scale_bits;
    epsilon.bits = params->epsilon_bits;
    if (input_scale.value <= 0.0f || gamma_scale.value <= 0.0f ||
        output_scale.value <= 0.0f || epsilon.value <= 0.0f ||
        (input_scale.bits & 0x7f800000u) == 0x7f800000u ||
        (gamma_scale.bits & 0x7f800000u) == 0x7f800000u ||
        (output_scale.bits & 0x7f800000u) == 0x7f800000u ||
        (epsilon.bits & 0x7f800000u) == 0x7f800000u ||
        params->input_zero_point < value_min ||
        params->input_zero_point > value_max ||
        params->gamma_zero_point < value_min ||
        params->gamma_zero_point > value_max ||
        params->output_zero_point < value_min ||
        params->output_zero_point > value_max) {
        return 0;
    }
    if (function == NPU_FUNC_LAYERNORM) {
        return beta_scale.value > 0.0f &&
               (beta_scale.bits & 0x7f800000u) != 0x7f800000u &&
               params->beta_zero_point >= value_min &&
               params->beta_zero_point <= value_max;
    }
    return function == NPU_FUNC_RMSNORM &&
           params->beta_scale_bits == 0u &&
           params->beta_zero_point == 0;
}

static void npu_qadd_source_position(const npu_complex_desc_t *desc,
                                     uint32_t row,
                                     uint32_t element,
                                     uint32_t *source_row,
                                     uint32_t *source_element)
{
    *source_row = desc->src1_broadcast == NPU_BROADCAST_SCALAR ||
                          desc->src1_broadcast == NPU_BROADCAST_FEATURE
                      ? 0u
                      : row;
    *source_element = desc->src1_broadcast == NPU_BROADCAST_SCALAR ||
                              desc->src1_broadcast == NPU_BROADCAST_ROW
                          ? 0u
                          : element;
}

static void npu_u96_add_u64(npu_u96_t *accumulator, uint64_t value)
{
    uint64_t old_low = accumulator->low;
    accumulator->low += value;
    if (accumulator->low < old_low && accumulator->high != UINT32_MAX) {
        accumulator->high++;
    }
}

static int npu_float_is_finite(float value)
{
    npu_complex_float_bits_t bits;
    bits.value = value;
    return (bits.bits & 0x7f800000u) != 0x7f800000u;
}

static int npu_float_is_nan(float value)
{
    npu_complex_float_bits_t bits;

    bits.value = value;
    return (bits.bits & 0x7f800000u) == 0x7f800000u &&
           (bits.bits & 0x007fffffu) != 0u;
}

static int npu_float_is_infinite(float value)
{
    npu_complex_float_bits_t bits;

    bits.value = value;
    return (bits.bits & 0x7fffffffu) == 0x7f800000u;
}

static float npu_float_maximum_finite(uint32_t sign)
{
    npu_complex_float_bits_t bits;

    bits.bits = (sign & 0x80000000u) | 0x7f7fffffu;
    return bits.value;
}

static float npu_float_saturate_infinity(
    const npu_model_t *model,
    float value)
{
    npu_complex_float_bits_t bits;

    bits.value = value;
    if ((bits.bits & 0x7fffffffu) == 0x7f800000u) {
        npu_engine_data_record_cme_numeric(
            model,
            NPU_ENGINE_DATA_CME_FP_INF |
                NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
        return npu_float_maximum_finite(bits.bits);
    }
    return value;
}

static float npu_fp32_mul_saturating(
    const npu_model_t *model,
    float left,
    float right)
{
    volatile float result = left * right;

    if (npu_float_is_nan(result)) {
        npu_engine_data_record_cme_numeric(
            model, NPU_ENGINE_DATA_CME_FP_NAN);
    }
    return npu_float_saturate_infinity(model, result);
}

/* Match the shared IEEE-754 FMA: no separately rounded/saturated product. */
static float npu_fp32_fma_ieee(const npu_model_t *model,
                              float left, float right, float accumulator)
{
    npu_complex_float_bits_t result;
    result.value = fmaf(left, right, accumulator);
    if (npu_float_is_nan(result.value)) {
        npu_engine_data_record_cme_numeric(model, NPU_ENGINE_DATA_CME_FP_NAN);
        result.bits = UINT32_C(0x7fc00000);
    } else if (npu_float_is_infinite(result.value)) {
        npu_engine_data_record_cme_numeric(model,
            NPU_ENGINE_DATA_CME_FP_INF | NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
    }
    return result.value;
}

static float npu_fp32_add_saturating(
    const npu_model_t *model,
    float left,
    float right)
{
    volatile float result = left + right;

    if (npu_float_is_nan(result)) {
        npu_engine_data_record_cme_numeric(
            model, NPU_ENGINE_DATA_CME_FP_NAN);
    }
    return npu_float_saturate_infinity(model, result);
}

static float npu_fp32_sub_saturating(
    const npu_model_t *model,
    float left,
    float right)
{
    volatile float result = left - right;

    if (npu_float_is_nan(result)) {
        npu_engine_data_record_cme_numeric(
            model, NPU_ENGINE_DATA_CME_FP_NAN);
    }
    return npu_float_saturate_infinity(model, result);
}

static float npu_complex_reciprocal(
    const npu_model_t *model,
    float value)
{
    if (value == 0.0f) {
        npu_engine_data_record_cme_numeric(
            model,
            NPU_ENGINE_DATA_CME_DIVIDE_BY_ZERO |
                NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
    } else if (npu_float_is_nan(value)) {
        npu_engine_data_record_cme_numeric(
            model, NPU_ENGINE_DATA_CME_FP_NAN);
    }
    return npu_reciprocal_approx(value);
}

static float npu_complex_rsqrt(
    const npu_model_t *model,
    float value)
{
    if (value == 0.0f) {
        npu_engine_data_record_cme_numeric(
            model,
            NPU_ENGINE_DATA_CME_DIVIDE_BY_ZERO |
                NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
    } else if (value < 0.0f ||
               npu_float_is_nan(value)) {
        npu_engine_data_record_cme_numeric(
            model, NPU_ENGINE_DATA_CME_FP_NAN);
    }
    return npu_rsqrt_approx(value);
}

static int npu_float_is_positive_finite(float value)
{
    return value > 0.0f && npu_float_is_finite(value);
}

static npu_status_t npu_complex_table_scale(
    const npu_model_t *model,
    uint64_t table_addr,
    uint32_t element,
    float *scale)
{
    npu_complex_float_bits_t bits;
    uint64_t offset = (uint64_t)element * 4u;
    npu_status_t status;

    if (UINT64_MAX - table_addr < offset) {
        return NPU_STATUS_ADDR_FAULT;
    }
    status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                 table_addr + offset, &bits.bits);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (!npu_float_is_positive_finite(bits.value)) {
        return NPU_STATUS_BAD_DESC;
    }
    *scale = bits.value;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_src0_scale(
    const npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint32_t element,
    float *scale)
{
    if (desc->scale_mode == NPU_SCALE_PER_FEATURE) {
        return npu_complex_table_scale(model,
                                       desc->src0_scale_table_addr,
                                       element, scale);
    }
    *scale = desc->src0_scale;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_dst_scale(
    const npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint32_t element,
    float *scale)
{
    if (desc->scale_mode == NPU_SCALE_PER_FEATURE) {
        return npu_complex_table_scale(model,
                                       desc->dst_scale_table_addr,
                                       element, scale);
    }
    *scale = desc->dst_scale;
    return NPU_STATUS_SUCCESS;
}

static uint32_t npu_complex_row_length(const npu_complex_desc_t *desc,
                                       uint32_t row)
{
    if (row + 1u == desc->rows) {
        return desc->valid_length;
    }
    return desc->length;
}

static uint64_t npu_complex_matrix_compact_a_address(
    const npu_complex_desc_t *desc,
    uint32_t row,
    uint32_t element)
{
    return desc->dst.addr +
        (uint64_t)row * desc->dst.row_stride_bytes +
        (uint64_t)(element / 4u) * 8u + (element % 4u);
}

static npu_status_t npu_complex_output_read(
    const npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint32_t row,
    uint32_t element,
    int32_t *value)
{
    uint8_t raw;
    npu_status_t status;

    if (desc->matrix_compact_a == 0u) {
        return npu_tensor_read(
            model, &desc->dst, 0u, row, element, value);
    }
    status = npu_memory_read_u8(
        model, NPU_SPACE_L1,
        npu_complex_matrix_compact_a_address(desc, row, element), &raw);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    *value = (int32_t)(int8_t)raw;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_output_write(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint32_t row,
    uint32_t element,
    int32_t value)
{
    if (desc->matrix_compact_a == 0u) {
        return npu_tensor_write(
            model, &desc->dst, 0u, row, element, value);
    }
    return npu_memory_write_u8(
        model, NPU_SPACE_L1,
        npu_complex_matrix_compact_a_address(desc, row, element),
        (uint8_t)(int8_t)value);
}

static npu_status_t npu_complex_input_read(
    const npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint32_t row,
    uint32_t element,
    int32_t *value)
{
    uint8_t raw;
    uint64_t address;
    npu_status_t status;

    if (desc->matrix_tiled_c_input == 0u) {
        return npu_tensor_read(model, &desc->src0, 0u, row, element, value);
    }
    address = desc->src0.addr +
        (uint64_t)row * desc->src0.row_stride_bytes +
        (uint64_t)(element / 16u) * 64u +
        (element % 16u) * (desc->src0.dtype == NPU_DTYPE_INT16 ? 2u : 1u);
    if (desc->src0.dtype == NPU_DTYPE_INT16)
        return npu_memory_read_i16(model, NPU_SPACE_L1, address, value);
    status = npu_memory_read_u8(model, NPU_SPACE_L1, address, &raw);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    *value = (int32_t)(int8_t)raw;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_i2f(const npu_model_t *model,
                                    const npu_tensor_t *tensor,
                                    uint32_t row,
                                    uint32_t element,
                                    float scale,
                                    int32_t zero_point,
                                    float *value)
{
    int32_t integer;
    npu_status_t status =
        npu_tensor_read(model, tensor, 0u, row, element, &integer);

    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    *value = npu_fp32_mul_saturating(
        model,
        (float)((int64_t)integer - (int64_t)zero_point),
        scale);
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_f2i(npu_model_t *model,
                                    const npu_tensor_t *tensor,
                                    uint32_t row,
                                    uint32_t element,
                                    float value,
                                    float scale,
                                    int32_t zero_point,
                                    npu_round_mode_t round_mode,
                                    npu_overflow_mode_t overflow_mode,
                                    uint8_t strict_numeric)
{
    float scaled;
    int32_t rounded;
    int64_t with_zero_point;
    int32_t output;
    npu_status_t status;

    if (npu_float_is_nan(value)) {
        npu_engine_data_record_cme_numeric(
            model, NPU_ENGINE_DATA_CME_FP_NAN);
        if (strict_numeric != 0u) {
            return NPU_STATUS_NUMERIC_EXCEPTION;
        }
        value = 0.0f;
    } else {
        value = npu_float_saturate_infinity(model, value);
    }
    scaled = npu_fp32_mul_saturating(
        model, value,
        npu_complex_reciprocal(model, scale));
    if (npu_float_is_nan(scaled)) {
        npu_engine_data_record_cme_numeric(
            model, NPU_ENGINE_DATA_CME_FP_NAN);
        if (strict_numeric != 0u) {
            return NPU_STATUS_NUMERIC_EXCEPTION;
        }
        scaled = 0.0f;
    }
    if (tensor->dtype == NPU_DTYPE_INT32 &&
        (scaled >= 2147483648.0f || scaled < -2147483648.0f)) {
        npu_engine_data_record_integer_range(
            model, NPU_DTYPE_INT32);
        if (overflow_mode == NPU_OVERFLOW_ERROR) {
            return NPU_STATUS_NUMERIC_EXCEPTION;
        }
    }
    rounded = npu_float_to_int(scaled, round_mode);
    with_zero_point = (int64_t)rounded + zero_point;
    status = npu_cast_integer(model, with_zero_point, tensor->dtype,
                              overflow_mode, &output);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    return npu_tensor_write(model, tensor, 0u, row, element, output);
}

static int npu_complex_opcode_matches(uint8_t opcode,
                                      npu_function_t function)
{
    if (opcode == NPU_COMPLEX_ACT) {
        return function == NPU_FUNC_SIGMOID ||
               function == NPU_FUNC_TANH ||
               function == NPU_FUNC_GELU ||
               function == NPU_FUNC_SILU ||
               function == NPU_FUNC_SILU_STREAM;
    }
    if (opcode == NPU_COMPLEX_SOFTMAX) {
        return function == NPU_FUNC_SOFTMAX;
    }
    if (opcode == NPU_COMPLEX_NORM) {
        return function == NPU_FUNC_LAYERNORM ||
               function == NPU_FUNC_RMSNORM;
    }
    if (opcode == NPU_COMPLEX_ROPE) {
        return function == NPU_FUNC_ROPE;
    }
    if (opcode == NPU_COMPLEX_STAT) {
        return function == NPU_FUNC_STAT_SUM ||
               function == NPU_FUNC_STAT_MAX ||
               function == NPU_FUNC_STAT_SUMSQ;
    }
    if (opcode == NPU_COMPLEX_ADD_RESCALE) {
        return function == NPU_FUNC_ADD_RESCALE;
    }
    if (opcode == NPU_COMPLEX_MUL_RESCALE) {
        return function == NPU_FUNC_MUL_RESCALE;
    }
    if (opcode == NPU_COMPLEX_REQUANTIZE) {
        return function == NPU_FUNC_REQUANTIZE;
    }
    if (opcode == NPU_COMPLEX_FP32_ADD) {
        return function == NPU_FUNC_FP32_ADD;
    }
    if (opcode == NPU_COMPLEX_FP32_SUM) {
        return function == NPU_FUNC_FP32_SUM;
    }
    if (opcode == NPU_COMPLEX_FP32_MAC ||
        opcode == NPU_COMPLEX_FP32_MUL_SCALE) {
        return function == NPU_FUNC_FP32_MAC;
    }
    if (opcode == NPU_COMPLEX_FP32_REDUCE_MAC) {
        return function == NPU_FUNC_FP32_MAC;
    }
    if (opcode == NPU_COMPLEX_MIXED_FMA) {
        return function == NPU_FUNC_MIXED_FMA;
    }
    if (opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV) {
        return function == NPU_FUNC_ONLINE_SOFTMAX_PV;
    }
    if (opcode == NPU_COMPLEX_DYNAMIC_A8) {
        return function == NPU_FUNC_DYNAMIC_A8 ||
               function == NPU_FUNC_RMS_A8;
    }
    if (opcode == NPU_COMPLEX_I2F) {
        return function == NPU_FUNC_I2F;
    }
    if (opcode == NPU_COMPLEX_FP32_REQUANTIZE) {
        return function == NPU_FUNC_FP32_REQUANTIZE;
    }
    if (opcode == NPU_COMPLEX_ARGMAX) {
        return function == NPU_FUNC_ARGMAX;
    }
    return 0;
}

static npu_status_t npu_complex_fp32_add_validate(
    const npu_complex_desc_t *desc)
{
    uint32_t padded_row_bytes;
    uint32_t element_bytes;

    if (desc->src0.dtype != NPU_DTYPE_INT16 &&
        desc->src0.dtype != NPU_DTYPE_INT32) {
        return NPU_STATUS_BAD_DESC;
    }
    padded_row_bytes = desc->src0.dtype == NPU_DTYPE_INT16
        ? ((desc->length + 7u) / 8u) * 16u
        : ((desc->length + 1u) / 2u) * 8u;
    element_bytes = desc->src0.dtype == NPU_DTYPE_INT16 ? 2u : 4u;
    if (desc->rows == 0u || desc->rows > 32u ||
        desc->length == 0u || desc->length > 256u ||
        desc->valid_length != desc->length) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->src0.space != NPU_SPACE_L1 ||
        desc->src1.space != NPU_SPACE_L1 ||
        desc->dst.space != NPU_SPACE_L1 ||
        desc->src1.dtype != desc->src0.dtype ||
        desc->dst.dtype != desc->src0.dtype ||
        desc->src0.row_stride_bytes != padded_row_bytes ||
        desc->src1.row_stride_bytes != padded_row_bytes ||
        desc->dst.row_stride_bytes != padded_row_bytes ||
        desc->src0.elem_stride_bytes != element_bytes ||
        desc->src1.elem_stride_bytes != element_bytes ||
        desc->dst.elem_stride_bytes != element_bytes) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
        desc->overflow_mode != NPU_OVERFLOW_SATURATE ||
        desc->scale_mode != NPU_SCALE_NONE ||
        desc->mask_mode != NPU_MASK_NONE ||
        desc->all_mask_mode != NPU_ALL_MASK_WRITE_ZERO ||
        desc->src1_broadcast != NPU_BROADCAST_NONE ||
        desc->slice_role != NPU_COMPLEX_SLICE_SINGLE ||
        desc->scratch_request_elems != 0u ||
        desc->approx_mode != 0u || desc->stats_mode != 0u ||
        desc->beta_enable != 0u || desc->strict_numeric != 0u ||
        desc->fp32_src0_i32 != 0u ||
        desc->fp32_row_scale_enable != 0u ||
        desc->quantized_add != 0u || desc->quantized_mul != 0u ||
        desc->quantized_requant != 0u ||
        desc->quantized_activation != 0u ||
        desc->quantized_softmax != 0u || desc->quantized_norm != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src0_scale != 0.0f || desc->src1_scale != 0.0f ||
        desc->src2_scale != 0.0f || desc->dst_scale != 0.0f ||
        desc->src0_zero_point != 0 || desc->src1_zero_point != 0 ||
        desc->src2_zero_point != 0 || desc->dst_zero_point != 0 ||
        desc->epsilon != 0.0f || desc->input_clip_min != 0.0f ||
        desc->input_clip_max != 0.0f ||
        desc->src0_scale_table_addr != 0u ||
        desc->dst_scale_table_addr != 0u ||
        desc->quant_params_addr != 0u || desc->src2.addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_mixed_fma_validate(
    const npu_complex_desc_t *desc)
{
    uint32_t padded_row_bytes;
    uint32_t element_bytes;

    if (desc->src0.dtype != NPU_DTYPE_INT16 &&
        desc->src0.dtype != NPU_DTYPE_INT32) {
        return NPU_STATUS_BAD_DESC;
    }
    padded_row_bytes = desc->src0.dtype == NPU_DTYPE_INT16
        ? ((desc->length + 7u) / 8u) * 16u
        : ((desc->length + 1u) / 2u) * 8u;
    element_bytes = desc->src0.dtype == NPU_DTYPE_INT16 ? 2u : 4u;
    if (desc->rows == 0u || desc->rows > 32u ||
        desc->length == 0u || desc->length > 256u ||
        desc->valid_length != desc->length) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->src0.space != NPU_SPACE_L1 ||
        desc->src1.space != NPU_SPACE_L1 ||
        desc->dst.space != NPU_SPACE_L1 ||
        desc->src1.dtype != desc->src0.dtype ||
        desc->dst.dtype != desc->src0.dtype ||
        desc->src0.row_stride_bytes != padded_row_bytes ||
        desc->src1.row_stride_bytes != padded_row_bytes ||
        desc->dst.row_stride_bytes != padded_row_bytes ||
        desc->src0.elem_stride_bytes != element_bytes ||
        desc->src1.elem_stride_bytes != element_bytes ||
        desc->dst.elem_stride_bytes != element_bytes) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
        desc->overflow_mode != NPU_OVERFLOW_SATURATE ||
        desc->scale_mode != NPU_SCALE_NONE ||
        desc->mask_mode != NPU_MASK_NONE ||
        desc->all_mask_mode != NPU_ALL_MASK_WRITE_ZERO ||
        desc->src1_broadcast != NPU_BROADCAST_NONE ||
        desc->slice_role != NPU_COMPLEX_SLICE_SINGLE ||
        desc->scratch_request_elems != 0u ||
        desc->approx_mode != 0u || desc->stats_mode != 0u ||
        desc->beta_enable != 0u || desc->strict_numeric != 0u ||
        desc->fp32_src0_i32 != 0u ||
        desc->fp32_row_scale_enable != 0u ||
        desc->quantized_add != 0u || desc->quantized_mul != 0u ||
        desc->quantized_requant != 0u ||
        desc->quantized_activation != 0u ||
        desc->quantized_softmax != 0u || desc->quantized_norm != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src0_scale != 0.0f || desc->src1_scale != 0.0f ||
        desc->src2_scale != 0.0f || desc->dst_scale != 0.0f ||
        desc->src0_zero_point != 0 || desc->src1_zero_point != 0 ||
        desc->src2_zero_point != 0 || desc->dst_zero_point != 0 ||
        desc->epsilon != 0.0f || desc->input_clip_min != 0.0f ||
        desc->input_clip_max != 0.0f ||
        desc->src0_scale_table_addr != 0u ||
        desc->dst_scale_table_addr != 0u ||
        desc->quant_params_addr != 0u || desc->src2.addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_i2f_validate(
    const npu_complex_desc_t *desc)
{
    uint32_t padded_row_bytes;
    uint32_t element_bytes;

    if (desc->src0.dtype != NPU_DTYPE_INT16 &&
        desc->src0.dtype != NPU_DTYPE_INT32) {
        return NPU_STATUS_BAD_DESC;
    }
    padded_row_bytes = desc->src0.dtype == NPU_DTYPE_INT16
        ? ((desc->length + 7u) / 8u) * 16u
        : ((desc->length + 1u) / 2u) * 8u;
    element_bytes = desc->src0.dtype == NPU_DTYPE_INT16 ? 2u : 4u;
    if (desc->rows == 0u || desc->rows > 32u ||
        desc->length == 0u || desc->length > 256u ||
        desc->valid_length != desc->length) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->src0.space != NPU_SPACE_L1 ||
        desc->dst.space != NPU_SPACE_L1 ||
        desc->dst.dtype != desc->src0.dtype ||
        desc->src0.row_stride_bytes != padded_row_bytes ||
        desc->dst.row_stride_bytes != padded_row_bytes ||
        desc->src0.elem_stride_bytes != element_bytes ||
        desc->dst.elem_stride_bytes != element_bytes ||
        desc->src1.addr != 0u || desc->src2.addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
        desc->overflow_mode != NPU_OVERFLOW_SATURATE ||
        desc->scale_mode != NPU_SCALE_NONE ||
        desc->mask_mode != NPU_MASK_NONE ||
        desc->all_mask_mode != NPU_ALL_MASK_WRITE_ZERO ||
        desc->src1_broadcast != NPU_BROADCAST_NONE ||
        desc->slice_role != NPU_COMPLEX_SLICE_SINGLE ||
        desc->scratch_request_elems != 0u ||
        desc->approx_mode != 0u || desc->stats_mode != 0u ||
        desc->beta_enable != 0u || desc->strict_numeric != 0u ||
        desc->fp32_src0_i32 != 0u ||
        desc->fp32_row_scale_enable != 0u ||
        (desc->mixed_input_fixed + desc->mixed_output_fixed) != 1u ||
        desc->mixed_input_fraction_bits > 31u ||
        desc->mixed_output_fraction_bits > 31u ||
        (desc->mixed_input_fixed != 0u &&
         desc->mixed_output_fraction_bits != 0u) ||
        (desc->mixed_output_fixed != 0u &&
         desc->mixed_input_fraction_bits != 0u) ||
        desc->quantized_add != 0u || desc->quantized_mul != 0u ||
        desc->quantized_requant != 0u ||
        desc->quantized_activation != 0u ||
        desc->quantized_softmax != 0u || desc->quantized_norm != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src0_scale != 0.0f || desc->src1_scale != 0.0f ||
        desc->src2_scale != 0.0f || desc->dst_scale != 0.0f ||
        desc->src0_zero_point != 0 || desc->src1_zero_point != 0 ||
        desc->src2_zero_point != 0 || desc->dst_zero_point != 0 ||
        desc->epsilon != 0.0f || desc->input_clip_min != 0.0f ||
        desc->input_clip_max != 0.0f ||
        desc->src0_scale_table_addr != 0u ||
        desc->dst_scale_table_addr != 0u ||
        desc->quant_params_addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_fp32_sum_validate(
    const npu_complex_desc_t *desc)
{
    uint32_t padded_row_bytes;
    uint32_t element_bytes;

    if (desc->src0.dtype != NPU_DTYPE_INT16 &&
        desc->src0.dtype != NPU_DTYPE_INT32) {
        return NPU_STATUS_BAD_DESC;
    }
    padded_row_bytes = desc->src0.dtype == NPU_DTYPE_INT16
        ? ((desc->length + 7u) / 8u) * 16u
        : ((desc->length + 1u) / 2u) * 8u;
    element_bytes = desc->src0.dtype == NPU_DTYPE_INT16 ? 2u : 4u;
    if (desc->rows == 0u || desc->rows > 32u ||
        desc->length == 0u || desc->length > 256u ||
        desc->valid_length != desc->length ||
        desc->slice_role > NPU_COMPLEX_SLICE_REDUCE0_FINAL ||
        (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE &&
         desc->rows != 1u)) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->src0.space != NPU_SPACE_L1 ||
        desc->dst.space != NPU_SPACE_L1 ||
        (desc->dst.dtype != desc->src0.dtype &&
         !(desc->src0.dtype == NPU_DTYPE_INT16 && desc->dst.dtype == NPU_DTYPE_INT32)) ||
        desc->src0.row_stride_bytes != padded_row_bytes ||
        desc->dst.row_stride_bytes != 8u ||
        desc->src0.elem_stride_bytes != element_bytes ||
        desc->dst.elem_stride_bytes != (desc->dst.dtype == NPU_DTYPE_INT32 ? 4u : 2u)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
        desc->overflow_mode != NPU_OVERFLOW_SATURATE ||
        desc->scale_mode != NPU_SCALE_NONE ||
        desc->mask_mode != NPU_MASK_NONE ||
        desc->all_mask_mode != NPU_ALL_MASK_WRITE_ZERO ||
        desc->src1_broadcast != NPU_BROADCAST_NONE ||
        desc->scratch_request_elems != 0u ||
        desc->approx_mode != 0u || desc->stats_mode != 0u ||
        desc->beta_enable != 0u || desc->strict_numeric != 0u ||
        desc->fp32_src0_i32 != 0u ||
        desc->fp32_row_scale_enable != 0u ||
        desc->quantized_add != 0u || desc->quantized_mul != 0u ||
        desc->quantized_requant != 0u ||
        desc->quantized_activation != 0u ||
        desc->quantized_softmax != 0u || desc->quantized_norm != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src0_scale != 0.0f || desc->src1_scale != 0.0f ||
        desc->src2_scale != 0.0f || desc->dst_scale != 0.0f ||
        desc->src0_zero_point != 0 || desc->src1_zero_point != 0 ||
        desc->src2_zero_point != 0 || desc->dst_zero_point != 0 ||
        desc->epsilon != 0.0f || desc->input_clip_min != 0.0f ||
        desc->input_clip_max != 0.0f ||
        desc->src0_scale_table_addr != 0u ||
        desc->dst_scale_table_addr != 0u ||
        desc->quant_params_addr != 0u || desc->src1.addr != 0u ||
        desc->src2.addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_fp32_mac_validate(
    const npu_complex_desc_t *desc,
    int reduce_rows)
{
    uint32_t padded_row_bytes;
    npu_complex_desc_t fp32_desc;
    npu_status_t status;

    if (desc->fp32_src0_i32 > 1u ||
        desc->fp32_row_scale_enable > 1u ||
        (desc->src1_broadcast != NPU_BROADCAST_NONE &&
         desc->src1_broadcast != NPU_BROADCAST_FEATURE)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (reduce_rows != 0 &&
        (desc->fp32_src0_i32 == 0u ||
         desc->fp32_row_scale_enable != 0u ||
         desc->src1_broadcast != NPU_BROADCAST_NONE)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src0.dtype == NPU_DTYPE_INT16 &&
        (reduce_rows != 0 || desc->fp32_src0_i32 != 0u ||
         desc->fp32_row_scale_enable != 0u ||
         desc->src1_broadcast != NPU_BROADCAST_NONE)) {
        return NPU_STATUS_BAD_DESC;
    }
    padded_row_bytes = desc->src0.dtype == NPU_DTYPE_INT16
        ? ((desc->length + 7u) / 8u) * 16u
        : ((desc->length + 1u) / 2u) * 8u;
    if (reduce_rows != 0 && padded_row_bytes < 64u) {
        padded_row_bytes = 64u;
    }
    fp32_desc = *desc;
    fp32_desc.fp32_src0_i32 = 0u;
    fp32_desc.fp32_row_scale_enable = 0u;
    fp32_desc.src1_broadcast = NPU_BROADCAST_NONE;
    fp32_desc.src0.row_stride_bytes = desc->src0.dtype == NPU_DTYPE_INT16
        ? ((desc->length + 7u) / 8u) * 16u
        : ((desc->length + 1u) / 2u) * 8u;
    fp32_desc.src1.row_stride_bytes = fp32_desc.src0.row_stride_bytes;
    fp32_desc.dst.row_stride_bytes = fp32_desc.src0.row_stride_bytes;
    memset(&fp32_desc.src2, 0, sizeof(fp32_desc.src2));
    status = npu_complex_fp32_add_validate(&fp32_desc);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (desc->src0.row_stride_bytes != padded_row_bytes ||
        desc->dst.row_stride_bytes != padded_row_bytes) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src1.row_stride_bytes !=
            (desc->src1_broadcast == NPU_BROADCAST_FEATURE
                 ? 0u : padded_row_bytes)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->fp32_row_scale_enable != 0u) {
        if (desc->src2.space != NPU_SPACE_L1 ||
            desc->src2.dtype != NPU_DTYPE_INT32 ||
            desc->src2.row_stride_bytes != 16u ||
            desc->src2.elem_stride_bytes != 4u) {
            return NPU_STATUS_BAD_DESC;
        }
    } else if (desc->src2.addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_fp32_requant_validate(
    const npu_model_t *model,
    const npu_complex_desc_t *desc)
{
    npu_qfp32_requant_params_t params;
    uint32_t padded_source_row_bytes;
    uint32_t destination_row_bytes;
    npu_status_t status;

    padded_source_row_bytes = ((desc->length + 1u) / 2u) * 8u;
    destination_row_bytes = desc->matrix_compact_a != 0u
        ? ((desc->length + 3u) / 4u) * 8u
        : desc->dst.dtype == NPU_DTYPE_INT4
        ? (desc->length + 1u) / 2u
        : desc->length *
          (desc->dst.dtype == NPU_DTYPE_INT16 ? 2u : 1u);
    if (desc->rows == 0u || desc->rows > 32u ||
        desc->length == 0u || desc->length > 256u ||
        desc->valid_length != desc->length) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->src0.space != NPU_SPACE_L1 ||
        desc->dst.space != NPU_SPACE_L1 ||
        desc->src0.dtype != NPU_DTYPE_INT32 ||
        (desc->dst.dtype != NPU_DTYPE_INT4 &&
         desc->dst.dtype != NPU_DTYPE_INT8 &&
         desc->dst.dtype != NPU_DTYPE_INT16) ||
        desc->src0.row_stride_bytes != padded_source_row_bytes ||
        desc->dst.row_stride_bytes != destination_row_bytes ||
        desc->src0.elem_stride_bytes != 4u ||
        desc->dst.elem_stride_bytes !=
            (desc->dst.dtype == NPU_DTYPE_INT16 ? 2u : 1u)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->matrix_compact_a > 1u ||
        (desc->matrix_compact_a != 0u &&
         (desc->rows != 1u || desc->dst.dtype != NPU_DTYPE_INT8))) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
        desc->overflow_mode != NPU_OVERFLOW_SATURATE ||
        desc->scale_mode != NPU_SCALE_NONE ||
        desc->mask_mode != NPU_MASK_NONE ||
        desc->all_mask_mode != NPU_ALL_MASK_WRITE_ZERO ||
        desc->src1_broadcast != NPU_BROADCAST_NONE ||
        desc->slice_role != NPU_COMPLEX_SLICE_SINGLE ||
        desc->scratch_request_elems != 0u ||
        desc->approx_mode != 0u || desc->stats_mode != 0u ||
        desc->beta_enable != 0u || desc->strict_numeric > 1u ||
        desc->fp32_src0_i32 != 0u ||
        desc->fp32_row_scale_enable != 0u ||
        desc->quantized_fp32_requant != 1u ||
        desc->quantized_add != 0u || desc->quantized_mul != 0u ||
        desc->quantized_requant != 0u ||
        desc->quantized_activation != 0u ||
        desc->quantized_softmax != 0u || desc->quantized_norm != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src0_scale != 0.0f || desc->src1_scale != 0.0f ||
        desc->src2_scale != 0.0f || desc->dst_scale != 0.0f ||
        desc->src0_zero_point != 0 || desc->src1_zero_point != 0 ||
        desc->src2_zero_point != 0 || desc->dst_zero_point != 0 ||
        desc->epsilon != 0.0f || desc->input_clip_min != 0.0f ||
        desc->input_clip_max != 0.0f ||
        desc->src0_scale_table_addr != 0u ||
        desc->dst_scale_table_addr != 0u ||
        desc->src1.addr != 0u || desc->src2.addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_qfp32_requant_params_load(
        model, desc->quant_params_addr, &params);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    /* QFR2 is implemented by the aligned single-row stream. The legacy
     * controller deliberately rejects this new magic for other shapes. */
    if (params.magic == NPU_QFP32_REQUANT_EXACT_PARAMS_MAGIC &&
        (desc->rows != 1u || desc->length < 16u ||
         (desc->dst.dtype != NPU_DTYPE_INT8 && desc->dst.dtype != NPU_DTYPE_INT16) ||
         desc->length % ((desc->dst.dtype == NPU_DTYPE_INT16 ||
                          desc->matrix_compact_a) ? 4u : 8u) != 0u ||
         ((desc->src0.addr | desc->dst.addr) & 7u) ||
         !(desc->dst.addr + destination_row_bytes <= desc->src0.addr ||
           desc->src0.addr + padded_source_row_bytes <= desc->dst.addr) ||
         !(desc->dst.addr + destination_row_bytes <= desc->quant_params_addr ||
           desc->quant_params_addr + NPU_QFP32_REQUANT_PARAMS_BYTES <= desc->dst.addr)))
        return NPU_STATUS_BAD_DESC;
    return npu_qfp32_requant_params_valid(&params, desc->dst.dtype)
        ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
}

static npu_status_t npu_complex_rope_validate(
    const npu_complex_desc_t *desc)
{
    if (desc->rows == 0u || desc->rows > 32u ||
        desc->length == 0u || desc->length > 256u ||
        (desc->length & 1u) != 0u ||
        desc->valid_length != desc->length) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->src0.space != NPU_SPACE_L1 ||
        desc->src1.space != NPU_SPACE_L1 ||
        desc->dst.space != NPU_SPACE_L1 ||
        desc->src0.dtype != NPU_DTYPE_INT16 ||
        desc->src1.dtype != NPU_DTYPE_INT16 ||
        desc->dst.dtype != NPU_DTYPE_INT16) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
        desc->overflow_mode != NPU_OVERFLOW_SATURATE ||
        desc->scale_mode != NPU_SCALE_NONE ||
        desc->mask_mode != NPU_MASK_NONE ||
        desc->all_mask_mode != NPU_ALL_MASK_WRITE_ZERO ||
        desc->src1_broadcast != NPU_BROADCAST_NONE ||
        desc->slice_role != NPU_COMPLEX_SLICE_SINGLE ||
        desc->scratch_request_elems != 0u ||
        desc->approx_mode != 0u || desc->stats_mode != 0u ||
        desc->beta_enable != 0u || desc->strict_numeric > 1u ||
        desc->fp32_src0_i32 != 0u ||
        desc->fp32_row_scale_enable != 0u ||
        desc->quantized_add != 0u || desc->quantized_mul != 0u ||
        desc->quantized_requant != 0u ||
        desc->quantized_activation != 0u ||
        desc->quantized_softmax != 0u || desc->quantized_norm != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src0_scale != 0.0f || desc->src1_scale != 0.0f ||
        desc->src2_scale != 0.0f || desc->dst_scale != 0.0f ||
        desc->src0_zero_point != 0 || desc->src1_zero_point != 0 ||
        desc->src2_zero_point != 0 || desc->dst_zero_point != 0 ||
        desc->epsilon != 0.0f || desc->input_clip_min != 0.0f ||
        desc->input_clip_max != 0.0f ||
        desc->src0_scale_table_addr != 0u ||
        desc->dst_scale_table_addr != 0u ||
        desc->quant_params_addr != 0u || desc->src2.addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_online_softmax_pv_validate(
    const npu_model_t *model,
    const npu_complex_desc_t *desc)
{
    uint64_t scores_bytes;
    uint64_t values_bytes;
    uint32_t score_row_stride;
    uint32_t value_row_stride;

    if (desc->rows != 1u || desc->length == 0u || desc->length > 128u ||
        desc->valid_length == 0u || desc->valid_length > desc->length ||
        desc->function != NPU_FUNC_ONLINE_SOFTMAX_PV ||
        desc->src0.space != NPU_SPACE_L1 ||
        desc->src1.space != NPU_SPACE_L1 ||
        desc->dst.space != NPU_SPACE_L1 ||
        desc->dst.dtype != NPU_DTYPE_INT32 ||
        desc->dst.addr % 64u != 0u ||
        desc->dst.region_bytes < NPU_ONLINE_SOFTMAX_PV_STATE_BYTES ||
        desc->stats_mode > NPU_ONLINE_SOFTMAX_PV_FINAL ||
        desc->scale_mode != NPU_SCALE_NONE ||
        desc->slice_role != NPU_COMPLEX_SLICE_SINGLE ||
        (desc->online_int16 == 0u &&
         (desc->src0.dtype != NPU_DTYPE_INT32 ||
          desc->src1.dtype != NPU_DTYPE_INT32 ||
          desc->src0.elem_stride_bytes != 4u ||
          desc->src1.elem_stride_bytes != 4u)) ||
        (desc->online_int16 != 0u &&
         (desc->src0.dtype != NPU_DTYPE_INT16 ||
          desc->src1.dtype != NPU_DTYPE_INT16 ||
          desc->src0.elem_stride_bytes != 2u ||
          desc->src1.elem_stride_bytes != 2u ||
          !npu_float_is_finite_positive(desc->src0_scale) ||
          !npu_float_is_finite_positive(desc->src1_scale)))) {
        return NPU_STATUS_BAD_DESC;
    }
    score_row_stride = desc->online_int16 != 0u
        ? ((desc->length + 7u) / 8u) * 16u
        : ((desc->length + 1u) / 2u) * 8u;
    value_row_stride = desc->online_int16 != 0u
        ? NPU_ONLINE_SOFTMAX_PV_LANES * 2u
        : NPU_ONLINE_SOFTMAX_PV_LANES * 4u;
    if (desc->src0.row_stride_bytes != score_row_stride ||
        desc->src1.row_stride_bytes != value_row_stride) {
        return NPU_STATUS_BAD_DESC;
    }
    scores_bytes = (uint64_t)desc->length * (desc->online_int16 != 0u ? 2u : 4u);
    values_bytes = (uint64_t)desc->length *
        NPU_ONLINE_SOFTMAX_PV_LANES * (desc->online_int16 != 0u ? 2u : 4u);
    if (desc->src0.region_bytes < scores_bytes ||
        desc->src1.region_bytes < values_bytes ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, desc->src0.addr,
                                scores_bytes) ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, desc->src1.addr,
                                values_bytes) ||
        !npu_memory_range_valid(model, NPU_SPACE_L1, desc->dst.addr,
                                NPU_ONLINE_SOFTMAX_PV_STATE_BYTES)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_online_softmax_pv(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    npu_complex_float_bits_t bits;
    uint32_t raw;
    int32_t integer;
    uint32_t lane;
    uint32_t index;
    float score_weights[128];
    float running_max;
    float running_sum;
    float chunk_max;
    float merged_max;
    float old_scale;
    float numerator;
    npu_status_t status;

    /* Both raw FP32 and compact INT16 values use the same fused PV update.
     * INT16 conversion applies the power-of-two scale before FP32 reduction. */
    #define ONLINE_READ_FP32(_tensor, _row, _element, _scale, _raw_mode, _out) \
        do { \
            status = npu_tensor_read(model, (_tensor), 0u, (_row), \
                                     (_element), &integer); \
            if (status != NPU_STATUS_SUCCESS) return status; \
            if ((_raw_mode) != 0u) { \
                bits.bits = (uint32_t)integer; \
                (_out) = bits.value; \
            } else { \
                (_out) = (float)(int16_t)integer * (_scale); \
            } \
        } while (0)

    if (desc->stats_mode == NPU_ONLINE_SOFTMAX_PV_FINAL) {
        status = npu_memory_read_u32(model, NPU_SPACE_L1, desc->dst.addr,
                                     &raw);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (raw != NPU_ONLINE_SOFTMAX_PV_STATE_MAGIC) return NPU_STATUS_BAD_DESC;
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     desc->dst.addr + 12u, &raw);
        if (status != NPU_STATUS_SUCCESS) return status;
        bits.bits = raw;
        if (!(bits.value > 0.0f) || !isfinite(bits.value)) {
            return NPU_STATUS_NUMERIC_EXCEPTION;
        }
        running_sum = bits.value;
        for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
            status = npu_memory_read_u32(
                model, NPU_SPACE_L1,
                desc->dst.addr + NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET +
                    (uint64_t)lane * 4u, &raw);
            if (status != NPU_STATUS_SUCCESS) return status;
            bits.bits = raw;
            bits.value = npu_fp32_mul_saturating(
                model, bits.value,
                npu_complex_reciprocal(model, running_sum));
            status = npu_memory_write_i32(
                model, NPU_SPACE_L1,
                desc->dst.addr + NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET +
                    (uint64_t)lane * 4u, bits.bits);
            if (status != NPU_STATUS_SUCCESS) return status;
            (*progress)++;
        }
        return NPU_STATUS_SUCCESS;
    }

    if (desc->stats_mode == NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE) {
        running_max = -INFINITY;
        running_sum = 0.0f;
        for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
            status = npu_memory_write_i32(
                model, NPU_SPACE_L1,
                desc->dst.addr + NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET +
                    (uint64_t)lane * 4u, 0u);
            if (status != NPU_STATUS_SUCCESS) return status;
        }
    } else {
        status = npu_memory_read_u32(model, NPU_SPACE_L1, desc->dst.addr,
                                     &raw);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (raw != NPU_ONLINE_SOFTMAX_PV_STATE_MAGIC) return NPU_STATUS_BAD_DESC;
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     desc->dst.addr + 8u, &raw);
        if (status != NPU_STATUS_SUCCESS) return status;
        bits.bits = raw;
        running_max = bits.value;
        status = npu_memory_read_u32(model, NPU_SPACE_L1,
                                     desc->dst.addr + 12u, &raw);
        if (status != NPU_STATUS_SUCCESS) return status;
        bits.bits = raw;
        running_sum = bits.value;
    }
    chunk_max = -INFINITY;
    for (index = 0u; index < desc->valid_length; index++) {
        float score_value;
        ONLINE_READ_FP32(&desc->src0, 0u, index, desc->src0_scale,
                         desc->online_int16 == 0u, score_value);
        bits.value = score_value;
        if (isnan(bits.value)) return NPU_STATUS_NUMERIC_EXCEPTION;
        if (bits.value > chunk_max) chunk_max = bits.value;
    }
    merged_max = running_max > chunk_max ? running_max : chunk_max;
    old_scale = running_sum == 0.0f ? 0.0f : npu_exp_approx(
        npu_fp32_sub_saturating(model, running_max, merged_max));
    running_sum *= old_scale;
    for (index = 0u; index < desc->valid_length; index++) {
        float score_value;
        ONLINE_READ_FP32(&desc->src0, 0u, index, desc->src0_scale,
                         desc->online_int16 == 0u, score_value);
        bits.value = score_value;
        score_weights[index] = npu_exp_approx(
            npu_fp32_sub_saturating(model, bits.value, merged_max));
        running_sum = npu_fp32_add_saturating(
            model, running_sum, score_weights[index]);
    }
    for (lane = 0u; lane < NPU_ONLINE_SOFTMAX_PV_LANES; lane++) {
        status = npu_memory_read_u32(
            model, NPU_SPACE_L1,
            desc->dst.addr + NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET +
                (uint64_t)lane * 4u, &raw);
        if (status != NPU_STATUS_SUCCESS) return status;
        bits.bits = raw;
        numerator = bits.value * old_scale;
        for (index = 0u; index < desc->valid_length; index++) {
            float value_value;
            ONLINE_READ_FP32(&desc->src1, index, lane, desc->src1_scale,
                             desc->online_int16 == 0u, value_value);
            bits.value = value_value;
            numerator = npu_fp32_fma_ieee(
                model, score_weights[index], bits.value, numerator);
        }
        bits.value = numerator;
        status = npu_memory_write_i32(
            model, NPU_SPACE_L1,
            desc->dst.addr + NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET +
                (uint64_t)lane * 4u, bits.bits);
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    bits.value = merged_max;
    status = npu_memory_write_i32(model, NPU_SPACE_L1, desc->dst.addr + 8u,
                                  bits.bits);
    if (status != NPU_STATUS_SUCCESS) return status;
    bits.value = running_sum;
    status = npu_memory_write_i32(model, NPU_SPACE_L1, desc->dst.addr + 12u,
                                  bits.bits);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_write_i32(model, NPU_SPACE_L1, desc->dst.addr,
                                  NPU_ONLINE_SOFTMAX_PV_STATE_MAGIC);
    if (status != NPU_STATUS_SUCCESS) return status;
    *progress += (uint64_t)desc->valid_length *
        (NPU_ONLINE_SOFTMAX_PV_LANES + 2u);
    #undef ONLINE_READ_FP32
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_validate(const npu_model_t *model,
                                         uint8_t opcode,
                                         const npu_complex_desc_t *desc)
{
    npu_qadd_params_t qadd_params;
    npu_qmul_params_t qmul_params;
    npu_qrequant_params_t qrequant_params;
    npu_qact_params_t qact_params;
    npu_qsoftmax_params_t qsoftmax_params;
    npu_qnorm_params_t qnorm_params;
    uint32_t element;
    uint64_t table_bytes;
    float table_scale;
    npu_status_t status;

    if (!npu_complex_opcode_matches(opcode, desc->function)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->mixed_input_fraction_bits > 31u ||
        desc->mixed_output_fraction_bits > 31u ||
        desc->mixed_input_fixed > 1u || desc->mixed_output_fixed > 1u ||
        ((desc->function != NPU_FUNC_MIXED_FMA &&
          desc->function != NPU_FUNC_I2F) &&
         (desc->mixed_input_fixed != 0u ||
          desc->mixed_output_fixed != 0u ||
          desc->mixed_input_fraction_bits != 0u ||
          desc->mixed_output_fraction_bits != 0u))) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->matrix_compact_a > 1u ||
        (desc->matrix_compact_a != 0u &&
         desc->function != NPU_FUNC_REQUANTIZE &&
         desc->function != NPU_FUNC_FP32_REQUANTIZE)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->matrix_tiled_c_input > 1u ||
        (desc->matrix_tiled_c_input != 0u &&
         (desc->function != NPU_FUNC_ARGMAX ||
          (desc->src0.dtype != NPU_DTYPE_INT8 &&
           desc->src0.dtype != NPU_DTYPE_INT16) || desc->rows != 1u))) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->function == NPU_FUNC_ONLINE_SOFTMAX_PV) {
        return npu_complex_online_softmax_pv_validate(model, desc);
    }
    if (desc->function == NPU_FUNC_DYNAMIC_A8) {
        return npu_complex_dynamic_a8_validate(model, desc);
    }
    if (desc->function == NPU_FUNC_RMS_A8) {
        return npu_complex_rms_a8_validate(model, desc);
    }
    if (desc->function == NPU_FUNC_ROPE) {
        return npu_complex_rope_validate(desc);
    }
    if (desc->function == NPU_FUNC_SILU && desc->fp32_src0_i32 != 0u) {
        if (desc->fp32_src0_i32 != 1u ||
            desc->src0.dtype != NPU_DTYPE_INT32 ||
            desc->dst.dtype != NPU_DTYPE_INT32 ||
            desc->src0_scale != 1.0f || desc->dst_scale != 1.0f ||
            desc->src0_zero_point != 0 || desc->dst_zero_point != 0 ||
            desc->quantized_activation != 0u ||
            desc->scale_mode != NPU_SCALE_PER_TENSOR ||
            desc->slice_role != NPU_COMPLEX_SLICE_SINGLE)
            return NPU_STATUS_BAD_DESC;
    }
    if (desc->function == NPU_FUNC_FP32_ADD) {
        return npu_complex_fp32_add_validate(desc);
    }
    if (desc->function == NPU_FUNC_MIXED_FMA) {
        return npu_complex_mixed_fma_validate(desc);
    }
    if (desc->function == NPU_FUNC_I2F) {
        return npu_complex_i2f_validate(desc);
    }
    if (desc->function == NPU_FUNC_FP32_SUM) {
        return npu_complex_fp32_sum_validate(desc);
    }
    if (desc->function == NPU_FUNC_FP32_MAC) {
        if (opcode == NPU_COMPLEX_FP32_MUL_SCALE &&
            (desc->src0.dtype != NPU_DTYPE_INT32 ||
             desc->fp32_src0_i32 == 0u ||
             desc->fp32_row_scale_enable == 0u ||
             desc->src1_broadcast != NPU_BROADCAST_FEATURE)) {
            return NPU_STATUS_BAD_DESC;
        }
        return npu_complex_fp32_mac_validate(
            desc, opcode == NPU_COMPLEX_FP32_REDUCE_MAC);
    }
    if (desc->function == NPU_FUNC_FP32_REQUANTIZE) {
        return npu_complex_fp32_requant_validate(model, desc);
    }
    /* NORM and raw SiLU use fp32_src0_i32 as a binary32-container marker.
     * Other legacy functions must not inherit FP32_MAC's distinct meaning
     * (convert a numerical INT32 operand to float). */
    if ((desc->fp32_src0_i32 != 0u &&
         desc->function != NPU_FUNC_LAYERNORM &&
         desc->function != NPU_FUNC_RMSNORM &&
         desc->function != NPU_FUNC_SILU) ||
        desc->fp32_row_scale_enable != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->matrix_compact_a > 1u ||
        (desc->matrix_compact_a != 0u &&
         (desc->function != NPU_FUNC_REQUANTIZE ||
          desc->quantized_requant == 0u ||
          desc->rows != 1u || desc->dst.dtype != NPU_DTYPE_INT8 ||
          desc->dst.row_stride_bytes !=
              ((desc->length + 3u) / 4u) * 8u ||
          desc->dst.elem_stride_bytes != 1u))) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->round_mode > NPU_ROUND_TO_NEG_INF ||
        desc->overflow_mode > NPU_OVERFLOW_WRAP ||
        desc->scale_mode > NPU_SCALE_PER_FEATURE ||
        desc->mask_mode > NPU_MASK_VALID_LENGTH ||
        desc->all_mask_mode > NPU_ALL_MASK_ERROR ||
        desc->src1_broadcast > NPU_BROADCAST_FEATURE ||
        desc->approx_mode != 0u ||
        desc->stats_mode > 1u ||
        desc->strict_numeric > 1u ||
        desc->quantized_add > 1u ||
        desc->quantized_mul > 1u ||
        desc->quantized_requant > 1u ||
        desc->quantized_activation > 1u ||
        desc->quantized_softmax > 1u ||
        desc->quantized_norm > 1u ||
        desc->slice_role > NPU_COMPLEX_SLICE_OUTPUT_FINAL ||
        desc->quantized_add + desc->quantized_mul +
            desc->quantized_requant +
            desc->quantized_activation + desc->quantized_softmax +
            desc->quantized_norm > 1) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE) {
        if (desc->rows != 1u || desc->length == 0u ||
            desc->length > 256u || desc->valid_length != desc->length) {
            return NPU_STATUS_BAD_SHAPE;
        }
        if (desc->function == NPU_FUNC_SOFTMAX) {
            if (desc->quantized_softmax == 0u ||
                desc->mask_mode != NPU_MASK_NONE) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->function == NPU_FUNC_LAYERNORM ||
                   desc->function == NPU_FUNC_RMSNORM) {
            if ((desc->quantized_norm == 0u &&
                 !(desc->function == NPU_FUNC_RMSNORM &&
                   (desc->fp32_src0_i32 != 0u &&
                   desc->src0.dtype == NPU_DTYPE_INT32 &&
                   desc->src1.dtype == NPU_DTYPE_INT32 &&
                   desc->dst.dtype == NPU_DTYPE_INT32))) ||
                (desc->function == NPU_FUNC_RMSNORM &&
                 (desc->slice_role ==
                      NPU_COMPLEX_SLICE_REDUCE1_PARTIAL ||
                  desc->slice_role ==
                      NPU_COMPLEX_SLICE_REDUCE1_FINAL))) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->function == NPU_FUNC_STAT_SUM ||
                   desc->function == NPU_FUNC_STAT_MAX ||
                   desc->function == NPU_FUNC_STAT_SUMSQ ||
                   desc->function == NPU_FUNC_ARGMAX) {
            if (desc->slice_role !=
                    NPU_COMPLEX_SLICE_REDUCE0_PARTIAL &&
                desc->slice_role !=
                    NPU_COMPLEX_SLICE_REDUCE0_FINAL) {
                return NPU_STATUS_BAD_DESC;
            }
        } else {
            return NPU_STATUS_BAD_DESC;
        }
    }
    if (desc->quantized_add != 0u &&
        desc->function != NPU_FUNC_ADD_RESCALE) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->quantized_mul != 0u &&
        desc->function != NPU_FUNC_MUL_RESCALE) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->quantized_requant != 0u &&
        desc->function != NPU_FUNC_REQUANTIZE) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->quantized_activation != 0u &&
        desc->function != NPU_FUNC_SIGMOID &&
        desc->function != NPU_FUNC_TANH &&
        desc->function != NPU_FUNC_GELU &&
        desc->function != NPU_FUNC_SILU &&
        desc->function != NPU_FUNC_SILU_STREAM) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->quantized_softmax != 0u &&
        desc->function != NPU_FUNC_SOFTMAX) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->quantized_norm != 0u &&
        desc->function != NPU_FUNC_LAYERNORM &&
        desc->function != NPU_FUNC_RMSNORM) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->fp32_argmax_input != 0u &&
        (desc->function != NPU_FUNC_ARGMAX ||
         desc->src0.dtype != NPU_DTYPE_INT32)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->matrix_tiled_c_input > 1u ||
        (desc->matrix_tiled_c_input != 0u &&
         (desc->function != NPU_FUNC_ARGMAX ||
          (desc->src0.dtype != NPU_DTYPE_INT8 &&
           desc->src0.dtype != NPU_DTYPE_INT16) || desc->rows != 1u))) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->quantized_add == 0u &&
        desc->quantized_mul == 0u &&
        desc->quantized_requant == 0u &&
        desc->quantized_activation == 0u &&
        desc->quantized_softmax == 0u &&
        desc->quantized_norm == 0u &&
        desc->quant_params_addr != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->stats_mode != 0u &&
        desc->function != NPU_FUNC_LAYERNORM) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->valid_length > desc->length ||
        (desc->rows == 0u && desc->valid_length != 0u) ||
        (desc->rows > 0u && desc->length > 0u &&
         desc->valid_length == 0u)) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->length > NPU_REF_CME_MAX_LENGTH) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->rows > 0u && desc->length == 0u &&
        (desc->function == NPU_FUNC_SOFTMAX ||
         desc->function == NPU_FUNC_LAYERNORM ||
         desc->function == NPU_FUNC_RMSNORM ||
         desc->function == NPU_FUNC_STAT_SUM ||
         desc->function == NPU_FUNC_STAT_MAX ||
         desc->function == NPU_FUNC_STAT_SUMSQ ||
         desc->function == NPU_FUNC_ARGMAX)) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (desc->src0.space != NPU_SPACE_L1 ||
        desc->dst.space != NPU_SPACE_L1 ||
        !npu_dtype_valid(desc->src0.dtype) ||
        !npu_dtype_valid(desc->dst.dtype)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->src0_zero_point != 0 ||
        desc->src1_zero_point != 0 ||
        desc->src2_zero_point != 0 ||
        desc->dst_zero_point != 0) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->scratch_request_elems >
        model->config.cme_scratch_elems) {
        return NPU_STATUS_BAD_DESC;
    }
    if ((desc->function == NPU_FUNC_SIGMOID ||
         desc->function == NPU_FUNC_TANH ||
         desc->function == NPU_FUNC_GELU ||
         desc->function == NPU_FUNC_SILU ||
         desc->function == NPU_FUNC_SILU_STREAM ||
         desc->function == NPU_FUNC_ADD_RESCALE ||
         desc->function == NPU_FUNC_MUL_RESCALE ||
         desc->function == NPU_FUNC_REQUANTIZE ||
         desc->function == NPU_FUNC_STAT_SUM ||
         desc->function == NPU_FUNC_STAT_MAX ||
         desc->function == NPU_FUNC_STAT_SUMSQ ||
         desc->function == NPU_FUNC_ARGMAX) &&
        desc->scratch_request_elems != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->function != NPU_FUNC_STAT_SUM &&
        desc->function != NPU_FUNC_STAT_MAX &&
        desc->function != NPU_FUNC_STAT_SUMSQ &&
        desc->function != NPU_FUNC_ARGMAX) {
        if (desc->overflow_mode != NPU_OVERFLOW_SATURATE) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->quantized_add != 0u) {
            if (desc->scale_mode != NPU_SCALE_NONE ||
                desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
                desc->src0_scale != 0.0f ||
                desc->src1_scale != 0.0f ||
                desc->src2_scale != 0.0f ||
                desc->dst_scale != 0.0f ||
                desc->src0_scale_table_addr != 0u ||
                desc->dst_scale_table_addr != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
            status = npu_qadd_params_load(model, desc->quant_params_addr,
                                          &qadd_params);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!npu_qadd_params_valid(&qadd_params, desc->dst.dtype)) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->quantized_mul != 0u) {
            if (desc->scale_mode != NPU_SCALE_NONE ||
                desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
                desc->src0_scale != 0.0f ||
                desc->src1_scale != 0.0f ||
                desc->src2_scale != 0.0f ||
                desc->dst_scale != 0.0f ||
                desc->src0_scale_table_addr != 0u ||
                desc->dst_scale_table_addr != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
            status = npu_qmul_params_load(model, desc->quant_params_addr,
                                          &qmul_params);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!npu_qmul_params_valid(&qmul_params, desc->dst.dtype)) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->quantized_requant != 0u) {
            if (desc->scale_mode != NPU_SCALE_NONE ||
                desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
                (desc->src0.dtype != NPU_DTYPE_INT8 &&
                 desc->src0.dtype != NPU_DTYPE_INT16 &&
                 desc->src0.dtype != NPU_DTYPE_INT32) ||
                (desc->dst.dtype != NPU_DTYPE_INT4 &&
                 desc->dst.dtype != NPU_DTYPE_INT8 &&
                 desc->dst.dtype != NPU_DTYPE_INT16) ||
                desc->src0_scale != 0.0f ||
                desc->src1_scale != 0.0f ||
                desc->src2_scale != 0.0f ||
                desc->dst_scale != 0.0f ||
                desc->src0_scale_table_addr != 0u ||
                desc->dst_scale_table_addr != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
            status = npu_qrequant_params_load(
                model, desc->quant_params_addr, &qrequant_params
            );
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!npu_qrequant_params_valid(
                    &qrequant_params, desc->src0.dtype, desc->dst.dtype)) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->quantized_activation != 0u) {
            if (desc->scale_mode != NPU_SCALE_NONE ||
                desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
                desc->src0.dtype != desc->dst.dtype ||
                (desc->dst.dtype != NPU_DTYPE_INT8 &&
                 desc->dst.dtype != NPU_DTYPE_INT16) ||
                desc->src0_scale != 0.0f ||
                desc->src1_scale != 0.0f ||
                desc->src2_scale != 0.0f ||
                desc->dst_scale != 0.0f ||
                desc->src0_scale_table_addr != 0u ||
                desc->dst_scale_table_addr != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
            status = npu_qact_params_load(model, desc->quant_params_addr,
                                          &qact_params);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!npu_qact_params_valid(model, &qact_params, desc->dst.dtype)) {
                return NPU_STATUS_BAD_DESC;
            }
            /*
             * QLT1 selects the hardware's static SiLU INT8 cache.  It uses
             * the QAT1 numeric layout, but deliberately has a narrower
             * descriptor contract.  Keep QAT1 on the generic QACT path.
             */
            if (qact_params.magic == NPU_QACT_LUT_PARAMS_MAGIC &&
                ((desc->function != NPU_FUNC_SILU &&
                  desc->function != NPU_FUNC_SILU_STREAM) ||
                 desc->src0.dtype != NPU_DTYPE_INT8 ||
                 desc->dst.dtype != NPU_DTYPE_INT8 ||
                 desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
                 desc->overflow_mode != NPU_OVERFLOW_SATURATE)) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->quantized_softmax != 0u) {
            if (desc->scale_mode != NPU_SCALE_NONE ||
                desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
                desc->src0.dtype != desc->dst.dtype ||
                (desc->dst.dtype != NPU_DTYPE_INT8 &&
                 desc->dst.dtype != NPU_DTYPE_INT16) ||
                desc->src0_scale != 0.0f ||
                desc->src1_scale != 0.0f ||
                desc->src2_scale != 0.0f ||
                desc->dst_scale != 0.0f ||
                desc->src0_scale_table_addr != 0u ||
                desc->dst_scale_table_addr != 0u ||
                desc->mask_mode != NPU_MASK_NONE ||
                desc->all_mask_mode != NPU_ALL_MASK_WRITE_ZERO) {
                return NPU_STATUS_BAD_DESC;
            }
            status = npu_qsoftmax_params_load(
                model, desc->quant_params_addr, &qsoftmax_params
            );
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!npu_qsoftmax_params_valid(
                    &qsoftmax_params, desc->dst.dtype)) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->quantized_norm != 0u) {
            if (desc->scale_mode != NPU_SCALE_NONE ||
                desc->round_mode != NPU_ROUND_NEAREST_EVEN ||
                desc->src0.dtype != desc->src1.dtype ||
                desc->src0.dtype != desc->dst.dtype ||
                (desc->function == NPU_FUNC_LAYERNORM &&
                 desc->src0.dtype != desc->src2.dtype) ||
                (desc->dst.dtype != NPU_DTYPE_INT8 &&
                 desc->dst.dtype != NPU_DTYPE_INT16) ||
                desc->src0_scale != 0.0f ||
                desc->src1_scale != 0.0f ||
                desc->src2_scale != 0.0f ||
                desc->dst_scale != 0.0f ||
                desc->epsilon != 0.0f ||
                desc->src0_scale_table_addr != 0u ||
                desc->dst_scale_table_addr != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
            status = npu_qnorm_params_load(
                model, desc->quant_params_addr, &qnorm_params
            );
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!npu_qnorm_params_valid(
                    &qnorm_params, desc->dst.dtype, desc->function)) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->scale_mode == NPU_SCALE_PER_TENSOR) {
            if (!npu_float_is_finite_positive(desc->src0_scale) ||
                !npu_float_is_finite_positive(desc->dst_scale) ||
                desc->src0_scale_table_addr != 0u ||
                desc->dst_scale_table_addr != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
        } else if (desc->scale_mode == NPU_SCALE_PER_FEATURE) {
            if (!(desc->function == NPU_FUNC_SIGMOID ||
                  desc->function == NPU_FUNC_TANH ||
                  desc->function == NPU_FUNC_GELU ||
                  desc->function == NPU_FUNC_SILU ||
                  desc->function == NPU_FUNC_SILU_STREAM ||
                  desc->function == NPU_FUNC_LAYERNORM ||
                  desc->function == NPU_FUNC_RMSNORM ||
                  desc->function == NPU_FUNC_ADD_RESCALE) ||
                desc->src0_scale != 0.0f ||
                desc->dst_scale != 0.0f ||
                (desc->src0_scale_table_addr & 3u) != 0u ||
                (desc->dst_scale_table_addr & 3u) != 0u) {
                return NPU_STATUS_BAD_DESC;
            }
            table_bytes = (uint64_t)desc->length * 4u;
            if (!npu_memory_range_valid(model, NPU_SPACE_L1,
                                        desc->src0_scale_table_addr,
                                        table_bytes) ||
                !npu_memory_range_valid(model, NPU_SPACE_L1,
                                        desc->dst_scale_table_addr,
                                        table_bytes)) {
                return NPU_STATUS_ADDR_FAULT;
            }
            for (element = 0u; element < desc->length; element++) {
                if (npu_complex_table_scale(
                        model, desc->src0_scale_table_addr,
                        element, &table_scale) != NPU_STATUS_SUCCESS ||
                    npu_complex_table_scale(
                        model, desc->dst_scale_table_addr,
                        element, &table_scale) != NPU_STATUS_SUCCESS) {
                    return NPU_STATUS_BAD_DESC;
                }
            }
        } else {
            return NPU_STATUS_BAD_DESC;
        }
    }
    if (desc->function == NPU_FUNC_ADD_RESCALE ||
        desc->function == NPU_FUNC_MUL_RESCALE) {
        if (desc->src1.space != NPU_SPACE_L1 ||
            !npu_dtype_valid(desc->src1.dtype) ||
            ((desc->quantized_add != 0u || desc->quantized_mul != 0u) &&
             (desc->src0.dtype != desc->src1.dtype ||
              desc->src0.dtype != desc->dst.dtype ||
              (desc->dst.dtype != NPU_DTYPE_INT8 &&
               desc->dst.dtype != NPU_DTYPE_INT16))) ||
            (desc->quantized_add == 0u && desc->quantized_mul == 0u &&
             (!npu_float_is_finite_positive(desc->src1_scale) ||
              desc->src1_broadcast != NPU_BROADCAST_NONE ||
              desc->quant_params_addr != 0u))) {
            return NPU_STATUS_BAD_DESC;
        }
    }
    if (desc->function == NPU_FUNC_LAYERNORM ||
        desc->function == NPU_FUNC_RMSNORM) {
        if (desc->src1.space != NPU_SPACE_L1 ||
            !npu_dtype_valid(desc->src1.dtype) ||
            (desc->quantized_norm == 0u &&
             (!npu_float_is_finite_positive(desc->src1_scale) ||
              !npu_float_is_finite_positive(desc->epsilon)))) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->function == NPU_FUNC_LAYERNORM &&
            (desc->beta_enable == 0u ||
             desc->src2.space != NPU_SPACE_L1 ||
             !npu_dtype_valid(desc->src2.dtype) ||
             (desc->quantized_norm == 0u &&
              !npu_float_is_finite_positive(desc->src2_scale)))) {
            return NPU_STATUS_BAD_DESC;
        }
        if (desc->function == NPU_FUNC_RMSNORM &&
            (desc->beta_enable != 0u ||
             desc->src2.addr != 0u ||
             desc->src2_scale != 0.0f ||
             desc->src2_zero_point != 0)) {
            return NPU_STATUS_BAD_DESC;
        }
        /* INT32 normalization containers have a deliberately narrow ABI:
         * they hold IEEE binary32 payloads, not fixed-point integers.  The
         * explicit all-ones scale contract prevents a descriptor typo from
         * silently interpreting a raw float bit-pattern as a 2^31-scale
         * integer.  This is the high-precision boundary used between MQR4
         * and the floating Complex block. */
        if (desc->fp32_src0_i32 != 0u) {
            if (desc->src0.dtype != NPU_DTYPE_INT32 ||
                desc->src1.dtype != NPU_DTYPE_INT32 ||
                desc->dst.dtype != NPU_DTYPE_INT32 ||
                desc->quantized_norm != 0u ||
                desc->src0_scale != 1.0f || desc->src1_scale != 1.0f ||
                desc->dst_scale != 1.0f ||
                desc->src0_zero_point != 0 ||
                desc->src1_zero_point != 0 ||
                desc->dst_zero_point != 0 ||
                (desc->function == NPU_FUNC_LAYERNORM &&
                 (desc->src2.dtype != NPU_DTYPE_INT32 ||
                  desc->src2_scale != 1.0f ||
                  desc->src2_zero_point != 0))) {
                return NPU_STATUS_BAD_DESC;
            }
        }
    }
    if (desc->function == NPU_FUNC_STAT_SUM ||
        desc->function == NPU_FUNC_STAT_MAX ||
        desc->function == NPU_FUNC_STAT_SUMSQ ||
        desc->function == NPU_FUNC_ARGMAX) {
        if (desc->scale_mode != NPU_SCALE_NONE ||
            desc->src0_scale != 0.0f ||
            desc->src1_scale != 0.0f ||
            desc->src2_scale != 0.0f ||
            desc->dst_scale != 0.0f ||
            desc->src0_scale_table_addr != 0u ||
            desc->dst_scale_table_addr != 0u ||
            desc->epsilon != 0.0f ||
            desc->input_clip_min != 0.0f ||
            desc->input_clip_max != 0.0f ||
            desc->mask_mode != NPU_MASK_NONE ||
            desc->dst.dtype != NPU_DTYPE_INT32) {
            return NPU_STATUS_BAD_DESC;
        }
    } else if (desc->function == NPU_FUNC_LAYERNORM ||
               desc->function == NPU_FUNC_RMSNORM) {
        if (desc->input_clip_min != 0.0f ||
            desc->input_clip_max != 0.0f ||
            desc->mask_mode != NPU_MASK_NONE) {
            return NPU_STATUS_BAD_DESC;
        }
    } else if (desc->function == NPU_FUNC_ADD_RESCALE ||
               desc->function == NPU_FUNC_MUL_RESCALE ||
               desc->function == NPU_FUNC_REQUANTIZE) {
        if (desc->epsilon != 0.0f ||
            desc->input_clip_min != 0.0f ||
            desc->input_clip_max != 0.0f ||
            desc->mask_mode != NPU_MASK_NONE) {
            return NPU_STATUS_BAD_DESC;
        }
    } else if (desc->quantized_activation != 0u) {
        if (desc->epsilon != 0.0f ||
            desc->input_clip_min != 0.0f ||
            desc->input_clip_max != 0.0f ||
            desc->mask_mode != NPU_MASK_NONE) {
            return NPU_STATUS_BAD_DESC;
        }
    } else {
        if (desc->epsilon != 0.0f ||
            !npu_float_is_finite(desc->input_clip_min) ||
            !npu_float_is_finite(desc->input_clip_max) ||
            !(desc->input_clip_min < desc->input_clip_max)) {
            return NPU_STATUS_BAD_DESC;
        }
    }
    if (desc->function != NPU_FUNC_SOFTMAX &&
        desc->all_mask_mode != NPU_ALL_MASK_WRITE_ZERO) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->mask_mode == NPU_MASK_BOOLEAN &&
        (desc->mask.space != NPU_SPACE_L1 ||
         desc->mask.dtype != NPU_DTYPE_INT8)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->mask_mode == NPU_MASK_VALID_LENGTH &&
        (desc->valid_lengths.space != NPU_SPACE_L1 ||
         desc->valid_lengths.dtype != NPU_DTYPE_INT32)) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->mask_mode == NPU_MASK_CAUSAL) {
        return NPU_STATUS_ILLEGAL_OPCODE;
    }
    return NPU_STATUS_SUCCESS;
}

static float npu_complex_activation(npu_function_t function, float x)
{
    if (function == NPU_FUNC_SIGMOID) {
        return npu_sigmoid_approx(x);
    }
    if (function == NPU_FUNC_TANH) {
        return npu_tanh_approx(x);
    }
    if (function == NPU_FUNC_GELU) {
        return npu_gelu_approx(x);
    }
    return npu_silu_approx(x);
}

static npu_status_t npu_complex_qact_lut_rows(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    const npu_qact_params_t *params,
    uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    uint32_t index;
    int32_t input;
    int32_t output;
    uint8_t raw;
    npu_status_t status;

    for (row = 0u; row < desc->rows; row++) {
        row_length = npu_complex_row_length(desc, row);
        for (element = 0u; element < row_length; element++) {
            status = npu_tensor_read(
                model, &desc->src0, 0u, row, element, &input);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            index = (uint32_t)(input + 128);
            status = npu_memory_read_u8(
                model, NPU_SPACE_L1, params->lut_addr + index, &raw);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            output = (int32_t)(int8_t)raw;
            status = npu_tensor_write(
                model, &desc->dst, 0u, row, element, output);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_activation_rows(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    float x;
    float y;
    float src_scale;
    float dst_scale;
    npu_status_t status;

    for (row = 0u; row < desc->rows; row++) {
        row_length = npu_complex_row_length(desc, row);
        for (element = 0u; element < row_length; element++) {
            status = npu_complex_src0_scale(model, desc, element,
                                            &src_scale);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_complex_dst_scale(model, desc, element,
                                           &dst_scale);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (desc->fp32_src0_i32 != 0u) {
                npu_complex_float_bits_t bits;
                int32_t raw = 0;
                status = npu_tensor_read(model, &desc->src0, 0u,
                                         row, element, &raw);
                bits.bits = (uint32_t)raw;
                x = bits.value;
                if (status == NPU_STATUS_SUCCESS && !isfinite(x))
                    status = NPU_STATUS_NUMERIC_EXCEPTION;
            } else {
            status = npu_complex_i2f(model, &desc->src0, row, element,
                                     src_scale,
                                     desc->src0_zero_point, &x);
            }
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (x < desc->input_clip_min) {
                npu_engine_data_record_cme_numeric(
                    model,
                    NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
                x = desc->input_clip_min;
            } else if (x > desc->input_clip_max) {
                npu_engine_data_record_cme_numeric(
                    model,
                    NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
                x = desc->input_clip_max;
            }
            y = npu_complex_activation(desc->function, x);
            if (npu_float_is_nan(y)) {
                npu_engine_data_record_cme_numeric(
                    model, NPU_ENGINE_DATA_CME_FP_NAN);
            } else if (npu_float_is_infinite(y)) {
                npu_engine_data_record_cme_numeric(
                    model,
                    NPU_ENGINE_DATA_CME_FP_INF |
                        NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
            }
            if (desc->fp32_src0_i32 != 0u) {
                npu_complex_float_bits_t bits;
                bits.value = y;
                status = npu_tensor_write(model, &desc->dst, 0u,
                                          row, element, (int32_t)bits.bits);
            } else {
            status = npu_complex_f2i(model, &desc->dst, row, element,
                                     y, dst_scale,
                                     desc->dst_zero_point,
                                     desc->round_mode,
                                     desc->overflow_mode,
                                     desc->strict_numeric);
            }
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_mask_valid(const npu_model_t *model,
                                           const npu_complex_desc_t *desc,
                                           uint32_t row,
                                           uint32_t element,
                                           int *valid)
{
    int32_t mask;
    int32_t valid_length;
    npu_status_t status;

    if (desc->mask_mode == NPU_MASK_NONE) {
        *valid = 1;
        return NPU_STATUS_SUCCESS;
    }
    if (desc->mask_mode == NPU_MASK_BOOLEAN) {
        status = npu_tensor_read(model, &desc->mask, 0u,
                                 row, element, &mask);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        *valid = mask != 0;
        return NPU_STATUS_SUCCESS;
    }
    if (desc->mask_mode == NPU_MASK_VALID_LENGTH) {
        status = npu_tensor_read(model, &desc->valid_lengths, 0u,
                                 row, 0u, &valid_length);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (valid_length < 0 ||
            (uint32_t)valid_length > npu_complex_row_length(desc, row)) {
            return NPU_STATUS_BAD_SHAPE;
        }
        *valid = element < (uint32_t)valid_length;
        return NPU_STATUS_SUCCESS;
    }
    return NPU_STATUS_ILLEGAL_OPCODE;
}

static npu_status_t npu_complex_write_masked_zero(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint32_t row,
    uint32_t length,
    uint64_t *progress)
{
    uint32_t element;
    int32_t output;
    npu_status_t status;

    status = npu_cast_integer(model, desc->dst_zero_point,
                              desc->dst.dtype,
                              desc->overflow_mode, &output);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    for (element = 0u; element < length; element++) {
        status = npu_tensor_write(model, &desc->dst, 0u,
                                  row, element, output);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        (*progress)++;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_softmax(npu_model_t *model,
                                        const npu_complex_desc_t *desc,
                                        uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    float x;
    float maximum;
    float difference;
    float exponential;
    float sum;
    float lane_sum[NPU_REF_CME_LANES];
    float inverse;
    int valid;
    int any_valid;
    int32_t zero_output;
    npu_status_t status;
    uint32_t lane;

    status = npu_cast_integer(model, desc->dst_zero_point,
                              desc->dst.dtype,
                              desc->overflow_mode, &zero_output);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }

    for (row = 0u; row < desc->rows; row++) {
        if (row != 0u &&
            !npu_model_trace_next_read_pass(model)) {
            return NPU_STATUS_BUS_SLVERR;
        }
        row_length = npu_complex_row_length(desc, row);
        if (row_length == 0u) {
            continue;
        }

        any_valid = 0;
        maximum = 0.0f;
        for (element = 0u; element < row_length; element++) {
            status = npu_complex_mask_valid(model, desc, row,
                                            element, &valid);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!valid) {
                continue;
            }
            status = npu_complex_i2f(model, &desc->src0, row, element,
                                     desc->src0_scale,
                                     desc->src0_zero_point, &x);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!any_valid || x > maximum) {
                maximum = x;
            }
            any_valid = 1;
        }

        if (!any_valid) {
            model->perf.all_mask_row_count++;
            npu_engine_data_record_cme_numeric(
                model, NPU_ENGINE_DATA_CME_ALL_MASK);
            if (desc->all_mask_mode == NPU_ALL_MASK_ERROR) {
                return NPU_STATUS_NUMERIC_EXCEPTION;
            }
            status = npu_complex_write_masked_zero(model, desc, row,
                                                   row_length, progress);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            continue;
        }

        if (!npu_model_trace_next_read_pass(model)) {
            return NPU_STATUS_BUS_SLVERR;
        }
        for (lane = 0u; lane < NPU_REF_CME_LANES; lane++) {
            lane_sum[lane] = 0.0f;
        }
        for (element = 0u; element < row_length; element++) {
            status = npu_complex_mask_valid(model, desc, row,
                                            element, &valid);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!valid) {
                continue;
            }
            status = npu_complex_i2f(model, &desc->src0, row, element,
                                     desc->src0_scale,
                                     desc->src0_zero_point, &x);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            difference = npu_fp32_sub_saturating(
                model, x, maximum);
            if (difference < desc->input_clip_min) {
                npu_engine_data_record_cme_numeric(
                    model,
                    NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
                difference = desc->input_clip_min;
            }
            if (difference > 0.0f) {
                npu_engine_data_record_cme_numeric(
                    model,
                    NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
                difference = 0.0f;
            }
            lane = element & (NPU_REF_CME_LANES - 1u);
            lane_sum[lane] = npu_fp32_add_saturating(
                model, lane_sum[lane],
                npu_exp_approx(difference));
        }
        sum = npu_fp32_add_saturating(
            model,
            npu_fp32_add_saturating(
                model, lane_sum[0], lane_sum[1]),
            npu_fp32_add_saturating(
                model, lane_sum[2], lane_sum[3]));
        inverse = npu_complex_reciprocal(model, sum);

        if (!npu_model_trace_next_read_pass(model)) {
            return NPU_STATUS_BUS_SLVERR;
        }
        for (element = 0u; element < row_length; element++) {
            status = npu_complex_mask_valid(model, desc, row,
                                            element, &valid);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (!valid) {
                status = npu_tensor_write(model, &desc->dst, 0u,
                                          row, element, zero_output);
            } else {
                status = npu_complex_i2f(model, &desc->src0, row,
                                         element, desc->src0_scale,
                                         desc->src0_zero_point, &x);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                difference = npu_fp32_sub_saturating(
                    model, x, maximum);
                if (difference < desc->input_clip_min) {
                    npu_engine_data_record_cme_numeric(
                        model,
                        NPU_ENGINE_DATA_CME_OUTPUT_RANGE);
                    difference = desc->input_clip_min;
                }
                exponential = npu_exp_approx(difference);
                status = npu_complex_f2i(model, &desc->dst, row,
                                         element,
                                         npu_fp32_mul_saturating(
                                             model, exponential,
                                             inverse),
                                         desc->dst_scale,
                                         desc->dst_zero_point,
                                         desc->round_mode,
                                         desc->overflow_mode,
                                         desc->strict_numeric);
            }
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static int npu_complex_norm_raw_fp32(const npu_complex_desc_t *desc)
{
    return desc->fp32_src0_i32 != 0u &&
           desc->src0.dtype == NPU_DTYPE_INT32 &&
           desc->src1.dtype == NPU_DTYPE_INT32 &&
           desc->dst.dtype == NPU_DTYPE_INT32;
}

static npu_status_t npu_complex_norm_read(
    npu_model_t *model, const npu_complex_desc_t *desc,
    const npu_tensor_t *tensor, uint32_t row, uint32_t element,
    float scale, int32_t zero_point, float *value)
{
    int32_t integer;
    npu_complex_float_bits_t bits;
    npu_status_t status;

    status = npu_tensor_read(model, tensor, 0u, row, element, &integer);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (npu_complex_norm_raw_fp32(desc)) {
        bits.bits = (uint32_t)integer;
        if (!npu_float_is_finite(bits.value)) return NPU_STATUS_NUMERIC_EXCEPTION;
        *value = bits.value;
        return NPU_STATUS_SUCCESS;
    }
    return npu_complex_i2f(model, tensor, row, element, scale,
                           zero_point, value);
}

static npu_status_t npu_complex_norm_write(
    npu_model_t *model, const npu_complex_desc_t *desc,
    uint32_t row, uint32_t element, float value,
    float scale, int32_t zero_point)
{
    npu_complex_float_bits_t bits;

    if (npu_complex_norm_raw_fp32(desc)) {
        if (!npu_float_is_finite(value)) return NPU_STATUS_NUMERIC_EXCEPTION;
        bits.value = value;
        return npu_tensor_write(model, &desc->dst, 0u, row, element,
                                (int32_t)bits.bits);
    }
    return npu_complex_f2i(model, &desc->dst, row, element, value, scale,
                           zero_point, desc->round_mode,
                           desc->overflow_mode, desc->strict_numeric);
}

static npu_status_t npu_complex_norm(npu_model_t *model,
                                     const npu_complex_desc_t *desc,
                                     uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    float x;
    float gamma;
    float beta;
    float mean = 0.0f;
    float sum;
    float square_sum;
    float lane_sum[NPU_REF_CME_LANES];
    float variance;
    float inverse = 0.0f;
    float normalized;
    float src_scale;
    float dst_scale;
    float delta;
    npu_status_t status;
    uint32_t lane;

    for (row = 0u; row < desc->rows; row++) {
        if (row != 0u &&
            !npu_model_trace_next_read_pass(model)) {
            return NPU_STATUS_BUS_SLVERR;
        }
        row_length = npu_complex_row_length(desc, row);
        if (row_length == 0u) {
            return NPU_STATUS_BAD_SHAPE;
        }
        if (desc->function == NPU_FUNC_LAYERNORM &&
            desc->stats_mode == 1u) {
            mean = 0.0f;
            square_sum = 0.0f;
            for (element = 0u; element < row_length; element++) {
                status = npu_complex_src0_scale(model, desc, element,
                                                &src_scale);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                status = npu_complex_norm_read(model, desc, &desc->src0,
                                               row, element, src_scale,
                                               desc->src0_zero_point, &x);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                delta = npu_fp32_sub_saturating(
                    model, x, mean);
                mean = npu_fp32_add_saturating(
                    model, mean,
                    npu_fp32_mul_saturating(
                        model, delta,
                        npu_complex_reciprocal(
                            model,
                            (float)(element + 1u))));
                square_sum = npu_fp32_add_saturating(
                    model, square_sum,
                    npu_fp32_mul_saturating(
                        model, delta,
                        npu_fp32_sub_saturating(
                            model, x, mean)));
            }
            variance = npu_fp32_mul_saturating(
                model, square_sum,
                npu_complex_reciprocal(
                    model, (float)row_length));
            if (variance < 0.0f) {
                variance = 0.0f;
            }
            inverse = npu_complex_rsqrt(
                model,
                npu_fp32_add_saturating(
                    model, variance, desc->epsilon));
        } else {
            for (lane = 0u; lane < NPU_REF_CME_LANES; lane++) {
                lane_sum[lane] = 0.0f;
            }
            for (element = 0u; element < row_length; element++) {
                status = npu_complex_src0_scale(model, desc, element,
                                                &src_scale);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                status = npu_complex_norm_read(model, desc, &desc->src0,
                                               row, element, src_scale,
                                               desc->src0_zero_point, &x);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                lane = element & (NPU_REF_CME_LANES - 1u);
                if (desc->function == NPU_FUNC_LAYERNORM) {
                    lane_sum[lane] = npu_fp32_add_saturating(
                        model, lane_sum[lane], x);
                } else {
                    lane_sum[lane] = npu_fp32_add_saturating(
                        model, lane_sum[lane],
                        npu_fp32_mul_saturating(
                            model, x, x));
                }
            }
        }

        if (desc->function == NPU_FUNC_LAYERNORM &&
            desc->stats_mode == 0u) {
            sum = npu_fp32_add_saturating(
                model,
                npu_fp32_add_saturating(
                    model, lane_sum[0], lane_sum[1]),
                npu_fp32_add_saturating(
                    model, lane_sum[2], lane_sum[3]));
            mean = npu_fp32_mul_saturating(
                model, sum,
                npu_complex_reciprocal(
                    model, (float)row_length));
            if (!npu_model_trace_next_read_pass(model)) {
                return NPU_STATUS_BUS_SLVERR;
            }
            for (lane = 0u; lane < NPU_REF_CME_LANES; lane++) {
                lane_sum[lane] = 0.0f;
            }
            for (element = 0u; element < row_length; element++) {
                status = npu_complex_src0_scale(model, desc, element,
                                                &src_scale);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                status = npu_complex_norm_read(model, desc, &desc->src0,
                                               row, element, src_scale,
                                               desc->src0_zero_point, &x);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                lane = element & (NPU_REF_CME_LANES - 1u);
                delta = npu_fp32_sub_saturating(
                    model, x, mean);
                lane_sum[lane] = npu_fp32_add_saturating(
                    model, lane_sum[lane],
                    npu_fp32_mul_saturating(
                        model, delta, delta));
            }
            square_sum = npu_fp32_add_saturating(
                model,
                npu_fp32_add_saturating(
                    model, lane_sum[0], lane_sum[1]),
                npu_fp32_add_saturating(
                    model, lane_sum[2], lane_sum[3]));
            variance = npu_fp32_mul_saturating(
                model, square_sum,
                npu_complex_reciprocal(
                    model, (float)row_length));
            if (variance < 0.0f) {
                variance = 0.0f;
            }
            inverse = npu_complex_rsqrt(
                model,
                npu_fp32_add_saturating(
                    model, variance, desc->epsilon));
        } else if (desc->function == NPU_FUNC_RMSNORM) {
            mean = 0.0f;
            square_sum = npu_fp32_add_saturating(
                model,
                npu_fp32_add_saturating(
                    model, lane_sum[0], lane_sum[1]),
                npu_fp32_add_saturating(
                    model, lane_sum[2], lane_sum[3]));
            inverse = npu_complex_rsqrt(
                model,
                npu_fp32_add_saturating(
                    model,
                    npu_fp32_mul_saturating(
                        model, square_sum,
                        npu_complex_reciprocal(
                            model,
                            (float)row_length)),
                    desc->epsilon));
        }

        if (!npu_model_trace_next_read_pass(model)) {
            return NPU_STATUS_BUS_SLVERR;
        }
        for (element = 0u; element < row_length; element++) {
            status = npu_complex_src0_scale(model, desc, element,
                                            &src_scale);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_complex_dst_scale(model, desc, element,
                                           &dst_scale);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_complex_norm_read(model, desc, &desc->src0,
                                           row, element, src_scale,
                                           desc->src0_zero_point, &x);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_complex_norm_read(model, desc, &desc->src1, 0u,
                                           element, desc->src1_scale,
                                           desc->src1_zero_point, &gamma);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            beta = 0.0f;
            if (desc->function == NPU_FUNC_LAYERNORM) {
                status = npu_complex_norm_read(model, desc, &desc->src2,
                                               0u, element, desc->src2_scale,
                                               desc->src2_zero_point, &beta);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            }
            normalized = npu_fp32_add_saturating(
                model,
                npu_fp32_mul_saturating(
                    model,
                    npu_fp32_mul_saturating(
                        model, gamma,
                        npu_fp32_sub_saturating(
                            model, x, mean)),
                    inverse),
                beta);
            status = npu_complex_norm_write(model, desc, row, element,
                                            normalized, dst_scale,
                                            desc->dst_zero_point);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static void npu_complex_slice_reset(npu_model_t *model,
                                    uint8_t opcode,
                                    const npu_complex_desc_t *desc)
{
    uint32_t lane;

    for (lane = 0u; lane < NPU_REF_CME_LANES; lane++) {
        model->cme_slice_lane_sum[lane] = 0.0f;
    }
    model->cme_slice_max = 0.0f;
    model->cme_slice_mean = 0.0f;
    model->cme_slice_inverse = 0.0f;
    model->cme_slice_integer = 0;
    model->cme_slice_sumsq = 0u;
    model->cme_slice_fp32_sum_bits = 0u;
    model->cme_slice_sum_wide = 0u;
    model->cme_slice_fp16_special = 0u;
    model->cme_slice_argmax_index = 0u;
    model->cme_slice_argmax_value_bits = 0u;
    model->cme_slice_total_count = 0u;
    model->cme_slice_phase_count = 0u;
    model->cme_slice_output_count = 0u;
    model->cme_slice_any_valid = 0u;
    model->cme_slice_sumsq_overflow = 0u;
    model->cme_slice_active = 1u;
    model->cme_slice_opcode = opcode;
    model->cme_slice_function = (uint8_t)desc->function;
    model->cme_slice_dtype = (uint8_t)desc->src0.dtype;
    model->cme_slice_argmax_fp32 = desc->fp32_argmax_input;
    model->cme_slice_argmax_tiled_c = desc->matrix_tiled_c_input;
    model->cme_slice_qparams_addr = desc->quant_params_addr;
    model->cme_slice_expected_role =
        NPU_COMPLEX_SLICE_REDUCE0_PARTIAL;
}

static npu_status_t npu_complex_slice_check(
    npu_model_t *model,
    uint8_t opcode,
    const npu_complex_desc_t *desc)
{
    uint8_t role = desc->slice_role;

    if (model->cme_slice_active == 0u) {
        if (role != NPU_COMPLEX_SLICE_REDUCE0_PARTIAL &&
            role != NPU_COMPLEX_SLICE_REDUCE0_FINAL) {
            return NPU_STATUS_BAD_DESC;
        }
        npu_complex_slice_reset(model, opcode, desc);
    } else if (model->cme_slice_opcode != opcode ||
               model->cme_slice_function != (uint8_t)desc->function ||
               model->cme_slice_dtype != (uint8_t)desc->src0.dtype ||
               model->cme_slice_argmax_fp32 != desc->fp32_argmax_input ||
               model->cme_slice_argmax_tiled_c !=
                   desc->matrix_tiled_c_input ||
               model->cme_slice_qparams_addr != desc->quant_params_addr ||
               (role != model->cme_slice_expected_role &&
                role != model->cme_slice_expected_role + 1u)) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static float npu_complex_slice_lane_total(npu_model_t *model)
{
    return npu_fp32_add_saturating(
        model,
        npu_fp32_add_saturating(
            model, model->cme_slice_lane_sum[0],
            model->cme_slice_lane_sum[1]),
        npu_fp32_add_saturating(
            model, model->cme_slice_lane_sum[2],
            model->cme_slice_lane_sum[3]));
}

static void npu_complex_slice_clear_lanes(npu_model_t *model)
{
    uint32_t lane;
    for (lane = 0u; lane < NPU_REF_CME_LANES; lane++) {
        model->cme_slice_lane_sum[lane] = 0.0f;
    }
    model->cme_slice_phase_count = 0u;
}

static npu_status_t npu_complex_softmax_slice(
    npu_model_t *model,
    uint8_t opcode,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t element;
    uint32_t count;
    uint32_t lane;
    float x;
    float difference;
    float exponential;
    npu_status_t status;

    status = npu_complex_slice_check(model, opcode, desc);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_PARTIAL ||
        desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_FINAL) {
        count = model->cme_slice_total_count;
        if (count > 4096u - desc->length ||
            (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_PARTIAL &&
             count + desc->length >= 4096u)) {
            return NPU_STATUS_BAD_SHAPE;
        }
        for (element = 0u; element < desc->length; element++) {
            status = npu_complex_i2f(
                model, &desc->src0, 0u, element, desc->src0_scale,
                desc->src0_zero_point, &x);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (model->cme_slice_any_valid == 0u ||
                x > model->cme_slice_max) {
                model->cme_slice_max = x;
            }
            model->cme_slice_any_valid = 1u;
        }
        model->cme_slice_total_count = count + desc->length;
        if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_FINAL) {
            npu_complex_slice_clear_lanes(model);
            model->cme_slice_expected_role =
                NPU_COMPLEX_SLICE_REDUCE1_PARTIAL;
        }
        return NPU_STATUS_SUCCESS;
    }
    if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE1_PARTIAL ||
        desc->slice_role == NPU_COMPLEX_SLICE_REDUCE1_FINAL) {
        count = model->cme_slice_phase_count;
        if (desc->length > model->cme_slice_total_count ||
            count > model->cme_slice_total_count - desc->length ||
            (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE1_PARTIAL &&
             count + desc->length >= model->cme_slice_total_count)) {
            return NPU_STATUS_BAD_SHAPE;
        }
        for (element = 0u; element < desc->length; element++) {
            status = npu_complex_i2f(
                model, &desc->src0, 0u, element, desc->src0_scale,
                desc->src0_zero_point, &x);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            difference = npu_fp32_sub_saturating(
                model, x, model->cme_slice_max);
            if (difference < desc->input_clip_min) {
                difference = desc->input_clip_min;
            }
            if (difference > 0.0f) {
                difference = 0.0f;
            }
            lane = (count + element) & (NPU_REF_CME_LANES - 1u);
            model->cme_slice_lane_sum[lane] =
                npu_fp32_add_saturating(
                    model, model->cme_slice_lane_sum[lane],
                    npu_exp_approx(difference));
        }
        model->cme_slice_phase_count = count + desc->length;
        if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE1_FINAL) {
            if (model->cme_slice_phase_count !=
                model->cme_slice_total_count) {
                return NPU_STATUS_BAD_SHAPE;
            }
            model->cme_slice_inverse = npu_complex_reciprocal(
                model, npu_complex_slice_lane_total(model));
            model->cme_slice_output_count = 0u;
            model->cme_slice_expected_role =
                NPU_COMPLEX_SLICE_OUTPUT_PARTIAL;
        }
        return NPU_STATUS_SUCCESS;
    }

    count = model->cme_slice_output_count;
    if (desc->length > model->cme_slice_total_count ||
        count > model->cme_slice_total_count - desc->length ||
        (desc->slice_role == NPU_COMPLEX_SLICE_OUTPUT_FINAL &&
         count + desc->length != model->cme_slice_total_count) ||
        (desc->slice_role == NPU_COMPLEX_SLICE_OUTPUT_PARTIAL &&
         count + desc->length >= model->cme_slice_total_count)) {
        return NPU_STATUS_BAD_SHAPE;
    }
    for (element = 0u; element < desc->length; element++) {
        status = npu_complex_i2f(
            model, &desc->src0, 0u, element, desc->src0_scale,
            desc->src0_zero_point, &x);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        difference = npu_fp32_sub_saturating(
            model, x, model->cme_slice_max);
        if (difference < desc->input_clip_min) {
            difference = desc->input_clip_min;
        }
        exponential = npu_exp_approx(difference);
        status = npu_complex_f2i(
            model, &desc->dst, 0u, element,
            npu_fp32_mul_saturating(
                model, exponential, model->cme_slice_inverse),
            desc->dst_scale, desc->dst_zero_point, desc->round_mode,
            desc->overflow_mode, desc->strict_numeric);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        (*progress)++;
    }
    model->cme_slice_output_count = count + desc->length;
    if (desc->slice_role == NPU_COMPLEX_SLICE_OUTPUT_FINAL) {
        model->cme_slice_active = 0u;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_norm_slice(
    npu_model_t *model,
    uint8_t opcode,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t element;
    uint32_t count;
    uint32_t lane;
    float x;
    float gamma;
    float beta;
    float term;
    npu_status_t status;

    status = npu_complex_slice_check(model, opcode, desc);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_PARTIAL ||
        desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_FINAL) {
        count = model->cme_slice_total_count;
        if (count > 4096u - desc->length ||
            (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_PARTIAL &&
             count + desc->length >= 4096u)) {
            return NPU_STATUS_BAD_SHAPE;
        }
        for (element = 0u; element < desc->length; element++) {
            status = npu_complex_norm_read(
                model, desc, &desc->src0, 0u, element, desc->src0_scale,
                desc->src0_zero_point, &x);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            term = desc->function == NPU_FUNC_RMSNORM
                ? npu_fp32_mul_saturating(model, x, x) : x;
            lane = (count + element) & (NPU_REF_CME_LANES - 1u);
            model->cme_slice_lane_sum[lane] =
                npu_fp32_add_saturating(
                    model, model->cme_slice_lane_sum[lane], term);
        }
        model->cme_slice_total_count = count + desc->length;
        if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_FINAL) {
            term = npu_complex_slice_lane_total(model);
            if (desc->function == NPU_FUNC_RMSNORM) {
                model->cme_slice_inverse = npu_complex_rsqrt(
                    model,
                    npu_fp32_add_saturating(
                        model,
                        npu_fp32_mul_saturating(
                            model, term,
                            npu_complex_reciprocal(
                                model,
                                (float)model->cme_slice_total_count)),
                        desc->epsilon));
                model->cme_slice_output_count = 0u;
                model->cme_slice_expected_role =
                    NPU_COMPLEX_SLICE_OUTPUT_PARTIAL;
            } else {
                model->cme_slice_mean = npu_fp32_mul_saturating(
                    model, term,
                    npu_complex_reciprocal(
                        model, (float)model->cme_slice_total_count));
                npu_complex_slice_clear_lanes(model);
                model->cme_slice_expected_role =
                    NPU_COMPLEX_SLICE_REDUCE1_PARTIAL;
            }
        }
        return NPU_STATUS_SUCCESS;
    }
    if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE1_PARTIAL ||
        desc->slice_role == NPU_COMPLEX_SLICE_REDUCE1_FINAL) {
        count = model->cme_slice_phase_count;
        if (desc->function != NPU_FUNC_LAYERNORM ||
            desc->length > model->cme_slice_total_count ||
            count > model->cme_slice_total_count - desc->length ||
            (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE1_PARTIAL &&
             count + desc->length >= model->cme_slice_total_count)) {
            return NPU_STATUS_BAD_SHAPE;
        }
        for (element = 0u; element < desc->length; element++) {
            status = npu_complex_norm_read(
                model, desc, &desc->src0, 0u, element, desc->src0_scale,
                desc->src0_zero_point, &x);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            term = npu_fp32_sub_saturating(
                model, x, model->cme_slice_mean);
            term = npu_fp32_mul_saturating(model, term, term);
            lane = (count + element) & (NPU_REF_CME_LANES - 1u);
            model->cme_slice_lane_sum[lane] =
                npu_fp32_add_saturating(
                    model, model->cme_slice_lane_sum[lane], term);
        }
        model->cme_slice_phase_count = count + desc->length;
        if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE1_FINAL) {
            if (model->cme_slice_phase_count !=
                model->cme_slice_total_count) {
                return NPU_STATUS_BAD_SHAPE;
            }
            model->cme_slice_inverse = npu_complex_rsqrt(
                model,
                npu_fp32_add_saturating(
                    model,
                    npu_fp32_mul_saturating(
                        model, npu_complex_slice_lane_total(model),
                        npu_complex_reciprocal(
                            model, (float)model->cme_slice_total_count)),
                    desc->epsilon));
            model->cme_slice_output_count = 0u;
            model->cme_slice_expected_role =
                NPU_COMPLEX_SLICE_OUTPUT_PARTIAL;
        }
        return NPU_STATUS_SUCCESS;
    }

    count = model->cme_slice_output_count;
    if (desc->length > model->cme_slice_total_count ||
        count > model->cme_slice_total_count - desc->length ||
        (desc->slice_role == NPU_COMPLEX_SLICE_OUTPUT_FINAL &&
         count + desc->length != model->cme_slice_total_count) ||
        (desc->slice_role == NPU_COMPLEX_SLICE_OUTPUT_PARTIAL &&
         count + desc->length >= model->cme_slice_total_count)) {
        return NPU_STATUS_BAD_SHAPE;
    }
    for (element = 0u; element < desc->length; element++) {
        status = npu_complex_norm_read(
            model, desc, &desc->src0, 0u, element, desc->src0_scale,
            desc->src0_zero_point, &x);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        status = npu_complex_norm_read(
            model, desc, &desc->src1, 0u, element, desc->src1_scale,
            desc->src1_zero_point, &gamma);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        beta = 0.0f;
        if (desc->function == NPU_FUNC_LAYERNORM) {
            status = npu_complex_norm_read(
                model, desc, &desc->src2, 0u, element, desc->src2_scale,
                desc->src2_zero_point, &beta);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        term = npu_fp32_mul_saturating(
            model,
            npu_fp32_mul_saturating(
                model, gamma,
                npu_fp32_sub_saturating(
                    model, x, model->cme_slice_mean)),
            model->cme_slice_inverse);
        status = npu_complex_norm_write(
            model, desc, 0u, element,
            npu_fp32_add_saturating(model, term, beta),
            desc->dst_scale, desc->dst_zero_point);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        (*progress)++;
    }
    model->cme_slice_output_count = count + desc->length;
    if (desc->slice_role == NPU_COMPLEX_SLICE_OUTPUT_FINAL) {
        model->cme_slice_active = 0u;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_add_rescale(npu_model_t *model,
                                            const npu_complex_desc_t *desc,
                                            uint64_t *progress)
{
    npu_qadd_params_t params;
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    uint32_t source_row;
    uint32_t source_element;
    int32_t input0;
    int32_t input1;
    int32_t scaled0;
    int32_t scaled1;
    int32_t raw_sum;
    int32_t scaled_sum;
    int32_t output;
    int64_t shifted;
    int64_t with_offset;
    float x0;
    float x1;
    float src0_scale;
    float dst_scale;
    npu_status_t status;

    if (desc->quantized_add != 0u) {
        status = npu_qadd_params_load(model, desc->quant_params_addr,
                                      &params);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        for (row = 0u; row < desc->rows; row++) {
            row_length = npu_complex_row_length(desc, row);
            for (element = 0u; element < row_length; element++) {
                status = npu_tensor_read(model, &desc->src0, 0u,
                                         row, element, &input0);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                npu_qadd_source_position(desc, row, element,
                                         &source_row, &source_element);
                status = npu_tensor_read(model, &desc->src1, 0u,
                                         source_row, source_element,
                                         &input1);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                shifted = ((int64_t)input0 + params.input0_offset) *
                          (INT64_C(1) << params.left_shift);
                scaled0 = npu_qadd_multiply((int32_t)shifted,
                                            params.input0_multiplier,
                                            params.input0_shift);
                shifted = ((int64_t)input1 + params.input1_offset) *
                          (INT64_C(1) << params.left_shift);
                scaled1 = npu_qadd_multiply((int32_t)shifted,
                                            params.input1_multiplier,
                                            params.input1_shift);
                raw_sum = scaled0 + scaled1;
                scaled_sum = npu_qadd_multiply(raw_sum,
                                               params.output_multiplier,
                                               params.output_shift);
                with_offset = (int64_t)scaled_sum + params.output_offset;
                if (with_offset < params.activation_min) {
                    output = params.activation_min;
                } else if (with_offset > params.activation_max) {
                    output = params.activation_max;
                } else {
                    output = (int32_t)with_offset;
                }
                status = npu_tensor_write(model, &desc->dst, 0u,
                                          row, element, output);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                (*progress)++;
            }
        }
        return NPU_STATUS_SUCCESS;
    }

    for (row = 0u; row < desc->rows; row++) {
        row_length = npu_complex_row_length(desc, row);
        for (element = 0u; element < row_length; element++) {
            status = npu_complex_src0_scale(model, desc, element,
                                            &src0_scale);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_complex_dst_scale(model, desc, element,
                                           &dst_scale);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_complex_i2f(model, &desc->src0, row, element,
                                     src0_scale,
                                     desc->src0_zero_point, &x0);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_complex_i2f(model, &desc->src1, row, element,
                                     desc->src1_scale,
                                     desc->src1_zero_point, &x1);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_complex_f2i(model, &desc->dst, row, element,
                                     npu_fp32_add_saturating(
                                         model, x0, x1),
                                     dst_scale,
                                     desc->dst_zero_point,
                                     desc->round_mode,
                                     desc->overflow_mode,
                                     desc->strict_numeric);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_mul_rescale(npu_model_t *model,
                                            const npu_complex_desc_t *desc,
                                            uint64_t *progress)
{
    npu_qmul_params_t params;
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    uint32_t source_row;
    uint32_t source_element;
    int32_t input0;
    int32_t input1;
    int32_t product;
    int32_t scaled;
    int32_t output;
    int64_t with_offset;
    npu_status_t status;

    status = npu_qmul_params_load(model, desc->quant_params_addr, &params);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    for (row = 0u; row < desc->rows; row++) {
        row_length = npu_complex_row_length(desc, row);
        for (element = 0u; element < row_length; element++) {
            status = npu_tensor_read(model, &desc->src0, 0u,
                                     row, element, &input0);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            npu_qadd_source_position(desc, row, element,
                                     &source_row, &source_element);
            status = npu_tensor_read(model, &desc->src1, 0u,
                                     source_row, source_element, &input1);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            product = (input0 + params.input0_offset) *
                      (input1 + params.input1_offset);
            scaled = npu_qmul_multiply(product, params.output_multiplier,
                                       params.output_shift);
            with_offset = (int64_t)scaled + params.output_offset;
            if (with_offset < params.activation_min) {
                output = params.activation_min;
            } else if (with_offset > params.activation_max) {
                output = params.activation_max;
            } else {
                output = (int32_t)with_offset;
            }
            status = npu_tensor_write(model, &desc->dst, 0u,
                                      row, element, output);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_requantize(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    npu_qrequant_params_t params;
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    int32_t input;
    int32_t scaled;
    int32_t output;
    int64_t with_offset;
    npu_status_t status;

    status = npu_qrequant_params_load(
        model, desc->quant_params_addr, &params
    );
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    for (row = 0u; row < desc->rows; row++) {
        row_length = npu_complex_row_length(desc, row);
        for (element = 0u; element < row_length; element++) {
            status = npu_tensor_read(model, &desc->src0, 0u,
                                     row, element, &input);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            scaled = npu_qmul_multiply(input, params.output_multiplier,
                                       params.output_shift);
            with_offset = (int64_t)scaled + params.output_offset;
            if (with_offset < params.activation_min) {
                output = params.activation_min;
            } else if (with_offset > params.activation_max) {
                output = params.activation_max;
            } else {
                output = (int32_t)with_offset;
            }
            status = npu_complex_output_write(
                model, desc, row, element, output);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
        if (desc->dst.dtype == NPU_DTYPE_INT4 &&
            (row_length & 1u) != 0u) {
            status = npu_tensor_write(
                model, &desc->dst, 0u, row, row_length, 0);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_stat(npu_model_t *model,
                                     const npu_complex_desc_t *desc,
                                     uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    int32_t input;
    int32_t maximum;
    uint32_t maximum_index;
    npu_complex_float_bits_t input_fp;
    npu_complex_float_bits_t maximum_fp;
    int32_t output;
    int64_t accumulator;
    int64_t term;
    npu_u96_t square_accumulator;
    npu_status_t status;

    for (row = 0u; row < desc->rows; row++) {
        row_length = npu_complex_row_length(desc, row);
        if (row_length == 0u) {
            return NPU_STATUS_BAD_SHAPE;
        }
        accumulator = 0;
        square_accumulator.low = 0u;
        square_accumulator.high = 0u;
        maximum = INT32_MIN;
        maximum_index = 0u;
        maximum_fp.bits = 0u;
        for (element = 0u; element < row_length; element++) {
            status = npu_complex_input_read(
                model, desc, row, element, &input);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (desc->function == NPU_FUNC_STAT_MAX ||
                desc->function == NPU_FUNC_ARGMAX) {
                input_fp.bits = (uint32_t)input;
                if (desc->function == NPU_FUNC_ARGMAX &&
                    desc->fp32_argmax_input != 0u &&
                    !npu_float_is_finite(input_fp.value)) {
                    return NPU_STATUS_NUMERIC_EXCEPTION;
                }
                if ((desc->function == NPU_FUNC_ARGMAX &&
                     desc->fp32_argmax_input != 0u)
                        ? (element == 0u ||
                           input_fp.value > maximum_fp.value)
                        : input > maximum) {
                    maximum = input;
                    maximum_fp = input_fp;
                    maximum_index = element;
                }
            } else if (desc->function == NPU_FUNC_STAT_SUMSQ) {
                term = (int64_t)input * input;
                npu_u96_add_u64(&square_accumulator,
                                (uint64_t)term);
            } else {
                term = input;
                if (term > 0 && accumulator > INT64_MAX - term) {
                    accumulator = INT64_MAX;
                } else if (term < 0 &&
                           accumulator < INT64_MIN - term) {
                    accumulator = INT64_MIN;
                } else {
                    accumulator += term;
                }
            }
        }
        if (desc->function == NPU_FUNC_ARGMAX) {
            accumulator = (int64_t)maximum_index;
        } else if (desc->function == NPU_FUNC_STAT_MAX) {
            accumulator = maximum;
        }
        if (desc->function == NPU_FUNC_STAT_SUMSQ &&
            (square_accumulator.high != 0u ||
             square_accumulator.low > (uint64_t)INT32_MAX)) {
            npu_engine_data_record_integer_range(
                model, NPU_DTYPE_INT32);
            if (desc->overflow_mode == NPU_OVERFLOW_ERROR) {
                return NPU_STATUS_NUMERIC_EXCEPTION;
            }
            if (desc->overflow_mode == NPU_OVERFLOW_WRAP) {
                uint32_t low32 =
                    (uint32_t)square_accumulator.low;
                if (low32 <= 0x7fffffffu) {
                    output = (int32_t)low32;
                } else {
                    output =
                        -1 - (int32_t)(0xffffffffu - low32);
                }
            } else {
                output = INT32_MAX;
                model->perf.int_saturate_count++;
            }
            status = NPU_STATUS_SUCCESS;
        } else {
            if (desc->function == NPU_FUNC_STAT_SUMSQ) {
                accumulator = (int64_t)square_accumulator.low;
            }
            status = npu_cast_integer(model, accumulator,
                                      NPU_DTYPE_INT32,
                                      desc->overflow_mode, &output);
        }
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        status = npu_tensor_write(model, &desc->dst, 0u,
                                  row, 0u, output);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        (*progress)++;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_stat_slice(
    npu_model_t *model,
    uint8_t opcode,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t element;
    int32_t input;
    int32_t output;
    int64_t term;
    uint64_t square;
    uint64_t next_square;
    npu_complex_float_bits_t input_fp;
    npu_complex_float_bits_t maximum_fp;
    npu_status_t status;

    status = npu_complex_slice_check(model, opcode, desc);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (desc->function != NPU_FUNC_ARGMAX &&
        (model->cme_slice_total_count > 4096u - desc->length ||
         (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_PARTIAL &&
          model->cme_slice_total_count + desc->length >= 4096u))) {
        return NPU_STATUS_BAD_SHAPE;
    }
    if (model->cme_slice_total_count == 0u &&
        (desc->function == NPU_FUNC_STAT_MAX ||
         desc->function == NPU_FUNC_ARGMAX)) {
        model->cme_slice_integer = INT32_MIN;
        model->cme_slice_argmax_index = 0u;
        model->cme_slice_argmax_value_bits = 0u;
    }
    for (element = 0u; element < desc->length; element++) {
        status = npu_complex_input_read(
            model, desc, 0u, element, &input);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (desc->function == NPU_FUNC_STAT_MAX ||
            desc->function == NPU_FUNC_ARGMAX) {
            input_fp.bits = (uint32_t)input;
            maximum_fp.bits = model->cme_slice_argmax_value_bits;
            if (desc->function == NPU_FUNC_ARGMAX &&
                desc->fp32_argmax_input != 0u &&
                !npu_float_is_finite(input_fp.value)) {
                return NPU_STATUS_NUMERIC_EXCEPTION;
            }
            if ((desc->function == NPU_FUNC_ARGMAX &&
                 desc->fp32_argmax_input != 0u)
                    ? (model->cme_slice_total_count + element == 0u ||
                       input_fp.value > maximum_fp.value)
                    : input > model->cme_slice_integer) {
                model->cme_slice_integer = input;
                if (desc->function == NPU_FUNC_ARGMAX) {
                    model->cme_slice_argmax_index =
                        model->cme_slice_total_count + element;
                    model->cme_slice_argmax_value_bits = (uint32_t)input;
                }
            }
        } else if (desc->function == NPU_FUNC_STAT_SUMSQ) {
            term = (int64_t)input * input;
            square = (uint64_t)term;
            next_square = model->cme_slice_sumsq + square;
            if (next_square < model->cme_slice_sumsq) {
                model->cme_slice_sumsq_overflow = 1u;
            }
            model->cme_slice_sumsq = next_square;
        } else {
            term = input;
            if (term > 0 && model->cme_slice_integer > INT64_MAX - term) {
                model->cme_slice_integer = INT64_MAX;
            } else if (term < 0 &&
                       model->cme_slice_integer < INT64_MIN - term) {
                model->cme_slice_integer = INT64_MIN;
            } else {
                model->cme_slice_integer += term;
            }
        }
    }
    model->cme_slice_total_count += desc->length;
    if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_PARTIAL) {
        return NPU_STATUS_SUCCESS;
    }

    if (desc->function == NPU_FUNC_STAT_SUMSQ &&
        (model->cme_slice_sumsq_overflow != 0u ||
         model->cme_slice_sumsq > (uint64_t)INT32_MAX)) {
        if (desc->overflow_mode == NPU_OVERFLOW_ERROR) {
            return NPU_STATUS_NUMERIC_EXCEPTION;
        }
        if (desc->overflow_mode == NPU_OVERFLOW_WRAP) {
            output = (int32_t)(uint32_t)model->cme_slice_sumsq;
        } else {
            output = INT32_MAX;
            model->perf.int_saturate_count++;
        }
    } else {
        term = desc->function == NPU_FUNC_STAT_SUMSQ
            ? (int64_t)model->cme_slice_sumsq
            : desc->function == NPU_FUNC_ARGMAX
                ? (int64_t)model->cme_slice_argmax_index
                : model->cme_slice_integer;
        status = npu_cast_integer(
            model, term, NPU_DTYPE_INT32, desc->overflow_mode, &output);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
    }
    status = npu_tensor_write(model, &desc->dst, 0u, 0u, 0u, output);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    (*progress)++;
    model->cme_slice_active = 0u;
    return NPU_STATUS_SUCCESS;
}


static npu_status_t npu_complex_dynamic_a8_validate(
    const npu_model_t *model, const npu_complex_desc_t *desc)
{
    npu_complex_float_bits_t clipping;
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t total_tiles;
    npu_status_t status;

    if (desc->rows != 1u || desc->length == 0u || desc->length > 4864u ||
        desc->src0.space != NPU_SPACE_L1 ||
        (desc->src0.dtype != NPU_DTYPE_INT32 &&
         desc->src0.dtype != NPU_DTYPE_INT8) ||
        desc->src0.region_bytes < (uint64_t)desc->length *
            (desc->src0.dtype == NPU_DTYPE_INT8 ? 1u : 4u) ||
        desc->src1.space != NPU_SPACE_L1 ||
        desc->src1.dtype != NPU_DTYPE_INT8 ||
        desc->src1.region_bytes < NPU_MATRIX_MQR4_STATE_BYTES ||
        (desc->src1.addr & 63u) != 0u ||
        desc->dst.space != NPU_SPACE_L1 ||
        desc->dst.dtype != NPU_DTYPE_INT8 ||
        desc->dst.region_bytes < desc->length) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src1.addr, &magic);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src1.addr + 4u, &version);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src1.addr + 8u, &flags);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src1.addr + 12u, &total_tiles);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src1.addr + 20u, &clipping.bits);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (desc->src0.dtype == NPU_DTYPE_INT8) {
        npu_complex_float_bits_t source_scale;
        status = npu_memory_read_u32(
            model, NPU_SPACE_L1, desc->src1.addr + 16u,
            &source_scale.bits);
        if (status != NPU_STATUS_SUCCESS) return status;
        if (!npu_float_is_positive_finite(source_scale.value)) {
            return NPU_STATUS_BAD_DESC;
        }
    }
    if (magic != NPU_MATRIX_MQR4_STATE_MAGIC ||
        version != NPU_MATRIX_MQR4_DESC_VERSION_TILED || flags != 0u ||
        total_tiles == 0u ||
        !npu_float_is_positive_finite(clipping.value) ||
        clipping.value > 1.0f) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_dynamic_a8(
    npu_model_t *model, const npu_complex_desc_t *desc, uint64_t *progress)
{
    npu_complex_float_bits_t source;
    npu_complex_float_bits_t source_scale;
    npu_complex_float_bits_t clipping;
    npu_complex_float_bits_t activation_scale;
    npu_complex_float_bits_t maximum_fp32;
    double maximum = 0.0;
    float clipped_maximum = 0.0f;
    float code_scale = 0.0f;
    float code_inverse = 0.0f;
    uint32_t index;
    int32_t multiplier;
    int32_t code_multiplier = 0;
    uint8_t shift;
    uint8_t code_shift = 0u;
    npu_status_t status;

    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src1.addr + 20u, &clipping.bits);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (desc->src0.dtype == NPU_DTYPE_INT8) {
        status = npu_memory_read_u32(
            model, NPU_SPACE_L1, desc->src1.addr + 16u,
            &source_scale.bits);
        if (status != NPU_STATUS_SUCCESS) return status;
        for (index = 0u; index < desc->length; index++) {
            uint8_t raw;
            int32_t code;
            status = npu_memory_read_u8(
                model, NPU_SPACE_L1, desc->src0.addr + index, &raw);
            if (status != NPU_STATUS_SUCCESS) return status;
            code = (int32_t)(int8_t)raw;
            maximum = fmax(maximum, fabs((double)code));
        }
        /*
         * Match the streamed RTL scalar chain before deriving the integer
         * code multiplier.  Computing 127/(maximum*clipping) directly in
         * host double is a different numerical contract from the hardware's
         * binary32 MUL -> MUL(1/127) -> reciprocal sequence; a half-way A8
         * code can consequently differ by one even when the published M4TS
         * activation scale is identical.
         */
        if (maximum != 0.0) {
            maximum_fp32.value = (float)maximum;
            clipped_maximum = npu_fp32_mul_saturating(
                model, maximum_fp32.value, clipping.value);
            code_scale = npu_fp32_mul_saturating(
                model, clipped_maximum, 0x1.020408p-7f);
            code_inverse = npu_complex_reciprocal(model, code_scale);
            status = npu_complex_positive_fixed_point(
                (double)code_inverse,
                &code_multiplier, &code_shift);
            if (status != NPU_STATUS_SUCCESS) return status;
            activation_scale.value = npu_fp32_mul_saturating(
                model, source_scale.value, code_scale);
            if (activation_scale.value < 0x1p-24f) {
                activation_scale.value = 0x1p-24f;
            }
        } else {
            activation_scale.value = 0x1p-24f;
        }
    } else {
        for (index = 0u; index < desc->length; index++) {
            status = npu_memory_read_u32(
                model, NPU_SPACE_L1,
                desc->src0.addr + (uint64_t)index * 4u, &source.bits);
            if (status != NPU_STATUS_SUCCESS) return status;
            if (!npu_float_is_finite(source.value)) {
                return NPU_STATUS_NUMERIC_EXCEPTION;
            }
            maximum = fmax(maximum, fabs((double)source.value));
        }
        /* RTL 的 scalar math 为两个独立 binary32 MUL，再执行
         * RECIP；不能用 double 除以 127 来跳过中间舍入。 */
        maximum_fp32.value = (float)maximum;
        clipped_maximum = npu_fp32_mul_saturating(
            model, maximum_fp32.value, clipping.value);
        activation_scale.value = npu_fp32_mul_saturating(
            model, clipped_maximum, 0x1.020408p-7f);
        if (activation_scale.value < 0x1p-24f) {
            activation_scale.value = 0x1p-24f;
            code_inverse = 0x1p24f;
        } else {
            code_inverse = npu_complex_reciprocal(
                model, activation_scale.value);
        }
    }
    status = npu_complex_positive_fixed_point(
        activation_scale.value, &multiplier, &shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    for (index = 0u; index < desc->length; index++) {
        double quantized;
        int32_t code;
        if (desc->src0.dtype == NPU_DTYPE_INT8) {
            uint8_t raw;
            int64_t fixed;
            status = npu_memory_read_u8(
                model, NPU_SPACE_L1, desc->src0.addr + index, &raw);
            if (status != NPU_STATUS_SUCCESS) return status;
            fixed = maximum == 0.0 ? 0 : npu_round_shift(
                (int64_t)(int8_t)raw * code_multiplier,
                code_shift, NPU_ROUND_NEAREST_EVEN);
            code = fixed < -128 ? -128 : fixed > 127 ? 127 : (int32_t)fixed;
        } else {
            status = npu_memory_read_u32(
                model, NPU_SPACE_L1,
                desc->src0.addr + (uint64_t)index * 4u, &source.bits);
            if (status != NPU_STATUS_SUCCESS) return status;
            quantized = nearbyint((double)npu_fp32_mul_saturating(
                model, source.value, code_inverse));
            code = quantized < -128.0 ? -128
                : quantized > 127.0 ? 127 : (int32_t)quantized;
        }
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, desc->dst.addr + index,
            (uint8_t)(int8_t)code);
        if (status != NPU_STATUS_SUCCESS) return status;
        (*progress)++;
    }
    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->src1.addr,
        NPU_MATRIX_MQR4_STATE_MAGIC);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->src1.addr + 16u,
        activation_scale.bits);
    if (status != NPU_STATUS_SUCCESS) return status;
    for (index = 24u; index < NPU_MATRIX_MQR4_STATE_BYTES; index++) {
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, desc->src1.addr + index, 0u);
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->src1.addr + 24u,
        (uint32_t)multiplier);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_write_u8(
        model, NPU_SPACE_L1, desc->src1.addr + 28u, shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    /* Publish A8_READY after all data and state fields are complete. */
    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->src1.addr + 8u,
        NPU_MATRIX_MQR4_STATE_A8_READY);
    if (status != NPU_STATUS_SUCCESS) return status;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_rms_a8_validate(
    const npu_model_t *model, const npu_complex_desc_t *desc)
{
    npu_complex_float_bits_t clipping;
    npu_qnorm_params_t qnorm;
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t total_tiles;
    npu_status_t status;

    if (desc->rows != 1u || desc->length == 0u || desc->length > 4864u ||
        desc->valid_length != desc->length ||
        desc->src0.space != NPU_SPACE_L1 ||
        desc->src0.dtype != NPU_DTYPE_INT16 ||
        desc->src0.region_bytes < (uint64_t)desc->length * 2u ||
        desc->src1.space != NPU_SPACE_L1 ||
        desc->src1.dtype != NPU_DTYPE_INT16 ||
        desc->src1.region_bytes < (uint64_t)desc->length * 2u ||
        desc->src2.space != NPU_SPACE_L1 ||
        desc->src2.dtype != NPU_DTYPE_INT8 ||
        desc->src2.region_bytes < NPU_MATRIX_MQR4_STATE_BYTES ||
        (desc->src2.addr & 63u) != 0u ||
        desc->dst.space != NPU_SPACE_L1 ||
        desc->dst.dtype != NPU_DTYPE_INT8 ||
        desc->dst.region_bytes < desc->length ||
        desc->quant_params_addr == 0u ||
        (desc->quant_params_addr & 63u) != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_qnorm_params_load(model, desc->quant_params_addr, &qnorm);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (!npu_qnorm_params_valid(
            &qnorm, NPU_DTYPE_INT16, NPU_FUNC_RMSNORM) ||
        qnorm.input_zero_point != 0 || qnorm.gamma_zero_point != 0 ||
        qnorm.output_zero_point != 0 || qnorm.beta_zero_point != 0) {
        return NPU_STATUS_BAD_DESC;
    }
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src2.addr, &magic);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src2.addr + 4u, &version);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src2.addr + 8u, &flags);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src2.addr + 12u, &total_tiles);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src2.addr + 20u, &clipping.bits);
    if (status != NPU_STATUS_SUCCESS) return status;
    if (magic != NPU_MATRIX_MQR4_STATE_MAGIC ||
        version != NPU_MATRIX_MQR4_DESC_VERSION_TILED ||
        (flags != 0u &&
         flags != NPU_RMS_A8_STATE_STATIC_OUTPUT_SCALE) ||
        total_tiles == 0u ||
        !npu_float_is_positive_finite(clipping.value) ||
        clipping.value > 1.0f) {
        return NPU_STATUS_BAD_DESC;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_rms_a8(
    npu_model_t *model, const npu_complex_desc_t *desc, uint64_t *progress)
{
    npu_complex_float_bits_t input_scale;
    npu_complex_float_bits_t gamma_scale;
    npu_complex_float_bits_t epsilon;
    npu_complex_float_bits_t output_scale;
    npu_complex_float_bits_t clipping;
    npu_complex_float_bits_t activation_scale;
    npu_complex_float_bits_t maximum_fp32;
    npu_complex_float_bits_t sum_squares_fp32;
    npu_complex_float_bits_t length_fp32;
    float clipped_maximum;
    float code_scale;
    float mean_square;
    float inverse_rms;
    float scale;
    npu_qnorm_params_t qnorm;
    uint64_t sum_squares = 0u;
    uint64_t maximum = 0u;
    uint32_t index;
    int32_t multiplier;
    int32_t code_multiplier = 0;
    uint8_t shift;
    uint8_t code_shift = 0u;
    uint32_t flags;
    npu_status_t status;

    status = npu_qnorm_params_load(model, desc->quant_params_addr, &qnorm);
    if (status != NPU_STATUS_SUCCESS) return status;
    input_scale.bits = qnorm.input_scale_bits;
    gamma_scale.bits = qnorm.gamma_scale_bits;
    output_scale.bits = qnorm.output_scale_bits;
    epsilon.bits = qnorm.epsilon_bits;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src2.addr + 8u, &flags);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_read_u32(
        model, NPU_SPACE_L1, desc->src2.addr + 20u, &clipping.bits);
    if (status != NPU_STATUS_SUCCESS) return status;

    for (index = 0u; index < desc->length; index++) {
        int32_t input;
        int32_t gamma;
        int64_t product;
        uint64_t magnitude;
        status = npu_tensor_read(model, &desc->src0, 0u, 0u, index, &input);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_tensor_read(model, &desc->src1, 0u, 0u, index, &gamma);
        if (status != NPU_STATUS_SUCCESS) return status;
        product = (int64_t)input * gamma;
        magnitude = product < 0 ? (uint64_t)(-product) : (uint64_t)product;
        if (magnitude > maximum) maximum = magnitude;
        sum_squares += (uint64_t)((int64_t)input * input);
    }

    /*
     * Match npu_complex_rms_a8_stream exactly.  The RTL intentionally sends
     * these scalar values through the shared binary32 multiply/add pipelines
     * and through the reciprocal/rsqrt approximations.  Computing the same
     * expression once in host double produces a different Q31 coefficient at
     * rounding boundaries, which then turns into rare 1-LSB layer-output
     * mismatches even though the streamed integer datapath is correct.
     */
    maximum_fp32.value = (float)maximum;
    sum_squares_fp32.value = (float)sum_squares;
    length_fp32.value = (float)desc->length;
    clipped_maximum = npu_fp32_mul_saturating(
        model, maximum_fp32.value, clipping.value);
    if ((flags & NPU_RMS_A8_STATE_STATIC_OUTPUT_SCALE) == 0u) {
        code_scale = npu_fp32_mul_saturating(
            model, clipped_maximum, 0x1.020408p-7f);
        if (maximum != 0u) {
            code_scale = npu_complex_reciprocal(model, code_scale);
            status = npu_complex_positive_fixed_point(
                (double)code_scale,
                &code_multiplier, &code_shift);
            if (status != NPU_STATUS_SUCCESS) return status;
        }
    }
    mean_square = npu_fp32_mul_saturating(
        model, sum_squares_fp32.value,
        npu_complex_reciprocal(model, length_fp32.value));
    mean_square = npu_fp32_mul_saturating(
        model, mean_square, input_scale.value);
    mean_square = npu_fp32_mul_saturating(
        model, mean_square, input_scale.value);
    mean_square = npu_fp32_add_saturating(
        model, mean_square, epsilon.value);
    inverse_rms = npu_complex_rsqrt(model, mean_square);
    scale = npu_fp32_mul_saturating(model, inverse_rms, input_scale.value);
    scale = npu_fp32_mul_saturating(model, scale, gamma_scale.value);
    if ((flags & NPU_RMS_A8_STATE_STATIC_OUTPUT_SCALE) != 0u) {
        if (maximum != 0u) {
            code_scale = npu_fp32_mul_saturating(
                model, scale,
                npu_complex_reciprocal(model, output_scale.value));
            status = npu_complex_positive_fixed_point(
                (double)code_scale, &code_multiplier, &code_shift);
            if (status != NPU_STATUS_SUCCESS) return status;
        }
        activation_scale = output_scale;
    } else {
        scale = npu_fp32_mul_saturating(model, scale, clipped_maximum);
        scale = npu_fp32_mul_saturating(model, scale, 0x1.020408p-7f);
        activation_scale.value = fmaxf(scale, 0x1p-24f);
    }
    if (!npu_float_is_positive_finite(activation_scale.value)) {
        return NPU_STATUS_NUMERIC_EXCEPTION;
    }
    status = npu_complex_positive_fixed_point(
        activation_scale.value, &multiplier, &shift);
    if (status != NPU_STATUS_SUCCESS) return status;

    for (index = 0u; index < desc->length; index++) {
        int32_t input;
        int32_t gamma;
        int64_t product;
        int64_t fixed;
        int32_t code;
        status = npu_tensor_read(model, &desc->src0, 0u, 0u, index, &input);
        if (status != NPU_STATUS_SUCCESS) return status;
        status = npu_tensor_read(model, &desc->src1, 0u, 0u, index, &gamma);
        if (status != NPU_STATUS_SUCCESS) return status;
        product = (int64_t)input * gamma;
        fixed = maximum == 0u ? 0 : npu_round_shift(
            product * code_multiplier, code_shift, NPU_ROUND_NEAREST_EVEN);
        code = fixed < -127 ? -127 : fixed > 127 ? 127 : (int32_t)fixed;
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, desc->dst.addr + index,
            (uint8_t)(int8_t)code);
        if (status != NPU_STATUS_SUCCESS) return status;
        (*progress)++;
    }

    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->src2.addr,
        NPU_MATRIX_MQR4_STATE_MAGIC);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->src2.addr + 16u,
        activation_scale.bits);
    if (status != NPU_STATUS_SUCCESS) return status;
    for (index = 24u; index < NPU_MATRIX_MQR4_STATE_BYTES; index++) {
        status = npu_memory_write_u8(
            model, NPU_SPACE_L1, desc->src2.addr + index, 0u);
        if (status != NPU_STATUS_SUCCESS) return status;
    }
    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->src2.addr + 24u,
        (uint32_t)multiplier);
    if (status != NPU_STATUS_SUCCESS) return status;
    status = npu_memory_write_u8(
        model, NPU_SPACE_L1, desc->src2.addr + 28u, shift);
    if (status != NPU_STATUS_SUCCESS) return status;
    /* Publish A8_READY only after codes and every Matrix-consumed state word. */
    status = npu_memory_write_i32(
        model, NPU_SPACE_L1, desc->src2.addr + 8u,
        flags | NPU_MATRIX_MQR4_STATE_A8_READY);
    if (status != NPU_STATUS_SUCCESS) return status;
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_preflight(
    const npu_model_t *model,
    uint8_t opcode,
    const npu_complex_desc_t *desc)
{
    uint32_t row;
    uint32_t element;
    uint32_t row_length;
    int32_t value;
    int reads_output_operands;
    int writes_output;
    npu_status_t status;

    /* ONLINE_SOFTMAX_PV uses a compact state record at dst.addr rather than
     * a regular rows-by-elements output tensor.  Its validator already
     * checks every score/value/state byte range; walking dst as a normal
     * tensor here would probe past the 320-byte state record and report a
     * false ADDR_FAULT before the specialized implementation runs. */
    if (desc->function == NPU_FUNC_ONLINE_SOFTMAX_PV) {
        return NPU_STATUS_SUCCESS;
    }

    reads_output_operands =
        desc->slice_role == NPU_COMPLEX_SLICE_SINGLE ||
        desc->slice_role == NPU_COMPLEX_SLICE_OUTPUT_PARTIAL ||
        desc->slice_role == NPU_COMPLEX_SLICE_OUTPUT_FINAL;
    writes_output = reads_output_operands ||
        (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_FINAL &&
         (desc->function == NPU_FUNC_STAT_SUM ||
          desc->function == NPU_FUNC_STAT_MAX ||
          desc->function == NPU_FUNC_STAT_SUMSQ ||
          desc->function == NPU_FUNC_ARGMAX ||
          desc->function == NPU_FUNC_FP32_SUM));

    for (row = 0u; row < desc->rows; row++) {
        row_length = npu_complex_row_length(desc, row);
        if (desc->mask_mode == NPU_MASK_VALID_LENGTH) {
            status = npu_tensor_read(model, &desc->valid_lengths,
                                     0u, row, 0u, &value);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (value < 0 || (uint32_t)value > row_length) {
                return NPU_STATUS_BAD_SHAPE;
            }
        }
        for (element = 0u; element < row_length; element++) {
            status = npu_tensor_read(model, &desc->src0, 0u,
                                     row, element, &value);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (desc->function == NPU_FUNC_ROPE) {
                status = npu_tensor_read(model, &desc->src1, 0u,
                                         row, element, &value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            } else if (desc->function == NPU_FUNC_RMS_A8 ||
                       desc->function == NPU_FUNC_MIXED_FMA ||
                       desc->function == NPU_FUNC_FP32_ADD ||
                       desc->function == NPU_FUNC_FP32_MAC) {
                status = npu_tensor_read(model, &desc->src1, 0u,
                                         row, element, &value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            } else if (desc->function == NPU_FUNC_ADD_RESCALE ||
                desc->function == NPU_FUNC_MUL_RESCALE) {
                uint32_t source_row;
                uint32_t source_element;

                npu_qadd_source_position(desc, row, element,
                                         &source_row, &source_element);
                status = npu_tensor_read(model, &desc->src1, 0u,
                                         source_row, source_element,
                                         &value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            } else if ((desc->function == NPU_FUNC_LAYERNORM ||
                        desc->function == NPU_FUNC_RMSNORM) &&
                       reads_output_operands) {
                status = npu_tensor_read(model, &desc->src1, 0u,
                                         0u, element, &value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                if (desc->function == NPU_FUNC_LAYERNORM) {
                    status = npu_tensor_read(model, &desc->src2, 0u,
                                             0u, element, &value);
                    if (status != NPU_STATUS_SUCCESS) {
                        return status;
                    }
                }
            }
            if (desc->mask_mode == NPU_MASK_BOOLEAN) {
                status = npu_tensor_read(model, &desc->mask, 0u,
                                         row, element, &value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            }
            if (writes_output &&
                desc->function != NPU_FUNC_STAT_SUM &&
                desc->function != NPU_FUNC_STAT_MAX &&
                desc->function != NPU_FUNC_STAT_SUMSQ &&
                desc->function != NPU_FUNC_ARGMAX &&
                desc->function != NPU_FUNC_FP32_SUM) {
                status = npu_complex_output_read(
                    model, desc,
                    opcode == NPU_COMPLEX_FP32_REDUCE_MAC ? 0u : row,
                    element, &value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        if (writes_output &&
            (desc->function == NPU_FUNC_STAT_SUM ||
             desc->function == NPU_FUNC_STAT_MAX ||
             desc->function == NPU_FUNC_STAT_SUMSQ ||
             desc->function == NPU_FUNC_ARGMAX ||
             desc->function == NPU_FUNC_FP32_SUM)) {
            status = npu_tensor_read(model, &desc->dst, 0u,
                                     row, 0u, &value);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    return NPU_STATUS_SUCCESS;
}

static int32_t npu_complex_rope_round_q15(int64_t value)
{
    uint64_t magnitude;
    uint64_t quotient;
    uint64_t remainder;

    magnitude = value < 0
        ? (uint64_t)(-(value + 1)) + 1u
        : (uint64_t)value;
    quotient = magnitude >> 15u;
    remainder = magnitude & UINT64_C(0x7fff);
    if (remainder > UINT64_C(0x4000) ||
        (remainder == UINT64_C(0x4000) && (quotient & 1u) != 0u)) {
        quotient++;
    }
    return value < 0 ? -(int32_t)quotient : (int32_t)quotient;
}

static int32_t npu_complex_rope_saturate(npu_model_t *model,
                                         int32_t value)
{
    if (value < INT16_MIN || value > INT16_MAX) {
        npu_numeric_event_t event = {0};
        model->perf.int_saturate_count++;
        event.engine = (uint8_t)NPU_ENGINE_COMPLEX;
        event.command_id = model->numeric_command_id;
        event.saturations = 1u;
        npu_numeric_record(&model->numeric, &event);
        return value < INT16_MIN ? INT16_MIN : INT16_MAX;
    }
    return value;
}

static npu_status_t npu_complex_rope(npu_model_t *model,
                                     const npu_complex_desc_t *desc,
                                     uint64_t *progress)
{
    uint32_t row;
    uint32_t pair;
    uint32_t half = desc->length / 2u;
    int32_t x0;
    int32_t x1;
    int32_t cosine;
    int32_t sine;
    int32_t output0;
    int32_t output1;
    npu_status_t status;

    for (row = 0u; row < desc->rows; row++) {
        for (pair = 0u; pair < half; pair++) {
            status = npu_tensor_read(model, &desc->src0, 0u,
                                     row, pair, &x0);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_tensor_read(model, &desc->src0, 0u,
                                     row, pair + half, &x1);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_tensor_read(model, &desc->src1, 0u,
                                     row, pair, &cosine);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_tensor_read(model, &desc->src1, 0u,
                                     row, pair + half, &sine);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            output0 = npu_complex_rope_saturate(
                model,
                npu_complex_rope_round_q15(
                    (int64_t)x0 * cosine - (int64_t)x1 * sine));
            output1 = npu_complex_rope_saturate(
                model,
                npu_complex_rope_round_q15(
                    (int64_t)x1 * cosine + (int64_t)x0 * sine));
            status = npu_tensor_write(model, &desc->dst, 0u,
                                      row, pair, output0);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
            status = npu_tensor_write(model, &desc->dst, 0u,
                                      row, pair + half, output1);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static uint32_t npu_complex_fp32_add_bits(uint32_t lhs_bits,
                                          uint32_t rhs_bits)
{
    npu_complex_float_bits_t lhs;
    npu_complex_float_bits_t rhs;
    npu_complex_float_bits_t result;
    volatile float rounded;
    int lhs_nan;
    int rhs_nan;
    int lhs_inf;
    int rhs_inf;

    lhs_nan = (lhs_bits & UINT32_C(0x7f800000)) ==
                  UINT32_C(0x7f800000) &&
              (lhs_bits & UINT32_C(0x007fffff)) != 0u;
    rhs_nan = (rhs_bits & UINT32_C(0x7f800000)) ==
                  UINT32_C(0x7f800000) &&
              (rhs_bits & UINT32_C(0x007fffff)) != 0u;
    if (lhs_nan || rhs_nan) {
        return UINT32_C(0x7fc00000);
    }
    lhs_inf = (lhs_bits & UINT32_C(0x7fffffff)) ==
              UINT32_C(0x7f800000);
    rhs_inf = (rhs_bits & UINT32_C(0x7fffffff)) ==
              UINT32_C(0x7f800000);
    if (lhs_inf || rhs_inf) {
        if (lhs_inf && rhs_inf &&
            ((lhs_bits ^ rhs_bits) & UINT32_C(0x80000000)) != 0u) {
            return UINT32_C(0x7fc00000);
        }
        return lhs_inf ? lhs_bits : rhs_bits;
    }
    if ((lhs_bits & UINT32_C(0x7fffffff)) == 0u) {
        return rhs_bits;
    }
    if ((rhs_bits & UINT32_C(0x7fffffff)) == 0u) {
        return lhs_bits;
    }
    lhs.bits = lhs_bits;
    rhs.bits = rhs_bits;
    rounded = lhs.value + rhs.value;
    result.value = rounded;
    if ((result.bits & UINT32_C(0x7f800000)) ==
            UINT32_C(0x7f800000) &&
        (result.bits & UINT32_C(0x007fffff)) != 0u) {
        return UINT32_C(0x7fc00000);
    }
    return result.bits;
}

static uint32_t npu_complex_i32_to_fp32_bits(int32_t value)
{
    npu_complex_float_bits_t result;
    volatile float rounded = (float)value;

    result.value = rounded;
    return result.bits;
}

static float npu_complex_fp16_to_float(uint16_t bits);
static uint16_t npu_complex_float_to_fp16(float value);

static npu_status_t npu_complex_fp32_add(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    int32_t lhs;
    int32_t rhs;
    uint32_t result;
    npu_status_t status;

    for (row = 0u; row < desc->rows; row++) {
        for (element = 0u; element < desc->length; element++) {
            status = npu_tensor_read(model, &desc->src0, 0u,
                                     row, element, &lhs);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_tensor_read(model, &desc->src1, 0u,
                                     row, element, &rhs);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (desc->src0.dtype == NPU_DTYPE_INT16) {
                volatile float rounded =
                    npu_complex_fp16_to_float((uint16_t)lhs) +
                    npu_complex_fp16_to_float((uint16_t)rhs);
                result = (uint32_t)npu_complex_float_to_fp16(rounded);
            } else {
                result = npu_complex_fp32_add_bits(
                    (uint32_t)lhs, (uint32_t)rhs);
            }
            status = npu_tensor_write(model, &desc->dst, 0u,
                                      row, element, (int32_t)result);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static float npu_complex_fp16_to_float(uint16_t bits)
{
    npu_complex_float_bits_t result;
    uint32_t sign = ((uint32_t)bits & UINT32_C(0x8000)) << 16u;
    uint32_t exponent = ((uint32_t)bits >> 10u) & UINT32_C(0x1f);
    uint32_t fraction = (uint32_t)bits & UINT32_C(0x03ff);

    if (exponent == 0u) {
        uint32_t shift = 0u;
        if (fraction == 0u) {
            result.bits = sign;
            return result.value;
        }
        while ((fraction & UINT32_C(0x0400)) == 0u) {
            fraction <<= 1u;
            shift++;
        }
        fraction &= UINT32_C(0x03ff);
        result.bits = sign | ((UINT32_C(113) - shift) << 23u) |
                      (fraction << 13u);
        return result.value;
    }
    if (exponent == 31u) {
        result.bits = sign | UINT32_C(0x7f800000) | (fraction << 13u);
        if (fraction != 0u) {
            result.bits |= UINT32_C(0x00400000);
        }
        return result.value;
    }
    result.bits = sign | ((exponent + UINT32_C(112)) << 23u) |
                  (fraction << 13u);
    return result.value;
}

static uint16_t npu_complex_float_to_fp16(float value)
{
    npu_complex_float_bits_t source;
    uint32_t sign;
    uint32_t exponent;
    uint32_t fraction;
    int32_t unbiased;

    source.value = value;
    sign = (source.bits >> 16u) & UINT32_C(0x8000);
    exponent = (source.bits >> 23u) & UINT32_C(0xff);
    fraction = source.bits & UINT32_C(0x007fffff);
    if (exponent == 255u) {
        if (fraction != 0u) {
            return UINT16_C(0x7e00);
        }
        return (uint16_t)(sign | UINT32_C(0x7c00));
    }
    unbiased = (int32_t)exponent - 127;
    if (unbiased > 15) {
        return (uint16_t)(sign | UINT32_C(0x7c00));
    }
    if (unbiased >= -14) {
        uint32_t rounded = ((uint32_t)(unbiased + 15) << 10u) |
                           (fraction >> 13u);
        uint32_t remainder = fraction & UINT32_C(0x1fff);
        if (remainder > UINT32_C(0x1000) ||
            (remainder == UINT32_C(0x1000) && (rounded & 1u) != 0u)) {
            rounded++;
        }
        if (rounded >= UINT32_C(0x7c00)) {
            rounded = UINT32_C(0x7c00);
        }
        return (uint16_t)(sign | rounded);
    }
    {
        uint32_t significand = UINT32_C(0x00800000) | fraction;
        uint32_t shift = (uint32_t)(-unbiased - 1);
        uint32_t rounded = shift < 32u ? significand >> shift : 0u;
        uint32_t remainder = shift < 32u
            ? significand & ((UINT32_C(1) << shift) - 1u)
            : significand;
        uint32_t halfway = shift < 32u
            ? UINT32_C(1) << (shift - 1u) : UINT32_MAX;
        if (remainder > halfway ||
            (remainder == halfway && (rounded & 1u) != 0u)) {
            rounded++;
        }
        return (uint16_t)(sign | rounded);
    }
}

static uint16_t npu_complex_fp16_add_bits(uint16_t lhs, uint16_t rhs)
{
    volatile float rounded = npu_complex_fp16_to_float(lhs) +
                             npu_complex_fp16_to_float(rhs);
    return npu_complex_float_to_fp16(rounded);
}

static uint32_t npu_complex_fp32_fma_bits(uint32_t a_bits,
                                           uint32_t b_bits,
                                           uint32_t c_bits)
{
    npu_complex_float_bits_t a;
    npu_complex_float_bits_t b;
    npu_complex_float_bits_t c;
    npu_complex_float_bits_t result;
    volatile float rounded;

    a.bits = a_bits;
    b.bits = b_bits;
    c.bits = c_bits;
    rounded = fmaf(a.value, b.value, c.value);
    result.value = rounded;
    if ((result.bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000) &&
        (result.bits & UINT32_C(0x007fffff)) != 0u) {
        return UINT32_C(0x7fc00000);
    }
    return result.bits;
}

static float npu_complex_fixed_to_float(int32_t value,
                                        npu_dtype_t dtype,
                                        uint8_t fraction_bits)
{
    volatile float scaled;

    scaled = scalbnf((float)value, -(int)fraction_bits);
    if (dtype == NPU_DTYPE_INT16) {
        return npu_complex_fp16_to_float(
            npu_complex_float_to_fp16(scaled));
    }
    return scaled;
}

static uint32_t npu_complex_float_to_bits(float value)
{
    npu_complex_float_bits_t bits;

    bits.value = value;
    return bits.bits;
}

static int32_t npu_complex_float_to_fixed(float value,
                                          npu_dtype_t dtype,
                                          uint8_t fraction_bits)
{
    double scaled;
    double base;
    double remainder;
    double minimum = dtype == NPU_DTYPE_INT16
        ? (double)INT16_MIN : (double)INT32_MIN;
    double maximum = dtype == NPU_DTYPE_INT16
        ? (double)INT16_MAX : (double)INT32_MAX;

    if (isnan(value)) {
        return 0;
    }
    if (isinf(value)) {
        return signbit(value) ? (int32_t)minimum : (int32_t)maximum;
    }
    scaled = scalbn((double)value, (int)fraction_bits);
    if (scaled <= minimum) {
        return (int32_t)minimum;
    }
    if (scaled >= maximum) {
        return (int32_t)maximum;
    }
    base = floor(scaled);
    remainder = scaled - base;
    if (remainder > 0.5 ||
        (remainder == 0.5 && fmod(fabs(base), 2.0) == 1.0)) {
        base += 1.0;
    }
    return (int32_t)base;
}

static npu_status_t npu_complex_mixed_fma(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    int32_t a;
    int32_t b;
    int32_t c;
    uint32_t result;
    float a_value;
    float b_value;
    float c_value;
    float fma_value;
    npu_status_t status;

    for (row = 0u; row < desc->rows; row++) {
        for (element = 0u; element < desc->length; element++) {
            status = npu_tensor_read(model, &desc->src0, 0u, row, element, &a);
            if (status != NPU_STATUS_SUCCESS) return status;
            status = npu_tensor_read(model, &desc->src1, 0u, row, element, &b);
            if (status != NPU_STATUS_SUCCESS) return status;
            status = npu_tensor_read(model, &desc->dst, 0u, row, element, &c);
            if (status != NPU_STATUS_SUCCESS) return status;
            if (desc->mixed_input_fixed != 0u) {
                a_value = npu_complex_fixed_to_float(
                    a, desc->src0.dtype,
                    desc->mixed_input_fraction_bits);
                b_value = npu_complex_fixed_to_float(
                    b, desc->src0.dtype,
                    desc->mixed_input_fraction_bits);
                c_value = npu_complex_fixed_to_float(
                    c, desc->src0.dtype,
                    desc->mixed_input_fraction_bits);
                fma_value = fmaf(a_value, b_value, c_value);
                if (desc->src0.dtype == NPU_DTYPE_INT16) {
                    fma_value = npu_complex_fp16_to_float(
                        npu_complex_float_to_fp16(fma_value));
                }
                if (desc->mixed_output_fixed != 0u) {
                    result = (uint32_t)npu_complex_float_to_fixed(
                        fma_value, desc->src0.dtype,
                        desc->mixed_output_fraction_bits);
                } else if (desc->src0.dtype == NPU_DTYPE_INT16) {
                    result = (uint32_t)npu_complex_float_to_fp16(fma_value);
                } else {
                    result = npu_complex_float_to_bits(fma_value);
                }
            } else if (desc->src0.dtype == NPU_DTYPE_INT32) {
                result = npu_complex_fp32_fma_bits(
                    (uint32_t)a, (uint32_t)b, (uint32_t)c);
            } else {
                float rounded = fmaf(
                    npu_complex_fp16_to_float((uint16_t)a),
                    npu_complex_fp16_to_float((uint16_t)b),
                    npu_complex_fp16_to_float((uint16_t)c));
                result = npu_complex_float_to_fp16(rounded);
            }
            if (desc->mixed_output_fixed != 0u &&
                desc->mixed_input_fixed == 0u) {
                if (desc->src0.dtype == NPU_DTYPE_INT32) {
                    npu_complex_float_bits_t bits;
                    bits.bits = result;
                    result = (uint32_t)npu_complex_float_to_fixed(
                        bits.value, desc->src0.dtype,
                        desc->mixed_output_fraction_bits);
                } else {
                    result = (uint32_t)npu_complex_float_to_fixed(
                        npu_complex_fp16_to_float((uint16_t)result),
                        desc->src0.dtype,
                        desc->mixed_output_fraction_bits);
                }
            }
            status = npu_tensor_write(
                model, &desc->dst, 0u, row, element, (int32_t)result);
            if (status != NPU_STATUS_SUCCESS) return status;
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_i2f_tensor(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    int32_t input;
    uint32_t result;
    npu_status_t status;

    for (row = 0u; row < desc->rows; row++) {
        for (element = 0u; element < desc->length; element++) {
            npu_complex_float_bits_t bits;
            float converted;

            status = npu_tensor_read(
                model, &desc->src0, 0u, row, element, &input);
            if (status != NPU_STATUS_SUCCESS) return status;
            if (desc->mixed_output_fixed != 0u) {
                if (desc->src0.dtype == NPU_DTYPE_INT16) {
                    converted = npu_complex_fp16_to_float((uint16_t)input);
                } else {
                    bits.bits = (uint32_t)input;
                    converted = bits.value;
                }
                result = (uint32_t)npu_complex_float_to_fixed(
                    converted, desc->src0.dtype,
                    desc->mixed_output_fraction_bits);
            } else {
                converted = npu_complex_fixed_to_float(
                    input, desc->src0.dtype,
                    desc->mixed_input_fraction_bits);
                if (desc->src0.dtype == NPU_DTYPE_INT16) {
                    result = npu_complex_float_to_fp16(converted);
                } else {
                    bits.value = converted;
                    result = bits.bits;
                }
            }
            status = npu_tensor_write(
                model, &desc->dst, 0u, row, element, (int32_t)result);
            if (status != NPU_STATUS_SUCCESS) return status;
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_fp32_mac(
    npu_model_t *model,
    uint8_t opcode,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t row;
    uint32_t element;
    int32_t src0;
    int32_t src1;
    int32_t accumulator;
    int32_t row_scale;
    uint32_t lhs_bits;
    uint32_t product_bits;
    uint32_t result_bits;
    npu_status_t status;

    for (row = 0u; row < desc->rows; row++) {
        row_scale = 0;
        if (desc->fp32_row_scale_enable != 0u) {
            status = npu_tensor_read(model, &desc->src2, 0u,
                                     row, 0u, &row_scale);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
        for (element = 0u; element < desc->length; element++) {
            status = npu_tensor_read(model, &desc->src0, 0u,
                                     row, element, &src0);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            status = npu_tensor_read(
                model, &desc->src1, 0u,
                desc->src1_broadcast == NPU_BROADCAST_FEATURE ? 0u : row,
                element, &src1);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            accumulator = 0;
            if (opcode != NPU_COMPLEX_FP32_MUL_SCALE) {
                status = npu_tensor_read(model, &desc->dst, 0u,
                                         opcode == NPU_COMPLEX_FP32_REDUCE_MAC
                                             ? 0u : row,
                                         element, &accumulator);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
            }
            if (desc->src0.dtype == NPU_DTYPE_INT16) {
                volatile float rounded = fmaf(
                    npu_complex_fp16_to_float((uint16_t)src0),
                    npu_complex_fp16_to_float((uint16_t)src1),
                    npu_complex_fp16_to_float((uint16_t)accumulator));
                result_bits = (uint32_t)npu_complex_float_to_fp16(rounded);
                status = npu_tensor_write(
                    model, &desc->dst, 0u, row, element,
                    (int32_t)result_bits);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                (*progress)++;
                continue;
            }
            lhs_bits = desc->fp32_src0_i32 != 0u
                ? npu_complex_i32_to_fp32_bits(src0)
                : (uint32_t)src0;
            if (desc->fp32_row_scale_enable != 0u) {
                product_bits = npu_complex_fp32_fma_bits(
                    lhs_bits, (uint32_t)src1, 0u);
                result_bits = npu_complex_fp32_fma_bits(
                    product_bits, (uint32_t)row_scale,
                    (uint32_t)accumulator);
            } else {
                result_bits = npu_complex_fp32_fma_bits(
                    lhs_bits, (uint32_t)src1,
                    (uint32_t)accumulator);
            }
            status = npu_tensor_write(model, &desc->dst, 0u,
                                      opcode == NPU_COMPLEX_FP32_REDUCE_MAC
                                          ? 0u : row,
                                      element,
                                      (int32_t)result_bits);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
    }
    return NPU_STATUS_SUCCESS;
}

/* Finite binary16 values are exact signed integers in units of 2^-24.
 * The 4096-element limit bounds the signed sum to 53 bits. */
static int64_t npu_fp16_exact_integer(uint16_t bits, uint8_t *special)
{
    uint32_t exponent = (bits >> 10u) & 31u;
    uint64_t magnitude;
    if (exponent == 31u) {
        *special |= (bits & 1023u) != 0u ? 1u : (bits & 32768u) != 0u ? 4u : 2u;
        return 0;
    }
    magnitude = exponent == 0u ? bits & 1023u :
        (uint64_t)(1024u | (bits & 1023u)) << (exponent - 1u);
    return (bits & 32768u) != 0u ? -(int64_t)magnitude : (int64_t)magnitude;
}

static uint32_t npu_fp16_exact_sum_to_fp32(int64_t sum, uint8_t special)
{
    uint64_t magnitude = sum < 0 ? (uint64_t)(-sum) : (uint64_t)sum;
    uint64_t mantissa;
    uint32_t leading = 0u;
    uint32_t exponent;
    if ((special & 1u) != 0u || (special & 6u) == 6u) return UINT32_C(0x7fc00000);
    if ((special & 2u) != 0u) return UINT32_C(0x7f800000);
    if ((special & 4u) != 0u) return UINT32_C(0xff800000);
    if (magnitude == 0u) return 0u;
    while ((magnitude >> leading) > 1u) leading++;
    exponent = leading + 103u;
    if (leading <= 23u) mantissa = magnitude << (23u - leading);
    else {
        uint32_t shift = leading - 23u;
        uint64_t divisor = UINT64_C(1) << shift;
        uint64_t remainder = magnitude % divisor;
        mantissa = magnitude / divisor;
        if (remainder > divisor / 2u ||
            (remainder == divisor / 2u && (mantissa & 1u) != 0u)) mantissa++;
        if (mantissa == (UINT64_C(1) << 24u)) { mantissa >>= 1u; exponent++; }
    }
    return (sum < 0 ? UINT32_C(0x80000000) : 0u) |
        (exponent << 23u) | ((uint32_t)mantissa & UINT32_C(0x7fffff));
}

static npu_status_t npu_complex_fp32_sum(
    npu_model_t *model,
    uint8_t opcode,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    uint32_t accum[8];
    uint32_t work[8];
    uint16_t pair16[4];
    uint32_t row;
    uint32_t beat;
    uint32_t lane;
    uint32_t count;
    uint32_t lhs;
    uint32_t rhs;
    uint32_t pair;
    uint32_t sum;
    int32_t value;
    int64_t wide_sum = 0;
    uint8_t wide_special = 0u;
    const uint8_t wide_mode = desc->src0.dtype == NPU_DTYPE_INT16 &&
        desc->dst.dtype == NPU_DTYPE_INT32;
    npu_status_t status;

    if (desc->slice_role == NPU_COMPLEX_SLICE_SINGLE &&
        model->cme_slice_active != 0u) {
        model->cme_slice_active = 0u;
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_FINAL &&
        model->cme_slice_active == 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE &&
        model->cme_slice_active != 0u &&
        (model->cme_slice_opcode != opcode ||
         model->cme_slice_function != (uint8_t)desc->function ||
         model->cme_slice_dtype != (uint8_t)desc->src0.dtype ||
         model->cme_slice_sum_wide != wide_mode)) {
        model->cme_slice_active = 0u;
        return NPU_STATUS_BAD_DESC;
    }
    if (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE &&
        model->cme_slice_active != 0u &&
        model->cme_slice_total_count > 4096u - desc->length) {
        model->cme_slice_active = 0u;
        return NPU_STATUS_BAD_SHAPE;
    }

    for (row = 0u; row < desc->rows; row++) {
        if (wide_mode != 0u) {
            wide_sum = desc->slice_role != NPU_COMPLEX_SLICE_SINGLE && model->cme_slice_active != 0u
                ? model->cme_slice_integer : 0;
            wide_special = desc->slice_role != NPU_COMPLEX_SLICE_SINGLE && model->cme_slice_active != 0u
                ? model->cme_slice_fp16_special : 0u;
            for (lane = 0u; lane < desc->length; lane++) {
                status = npu_tensor_read(model, &desc->src0, 0u, row, lane, &value);
                if (status != NPU_STATUS_SUCCESS) return status;
                wide_sum += npu_fp16_exact_integer((uint16_t)value, &wide_special);
            }
            sum = npu_fp16_exact_sum_to_fp32(wide_sum, wide_special);
        } else if (desc->src0.dtype == NPU_DTYPE_INT16) {
            sum = 0u;
            for (beat = 0u; beat < (desc->length + 7u) / 8u; beat++) {
                for (lane = 0u; lane < 4u; lane++) {
                    uint32_t element = beat * 8u + lane * 2u;
                    lhs = 0u;
                    rhs = 0u;
                    if (element < desc->length) {
                        status = npu_tensor_read(
                            model, &desc->src0, 0u, row, element, &value);
                        if (status != NPU_STATUS_SUCCESS) return status;
                        lhs = (uint16_t)value;
                    }
                    if (element + 1u < desc->length) {
                        status = npu_tensor_read(
                            model, &desc->src0, 0u, row, element + 1u,
                            &value);
                        if (status != NPU_STATUS_SUCCESS) return status;
                        rhs = (uint16_t)value;
                    }
                    pair16[lane] = npu_complex_fp16_add_bits(
                        (uint16_t)lhs, (uint16_t)rhs);
                }
                lhs = npu_complex_fp16_add_bits(pair16[0], pair16[1]);
                rhs = npu_complex_fp16_add_bits(pair16[2], pair16[3]);
                pair = npu_complex_fp16_add_bits(
                    (uint16_t)lhs, (uint16_t)rhs);
                sum = npu_complex_fp16_add_bits(
                    (uint16_t)sum, (uint16_t)pair);
            }
        } else {
            for (lane = 0u; lane < 8u; lane++) {
                accum[lane] = 0u;
            }
            for (beat = 0u; beat < (desc->length + 1u) / 2u; beat++) {
                status = npu_tensor_read(model, &desc->src0, 0u,
                                         row, beat * 2u, &value);
                if (status != NPU_STATUS_SUCCESS) {
                    return status;
                }
                lhs = (uint32_t)value;
                rhs = 0u;
                if (beat * 2u + 1u < desc->length) {
                    status = npu_tensor_read(model, &desc->src0, 0u,
                                             row, beat * 2u + 1u, &value);
                    if (status != NPU_STATUS_SUCCESS) {
                        return status;
                    }
                    rhs = (uint32_t)value;
                }
                pair = npu_complex_fp32_add_bits(lhs, rhs);
                lane = beat & 7u;
                accum[lane] = npu_complex_fp32_add_bits(accum[lane], pair);
            }
            for (lane = 0u; lane < 8u; lane++) {
                work[lane] = accum[lane];
            }
            for (count = 8u; count > 1u; count >>= 1u) {
                for (lane = 0u; lane < count / 2u; lane++) {
                    work[lane] = npu_complex_fp32_add_bits(
                        work[lane * 2u], work[lane * 2u + 1u]);
                }
            }
            sum = work[0];
        }

        if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_PARTIAL) {
            if (model->cme_slice_active != 0u && wide_mode == 0u) {
                sum = desc->src0.dtype == NPU_DTYPE_INT16
                    ? npu_complex_fp16_add_bits(
                        (uint16_t)model->cme_slice_fp32_sum_bits,
                        (uint16_t)sum)
                    : npu_complex_fp32_add_bits(
                        model->cme_slice_fp32_sum_bits, sum);
            } else if (model->cme_slice_active == 0u) {
                model->cme_slice_active = 1u;
                model->cme_slice_opcode = opcode;
                model->cme_slice_function = (uint8_t)desc->function;
                model->cme_slice_dtype = (uint8_t)desc->src0.dtype;
                model->cme_slice_sum_wide = wide_mode;
                model->cme_slice_total_count = 0u;
            }
            model->cme_slice_fp32_sum_bits = sum;
            if (wide_mode != 0u) {
                model->cme_slice_integer = wide_sum;
                model->cme_slice_fp16_special = wide_special;
            }
            model->cme_slice_total_count += desc->length;
            return NPU_STATUS_SUCCESS;
        }
        if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_FINAL && wide_mode == 0u) {
            sum = desc->src0.dtype == NPU_DTYPE_INT16
                ? npu_complex_fp16_add_bits(
                    (uint16_t)model->cme_slice_fp32_sum_bits,
                    (uint16_t)sum)
                : npu_complex_fp32_add_bits(
                    model->cme_slice_fp32_sum_bits, sum);
        }
        status = npu_tensor_write(model, &desc->dst, 0u,
                                  row, 0u, (int32_t)sum);
        if (status != NPU_STATUS_SUCCESS) {
            model->cme_slice_active = 0u;
            return status;
        }
        (*progress)++;
    }
    if (desc->slice_role == NPU_COMPLEX_SLICE_REDUCE0_FINAL) {
        model->cme_slice_active = 0u;
        model->cme_slice_fp32_sum_bits = 0u;
        model->cme_slice_total_count = 0u;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_trace_valid_lengths(
    const npu_model_t *model,
    const npu_complex_desc_t *desc)
{
    uint32_t row;
    int32_t value;
    npu_status_t status;

    if (model->internal_bus_trace == (void *)0 ||
        desc->mask_mode != NPU_MASK_VALID_LENGTH) {
        return NPU_STATUS_SUCCESS;
    }
    for (row = 0u; row < desc->rows; row++) {
        status = npu_tensor_read(
            model, &desc->valid_lengths, 0u, row, 0u,
            &value);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (value < 0 ||
            (uint32_t)value >
                npu_complex_row_length(desc, row)) {
            return NPU_STATUS_BAD_SHAPE;
        }
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_complex_fp32_requantize(
    npu_model_t *model,
    const npu_complex_desc_t *desc,
    uint64_t *progress)
{
    npu_qfp32_requant_params_t params;
    npu_complex_float_bits_t source_bits;
    npu_complex_float_bits_t scale_bits;
    uint32_t row;
    uint32_t element;
    int32_t raw_source;
    int32_t rounded;
    int32_t output;
    int64_t with_zero_point;
    float value;
    float scaled;
    npu_status_t status;

    status = npu_qfp32_requant_params_load(
        model, desc->quant_params_addr, &params);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    scale_bits.bits = params.output_scale_bits;
    /* The exact RTL stream commits output only after all inputs are checked. */
    if (params.magic == NPU_QFP32_REQUANT_EXACT_PARAMS_MAGIC) {
        for (element = 0u; element < desc->length; ++element) {
            status = npu_tensor_read(model, &desc->src0, 0u, 0u, element, &raw_source);
            if (status != NPU_STATUS_SUCCESS) return status;
            if (((uint32_t)raw_source & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000)) {
                npu_engine_data_record_cme_numeric(model,
                    ((uint32_t)raw_source & UINT32_C(0x007fffff)) ?
                    NPU_ENGINE_DATA_CME_FP_NAN : NPU_ENGINE_DATA_CME_FP_INF);
                return NPU_STATUS_NUMERIC_EXCEPTION;
            }
        }
    }
    for (row = 0u; row < desc->rows; row++) {
        for (element = 0u; element < desc->length; element++) {
            status = npu_tensor_read(
                model, &desc->src0, 0u, row, element, &raw_source);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            source_bits.bits = (uint32_t)raw_source;
            if (params.magic == NPU_QFP32_REQUANT_EXACT_PARAMS_MAGIC) {
                int32_t exact;
                if (!npu_exact_requant_code(source_bits.bits,
                        params.output_scale_bits, params.output_zero_point, &exact))
                    return NPU_STATUS_NUMERIC_EXCEPTION;
                output = exact < params.activation_min ? params.activation_min :
                    exact > params.activation_max ? params.activation_max : exact;
                status = npu_complex_output_write(model, desc, row, element, output);
                if (status != NPU_STATUS_SUCCESS) return status;
                (*progress)++;
                continue;
            }
            value = source_bits.value;
            if (npu_float_is_nan(value)) {
                npu_engine_data_record_cme_numeric(
                    model, NPU_ENGINE_DATA_CME_FP_NAN);
                if (desc->strict_numeric != 0u) {
                    return NPU_STATUS_NUMERIC_EXCEPTION;
                }
                value = 0.0f;
            } else {
                value = npu_float_saturate_infinity(model, value);
            }
            scaled = npu_fp32_mul_saturating(
                model, value,
                npu_complex_reciprocal(model, scale_bits.value));
            if (npu_float_is_nan(scaled)) {
                npu_engine_data_record_cme_numeric(
                    model, NPU_ENGINE_DATA_CME_FP_NAN);
                if (desc->strict_numeric != 0u) {
                    return NPU_STATUS_NUMERIC_EXCEPTION;
                }
                scaled = 0.0f;
            }
            rounded = npu_float_to_int(
                scaled, NPU_ROUND_NEAREST_EVEN);
            with_zero_point =
                (int64_t)rounded + params.output_zero_point;
            status = npu_cast_integer(
                model, with_zero_point, desc->dst.dtype,
                NPU_OVERFLOW_SATURATE, &output);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (output < params.activation_min) {
                output = params.activation_min;
            } else if (output > params.activation_max) {
                output = params.activation_max;
            }
            status = npu_complex_output_write(
                model, desc, row, element, output);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            (*progress)++;
        }
        if (desc->dst.dtype == NPU_DTYPE_INT4 &&
            (desc->length & 1u) != 0u) {
            status = npu_tensor_write(
                model, &desc->dst, 0u, row, desc->length, 0);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    return NPU_STATUS_SUCCESS;
}

npu_status_t npu_complex_execute(npu_model_t *model,
                                 uint8_t opcode,
                                 const npu_complex_desc_t *desc,
                                 uint64_t *progress)
{
    npu_complex_desc_t effective_desc;
    npu_qact_params_t qact_params;
    npu_qsoftmax_params_t qsoftmax_params;
    npu_qnorm_params_t qnorm_params;
    npu_complex_float_bits_t bits;
    npu_status_t status;
    uint8_t read_capture;

    if (model == (npu_model_t *)0 ||
        desc == (const npu_complex_desc_t *)0 ||
        progress == (uint64_t *)0) {
        return NPU_STATUS_BAD_DESC;
    }
    *progress = 0u;
    status = npu_complex_validate(model, opcode, desc);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    if (desc->rows == 0u) {
        return NPU_STATUS_SUCCESS;
    }
    status = npu_complex_trace_valid_lengths(model, desc);
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    read_capture =
        npu_model_trace_set_read_capture(model, 0u);
    status = npu_complex_preflight(model, opcode, desc);
    (void)npu_model_trace_set_read_capture(
        model, read_capture);
    if (status != NPU_STATUS_SUCCESS) {
        /* Match the wide stream's abort: a failed memory scan invalidates
         * the exact cross-slice subtotal before any later FINAL can use it. */
        if (desc->function == NPU_FUNC_FP32_SUM &&
            ((desc->src0.dtype == NPU_DTYPE_INT16 && desc->dst.dtype == NPU_DTYPE_INT32) ||
             (model->cme_slice_active != 0u && model->cme_slice_sum_wide != 0u))) {
            model->cme_slice_active = 0u;
            model->cme_slice_total_count = 0u;
            model->cme_slice_integer = 0;
            model->cme_slice_fp16_special = 0u;
        }
        return status;
    }
    if (desc->function == NPU_FUNC_ONLINE_SOFTMAX_PV) {
        return npu_complex_online_softmax_pv(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_DYNAMIC_A8) {
        return npu_complex_dynamic_a8(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_RMS_A8) {
        return npu_complex_rms_a8(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_ROPE) {
        return npu_complex_rope(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_FP32_ADD) {
        return npu_complex_fp32_add(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_MIXED_FMA) {
        return npu_complex_mixed_fma(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_I2F) {
        return npu_complex_i2f_tensor(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_FP32_MAC) {
        return npu_complex_fp32_mac(model, opcode, desc, progress);
    }
    if (desc->function == NPU_FUNC_FP32_SUM) {
        status = npu_complex_fp32_sum(model, opcode, desc, progress);
        if (status != NPU_STATUS_SUCCESS) {
            model->cme_slice_active = 0u;
        }
        return status;
    }
    if (desc->function == NPU_FUNC_FP32_REQUANTIZE) {
        return npu_complex_fp32_requantize(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_SIGMOID ||
        desc->function == NPU_FUNC_TANH ||
        desc->function == NPU_FUNC_GELU ||
        desc->function == NPU_FUNC_SILU ||
        desc->function == NPU_FUNC_SILU_STREAM) {
        if (desc->quantized_activation != 0u) {
            status = npu_qact_params_load(model, desc->quant_params_addr,
                                          &qact_params);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            if (qact_params.magic == NPU_QACT_LUT_PARAMS_MAGIC &&
                qact_params.lut_addr != 0u) {
                return npu_complex_qact_lut_rows(
                    model, desc, &qact_params, progress);
            }
            effective_desc = *desc;
            if (effective_desc.function == NPU_FUNC_SILU_STREAM) {
                effective_desc.function = NPU_FUNC_SILU;
            }
            bits.bits = qact_params.input_scale_bits;
            effective_desc.src0_scale = bits.value;
            bits.bits = qact_params.output_scale_bits;
            effective_desc.dst_scale = bits.value;
            bits.bits = qact_params.input_clip_min_bits;
            effective_desc.input_clip_min = bits.value;
            bits.bits = qact_params.input_clip_max_bits;
            effective_desc.input_clip_max = bits.value;
            effective_desc.src0_zero_point =
                qact_params.input_zero_point;
            effective_desc.dst_zero_point =
                qact_params.output_zero_point;
            effective_desc.scale_mode = NPU_SCALE_PER_TENSOR;
            effective_desc.quantized_activation = 0u;
            return npu_complex_activation_rows(
                model, &effective_desc, progress
            );
        }
        return npu_complex_activation_rows(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_SOFTMAX) {
        if (desc->quantized_softmax != 0u) {
            status = npu_qsoftmax_params_load(
                model, desc->quant_params_addr, &qsoftmax_params
            );
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            effective_desc = *desc;
            bits.bits = qsoftmax_params.input_scale_bits;
            effective_desc.src0_scale = bits.value;
            bits.bits = qsoftmax_params.output_scale_bits;
            effective_desc.dst_scale = bits.value;
            effective_desc.src0_zero_point =
                qsoftmax_params.input_zero_point;
            effective_desc.dst_zero_point =
                qsoftmax_params.output_zero_point;
            effective_desc.scale_mode = NPU_SCALE_PER_TENSOR;
            effective_desc.quantized_softmax = 0u;
            if (effective_desc.slice_role !=
                NPU_COMPLEX_SLICE_SINGLE) {
                status = npu_complex_softmax_slice(
                    model, opcode, &effective_desc, progress);
                if (status != NPU_STATUS_SUCCESS) {
                    model->cme_slice_active = 0u;
                }
                return status;
            }
            return npu_complex_softmax(model, &effective_desc, progress);
        }
        return npu_complex_softmax(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_LAYERNORM ||
        desc->function == NPU_FUNC_RMSNORM) {
        if (desc->quantized_norm != 0u) {
            status = npu_qnorm_params_load(
                model, desc->quant_params_addr, &qnorm_params
            );
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
            effective_desc = *desc;
            bits.bits = qnorm_params.input_scale_bits;
            effective_desc.src0_scale = bits.value;
            bits.bits = qnorm_params.gamma_scale_bits;
            effective_desc.src1_scale = bits.value;
            bits.bits = qnorm_params.beta_scale_bits;
            effective_desc.src2_scale = bits.value;
            bits.bits = qnorm_params.output_scale_bits;
            effective_desc.dst_scale = bits.value;
            bits.bits = qnorm_params.epsilon_bits;
            effective_desc.epsilon = bits.value;
            effective_desc.src0_zero_point =
                qnorm_params.input_zero_point;
            effective_desc.src1_zero_point =
                qnorm_params.gamma_zero_point;
            effective_desc.src2_zero_point =
                qnorm_params.beta_zero_point;
            effective_desc.dst_zero_point =
                qnorm_params.output_zero_point;
            effective_desc.scale_mode = NPU_SCALE_PER_TENSOR;
            effective_desc.quantized_norm = 0u;
            if (effective_desc.slice_role !=
                NPU_COMPLEX_SLICE_SINGLE) {
                status = npu_complex_norm_slice(
                    model, opcode, &effective_desc, progress);
                if (status != NPU_STATUS_SUCCESS) {
                    model->cme_slice_active = 0u;
                }
                return status;
            }
            return npu_complex_norm(model, &effective_desc, progress);
        }
        /* Raw FP32 RMSNorm 同样遵循全局分片协议；不能退回每片独立
         * 归一化。quantized_norm 分支已在解码参数后执行同一状态机。 */
        if (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE) {
            status = npu_complex_norm_slice(model, opcode, desc, progress);
            if (status != NPU_STATUS_SUCCESS) model->cme_slice_active = 0u;
            return status;
        }
        return npu_complex_norm(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_ADD_RESCALE) {
        return npu_complex_add_rescale(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_MUL_RESCALE) {
        return npu_complex_mul_rescale(model, desc, progress);
    }
    if (desc->function == NPU_FUNC_REQUANTIZE) {
        return npu_complex_requantize(model, desc, progress);
    }
    if (desc->slice_role != NPU_COMPLEX_SLICE_SINGLE) {
        status = npu_complex_stat_slice(model, opcode, desc, progress);
        if (status != NPU_STATUS_SUCCESS) {
            model->cme_slice_active = 0u;
        }
        return status;
    }
    return npu_complex_stat(model, desc, progress);
}
