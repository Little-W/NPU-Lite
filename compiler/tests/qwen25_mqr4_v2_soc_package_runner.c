/* Execute one Q25M4S1 package through the public CModel command boundary. */

#include "npu_cmodel.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HEADER_BYTES 256u
#define COMMAND_BYTES 16u
#define L1_BYTES (1024u * 1024u)

__extension__ typedef __int128 int128_t;
__extension__ typedef unsigned __int128 uint128_t;

static uint32_t load_u32(const uint8_t *value)
{
    return (uint32_t)value[0] | ((uint32_t)value[1] << 8u) |
           ((uint32_t)value[2] << 16u) | ((uint32_t)value[3] << 24u);
}

static uint64_t load_u64(const uint8_t *value)
{
    uint64_t result = 0u;
    uint32_t index;
    for (index = 0u; index < 8u; ++index)
        result |= (uint64_t)value[index] << (index * 8u);
    return result;
}

static int32_t load_i32(const uint8_t *value)
{
    uint32_t raw = load_u32(value);
    int32_t result;
    memcpy(&result, &raw, sizeof(result));
    return result;
}

static int16_t load_i16(const uint8_t *value)
{
    uint16_t raw = (uint16_t)value[0] | (uint16_t)((uint16_t)value[1] << 8u);
    int16_t result;
    memcpy(&result, &raw, sizeof(result));
    return result;
}

static uint64_t align64(uint64_t value)
{
    return (value + UINT64_C(63)) & ~UINT64_C(63);
}

static uint128_t magnitude128(int128_t value)
{
    return value < 0 ? (uint128_t)(-(value + 1)) + 1u : (uint128_t)value;
}

static int64_t round_shift128(int128_t value, uint32_t shift)
{
    uint128_t magnitude = magnitude128(value);
    uint128_t quotient;
    uint128_t remainder;
    uint128_t halfway;

    if (shift == 0u) return (int64_t)value;
    quotient = magnitude >> shift;
    remainder = magnitude & (((uint128_t)1u << shift) - 1u);
    halfway = (uint128_t)1u << (shift - 1u);
    quotient += remainder > halfway ||
        (remainder == halfway && (quotient & 1u) != 0u);
    return value < 0 ? -(int64_t)quotient : (int64_t)quotient;
}

static int positive_fixed_point(double value, int32_t *multiplier,
                                uint8_t *shift)
{
    double significand;
    int exponent;
    int fixed_shift;
    int64_t fixed_multiplier;

    significand = frexp(value, &exponent);
    fixed_multiplier = (int64_t)floor(significand * 2147483648.0 + 0.5);
    if (fixed_multiplier == INT64_C(2147483648)) {
        fixed_multiplier >>= 1;
        exponent++;
    }
    fixed_shift = 31 - exponent;
    if (fixed_multiplier < 1 || fixed_multiplier > INT32_MAX ||
        fixed_shift < 1 || fixed_shift > 63) return 0;
    *multiplier = (int32_t)fixed_multiplier;
    *shift = (uint8_t)fixed_shift;
    return 1;
}

/* Independent scalar golden for the frozen MQR4-v2 numeric contract.  It
 * reads only final-package bytes, so the comparison also catches a wrong
 * panel/profile/source offset rather than trusting the JSON sidecar. */
static int check_cpu_golden(const uint8_t *ddr, uint32_t k, uint32_t n,
                            uint32_t groups, uint32_t tiles,
                            uint64_t source_offset, uint64_t weight_offset,
                            uint64_t work_offset, uint64_t output_offset,
                            float actual_scale)
{
    uint64_t profile_bytes = 0u;
    uint64_t state_offset;
    const uint8_t *source = ddr + source_offset;
    const uint8_t *weights = ddr + weight_offset;
    const uint8_t *profile = ddr + work_offset;
    const uint8_t *state;
    int8_t *activation = NULL;
    int128_t *wide = NULL;
    uint8_t *common_shift = NULL;
    double maximum = 0.0;
    float clipping;
    float activation_scale;
    int32_t activation_multiplier;
    uint8_t activation_shift;
    uint8_t row_shift = 0u;
    uint128_t maximum_wide = 0u;
    uint128_t scaled_maximum;
    uint32_t output_shift = 0u;
    uint32_t tile;
    uint64_t profile_cursor = 0u;
    int ok = 0;

    for (tile = 0u; tile < tiles; ++tile) {
        uint32_t columns = n - tile * 16u;
        uint32_t version;
        uint32_t entry_bytes;
        if (columns > 16u) columns = 16u;
        version = load_u32(profile + profile_bytes + 4u);
        entry_bytes = load_u32(profile + profile_bytes + 28u);
        if (!((version == 2u && entry_bytes == 8u) ||
              (version == 3u && entry_bytes == 4u))) goto done;
        profile_bytes += 64u + (uint64_t)groups * columns * entry_bytes;
    }
    state_offset = align64(profile_bytes);
    state = ddr + work_offset + state_offset;
    memcpy(&clipping, state + 20u, sizeof(clipping));
    if (!(clipping > 0.0f) || clipping > 1.0f || !isfinite(clipping)) goto done;
    activation = (int8_t *)malloc(k);
    wide = (int128_t *)calloc(n, sizeof(*wide));
    common_shift = (uint8_t *)calloc(n, sizeof(*common_shift));
    if (activation == NULL || wide == NULL || common_shift == NULL) goto done;
    for (uint32_t inner = 0u; inner < k; ++inner) {
        float value;
        memcpy(&value, source + (uint64_t)inner * 4u, sizeof(value));
        if (!isfinite(value)) goto done;
        if (fabs((double)value) > maximum) maximum = fabs((double)value);
    }
    activation_scale = (float)fmax(maximum * (double)clipping / 127.0,
                                   ldexp(1.0, -24));
    if (!positive_fixed_point(activation_scale, &activation_multiplier,
                              &activation_shift)) goto done;
    for (uint32_t inner = 0u; inner < k; ++inner) {
        float value;
        double rounded;
        int32_t code;
        memcpy(&value, source + (uint64_t)inner * 4u, sizeof(value));
        rounded = nearbyint((double)value / activation_scale);
        code = rounded < -128.0 ? -128 : rounded > 127.0 ? 127 : (int32_t)rounded;
        activation[inner] = (int8_t)code;
    }
    for (tile = 0u; tile < tiles; ++tile) {
        uint32_t columns = n - tile * 16u;
        uint32_t version = load_u32(profile + profile_cursor + 4u);
        uint32_t base_shift = load_u32(profile + profile_cursor + 20u);
        uint32_t entry_bytes = load_u32(profile + profile_cursor + 28u);
        uint8_t tile_shift = 0u;
        if (columns > 16u) columns = 16u;
        for (uint32_t local = 0u; local < columns; ++local) {
            uint8_t shift = 0u;
            for (uint32_t group = 0u; group < groups; ++group) {
                uint64_t entry = profile_cursor + 64u +
                    ((uint64_t)group * columns + local) * entry_bytes;
                uint32_t packed = load_u32(profile + entry);
                uint8_t candidate_shift = version == 3u
                    ? (uint8_t)(base_shift + (packed >> 28u))
                    : profile[entry + 4u];
                if (candidate_shift > shift) shift = candidate_shift;
            }
            common_shift[tile * 16u + local] = shift;
            if (shift > tile_shift) tile_shift = shift;
            for (uint32_t group = 0u; group < groups; ++group) {
                uint64_t entry = profile_cursor + 64u +
                    ((uint64_t)group * columns + local) * entry_bytes;
                uint32_t packed = load_u32(profile + entry);
                int32_t multiplier = version == 3u
                    ? (int32_t)(UINT32_C(0x40000000) |
                                ((packed & UINT32_C(0x007fffff)) << 7u))
                    : load_i32(profile + entry);
                int32_t zero = version == 3u
                    ? (int32_t)((packed >> 24u) & 15u)
                    : (int8_t)profile[entry + 5u];
                uint8_t shift = version == 3u
                    ? (uint8_t)(base_shift + (packed >> 28u))
                    : profile[entry + 4u];
                int32_t partial = 0;
                if (version == 3u && (zero & 8) != 0) zero -= 16;
                for (uint32_t inner = 0u; inner < 128u; ++inner) {
                    uint64_t packed_offset = (uint64_t)tile * groups * 1024u +
                        (uint64_t)group * 1024u + (uint64_t)(inner / 8u) * 64u +
                        (uint64_t)(inner % 8u) * 8u + local / 2u;
                    uint8_t packed = weights[packed_offset];
                    uint8_t nibble = (local & 1u) != 0u ? packed >> 4u : packed & 15u;
                    int32_t weight = (nibble & 8u) != 0u ? (int32_t)nibble - 16 : nibble;
                    partial += (int32_t)activation[group * 128u + inner] *
                        (weight - zero);
                }
                wide[tile * 16u + local] +=
                    ((int128_t)partial * multiplier) <<
                    (common_shift[tile * 16u + local] - shift);
            }
        }
        if (tile_shift > row_shift) row_shift = tile_shift;
        profile_cursor += 64u + (uint64_t)groups * columns * entry_bytes;
    }
    for (uint32_t column = 0u; column < n; ++column) {
        uint128_t value = magnitude128(
            wide[column] << (row_shift - common_shift[column]));
        if (value > maximum_wide) maximum_wide = value;
    }
    scaled_maximum = maximum_wide * (uint32_t)activation_multiplier;
    while (output_shift < 126u &&
           scaled_maximum > ((uint128_t)32767u << output_shift)) output_shift++;
    if (scaled_maximum > ((uint128_t)32767u << output_shift)) goto done;
    {
        float expected_scale = (float)ldexp(
            1.0, (int)output_shift - ((int)row_shift + (int)activation_shift));
        if (memcmp(&expected_scale, &actual_scale, sizeof(actual_scale)) != 0)
            goto done;
    }
    for (uint32_t column = 0u; column < n; ++column) {
        int128_t scaled = (wide[column] <<
            (row_shift - common_shift[column])) * activation_multiplier;
        int64_t rounded = round_shift128(scaled, output_shift);
        int32_t expected = rounded < -32768 ? -32768 :
            rounded > 32767 ? 32767 : (int32_t)rounded;
        if (load_i16(ddr + output_offset + (uint64_t)column * 2u) != expected)
            goto done;
    }
    ok = 1;
done:
    free(common_shift);
    free(wide);
    free(activation);
    return ok;
}

static uint8_t *read_file(const char *path, size_t *bytes)
{
    FILE *stream = fopen(path, "rb");
    long size;
    uint8_t *value;
    if (stream == NULL || fseek(stream, 0, SEEK_END) != 0) return NULL;
    size = ftell(stream);
    if (size < (long)HEADER_BYTES || fseek(stream, 0, SEEK_SET) != 0) {
        fclose(stream);
        return NULL;
    }
    value = (uint8_t *)malloc((size_t)size);
    if (value == NULL || fread(value, 1u, (size_t)size, stream) != (size_t)size) {
        free(value);
        fclose(stream);
        return NULL;
    }
    fclose(stream);
    *bytes = (size_t)size;
    return value;
}

static uint16_t command_id(const uint8_t *command)
{
    return (uint16_t)((load_u64(command + 8u) >> 48u) & UINT64_C(0x3ff));
}

int main(int argc, char **argv)
{
    static const uint8_t magic[8] = {'Q', '2', '5', 'M', '4', 'S', '1', 0};
    uint8_t *ddr = NULL;
    uint8_t *l1 = NULL;
    size_t package_bytes = 0u;
    uint64_t bases[6] = {0u};
    uint64_t total_bytes, source_offset, weight_offset, work_offset;
    uint64_t output_offset, command_offset, command_bytes;
    uint32_t command_count, command_start;
    uint32_t k, n, groups, tiles;
    npu_config_t config;
    npu_model_t model;
    int exit_code = 1;

    if (argc != 2) {
        fprintf(stderr, "usage: %s PACKAGE.q25m4s1\n", argv[0]);
        return 2;
    }
    ddr = read_file(argv[1], &package_bytes);
    if (ddr == NULL || memcmp(ddr, magic, sizeof(magic)) != 0 ||
        load_u32(ddr + 8u) != 1u || load_u32(ddr + 12u) != HEADER_BYTES ||
        load_u64(ddr + 52u) != 0u) {
        fprintf(stderr, "invalid Q25M4S1 CModel package header\n");
        goto cleanup;
    }
    command_count = load_u32(ddr + 40u);
    k = load_u32(ddr + 24u);
    n = load_u32(ddr + 28u);
    groups = load_u32(ddr + 32u);
    tiles = load_u32(ddr + 36u);
    total_bytes = load_u64(ddr + 60u);
    source_offset = load_u64(ddr + 84u);
    weight_offset = load_u64(ddr + 100u);
    work_offset = load_u64(ddr + 116u);
    output_offset = load_u64(ddr + 132u);
    command_offset = load_u64(ddr + 148u);
    command_bytes = load_u64(ddr + 156u);
    if (total_bytes != package_bytes || command_count == 0u ||
        command_bytes != (uint64_t)command_count * COMMAND_BYTES ||
        command_offset > total_bytes || command_bytes > total_bytes - command_offset ||
        source_offset >= total_bytes || weight_offset >= total_bytes ||
        work_offset >= total_bytes || output_offset >= total_bytes) {
        fprintf(stderr, "Q25M4S1 section bounds are invalid\n");
        goto cleanup;
    }
    l1 = (uint8_t *)calloc(1u, L1_BYTES);
    if (l1 == NULL) goto cleanup;
    bases[1] = source_offset;
    bases[2] = weight_offset;
    bases[3] = work_offset;
    bases[4] = output_offset;
    bases[5] = work_offset;
    npu_config_reference(&config);
    config.l1_bytes = L1_BYTES;
    if (npu_model_init(&model, &config, l1, L1_BYTES, ddr, package_bytes) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0u, (total_bytes - 8u) & ~UINT64_C(7)) !=
            NPU_STATUS_SUCCESS) {
        fprintf(stderr, "cannot initialize Q25M4S1 CModel\n");
        goto cleanup;
    }
    for (command_start = 0u; command_start < command_count;) {
        uint32_t batch = command_count - command_start;
        uint32_t index;
        if (batch > config.task_entries) batch = config.task_entries;
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = ddr + command_offset +
                (uint64_t)(command_start + index) * COMMAND_BYTES;
            npu_status_t status = npu_model_submit_wire(
                &model, load_u64(command), load_u64(command + 8u));
            if (status != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "submit failed command=%u status=%u\n",
                        command_start + index, (unsigned)status);
                goto cleanup;
            }
        }
        if (npu_model_run(&model, UINT64_C(1000000000)) != NPU_STATUS_SUCCESS) {
            fprintf(stderr, "Q25M4S1 run timed out cycles=%" PRIu64 "\n", model.cycle);
            goto cleanup;
        }
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = ddr + command_offset +
                (uint64_t)(command_start + index) * COMMAND_BYTES;
            npu_task_result_t result = {0};
            npu_status_t status = npu_model_query(
                &model, command_id(command), 1, &result);
            if (status != NPU_STATUS_SUCCESS || result.status != NPU_STATUS_SUCCESS) {
                fprintf(stderr,
                        "task failed command=%u query=%u status=%u fault=0x%" PRIx64 "\n",
                        command_start + index, (unsigned)status,
                        (unsigned)result.status, result.fault_addr);
                goto cleanup;
            }
        }
        command_start += batch;
    }
    {
        const uint8_t *last = ddr + command_offset +
            (uint64_t)(command_count - 1u) * COMMAND_BYTES;
        uint64_t payload = load_u64(last);
        uint32_t destination = (uint32_t)((payload >> 24u) & UINT64_C(0x0fffffff));
        uint32_t selector = (destination >> 24u) & 7u;
        uint32_t offset = destination & 0x00ffffffu;
        float scale = 0.0f;
        if (((destination >> 27u) & 1u) == 0u || selector != 3u ||
            (uint64_t)offset + sizeof(scale) > total_bytes - work_offset) {
            fprintf(stderr, "last command is not the output-scale writeback\n");
            goto cleanup;
        }
        memcpy(&scale, ddr + work_offset + offset, sizeof(scale));
        if (!(scale > 0.0f) || !isfinite(scale)) {
            fprintf(stderr, "MQR4 output scale was not produced\n");
            goto cleanup;
        }
        if (!check_cpu_golden(ddr, k, n, groups, tiles, source_offset,
                              weight_offset, work_offset, output_offset,
                              scale)) {
            fprintf(stderr, "MQR4 output differs from scalar CPU golden\n");
            goto cleanup;
        }
        printf("QWEN25_MQR4_V2_SOC_PACKAGE_PASS commands=%u cycles=%" PRIu64
               " output_scale=%.9g cpu_golden=exact\n", command_count,
               model.cycle, (double)scale);
    }
    exit_code = 0;

cleanup:
    free(l1);
    free(ddr);
    return exit_code;
}
