/* Execute the real 24-layer, position-zero Qwen2.5 diagnostic graph. */

#include "npu_cmodel.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 与当前 RTL/CModel 公共配置使用相同物理容量，禁止诊断工具另设容量。 */
#define L1_BYTES NPU_REF_L1_BYTES
#define LAYER_OUTPUT_L1 0xd7c00u
#define ARGMAX_RESULT_L1 0xe0000u
#define HIDDEN 896u
#define LAYERS 24u
#define WINDOW_BYTES (16u * 1024u * 1024u)
#define CMD_BYTES 16u
#define SET_WEIGHT_WINDOW_OPCODE 44u
#define SET_KV_WINDOW_OPCODE 46u
#define EVENT_REARM_OPCODE 2u
#define EVENT_REARM_RANGE_OPCODE 52u
#define RTL_TASK_ENTRIES 8u
#define Q25FUL2_PACKAGE_BASE UINT64_C(0x1000000000)
#define EXTERNAL_DESCRIPTOR_BYTES 256u
#define KV_CAPACITY_TOKENS 32768u
#define KV_RECORD_PAIR_BYTES 512u

/* 测试器显式记录物理规模；不能把旧 16-PE/4-PV 默认值当作宽 SoC 的周期证据。
 * 外存周期模型仍是 legacy 64 bit，以下配置不伪造 256-bit DDR 的精确时序。 */
static int hardware_option(const char *name, unsigned fallback, unsigned *result)
{
    const char *text = getenv(name);
    char *tail;
    unsigned long value;
    if (text == NULL) { *result = fallback; return 0; }
    errno = 0;
    value = strtoul(text, &tail, 10);
    if (errno != 0 || text == tail || *tail != '\0' || value > 256u)
        return -1;
    *result = (unsigned)value;
    return 0;
}

static int soc_hardware_config(npu_config_t *config)
{
    unsigned pes, pv, banks;
    npu_config_reference(config);
    if (hardware_option("NPU_CMODEL_MATRIX_PES", config->matrix_physical_pes, &pes) ||
        hardware_option("NPU_CMODEL_ONLINE_PV_LANES", config->online_pv_lanes, &pv) ||
        hardware_option("NPU_CMODEL_L1_BANKS", config->l1_banks, &banks) ||
        (pes != 4u && pes != 8u && pes != 16u && pes != 128u) ||
        (pv != 4u && pv != 8u) || banks == 0u || banks > 64u ||
        (banks & (banks-1u)) != 0u) {
        fprintf(stderr, "invalid CModel hardware configuration\n");
        return -1;
    }
    config->matrix_physical_pes = (uint8_t)pes;
    config->online_pv_lanes = (uint8_t)pv;
    config->l1_banks = (uint16_t)banks;
    config->l1_bytes = L1_BYTES;
    config->task_entries = RTL_TASK_ENTRIES;
    printf("QWEN25_CMODEL_HARDWARE matrix_pes=%u online_pv_lanes=%u l1_banks=%u "
           "l1_bytes=%u task_entries=%u timing_bus_bits=%u cycle_estimate_only=1\n",
           pes, pv, banks, (unsigned)config->l1_bytes,
           (unsigned)config->task_entries, NPU_REF_BUS_DATA_BITS);
    return 0;
}

typedef struct {
    uint64_t count;
    uint64_t estimated_cycles;
    uint64_t matrix_accum_cycles;
} opcode_profile_entry_t;

static uint8_t *read_file(const char *path, size_t *bytes)
{
    FILE *stream = fopen(path, "rb");
    long size;
    uint8_t *data;
    if (stream == NULL || fseek(stream, 0, SEEK_END) != 0) return NULL;
    size = ftell(stream);
    if (size <= 0 || fseek(stream, 0, SEEK_SET) != 0) {
        fclose(stream);
        return NULL;
    }
    data = (uint8_t *)malloc((size_t)size);
    if (data == NULL || fread(data, 1u, (size_t)size, stream) != (size_t)size) {
        free(data);
        fclose(stream);
        return NULL;
    }
    fclose(stream);
    *bytes = (size_t)size;
    return data;
}

static int write_file(const char *path, const uint8_t *data, size_t bytes)
{
    FILE *stream = fopen(path, "wb");
    int status = -1;
    if (stream != NULL && fwrite(data, 1u, bytes, stream) == bytes &&
        fclose(stream) == 0) status = 0;
    else if (stream != NULL) fclose(stream);
    return status;
}

/* Export a compact, layer-major prefix KV image for Q25FUL2's initial KV
 * ring.  Each layer stores [capacity][K,V record pair], so only the populated
 * prefix slots are written here; the package patcher places them at the
 * corresponding per-layer offsets in the full ring. */
static int dump_kv_prefix(const char *path, const uint8_t *ddr,
                          size_t kv_base, uint32_t positions)
{
    FILE *stream;
    uint32_t layer;
    if (path == NULL || path[0] == '\0' || ddr == NULL || positions == 0u ||
        positions > KV_CAPACITY_TOKENS) return -1;
    stream = fopen(path, "wb");
    if (stream == NULL) return -1;
    for (layer = 0u; layer < LAYERS; ++layer) {
        uint32_t position;
        for (position = 0u; position < positions; ++position) {
            const uint8_t *record = ddr + kv_base +
                ((size_t)layer * KV_CAPACITY_TOKENS + position) *
                    KV_RECORD_PAIR_BYTES;
            if (fwrite(record, 1u, KV_RECORD_PAIR_BYTES, stream) !=
                KV_RECORD_PAIR_BYTES) {
                fclose(stream);
                return -1;
            }
        }
    }
    return fclose(stream) == 0 ? 0 : -1;
}

/* Optional raw INT16 layer-output trace for cross-backend diagnostics.
 * Layout is [absolute_position][layer][hidden].  The CModel keeps this
 * completely outside the simulated memories and writes it only when the
 * explicit QWEN25_CMODEL_LAYER_DUMP path is provided. */
static int dump_sequence_layer(const char *path, uint32_t position,
                               uint32_t layer, const uint8_t *data)
{
    FILE *stream;
    uint64_t offset = ((uint64_t)position * LAYERS + layer) * HIDDEN * 2u;

    if (path == NULL || path[0] == '\0' || data == NULL ||
        offset > (uint64_t)LONG_MAX) {
        return -1;
    }
    /* A filtered trace may start at an arbitrary position, so create the
     * sparse file on its first selected layer rather than assuming that the
     * caller also requested position zero. */
    stream = fopen(path, "r+b");
    if (stream == NULL) stream = fopen(path, "w+b");
    if (stream == NULL) return -1;
    if (fseek(stream, (long)offset, SEEK_SET) != 0 ||
        fwrite(data, 1u, HIDDEN * 2u, stream) != HIDDEN * 2u) {
        fclose(stream);
        return -1;
    }
    return fclose(stream) == 0 ? 0 : -1;
}

static int layer_dump_position_matches(uint32_t position)
{
    const char *setting = getenv("QWEN25_CMODEL_LAYER_DUMP_POSITION");
    char *end = NULL;
    unsigned long requested;

    if (setting == NULL || setting[0] == '\0') return 1;
    requested = strtoul(setting, &end, 0);
    return end != setting && *end == '\0' && requested == position;
}

static uint64_t load_u64(const uint8_t *source)
{
    uint64_t value = 0u;
    uint32_t index;
    for (index = 0u; index < 8u; ++index)
        value |= (uint64_t)source[index] << (index * 8u);
    return value;
}

static uint32_t load_u32(const uint8_t *source)
{
    return (uint32_t)source[0] | ((uint32_t)source[1] << 8u) |
           ((uint32_t)source[2] << 16u) | ((uint32_t)source[3] << 24u);
}

static void store_u64(uint8_t *destination, uint64_t value)
{
    uint32_t index;
    for (index = 0u; index < 8u; ++index) {
        destination[index] = (uint8_t)(value >> (index * 8u));
    }
}

static void audit_kv_position(const uint8_t *ddr, size_t kv_base,
                              uint32_t position)
{
    uint32_t layer;
    uint32_t nonzero_layers = 0u;
    uint64_t hash = UINT64_C(1469598103934665603);

    for (layer = 0u; layer < LAYERS; ++layer) {
        const uint8_t *record = ddr + kv_base +
            ((size_t)layer * KV_CAPACITY_TOKENS + position) *
                KV_RECORD_PAIR_BYTES;
        uint32_t byte_index;
        uint8_t nonzero = 0u;
        for (byte_index = 0u; byte_index < KV_RECORD_PAIR_BYTES; ++byte_index) {
            nonzero |= record[byte_index];
            hash ^= record[byte_index];
            hash *= UINT64_C(1099511628211);
        }
        nonzero_layers += nonzero != 0u;
    }
    printf("QWEN25_STATIC_FULL_KV_AUDIT position=%u nonzero_layers=%u "
           "fnv1a=%016" PRIx64 "\n", position, nonzero_layers, hash);
}

/* Q25FUL2 command images carry MQR4/DYNAMIC_A8 descriptor pointers in the
 * package's 40-bit address space.  The CModel places the same descriptor
 * bytes in the local parameter image, so preserve the descriptor-relative
 * offset while translating only command fields 48 and 50.  Already-local
 * command images are below the package base and pass through unchanged. */
static int relocate_external_descriptor(uint8_t *command,
                                        uint64_t source_base,
                                        size_t parameter_base,
                                        size_t parameter_bytes)
{
    uint64_t low = load_u64(command);
    uint64_t high = load_u64(command + 8u);
    uint32_t field = (uint32_t)(high >> 58u) & 0x3fu;
    uint64_t relative;
    uint64_t local;

    if (field != 48u && field != 50u) {
        return 0;
    }
    if (low < Q25FUL2_PACKAGE_BASE) {
        return 0;
    }
    if (parameter_bytes < EXTERNAL_DESCRIPTOR_BYTES ||
        low < source_base ||
        low - source_base > (uint64_t)parameter_bytes -
            EXTERNAL_DESCRIPTOR_BYTES) {
        return -1;
    }
    relative = low - source_base;
    local = (uint64_t)parameter_base + relative;
    if (local > (uint64_t)parameter_base + parameter_bytes -
            EXTERNAL_DESCRIPTOR_BYTES) {
        return -1;
    }
    store_u64(command, local);
    return 0;
}

static int ensure_command_capacity(
    uint8_t **buffer,
    size_t *capacity,
    uint32_t needed)
{
    size_t next_capacity;
    uint8_t *resized;

    if ((size_t)needed <= *capacity) {
        return 0;
    }
    next_capacity = *capacity == 0u ? 1024u : *capacity;
    while (next_capacity < (size_t)needed) {
        if (next_capacity > SIZE_MAX / 2u) {
            return -1;
        }
        next_capacity *= 2u;
    }
    if (next_capacity > SIZE_MAX / CMD_BYTES) {
        return -1;
    }
    resized = (uint8_t *)realloc(*buffer, next_capacity * CMD_BYTES);
    if (resized == NULL) {
        return -1;
    }
    *buffer = resized;
    *capacity = next_capacity;
    return 0;
}

static int materialize_context_commands(
    const uint8_t *source,
    uint32_t source_count,
    uint32_t position,
    uint32_t valid_tokens,
    uint64_t source_base,
    size_t parameter_base,
    size_t parameter_bytes,
    uint8_t **materialized,
    uint32_t *materialized_count,
    uint8_t *checkpoint_bytes)
{
    uint8_t *output;
    uint32_t *old_to_new;
    uint32_t input_index = 0u;
    uint32_t output_count = 0u;
    uint32_t checkpoint_index;
    uint32_t loop_body_start = 0u;
    uint32_t loop_end_index = 0u;
    uint32_t loop_iteration = 0u;
    uint32_t loop_iterations = 0u;
    uint8_t loop_chunk_log2 = 0u;
    uint8_t loop_active = 0u;
    size_t output_capacity;

    if (source == NULL || materialized == NULL || materialized_count == NULL ||
        checkpoint_bytes == NULL || source_count == 0u || valid_tokens == 0u) {
        return -1;
    }
    /* A compact command image can replay each attention body many times.
     * Reserve a safe upper bound for this launch; unlike the package itself,
     * this expanded array exists only in the functional CModel runner. */
    output_capacity = (size_t)source_count *
        (((size_t)valid_tokens + 127u) / 128u + 1u);
    if (output_capacity < source_count ||
        output_capacity > SIZE_MAX / CMD_BYTES) {
        return -1;
    }
    output = (uint8_t *)malloc(output_capacity * CMD_BYTES);
    old_to_new = (uint32_t *)malloc((size_t)source_count * sizeof(*old_to_new));
    if (output == NULL || old_to_new == NULL) {
        free(output);
        free(old_to_new);
        return -1;
    }
    for (input_index = 0u; input_index < source_count; ++input_index) {
        old_to_new[input_index] = UINT32_MAX;
    }
    input_index = 0u;
    while (input_index < source_count) {
        uint8_t command[CMD_BYTES];
        uint64_t low;
        uint64_t high;
        uint8_t is_guard;
        uint8_t take_guard;
        uint16_t skip_commands;
        uint8_t is_patch;
        uint8_t patch_target;
        uint8_t wrap_log2;
        uint16_t stride_bytes;
        int32_t position_bias;
        uint8_t loop_kind;
        uint16_t loop_body_commands;
        uint8_t decoded_chunk_log2;

        memcpy(command, source + (size_t)input_index * CMD_BYTES, CMD_BYTES);
        if (relocate_external_descriptor(command, source_base, parameter_base,
                                          parameter_bytes) != 0) {
            free(output);
            free(old_to_new);
            return -1;
        }
        low = load_u64(command);
        high = load_u64(command + 8u);
        if (npu_program_context_patch_decode(
                low, high, &is_patch, &patch_target, &wrap_log2,
                &stride_bytes, &position_bias) != NPU_STATUS_SUCCESS) {
            free(output);
            free(old_to_new);
            return -1;
        }
        if (npu_program_context_loop_decode(
                low, high, &loop_kind, &loop_body_commands,
                &decoded_chunk_log2) != NPU_STATUS_SUCCESS) {
            free(output);
            free(old_to_new);
            return -1;
        }
        if (loop_kind == NPU_CONTEXT_LOOP_BEGIN) {
            if (loop_active != 0u || input_index + 2u > source_count ||
                (uint32_t)loop_body_commands >
                    source_count - input_index - 2u) {
                free(output);
                free(old_to_new);
                return -1;
            }
            loop_active = 1u;
            loop_iteration = 0u;
            loop_chunk_log2 = decoded_chunk_log2;
            loop_iterations = (valid_tokens +
                ((UINT32_C(1) << loop_chunk_log2) - 1u)) >> loop_chunk_log2;
            loop_body_start = input_index + 1u;
            loop_end_index = loop_body_start + loop_body_commands;
            old_to_new[input_index] = output_count;
            ++input_index;
            continue;
        }
        if (loop_kind == NPU_CONTEXT_LOOP_END) {
            if (loop_active == 0u || input_index != loop_end_index) {
                free(output);
                free(old_to_new);
                return -1;
            }
            old_to_new[input_index] = output_count;
            if (loop_iteration + 1u < loop_iterations) {
                ++loop_iteration;
                input_index = loop_body_start;
            } else {
                loop_active = 0u;
                ++input_index;
            }
            continue;
        }
        if (is_patch == 0u && npu_program_context_guard_decode(
                low, high, position, valid_tokens, &is_guard,
                &take_guard, &skip_commands) != NPU_STATUS_SUCCESS) {
            free(output);
            free(old_to_new);
            return -1;
        }
        if (is_patch == 0u && is_guard != 0u) {
            uint32_t end = input_index + 1u;
            uint32_t index;
            if (take_guard != 0u) {
                if ((uint32_t)skip_commands > source_count - end) {
                    free(output);
                    free(old_to_new);
                    return -1;
                }
                end += (uint32_t)skip_commands;
            }
            for (index = input_index; index < end; ++index) {
                old_to_new[index] = output_count;
            }
            input_index = end;
            continue;
        }
        if (npu_program_context_patch_decode(
                low, high, &is_patch, &patch_target, &wrap_log2,
                &stride_bytes, &position_bias) != NPU_STATUS_SUCCESS) {
            free(output);
            free(old_to_new);
            return -1;
        }
        if (is_patch != 0u) {
            uint8_t next[CMD_BYTES];
            uint64_t next_low;
            uint64_t next_high;
            uint64_t patched_low;
            uint64_t patched_high;

            if (input_index + 1u >= source_count) {
                free(output);
                free(old_to_new);
                return -1;
            }
            memcpy(next, source + (size_t)(input_index + 1u) * CMD_BYTES,
                   CMD_BYTES);
            if (relocate_external_descriptor(next, source_base, parameter_base,
                                              parameter_bytes) != 0) {
                free(output);
                free(old_to_new);
                return -1;
            }
            next_low = load_u64(next);
            next_high = load_u64(next + 8u);
            if (((next_high >> 58u) & UINT64_C(0x3f)) == 52u) {
                /* EVENT_REARM_RANGE has no address payload.  A context
                 * patch may be placed immediately before it for stream
                 * alignment, but applying the position delta to its low beat
                 * turns the reserved-zero control payload into BAD_DESC. */
                if (output_count == UINT32_MAX ||
                    ensure_command_capacity(&output, &output_capacity,
                                            output_count + 1u) != 0) {
                    free(output);
                    free(old_to_new);
                    return -1;
                }
                store_u64(output + (size_t)output_count * CMD_BYTES, next_low);
                store_u64(output + (size_t)output_count * CMD_BYTES + 8u,
                          next_high);
                old_to_new[input_index] = output_count;
                old_to_new[input_index + 1u] = output_count;
                ++output_count;
                input_index += 2u;
                continue;
            }
            if (patch_target == NPU_CONTEXT_PATCH_TARGET_ONLINE_VALID_LENGTH) {
                uint32_t patch_valid_tokens = valid_tokens;
                if ((wrap_log2 & NPU_CONTEXT_PATCH_LOOP_RELATIVE) != 0u) {
                    uint32_t consumed = loop_iteration << loop_chunk_log2;
                    if (loop_active == 0u || consumed >= valid_tokens) {
                        free(output);
                        free(old_to_new);
                        return -1;
                    }
                    patch_valid_tokens -= consumed;
                }
                if (npu_program_context_patch_apply_valid_length(
                        next_low, next_high, patch_valid_tokens, position_bias,
                        &patched_low, &patched_high) != NPU_STATUS_SUCCESS) {
                    free(output);
                    free(old_to_new);
                    return -1;
                }
                if ((wrap_log2 & NPU_CONTEXT_PATCH_LOOP_RELATIVE) != 0u &&
                    loop_iteration != 0u) {
                    /* Compact ONLINE_SOFTMAX_PV metadata [18:17]: UPDATE. */
                    patched_low &= ~UINT64_C(0x0000000000060000);
                    patched_low |= UINT64_C(0x0000000000020000);
                }
            } else {
                uint32_t patch_position = position;
                if ((wrap_log2 & NPU_CONTEXT_PATCH_LOOP_RELATIVE) != 0u) {
                    uint32_t oldest;
                    if (loop_active == 0u || valid_tokens > position + 1u) {
                        free(output);
                        free(old_to_new);
                        return -1;
                    }
                    oldest = position + 1u - valid_tokens;
                    patch_position = oldest +
                        (loop_iteration << loop_chunk_log2);
                }
                if (npu_program_context_patch_apply(
                           next_low, next_high, patch_position, patch_target,
                           wrap_log2 & UINT8_C(0x7f), stride_bytes, position_bias,
                           &patched_low, &patched_high) != NPU_STATUS_SUCCESS) {
                    free(output);
                    free(old_to_new);
                    return -1;
                }
            }
            if (output_count == UINT32_MAX ||
                ensure_command_capacity(&output, &output_capacity,
                                        output_count + 1u) != 0) {
                free(output);
                free(old_to_new);
                return -1;
            }
            store_u64(output + (size_t)output_count * CMD_BYTES, patched_low);
            store_u64(output + (size_t)output_count * CMD_BYTES + 8u,
                      patched_high);
            old_to_new[input_index] = output_count;
            old_to_new[input_index + 1u] = output_count;
            ++output_count;
            input_index += 2u;
            continue;
        }
        if (output_count == UINT32_MAX ||
            ensure_command_capacity(&output, &output_capacity,
                                    output_count + 1u) != 0) {
            free(output);
            free(old_to_new);
            return -1;
        }
        memcpy(output + (size_t)output_count * CMD_BYTES, command, CMD_BYTES);
        old_to_new[input_index] = output_count;
        ++output_count;
        ++input_index;
    }
    if (loop_active != 0u || output_count == 0u) {
        free(output);
        free(old_to_new);
        return -1;
    }
    for (checkpoint_index = 0u; checkpoint_index < LAYERS;
         ++checkpoint_index) {
        uint32_t old = load_u32(checkpoint_bytes + checkpoint_index * 4u);
        uint32_t mapped = old < source_count ? old_to_new[old] : UINT32_MAX;
        uint32_t probe = old;
        if (mapped == UINT32_MAX) {
            while (probe < source_count && old_to_new[probe] == UINT32_MAX) {
                ++probe;
            }
            mapped = probe < source_count ? old_to_new[probe] : output_count - 1u;
        }
        memcpy(checkpoint_bytes + checkpoint_index * 4u, &mapped,
               sizeof(mapped));
    }
    free(old_to_new);
    *materialized = output;
    *materialized_count = output_count;
    return 0;
}

static uint32_t opcode_field(const uint8_t *command)
{
    return (uint32_t)(load_u64(command + 8u) >> 58u) & 0x3fu;
}

static uint16_t command_id_field(const uint8_t *command)
{
    return (uint16_t)((load_u64(command + 8u) >> 48u) & UINT64_C(0x3ff));
}

/* The scalar input-token L1 address is part of the compiled embedding
 * GATHER, not a permanent runner ABI constant.  Older Q25FUL2 exports used
 * 0x10000 while newer exports place it near the top of L1; derive it from the
 * same source command the NPU will execute so a runner/package version skew
 * cannot silently feed a stale or unrelated token ID. */
static int find_token_index_l1(const uint8_t *commands, uint32_t command_count,
                               uint32_t *address_out)
{
    uint32_t index;

    if (commands == NULL || address_out == NULL) return -1;
    for (index = 0u; index < command_count; ++index) {
        const uint8_t *command = commands + (size_t)index * CMD_BYTES;
        uint64_t low = load_u64(command);
        uint64_t high = load_u64(command + 8u);
        uint32_t opcode = opcode_field(command);
        uint32_t source_ref;
        uint32_t index_ref;
        uint32_t destination_ref;
        uint32_t block_count;
        uint32_t block_bytes;
        uint32_t address;

        if (opcode != 11u) continue; /* GATHER_ND */
        source_ref = (uint32_t)((low >> 52u) & UINT64_C(0x0fff)) |
                     (uint32_t)(high & UINT64_C(0xffff)) << 12u;
        index_ref = (uint32_t)((low >> 36u) & UINT64_C(0xffff));
        destination_ref = (uint32_t)((low >> 20u) & UINT64_C(0xffff));
        block_count = (uint32_t)((low >> 12u) & UINT64_C(0xff)) + 1u;
        block_bytes = (uint32_t)(low & UINT64_C(0xfff)) + 1u;
        /* Embedding weights are the selector-1 DDR image at byte offset zero;
         * the single hidden-width block is gathered into the low L1 panel. */
        if (source_ref != UINT32_C(0x09000000) || block_count != 1u ||
            block_bytes != HIDDEN || destination_ref != 0x600u) {
            continue;
        }
        address = index_ref << 4u;
        if ((address & 3u) != 0u || address > L1_BYTES - sizeof(uint32_t))
            return -1;
        *address_out = address;
        return 0;
    }
    return -1;
}

static size_t align64(size_t value) { return (value + 63u) & ~(size_t)63u; }

static size_t align_window(size_t value)
{
    return (value + (size_t)WINDOW_BYTES - 1u) &
           ~((size_t)WINDOW_BYTES - 1u);
}

/* The loose compiler artifact stores constants and the zero-initialized KV
 * payload contiguously.  Q25FUL2 inserts tokenizer data between them and
 * aligns the KV section to a 16 MiB global-address window.  Recreate that
 * physical layout in CModel so selector 4 writes and windowed selector 5
 * reads refer to the same bytes, exactly as they do in the final SoC image. */
static int place_parameter_and_kv_image(
    uint8_t *ddr, size_t parameter_base,
    const uint8_t *parameters, size_t parameter_bytes,
    size_t kv_file_offset, size_t kv_runtime_offset)
{
    size_t kv_bytes;

    if (ddr == NULL || parameters == NULL ||
        kv_file_offset > parameter_bytes ||
        kv_runtime_offset < kv_file_offset) {
        return -1;
    }
    kv_bytes = parameter_bytes - kv_file_offset;
    memcpy(ddr + parameter_base, parameters, kv_file_offset);
    memcpy(ddr + parameter_base + kv_runtime_offset,
           parameters + kv_file_offset, kv_bytes);
    return 0;
}

static const char *engine_name(uint32_t engine)
{
    static const char *const names[NPU_ENGINE_COUNT] = {
        "control", "dma", "matrix", "vector", "complex"
    };
    return engine < NPU_ENGINE_COUNT ? names[engine] : "unknown";
}

static void account_submitted_task(
    const npu_model_t *model,
    uint16_t command_id,
    opcode_profile_entry_t profile[NPU_ENGINE_COUNT][256])
{
    uint32_t index;

    for (index = 0u; index < model->config.task_entries; ++index) {
        const npu_task_slot_t *slot = &model->tasks[index];
        uint32_t engine;
        uint32_t opcode;

        if (slot->state == NPU_TASK_FREE ||
            slot->result.command_id != command_id) {
            continue;
        }
        engine = (uint32_t)slot->request.cmd.engine;
        opcode = slot->request.cmd.opcode;
        if (engine < NPU_ENGINE_COUNT) {
            profile[engine][opcode].count++;
            profile[engine][opcode].estimated_cycles +=
                slot->estimated_cycles;
            profile[engine][opcode].matrix_accum_cycles +=
                slot->matrix_accum_cycles;
        }
        return;
    }
}

static void print_opcode_profile(
    opcode_profile_entry_t profile[NPU_ENGINE_COUNT][256])
{
    uint32_t engine;
    uint32_t opcode;

    for (engine = 0u; engine < NPU_ENGINE_COUNT; ++engine) {
        for (opcode = 0u; opcode < 256u; ++opcode) {
            const opcode_profile_entry_t *entry = &profile[engine][opcode];

            if (entry->count == 0u) {
                continue;
            }
            printf("QWEN25_CMODEL_OPCODE_PROFILE engine=%s engine_id=%u "
                   "opcode=0x%02x count=%" PRIu64
                   " estimated_cycles=%" PRIu64
                   " matrix_accum_cycles=%" PRIu64 "\n",
                   engine_name(engine), engine, opcode, entry->count,
                   entry->estimated_cycles, entry->matrix_accum_cycles);
        }
    }
}

/* Keep the 32-entry task table full while a non-barrier command range runs.
 * This models the SoC command feeder refilling freed slots concurrently with
 * NPU execution instead of draining the complete table every 32 commands. */
static int run_streaming_range(npu_model_t *model, const uint8_t *commands,
                               uint32_t command_start, uint32_t command_count,
                               uint64_t max_cycles,
                               int emit_task_timeline,
                               opcode_profile_entry_t
                                   profile[NPU_ENGINE_COUNT][256])
{
    uint32_t pending_commands[NPU_MAX_TASKS];
    uint32_t pending_count = 0u;
    uint32_t submitted = 0u;
    uint64_t start_cycle = model->cycle;

    while (submitted < command_count || pending_count != 0u) {
        while (submitted < command_count &&
               pending_count < model->config.task_entries) {
            uint32_t absolute = command_start + submitted;
            const uint8_t *command = commands + (size_t)absolute * CMD_BYTES;
            npu_status_t status = npu_model_submit_wire(
                model, load_u64(command), load_u64(command + 8u));
            if (status == NPU_STATUS_BUSY) break;
            if (status != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "submit failed command=%u status=%u\n",
                        absolute, (unsigned)status);
                return 1;
            }
            account_submitted_task(
                model, command_id_field(command), profile);
            pending_commands[pending_count++] = absolute;
            ++submitted;
        }
        if (pending_count == 0u) {
            fprintf(stderr, "stream feeder made no progress command=%u\n",
                    command_start + submitted);
            return 1;
        }
        (void)npu_model_step_to_event(
            model, max_cycles - (model->cycle - start_cycle) + 1u);
        if (model->cycle - start_cycle > max_cycles) {
            fprintf(stderr, "stream range timed out command=%u cycles=%" PRIu64 "\n",
                    command_start + submitted, model->cycle);
            return 1;
        }
        {
            uint32_t pending = 0u;
            while (pending < pending_count) {
                uint32_t absolute = pending_commands[pending];
                const uint8_t *command = commands + (size_t)absolute * CMD_BYTES;
                uint16_t command_id = command_id_field(command);
                npu_task_result_t result = {0};
                npu_status_t status = npu_model_query(model, command_id, 1, &result);
                if (status == NPU_STATUS_BUSY) {
                    ++pending;
                    continue;
                }
                if (status != NPU_STATUS_SUCCESS ||
                    result.status != NPU_STATUS_SUCCESS) {
                    const char *failure_dump = getenv("QWEN25_CMODEL_FAILURE_L1_DUMP");
                    if (failure_dump != NULL &&
                        write_file(failure_dump, model->l1, model->config.l1_bytes) != 0) {
                        fprintf(stderr, "cannot save failed-task L1 diagnostic\n");
                    }
                    fprintf(stderr,
                            "task failed command=%u id=%u opcode=0x%02x "
                            "wire_lo=0x%016" PRIx64 " wire_hi=0x%016" PRIx64 " "
                            "query=%u status=%u "
                            "fault=0x%" PRIx64 " error=0x%" PRIx32 "\n",
                            absolute, (unsigned)command_id,
                            opcode_field(command), load_u64(command),
                            load_u64(command + 8u), (unsigned)status,
                            (unsigned)result.status, result.fault_addr,
                            result.error_info);
                    return 1;
                }
                if (emit_task_timeline) {
                    printf("QWEN25_CMODEL_TASK command=%u opcode_field=0x%02x "
                           "submit=%" PRIu64 " start=%" PRIu64
                           " end=%" PRIu64 " duration=%" PRIu64 "\n",
                           absolute, opcode_field(command),
                           result.submit_cycle, result.start_cycle,
                           result.end_cycle,
                           result.end_cycle - result.start_cycle);
                }
                pending_commands[pending] = pending_commands[--pending_count];
            }
        }
    }
    return 0;
}

static int read_token_sequence(const char *path, uint32_t **tokens,
                               uint32_t *count)
{
    FILE *stream;
    uint32_t *values = NULL;
    uint32_t length = 0u;
    uint32_t capacity = 0u;
    char word[64];

    if (path == NULL || tokens == NULL || count == NULL) return -1;
    stream = fopen(path, "r");
    if (stream == NULL) return -1;
    while (fscanf(stream, "%63s", word) == 1) {
        char *end = NULL;
        unsigned long value = strtoul(word, &end, 0);
        uint32_t *grown;
        if (end == word || *end != '\0' || value >= 151936ul) {
            free(values);
            fclose(stream);
            return -1;
        }
        if (length == capacity) {
            uint32_t next_capacity = capacity == 0u ? 32u : capacity * 2u;
            grown = (uint32_t *)realloc(values,
                                        (size_t)next_capacity * sizeof(*values));
            if (grown == NULL) {
                free(values);
                fclose(stream);
                return -1;
            }
            values = grown;
            capacity = next_capacity;
        }
        values[length++] = (uint32_t)value;
    }
    fclose(stream);
    if (length == 0u) {
        free(values);
        return -1;
    }
    *tokens = values;
    *count = length;
    return 0;
}

/* Execute a reusable Q25FUL2 graph repeatedly while preserving backing
 * memories (including the KV/session image).  The scheduler is reset at each
 * token boundary so the event pool starts from the same architectural state
 * as the SoC feeder.  This is deliberately a diagnostic entry point: it does
 * not make a structural package executable or replace the SoC manifest gate. */
static int run_token_sequence(
    const uint8_t *source_commands, uint32_t source_count,
    const uint8_t *embedding, size_t embedding_bytes,
    const uint8_t *weights, size_t weight_bytes,
    const uint8_t *parameters, size_t parameter_bytes,
    const uint8_t *checkpoint_template, uint64_t source_base,
    size_t weight_base, size_t parameter_base, uint64_t kv_offset,
    const uint32_t *tokens, uint32_t prompt_token_count,
    uint32_t generated_token_count, const char *output_path,
    int stream_submit, int emit_task_timeline)
{
    uint8_t *ddr = NULL;
    uint8_t *l1 = NULL;
    uint8_t *commands = NULL;
    uint32_t *outputs = NULL;
    uint8_t *checkpoint = NULL;
    size_t kv_file_offset = (size_t)kv_offset;
    size_t kv_runtime_offset;
    size_t runtime_parameter_bytes;
    size_t ddr_bytes;
    uint64_t bases[6] = {0u};
    npu_config_t config;
    npu_model_t model;
    opcode_profile_entry_t profile[NPU_ENGINE_COUNT][256] = {{{0u}}};
    uint32_t position;
    uint32_t token_count;
    uint32_t token_index_l1;
    int result = -1;

    if (find_token_index_l1(source_commands, source_count,
                            &token_index_l1) != 0) {
        fprintf(stderr, "cannot derive token-index L1 address from embedding GATHER\n");
        goto done;
    }

    if (prompt_token_count == 0u || generated_token_count == 0u ||
        prompt_token_count > UINT32_MAX - generated_token_count + 1u ||
        prompt_token_count + generated_token_count - 1u > 32768u) {
        goto done;
    }
    /* The last prompt position already produces generated token zero.  Each
     * further generated token feeds the previous argmax back as the next
     * model input while retaining the same DDR-backed KV ring. */
    token_count = prompt_token_count + generated_token_count - 1u;
    if ((uint64_t)kv_file_offset != kv_offset ||
        kv_file_offset > parameter_bytes) {
        goto done;
    }
    kv_runtime_offset = align_window(kv_file_offset);
    runtime_parameter_bytes = kv_runtime_offset +
        (parameter_bytes - kv_file_offset);
    ddr_bytes = align64(parameter_base + runtime_parameter_bytes + 8u);
    ddr = (uint8_t *)calloc(1u, ddr_bytes);
    l1 = (uint8_t *)calloc(1u, L1_BYTES);
    outputs = (uint32_t *)calloc(token_count, sizeof(*outputs));
    checkpoint = (uint8_t *)malloc(LAYERS * 4u);
    if (ddr == NULL || l1 == NULL || outputs == NULL || checkpoint == NULL)
        goto done;
    memcpy(ddr, embedding, embedding_bytes);
    memcpy(ddr + weight_base, weights, weight_bytes);
    if (place_parameter_and_kv_image(
            ddr, parameter_base, parameters, parameter_bytes,
            kv_file_offset, kv_runtime_offset) != 0) {
        goto done;
    }
    bases[1] = 0u;
    bases[2] = (uint64_t)weight_base;
    bases[3] = (uint64_t)parameter_base;
    bases[4] = (uint64_t)(parameter_base + kv_runtime_offset);
    bases[5] = (uint64_t)parameter_base;
    if (soc_hardware_config(&config) != 0) goto done;
    if (npu_model_init(&model, &config, l1, L1_BYTES, ddr, ddr_bytes) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0u, ddr_bytes - 8u) != NPU_STATUS_SUCCESS)
        goto done;

    for (position = 0u; position < token_count; ++position) {
        uint32_t command_count;
        uint32_t command_start;
        uint32_t next_checkpoint = 0u;
        uint32_t index;
        uint32_t input_token;
        uint64_t previous_layer_cycle = model.cycle;
        uint64_t previous_layer_dma = model.perf.dma_active_cycles;
        uint64_t previous_layer_matrix = model.perf.matrix_mac_active_cycles;

        /* Keep the backing memories (including KV cache) across tokens, but
         * restart the command/event scheduler for each graph invocation.
         * Q25FUL2 reuses event IDs across layer boundaries; a fresh
         * scheduler is the same architectural boundary used by the SoC
         * command feeder and avoids carrying stale event generations into a
         * new token. */
        if (npu_model_init(&model, &config, l1, L1_BYTES, ddr, ddr_bytes) !=
                NPU_STATUS_SUCCESS ||
            npu_model_set_global_address_config(
                &model, bases, 0u, ddr_bytes - 8u) != NPU_STATUS_SUCCESS)
            goto done;
        previous_layer_cycle = model.cycle;
        previous_layer_dma = model.perf.dma_active_cycles;
        previous_layer_matrix = model.perf.matrix_mac_active_cycles;

        memcpy(checkpoint, checkpoint_template, LAYERS * 4u);
        input_token = position < prompt_token_count
            ? tokens[position] : outputs[position - 1u];
        memcpy(l1 + token_index_l1, &input_token, sizeof(input_token));
        if (materialize_context_commands(
                source_commands, source_count, position, position + 1u,
                source_base, parameter_base, parameter_bytes, &commands,
                &command_count, checkpoint) != 0)
            goto done;
        for (command_start = 0u; command_start < command_count;) {
            uint32_t batch = command_count - command_start;
            uint32_t layer_checkpoint = next_checkpoint < LAYERS
                ? load_u32(checkpoint + next_checkpoint * 4u) : UINT32_MAX;
            if (!stream_submit && batch > config.task_entries)
                batch = config.task_entries;
            if (!stream_submit && batch > NPU_MAX_TASKS) batch = NPU_MAX_TASKS;
            if (layer_checkpoint >= command_start &&
                layer_checkpoint < command_start + batch)
                batch = layer_checkpoint - command_start + 1u;
            for (index = 0u; index < batch; ++index) {
                const uint8_t *command = commands +
                    (size_t)(command_start + index) * CMD_BYTES;
                uint32_t opcode = opcode_field(command);
                if (opcode == SET_WEIGHT_WINDOW_OPCODE ||
                    opcode == SET_KV_WINDOW_OPCODE ||
                    opcode == EVENT_REARM_OPCODE ||
                    opcode == EVENT_REARM_RANGE_OPCODE) {
                    batch = index == 0u ? 1u : index;
                    break;
                }
            }
            if (run_streaming_range(&model, commands, command_start, batch,
                                    UINT64_C(1000000000), emit_task_timeline,
                                    profile) != 0)
                goto done;
            command_start += batch;
            if (next_checkpoint < LAYERS &&
                command_start == load_u32(checkpoint + next_checkpoint * 4u) + 1u) {
                const char *layer_dump = getenv("QWEN25_CMODEL_LAYER_DUMP");
                if (layer_dump != NULL && layer_dump_position_matches(position) &&
                    dump_sequence_layer(layer_dump, position, next_checkpoint,
                                        l1 + LAYER_OUTPUT_L1) != 0) {
                    fprintf(stderr, "cannot write CModel sequence layer dump\n");
                    goto done;
                }
                next_checkpoint++;
            }
        }
        if (next_checkpoint != LAYERS) goto done;
        outputs[position] = load_u32(l1 + ARGMAX_RESULT_L1);
        printf("QWEN25_STATIC_FULL_CMODEL_SEQUENCE position=%u input=%u "
               "output=%u commands=%u cycles=%" PRIu64
               " delta_cycles=%" PRIu64 " delta_dma=%" PRIu64
               " delta_matrix_mac=%" PRIu64
               " ddr_read_bytes=%" PRIu64
               " ddr_read_transactions=%" PRIu64
               " dma_compute_overlap=%" PRIu64
               " matrix_complex_overlap=%" PRIu64
               " matrix_hazard_stall=%" PRIu64
               " matrix_operand_stall=%" PRIu64
               " complex_active=%" PRIu64
               " l1_bank_stall=%" PRIu64 "\n", position, input_token,
               outputs[position], command_count, model.cycle,
               model.cycle - previous_layer_cycle,
               model.perf.dma_active_cycles - previous_layer_dma,
               model.perf.matrix_mac_active_cycles - previous_layer_matrix,
               model.perf.dma_stream_read_bytes,
               model.perf.dma_stream_read_transactions,
               model.perf.dma_compute_overlap_cycles,
               model.perf.matrix_complex_overlap_cycles,
               model.perf.matrix_hazard_stall_cycles,
               model.perf.matrix_operand_stall_cycles,
               model.perf.cme_fp_active_cycles,
               model.perf.l1_bank_stall_cycles);
        if (position + 1u >= prompt_token_count) {
            printf("QWEN25_STATIC_FULL_CMODEL_GENERATED index=%u token=%u\n",
                   position + 1u - prompt_token_count, outputs[position]);
        }
        if (getenv("QWEN25_CMODEL_KV_AUDIT") != NULL) {
            audit_kv_position(ddr, parameter_base + kv_runtime_offset,
                              position);
        }
        fflush(stdout);
        free(commands);
        commands = NULL;
    }
    if (write_file(output_path, (const uint8_t *)outputs,
                   (size_t)token_count * sizeof(*outputs)) != 0)
        goto done;
    {
        const char *kv_dump = getenv("QWEN25_CMODEL_KV_DUMP_PREFIX");
        if (kv_dump != NULL && kv_dump[0] != '\0' &&
            dump_kv_prefix(kv_dump, ddr,
                           parameter_base + kv_runtime_offset,
                           prompt_token_count) != 0) {
            fprintf(stderr, "cannot write CModel prefix KV dump: %s\n", kv_dump);
            goto done;
        }
    }
    result = 0;
done:
    free(commands);
    free(checkpoint);
    free(outputs);
    free(ddr);
    free(l1);
    return result;
}

int main(int argc, char **argv)
{
    uint8_t *commands = NULL, *embedding = NULL, *weights = NULL;
    uint8_t *source_commands = NULL;
    uint8_t *parameters = NULL, *checkpoint_raw = NULL;
    uint8_t *ddr = NULL, *l1 = NULL, *output = NULL;
    size_t command_bytes = 0u, embedding_bytes = 0u, weight_bytes = 0u;
    size_t parameter_bytes = 0u, checkpoint_bytes = 0u;
    size_t weight_base, parameter_base, ddr_bytes;
    size_t kv_file_offset, kv_runtime_offset, runtime_parameter_bytes;
    uint64_t source_base;
    uint64_t bases[6] = {0u};
    npu_config_t config;
    npu_model_t model;
    opcode_profile_entry_t opcode_profile[NPU_ENGINE_COUNT][256] = {{{0u}}};
    uint32_t token_id, command_count, command_start, index;
    uint32_t token_index_l1 = 0u;
    uint32_t next_checkpoint = 0u;
    uint32_t debug_stop = UINT32_MAX;
    uint64_t previous_layer_cycle = 0u;
    uint64_t previous_layer_dma = 0u;
    uint64_t previous_layer_matrix_mac = 0u;
    int stream_submit = getenv("QWEN25_CMODEL_BATCH_DRAIN") == NULL;
    int emit_task_timeline =
        getenv("QWEN25_CMODEL_TASK_TIMELINE") != NULL;
    int exit_code = 1;

    if (argc == 2 && strcmp(argv[1], "--describe-hardware") == 0)
        return soc_hardware_config(&config) == 0 ? 0 : 2;
    if (argc != 9 && argc != 11) {
        fprintf(stderr, "usage: runner CMD EMBED WEIGHT PARAM_KV CHECKPOINTS KV_OFFSET TOKEN OUTPUT [STOP_COMMAND L1_OUTPUT]\n");
        return 2;
    }
    source_commands = read_file(argv[1], &command_bytes);
    embedding = read_file(argv[2], &embedding_bytes);
    weights = read_file(argv[3], &weight_bytes);
    parameters = read_file(argv[4], &parameter_bytes);
    checkpoint_raw = read_file(argv[5], &checkpoint_bytes);
    token_id = (uint32_t)strtoul(argv[7], NULL, 0);
    kv_file_offset = (size_t)strtoull(argv[6], NULL, 0);
    if (argc == 11) debug_stop = (uint32_t)strtoul(argv[9], NULL, 0);
    if (source_commands == NULL || embedding == NULL || weights == NULL ||
        parameters == NULL || checkpoint_raw == NULL ||
        command_bytes % CMD_BYTES != 0u || checkpoint_bytes != LAYERS * 4u ||
        embedding_bytes != (size_t)151936u * HIDDEN ||
        parameter_bytes <= LAYERS * HIDDEN) {
        fprintf(stderr, "cannot load full-token images\n");
        goto cleanup;
    }
    if (kv_file_offset > parameter_bytes) {
        fprintf(stderr, "invalid KV file offset\n");
        goto cleanup;
    }
    kv_runtime_offset = align_window(kv_file_offset);
    runtime_parameter_bytes = kv_runtime_offset +
        (parameter_bytes - kv_file_offset);
    command_count = (uint32_t)(command_bytes / CMD_BYTES);
    if (find_token_index_l1(source_commands, command_count,
                            &token_index_l1) != 0) {
        fprintf(stderr, "cannot derive token-index L1 address from embedding GATHER\n");
        goto cleanup;
    }
    /* The reusable package places the command image before the shared
     * embedding/weight/constants sections.  Do not freeze the constants
     * physical offset here: changing the command graph changes the aligned
     * shared-section start and therefore every external descriptor pointer. */
    {
        size_t command_offset = 512u; /* 256-byte header + 256-byte ABI */
        size_t shared_offset = align64(command_offset + command_bytes);
        size_t embedding_offset = shared_offset;
        size_t weights_offset = align64(embedding_offset + embedding_bytes);
        size_t constants_offset = align64(weights_offset + weight_bytes);
        source_base = Q25FUL2_PACKAGE_BASE + (uint64_t)constants_offset;
    }
    for (index = 0u; index < LAYERS; ++index) {
        uint32_t checkpoint = load_u32(checkpoint_raw + index * 4u);
        if (checkpoint >= command_count || (index != 0u &&
            checkpoint <= load_u32(checkpoint_raw + (index - 1u) * 4u))) {
            fprintf(stderr, "invalid checkpoint table\n");
            goto cleanup;
        }
    }
    weight_base = align64(embedding_bytes);
    parameter_base = align64(weight_base + weight_bytes);
    {
        const char *sequence_path = getenv("QWEN25_CMODEL_SEQUENCE_FILE");
        if (sequence_path != NULL) {
            uint32_t *sequence = NULL;
            uint32_t sequence_count = 0u;
            uint32_t generated_count = 1u;
            int sequence_status;
            const char *generated_text =
                getenv("QWEN25_CMODEL_GENERATE_TOKENS");
            if (read_token_sequence(sequence_path, &sequence,
                                    &sequence_count) != 0) {
                fprintf(stderr, "cannot read CModel token sequence: %s\n",
                        sequence_path);
                goto cleanup;
            }
            if (generated_text != NULL) {
                char *end = NULL;
                unsigned long parsed = strtoul(generated_text, &end, 0);
                if (end == generated_text || *end != '\0' || parsed == 0ul ||
                    parsed > 32768ul) {
                    fprintf(stderr, "invalid QWEN25_CMODEL_GENERATE_TOKENS\n");
                    free(sequence);
                    goto cleanup;
                }
                generated_count = (uint32_t)parsed;
            }
            sequence_status = run_token_sequence(
                source_commands, command_count, embedding, embedding_bytes,
                weights, weight_bytes, parameters, parameter_bytes,
                checkpoint_raw, source_base, weight_base, parameter_base,
                strtoull(argv[6], NULL, 0), sequence, sequence_count,
                generated_count,
                argv[8], stream_submit, emit_task_timeline);
            free(sequence);
            exit_code = sequence_status == 0 ? 0 : 1;
            goto cleanup;
        }
    }
    if (materialize_context_commands(
            source_commands, command_count, 0u, 1u, source_base, parameter_base,
            parameter_bytes, &commands, &command_count,
            checkpoint_raw) != 0) {
        fprintf(stderr, "cannot materialize Q25FUL2 context command stream\n");
        goto cleanup;
    }
    free(source_commands);
    source_commands = NULL;
    command_bytes = (size_t)command_count * CMD_BYTES;
    ddr_bytes = align64(parameter_base + runtime_parameter_bytes + 8u);
    ddr = (uint8_t *)calloc(1u, ddr_bytes);
    l1 = (uint8_t *)calloc(1u, L1_BYTES);
    output = (uint8_t *)calloc(1u, 4u + LAYERS * HIDDEN * 2u);
    if (ddr == NULL || l1 == NULL || output == NULL) {
        fprintf(stderr, "cannot allocate full-token memory\n");
        goto cleanup;
    }
    memcpy(ddr, embedding, embedding_bytes);
    memcpy(ddr + weight_base, weights, weight_bytes);
    if (place_parameter_and_kv_image(
            ddr, parameter_base, parameters, parameter_bytes,
            kv_file_offset, kv_runtime_offset) != 0) {
        fprintf(stderr, "cannot place Q25FUL2 constants/KV image\n");
        goto cleanup;
    }
    memcpy(l1 + token_index_l1, &token_id, sizeof(token_id));
    bases[1] = 0u;
    bases[2] = (uint64_t)weight_base;
    /* Q25FUL2 roots selector 3 at the constants/parameter image.  The SoC
     * runtime uses the same mapping; pointing it at a weight window makes
     * the first profile preload copy weight bytes over QREQUANT records and
     * the following Complex command fails with BAD_DESC. */
    bases[3] = (uint64_t)parameter_base;
    bases[5] = (uint64_t)parameter_base;
    bases[4] = (uint64_t)(parameter_base + kv_runtime_offset);

    /* Match npu_single_core_top's physical task table.  The former 32-entry
     * reference default let compiler schedules pass an unrealistically deep
     * lookahead that blocks the eight-entry RTL scheduler. */
    if (soc_hardware_config(&config) != 0) goto cleanup;
    if (npu_model_init(&model, &config, l1, L1_BYTES, ddr, ddr_bytes) !=
            NPU_STATUS_SUCCESS ||
        npu_model_set_global_address_config(
            &model, bases, 0u, ddr_bytes - 8u) != NPU_STATUS_SUCCESS) {
        fprintf(stderr, "cannot initialize full-token CModel\n");
        goto cleanup;
    }
    for (command_start = 0u; command_start < command_count;) {
        uint32_t batch = command_count - command_start;
        uint32_t checkpoint = next_checkpoint < LAYERS
                                  ? load_u32(checkpoint_raw + next_checkpoint * 4u)
                                  : UINT32_MAX;
        if (!stream_submit && batch > config.task_entries)
            batch = config.task_entries;
        if (!stream_submit && batch > NPU_MAX_TASKS) batch = NPU_MAX_TASKS;
        if (checkpoint >= command_start && checkpoint < command_start + batch)
            batch = checkpoint - command_start + 1u;
        if (debug_stop >= command_start && debug_stop < command_start + batch)
            batch = debug_stop - command_start + 1u;
        /* Global address windows and event generations are sequencer
         * boundaries. Finish all preceding tasks and execute either control
         * command alone before admitting the following commands. */
        for (index = 0u; index < batch; ++index) {
            const uint8_t *command = commands +
                (size_t)(command_start + index) * CMD_BYTES;
            uint32_t opcode = opcode_field(command);
            if (opcode == SET_WEIGHT_WINDOW_OPCODE ||
                opcode == SET_KV_WINDOW_OPCODE ||
                opcode == EVENT_REARM_OPCODE ||
                opcode == EVENT_REARM_RANGE_OPCODE) {
                batch = index == 0u ? 1u : index;
                break;
            }
        }
        if (run_streaming_range(&model, commands, command_start, batch,
                                UINT64_C(1000000000), emit_task_timeline,
                                opcode_profile) != 0)
            goto cleanup;
        command_start += batch;
        if (command_start == debug_stop + 1u) {
            if (write_file(argv[10], l1, L1_BYTES) != 0) {
                fprintf(stderr, "cannot write L1 diagnostic image\n");
                goto cleanup;
            }
            printf("QWEN25_STATIC_FULL_L1_DUMP command=%u cycles=%" PRIu64 "\n",
                   debug_stop, model.cycle);
            exit_code = 0;
            goto cleanup;
        }
        if (next_checkpoint < LAYERS &&
            command_start == load_u32(checkpoint_raw + next_checkpoint * 4u) + 1u) {
            memcpy(output + 4u + next_checkpoint * HIDDEN * 2u,
                   l1 + LAYER_OUTPUT_L1, HIDDEN * 2u);
            printf("QWEN25_FULL_LAYER layer=%u command=%u cycles=%" PRIu64
                   " delta_cycles=%" PRIu64 " delta_dma=%" PRIu64
                   " delta_matrix_mac=%" PRIu64 "\n",
                   next_checkpoint, command_start, model.cycle,
                   model.cycle - previous_layer_cycle,
                   model.perf.dma_active_cycles - previous_layer_dma,
                   model.perf.matrix_mac_active_cycles - previous_layer_matrix_mac);
            previous_layer_cycle = model.cycle;
            previous_layer_dma = model.perf.dma_active_cycles;
            previous_layer_matrix_mac = model.perf.matrix_mac_active_cycles;
            fflush(stdout);
            next_checkpoint++;
        }
    }
    memcpy(output, l1 + ARGMAX_RESULT_L1, 4u);
    if (next_checkpoint != LAYERS ||
        write_file(argv[8], output, 4u + LAYERS * HIDDEN * 2u) != 0) {
        fprintf(stderr, "cannot write full-token checkpoints\n");
        goto cleanup;
    }
    printf("QWEN25_STATIC_FULL_CMODEL_PASS token=%u output=%u commands=%u "
           "cycles=%" PRIu64 " core_active=%" PRIu64 " dma_active=%" PRIu64
           " matrix_mac_active=%" PRIu64 " post_layer_cycles=%" PRIu64
           " post_layer_dma=%" PRIu64 " post_layer_matrix_mac=%" PRIu64
           " ddr_read_bytes=%" PRIu64 " ddr_read_transactions=%" PRIu64
           " ddr_read_estimated_cycles=%" PRIu64
           " dma_compute_overlap=%" PRIu64 " dma_stall=%" PRIu64
           " matrix_overlap=%" PRIu64 " matrix_complex_overlap=%" PRIu64
           " matrix_hazard_stall=%" PRIu64 " matrix_operand_stall=%" PRIu64
           " complex_active=%" PRIu64 " l1_bank_stall=%" PRIu64
           " stream_submit=%u task_entries=%u\n",
           token_id, load_u32(output), command_count, model.cycle,
           model.perf.core_active_cycles, model.perf.dma_active_cycles,
           model.perf.matrix_mac_active_cycles,
           model.cycle - previous_layer_cycle,
           model.perf.dma_active_cycles - previous_layer_dma,
           model.perf.matrix_mac_active_cycles - previous_layer_matrix_mac,
           model.perf.dma_stream_read_bytes,
           model.perf.dma_stream_read_transactions,
           model.perf.dma_stream_read_estimated_cycles,
           model.perf.dma_compute_overlap_cycles,
           model.perf.dma_stall_cycles,
           model.perf.matrix_overlap_cycles,
           model.perf.matrix_complex_overlap_cycles,
           model.perf.matrix_hazard_stall_cycles,
           model.perf.matrix_operand_stall_cycles,
           model.perf.cme_fp_active_cycles,
           model.perf.l1_bank_stall_cycles, (unsigned)stream_submit,
           (unsigned)config.task_entries);
    if (getenv("QWEN25_CMODEL_OPCODE_PROFILE") != NULL) {
        print_opcode_profile(opcode_profile);
    }
    exit_code = 0;

cleanup:
    free(source_commands);
    free(commands);
    free(embedding);
    free(weights);
    free(parameters);
    free(checkpoint_raw);
    free(ddr);
    free(l1);
    free(output);
    return exit_code;
}
