/* Persistent Qwen2.5 full-token session.  CPU work is scalar control only. */

#include "qwen25_static_full_runtime.h"

static void zero_bytes(void *raw, size_t bytes)
{
    volatile uint8_t *destination = (volatile uint8_t *)raw;
    while (bytes != 0u) {
        *destination++ = 0u;
        --bytes;
    }
}

static uint32_t load_le32(const uint8_t *source)
{
    return (uint32_t)source[0] | ((uint32_t)source[1] << 8u) |
           ((uint32_t)source[2] << 16u) | ((uint32_t)source[3] << 24u);
}

static uint64_t load_le64(const uint8_t *source)
{
    uint64_t value = 0u;
    uint32_t index;
    for (index = 0u; index < 8u; ++index) {
        value |= (uint64_t)source[index] << (index * 8u);
    }
    return value;
}

static uint64_t prefill_token_hash(const uint32_t *tokens, uint32_t count)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    uint32_t index;
    for (index = 0u; index < count; ++index) {
        uint32_t byte;
        for (byte = 0u; byte < 4u; ++byte) {
            hash ^= (uint8_t)(tokens[index] >> (byte * 8u));
            hash *= UINT64_C(1099511628211);
        }
    }
    return hash;
}

static void decode_header(const uint8_t *source,
                          qwen25_full_package_header_t *header)
{
    uint32_t index;
    zero_bytes(header, sizeof(*header));
    header->magic = load_le64(source);
    header->version = load_le32(source + 8u);
    header->header_bytes = load_le32(source + 12u);
    header->position_record_bytes = load_le32(source + 16u);
    header->position_count = load_le32(source + 20u);
    header->first_position = load_le32(source + 24u);
    header->kv_capacity_tokens = load_le32(source + 28u);
    header->vocabulary_size = load_le32(source + 32u);
    header->layer_count = load_le32(source + 36u);
    header->kv_head_count = load_le32(source + 40u);
    header->head_dim = load_le32(source + 44u);
    header->kv_element_bytes = load_le32(source + 48u);
    header->kv_token_stride_bytes = load_le32(source + 52u);
    header->input_token_l1 = load_le32(source + 56u);
    header->output_token_l1 = load_le32(source + 60u);
    header->flags = load_le32(source + 64u);
    header->reserved0 = load_le32(source + 68u);
    header->total_bytes = load_le64(source + 72u);
    header->position_table_offset = load_le64(source + 80u);
    header->commands_offset = load_le64(source + 88u);
    header->embedding_offset = load_le64(source + 96u);
    header->weights_offset = load_le64(source + 104u);
    header->constants_offset = load_le64(source + 112u);
    header->tokenizer_offset = load_le64(source + 120u);
    header->initial_kv_offset = load_le64(source + 128u);
    for (index = 0u; index < 32u; ++index) {
        header->package_digest[index] = source[136u + index];
    }
}

static void decode_position(const qwen25_full_session_t *session, uint32_t index,
                            qwen25_full_position_record_t *record)
{
    const uint8_t *source = session->package_bytes +
        session->package.position_table_offset +
        (uint64_t)index * QWEN25_FULL_POSITION_RECORD_BYTES;
    uint32_t byte;
    zero_bytes(record, sizeof(*record));
    record->position = load_le32(source);
    record->valid_tokens = load_le32(source + 4u);
    record->command_offset = load_le64(source + 8u);
    record->command_count = load_le32(source + 16u);
    record->kv_write_slot = load_le32(source + 20u);
    record->max_cycles = load_le64(source + 24u);
    for (byte = 0u; byte < 32u; ++byte) {
        record->command_sha256[byte] = source[32u + byte];
    }
}

static void decode_reusable_descriptor(
    const qwen25_full_session_t *session,
    qwen25_full_reusable_descriptor_t *descriptor)
{
    const uint8_t *source = session->package_bytes +
        session->package.position_table_offset;
    uint32_t index;
    zero_bytes(descriptor, sizeof(*descriptor));
    descriptor->magic = load_le64(source);
    descriptor->version = load_le32(source + 8u);
    descriptor->descriptor_bytes = load_le32(source + 12u);
    descriptor->flags = load_le32(source + 16u);
    descriptor->absolute_position = load_le32(source + 20u);
    descriptor->valid_tokens = load_le32(source + 24u);
    descriptor->retained_first = load_le32(source + 28u);
    descriptor->kv_write_slot = load_le32(source + 32u);
    descriptor->capacity_tokens = load_le32(source + 36u);
    descriptor->chunk_first = load_le32(source + 40u);
    descriptor->chunk_tokens = load_le32(source + 44u);
    descriptor->chunk_count = load_le32(source + 48u);
    descriptor->command_count = load_le32(source + 52u);
    descriptor->reserved0 = load_le32(source + 56u);
    descriptor->reserved1 = load_le32(source + 60u);
    descriptor->command_offset = load_le64(source + 64u);
    descriptor->command_bytes = load_le64(source + 72u);
    descriptor->kv_ddr_offset = load_le64(source + 80u);
    descriptor->kv_l1_offset = load_le64(source + 88u);
    descriptor->online_state_l1 = load_le64(source + 96u);
    descriptor->scores_l1 = load_le64(source + 104u);
    descriptor->values_l1 = load_le64(source + 112u);
    descriptor->output_l1 = load_le64(source + 120u);
    descriptor->max_cycles = load_le64(source + 128u);
    for (index = 0u; index < sizeof(descriptor->reserved); ++index) {
        descriptor->reserved[index] = source[136u + index];
    }
}

static int checked_range(uint64_t offset, uint64_t bytes, uint64_t total)
{
    return offset <= total && bytes <= total - offset;
}

static int decode_prefill_entry(const qwen25_full_session_t *session,
                               const qwen25_full_reusable_descriptor_t *descriptor,
                               uint32_t *count)
{
    uint32_t index;
    uint8_t present = 0u;
    *count = 0u;
    for (index = 0u; index < 32u; ++index) present |= descriptor->reserved[index];
    if (present == 0u) return 1;
    if (load_le64(descriptor->reserved) != QWEN25_FULL_PREFILL_ENTRY_MAGIC ||
        load_le32(descriptor->reserved + 8u) != 1u) return 0;
    for (index = 16u; index < 32u; ++index)
        if (descriptor->reserved[index] != 0u) return 0;
    *count = load_le32(descriptor->reserved + 12u);
    if (*count < 3u || *count >= descriptor->command_count) return 0;
    for (index = 0u; index < 3u; ++index) {
        static const uint32_t opcode[3] = {44u, 46u, 4u};
        const uint8_t *command = session->package_bytes + descriptor->command_offset +
            ((uint64_t)*count - 3u + index) * 16u;
        uint64_t high = load_le64(command + 8u);
        uint64_t footer = UINT64_C(0xffffff110000) |
            (index == 2u ? UINT64_C(0xf000) : 0u);
        if (load_le64(command) != 0u || (high >> 58u) != opcode[index] ||
            (high & UINT64_C(0xffffffffffff)) != footer) return 0;
    }
    return 1;
}

static int validate_reusable_command_image(
    const qwen25_full_session_t *session,
    const qwen25_full_reusable_descriptor_t *descriptor)
{
    uint64_t command_index;
    uint32_t patch_count = 0u;
    uint32_t online_count = 0u;
    uint64_t loop_end_index = UINT64_MAX;
    for (command_index = 0u;
         command_index < (uint64_t)descriptor->command_count;
         ++command_index) {
        const uint8_t *command = session->package_bytes +
            descriptor->command_offset + command_index * 16u;
        uint64_t low = load_le64(command);
        uint64_t high = load_le64(command + 8u);
        uint32_t field = (uint32_t)((high >> 58u) & UINT64_C(0x3f));
        if (field == QWEN25_FULL_CMD_FIELD_ONLINE_SOFTMAX_PV) {
            ++online_count;
        } else if (field == QWEN25_FULL_CMD_FIELD_CONTEXT_META) {
            uint32_t marker = (uint32_t)((high >> 16u) & UINT64_C(0xff));
            if (marker == QWEN25_FULL_CONTEXT_META_GUARD_MARKER) {
                if (((low >> 48u) & UINT64_C(0xffff)) == 0u ||
                    ((low >> 32u) & UINT64_C(0xffff)) != 0u ||
                    (high & UINT64_C(0x3fff)) != 0u ||
                    ((high >> 24u) & UINT64_C(0xffffff)) != 0u) {
                    return 0;
                }
                continue;
            }
            if (marker == QWEN25_FULL_CONTEXT_META_LOOP_BEGIN_MARKER) {
                uint64_t body_commands = (low >> 48u) & UINT64_C(0xffff);
                uint64_t chunk_log2 = (low >> 32u) & UINT64_C(0xff);
                if (loop_end_index != UINT64_MAX ||
                    (low & UINT64_C(0xffffff)) !=
                        QWEN25_FULL_CONTEXT_LOOP_MAGIC ||
                    body_commands == 0u || chunk_log2 == 0u ||
                    chunk_log2 > 18u ||
                    ((low >> 24u) & UINT64_C(0xff)) != 0u ||
                    (high & UINT64_C(0xffff)) != 0u ||
                    ((high >> 24u) & UINT64_C(0xffffff)) != 0u ||
                    command_index + 2u >=
                        (uint64_t)descriptor->command_count ||
                    body_commands > (uint64_t)descriptor->command_count -
                        command_index - 2u) {
                    return 0;
                }
                loop_end_index = command_index + body_commands + 1u;
                continue;
            }
            if (marker == QWEN25_FULL_CONTEXT_META_LOOP_END_MARKER) {
                if (loop_end_index != command_index ||
                    (low & UINT64_C(0xffffff)) !=
                        QWEN25_FULL_CONTEXT_LOOP_MAGIC ||
                    (low >> 24u) != 0u ||
                    (high & UINT64_C(0xffff)) != 0u ||
                    ((high >> 24u) & UINT64_C(0xffffff)) != 0u) {
                    return 0;
                }
                loop_end_index = UINT64_MAX;
                continue;
            }
            if (marker != QWEN25_FULL_CONTEXT_META_PATCH_MARKER ||
                (low & UINT64_C(0xffffff)) !=
                    QWEN25_FULL_CONTEXT_PATCH_MAGIC ||
                ((low >> 24u) & UINT64_C(0xff)) != 0u ||
                ((high >> 24u) & UINT64_C(0xffffff)) != 0u ||
                (high & UINT64_C(0x3)) > 2u ||
                (((low >> 32u) & UINT64_C(0x7f)) > 18u) ||
                ((((low >> 32u) & UINT64_C(0x80)) != 0u) &&
                 loop_end_index == UINT64_MAX) ||
                (((low >> 48u) == 0u) &&
                 ((high & UINT64_C(0x3)) != 2u))) {
                return 0;
            }
            if ((high & UINT64_C(0x3)) == 2u) {
                uint64_t next_low;
                uint64_t next_high;
                if (command_index + 1u >= (uint64_t)descriptor->command_count) {
                    return 0;
                }
                next_low = load_le64(session->package_bytes +
                    descriptor->command_offset + (command_index + 1u) * 16u);
                next_high = load_le64(session->package_bytes +
                    descriptor->command_offset + (command_index + 1u) * 16u + 8u);
                if (((next_high >> 58u) & UINT64_C(0x3f)) !=
                        QWEN25_FULL_CMD_FIELD_ONLINE_SOFTMAX_PV ||
                    ((next_high >> 16u) & UINT64_C(0x3)) !=
                        QWEN25_FULL_INT16_DTYPE_CODE ||
                    (next_low & UINT64_C(1)) == 0u) {
                    return 0;
                }
            }
            ++patch_count;
        }
    }
    return loop_end_index == UINT64_MAX && patch_count != 0u &&
        online_count != 0u;
}

static uint32_t add_pe(qwen25_full_pe_counters_t *total,
                       const qwen25_full_pe_counters_t *before,
                       const qwen25_full_pe_counters_t *after)
{
    if (after->active_cycles < before->active_cycles ||
        after->issued_slots < before->issued_slots ||
        after->occupied_slots < before->occupied_slots) {
        return QWEN25_FULL_EDEVICE;
    }
    total->active_cycles += after->active_cycles - before->active_cycles;
    total->issued_slots += after->issued_slots - before->issued_slots;
    total->occupied_slots += after->occupied_slots - before->occupied_slots;
    return QWEN25_FULL_OK;
}

uint32_t qwen25_full_session_init(qwen25_full_session_t *session,
                                  const void *package_cpu,
                                  uint64_t package_physical,
                                  const qwen25_full_platform_t *platform)
{
    const qwen25_full_package_header_t *header;
    const uint8_t *package_bytes = package_cpu;
    uint64_t table_bytes;
    uint64_t kv_bytes;
    uint32_t index;
    uint32_t reusable_package;

    if (session == NULL || package_cpu == NULL || platform == NULL ||
        platform->configure_session == NULL || platform->write_l1_u32 == NULL ||
        platform->set_program_context == NULL ||
        platform->launch_and_wait == NULL ||
        platform->read_l1_u32 == NULL || platform->uart_token == NULL ||
        platform->read_pe_counters == NULL ||
        package_physical > UINT64_MAX - QWEN25_FULL_PACKAGE_HEADER_BYTES) {
        return QWEN25_FULL_EINVAL;
    }
    zero_bytes(session, sizeof(*session));
    decode_header(package_bytes, &session->package);
    header = &session->package;
    reusable_package = header->magic == QWEN25_FULL_REUSABLE_PACKAGE_MAGIC;
    if ((header->magic != QWEN25_FULL_PACKAGE_MAGIC && !reusable_package) ||
        (!reusable_package && header->version != QWEN25_FULL_PACKAGE_VERSION) ||
        (reusable_package &&
         header->version != QWEN25_FULL_REUSABLE_PACKAGE_VERSION) ||
        header->header_bytes != QWEN25_FULL_PACKAGE_HEADER_BYTES ||
        header->position_count == 0u || header->first_position != 0u ||
        header->kv_capacity_tokens == 0u ||
        header->kv_capacity_tokens > QWEN25_FULL_HARDWARE_CONTEXT_MAX_TOKENS ||
        header->position_count > QWEN25_FULL_HARDWARE_CONTEXT_MAX_TOKENS ||
        header->vocabulary_size == 0u || header->layer_count == 0u ||
        header->kv_head_count == 0u || header->head_dim == 0u ||
        header->kv_element_bytes == 0u || header->kv_token_stride_bytes == 0u ||
        header->total_bytes < QWEN25_FULL_PACKAGE_HEADER_BYTES ||
        (!reusable_package &&
         (header->position_record_bytes != QWEN25_FULL_POSITION_RECORD_BYTES ||
          header->flags != (QWEN25_FULL_FLAG_POSITION_SPECIALIZED |
                            QWEN25_FULL_FLAG_KV_RING))) ||
        (reusable_package &&
         (header->position_record_bytes != QWEN25_FULL_PACKAGE_HEADER_BYTES ||
          (header->flags & (QWEN25_FULL_FLAG_REUSABLE_CONTEXT |
                            QWEN25_FULL_FLAG_KV_RING |
                            QWEN25_FULL_FLAG_ONLINE_SOFTMAX_PV)) !=
           (QWEN25_FULL_FLAG_REUSABLE_CONTEXT |
            QWEN25_FULL_FLAG_KV_RING |
            QWEN25_FULL_FLAG_ONLINE_SOFTMAX_PV)))) {
        return QWEN25_FULL_EPACKAGE;
    }
    table_bytes = (uint64_t)header->position_count * header->position_record_bytes;
    if (header->kv_token_stride_bytes != 0u &&
        header->kv_capacity_tokens >
            UINT64_MAX / (uint64_t)header->kv_token_stride_bytes) {
        return QWEN25_FULL_EPACKAGE;
    }
    kv_bytes = (uint64_t)header->kv_capacity_tokens *
               (uint64_t)header->kv_token_stride_bytes;
    if (!checked_range(header->position_table_offset, table_bytes,
                       header->total_bytes) ||
        header->commands_offset < header->position_table_offset + table_bytes ||
        !checked_range(header->initial_kv_offset, kv_bytes,
                       header->total_bytes)) {
        return QWEN25_FULL_EPACKAGE;
    }
    session->package_bytes = package_bytes;
    session->platform = *platform;
    session->package_physical = package_physical;
    session->absolute_position = header->first_position;
    session->retained_first_position = header->first_position;
    session->next_kv_write_slot = header->first_position % header->kv_capacity_tokens;
    session->reusable_context = reusable_package;
    if (reusable_package &&
        load_le64(package_bytes + QWEN25_FULL_PREFILL_META_OFFSET) ==
            QWEN25_FULL_PREFILL_META_MAGIC) {
        const uint8_t *metadata = package_bytes + QWEN25_FULL_PREFILL_META_OFFSET;
        uint32_t metadata_version = load_le32(metadata + 8u);
        uint32_t cached_tokens = load_le32(metadata + 12u);
        uint32_t cached_next = load_le32(metadata + 24u);
        if (metadata_version != 1u || cached_tokens == 0u ||
            cached_tokens >= header->kv_capacity_tokens ||
            cached_next >= header->vocabulary_size ||
            !checked_range(header->initial_kv_offset,
                           (uint64_t)header->kv_capacity_tokens *
                               header->kv_token_stride_bytes,
                           header->total_bytes)) {
            zero_bytes(session, sizeof(*session));
            return QWEN25_FULL_EPACKAGE;
        }
        session->prefill_token_count = cached_tokens;
        session->prefill_token_hash = load_le64(metadata + 16u);
        session->prefill_next_token = cached_next;
        session->prefill_cache_valid = 1u;
    }
    session->context_limit_tokens = session->reusable_context != 0u
        ? header->kv_capacity_tokens : header->position_count;
    if (session->reusable_context != 0u) {
        qwen25_full_reusable_descriptor_t descriptor;
        decode_reusable_descriptor(session, &descriptor);
        if (descriptor.magic != QWEN25_FULL_REUSABLE_DESCRIPTOR_MAGIC ||
            descriptor.version != QWEN25_FULL_REUSABLE_PACKAGE_VERSION ||
            descriptor.descriptor_bytes != QWEN25_FULL_PACKAGE_HEADER_BYTES ||
            (descriptor.flags &
             QWEN25_FULL_DESCRIPTOR_FLAG_ONLINE_SOFTMAX_PV) == 0u ||
            descriptor.capacity_tokens != header->kv_capacity_tokens ||
            descriptor.absolute_position != 0u || descriptor.valid_tokens != 1u ||
            descriptor.retained_first != 0u || descriptor.kv_write_slot != 0u ||
            descriptor.chunk_first != 0u || descriptor.chunk_tokens == 0u ||
            descriptor.chunk_tokens > 128u ||
            descriptor.chunk_count !=
                (descriptor.capacity_tokens + 127u) / 128u ||
            descriptor.command_count == 0u ||
            descriptor.command_bytes != (uint64_t)descriptor.command_count * 16u ||
            descriptor.max_cycles == 0u ||
            !checked_range(descriptor.command_offset, descriptor.command_bytes,
                           header->total_bytes) ||
            descriptor.command_offset < header->commands_offset ||
            descriptor.kv_l1_offset +
                (uint64_t)descriptor.chunk_tokens * header->kv_element_bytes *
                2u * header->kv_head_count * header->head_dim > UINT32_C(0x100000)) {
            zero_bytes(session, sizeof(*session));
            return QWEN25_FULL_EPACKAGE;
        }
        /* New compiler-produced images carry the prevalidated metadata
         * counts in the descriptor's former reserved fields.  Walking
         * millions of cmd128 records through uncached DDR at boot would
         * dominate startup (and is redundant with host/package checks), so
         * only legacy descriptors use the full fallback scan. */
        if (descriptor.reserved0 == 0u || descriptor.reserved1 == 0u) {
            if (!validate_reusable_command_image(session, &descriptor)) {
                zero_bytes(session, sizeof(*session));
                return QWEN25_FULL_EPACKAGE;
            }
        } else if (descriptor.reserved0 > descriptor.command_count ||
                   descriptor.reserved1 > descriptor.command_count) {
            zero_bytes(session, sizeof(*session));
            return QWEN25_FULL_EPACKAGE;
        }
        session->reusable_descriptor = descriptor;
        if (!decode_prefill_entry(session, &descriptor, &session->prefill_command_count)) {
            zero_bytes(session, sizeof(*session));
            return QWEN25_FULL_EPACKAGE;
        }
    }
    for (index = 0u; index < header->position_count; ++index) {
        qwen25_full_position_record_t record;
        if (session->reusable_context != 0u) break;
        uint64_t command_bytes;
        uint32_t expected_position = header->first_position + index;
        uint32_t expected_valid = expected_position + 1u;
        decode_position(session, index, &record);
        command_bytes = (uint64_t)record.command_count * 16u;
        if (expected_valid > header->kv_capacity_tokens) {
            expected_valid = header->kv_capacity_tokens;
        }
        if (record.position != expected_position ||
            record.valid_tokens != expected_valid || record.command_count == 0u ||
            record.kv_write_slot != expected_position % header->kv_capacity_tokens ||
            record.max_cycles == 0u ||
            !checked_range(record.command_offset, command_bytes,
                           header->total_bytes)) {
            zero_bytes(session, sizeof(*session));
            return QWEN25_FULL_EPACKAGE;
        }
    }
    if (session->platform.configure_session(
            session->platform.context, package_physical, header) != 0u) {
        zero_bytes(session, sizeof(*session));
        return QWEN25_FULL_EDEVICE;
    }
    session->initialized = 1u;
    return QWEN25_FULL_OK;
}

uint32_t qwen25_full_begin_turn(qwen25_full_session_t *session)
{
    if (session == NULL || session->initialized == 0u || session->turn_open != 0u) {
        return QWEN25_FULL_EINVAL;
    }
    session->turn_index++;
    session->turn_token_index = 0u;
    session->turn_cycles = 0u;
    zero_bytes(&session->turn_pe, sizeof(session->turn_pe));
    session->turn_open = 1u;
    return QWEN25_FULL_OK;
}

uint32_t qwen25_full_try_cached_prefill(qwen25_full_session_t *session,
                                        const uint32_t *tokens,
                                        uint32_t token_count,
                                        uint32_t *output_token)
{
    if (session == NULL || session->initialized == 0u ||
        session->turn_open == 0u || tokens == NULL || output_token == NULL) {
        return QWEN25_FULL_EINVAL;
    }
    if (session->prefill_cache_valid == 0u ||
        session->reusable_context == 0u || session->absolute_position != 0u ||
        session->retained_token_count != 0u ||
        token_count != session->prefill_token_count ||
        prefill_token_hash(tokens, token_count) != session->prefill_token_hash) {
        return 0u;
    }
    session->absolute_position = token_count;
    session->retained_first_position = 0u;
    session->retained_token_count = token_count;
    session->next_kv_write_slot = token_count %
                                 session->package.kv_capacity_tokens;
    session->platform.uart_token(session->platform.context,
                                 session->turn_index,
                                 session->turn_token_index,
                                 session->prefill_next_token);
    session->turn_token_index++;
    *output_token = session->prefill_next_token;
    return 1u;
}

uint32_t qwen25_full_set_context_limit(qwen25_full_session_t *session,
                                       uint32_t limit_tokens)
{
    uint32_t maximum;
    if (session == NULL || session->initialized == 0u || limit_tokens == 0u) {
        return QWEN25_FULL_EINVAL;
    }
    maximum = session->reusable_context != 0u
        ? session->package.kv_capacity_tokens
        : session->package.position_count;
    if (limit_tokens > maximum || limit_tokens < session->absolute_position) {
        return QWEN25_FULL_EPOSITION;
    }
    session->context_limit_tokens = limit_tokens;
    return QWEN25_FULL_OK;
}

uint32_t qwen25_full_context_limit(
    const qwen25_full_session_t *session)
{
    if (session == NULL || session->initialized == 0u) return 0u;
    return session->context_limit_tokens;
}

static uint32_t run_token(qwen25_full_session_t *session,
                               uint32_t input_token,
                               uint32_t emit_uart,
                               uint32_t *output_token,
                               uint32_t prefill_only)
{
    const qwen25_full_package_header_t *header;
    qwen25_full_position_record_t record;
    qwen25_full_pe_counters_t before = {0u, 0u, 0u};
    qwen25_full_pe_counters_t after = {0u, 0u, 0u};
    qwen25_full_pe_counters_t delta = {0u, 0u, 0u};
    uint64_t cycles = 0u;
    uint32_t index;
    uint32_t token;
    uint32_t valid_tokens;
    uint32_t command_count;
    uint64_t command_offset;
    uint64_t max_cycles;
    uint32_t skip_logits = 0u;

    if (session == NULL || session->initialized == 0u ||
        session->turn_open == 0u || output_token == NULL) {
        return QWEN25_FULL_EINVAL;
    }
    header = &session->package;
    if (input_token >= header->vocabulary_size ||
        session->absolute_position < header->first_position) {
        return QWEN25_FULL_ETOKEN;
    }
    if (session->context_limit_tokens == 0u ||
        session->absolute_position >= session->context_limit_tokens) {
        return QWEN25_FULL_EPOSITION;
    }
    if (session->reusable_context != 0u) {
        valid_tokens = session->absolute_position + 1u;
        if (valid_tokens > header->kv_capacity_tokens) {
            valid_tokens = header->kv_capacity_tokens;
        }
        command_count = session->reusable_descriptor.command_count;
        if (prefill_only != 0u && session->prefill_command_count != 0u) {
            command_count = session->prefill_command_count;
            skip_logits = 1u;
        }
        command_offset = session->reusable_descriptor.command_offset;
        max_cycles = session->reusable_descriptor.max_cycles;
        if (session->next_kv_write_slot !=
                session->absolute_position % header->kv_capacity_tokens) {
            return QWEN25_FULL_EPOSITION;
        }
    } else {
        index = session->absolute_position - header->first_position;
        if (index >= header->position_count) {
            return QWEN25_FULL_EPOSITION;
        }
        decode_position(session, index, &record);
        if (record.kv_write_slot != session->next_kv_write_slot) {
            return QWEN25_FULL_EPOSITION;
        }
        valid_tokens = record.valid_tokens;
        command_count = record.command_count;
        command_offset = record.command_offset;
        max_cycles = record.max_cycles;
    }
    if (emit_uart > 1u ||
        session->platform.read_pe_counters(session->platform.context, &before) != 0u) {
        return QWEN25_FULL_EDEVICE;
    }
    if (session->platform.write_l1_u32(
            session->platform.context, header->input_token_l1, input_token) != 0u) {
        return QWEN25_FULL_EDEVICE;
    }
    if (session->platform.set_program_context(
            session->platform.context, session->absolute_position,
            valid_tokens) != 0u) {
        return QWEN25_FULL_EDEVICE;
    }
    if (session->platform.launch_and_wait(
            session->platform.context,
            session->package_physical + command_offset,
            command_count, &cycles) != 0u) {
        return QWEN25_FULL_EDEVICE;
    }
    if (max_cycles != 0u && cycles > max_cycles) {
        return QWEN25_FULL_ECYCLES;
    }
    token = 0u;
    if (skip_logits == 0u && session->platform.read_l1_u32(
            session->platform.context, header->output_token_l1, &token) != 0u) {
        return QWEN25_FULL_EDEVICE;
    }
    if (token >= header->vocabulary_size) {
        return QWEN25_FULL_ETOKEN;
    }
    if (session->platform.read_pe_counters(session->platform.context, &after) != 0u ||
        add_pe(&delta, &before, &after) != QWEN25_FULL_OK) {
        return QWEN25_FULL_EDEVICE;
    }
    session->turn_pe.active_cycles += delta.active_cycles;
    session->turn_pe.issued_slots += delta.issued_slots;
    session->turn_pe.occupied_slots += delta.occupied_slots;
    session->total_pe.active_cycles += delta.active_cycles;
    session->total_pe.issued_slots += delta.issued_slots;
    session->total_pe.occupied_slots += delta.occupied_slots;

    /* The completed NPU program has already written K/V to record.kv_write_slot.
     * Only logical ring metadata changes here; CPU never reads or copies KV. */
    session->absolute_position++;
    if (session->retained_token_count < header->kv_capacity_tokens) {
        session->retained_token_count++;
    } else {
        session->retained_first_position++;
    }
    session->next_kv_write_slot =
        session->absolute_position % header->kv_capacity_tokens;
    session->total_cycles += cycles;
    session->turn_cycles += cycles;
    if (emit_uart != 0u) {
        session->platform.uart_token(session->platform.context, session->turn_index,
                                     session->turn_token_index, token);
        session->turn_token_index++;
    }
    *output_token = token;
    return QWEN25_FULL_OK;
}

uint32_t qwen25_full_run_token(qwen25_full_session_t *session,
                               uint32_t input_token, uint32_t emit_uart,
                               uint32_t *output_token)
{
    return run_token(session, input_token, emit_uart, output_token, 0u);
}

uint32_t qwen25_full_prefill_token(qwen25_full_session_t *session,
                                  uint32_t input_token)
{
    uint32_t unused;
    return run_token(session, input_token, 0u, &unused, 1u);
}

uint32_t qwen25_full_end_turn(qwen25_full_session_t *session)
{
    if (session == NULL || session->initialized == 0u || session->turn_open == 0u) {
        return QWEN25_FULL_EINVAL;
    }
    session->turn_open = 0u;
    return QWEN25_FULL_OK;
}

uint32_t qwen25_full_pe_slot_utilization_ppm(
    const qwen25_full_pe_counters_t *counters)
{
    uint64_t divisor;
    uint64_t numerator;
    uint64_t denominator;
    if (counters == NULL || counters->issued_slots == 0u ||
        counters->occupied_slots > counters->issued_slots) {
        return 0u;
    }
    if (counters->occupied_slots == counters->issued_slots) return 1000000u;
    /* Scale both operands before multiplying.  This bounds the product while
     * keeping the long-session result within one ppm of the exact ratio. */
    divisor = counters->issued_slots / UINT64_C(1000000) + 1u;
    numerator = counters->occupied_slots / divisor;
    denominator = counters->issued_slots / divisor;
    if (denominator == 0u) return 0u;
    return (uint32_t)((numerator * UINT64_C(1000000)) / denominator);
}
