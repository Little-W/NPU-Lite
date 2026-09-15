#include "qwen25_static_full_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define COMMAND_OFFSET 512u
#define INITIAL_KV_OFFSET 1024u
#define PACKAGE_BYTES (INITIAL_KV_OFFSET + 3u * 12288u)
#define COMMAND_COUNT 2u

typedef struct {
    uint32_t output;
    uint32_t contexts;
    uint32_t launches;
    uint64_t command_address;
    uint32_t command_count;
} fake_device_t;

static uint32_t configure(void *raw, uint64_t physical,
                          const qwen25_full_package_header_t *header)
{
    (void)raw;
    return physical == UINT64_C(0x1000000000) &&
                   header->flags == (QWEN25_FULL_FLAG_REUSABLE_CONTEXT |
                                     QWEN25_FULL_FLAG_KV_RING |
                                     QWEN25_FULL_FLAG_ONLINE_SOFTMAX_PV)
               ? 0u : 1u;
}

static uint32_t write_l1(void *raw, uint32_t address, uint32_t value)
{
    (void)raw;
    return address == 0x100u && value < 151936u ? 0u : 1u;
}

static uint32_t set_context(void *raw, uint32_t position, uint32_t valid)
{
    fake_device_t *device = raw;
    if (valid == 0u || valid > 3u || position + 1u < valid) return 1u;
    device->contexts++;
    return 0u;
}

static uint32_t launch(void *raw, uint64_t address, uint32_t count,
                       uint64_t *cycles)
{
    fake_device_t *device = raw;
    if (address != UINT64_C(0x1000000000) + COMMAND_OFFSET ||
        count != COMMAND_COUNT) {
        return 1u;
    }
    device->command_address = address;
    device->command_count = count;
    device->launches++;
    device->output = 1000u + device->launches;
    *cycles = 10u;
    return 0u;
}

static uint32_t read_l1(void *raw, uint32_t address, uint32_t *value)
{
    fake_device_t *device = raw;
    if (address != 0x200u) return 1u;
    *value = device->output;
    return 0u;
}

static uint32_t read_pe(void *raw, qwen25_full_pe_counters_t *value)
{
    (void)raw;
    value->active_cycles = 1u;
    value->issued_slots = 1u;
    value->occupied_slots = 1u;
    return 0u;
}

static void uart_token(void *raw, uint32_t turn, uint32_t index, uint32_t token)
{
    (void)raw;
    (void)turn;
    (void)index;
    (void)token;
}

int main(void)
{
    uint8_t package_bytes[PACKAGE_BYTES];
    qwen25_full_package_header_t *header =
        (qwen25_full_package_header_t *)package_bytes;
    qwen25_full_reusable_descriptor_t *descriptor =
        (qwen25_full_reusable_descriptor_t *)(package_bytes + 256u);
    fake_device_t device = {0u, 0u, 0u, 0u, 0u};
    qwen25_full_platform_t platform = {
        configure, write_l1, set_context, launch, read_l1,
        read_pe, uart_token, &device
    };
    qwen25_full_session_t session;
    uint32_t token;
    uint32_t position;

    memset(package_bytes, 0, sizeof(package_bytes));
    header->magic = QWEN25_FULL_REUSABLE_PACKAGE_MAGIC;
    header->version = QWEN25_FULL_REUSABLE_PACKAGE_VERSION;
    header->header_bytes = 256u;
    header->position_record_bytes = 256u;
    header->position_count = 1u;
    header->kv_capacity_tokens = 3u;
    header->vocabulary_size = 151936u;
    header->layer_count = 24u;
    header->kv_head_count = 2u;
    header->head_dim = 64u;
    header->kv_element_bytes = 2u;
    header->kv_token_stride_bytes = 12288u;
    header->input_token_l1 = 0x100u;
    header->output_token_l1 = 0x200u;
    header->flags = QWEN25_FULL_FLAG_REUSABLE_CONTEXT |
                    QWEN25_FULL_FLAG_KV_RING |
                    QWEN25_FULL_FLAG_ONLINE_SOFTMAX_PV;
    header->total_bytes = sizeof(package_bytes);
    header->position_table_offset = 256u;
    header->commands_offset = COMMAND_OFFSET;
    header->embedding_offset = 528u;
    header->weights_offset = 544u;
    header->constants_offset = 560u;
    header->tokenizer_offset = 576u;
    header->initial_kv_offset = INITIAL_KV_OFFSET;

    descriptor->magic = QWEN25_FULL_REUSABLE_DESCRIPTOR_MAGIC;
    descriptor->version = 2u;
    descriptor->descriptor_bytes = 256u;
    descriptor->flags = QWEN25_FULL_DESCRIPTOR_FLAG_CONTEXT_PATCHED |
                        QWEN25_FULL_DESCRIPTOR_FLAG_KV_RING |
                        QWEN25_FULL_DESCRIPTOR_FLAG_ONLINE_SOFTMAX_PV;
    descriptor->absolute_position = 0u;
    descriptor->valid_tokens = 1u;
    descriptor->retained_first = 0u;
    descriptor->kv_write_slot = 0u;
    descriptor->capacity_tokens = 3u;
    descriptor->chunk_first = 0u;
    descriptor->chunk_tokens = 1u;
    descriptor->chunk_count = 1u;
    descriptor->command_count = COMMAND_COUNT;
    descriptor->command_offset = COMMAND_OFFSET;
    descriptor->command_bytes = COMMAND_COUNT * 16u;
    descriptor->max_cycles = 100u;

    {
        uint64_t patch_low = QWEN25_FULL_CONTEXT_PATCH_MAGIC |
                             (UINT64_C(15) << 32u) |
                             (UINT64_C(512) << 48u);
        uint64_t zero = 0u;
        uint64_t patch_high =
            ((uint64_t)QWEN25_FULL_CMD_FIELD_CONTEXT_META << 58u) |
            ((uint64_t)QWEN25_FULL_CONTEXT_META_PATCH_MARKER << 16u);
        uint64_t online_high =
            (uint64_t)QWEN25_FULL_CMD_FIELD_ONLINE_SOFTMAX_PV << 58u;
        memcpy(package_bytes + COMMAND_OFFSET, &patch_low, sizeof(patch_low));
        memcpy(package_bytes + COMMAND_OFFSET + 8u,
               &patch_high, sizeof(patch_high));
        memcpy(package_bytes + COMMAND_OFFSET + 16u,
               &zero, sizeof(zero));
        memcpy(package_bytes + COMMAND_OFFSET + 24u,
               &online_high, sizeof(online_high));
    }

    if (qwen25_full_session_init(&session, package_bytes,
                                 UINT64_C(0x1000000000), &platform) !=
            QWEN25_FULL_OK ||
        session.reusable_context == 0u ||
        qwen25_full_context_limit(&session) != 3u ||
        qwen25_full_set_context_limit(&session, 32768u) !=
            QWEN25_FULL_EPOSITION ||
        qwen25_full_set_context_limit(&session, 3u) != QWEN25_FULL_OK) {
        return 1;
    }
    if (qwen25_full_begin_turn(&session) != QWEN25_FULL_OK) return 2;
    for (position = 0u; position < 3u; ++position) {
        if (qwen25_full_run_token(&session, position + 1u, 0u, &token) !=
                QWEN25_FULL_OK) return 3;
    }
    if (qwen25_full_end_turn(&session) != QWEN25_FULL_OK ||
        device.launches != 3u || device.contexts != 3u ||
        session.absolute_position != 3u || session.retained_first_position != 0u ||
        session.next_kv_write_slot != 0u) return 4;
    printf("PASS reusable launches=%u context_calls=%u position=%u slot=%u\n",
           device.launches, device.contexts, session.absolute_position,
           session.next_kv_write_slot);
    return 0;
}
