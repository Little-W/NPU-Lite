#include "qwen25_static_full_runtime.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint32_t output_tokens[5];
    uint32_t output_index;
    uint32_t uart_tokens[5];
    uint32_t uart_turns[5];
    uint32_t uart_indices[5];
    uint32_t uart_count;
    uint32_t input;
    uint32_t context_position;
    uint32_t context_valid_tokens;
    uint64_t active;
    uint64_t issued;
    uint64_t occupied;
} fake_device_t;

typedef struct {
    qwen25_full_package_header_t header;
    uint8_t padding[QWEN25_FULL_PACKAGE_HEADER_BYTES -
                    sizeof(qwen25_full_package_header_t)];
    qwen25_full_position_record_t positions[5];
    uint8_t commands[5][16];
    uint8_t initial_kv[3 * 12288];
} fake_package_t;

static uint32_t write_l1(void *raw, uint32_t address, uint32_t value)
{
    fake_device_t *device = raw;
    if (address != 0x100u) return 1u;
    device->input = value;
    return 0u;
}

static uint32_t configure_session(
    void *raw, uint64_t package_physical,
    const qwen25_full_package_header_t *package)
{
    (void)raw;
    return package_physical == UINT64_C(0x1000000000) &&
                   package->embedding_offset != 0u && package->initial_kv_offset != 0u
               ? 0u : 1u;
}

static uint32_t launch(void *raw, uint64_t address, uint32_t count,
                       uint64_t *cycles)
{
    fake_device_t *device = raw;
    (void)address;
    if (count != 1u) return 1u;
    *cycles = 100u + device->output_index;
    device->active += 8u;
    device->issued += 80u;
    device->occupied += 60u;
    return 0u;
}

static uint32_t set_program_context(void *raw, uint32_t position,
                                    uint32_t valid_tokens)
{
    fake_device_t *device = raw;
    if (valid_tokens == 0u || valid_tokens > 262144u ||
        position < valid_tokens - 1u) return 1u;
    device->context_position = position;
    device->context_valid_tokens = valid_tokens;
    return 0u;
}

static uint32_t read_l1(void *raw, uint32_t address, uint32_t *value)
{
    fake_device_t *device = raw;
    if (address != 0x200u || device->output_index >= 5u) return 1u;
    *value = device->output_tokens[device->output_index++];
    return 0u;
}

static uint32_t read_pe(void *raw, qwen25_full_pe_counters_t *value)
{
    fake_device_t *device = raw;
    value->active_cycles = device->active;
    value->issued_slots = device->issued;
    value->occupied_slots = device->occupied;
    return 0u;
}

static void uart_token(void *raw, uint32_t turn, uint32_t index, uint32_t token)
{
    fake_device_t *device = raw;
    uint32_t slot = device->uart_count++;
    device->uart_tokens[slot] = token;
    device->uart_turns[slot] = turn;
    device->uart_indices[slot] = index;
}

int main(void)
{
    fake_package_t package;
    fake_device_t device = {
        .output_tokens = {108386u, 6313u, 104198u, 14880u, 102422u}
    };
    qwen25_full_platform_t platform = {
        configure_session, write_l1, set_program_context, launch, read_l1,
        read_pe, uart_token, &device
    };
    qwen25_full_session_t session;
    uint32_t turn_lengths[3] = {2u, 1u, 2u};
    uint32_t input_tokens[5] = {1u, 2u, 3u, 4u, 5u};
    uint32_t cursor = 0u;
    uint32_t turn;

    memset(&package, 0, sizeof(package));
    package.header.magic = QWEN25_FULL_PACKAGE_MAGIC;
    package.header.version = QWEN25_FULL_PACKAGE_VERSION;
    package.header.header_bytes = QWEN25_FULL_PACKAGE_HEADER_BYTES;
    package.header.position_record_bytes = QWEN25_FULL_POSITION_RECORD_BYTES;
    package.header.position_count = 5u;
    package.header.first_position = 0u;
    package.header.kv_capacity_tokens = 3u;
    package.header.vocabulary_size = 151936u;
    package.header.layer_count = 24u;
    package.header.kv_head_count = 2u;
    package.header.head_dim = 64u;
    package.header.kv_element_bytes = 2u;
    package.header.kv_token_stride_bytes = 12288u;
    package.header.input_token_l1 = 0x100u;
    package.header.output_token_l1 = 0x200u;
    package.header.flags = 15u;
    package.header.total_bytes = sizeof(package);
    package.header.position_table_offset = QWEN25_FULL_PACKAGE_HEADER_BYTES;
    package.header.commands_offset = QWEN25_FULL_PACKAGE_HEADER_BYTES +
                                     sizeof(package.positions);
    package.header.embedding_offset = package.header.commands_offset;
    package.header.initial_kv_offset = package.header.commands_offset +
                                       sizeof(package.commands);
    for (cursor = 0u; cursor < 5u; ++cursor) {
        package.positions[cursor].position = cursor;
        package.positions[cursor].valid_tokens = cursor + 1u < 3u ? cursor + 1u : 3u;
        package.positions[cursor].command_offset =
            package.header.commands_offset + (uint64_t)cursor * 16u;
        package.positions[cursor].command_count = 1u;
        package.positions[cursor].kv_write_slot = cursor % 3u;
        package.positions[cursor].max_cycles = 200u;
    }
    if (qwen25_full_session_init(&session, &package, UINT64_C(0x1000000000),
                                 &platform) != QWEN25_FULL_EPACKAGE) return 9;
    package.header.flags = 3u;
    package.header.kv_capacity_tokens =
        QWEN25_FULL_HARDWARE_CONTEXT_MAX_TOKENS + 1u;
    if (qwen25_full_session_init(&session, &package, UINT64_C(0x1000000000),
                                 &platform) != QWEN25_FULL_EPACKAGE) return 10;
    package.header.kv_capacity_tokens = 3u;
    if (qwen25_full_session_init(&session, &package, UINT64_C(0x1000000000),
                                 &platform) != QWEN25_FULL_OK) return 11;
    if (qwen25_full_context_limit(&session) != 5u ||
        qwen25_full_set_context_limit(&session, 6u) !=
            QWEN25_FULL_EPOSITION ||
        qwen25_full_set_context_limit(&session, 5u) != QWEN25_FULL_OK) return 12;
    cursor = 0u;
    for (turn = 0u; turn < 3u; ++turn) {
        uint32_t local;
        if (qwen25_full_begin_turn(&session) != QWEN25_FULL_OK) return 20;
        for (local = 0u; local < turn_lengths[turn]; ++local) {
            uint32_t output;
            uint32_t emit = local + 1u == turn_lengths[turn] ? 1u : 0u;
            if (qwen25_full_run_token(&session, input_tokens[cursor], emit, &output) !=
                    QWEN25_FULL_OK || output != device.output_tokens[cursor]) return 30;
            cursor++;
        }
        if (qwen25_full_end_turn(&session) != QWEN25_FULL_OK) return 40;
        printf("TURN turn=%" PRIu32 " cycles=%" PRIu64
               " pe_slots=%" PRIu64 "/%" PRIu64 " util_ppm=%" PRIu32 "\n",
               session.turn_index, session.turn_cycles,
               session.turn_pe.occupied_slots, session.turn_pe.issued_slots,
               qwen25_full_pe_slot_utilization_ppm(&session.turn_pe));
    }
    if (session.absolute_position != 5u || session.retained_first_position != 2u ||
        session.retained_token_count != 3u || session.next_kv_write_slot != 2u ||
        device.context_position != 4u || device.context_valid_tokens != 3u ||
        device.uart_count != 3u || device.uart_turns[0] != 1u ||
        device.uart_turns[1] != 2u || device.uart_turns[2] != 3u ||
        device.uart_indices[2] != 0u || session.total_pe.occupied_slots != 300u ||
        session.total_pe.issued_slots != 400u) return 50;
    printf("PASS position=%" PRIu32 " retained_first=%" PRIu32
           " retained=%" PRIu32 " next_slot=%" PRIu32
           " uart_tokens=%" PRIu32 " pe_util_ppm=%" PRIu32 "\n",
           session.absolute_position, session.retained_first_position,
           session.retained_token_count, session.next_kv_write_slot,
           device.uart_count, qwen25_full_pe_slot_utilization_ppm(&session.total_pe));
    return 0;
}
