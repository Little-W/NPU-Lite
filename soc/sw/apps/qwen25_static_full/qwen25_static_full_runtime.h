#ifndef QWEN25_STATIC_FULL_RUNTIME_H
#define QWEN25_STATIC_FULL_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN25_FULL_PACKAGE_MAGIC UINT64_C(0x00314c5546353251)
#define QWEN25_FULL_PACKAGE_VERSION UINT32_C(1)
#define QWEN25_FULL_PACKAGE_HEADER_BYTES UINT32_C(256)
#define QWEN25_FULL_POSITION_RECORD_BYTES UINT32_C(64)
#define QWEN25_FULL_FLAG_POSITION_SPECIALIZED UINT32_C(1)
#define QWEN25_FULL_FLAG_KV_RING UINT32_C(2)
#define QWEN25_FULL_FLAG_MQR4_V2_TILE_LOCAL UINT32_C(4)
#define QWEN25_FULL_FLAG_DYNAMIC_A8_EXTERNAL UINT32_C(8)
#define QWEN25_FULL_REQUIRED_FLAGS \
    (QWEN25_FULL_FLAG_POSITION_SPECIALIZED | QWEN25_FULL_FLAG_KV_RING | \
     QWEN25_FULL_FLAG_MQR4_V2_TILE_LOCAL | QWEN25_FULL_FLAG_DYNAMIC_A8_EXTERNAL)

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t position_record_bytes;
    uint32_t position_count;
    uint32_t first_position;
    uint32_t kv_capacity_tokens;
    uint32_t vocabulary_size;
    uint32_t layer_count;
    uint32_t kv_head_count;
    uint32_t head_dim;
    uint32_t kv_element_bytes;
    uint32_t kv_token_stride_bytes;
    uint32_t input_token_l1;
    uint32_t output_token_l1;
    uint32_t flags;
    uint32_t reserved0;
    uint64_t total_bytes;
    uint64_t position_table_offset;
    uint64_t commands_offset;
    uint64_t embedding_offset;
    uint64_t weights_offset;
    uint64_t constants_offset;
    uint64_t tokenizer_offset;
    uint64_t initial_kv_offset;
    uint8_t package_digest[32];
} qwen25_full_package_header_t;

typedef struct {
    uint32_t position;
    uint32_t valid_tokens;
    uint64_t command_offset;
    uint32_t command_count;
    uint32_t kv_write_slot;
    uint64_t max_cycles;
    uint8_t command_sha256[32];
} qwen25_full_position_record_t;

typedef struct {
    uint64_t active_cycles;
    uint64_t issued_slots;
    uint64_t occupied_slots;
} qwen25_full_pe_counters_t;

typedef struct {
    uint32_t (*configure_session)(
        void *context, uint64_t package_physical,
        const qwen25_full_package_header_t *package);
    uint32_t (*write_l1_u32)(void *context, uint32_t address, uint32_t value);
    uint32_t (*launch_and_wait)(void *context, uint64_t command_address,
                                uint32_t command_count, uint64_t *cycles);
    uint32_t (*read_l1_u32)(void *context, uint32_t address, uint32_t *value);
    uint32_t (*read_pe_counters)(void *context, qwen25_full_pe_counters_t *value);
    void (*uart_token)(void *context, uint32_t turn, uint32_t token_index,
                       uint32_t token);
    void *context;
} qwen25_full_platform_t;

typedef struct {
    qwen25_full_package_header_t package;
    const uint8_t *package_bytes;
    qwen25_full_platform_t platform;
    uint64_t package_physical;
    uint64_t total_cycles;
    uint64_t turn_cycles;
    qwen25_full_pe_counters_t total_pe;
    qwen25_full_pe_counters_t turn_pe;
    uint32_t absolute_position;
    uint32_t retained_first_position;
    uint32_t retained_token_count;
    uint32_t next_kv_write_slot;
    uint32_t turn_index;
    uint32_t turn_token_index;
    uint32_t initialized;
    uint32_t turn_open;
} qwen25_full_session_t;

enum {
    QWEN25_FULL_OK = 0,
    QWEN25_FULL_EINVAL = 1,
    QWEN25_FULL_EPACKAGE = 2,
    QWEN25_FULL_EPOSITION = 3,
    QWEN25_FULL_EDEVICE = 4,
    QWEN25_FULL_ETOKEN = 5,
    QWEN25_FULL_ECYCLES = 6
};

uint32_t qwen25_full_session_init(qwen25_full_session_t *session,
                                  const void *package_cpu,
                                  uint64_t package_physical,
                                  const qwen25_full_platform_t *platform);

uint32_t qwen25_full_begin_turn(qwen25_full_session_t *session);

uint32_t qwen25_full_run_token(qwen25_full_session_t *session,
                               uint32_t input_token,
                               uint32_t emit_uart,
                               uint32_t *output_token);

uint32_t qwen25_full_end_turn(qwen25_full_session_t *session);

uint32_t qwen25_full_pe_slot_utilization_ppm(
    const qwen25_full_pe_counters_t *counters);

#ifdef __cplusplus
}
#endif

#endif
