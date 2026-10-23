#ifndef QWEN25_STATIC_FULL_RUNTIME_H
#define QWEN25_STATIC_FULL_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN25_FULL_PACKAGE_MAGIC UINT64_C(0x00314c5546353251)
#define QWEN25_FULL_REUSABLE_PACKAGE_MAGIC UINT64_C(0x00324c5546353251)
#define QWEN25_FULL_REUSABLE_DESCRIPTOR_MAGIC UINT64_C(0x0032585443353251)
#define QWEN25_FULL_PACKAGE_VERSION UINT32_C(1)
#define QWEN25_FULL_REUSABLE_PACKAGE_VERSION UINT32_C(2)
#define QWEN25_FULL_PACKAGE_HEADER_BYTES UINT32_C(256)
#define QWEN25_FULL_POSITION_RECORD_BYTES UINT32_C(64)
#define QWEN25_FULL_HARDWARE_CONTEXT_MAX_TOKENS UINT32_C(262144)
#define QWEN25_FULL_DEFAULT_CONTEXT_TOKENS UINT32_C(32768)
#define QWEN25_FULL_FLAG_POSITION_SPECIALIZED UINT32_C(1)
#define QWEN25_FULL_FLAG_KV_RING UINT32_C(2)
/* Q25FUL2 sets this bit when one command graph is reused for all positions;
 * CONTEXT_PATCH metadata supplies the runtime AREF relocation.  Q25FUL1 does
 * not accept the bit because its position table remains the execution source. */
#define QWEN25_FULL_FLAG_REUSABLE_CONTEXT UINT32_C(4)
#define QWEN25_FULL_FLAG_ONLINE_SOFTMAX_PV UINT32_C(8)
#define QWEN25_FULL_DESCRIPTOR_FLAG_CONTEXT_PATCHED UINT32_C(1)
#define QWEN25_FULL_DESCRIPTOR_FLAG_KV_RING UINT32_C(2)
#define QWEN25_FULL_DESCRIPTOR_FLAG_ONLINE_SOFTMAX_PV UINT32_C(4)
#define QWEN25_FULL_CMD_FIELD_ONLINE_SOFTMAX_PV UINT32_C(49)
#define QWEN25_FULL_CMD_FIELD_CONTEXT_META UINT32_C(53)
#define QWEN25_FULL_INT16_DTYPE_CODE UINT32_C(3)
#define QWEN25_FULL_CONTEXT_META_GUARD_MARKER UINT32_C(1)
#define QWEN25_FULL_CONTEXT_META_PATCH_MARKER UINT32_C(2)
#define QWEN25_FULL_CONTEXT_META_LOOP_BEGIN_MARKER UINT32_C(3)
#define QWEN25_FULL_CONTEXT_META_LOOP_END_MARKER UINT32_C(4)
#define QWEN25_FULL_CONTEXT_PATCH_MAGIC UINT64_C(0x00c025a7)
#define QWEN25_FULL_CONTEXT_LOOP_MAGIC UINT64_C(0x00c025b0)
#define QWEN25_FULL_PREFILL_META_OFFSET UINT32_C(168)
#define QWEN25_FULL_PREFILL_META_MAGIC UINT64_C(0x0031465250353251)
/* Optional descriptor extension: a shared, FENCE-terminated prefill prefix. */
#define QWEN25_FULL_PREFILL_ENTRY_MAGIC UINT64_C(0x003146525055504e)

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

/* Q25FUL2 replaces the position table with this single 256-byte record.
 * PROGRAM_CONTEXT supplies the changing position and valid-token values;
 * the descriptor remains a static description of the reusable command. */
typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t descriptor_bytes;
    uint32_t flags;
    uint32_t absolute_position;
    uint32_t valid_tokens;
    uint32_t retained_first;
    uint32_t kv_write_slot;
    uint32_t capacity_tokens;
    uint32_t chunk_first;
    uint32_t chunk_tokens;
    uint32_t chunk_count;
    uint32_t command_count;
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t command_offset;
    uint64_t command_bytes;
    uint64_t kv_ddr_offset;
    uint64_t kv_l1_offset;
    uint64_t online_state_l1;
    uint64_t scores_l1;
    uint64_t values_l1;
    uint64_t output_l1;
    uint64_t max_cycles;
    uint8_t reserved[120];
} qwen25_full_reusable_descriptor_t;

_Static_assert(sizeof(qwen25_full_reusable_descriptor_t) == 256u,
               "Q25FUL2 descriptor ABI must remain 256 bytes");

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
    uint32_t (*set_program_context)(void *context, uint32_t position,
                                    uint32_t valid_tokens);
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
    /* Maximum absolute position that has a compiled program.  This is the
     * executable limit; the package KV ring may be larger than this value. */
    uint32_t context_limit_tokens;
    uint32_t initialized;
    uint32_t turn_open;
    uint32_t reusable_context;
    uint32_t prefill_token_count;
    uint32_t prefill_next_token;
    uint64_t prefill_token_hash;
    uint32_t prefill_cache_valid;
    uint32_t prefill_command_count;
    qwen25_full_reusable_descriptor_t reusable_descriptor;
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

/* Execute real KV prefill without publishing logits. Legacy packages safely
 * execute the full graph; run_token(..., emit_uart=0) keeps its old meaning. */
uint32_t qwen25_full_prefill_token(qwen25_full_session_t *session,
                                  uint32_t input_token);

/* If the first input exactly matches the immutable prefix embedded in a
 * Q25FUL2 package, seed logical KV state and emit its precomputed next token.
 * Returns 1 on a cache hit, 0 on a normal prefill path, or a runtime error. */
uint32_t qwen25_full_try_cached_prefill(qwen25_full_session_t *session,
                                        const uint32_t *tokens,
                                        uint32_t token_count,
                                        uint32_t *output_token);

/* Select an executable context limit without rebuilding the session.  The
 * limit must not exceed the package position table; KV retention is handled
 * independently by the ring capacity in the package header. */
uint32_t qwen25_full_set_context_limit(qwen25_full_session_t *session,
                                       uint32_t limit_tokens);

uint32_t qwen25_full_context_limit(
    const qwen25_full_session_t *session);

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
