#ifndef NPU_GENERATED_MODEL_H
#define NPU_GENERATED_MODEL_H

#include "npu_driver.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NPU_GENERATED_WAIT_POLL = 0,
    NPU_GENERATED_WAIT_INTERRUPT = 1
} npu_generated_wait_mode_t;

typedef enum {
    NPU_GENERATED_PROGRAM_HOST_SUBMIT = 0,
    NPU_GENERATED_PROGRAM_SEQUENCER = 1
} npu_generated_program_mode_t;

/*
 * Platform state consumed by compiler-generated model C code.
 *
 * workspace_physical_address must identify the same first byte as the
 * workspace pointer passed to the generated model entry.  The complete
 * workspace must be physically contiguous and visible to the NPU master.
 * A model generated for resident weights takes the weight-region base from
 * weight_region_physical_address.  The deployment loader places the raw
 * constant image at that base plus the generated weight-region offset; the
 * region remains device-visible for the lifetime of the session.
 * wait_for_interrupt is required only in interrupt mode.  It returns after
 * an NPU interrupt or a platform error; command_id is either a task ID or
 * NPU_DRV_PROGRAM_COMPLETION_ID for one complete static program.
 */
typedef int (*npu_generated_wait_interrupt_fn)(
    void *context,
    uint16_t command_id);

/*
 * Memory operations used by compiler-generated model code.  Bare-metal
 * platforms should implement these with a bus-mastering DMA.  A functional
 * model may use the host memory implementation because the callback itself
 * represents completion of the modeled DMA operation.
 */
typedef int (*npu_generated_copy_memory_fn)(
    void *context,
    void *destination,
    const void *source,
    size_t bytes);

typedef int (*npu_generated_fill_memory_fn)(
    void *context,
    void *destination,
    uint8_t value,
    size_t bytes);

/*
 * Translate a CPU pointer into one contiguous physical range visible to the
 * NPU M_AXI master.  Return zero only when every byte in ``address[0:bytes]``
 * is reachable through that physical range.  Generated entries use this
 * optional callback to issue a short-lived NPU DMA COPY for dynamic model
 * inputs and outputs.  A NULL callback, a nonzero return value, or an invalid
 * range leaves the generated entry on its explicit copy_memory fallback.
 */
typedef int (*npu_generated_resolve_physical_address_fn)(
    void *context,
    const void *address,
    size_t bytes,
    uint64_t *physical_address);

typedef struct {
    npu_driver_t *driver;
    uint64_t workspace_physical_address;
    void *interrupt_context;
    npu_generated_wait_interrupt_fn wait_for_interrupt;
    void *memory_context;
    npu_generated_copy_memory_fn copy_memory;
    npu_generated_fill_memory_fn fill_memory;
    npu_generated_resolve_physical_address_fn resolve_physical_address;
    uint32_t task_poll_limit;
    uint32_t fence_max_cycles;
    uint64_t weight_region_physical_address;
    size_t weight_region_bytes;
    uint8_t wait_mode;
    uint8_t program_mode;
    uint8_t reserved[6];
} npu_generated_model_platform_t;

/*
 * Persistent state for a compiler-generated NPU program.  Applications must
 * zero-initialize this record before the first generated ``*_init`` call.
 * The generated program owns the NPU from init through deinit; its constant
 * image, command image, and device-side state remain resident in the arena
 * while successive ``*_run_token`` calls update only dynamic bindings.
 */
typedef struct {
    const npu_generated_model_platform_t *platform;
    uint8_t *arena_cpu;
    uint64_t arena_physical;
    size_t arena_bytes;
    uint8_t initialized;
    uint8_t core_started;
    uint8_t irq_enabled;
    uint8_t addresses_configured;
    uint8_t wait_mode;
    uint8_t program_mode;
    uint8_t reserved[2];
} npu_generated_model_session_t;

#define NPU_GENERATED_DEFAULT_POLL_LIMIT UINT32_C(1000000)
#define NPU_GENERATED_DEFAULT_FENCE_CYCLES UINT32_C(1000000)

/*
 * The generated direct entry avoids setting up a transient GADDR map for
 * scalar-sized transfers.  Deployments may override this at C compile time;
 * setting it to one is useful for functional coverage of the device-copy
 * path.
 */
#ifndef NPU_GENERATED_DEVICE_DMA_MIN_BYTES
#define NPU_GENERATED_DEVICE_DMA_MIN_BYTES UINT32_C(256)
#endif

#define NPU_GENERATED_DEVICE_DMA_MAX_BYTES UINT32_C(0x000fffff)

#ifdef __cplusplus
}
#endif

#endif /* NPU_GENERATED_MODEL_H */
