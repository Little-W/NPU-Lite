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

/*
 * Platform state consumed by compiler-generated model C code.
 *
 * workspace_physical_address must identify the same first byte as the
 * workspace pointer passed to the generated model entry.  The complete
 * workspace must be physically contiguous and visible to the NPU master.
 * wait_for_interrupt is required only in interrupt mode.  It returns after
 * an NPU interrupt or a platform error; generated code then reads and
 * acknowledges the task through the normal driver interface.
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

typedef struct {
    npu_driver_t *driver;
    uint64_t workspace_physical_address;
    void *interrupt_context;
    npu_generated_wait_interrupt_fn wait_for_interrupt;
    void *memory_context;
    npu_generated_copy_memory_fn copy_memory;
    npu_generated_fill_memory_fn fill_memory;
    uint32_t task_poll_limit;
    uint32_t fence_max_cycles;
    uint8_t wait_mode;
    uint8_t reserved[7];
} npu_generated_model_platform_t;

#define NPU_GENERATED_DEFAULT_POLL_LIMIT UINT32_C(1000000)
#define NPU_GENERATED_DEFAULT_FENCE_CYCLES UINT32_C(1000000)

#ifdef __cplusplus
}
#endif

#endif /* NPU_GENERATED_MODEL_H */
