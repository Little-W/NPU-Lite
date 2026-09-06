#include "cmodel_driver_backend.h"
#include "npu_tvm_runtime.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define TEST_L1_BYTES (1u << 20u)
#ifndef TEST_SYSTEM_MEMORY_BYTES
#define TEST_SYSTEM_MEMORY_BYTES (16u * 1024u * 1024u)
#endif

typedef struct {
    uint8_t *memory;
    size_t memory_bytes;
    uint32_t allocation_count;
    uint32_t free_count;
    uint32_t lock_count;
    uint32_t unlock_count;
    uint8_t arena_in_use;
} test_runtime_context_t;

static _Alignas(NPU_TVM_RUNTIME_ARENA_ALIGNMENT)
    uint8_t test_l1[TEST_L1_BYTES];
static _Alignas(NPU_TVM_RUNTIME_ARENA_ALIGNMENT)
    uint8_t test_system_memory[TEST_SYSTEM_MEMORY_BYTES];
static npu_example_cmodel_backend_t test_backend;
static npu_driver_t test_driver;
static test_runtime_context_t test_runtime_context;
static int (*test_backend_mmio_write64)(
    void *context,
    uint32_t offset,
    uint64_t value,
    uint8_t strobe);
static uint8_t test_initialized;

static int test_mmio_write64(void *context,
                             uint32_t offset,
                             uint64_t value,
                             uint8_t strobe)
{
    if (strobe != NPU_DRV_FULL_WSTRB) {
        return -1;
    }
    if (test_backend_mmio_write64 == 0) {
        return -1;
    }
    return test_backend_mmio_write64(
        context, offset, value, strobe);
}

static int test_arena_alloc(void *context,
                            size_t minimum_bytes,
                            size_t alignment,
                            npu_tvm_dma_arena_t *arena)
{
    test_runtime_context_t *runtime =
        (test_runtime_context_t *)context;

    if (runtime == (test_runtime_context_t *)0 ||
        arena == (npu_tvm_dma_arena_t *)0 ||
        runtime->arena_in_use != 0u ||
        alignment != NPU_TVM_RUNTIME_ARENA_ALIGNMENT ||
        minimum_bytes == 0u ||
        minimum_bytes > runtime->memory_bytes) {
        return -1;
    }
    runtime->allocation_count++;
    runtime->arena_in_use = 1u;
    arena->cpu_address = runtime->memory;
    arena->physical_address = 0u;
    arena->bytes = runtime->memory_bytes;
    arena->allocation = runtime;
    return 0;
}

static void test_arena_free(void *context,
                            npu_tvm_dma_arena_t *arena)
{
    test_runtime_context_t *runtime =
        (test_runtime_context_t *)context;

    if (runtime != (test_runtime_context_t *)0 &&
        arena != (npu_tvm_dma_arena_t *)0 &&
        arena->allocation == runtime &&
        runtime->arena_in_use != 0u) {
        runtime->free_count++;
        runtime->arena_in_use = 0u;
    }
}

static int test_lock(void *context)
{
    test_runtime_context_t *runtime =
        (test_runtime_context_t *)context;

    if (runtime == (test_runtime_context_t *)0) {
        return -1;
    }
    runtime->lock_count++;
    return 0;
}

static void test_unlock(void *context)
{
    test_runtime_context_t *runtime =
        (test_runtime_context_t *)context;

    if (runtime != (test_runtime_context_t *)0) {
        runtime->unlock_count++;
    }
}

int tvm_npu_test_platform_init(void)
{
    npu_drv_platform_ops_t driver_operations;
    npu_tvm_runtime_platform_t runtime_platform;

    if (test_initialized != 0u) {
        return -1;
    }
    (void)memset(test_l1, 0, sizeof(test_l1));
    (void)memset(
        test_system_memory, 0, sizeof(test_system_memory));
    (void)memset(
        &test_runtime_context, 0, sizeof(test_runtime_context));
    if (npu_example_cmodel_backend_init(
            &test_backend,
            test_l1,
            sizeof(test_l1),
            test_system_memory,
            sizeof(test_system_memory)) != 0) {
        return -1;
    }

    driver_operations =
        npu_example_cmodel_backend_operations(&test_backend);
    test_backend_mmio_write64 = driver_operations.mmio_write64;
    driver_operations.mmio_write64 = test_mmio_write64;
    if (npu_drv_init(&test_driver, &driver_operations) != NPU_DRV_OK) {
        return -1;
    }

    test_runtime_context.memory = test_system_memory;
    test_runtime_context.memory_bytes = sizeof(test_system_memory);
    (void)memset(&runtime_platform, 0, sizeof(runtime_platform));
    runtime_platform.driver = &test_driver;
    runtime_platform.context = &test_runtime_context;
    runtime_platform.arena_alloc = test_arena_alloc;
    runtime_platform.arena_free = test_arena_free;
    runtime_platform.lock = test_lock;
    runtime_platform.unlock = test_unlock;
    runtime_platform.task_poll_limit = UINT32_C(1000000);
    runtime_platform.fence_max_cycles = UINT32_C(1000000);
    if (npu_tvm_runtime_register_platform(&runtime_platform) !=
        NPU_DRV_OK) {
        return -1;
    }
    test_initialized = 1u;
    return 0;
}

void tvm_npu_test_platform_shutdown(void)
{
    if (test_initialized != 0u) {
        npu_tvm_runtime_unregister_platform();
    }
    test_initialized = 0u;
}

uint64_t tvm_npu_test_submitted_bursts(void)
{
    return test_backend.submitted_bursts;
}

uint64_t tvm_npu_test_submitted_beats(void)
{
    return test_backend.submitted_beats;
}

uint64_t tvm_npu_test_responses(void)
{
    return test_backend.responses;
}

uint64_t tvm_npu_test_cache_clean_calls(void)
{
    return test_backend.cache_clean_calls;
}

uint64_t tvm_npu_test_cache_invalidate_calls(void)
{
    return test_backend.cache_invalidate_calls;
}

uint64_t tvm_npu_test_allocation_count(void)
{
    return test_runtime_context.allocation_count;
}

uint64_t tvm_npu_test_free_count(void)
{
    return test_runtime_context.free_count;
}

uint64_t tvm_npu_test_lock_count(void)
{
    return test_runtime_context.lock_count;
}

uint64_t tvm_npu_test_unlock_count(void)
{
    return test_runtime_context.unlock_count;
}

uint64_t tvm_npu_test_cycles(void)
{
    return test_backend.model.cycle;
}

uint64_t tvm_npu_test_core_active_cycles(void)
{
    return test_backend.model.perf.core_active_cycles;
}

uint64_t tvm_npu_test_dma_active_cycles(void)
{
    return test_backend.model.perf.dma_active_cycles;
}

uint64_t tvm_npu_test_dma_compute_overlap_cycles(void)
{
    return test_backend.model.perf.dma_compute_overlap_cycles;
}

uint64_t tvm_npu_test_matrix_mac_active_cycles(void)
{
    return test_backend.model.perf.matrix_mac_active_cycles;
}

uint64_t tvm_npu_test_matrix_accum_active_cycles(void)
{
    return test_backend.model.perf.matrix_accum_active_cycles;
}

uint64_t tvm_npu_test_matrix_overlap_cycles(void)
{
    return test_backend.model.perf.matrix_overlap_cycles;
}

uint64_t tvm_npu_test_matrix_complex_overlap_cycles(void)
{
    return test_backend.model.perf.matrix_complex_overlap_cycles;
}

uint64_t tvm_npu_test_matrix_hazard_stall_cycles(void)
{
    return test_backend.model.perf.matrix_hazard_stall_cycles;
}

uint64_t tvm_npu_test_matrix_operand_stall_cycles(void)
{
    return test_backend.model.perf.matrix_operand_stall_cycles;
}
