#include "cmodel_driver_backend.h"
#include "npu_generated_model.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define TEST_L1_BYTES (1u << 20u)
#ifndef TEST_SYSTEM_MEMORY_BYTES
#define TEST_SYSTEM_MEMORY_BYTES (16u * 1024u * 1024u)
#endif
#define TEST_NPU_VISIBLE_INPUT_OFFSET (8u * 1024u * 1024u)
#define TEST_NPU_VISIBLE_OUTPUT_OFFSET (9u * 1024u * 1024u)

static _Alignas(256) uint8_t test_l1[TEST_L1_BYTES];
static _Alignas(256) uint8_t test_system_memory[TEST_SYSTEM_MEMORY_BYTES];
static npu_example_cmodel_backend_t test_backend;
static npu_driver_t test_driver;
static uint8_t test_initialized;
static uint64_t test_copy_operations;
static uint64_t test_copy_bytes;
static uint64_t test_fill_operations;
static uint64_t test_fill_bytes;

static int test_copy_memory(void *context,
                            void *destination,
                            const void *source,
                            size_t bytes)
{
    (void)context;
    if (destination == (void *)0 || source == (const void *)0) {
        return -1;
    }
    (void)memmove(destination, source, bytes);
    test_copy_operations++;
    test_copy_bytes += bytes;
    return 0;
}

static int test_fill_memory(void *context,
                            void *destination,
                            uint8_t value,
                            size_t bytes)
{
    (void)context;
    if (destination == (void *)0) {
        return -1;
    }
    (void)memset(destination, (int)value, bytes);
    test_fill_operations++;
    test_fill_bytes += bytes;
    return 0;
}

static int test_resolve_physical_address(void *context,
                                         const void *address,
                                         size_t bytes,
                                         uint64_t *physical_address)
{
    uintptr_t start = (uintptr_t)(const void *)test_system_memory;
    uintptr_t pointer = (uintptr_t)address;
    size_t offset;

    (void)context;
    if (address == (const void *)0 || physical_address == (uint64_t *)0 ||
        pointer < start) {
        return -1;
    }
    offset = (size_t)(pointer - start);
    if (offset > sizeof(test_system_memory) ||
        bytes > sizeof(test_system_memory) - offset) {
        return -1;
    }
    *physical_address = (uint64_t)offset;
    return 0;
}

static int test_wait_interrupt(void *context, uint16_t command_id)
{
    npu_driver_t *driver = (npu_driver_t *)context;

    (void)command_id;
    if (driver == (npu_driver_t *)0 || driver->ops.relax == 0) {
        return -1;
    }
    driver->ops.relax(driver->ops.context);
    return 0;
}

int tvm_npu_test_platform_init(void)
{
    npu_drv_platform_ops_t operations;

    if (test_initialized != 0u) {
        return -1;
    }
    (void)memset(test_l1, 0, sizeof(test_l1));
    (void)memset(test_system_memory, 0, sizeof(test_system_memory));
    test_copy_operations = 0u;
    test_copy_bytes = 0u;
    test_fill_operations = 0u;
    test_fill_bytes = 0u;
    if (npu_example_cmodel_backend_init(
            &test_backend,
            test_l1,
            sizeof(test_l1),
            test_system_memory,
            sizeof(test_system_memory)) != 0) {
        return -1;
    }
    operations = npu_example_cmodel_backend_operations(&test_backend);
    if (npu_drv_init(&test_driver, &operations) != NPU_DRV_OK) {
        return -1;
    }
    test_initialized = 1u;
    return 0;
}

void tvm_npu_test_platform_shutdown(void)
{
    test_initialized = 0u;
}

int tvm_npu_test_generated_platform(
    npu_generated_model_platform_t *platform,
    void **workspace,
    size_t *workspace_bytes)
{
    if (test_initialized == 0u ||
        platform == (npu_generated_model_platform_t *)0 ||
        workspace == (void **)0 || workspace_bytes == (size_t *)0) {
        return -1;
    }
    (void)memset(platform, 0, sizeof(*platform));
    platform->driver = &test_driver;
    platform->workspace_physical_address = UINT64_C(0);
    platform->interrupt_context = &test_driver;
    platform->wait_for_interrupt = test_wait_interrupt;
    platform->memory_context = (void *)0;
    platform->copy_memory = test_copy_memory;
    platform->fill_memory = test_fill_memory;
    platform->resolve_physical_address = test_resolve_physical_address;
    platform->task_poll_limit = UINT32_C(1000000);
    platform->fence_max_cycles = UINT32_C(1000000);
    platform->wait_mode = NPU_GENERATED_WAIT_POLL;
    platform->program_mode = NPU_GENERATED_PROGRAM_HOST_SUBMIT;
    *workspace = test_system_memory;
    *workspace_bytes = sizeof(test_system_memory);
    return 0;
}

int tvm_npu_test_visible_buffers(void **input,
                                 size_t input_bytes,
                                 void **output,
                                 size_t output_bytes)
{
    if (input == (void **)0 || output == (void **)0 ||
        input_bytes == 0u || output_bytes == 0u ||
        TEST_NPU_VISIBLE_INPUT_OFFSET > sizeof(test_system_memory) ||
        input_bytes >
            sizeof(test_system_memory) - TEST_NPU_VISIBLE_INPUT_OFFSET ||
        TEST_NPU_VISIBLE_OUTPUT_OFFSET > sizeof(test_system_memory) ||
        output_bytes >
            sizeof(test_system_memory) - TEST_NPU_VISIBLE_OUTPUT_OFFSET) {
        return -1;
    }
    *input = test_system_memory + TEST_NPU_VISIBLE_INPUT_OFFSET;
    *output = test_system_memory + TEST_NPU_VISIBLE_OUTPUT_OFFSET;
    return 0;
}

uint64_t tvm_npu_test_submitted_bursts(void)
{
    return test_backend.submitted_bursts;
}

uint64_t tvm_npu_test_copy_operations(void)
{
    return test_copy_operations;
}

uint64_t tvm_npu_test_copy_bytes(void)
{
    return test_copy_bytes;
}

uint64_t tvm_npu_test_fill_operations(void)
{
    return test_fill_operations;
}

uint64_t tvm_npu_test_fill_bytes(void)
{
    return test_fill_bytes;
}

int tvm_npu_test_configure_resident_weights(
    npu_generated_model_platform_t *platform,
    const uint8_t *image,
    size_t image_bytes,
    size_t region_offset,
    size_t region_bytes)
{
    const size_t physical_base = 12u * 1024u * 1024u;

    if (platform == (npu_generated_model_platform_t *)0 ||
        image == (const uint8_t *)0 || image_bytes == 0u ||
        region_bytes == 0u || region_offset > region_bytes ||
        image_bytes > region_bytes - region_offset ||
        physical_base > sizeof(test_system_memory) ||
        region_bytes > sizeof(test_system_memory) - physical_base) {
        return -1;
    }
    (void)memset(test_system_memory + physical_base, 0, region_bytes);
    (void)memcpy(
        test_system_memory + physical_base + region_offset,
        image,
        image_bytes);
    platform->weight_region_physical_address = (uint64_t)physical_base;
    platform->weight_region_bytes = region_bytes;
    return 0;
}
