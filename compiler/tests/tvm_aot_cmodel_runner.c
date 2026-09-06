#include "cmodel_driver_backend.h"
#include "npu_tvm_runtime.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef TEST_ENTRY_SYMBOL
#error "TEST_ENTRY_SYMBOL must name the generated TVM AOT entry"
#endif

#define TEST_L1_BYTES (1u << 20u)
#define TEST_SYSTEM_MEMORY_BYTES (16u * 1024u * 1024u)
#ifndef TEST_INPUT_ROWS
#define TEST_INPUT_ROWS 2
#endif
#ifndef TEST_INPUT_COLUMNS
#define TEST_INPUT_COLUMNS 3
#endif
#ifndef TEST_OUTPUT_COLUMNS
#define TEST_OUTPUT_COLUMNS 4
#endif
#define TEST_OUTPUT_ELEMENTS (TEST_INPUT_ROWS * TEST_OUTPUT_COLUMNS)

extern int32_t TEST_ENTRY_SYMBOL(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs);

#if defined(TEST_WEIGHT_ENTRY_SYMBOL)
#if !defined(TEST_MODEL_WEIGHT_SYMBOL) || !defined(TEST_MODEL_WEIGHT_BYTES)
#error "weight override tests require the generated weight symbol and size"
#endif
extern int32_t TEST_WEIGHT_ENTRY_SYMBOL(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs,
    const uint8_t *weights,
    uint32_t weight_bytes);
extern const uint8_t TEST_MODEL_WEIGHT_SYMBOL[];
#endif

typedef struct {
    uint8_t *memory;
    size_t memory_bytes;
    uint32_t allocation_count;
    uint32_t free_count;
    uint32_t lock_count;
    uint32_t unlock_count;
} test_runtime_context_t;

static _Alignas(NPU_TVM_RUNTIME_ARENA_ALIGNMENT)
    uint8_t test_l1[TEST_L1_BYTES];
static _Alignas(NPU_TVM_RUNTIME_ARENA_ALIGNMENT)
    uint8_t test_system_memory[TEST_SYSTEM_MEMORY_BYTES];
static npu_example_cmodel_backend_t test_backend;
static int (*test_backend_mmio_write64)(
    void *context,
    uint32_t offset,
    uint64_t value,
    uint8_t strobe);

#if defined(TEST_QMATMUL)
static const int8_t test_input[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    4, -4, 4,
    -4, 4, -4,
};

static const int8_t test_expected[TEST_OUTPUT_ELEMENTS] = {
    10, -4, -1, 2,
    -10, 4, 1, -2,
};
#elif defined(TEST_QADD)
static const int8_t test_input[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    -128, -10, 3, 20,
    127, 50, -50, 0,
};

static const int8_t test_weight[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    127, 5, 10, -20,
    -128, 20, -20, 1,
};

static const int8_t test_expected[TEST_OUTPUT_ELEMENTS] = {
    0, 0, 2, 3,
    6, 6, 0, 0,
};
#elif defined(TEST_QMUL)
static const int8_t test_input[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    -128, -10, 3, 20,
    127, 50, -50, 0,
};

static const int8_t test_weight[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    127, 5, 10, -20,
    -128, 20, -20, 1,
};

static const int8_t test_expected[TEST_OUTPUT_ELEMENTS] = {
    -100, -15, -2, -91,
    -100, 100, 100, -2,
};
#elif defined(TEST_QACT)
static const int8_t test_input[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    -128, -6, 9, 10,
    11, 26, 27, 127,
};

static const int8_t test_expected[TEST_OUTPUT_ELEMENTS] = {
    -128, -128, -59, 0,
    59, 127, 127, 127,
};
#elif defined(TEST_QSOFTMAX)
static const int8_t test_input[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    -7, -7, -7, -7,
    13, 13, 13, 13,
};

static const int8_t test_expected[TEST_OUTPUT_ELEMENTS] = {
    -64, -64, -64, -64,
    -64, -64, -64, -64,
};
#elif defined(TEST_QNORM)
static const int8_t test_input[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    4, 6, 4, 6,
    6, 4, 6, 4,
};

static const int8_t test_expected[TEST_OUTPUT_ELEMENTS] = {
    9, 11, 9, 11,
    11, 9, 11, 9,
};
#elif defined(TEST_DYNAMIC_INPUT)
static int8_t test_input[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS];
static int8_t test_weight[
    TEST_INPUT_COLUMNS * TEST_OUTPUT_COLUMNS];

static void test_fill_inputs_and_weights(void)
{
    int row;
    int column;

    for (row = 0; row < TEST_INPUT_ROWS; row++) {
        for (column = 0; column < TEST_INPUT_COLUMNS; column++) {
            test_input[row * TEST_INPUT_COLUMNS + column] =
                (int8_t)(((row * 5 + column * 3) % 7) - 3);
        }
    }
    for (row = 0; row < TEST_INPUT_COLUMNS; row++) {
        for (column = 0; column < TEST_OUTPUT_COLUMNS; column++) {
            test_weight[row * TEST_OUTPUT_COLUMNS + column] =
                (int8_t)(((row * 11 + column * 7) % 7) - 3);
        }
    }
}
#else
static const int8_t test_input[
    TEST_INPUT_ROWS * TEST_INPUT_COLUMNS] = {
    3, -2, 5,
    -4, 7, 1,
};

static const int8_t test_weight[
    TEST_INPUT_COLUMNS * TEST_OUTPUT_COLUMNS] = {
    2, -1, 3, 0,
    -4, 5, 1, 2,
    6, 2, -3, 4,
};
#endif

static int test_mmio_write64(void *context,
                             uint32_t offset,
                             uint64_t value,
                             uint8_t strobe)
{
    if (strobe != NPU_DRV_FULL_WSTRB) {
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
        alignment != NPU_TVM_RUNTIME_ARENA_ALIGNMENT ||
        minimum_bytes > runtime->memory_bytes) {
        return -1;
    }
    runtime->allocation_count++;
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
        arena->allocation == runtime) {
        runtime->free_count++;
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

static int32_t reference_output(int row, int column)
{
#if defined(TEST_QMATMUL) || defined(TEST_QADD) || defined(TEST_QMUL) || \
    defined(TEST_QACT) || \
    defined(TEST_QSOFTMAX) || \
    defined(TEST_QNORM)
    return test_expected[row * TEST_OUTPUT_COLUMNS + column];
#else
    int32_t sum = 0;
    int reduction;

    for (reduction = 0;
         reduction < TEST_INPUT_COLUMNS;
         reduction++) {
        sum +=
            (int32_t)test_input[
                row * TEST_INPUT_COLUMNS + reduction] *
            (int32_t)test_weight[
                reduction * TEST_OUTPUT_COLUMNS + column];
    }
    return sum;
#endif
}

int main(void)
{
#if defined(TEST_QMATMUL) || defined(TEST_QADD) || defined(TEST_QMUL) || \
    defined(TEST_QACT) || \
    defined(TEST_QSOFTMAX) || \
    defined(TEST_QNORM)
    int8_t output_data[TEST_OUTPUT_ELEMENTS];
#else
    int32_t output_data[TEST_OUTPUT_ELEMENTS];
#endif
    int64_t input_shape[] = {
        TEST_INPUT_ROWS, TEST_INPUT_COLUMNS
    };
    int64_t input_strides[] = {
        TEST_INPUT_COLUMNS, 1
    };
    int64_t output_shape[] = {
        TEST_INPUT_ROWS, TEST_OUTPUT_COLUMNS
    };
    int64_t output_strides[] = {
        TEST_OUTPUT_COLUMNS, 1
    };
    DLTensor input_tensor;
#if defined(TEST_QADD) || defined(TEST_QMUL)
    DLTensor right_tensor;
#endif
    DLTensor output_tensor;
#if defined(TEST_QADD) || defined(TEST_QMUL)
    DLTensor *input_tensors[] = {&input_tensor, &right_tensor};
#else
    DLTensor *input_tensors[] = {&input_tensor};
#endif
    DLTensor *output_tensors[] = {&output_tensor};
    npu_drv_platform_ops_t driver_operations;
    npu_tvm_runtime_platform_t runtime_platform;
    test_runtime_context_t runtime_context;
    npu_driver_t driver;
    int32_t status;
    int row;
    int column;

    (void)memset(test_l1, 0, sizeof(test_l1));
    (void)memset(test_system_memory, 0, sizeof(test_system_memory));
    (void)memset(output_data, 0, sizeof(output_data));
#if defined(TEST_DYNAMIC_INPUT)
    test_fill_inputs_and_weights();
#endif
    if (npu_example_cmodel_backend_init(
            &test_backend,
            test_l1,
            sizeof(test_l1),
            test_system_memory,
            sizeof(test_system_memory)) != 0) {
        (void)fprintf(stderr, "failed to initialize CModel backend\n");
        return 1;
    }

    driver_operations =
        npu_example_cmodel_backend_operations(&test_backend);
    test_backend_mmio_write64 = driver_operations.mmio_write64;
    driver_operations.mmio_write64 = test_mmio_write64;
    if (npu_drv_init(&driver, &driver_operations) != NPU_DRV_OK) {
        (void)fprintf(stderr, "failed to initialize NPU driver\n");
        return 1;
    }

    (void)memset(&runtime_context, 0, sizeof(runtime_context));
    runtime_context.memory = test_system_memory;
    runtime_context.memory_bytes = sizeof(test_system_memory);
    (void)memset(&runtime_platform, 0, sizeof(runtime_platform));
    runtime_platform.driver = &driver;
    runtime_platform.context = &runtime_context;
    runtime_platform.arena_alloc = test_arena_alloc;
    runtime_platform.arena_free = test_arena_free;
    runtime_platform.lock = test_lock;
    runtime_platform.unlock = test_unlock;
    runtime_platform.task_poll_limit = UINT32_C(1000000);
    runtime_platform.fence_max_cycles = UINT32_C(1000000);
    if (npu_tvm_runtime_register_platform(&runtime_platform) !=
        NPU_DRV_OK) {
        (void)fprintf(stderr, "failed to register TVM NPU runtime\n");
        return 1;
    }

    (void)memset(&input_tensor, 0, sizeof(input_tensor));
    input_tensor.data = (void *)(uintptr_t)test_input;
    input_tensor.device.device_type = kDLCPU;
    input_tensor.device.device_id = 0;
    input_tensor.ndim = 2;
    input_tensor.dtype.code = kDLInt;
    input_tensor.dtype.bits = 8u;
    input_tensor.dtype.lanes = 1u;
    input_tensor.shape = input_shape;
    input_tensor.strides = input_strides;

#if defined(TEST_QADD) || defined(TEST_QMUL)
    (void)memset(&right_tensor, 0, sizeof(right_tensor));
    right_tensor.data = (void *)(uintptr_t)test_weight;
    right_tensor.device.device_type = kDLCPU;
    right_tensor.device.device_id = 0;
    right_tensor.ndim = 2;
    right_tensor.dtype.code = kDLInt;
    right_tensor.dtype.bits = 8u;
    right_tensor.dtype.lanes = 1u;
    right_tensor.shape = input_shape;
    right_tensor.strides = input_strides;
#endif

    (void)memset(&output_tensor, 0, sizeof(output_tensor));
    output_tensor.data = output_data;
    output_tensor.device.device_type = kDLCPU;
    output_tensor.device.device_id = 0;
    output_tensor.ndim = 2;
    output_tensor.dtype.code = kDLInt;
#if defined(TEST_QMATMUL) || defined(TEST_QADD) || defined(TEST_QMUL) || \
    defined(TEST_QACT) || \
    defined(TEST_QSOFTMAX) || \
    defined(TEST_QNORM)
    output_tensor.dtype.bits = 8u;
#else
    output_tensor.dtype.bits = 32u;
#endif
    output_tensor.dtype.lanes = 1u;
    output_tensor.shape = output_shape;
    output_tensor.strides = output_strides;

#if defined(TEST_WEIGHT_ENTRY_SYMBOL)
    status = TEST_WEIGHT_ENTRY_SYMBOL(
#if defined(TEST_QADD) || defined(TEST_QMUL)
        input_tensors, 2, output_tensors, 1,
#else
        input_tensors, 1, output_tensors, 1,
#endif
        TEST_MODEL_WEIGHT_SYMBOL, TEST_MODEL_WEIGHT_BYTES - 1u);
    if (status != NPU_DRV_EINVAL) {
        (void)fprintf(stderr, "weight override accepted the wrong size\n");
        return 1;
    }
    status = TEST_WEIGHT_ENTRY_SYMBOL(
#if defined(TEST_QADD) || defined(TEST_QMUL)
        input_tensors, 2, output_tensors, 1,
#else
        input_tensors, 1, output_tensors, 1,
#endif
        TEST_MODEL_WEIGHT_SYMBOL, TEST_MODEL_WEIGHT_BYTES);
#else
    status = TEST_ENTRY_SYMBOL(
#if defined(TEST_QADD) || defined(TEST_QMUL)
        input_tensors, 2, output_tensors, 1);
#else
        input_tensors, 1, output_tensors, 1);
#endif
#endif
    npu_tvm_runtime_unregister_platform();
    if (status != NPU_DRV_OK) {
        uint16_t query_id;

        (void)fprintf(
            stderr,
            "generated TVM entry returned %" PRId32
            "; bursts=%" PRIu32 " responses=%" PRIu32
            " allocations=%" PRIu32 " locks=%" PRIu32 "\n",
            status,
            test_backend.submitted_bursts,
            test_backend.responses,
            runtime_context.allocation_count,
            runtime_context.lock_count);
        for (query_id = 0u; query_id < 16u; query_id++) {
            npu_task_result_t result;
            npu_status_t query_status = npu_model_query(
                &test_backend.model, query_id, 0, &result);

            if (query_status != NPU_STATUS_NOT_FOUND) {
                (void)fprintf(
                    stderr,
                    "command %u query=%u status=%u fault=%" PRIu64
                    " progress=%" PRIu64 "\n",
                    (unsigned int)query_id,
                    (unsigned int)query_status,
                    (unsigned int)result.status,
                    result.fault_addr,
                    result.progress);
            }
        }
        return 1;
    }
    for (row = 0; row < TEST_INPUT_ROWS; row++) {
        for (column = 0;
             column < TEST_OUTPUT_COLUMNS;
             column++) {
            int index = row * TEST_OUTPUT_COLUMNS + column;
            int32_t expected = reference_output(row, column);
            if (output_data[index] != expected) {
                (void)fprintf(
                    stderr,
                    "output[%d,%d]: expected=%" PRId32
                    " actual=%" PRId32 "\n",
                    row,
                    column,
                    expected,
                    (int32_t)output_data[index]);
                return 1;
            }
        }
    }
    if (runtime_context.allocation_count != 1u ||
        runtime_context.free_count != 1u ||
        runtime_context.lock_count != 1u ||
        runtime_context.unlock_count != 1u ||
        test_backend.submitted_bursts == 0u ||
        test_backend.responses == 0u ||
        test_backend.cache_clean_calls == 0u ||
        test_backend.cache_invalidate_calls == 0u) {
        (void)fprintf(
            stderr,
            "runtime or CModel backend counters are incomplete\n");
        return 1;
    }

#if defined(TEST_QMATMUL)
    (void)printf(
        "TVM AOT INT8 quantized MatMul: %d/%d outputs correct; "
        "first=%" PRId32 "\n",
        TEST_OUTPUT_ELEMENTS,
        TEST_OUTPUT_ELEMENTS,
        (int32_t)output_data[0]);
#elif defined(TEST_QADD)
    (void)printf(
        "TVM AOT INT8 fixed-point Add: %d/%d outputs correct; "
        "first=%" PRId32 "\n",
        TEST_OUTPUT_ELEMENTS,
        TEST_OUTPUT_ELEMENTS,
        (int32_t)output_data[0]);
#elif defined(TEST_QMUL)
    (void)printf(
        "TVM AOT INT8 fixed-point Mul: %d/%d outputs correct; "
        "first=%" PRId32 "\n",
        TEST_OUTPUT_ELEMENTS,
        TEST_OUTPUT_ELEMENTS,
        (int32_t)output_data[0]);
#elif defined(TEST_QACT)
    (void)printf(
        "TVM AOT INT8 fixed-point Sigmoid: %d/%d outputs correct; "
        "first=%" PRId32 "\n",
        TEST_OUTPUT_ELEMENTS,
        TEST_OUTPUT_ELEMENTS,
        (int32_t)output_data[0]);
#elif defined(TEST_QSOFTMAX)
    (void)printf(
        "TVM AOT INT8 fixed-point Softmax: %d/%d outputs correct; "
        "first=%" PRId32 "\n",
        TEST_OUTPUT_ELEMENTS,
        TEST_OUTPUT_ELEMENTS,
        (int32_t)output_data[0]);
#elif defined(TEST_QNORM)
    (void)printf(
        "TVM AOT INT8 quantized LayerNorm: %d/%d outputs correct; "
        "first=%" PRId32 "\n",
        TEST_OUTPUT_ELEMENTS,
        TEST_OUTPUT_ELEMENTS,
        (int32_t)output_data[0]);
#else
    (void)printf(
        "TVM AOT INT8 MatMul: %d/%d INT32 outputs correct; "
        "first=%" PRId32 "\n",
        TEST_OUTPUT_ELEMENTS,
        TEST_OUTPUT_ELEMENTS,
        output_data[0]);
#endif
    return 0;
}
