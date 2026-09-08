#ifndef NPU_TVM_RUNTIME_H
#define NPU_TVM_RUNTIME_H

#include "npu_driver.h"

#include <stddef.h>
#include <stdint.h>

/*
 * TVM supplies DLPack as part of its public C runtime headers.  Keep a small
 * ABI-compatible fallback so the bare-metal driver can also be built and
 * tested without installing the complete TVM source tree.
 */
#if defined(__has_include)
#if __has_include(<dlpack/dlpack.h>)
#include <dlpack/dlpack.h>
#define NPU_TVM_RUNTIME_HAS_EXTERNAL_DLPACK 1
#endif
#endif

#ifndef NPU_TVM_RUNTIME_HAS_EXTERNAL_DLPACK
typedef enum {
    kDLCPU = 1
} DLDeviceType;

typedef struct {
    DLDeviceType device_type;
    int32_t device_id;
} DLDevice;

typedef enum {
    kDLInt = 0u
} DLDataTypeCode;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} DLTensor;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef NPU_TVM_RUNTIME_ABI_TYPES
#define NPU_TVM_RUNTIME_ABI_TYPES

#define NPU_TVM_RUNTIME_ABI_VERSION 2u
#define NPU_TVM_RUNTIME_MAX_RANK 5u
#define NPU_TVM_RUNTIME_REGION_COUNT 6u
#define NPU_TVM_RUNTIME_INPUT_REGION 1u
#define NPU_TVM_RUNTIME_WEIGHT_REGION 2u
#define NPU_TVM_RUNTIME_WORK_REGION 3u
#define NPU_TVM_RUNTIME_OUTPUT_REGION 4u
#define NPU_TVM_RUNTIME_KV_REGION 5u

typedef struct {
    const char *name;
    uint8_t base_select;
    uint8_t dtype;
    uint8_t rank;
    uint8_t reserved;
    uint32_t region_offset;
    uint32_t bytes;
    uint32_t shape[NPU_TVM_RUNTIME_MAX_RANK];
} npu_tvm_runtime_binding_t;

/*
 * Host-side conversion records for a packed MATRIX_DIRECT_GEMM.  TVM tensors
 * remain ordinary row-major matrices.  General shapes are converted before
 * NPU execution; compact_a lets an M=1 INT4 task consume that row directly.
 * The runtime converts the packed C result after the corresponding task.
 * output_dtype is zero for legacy INT32 records; new records use an explicit
 * INT8, INT16, or INT32 npu_drv_dtype_t code. b_int4 selects an INT4 B panel
 * while dtype continues to describe an INT8 A panel.
 */
typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint8_t dtype;
    uint8_t source_base_select;
    uint8_t destination_base_select;
    uint8_t packed_a_base_select;
    uint8_t packed_c_base_select;
    uint8_t output_dtype;
    uint8_t compact_a;
    uint8_t b_int4;
    uint32_t source_region_offset;
    uint32_t source_bytes;
    uint32_t destination_region_offset;
    uint32_t destination_bytes;
    uint32_t packed_a_region_offset;
    uint32_t packed_a_bytes;
    uint32_t packed_c_region_offset;
    uint32_t packed_c_bytes;
} npu_tvm_runtime_direct_panel_t;

typedef struct {
    uint32_t command_offset;
    uint32_t command_count;
    uint32_t command_id_offset;
    uint8_t host_sync_before;
    uint8_t host_sync_after;
    uint8_t contains_event_rearm;
    uint8_t reserved;
} npu_tvm_runtime_batch_t;

typedef struct {
    uint32_t abi_version;
    const char *model_name;
    const uint8_t *command_bytes;
    uint32_t command_count;
    const uint16_t *command_ids;
    uint32_t command_id_count;
    const uint8_t *weights;
    uint32_t weight_bytes;
    uint8_t weight_base_select;
    uint8_t reserved0[3];
    uint32_t weight_region_offset;
    uint32_t region_bytes[NPU_TVM_RUNTIME_REGION_COUNT];
    const npu_tvm_runtime_binding_t *inputs;
    uint32_t input_count;
    const npu_tvm_runtime_binding_t *outputs;
    uint32_t output_count;
    const npu_tvm_runtime_direct_panel_t *direct_panels;
    uint32_t direct_panel_count;
    const npu_tvm_runtime_batch_t *batches;
    uint32_t batch_count;
    uint32_t l1_base;
    uint32_t l1_bytes;
    uint32_t l1_banks;
    uint32_t ddr_region_capacity_bytes;
    uint16_t task_entries;
    uint8_t mt;
    uint8_t kt;
    uint8_t nt;
    uint8_t base_mul_rows;
    uint8_t base_mul_cols;
    uint8_t reserved1;
} npu_tvm_runtime_model_t;

#endif /* NPU_TVM_RUNTIME_ABI_TYPES */

#define NPU_TVM_RUNTIME_ARENA_ALIGNMENT 256u
#define NPU_TVM_RUNTIME_DEFAULT_POLL_LIMIT UINT32_C(1000000)
#define NPU_TVM_RUNTIME_DEFAULT_FENCE_CYCLES UINT32_C(1000000)

typedef struct {
    void *cpu_address;
    uint64_t physical_address;
    size_t bytes;
    void *allocation;
} npu_tvm_dma_arena_t;

/*
 * arena_alloc returns one physically contiguous CPU-accessible allocation.
 * cpu_address and physical_address identify the same first byte.  The
 * allocation must satisfy the requested size and alignment.  allocation is
 * an opaque value passed back to arena_free.
 */
typedef int (*npu_tvm_arena_alloc_fn)(
    void *context,
    size_t minimum_bytes,
    size_t alignment,
    npu_tvm_dma_arena_t *arena);

typedef void (*npu_tvm_arena_free_fn)(
    void *context,
    npu_tvm_dma_arena_t *arena);

typedef int (*npu_tvm_runtime_lock_fn)(void *context);
typedef void (*npu_tvm_runtime_unlock_fn)(void *context);

typedef struct {
    npu_driver_t *driver;
    void *context;
    npu_tvm_arena_alloc_fn arena_alloc;
    npu_tvm_arena_free_fn arena_free;
    npu_tvm_runtime_lock_fn lock;
    npu_tvm_runtime_unlock_fn unlock;
    uint32_t task_poll_limit;
    uint32_t fence_max_cycles;
} npu_tvm_runtime_platform_t;

/*
 * Registration copies the platform record.  The driver, allocator context,
 * and any memory returned by arena_alloc remain owned by the application.
 */
int npu_tvm_runtime_register_platform(
    const npu_tvm_runtime_platform_t *platform);
void npu_tvm_runtime_unregister_platform(void);

int32_t npu_tvm_runtime_invoke(
    const npu_tvm_runtime_model_t *model,
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs);

#ifdef __cplusplus
}
#endif

#endif /* NPU_TVM_RUNTIME_H */
