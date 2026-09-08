#ifndef NPU_SOC_PLATFORM_H
#define NPU_SOC_PLATFORM_H

#include "npu_driver.h"
#include "npu_generated_model.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uintptr_t npu_base;
    uint32_t poll_limit;
    void *dma_arena;
    size_t dma_arena_bytes;
    uint8_t dma_arena_in_use;
} npu_soc_platform_t;

void npu_soc_platform_init(npu_soc_platform_t *platform,
                           npu_driver_t *driver,
                           uint32_t poll_limit);

int npu_soc_tvm_runtime_register(npu_soc_platform_t *platform,
                                 npu_driver_t *driver,
                                 void *dma_arena,
                                 size_t dma_arena_bytes);
void npu_soc_tvm_runtime_unregister(npu_soc_platform_t *platform);

int npu_soc_generated_model_bind(
    npu_soc_platform_t *platform,
    npu_driver_t *driver,
    npu_generated_model_platform_t *generated,
    void *workspace);

/* Compatible with lfm2_350m_decode_write_byte_fn. */
int32_t npu_soc_uart_write_byte(void *context, uint8_t value);

#endif /* NPU_SOC_PLATFORM_H */
