#ifndef NPU_SOC_PLATFORM_H
#define NPU_SOC_PLATFORM_H

#include "npu_driver.h"

#include <stdint.h>

typedef struct {
    uintptr_t npu_base;
    uint32_t poll_limit;
} npu_soc_platform_t;

void npu_soc_platform_init(npu_soc_platform_t *platform,
                           npu_driver_t *driver,
                           uint32_t poll_limit);

#endif /* NPU_SOC_PLATFORM_H */
