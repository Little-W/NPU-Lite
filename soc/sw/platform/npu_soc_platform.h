#ifndef NPU_SOC_PLATFORM_H
#define NPU_SOC_PLATFORM_H

#include "npu_driver.h"
#include "npu_generated_model.h"

#include <stddef.h>
#include <stdint.h>

/* mcause encoding delivered by the RV64 machine-external trap entry. */
#define NPU_SOC_MACHINE_EXTERNAL_CAUSE \
    (UINT64_C(1) << 63u | UINT64_C(11))

typedef struct {
    uintptr_t npu_base;
    uint32_t poll_limit;
    void *dma_arena;
    size_t dma_arena_bytes;
    uint8_t dma_arena_in_use;
    npu_driver_t *irq_driver;
    volatile uint32_t npu_irq_sequence;
    volatile uint64_t npu_irq_causes;
    volatile uint32_t npu_program_submitted_baseline;
} npu_soc_platform_t;

void npu_soc_platform_init(npu_soc_platform_t *platform,
                           npu_driver_t *driver,
                           uint32_t poll_limit);

/*
 * Bare-metal NPU completion interrupt support.  The SoC routes the combined
 * NPU interrupt to PLIC source 12.  Arm before launching a program, pass the
 * returned ticket to wait_program, and call dispatch from the machine-
 * external trap handler.  PROGRAM_STATUS remains the authoritative terminal
 * state; the interrupt only replaces repeated MMIO polling.
 */
int npu_soc_npu_irq_enable(npu_soc_platform_t *platform,
                           npu_driver_t *driver);
int npu_soc_npu_irq_arm(npu_soc_platform_t *platform, uint32_t *ticket);
int npu_soc_npu_irq_dispatch(npu_soc_platform_t *platform, uint64_t cause);
int npu_soc_npu_irq_wait_program(npu_soc_platform_t *platform,
                                 uint32_t ticket,
                                 npu_drv_program_status_t *status);
/* Wait for hardware idle+DONE and complete retirement. expected_commands is
 * retained for source compatibility; metadata/loops make it unsuitable as a
 * cumulative task target. An intermediate drain while BUSY is never terminal. */
int npu_soc_npu_irq_wait_program_count(
    npu_soc_platform_t *platform,
    uint32_t ticket,
    uint32_t expected_commands,
    npu_drv_program_status_t *status);
int npu_soc_npu_irq_disable(npu_soc_platform_t *platform);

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
