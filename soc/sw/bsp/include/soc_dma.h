#ifndef SOC_DMA_H
#define SOC_DMA_H

#include <stdint.h>

#include "sys_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SOC_DMA_CONTROL_START      UINT32_C(0x00000001)
#define SOC_DMA_CONTROL_IRQ_ENABLE UINT32_C(0x00000002)
#define SOC_DMA_CONTROL_FILL       UINT32_C(0x00000004)

#define SOC_DMA_STATUS_BUSY  UINT32_C(0x00000001)
#define SOC_DMA_STATUS_DONE  UINT32_C(0x00000002)
#define SOC_DMA_STATUS_ERROR UINT32_C(0x00000004)
#define SOC_DMA_STATUS_IRQ   UINT32_C(0x00000008)

#define SOC_DMA_ERROR_NONE       UINT32_C(0)
#define SOC_DMA_ERROR_READ_RESP  UINT32_C(1)
#define SOC_DMA_ERROR_WRITE_RESP UINT32_C(2)

typedef struct {
    volatile uint32_t control;
    volatile uint32_t status;
    volatile uint32_t source_lo;
    volatile uint32_t source_hi;
    volatile uint32_t destination_lo;
    volatile uint32_t destination_hi;
    volatile uint32_t length;
    volatile uint32_t transferred;
    volatile uint32_t error_code;
    volatile uint32_t fill_value;
} soc_dma_registers_t;

#define SOC_DMA ((soc_dma_registers_t *)(uintptr_t)SOC_DMA_BASE)

int soc_dma_start(uint64_t source,
                  uint64_t destination,
                  uint32_t bytes,
                  int irq_enable);
int soc_dma_wait(uint32_t max_poll_count);
int soc_dma_copy(uint64_t source,
                 uint64_t destination,
                 uint32_t bytes,
                 uint32_t max_poll_count);
int soc_dma_fill(uint64_t destination,
                 uint8_t value,
                 uint32_t bytes,
                 uint32_t max_poll_count);
uint32_t soc_dma_status(void);
uint32_t soc_dma_error_code(void);
void soc_dma_irq_ack(uint32_t causes);

#ifdef __cplusplus
}
#endif

#endif
