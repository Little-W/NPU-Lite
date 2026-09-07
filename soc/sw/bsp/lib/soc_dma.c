#include "soc_dma.h"

static void soc_dma_memory_fence(void)
{
    __asm__ volatile("fence rw, rw" ::: "memory");
}

uint32_t soc_dma_status(void)
{
    return SOC_DMA->status;
}

uint32_t soc_dma_error_code(void)
{
    return SOC_DMA->error_code;
}

void soc_dma_irq_ack(uint32_t causes)
{
    SOC_DMA->status = causes &
        (SOC_DMA_STATUS_DONE | SOC_DMA_STATUS_ERROR);
}

int soc_dma_start(uint64_t source,
                  uint64_t destination,
                  uint32_t bytes,
                  int irq_enable)
{
    uint32_t control = SOC_DMA_CONTROL_START;

    if ((SOC_DMA->status & SOC_DMA_STATUS_BUSY) != 0u) {
        return -1;
    }
    soc_dma_irq_ack(SOC_DMA_STATUS_DONE | SOC_DMA_STATUS_ERROR);
    SOC_DMA->source_lo = (uint32_t)source;
    SOC_DMA->source_hi = (uint32_t)(source >> 32u);
    SOC_DMA->destination_lo = (uint32_t)destination;
    SOC_DMA->destination_hi = (uint32_t)(destination >> 32u);
    SOC_DMA->length = bytes;
    if (irq_enable != 0) {
        control |= SOC_DMA_CONTROL_IRQ_ENABLE;
    }
    soc_dma_memory_fence();
    SOC_DMA->control = control;
    return 0;
}

int soc_dma_wait(uint32_t max_poll_count)
{
    uint32_t poll_count;

    for (poll_count = 0u; poll_count < max_poll_count; ++poll_count) {
        uint32_t status = SOC_DMA->status;

        if ((status & SOC_DMA_STATUS_ERROR) != 0u) {
            return -2;
        }
        if ((status & SOC_DMA_STATUS_DONE) != 0u) {
            soc_dma_memory_fence();
            return 0;
        }
    }
    return -3;
}

int soc_dma_copy(uint64_t source,
                 uint64_t destination,
                 uint32_t bytes,
                 uint32_t max_poll_count)
{
    int result = soc_dma_start(source, destination, bytes, 0);

    if (result != 0) {
        return result;
    }
    return soc_dma_wait(max_poll_count);
}

int soc_dma_fill(uint64_t destination,
                 uint8_t value,
                 uint32_t bytes,
                 uint32_t max_poll_count)
{
    if ((SOC_DMA->status & SOC_DMA_STATUS_BUSY) != 0u) {
        return -1;
    }
    soc_dma_irq_ack(SOC_DMA_STATUS_DONE | SOC_DMA_STATUS_ERROR);
    SOC_DMA->destination_lo = (uint32_t)destination;
    SOC_DMA->destination_hi = (uint32_t)(destination >> 32u);
    SOC_DMA->length = bytes;
    SOC_DMA->fill_value = value;
    soc_dma_memory_fence();
    SOC_DMA->control = SOC_DMA_CONTROL_START | SOC_DMA_CONTROL_FILL;
    return soc_dma_wait(max_poll_count);
}
