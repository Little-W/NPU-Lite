#include "npu_soc_platform.h"

#include "npu_soc.h"
#include "soc_dma.h"
#include "npu_tvm_runtime.h"
#include "int_handler.h"
#include "plic.h"
#include "uart.h"

#include <stddef.h>
#include <stdint.h>

enum {
    NPU_SOC_CTL_ARG0 = 0x020020u,
    NPU_SOC_CTL_ARG1 = 0x020028u,
    NPU_SOC_CTL_START = 0x020030u,
    NPU_SOC_CTL_STATUS = 0x020038u,
    NPU_SOC_CTL_RESULT = 0x020040u,
    NPU_SOC_CMD_ALIAS_WORD0 = 0x020080u,
    NPU_SOC_CMD_ALIAS_WORD1 = 0x020088u,
    NPU_SOC_CMD_ALIAS_SUBMIT = 0x020090u
};

enum {
    NPU_SOC_MSTATUS_MIE = 1u << 3,
    NPU_SOC_MIE_MEIE = 1u << 11
};

static inline void npu_soc_fence(void)
{
    __asm__ volatile ("fence rw, rw" ::: "memory");
}

static inline void npu_soc_machine_external_enable(void)
{
    const uintptr_t meie = NPU_SOC_MIE_MEIE;
    const uintptr_t mie = NPU_SOC_MSTATUS_MIE;
    __asm__ volatile ("csrs mie, %0" : : "r"(meie) : "memory");
    __asm__ volatile ("csrs mstatus, %0" : : "r"(mie) : "memory");
}

static inline void npu_soc_machine_external_disable(void)
{
    const uintptr_t meie = NPU_SOC_MIE_MEIE;
    __asm__ volatile ("csrc mie, %0" : : "r"(meie) : "memory");
}

static volatile uint64_t *npu_soc_reg(npu_soc_platform_t *platform,
                                      uint32_t offset)
{
    return (volatile uint64_t *)(platform->npu_base + (uintptr_t)offset);
}

static int npu_soc_mmio_read64(void *context,
                               uint32_t offset,
                               uint64_t *value)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;

    if (platform == (npu_soc_platform_t *)0 || value == (uint64_t *)0 ||
        (offset & 7u) != 0u || offset >= NPU_SOC_APERTURE_BYTES) {
        return -1;
    }
    *value = *npu_soc_reg(platform, offset);
    return 0;
}

static int npu_soc_mmio_write64(void *context,
                                uint32_t offset,
                                uint64_t value,
                                uint8_t strobe)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;
    unsigned int lane;

    if (platform == (npu_soc_platform_t *)0 ||
        (offset & 7u) != 0u || offset >= NPU_SOC_APERTURE_BYTES ||
        strobe == 0u) {
        return -1;
    }
    if (strobe == UINT8_C(0xff)) {
        *npu_soc_reg(platform, offset) = value;
        return 0;
    }
    for (lane = 0u; lane < 8u; lane++) {
        if ((strobe & (UINT8_C(1) << lane)) != 0u) {
            volatile uint8_t *address =
                (volatile uint8_t *)(platform->npu_base + offset + lane);
            *address = (uint8_t)(value >> (lane * 8u));
        }
    }
    return 0;
}

static int npu_soc_submit_fixed_burst(void *context,
                                      uint32_t fifo_offset,
                                      const uint64_t *beats,
                                      size_t beat_count)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;
    size_t command;

    if (platform == (npu_soc_platform_t *)0 ||
        beats == (const uint64_t *)0 ||
        fifo_offset != NPU_DRV_CMD_FIFO_DATA ||
        beat_count < NPU_DRV_CMD_FIFO_MIN_BURST_BEATS ||
        beat_count > NPU_DRV_CMD_FIFO_MAX_BURST_BEATS ||
        (beat_count & 1u) != 0u) {
        return -1;
    }
    for (command = 0u; command < beat_count / 2u; command++) {
        *npu_soc_reg(platform, NPU_SOC_CMD_ALIAS_WORD0) =
            beats[command * 2u];
        *npu_soc_reg(platform, NPU_SOC_CMD_ALIAS_WORD1) =
            beats[command * 2u + 1u];
        npu_soc_fence();
        *npu_soc_reg(platform, NPU_SOC_CMD_ALIAS_SUBMIT) = UINT64_C(1);
    }
    return 0;
}

static int npu_soc_submit_response(void *context, uint64_t *value)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;

    if (platform == (npu_soc_platform_t *)0 || value == (uint64_t *)0) {
        return -1;
    }
    /* CMD_RSP holds the AXI read until a command response is available. */
    *value = *npu_soc_reg(platform, NPU_DRV_CMD_RSP_FIFO);
    return 0;
}

static int npu_soc_control_request(void *context,
                                   uint8_t operation,
                                   uint64_t rs1,
                                   uint64_t rs2,
                                   uint64_t *rd)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;
    uint32_t poll;

    if (platform == (npu_soc_platform_t *)0 || rd == (uint64_t *)0 ||
        operation < NPU_DRV_CTL_WAIT || operation > NPU_DRV_CTL_FENCE) {
        return -1;
    }
    *npu_soc_reg(platform, NPU_SOC_CTL_ARG0) = rs1;
    *npu_soc_reg(platform, NPU_SOC_CTL_ARG1) = rs2;
    npu_soc_fence();
    *npu_soc_reg(platform, NPU_SOC_CTL_START) = operation;
    for (poll = 0u; poll < platform->poll_limit; poll++) {
        uint64_t status = *npu_soc_reg(platform, NPU_SOC_CTL_STATUS);
        if ((status & UINT64_C(2)) != 0u) {
            if (((status >> 8u) & UINT64_C(0xff)) != 0u) {
                return -1;
            }
            *rd = *npu_soc_reg(platform, NPU_SOC_CTL_RESULT);
            return 0;
        }
    }
    return -1;
}

static void npu_soc_barrier(void *context)
{
    (void)context;
    npu_soc_fence();
}

static void npu_soc_cache_clean(void *context,
                                const void *address,
                                size_t bytes)
{
    (void)context;
    (void)address;
    (void)bytes;
    npu_soc_fence();
}

static void npu_soc_cache_invalidate(void *context,
                                     void *address,
                                     size_t bytes)
{
    (void)context;
    (void)address;
    (void)bytes;
    npu_soc_fence();
}

static void npu_soc_relax(void *context)
{
    (void)context;
    __asm__ volatile ("nop");
}

static int npu_soc_generated_copy_memory(void *context,
                                         void *destination,
                                         const void *source,
                                         size_t bytes)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;

    if (platform == (npu_soc_platform_t *)0 || destination == (void *)0 ||
        source == (const void *)0 || bytes > UINT32_MAX) {
        return -1;
    }
    if (bytes == 0u) {
        return 0;
    }
    return soc_dma_copy(
        (uint64_t)(uintptr_t)source,
        (uint64_t)(uintptr_t)destination,
        (uint32_t)bytes,
        platform->poll_limit);
}

static int npu_soc_generated_fill_memory(void *context,
                                         void *destination,
                                         uint8_t value,
                                         size_t bytes)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;

    if (platform == (npu_soc_platform_t *)0 || destination == (void *)0 ||
        bytes > UINT32_MAX) {
        return -1;
    }
    if (bytes == 0u) {
        return 0;
    }
    return soc_dma_fill(
        (uint64_t)(uintptr_t)destination,
        value,
        (uint32_t)bytes,
        platform->poll_limit);
}

static int npu_soc_arena_alloc(void *context,
                               size_t minimum_bytes,
                               size_t alignment,
                               npu_tvm_dma_arena_t *arena)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;

    if (platform == (npu_soc_platform_t *)0 ||
        arena == (npu_tvm_dma_arena_t *)0 ||
        platform->dma_arena == (void *)0 ||
        platform->dma_arena_in_use != 0u ||
        minimum_bytes == 0u ||
        minimum_bytes > platform->dma_arena_bytes ||
        alignment == 0u ||
        (alignment & (alignment - 1u)) != 0u ||
        ((uintptr_t)platform->dma_arena & (alignment - 1u)) != 0u) {
        return -1;
    }
    platform->dma_arena_in_use = 1u;
    arena->cpu_address = platform->dma_arena;
    arena->physical_address = (uint64_t)(uintptr_t)platform->dma_arena;
    arena->bytes = platform->dma_arena_bytes;
    arena->allocation = platform;
    return 0;
}

static void npu_soc_arena_free(void *context,
                               npu_tvm_dma_arena_t *arena)
{
    npu_soc_platform_t *platform = (npu_soc_platform_t *)context;

    if (platform != (npu_soc_platform_t *)0 &&
        arena != (npu_tvm_dma_arena_t *)0 &&
        arena->allocation == platform) {
        platform->dma_arena_in_use = 0u;
        arena->cpu_address = (void *)0;
        arena->physical_address = 0u;
        arena->bytes = 0u;
        arena->allocation = (void *)0;
    }
}

void npu_soc_platform_init(npu_soc_platform_t *platform,
                           npu_driver_t *driver,
                           uint32_t poll_limit)
{
    npu_drv_platform_ops_t operations = {0};

    platform->npu_base = (uintptr_t)NPU_SOC_BASE_ADDR;
    platform->poll_limit = poll_limit;
    platform->dma_arena = (void *)0;
    platform->dma_arena_bytes = 0u;
    platform->dma_arena_in_use = 0u;
    platform->irq_driver = (npu_driver_t *)0;
    platform->npu_irq_sequence = 0u;
    platform->npu_irq_causes = 0u;
    platform->npu_program_submitted_baseline = 0u;
    operations.context = platform;
    operations.mmio_read64 = npu_soc_mmio_read64;
    operations.mmio_write64 = npu_soc_mmio_write64;
    operations.submit_fixed_burst = npu_soc_submit_fixed_burst;
    operations.submit_response = npu_soc_submit_response;
    operations.control_request = npu_soc_control_request;
    operations.write_barrier = npu_soc_barrier;
    operations.read_barrier = npu_soc_barrier;
    operations.cache_clean = npu_soc_cache_clean;
    operations.cache_invalidate = npu_soc_cache_invalidate;
    operations.relax = npu_soc_relax;
    (void)npu_drv_init(driver, &operations);
}

int npu_soc_npu_irq_enable(npu_soc_platform_t *platform,
                           npu_driver_t *driver)
{
    int result;

    if (platform == (npu_soc_platform_t *)0 ||
        driver == (npu_driver_t *)0) {
        return NPU_DRV_EINVAL;
    }
    platform->irq_driver = driver;
    platform->npu_irq_sequence = 0u;
    platform->npu_irq_causes = 0u;
    result = npu_drv_irq_ack(driver, NPU_DRV_IRQ_ALL);
    if (result != NPU_DRV_OK) return result;
    result = npu_drv_program_status_ack(
        driver, NPU_DRV_PROGRAM_STATUS_CLEAR_MASK);
    if (result != NPU_DRV_OK) return result;
    result = npu_drv_irq_enable(driver, NPU_DRV_IRQ_ALL);
    if (result != NPU_DRV_OK) return result;

    /* PLIC source 12 is the combined NPU done/exception/error level. */
    PLIC->int_pri[NPU_IRQn] = 1u;
    PLIC->int_en |= UINT32_C(1) << NPU_IRQn;
    npu_soc_fence();
    /* Do not enable MIE while this setup routine is still returning.  The
     * NPU/PLIC level may already be asserted by a stale completion or by the
     * APB acknowledgement pipeline.  Taking an external trap in the middle
     * of this routine can make the RV64 core restore a stale IFU PC and leave
     * the application parked in the irq-enable epilogue.  The wait helper
     * enables the global interrupt after the new program has been submitted,
     * so a pending level is still serviced without interrupting setup. */
    return NPU_DRV_OK;
}

int npu_soc_npu_irq_arm(npu_soc_platform_t *platform, uint32_t *ticket)
{
    uint64_t submitted;
    if (platform == (npu_soc_platform_t *)0 || ticket == (uint32_t *)0 ||
        platform->irq_driver == (npu_driver_t *)0) {
        return NPU_DRV_EINVAL;
    }
    /* Terminal status is sticky in hardware.  Retire the previous terminal
     * event explicitly before taking the new counter baseline; this prevents
     * a stale DONE bit from completing the next wait prematurely. */
    if (npu_drv_program_status_ack(
            platform->irq_driver, NPU_DRV_PROGRAM_STATUS_CLEAR_MASK) !=
        NPU_DRV_OK) {
        return NPU_DRV_EIO;
    }
    if (npu_drv_irq_ack(platform->irq_driver, NPU_DRV_IRQ_ALL) != NPU_DRV_OK) {
        return NPU_DRV_EIO;
    }
    platform->npu_irq_causes = 0u;
    npu_soc_fence();
    submitted = *npu_soc_reg(platform, NPU_DRV_REG_PROGRAM_SUBMITTED);
    platform->npu_program_submitted_baseline = (uint32_t)submitted;
    *ticket = platform->npu_irq_sequence;
    return NPU_DRV_OK;
}

int npu_soc_npu_irq_dispatch(npu_soc_platform_t *platform, uint64_t cause)
{
    uint64_t irq_status;

    if (platform == (npu_soc_platform_t *)0 ||
        platform->irq_driver == (npu_driver_t *)0 ||
        cause != NPU_SOC_MACHINE_EXTERNAL_CAUSE) {
        return NPU_DRV_EINVAL;
    }
    /* This is the latency-critical ISR path.  Use the SoC MMIO aperture
     * directly instead of traversing the generic driver callback table. */
    irq_status = *npu_soc_reg(platform, NPU_DRV_REG_IRQ_STATUS)
               & NPU_DRV_IRQ_ALL;
    /* The PLIC is level-sensitive, while the APB status read can observe the
     * level one bridge beat before or after the sticky device bit.  Advance
     * the wait ticket for every machine-external wakeup, including the case
     * where the status aperture reads zero.  The wait routine still checks
     * the cumulative submitted/completed counters, so a spurious wakeup
     * cannot complete a program early. */
    platform->npu_irq_sequence++;
    if (irq_status != 0u) {
        *npu_soc_reg(platform, NPU_DRV_REG_IRQ_STATUS) = irq_status;
        platform->npu_irq_causes |= irq_status;
    }
    npu_soc_fence();
    return NPU_DRV_OK;
}

int npu_soc_npu_irq_wait_program_count(
    npu_soc_platform_t *platform,
    uint32_t ticket,
    uint32_t expected_commands,
    npu_drv_program_status_t *status)
{
    /* Give the just-launched graph WFI time before probing the APB status
     * path.  An immediate read can contend with the first descriptor response
     * and was visible as a CPU stop at npu_drv_program_status(). */
    uint32_t fallback_poll_count = 0u;
    uint32_t idle_equal_samples = 0u;
    if (platform == (npu_soc_platform_t *)0 ||
        platform->irq_driver == (npu_driver_t *)0 ||
        status == (npu_drv_program_status_t *)0) {
        return NPU_DRV_EINVAL;
    }
    /* Enable external interrupts only after the caller has launched this
     * program.  npu_soc_npu_irq_enable() intentionally leaves MIE disabled
     * to avoid an asynchronous trap in the setup epilogue. */
    npu_soc_machine_external_enable();
    for (;;) {
        int result;
        uint64_t causes;
        /* DONE/ERROR are delivered as sticky PLIC causes.  The periodic read
         * is a lost-interrupt escape hatch: a task-level IRQ may clear the
         * PLIC level before the final program counters become observable.
         * Keep the interval bounded so a completed graph cannot spend hours
         * in WFI under the DDR timing model; one APB status read per 65,536
         * simulated cycles is negligible while the graph is active. */
        static const uint32_t fallback_poll_period = UINT32_C(1) << 16;

        /* Keep the interrupt path fast, but do not wait forever if the
         * platform's external-interrupt level is lost.  Some simulation
         * configurations currently expose the sticky device cause without
         * delivering a machine-external trap.  A sparse status read preserves
         * almost all of the interrupt-driven behavior while making completion
         * level-safe. */
        if (platform->npu_irq_sequence == ticket) {
            if (fallback_poll_count < fallback_poll_period) {
                fallback_poll_count++;
                __asm__ volatile ("wfi" ::: "memory");
                continue;
            }
        }
        fallback_poll_count = 0u;
        ticket = platform->npu_irq_sequence;
        causes = platform->npu_irq_causes;
        /* IRQ_DONE is also allowed on individual successful tasks.  It is
         * therefore only a wakeup hint here, never proof that the complete
         * graph drained.  Read the sticky counters and keep waiting until
         * baseline+expected_commands is reached.  Synthesizing completion
         * from the IRQ alone lets a long graph return after its first
         * irq_on_success task, leaving the sequencer at an early command. */
        result = npu_drv_program_status(platform->irq_driver, status);
        if (result != NPU_DRV_OK) return result;
        /* PROGRAM_STATUS.DONE/ERROR are sticky until software W1C.  The
         * submitted/completed counters remain a level-safe fallback for
         * bridges that delay the status response. */
        if (status->completed_count == status->submitted_count) {
            if (idle_equal_samples != UINT32_MAX) {
                idle_equal_samples++;
            }
        } else {
            idle_equal_samples = 0u;
        }
        /* DONE is sticky and may be observed while the final commands are
         * still draining through the scheduler.  Treat it as terminal only
         * after the submitted/completed counters agree; otherwise a caller
         * can return early and report a false device failure. */
        /* Program counters are cumulative across launches.  Compare a
         * counted wait against the baseline captured by irq_arm(), rather
         * than against command_count alone; otherwise the second position
         * could satisfy the predicate using the previous position's total
         * before its first command has even entered the sequencer. */
        const uint32_t baseline =
            platform->npu_program_submitted_baseline;
        const uint32_t target = baseline + expected_commands;
        const uint8_t target_reached =
            expected_commands != 0u && target >= baseline &&
            status->submitted_count >= target &&
            status->completed_count >= target;
        const uint32_t launch_drained =
            status->completed_count == status->submitted_count &&
            (expected_commands == 0u || target_reached);
        if ((status->done != 0u && launch_drained) ||
            (expected_commands != 0u && launch_drained) ||
            (expected_commands == 0u && idle_equal_samples >= 256u &&
             status->submitted_count != platform->npu_program_submitted_baseline)) {
            if (status->error != 0u ||
                (causes & (NPU_DRV_IRQ_EXCEPTION | NPU_DRV_IRQ_ERROR)) != 0u) {
                return NPU_DRV_EDEVICE;
            }
            return NPU_DRV_OK;
        }
        if ((causes & (NPU_DRV_IRQ_EXCEPTION | NPU_DRV_IRQ_ERROR)) != 0u) {
            return NPU_DRV_EDEVICE;
        }
        platform->npu_irq_causes = 0u;
    }
}

int npu_soc_npu_irq_wait_program(npu_soc_platform_t *platform,
                                 uint32_t ticket,
                                 npu_drv_program_status_t *status)
{
    return npu_soc_npu_irq_wait_program_count(
        platform, ticket, 0u, status);
}

int npu_soc_npu_irq_disable(npu_soc_platform_t *platform)
{
    int result;

    if (platform == (npu_soc_platform_t *)0 ||
        platform->irq_driver == (npu_driver_t *)0) {
        return NPU_DRV_EINVAL;
    }
    npu_soc_machine_external_disable();
    PLIC->int_en &= ~(UINT32_C(1) << NPU_IRQn);
    npu_soc_fence();
    result = npu_drv_irq_enable(platform->irq_driver, 0u);
    if (result == NPU_DRV_OK) {
        result = npu_drv_irq_ack(platform->irq_driver, NPU_DRV_IRQ_ALL);
    }
    if (result == NPU_DRV_OK) {
        result = npu_drv_program_status_ack(
            platform->irq_driver, NPU_DRV_PROGRAM_STATUS_CLEAR_MASK);
    }
    platform->irq_driver = (npu_driver_t *)0;
    return result;
}

int npu_soc_tvm_runtime_register(npu_soc_platform_t *platform,
                                 npu_driver_t *driver,
                                 void *dma_arena,
                                 size_t dma_arena_bytes)
{
    npu_tvm_runtime_platform_t runtime = {0};

    if (platform == (npu_soc_platform_t *)0 ||
        driver == (npu_driver_t *)0 || dma_arena == (void *)0 ||
        dma_arena_bytes == 0u ||
        ((uintptr_t)dma_arena &
         (NPU_TVM_RUNTIME_ARENA_ALIGNMENT - 1u)) != 0u) {
        return NPU_DRV_EINVAL;
    }
    platform->dma_arena = dma_arena;
    platform->dma_arena_bytes = dma_arena_bytes;
    platform->dma_arena_in_use = 0u;
    runtime.driver = driver;
    runtime.context = platform;
    runtime.arena_alloc = npu_soc_arena_alloc;
    runtime.arena_free = npu_soc_arena_free;
    runtime.task_poll_limit = platform->poll_limit;
    runtime.fence_max_cycles = platform->poll_limit;
    return npu_tvm_runtime_register_platform(&runtime);
}

void npu_soc_tvm_runtime_unregister(npu_soc_platform_t *platform)
{
    npu_tvm_runtime_unregister_platform();
    if (platform != (npu_soc_platform_t *)0) {
        platform->dma_arena = (void *)0;
        platform->dma_arena_bytes = 0u;
        platform->dma_arena_in_use = 0u;
    }
}

int npu_soc_generated_model_bind(
    npu_soc_platform_t *platform,
    npu_driver_t *driver,
    npu_generated_model_platform_t *generated,
    void *workspace)
{
    unsigned int index;

    if (platform == (npu_soc_platform_t *)0 ||
        driver == (npu_driver_t *)0 ||
        generated == (npu_generated_model_platform_t *)0 ||
        workspace == (void *)0 ||
        ((uintptr_t)workspace & 255u) != 0u) {
        return NPU_DRV_EINVAL;
    }
    generated->driver = driver;
    generated->workspace_physical_address = (uint64_t)(uintptr_t)workspace;
    generated->interrupt_context = (void *)0;
    generated->wait_for_interrupt = (npu_generated_wait_interrupt_fn)0;
    generated->memory_context = platform;
    generated->copy_memory = npu_soc_generated_copy_memory;
    generated->fill_memory = npu_soc_generated_fill_memory;
    /*
     * The generic SoC binder cannot prove arbitrary application pointers are
     * contiguous M_AXI ranges.  Keep generated entries on their explicit
     * copy_memory fallback until an application supplies that mapping.
     */
    generated->resolve_physical_address =
        (npu_generated_resolve_physical_address_fn)0;
    generated->task_poll_limit = platform->poll_limit;
    generated->fence_max_cycles = platform->poll_limit;
    generated->wait_mode = NPU_GENERATED_WAIT_POLL;
    generated->program_mode = NPU_GENERATED_PROGRAM_SEQUENCER;
    for (index = 0u; index < sizeof(generated->reserved); index++) {
        generated->reserved[index] = 0u;
    }
    return NPU_DRV_OK;
}

int32_t npu_soc_uart_write_byte(void *context, uint8_t value)
{
    (void)context;
    return uart_write((UART_TypeDef *)UART0_BASE, value);
}
