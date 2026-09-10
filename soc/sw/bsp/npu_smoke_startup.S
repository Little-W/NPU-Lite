    .section .init, "ax", @progbits
    .align 2
    .globl _start
    .type _start, @function
_start:
    .option push
    .option norelax
    la gp, __global_pointer$
    .option pop
    la sp, __stack_top

    la t0, __bss_start
    la t1, __bss_end
1:
    bgeu t0, t1, 2f
    sd zero, 0(t0)
    addi t0, t0, 8
    j 1b
2:
    la t0, npu_smoke_trap_entry
    csrw mtvec, t0
    call main
3:
    wfi
    j 3b
    .size _start, .-_start

    .align 2
    .globl npu_smoke_trap_entry
    .type npu_smoke_trap_entry, @function
npu_smoke_trap_entry:
    /*
     * Interrupts are asynchronous to the C ABI.  Preserve every caller-saved
     * register before entering the application trap handler so it may return
     * after servicing a device interrupt.  Callee-saved registers are
     * preserved by the C handler itself.
     */
    addi sp, sp, -128
    sd ra,   0(sp)
    sd t0,   8(sp)
    sd t1,  16(sp)
    sd t2,  24(sp)
    sd t3,  32(sp)
    sd t4,  40(sp)
    sd t5,  48(sp)
    sd t6,  56(sp)
    sd a0,  64(sp)
    sd a1,  72(sp)
    sd a2,  80(sp)
    sd a3,  88(sp)
    sd a4,  96(sp)
    sd a5, 104(sp)
    sd a6, 112(sp)
    sd a7, 120(sp)
    csrr a0, mcause
    csrr a1, mepc
    call npu_smoke_trap
    ld ra,   0(sp)
    ld t0,   8(sp)
    ld t1,  16(sp)
    ld t2,  24(sp)
    ld t3,  32(sp)
    ld t4,  40(sp)
    ld t5,  48(sp)
    ld t6,  56(sp)
    ld a0,  64(sp)
    ld a1,  72(sp)
    ld a2,  80(sp)
    ld a3,  88(sp)
    ld a4,  96(sp)
    ld a5, 104(sp)
    ld a6, 112(sp)
    ld a7, 120(sp)
    addi sp, sp, 128
    mret
    .size npu_smoke_trap_entry, .-npu_smoke_trap_entry
