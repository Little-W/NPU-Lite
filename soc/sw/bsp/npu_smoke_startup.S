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
    csrr a0, mcause
    csrr a1, mepc
    tail npu_smoke_trap
    .size npu_smoke_trap_entry, .-npu_smoke_trap_entry
