OUTPUT_ARCH("riscv")
ENTRY(_start)

/*
 * The 64 KiB DTCM is deliberately split into three non-overlapping regions.
 * The NPU DMA window is 256-byte aligned and cannot silently consume normal
 * program data or the stack.
 */
MEMORY
{
  itcm       (rx)  : ORIGIN = 0x80000000, LENGTH = 128K
  dtcm_app   (rw)  : ORIGIN = 0x80100000, LENGTH = 24K
  npu_dma    (rw)  : ORIGIN = 0x80106000, LENGTH = 32K
  dtcm_stack (rw)  : ORIGIN = 0x8010e000, LENGTH = 8K
}

SECTIONS
{
  .init : ALIGN(4)
  {
    KEEP(*(.init))
  } > itcm

  .text : ALIGN(4)
  {
    *(.text.startup .text.startup.*)
    *(.text .text.*)
  } > itcm

  .rodata : ALIGN(8)
  {
    *(.rodata .rodata.*)
    *(.srodata .srodata.*)
  } > itcm

  .data : ALIGN(8)
  {
    __data_start = .;
    *(.npu_model_commands)
    *(.npu_model_weights)
    *(.data .data.*)
    . = ALIGN(8);
    PROVIDE(__global_pointer$ = . + 0x800);
    *(.sdata .sdata.*)
    __data_end = .;
  } > dtcm_app

  .bss (NOLOAD) : ALIGN(8)
  {
    __bss_start = .;
    *(.sbss .sbss.*)
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(8);
    __bss_end = .;
  } > dtcm_app

  __heap_start = ALIGN(__bss_end, 16);
  __heap_end = ORIGIN(dtcm_app) + LENGTH(dtcm_app);

  .npu_dma (NOLOAD) : ALIGN(256)
  {
    __npu_dma_start = .;
    KEEP(*(.npu_dma .npu_dma.*))
    . = ALIGN(256);
    __npu_dma_used_end = .;
  } > npu_dma
  __npu_dma_end = ORIGIN(npu_dma) + LENGTH(npu_dma);

  .stack (NOLOAD) :
  {
    __stack_bottom = ORIGIN(dtcm_stack);
    . = ORIGIN(dtcm_stack) + LENGTH(dtcm_stack);
    __stack_top = .;
    PROVIDE(_sp = __stack_top);
  } > dtcm_stack

  /DISCARD/ :
  {
    *(.comment)
    *(.note .note.*)
    *(.eh_frame .eh_frame.*)
  }

  ASSERT((__npu_dma_start & 255) == 0,
         "NPU DMA arena must be 256-byte aligned")
  ASSERT(__bss_end <= ORIGIN(dtcm_app) + LENGTH(dtcm_app),
         "ordinary DTCM data/bss overflowed its 24 KiB carve-out")
  ASSERT(__npu_dma_used_end <= __npu_dma_end,
         "NPU DMA objects overflowed the 32 KiB arena")
  ASSERT(__stack_top <= 0x80110000,
         "stack overflowed the 64 KiB DTCM")
}
