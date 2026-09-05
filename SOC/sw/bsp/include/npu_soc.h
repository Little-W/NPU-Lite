#ifndef NPU_SOC_H
#define NPU_SOC_H

#include <stdint.h>

/* Alkaid RV64 physical NPU aperture. */
#define NPU_SOC_BASE_ADDR UINT64_C(0x0000000090000000)
#define NPU_SOC_APERTURE_BYTES UINT64_C(0x01000000)

/* Native NPU command and response registers. */
#define NPU_SOC_CMD_DATA_ADDR \
    (NPU_SOC_BASE_ADDR + UINT64_C(0x020000))
#define NPU_SOC_CMD_RESPONSE_ADDR \
    (NPU_SOC_BASE_ADDR + UINT64_C(0x020008))
#define NPU_SOC_CMD_STATUS_ADDR \
    (NPU_SOC_BASE_ADDR + UINT64_C(0x020010))

/*
 * Single-beat command submission aliases for RV64 CPUs.  WORD0 and WORD1
 * accept byte strobes.  SUBMIT and CLEAR require a 64-bit store of value 1;
 * SUBMIT is accepted only after all sixteen command bytes have been written.
 */
#define NPU_SOC_CMD_ALIAS_WORD0_ADDR \
    (NPU_SOC_BASE_ADDR + UINT64_C(0x020080))
#define NPU_SOC_CMD_ALIAS_WORD1_ADDR \
    (NPU_SOC_BASE_ADDR + UINT64_C(0x020088))
#define NPU_SOC_CMD_ALIAS_SUBMIT_ADDR \
    (NPU_SOC_BASE_ADDR + UINT64_C(0x020090))
#define NPU_SOC_CMD_ALIAS_CLEAR_ADDR \
    (NPU_SOC_BASE_ADDR + UINT64_C(0x020098))
#define NPU_SOC_CMD_ALIAS_TRIGGER UINT64_C(1)

/* The canonical NPU L1BUF host window starts at low address 0x100000. */
#define NPU_SOC_L1BUF_ADDR \
    (NPU_SOC_BASE_ADDR + UINT64_C(0x100000))

typedef struct npu_soc_command_alias_regs {
    volatile uint64_t word0;
    volatile uint64_t word1;
    volatile uint64_t submit;
    volatile uint64_t clear;
} npu_soc_command_alias_regs_t;

#define NPU_SOC_CMD_ALIAS_REGS \
    ((npu_soc_command_alias_regs_t *)(uintptr_t) \
        NPU_SOC_CMD_ALIAS_WORD0_ADDR)

#endif /* NPU_SOC_H */
