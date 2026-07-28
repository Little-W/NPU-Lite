#ifndef NPU_LARGE_TRANSFORMER_FINITE_L1_ADDRESS_CONFIG_H
#define NPU_LARGE_TRANSFORMER_FINITE_L1_ADDRESS_CONFIG_H

/*
 * The compiler emits relocatable 24-bit offsets.  The generated C package
 * applies this physical base when it creates the input, weight, work, output,
 * and KV region addresses used by the driver.
 */
#define MODEL_MODEL_SYSTEM_MEMORY_BASE UINT64_C(0x00010000)

#endif
