#ifndef NPU_MQR4_CONTRACT_H
#define NPU_MQR4_CONTRACT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Static-package capability record for the MQR4 CModel/driver boundary. */
#define NPU_MQR4_ARTIFACT_NAME "npu.mqr4.contract.v1"
#define NPU_MQR4_ARTIFACT_MAGIC UINT32_C(0x3452514d)
#define NPU_MQR4_ARTIFACT_VERSION 1u
#define NPU_MQR4_ARTIFACT_BYTES 64u

#define NPU_MQR4_FLAG_PER_TOKEN_A8 (1u << 0)
#define NPU_MQR4_FLAG_SIGNED_W4_GROUP128 (1u << 1)
#define NPU_MQR4_FLAG_WIDE_ACCUMULATE (1u << 2)
#define NPU_MQR4_FLAG_ROW_RNE (1u << 3)
#define NPU_MQR4_FLAG_DYNAMIC_INT16 (1u << 4)
#define NPU_MQR4_FLAG_COMMON_GROUP_SHIFT (1u << 5)
#define NPU_MQR4_REQUIRED_FLAGS \
    (NPU_MQR4_FLAG_PER_TOKEN_A8 | \
     NPU_MQR4_FLAG_SIGNED_W4_GROUP128 | \
     NPU_MQR4_FLAG_WIDE_ACCUMULATE | \
     NPU_MQR4_FLAG_ROW_RNE | \
     NPU_MQR4_FLAG_DYNAMIC_INT16 | \
     NPU_MQR4_FLAG_COMMON_GROUP_SHIFT)

#define NPU_MQR4_SOURCE_IEEE754_BINARY32 1u
#define NPU_MQR4_WEIGHT_DIRECT_W4 1u
#define NPU_MQR4_OUTPUT_DYNAMIC_INT16 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t group_size;
    uint32_t l1_bytes;
    uint32_t source_format;
    uint32_t weight_format;
    uint32_t output_format;
    uint32_t accumulator_bits;
    uint32_t reserved[6];
} npu_mqr4_artifact_contract_t;

#ifdef __cplusplus
static_assert(sizeof(npu_mqr4_artifact_contract_t) ==
                  NPU_MQR4_ARTIFACT_BYTES,
              "MQR4 artifact contract must occupy 64 bytes");
#else
_Static_assert(sizeof(npu_mqr4_artifact_contract_t) ==
                   NPU_MQR4_ARTIFACT_BYTES,
               "MQR4 artifact contract must occupy 64 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif
