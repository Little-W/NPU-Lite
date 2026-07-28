#ifndef NPU_MATRIX_DISPATCH_H
#define NPU_MATRIX_DISPATCH_H

#include "npu_cmodel.h"

#include <stdint.h>

int npu_matrix_context1_supported(
    uint8_t opcode,
    const npu_matrix_desc_t *desc);

#endif
