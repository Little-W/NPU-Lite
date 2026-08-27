#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int tvm_dpi_i8_mac(int accumulator, int lhs, int rhs)
{
    const int32_t left = (int32_t)(int8_t)lhs;
    const int32_t right = (int32_t)(int8_t)rhs;
    return accumulator + (int)(left * right);
}

int tvm_dpi_i32_add(int lhs, int rhs)
{
    const uint32_t sum = (uint32_t)(int32_t)lhs +
                         (uint32_t)(int32_t)rhs;
    return (int)(int32_t)sum;
}

#ifdef __cplusplus
}
#endif
