#include "npu_host_packed_w4_mac.h"
#include <stdio.h>

/* 独立按列参考点积，覆盖全部尾列及符号极值，不与 SIMD 的八项分组同构。 */
int test_host_packed_w4_mac(void)
{
    uint32_t state = 19u;
    uint32_t trial;
    for (trial = 0u; trial < 4096u; trial++) {
        uint8_t a[128];
        uint8_t weights[1024];
        int8_t zeros[16];
        int32_t result[17];
        uint32_t columns = trial < 64u ? 16u : trial % 17u;
        uint32_t i;
        uint32_t j;
        for (i = 0u; i < 1024u; i++) {
            state ^= state << 13u; state ^= state >> 17u; state ^= state << 5u;
            weights[i] = trial < 64u ? (uint8_t)((trial & 15u) * 17u) : (uint8_t)state;
            if (i < 128u) a[i] = trial < 64u ? (trial & 16u ? 127u : 128u) : (uint8_t)(state >> 8u);
        }
        for (j = 0u; j < 16u; j++) zeros[j] = trial < 64u ?
            (trial & 32u ? 7 : -8) : (int8_t)((int)((trial + j) % 16u) - 8);
        for (j = 0u; j < 17u; j++) result[j] = INT32_C(0x12345678);
        npu_host_packed_w4_mac(a, weights, zeros, columns, result);
        for (j = 0u; j < columns; j++) {
            int32_t reference = 0;
            for (i = 0u; i < 128u; i++) {
                uint8_t byte = weights[i * 8u + j / 2u];
                int32_t code = j & 1u ? byte >> 4u : byte & 15u;
                int32_t av = a[i] < 128u ? a[i] : (int32_t)a[i] - 256;
                if (code >= 8) code -= 16;
                reference += av * (code - zeros[j]);
            }
            if (result[j] != reference) return 1;
        }
        for (j = columns; j < 17u; j++) if (result[j] != INT32_C(0x12345678)) return 2;
    }
    puts("[PASS] host_packed_w4_mac trials=4096 columns=0..16");
    return 0;
}

#ifdef NPU_HOST_PACKED_W4_MAC_STANDALONE
int main(void) { return test_host_packed_w4_mac(); }
#endif
