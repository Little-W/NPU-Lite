#ifndef NPU_HOST_PACKED_W4_MAC_H
#define NPU_HOST_PACKED_W4_MAC_H

#include <stdint.h>
#include <string.h>
#if defined(__AVX2__) && !defined(NPU_DISABLE_HOST_SIMD)
#include <immintrin.h>
#endif

/* 仅加速宿主功能模型的 group-128 点积，输出保持精确 INT32 部分和。
 * 宿主 SIMD 不参与 NPU 周期估算，也不代表物理 PE 数量。 */
static inline void npu_host_packed_w4_mac(
    const uint8_t *activation, const uint8_t *weights,
    const int8_t zero_points[16], uint32_t columns, int32_t partials[16])
{
    uint32_t inner;
    uint32_t lane;

#if defined(__AVX2__) && !defined(NPU_DISABLE_HOST_SIMD)
    if (columns == 16u) {
        __m256i low_sum = _mm256_setzero_si256();
        __m256i high_sum = _mm256_setzero_si256();
        const __m128i mask = _mm_set1_epi8(15);
        const __m128i sign = _mm_set1_epi8(8);
        __m128i zero;
        memcpy(&zero, zero_points, sizeof(zero));
        for (inner = 0u; inner < 128u; inner += 8u) {
            __m256i small_sum = _mm256_setzero_si256();
            uint32_t step;
            for (step = 0u; step < 8u; step++) {
                __m128i packed = _mm_loadl_epi64(
                    (const __m128i *)(const void *)(weights + (inner + step) * 8u));
                __m128i low = _mm_and_si128(packed, mask);
                __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
                __m128i signed_weights = _mm_sub_epi8(
                    _mm_xor_si128(_mm_unpacklo_epi8(low, high), sign), sign);
                __m256i centered = _mm256_cvtepi8_epi16(
                    _mm_sub_epi8(signed_weights, zero));
                uint8_t raw = activation[inner + step];
                int16_t a = raw < 128u ? (int16_t)raw : (int16_t)((int)raw - 256);
                small_sum = _mm256_add_epi16(small_sum,
                    _mm256_mullo_epi16(centered, _mm256_set1_epi16(a)));
            }
            /* |a|<=128、|w-z|<=15，八项最大绝对值15360，INT16 不溢出。
             * 每八项扩展为 INT32 后再合并，整组128项最大245760。 */
            low_sum = _mm256_add_epi32(low_sum, _mm256_cvtepi16_epi32(
                _mm256_castsi256_si128(small_sum)));
            high_sum = _mm256_add_epi32(high_sum, _mm256_cvtepi16_epi32(
                _mm256_extracti128_si256(small_sum, 1)));
        }
        memcpy(partials, &low_sum, sizeof(low_sum));
        memcpy(partials + 8u, &high_sum, sizeof(high_sum));
        return;
    }
#endif
    /* 非 AVX2 主机、尾列及对照构建使用同一整数合同的标量实现。 */
    for (lane = 0u; lane < columns; lane++) partials[lane] = 0;
    for (inner = 0u; inner < 128u; inner++) {
        int32_t a = activation[inner] < 128u ? activation[inner] :
            (int32_t)activation[inner] - 256;
        for (lane = 0u; lane < columns; lane++) {
            uint8_t packed = weights[inner * 8u + lane / 2u];
            uint8_t code = (lane & 1u) ? packed >> 4u : packed & 15u;
            int32_t w = code < 8u ? code : (int32_t)code - 16;
            partials[lane] += a * (w - zero_points[lane]);
        }
    }
}

#endif
