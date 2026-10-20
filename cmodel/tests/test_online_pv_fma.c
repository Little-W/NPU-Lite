#include "test_util.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static uint8_t pv_l1[4096];
static uint8_t pv_ddr[8];
static npu_model_t pv_model;

typedef union { float value; uint32_t bits; } pv_float_t;

static void pv_store(uint32_t address, uint32_t bits)
{
    uint32_t byte;
    for (byte = 0u; byte < 4u; byte++)
        pv_l1[address + byte] = (uint8_t)(bits >> (byte * 8u));
}

static uint32_t pv_load(uint32_t address)
{
    return (uint32_t)pv_l1[address] | ((uint32_t)pv_l1[address + 1u] << 8u) |
        ((uint32_t)pv_l1[address + 2u] << 16u) | ((uint32_t)pv_l1[address + 3u] << 24u);
}

int test_online_pv_fma(void)
{
    npu_config_t config;
    npu_complex_desc_t desc = {0};
    pv_float_t weight, value, product, accumulator, expected;
    uint64_t progress = 0u;
    uint32_t lane;
    uint32_t index;
    uint32_t combined[66];
    const uint32_t scores[4] = {0u, UINT32_C(0xbe800000),
                               UINT32_C(0xbf400000), 0u};
    npu_config_reference(&config);
    config.l1_bytes = sizeof(pv_l1);
    TEST_CHECK_STATUS(npu_model_init(&pv_model, &config, pv_l1, sizeof(pv_l1),
                                   pv_ddr, sizeof(pv_ddr)), NPU_STATUS_SUCCESS);
    (void)memset(pv_l1, 0, sizeof(pv_l1));
    desc.rows = 1u;
    desc.length = 2u;
    desc.valid_length = 1u;
    desc.function = NPU_FUNC_ONLINE_SOFTMAX_PV;
    desc.round_mode = NPU_ROUND_NEAREST_EVEN;
    desc.overflow_mode = NPU_OVERFLOW_SATURATE;
    desc.scale_mode = NPU_SCALE_NONE;
    desc.stats_mode = NPU_ONLINE_SOFTMAX_PV_UPDATE;
    desc.src0 = (npu_tensor_t){NPU_SPACE_L1, NPU_DTYPE_INT32, 0u, 8u, 8u, 4u, 0u};
    desc.src1 = (npu_tensor_t){NPU_SPACE_L1, NPU_DTYPE_INT32, 0x100u, 512u, 256u, 4u, 0u};
    desc.dst = (npu_tensor_t){NPU_SPACE_L1, NPU_DTYPE_INT32, 0x400u,
                             NPU_ONLINE_SOFTMAX_PV_STATE_BYTES, 4u, 4u, 0u};
    pv_store(0u, UINT32_C(0xbe800000)); /* -0.25 */
    pv_store(4u, UINT32_C(0x7fc00000)); /* ignored padded score */
    pv_store(0x400u, NPU_ONLINE_SOFTMAX_PV_STATE_MAGIC);
    pv_store(0x408u, 0u); /* retained max=0 */
    pv_store(0x40cu, UINT32_C(0x3f800000));
    weight.value = npu_exp_approx(-0.25f);
    for (lane = 0u; lane < 64u; lane++) {
        volatile float rounded_product;
        value.bits = UINT32_C(0x3f800001) + lane % 7u;
        rounded_product = weight.value * value.value;
        product.value = rounded_product;
        accumulator.value = -product.value;
        expected.value = fmaf(weight.value, value.value, accumulator.value);
        TEST_CHECK(expected.value != 0.0f); /* separate MUL+ADD would give zero */
        pv_store(0x100u + lane * 4u, value.bits);
        pv_store(0x200u + lane * 4u, UINT32_C(0x7fc00000));
        pv_store(0x410u + lane * 4u, accumulator.bits);
    }
    TEST_CHECK_STATUS(npu_complex_execute(&pv_model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                                         &desc, &progress), NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 66u);
    for (lane = 0u; lane < 64u; lane++) {
        volatile float rounded_product;
        value.bits = UINT32_C(0x3f800001) + lane % 7u;
        rounded_product = weight.value * value.value;
        expected.value = fmaf(weight.value, value.value, -rounded_product);
        TEST_CHECK(pv_load(0x410u + lane * 4u) == expected.bits);
    }
    value.bits = UINT32_C(0x3f800001);
    product.value = weight.value * value.value;
    expected.value = fmaf(weight.value, value.value, -product.value);
    (void)printf("PV_FMA_ORACLE weight=%08x value=%08x old=%08x result=%08x\n",
                 weight.bits, value.bits, product.bits ^ UINT32_C(0x80000000), expected.bits);

    /* INIT must ignore the preceding numerator, including invalid bank payloads. */
    desc.stats_mode = NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE;
    progress = 0u;
    TEST_CHECK_STATUS(npu_complex_execute(&pv_model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                                         &desc, &progress), NPU_STATUS_SUCCESS);
    for (lane = 0u; lane < 64u; lane++)
        TEST_CHECK(pv_load(0x410u + lane * 4u) == UINT32_C(0x3f800001) + lane % 7u);

    /* A higher chunk maximum first rescales retained state, then uses FMA. */
    desc.stats_mode = NPU_ONLINE_SOFTMAX_PV_UPDATE;
    pv_store(0u, UINT32_C(0x3f000000)); /* new max=+0.5 */
    weight.value = npu_exp_approx(-0.75f);
    progress = 0u;
    TEST_CHECK_STATUS(npu_complex_execute(&pv_model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                                         &desc, &progress), NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 66u);
    TEST_CHECK(pv_load(0x408u) == UINT32_C(0x3f000000));
    for (lane = 0u; lane < 64u; lane++) {
        volatile float rescaled;
        value.bits = UINT32_C(0x3f800001) + lane % 7u;
        rescaled = value.value * weight.value;
        expected.value = fmaf(1.0f, value.value, rescaled);
        TEST_CHECK(pv_load(0x410u + lane * 4u) == expected.bits);
    }

    /* With a fixed maximum, full and split updates have identical arithmetic
     * order. No general bit-equality claim is made for changed maxima. */
    desc.dst.addr = 0x800u;
    desc.length = 4u;
    desc.valid_length = 4u;
    desc.src0.region_bytes = 16u;
    desc.src0.row_stride_bytes = 16u;
    desc.src1.region_bytes = 1024u;
    desc.stats_mode = NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE;
    for (index = 0u; index < 4u; index++) {
        pv_store(index * 4u, scores[index]);
        for (lane = 0u; lane < 64u; lane++)
            pv_store(0x100u + index * 256u + lane * 4u,
                     UINT32_C(0x3f800001) + index * 19u + lane % 7u);
    }
    progress = 0u;
    TEST_CHECK_STATUS(npu_complex_execute(&pv_model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                                         &desc, &progress), NPU_STATUS_SUCCESS);
    TEST_CHECK(progress == 264u);
    for (lane = 0u; lane < 66u; lane++)
        combined[lane] = pv_load(0x808u + lane * 4u);
    desc.length = 1u;
    desc.valid_length = 1u;
    desc.src0.row_stride_bytes = 8u;
    for (index = 0u; index < 4u; index++) {
        desc.stats_mode = index == 0u ? NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE :
                                       NPU_ONLINE_SOFTMAX_PV_UPDATE;
        desc.src0.addr = index * 4u;
        desc.src1.addr = 0x100u + index * 256u;
        desc.src1.region_bytes = 256u;
        progress = 0u;
        TEST_CHECK_STATUS(npu_complex_execute(&pv_model, NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                                             &desc, &progress), NPU_STATUS_SUCCESS);
        TEST_CHECK(progress == 66u);
    }
    for (lane = 0u; lane < 66u; lane++)
        TEST_CHECK(pv_load(0x808u + lane * 4u) == combined[lane]);
    (void)printf("PV_FMA_RESCALE_AND_FIXED_MAX_SLICE_PASS\n");
    return 0;
}

#ifdef NPU_ONLINE_PV_FMA_STANDALONE
int main(void)
{
    int line = test_online_pv_fma();
    if (line != 0) (void)printf("online PV FMA failed at line %d\n", line);
    return line != 0;
}
#endif
