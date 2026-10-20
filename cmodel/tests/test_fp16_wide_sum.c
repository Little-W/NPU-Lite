#include "test_util.h"
#include "npu_inline.h"
#include <string.h>

static uint8_t wide_l1[4096];
static uint8_t wide_ddr[8];
static npu_model_t wide_model;

static void wide_put16(uint32_t address, uint16_t value)
{
    wide_l1[address] = (uint8_t)value;
    wide_l1[address + 1u] = (uint8_t)(value >> 8u);
}
static uint32_t wide_get32(uint32_t address)
{
    return (uint32_t)wide_l1[address] | (uint32_t)wide_l1[address+1u] << 8u |
        (uint32_t)wide_l1[address+2u] << 16u | (uint32_t)wide_l1[address+3u] << 24u;
}

int test_fp16_wide_sum(void)
{
    npu_config_t config;
    npu_complex_desc_t desc = {0};
    uint64_t progress;
    uint32_t lane, slice;
    npu_config_reference(&config);
    config.l1_bytes = sizeof(wide_l1);
    TEST_CHECK_STATUS(npu_model_init(&wide_model, &config, wide_l1, sizeof(wide_l1),
                                   wide_ddr, sizeof(wide_ddr)), NPU_STATUS_SUCCESS);
    (void)memset(wide_l1, 0, sizeof(wide_l1));
    desc.rows=1u; desc.length=256u; desc.valid_length=256u;
    desc.function=NPU_FUNC_FP32_SUM;
    desc.round_mode=NPU_ROUND_NEAREST_EVEN; desc.overflow_mode=NPU_OVERFLOW_SATURATE;
    desc.src0=(npu_tensor_t){NPU_SPACE_L1,NPU_DTYPE_INT16,0u,512u,512u,2u,0u};
    desc.dst=(npu_tensor_t){NPU_SPACE_L1,NPU_DTYPE_INT32,0x800u,8u,8u,4u,0u};
    wide_put16(0u, UINT16_C(0x7bff));
    wide_put16(2u, UINT16_C(0x3c00));
    wide_put16(4u, UINT16_C(0xfbff));
    wide_l1[0x804u]=0xa5u;
    progress=0;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    TEST_CHECK(progress==1u && wide_get32(0x800u)==UINT32_C(0x3f800000));
    TEST_CHECK(wide_l1[0x804u]==0xa5u);

    { /* Real cmd128 -> inline decoder -> functional engine. */
      npu_cmd_t cmd = {0};
      npu_wire_limits_t limits;
      npu_task_request_t request;
      npu_wire_meta_t meta;
      uint64_t low, high;
      uint8_t wire[16];
      npu_wire_limits_reference(&limits); limits.l1_bytes=sizeof(wide_l1);
      cmd.engine=NPU_ENGINE_COMPLEX;cmd.opcode=NPU_COMPLEX_FP32_SUM;
      cmd.inline_format=1u;cmd.inline_dtype=NPU_DTYPE_INT16;
      cmd.wait_event[0]=npu_event_none();cmd.wait_event[1]=npu_event_none();cmd.signal_event=npu_event_none();
      cmd.inline_payload_lo=(UINT64_C(0x80)<<32u)|(UINT64_C(255)<<19u)|(UINT64_C(1)<<13u);
      npu_cmd_encode(&cmd,&low,&high);
      for(lane=0;lane<8u;lane++) { wire[lane]=(uint8_t)(low>>(lane*8u));wire[lane+8u]=(uint8_t)(high>>(lane*8u)); }
      TEST_CHECK_STATUS(npu_wire_decode_task(wire,sizeof(wire),NULL,0u,&limits,&request,&meta),NPU_STATUS_SUCCESS);
      TEST_CHECK(request.desc.complex.src0.dtype==NPU_DTYPE_INT16&&request.desc.complex.dst.dtype==NPU_DTYPE_INT32);
      TEST_CHECK(meta.internal_fp32_enable==0u);
      progress=0;
      TEST_CHECK_STATUS(npu_complex_execute(&wide_model,request.cmd.opcode,&request.desc.complex,&progress),NPU_STATUS_SUCCESS);
      TEST_CHECK(wide_get32(0x800u)==UINT32_C(0x3f800000));
      cmd.inline_dtype=NPU_DTYPE_INT32;
      TEST_CHECK_STATUS(npu_inline_decode_task(&cmd,&limits,&request,&meta),NPU_STATUS_BAD_DESC);
    }

    { /* External descriptor must select the same numerical contract. */
      npu_cmd_t cmd = {0};
      npu_wire_limits_t limits;
      npu_task_request_t request;
      npu_wire_meta_t meta;
      uint8_t wire[256] = {0};
      const uint32_t offsets[] = {0x20u,0x38u,0x40u,0x44u,0x48u,0x4cu,0x50u,0x5cu};
      const uint32_t values[] = {0x800u,0x1083u,1u,256u,256u,NPU_FUNC_FP32_SUM,512u,8u};
      wire[0]=1u;wire[1]=(uint8_t)NPU_ENGINE_COMPLEX;wire[3]=1u;
      wire[0x9du]=(uint8_t)NPU_OVERFLOW_SATURATE;
      for(slice=0u;slice<sizeof(offsets)/sizeof(offsets[0]);slice++)
        for(lane=0u;lane<4u;lane++) wire[offsets[slice]+lane]=(uint8_t)(values[slice]>>(lane*8u));
      npu_wire_limits_reference(&limits);limits.l1_bytes=sizeof(wide_l1);
      cmd.engine=NPU_ENGINE_COMPLEX;cmd.opcode=NPU_COMPLEX_FP32_SUM;
      TEST_CHECK_STATUS(npu_wire_decode_descriptor(&cmd,wire,sizeof(wire),&limits,&request,&meta),NPU_STATUS_SUCCESS);
      TEST_CHECK(request.desc.complex.src0.dtype==NPU_DTYPE_INT16&&request.desc.complex.dst.dtype==NPU_DTYPE_INT32);
      TEST_CHECK(meta.internal_fp32_enable==0u);
      progress=0;
      TEST_CHECK_STATUS(npu_complex_execute(&wide_model,cmd.opcode,&request.desc.complex,&progress),NPU_STATUS_SUCCESS);
      TEST_CHECK(wide_get32(0x800u)==UINT32_C(0x3f800000));
      wire[0x38u]=0xc3u; /* Legacy FP16 containers still decode and retain narrow rounding. */
      TEST_CHECK_STATUS(npu_wire_decode_descriptor(&cmd,wire,sizeof(wire),&limits,&request,&meta),NPU_STATUS_SUCCESS);
      TEST_CHECK(request.desc.complex.src0.elem_stride_bytes==2u&&request.desc.complex.dst.elem_stride_bytes==2u);
      TEST_CHECK_STATUS(npu_complex_execute(&wide_model,cmd.opcode,&request.desc.complex,&progress),NPU_STATUS_SUCCESS);
      TEST_CHECK((wide_get32(0x800u)&0xffffu)==0u);
      wire[0x38u]=0x82u;wire[0x51u]=4u; /* Legacy FP32 input row is 1024 bytes. */
      TEST_CHECK_STATUS(npu_wire_decode_descriptor(&cmd,wire,sizeof(wire),&limits,&request,&meta),NPU_STATUS_SUCCESS);
      TEST_CHECK(request.desc.complex.src0.elem_stride_bytes==4u&&request.desc.complex.dst.elem_stride_bytes==4u);
      wire[0x38u]=0xc2u; /* FP32 -> FP16 SUM is not this instruction's wide mode. */
      TEST_CHECK_STATUS(npu_wire_decode_descriptor(&cmd,wire,sizeof(wire),&limits,&request,&meta),NPU_STATUS_BAD_DESC);
      wire[0x38u]=0x83u;wire[0x51u]=2u;
      wire[0x3au]=1u; /* Generic internal-FP32 mode is not a raw SUM descriptor. */
      TEST_CHECK_STATUS(npu_wire_decode_descriptor(&cmd,wire,sizeof(wire),&limits,&request,&meta),NPU_STATUS_BAD_DESC);
    }

    /* Tiny residual survives cancellation across three independent slices. */
    desc.length=1u;desc.valid_length=1u;desc.src0.row_stride_bytes=16u;
    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_PARTIAL;
    wide_put16(0u,UINT16_C(0x7bff));progress=0;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    wide_put16(0u,UINT16_C(0x0001));
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    wide_put16(0u,UINT16_C(0xfbff));desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_FINAL;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    TEST_CHECK(wide_get32(0x800u)==UINT32_C(0x33800000));

    /* Cross-slice state stays exact, not a rounded binary16/32 subtotal. */
    desc.length=256u;desc.valid_length=256u;desc.src0.row_stride_bytes=512u;
    for(lane=0;lane<256u;lane++) wide_put16(lane*2u,UINT16_C(0x7bff));
    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_PARTIAL;
    for(slice=0;slice<15u;slice++) {
        progress=0;
        TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
        TEST_CHECK(progress==0u && wide_get32(0x800u)==UINT32_C(0x33800000));
    }
    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_FINAL;
    progress=0;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    { union { float value; uint32_t bits; } expected;
      expected.value=65504.0f*4096.0f;
      TEST_CHECK(progress==1u && wide_get32(0x800u)==expected.bits); }
    progress=0;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_BAD_DESC);

    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_PARTIAL;
    for(slice=0;slice<16u;slice++)
        TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    desc.length=1u;desc.valid_length=1u;desc.src0.row_stride_bytes=16u;
    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_FINAL;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_BAD_SHAPE);
    TEST_CHECK(wide_model.cme_slice_active==0u);
    desc.length=256u;desc.valid_length=256u;desc.src0.row_stride_bytes=512u;
    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_PARTIAL;
    progress=0;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    desc.dst.dtype=NPU_DTYPE_INT16;desc.dst.elem_stride_bytes=2u;
    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_FINAL;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_BAD_DESC);
    TEST_CHECK(wide_model.cme_slice_active==0u);

    desc.dst.dtype=NPU_DTYPE_INT32;desc.dst.elem_stride_bytes=4u;
    desc.slice_role=NPU_COMPLEX_SLICE_SINGLE;
    wide_put16(0u,UINT16_C(0x7c00));wide_put16(2u,UINT16_C(0xfc00));
    progress=0;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    TEST_CHECK(wide_get32(0x800u)==UINT32_C(0x7fc00000));

    /* A failed scan must discard the exact subtotal, just like the RTL. */
    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_PARTIAL;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    desc.src0.addr=0xf00u;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_ADDR_FAULT);
    TEST_CHECK(wide_model.cme_slice_active==0u && wide_model.cme_slice_total_count==0u);
    desc.src0.addr=0u;desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_FINAL;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_BAD_DESC);
    desc.slice_role=NPU_COMPLEX_SLICE_SINGLE;

    /* FP16 and FP32 partials must share the same transaction identity. */
    desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_PARTIAL;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    desc.src0.dtype=NPU_DTYPE_INT32;desc.src0.elem_stride_bytes=4u;desc.src0.row_stride_bytes=1024u;
    desc.src0.region_bytes=1024u;desc.slice_role=NPU_COMPLEX_SLICE_REDUCE0_FINAL;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_BAD_DESC);
    desc.src0.dtype=NPU_DTYPE_INT16;desc.src0.elem_stride_bytes=2u;desc.src0.row_stride_bytes=512u;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_BAD_DESC);
    desc.slice_role=NPU_COMPLEX_SLICE_SINGLE;

    /* The padded NaN is not part of an odd-length row. */
    (void)memset(wide_l1,0,512u);
    wide_put16(0u,UINT16_C(0x3c00));wide_put16(6u,UINT16_C(0x7e00));
    desc.length=3u;desc.valid_length=3u;desc.src0.row_stride_bytes=16u;
    progress=0;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    TEST_CHECK(wide_get32(0x800u)==UINT32_C(0x3f800000));
    desc.rows=3u;desc.dst.region_bytes=24u;
    for(slice=0;slice<3u;slice++)
        for(lane=0;lane<3u;lane++) wide_put16(slice*16u+lane*2u,
            slice==0u?UINT16_C(0x3c00):slice==1u?UINT16_C(0x4000):UINT16_C(0x4200));
    progress=0;
    TEST_CHECK_STATUS(npu_complex_execute(&wide_model,NPU_COMPLEX_FP32_SUM,&desc,&progress),NPU_STATUS_SUCCESS);
    TEST_CHECK(progress==3u);
    for(slice=0;slice<3u;slice++) {
        union {float value;uint32_t bits;} expected;
        expected.value=(float)((slice+1u)*3u);
        TEST_CHECK(wide_get32(0x800u+slice*8u)==expected.bits);
    }
    return 0;
}

#ifdef NPU_FP16_WIDE_SUM_STANDALONE
int main(void) { return test_fp16_wide_sum()!=0; }
#endif
