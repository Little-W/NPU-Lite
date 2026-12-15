#include "test_util.h"
#include "npu_inline.h"
#include <string.h>

static npu_model_t model;
static uint8_t l1[4096],ddr[8];
static void put16(uint32_t item,int32_t value)
{
    uint32_t addr=0x400u+(item/16u)*64u+(item%16u)*2u;
    l1[addr]=(uint8_t)value;l1[addr+1u]=(uint8_t)((uint32_t)value>>8u);
}
static npu_cmd_t command(uint32_t length,uint32_t role,npu_dtype_t dtype)
{
    npu_cmd_t cmd={0};
    cmd.command_id=0x321u;cmd.engine=NPU_ENGINE_COMPLEX;cmd.opcode=NPU_COMPLEX_ARGMAX;
    cmd.wait_event[0]=npu_event_none();cmd.wait_event[1]=npu_event_none();
    cmd.signal_event=npu_event_none();cmd.inline_format=1u;cmd.inline_dtype=dtype;
    cmd.inline_payload_hi=0x40u;
    cmd.inline_payload_lo=((uint64_t)0x90u<<32u)|((uint64_t)(length-1u)<<19u)|
        ((uint64_t)role<<14u)|(1u<<12u);
    return cmd;
}
static int run(uint32_t length,uint32_t role,uint32_t expected)
{
    npu_wire_limits_t limits;
    npu_task_request_t request;
    npu_wire_meta_t meta;
    npu_cmd_t cmd=command(length,role,NPU_DTYPE_INT16);
    uint64_t progress,low,high;
    uint8_t wire[16];
    uint32_t item,result;
    npu_wire_limits_reference(&limits);limits.l1_bytes=sizeof(l1);
    npu_cmd_encode(&cmd,&low,&high);
    for(item=0;item<8u;item++){wire[item]=(uint8_t)(low>>(item*8u));wire[item+8u]=(uint8_t)(high>>(item*8u));}
    TEST_CHECK_STATUS(npu_wire_decode_task(wire,sizeof(wire),0,0,&limits,&request,&meta),NPU_STATUS_SUCCESS);
    TEST_CHECK(request.desc.complex.src0.dtype==NPU_DTYPE_INT16&&request.desc.complex.matrix_tiled_c_input==1u);
    TEST_CHECK_STATUS(npu_complex_execute(&model,NPU_COMPLEX_ARGMAX,&request.desc.complex,&progress),NPU_STATUS_SUCCESS);
    if(role==NPU_COMPLEX_SLICE_REDUCE0_PARTIAL) TEST_CHECK(progress==0u);
    else {memcpy(&result,l1+0x900u,sizeof(result));TEST_CHECK(progress==1u&&result==expected);}
    return 0;
}
int test_tiled_argmax(void)
{
    npu_config_t config;
    const uint32_t lengths[]={1u,3u,4u,15u,16u,17u,37u,255u,256u};
    uint32_t shape,item;
    int line;
    npu_config_reference(&config);config.l1_bytes=sizeof(l1);
    TEST_CHECK_STATUS(npu_model_init(&model,&config,l1,sizeof(l1),ddr,sizeof(ddr)),NPU_STATUS_SUCCESS);
    for(shape=0;shape<sizeof(lengths)/sizeof(lengths[0]);shape++) {
        memset(l1+0x400u,0x7f,1024u);
        for(item=0;item<lengths[shape];item++) put16(item,-30000+(int32_t)item);
        put16(lengths[shape]-1u,30001);
        line=run(lengths[shape],0u,lengths[shape]-1u);if(line)return line;
    }
    memset(l1+0x400u,0x7f,1024u);
    for(item=0;item<256u;item++) put16(item,-30000);
    put16(255u,30000);line=run(256u,1u,0u);if(line)return line;
    for(item=0;item<37u;item++) put16(item,-30000);
    put16(20u,30001);put16(36u,30001);line=run(37u,2u,276u);if(line)return line;
    {
        npu_wire_limits_t limits;
        npu_task_request_t request;
        npu_wire_meta_t meta;
        npu_cmd_t cmd=command(1u,2u,NPU_DTYPE_INT8);
        uint64_t progress;
        put16(0u,30000);line=run(1u,1u,0u);if(line)return line;
        npu_wire_limits_reference(&limits);limits.l1_bytes=sizeof(l1);
        TEST_CHECK_STATUS(npu_inline_decode_task(&cmd,&limits,&request,&meta),NPU_STATUS_SUCCESS);
        TEST_CHECK_STATUS(npu_complex_execute(&model,NPU_COMPLEX_ARGMAX,&request.desc.complex,&progress),NPU_STATUS_BAD_DESC);
        put16(0u,-32768);line=run(1u,2u,0u);if(line)return line;
    }
    {
        npu_wire_limits_t limits;
        npu_task_request_t request;
        npu_wire_meta_t meta;
        npu_cmd_t cmd=command(16u,0u,NPU_DTYPE_INT16);
        npu_wire_limits_reference(&limits);limits.l1_bytes=sizeof(l1);
        cmd.inline_payload_hi=0xffu;
        TEST_CHECK_STATUS(npu_inline_decode_task(&cmd,&limits,&request,&meta),NPU_STATUS_ADDR_FAULT);
    }
    return 0;
}
