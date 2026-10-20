#include "test_util.h"
#include <limits.h>
#include <string.h>

static npu_model_t model;
static uint8_t l1[4096],ddr[8];

static void put16(uint32_t offset,int32_t value)
{
    l1[offset]=(uint8_t)value;l1[offset+1u]=(uint8_t)((uint32_t)value>>8u);
}
static int32_t get16(uint32_t offset)
{
    uint32_t value=(uint32_t)l1[offset]|(uint32_t)l1[offset+1u]<<8u;
    return value>=32768u?(int32_t)value-65536:(int32_t)value;
}
/* Independent division/remainder reference; does not call the Q15 runtime helper. */
static int32_t oracle(int64_t value,uint32_t *saturations)
{
    uint64_t magnitude=value<0?(uint64_t)(-value):(uint64_t)value;
    uint64_t quotient=magnitude/32768u,remainder=magnitude%32768u;
    int64_t rounded;
    if(remainder>16384u||(remainder==16384u&&quotient%2u!=0u)) quotient++;
    rounded=value<0?-(int64_t)quotient:(int64_t)quotient;
    if(rounded<INT16_MIN||rounded>INT16_MAX) {
        (*saturations)++;
        return rounded<INT16_MIN?INT16_MIN:INT16_MAX;
    }
    return (int32_t)rounded;
}
int test_rope_numeric(void)
{
    npu_config_t config;
    npu_complex_desc_t desc={0};
    uint32_t seed=43u,expected_count=0u,index,lane;
    uint64_t progress;
    const int32_t special[][4]={
        {32767,-32768,23170,23170},{-32768,32767,23170,23170},
        {32767,32767,32767,32767},{-32768,-32768,-32768,-32768},
        {-32768,1,-32768,16384},{-32768,1,-32767,16384},{-32768,3,32767,16384}
    };
    npu_config_reference(&config);config.l1_bytes=sizeof(l1);
    TEST_CHECK_STATUS(npu_model_init(&model,&config,l1,sizeof(l1),ddr,sizeof(ddr)),NPU_STATUS_SUCCESS);
    model.numeric_command_id=0x1a3u;
    desc.rows=1u;desc.length=2u;desc.valid_length=2u;desc.function=NPU_FUNC_ROPE;
    desc.round_mode=NPU_ROUND_NEAREST_EVEN;desc.overflow_mode=NPU_OVERFLOW_SATURATE;
    desc.src0=(npu_tensor_t){NPU_SPACE_L1,NPU_DTYPE_INT16,0u,4u,4u,2u,0u};
    desc.src1=(npu_tensor_t){NPU_SPACE_L1,NPU_DTYPE_INT16,0x100u,4u,4u,2u,0u};
    desc.dst=(npu_tensor_t){NPU_SPACE_L1,NPU_DTYPE_INT16,0x200u,4u,4u,2u,0u};
    l1[0x204u]=0x5au;
    for(index=0;index<2567u;index++) {
        int32_t value[4],expected[2];
        uint32_t before=expected_count;
        for(lane=0;lane<4u;lane++) {
            seed=seed*1664525u+1013904223u;
            value[lane]=index<7u?special[index][lane]:(int32_t)(seed>>16u)-32768;
        }
        if(index>=2055u) { /* A spare input bit bounds any signed Q1.15 rotation. */
            value[0]/=2;value[1]/=2;
            if(value[0]==-16384) value[0]=-16383;
            if(value[1]==-16384) value[1]=-16383;
        }
        put16(0u,value[0]);put16(2u,value[1]);put16(0x100u,value[2]);put16(0x102u,value[3]);
        expected[0]=oracle((int64_t)value[0]*value[2]-(int64_t)value[1]*value[3],&expected_count);
        expected[1]=oracle((int64_t)value[1]*value[2]+(int64_t)value[0]*value[3],&expected_count);
        if(index>=2055u) TEST_CHECK(expected_count==before);
        TEST_CHECK_STATUS(npu_complex_execute(&model,NPU_COMPLEX_ROPE,&desc,&progress),NPU_STATUS_SUCCESS);
        TEST_CHECK(progress==2u&&get16(0x200u)==expected[0]&&get16(0x202u)==expected[1]);
        TEST_CHECK(model.numeric.count[0]==expected_count&&model.perf.int_saturate_count==expected_count);
        TEST_CHECK(model.numeric.count[1]==0u&&model.numeric.count[2]==0u);
        TEST_CHECK(l1[0x204u]==0x5au);
    }
    TEST_CHECK(expected_count>0u&&model.numeric.status==NPU_NUMERIC_SATURATION);
    TEST_CHECK(model.numeric.first_command[0]==0x41a3u);
    npu_numeric_clear(&model.numeric,NPU_NUMERIC_SATURATION);
    TEST_CHECK(model.numeric.status==0u&&model.numeric.count[0]==0u);
    model.numeric_command_id=0x7b4u;
    put16(0u,-32768);put16(2u,1);put16(0x100u,-32768);put16(0x102u,16384);
    TEST_CHECK_STATUS(npu_complex_execute(&model,NPU_COMPLEX_ROPE,&desc,&progress),NPU_STATUS_SUCCESS);
    TEST_CHECK(model.numeric.count[0]==1u&&model.numeric.first_command[0]==0x47b4u);
    { /* Compiled unit-circle headroom, in-place REQUANT -> real RoPE. */
        const npu_qrequant_params_t params={
            .magic=NPU_QREQUANT_PARAMS_MAGIC,
            .output_multiplier=23169*65536,.output_shift=0,
            .activation_min=-32768,.activation_max=32767
        };
        npu_complex_desc_t requant=desc;
        requant.function=NPU_FUNC_REQUANTIZE;requant.src1=(npu_tensor_t){0};
        requant.quantized_requant=1u;
        requant.dst=requant.src0;requant.quant_params_addr=0x300u;
        memcpy(l1+0x300u,&params,sizeof(params));
        put16(0u,32767);put16(2u,-32768);
        put16(0x100u,23170);put16(0x102u,23170);
        npu_numeric_clear(&model.numeric,NPU_NUMERIC_SATURATION);
        TEST_CHECK_STATUS(npu_complex_execute(&model,NPU_COMPLEX_REQUANTIZE,&requant,&progress),NPU_STATUS_SUCCESS);
        TEST_CHECK(get16(0u)==23168&&get16(2u)==-23169);
        TEST_CHECK_STATUS(npu_complex_execute(&model,NPU_COMPLEX_ROPE,&desc,&progress),NPU_STATUS_SUCCESS);
        TEST_CHECK(model.numeric.status==0u&&model.numeric.count[0]==0u);
        TEST_CHECK(get16(0x200u)==32765&&get16(0x202u)==-1);
    }
    return 0;
}
#ifdef NPU_ROPE_NUMERIC_STANDALONE
int main(void) { return test_rope_numeric()!=0; }
#endif
