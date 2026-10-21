/* CPU integer and CModel reference for the stream tile arithmetic component.
 * N=32 is formed from two existing Direct N=16 tasks. This does not introduce
 * a new native N=32 ISA or claim that the production core uses this component.
 */
#include "npu_cmodel.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static uint8_t l1[NPU_REF_L1_BYTES],ddr[1024*1024];
static npu_model_t model;
enum {ROWS=16,COLUMNS=32,GROUPS=12,STEPS=16,A_BASE=0x10000,B_BASE=0x20000,C_BASE=0x30000};
static int activation(int index,int row,int k,int mode) {
    int value=(index*17+row*13+k*7)%251-125;
    return mode==2 ? value*131 : value;
}
static int weight(int index,int column,int k,int mode) {
    int value=(index*19+column*11+k*5)%15-7;
    return mode==2 ? value*257 : mode==1 ? value*13 : value;
}
static npu_tensor_t tensor(npu_dtype_t dtype,uint64_t address,uint64_t bytes) {
    npu_tensor_t result={0};
    result.space=NPU_SPACE_L1;result.dtype=dtype;
    result.addr=address;result.region_bytes=bytes;
    return result;
}
static uint32_t read_le32(unsigned offset) {
    return (uint32_t)l1[offset]|((uint32_t)l1[offset+1]<<8)|
        ((uint32_t)l1[offset+2]<<16)|((uint32_t)l1[offset+3]<<24);
}
int main(int argc,char **argv) {
    npu_config_t config;
    FILE *output;
    unsigned checks=0;
    if(argc!=2) {fprintf(stderr,"usage: %s OUTPUT_HEX\n",argv[0]);return 2;}
    output=fopen(argv[1],"w");if(!output)return 2;
    npu_config_reference(&config);
    if(npu_model_init(&model,&config,l1,sizeof(l1),ddr,sizeof(ddr))!=NPU_STATUS_SUCCESS)return 2;
    for(int mode=0;mode<3;mode++)for(int group=0;group<GROUPS;group++) {
        int32_t group_results[ROWS][COLUMNS];
        int lanes=mode==2 ? 1 : mode==1 ? 4 : 8;
        for(int block=0;block<2;block++) {
            npu_matrix_desc_t desc={0};uint64_t progress=0;
            memset(l1+A_BASE,0,STEPS*128);
            memset(l1+B_BASE,0,STEPS*64);
            memset(l1+C_BASE,0,1024);
            for(int step=0;step<STEPS;step++) {
                int index=group*STEPS+step;
                for(int row=0;row<ROWS;row++)for(int k=0;k<lanes;k++) {
                    uint16_t value=(uint16_t)activation(index,row,k,mode);
                    unsigned offset=A_BASE+(unsigned)step*128u+(unsigned)row*8u+(mode==2 ? 0u : (unsigned)k);
                    l1[offset]=(uint8_t)value;
                    if(mode==2)l1[offset+1]=(uint8_t)(value>>8);
                }
                for(int col=0;col<16;col++)for(int k=0;k<lanes;k++) {
                    int column=block*16+col;
                    uint16_t value=(uint16_t)weight(index,column,k,mode);
                    unsigned offset;
                    if(mode==0) {
                        offset=B_BASE+(unsigned)step*64u+(unsigned)k*8u+(unsigned)col/2u;
                        unsigned shift=(unsigned)(col&1)*4u;
                        l1[offset]=(uint8_t)((l1[offset]&~(15u<<shift))|((value&15u)<<shift));
                    } else if(mode==1) {
                        offset=B_BASE+(unsigned)step*64u+(unsigned)k*16u+(unsigned)col;
                        l1[offset]=(uint8_t)value;
                    } else {
                        offset=B_BASE+(unsigned)step*32u+(unsigned)col*2u;
                        l1[offset]=(uint8_t)value;l1[offset+1]=(uint8_t)(value>>8);
                    }
                }
            }
            desc.m=ROWS;desc.n=16;desc.k=(unsigned)(STEPS*lanes);desc.batch_count=1;
            desc.a=tensor(mode==2 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8,A_BASE,STEPS*128);
            desc.b=tensor(mode==0 ? NPU_DTYPE_INT4 : mode==1 ? NPU_DTYPE_INT8 : NPU_DTYPE_INT16,B_BASE,STEPS*64);
            desc.c=tensor(NPU_DTYPE_INT32,C_BASE,1024);
            desc.b_tiled=1;desc.direct_panel_layout=1;desc.direct_b_int4=mode==0;desc.final_output=1;
            desc.round_mode=NPU_ROUND_NEAREST_EVEN;desc.overflow_mode=NPU_OVERFLOW_WRAP;
            npu_status_t status=npu_matrix_execute(&model,NPU_MATRIX_DIRECT_GEMM,&desc,&progress);
            if(status!=NPU_STATUS_SUCCESS || progress!=ROWS*16u) {
                fprintf(stderr,"CModel execute mode=%d group=%d block=%d status=%d progress=%" PRIu64 "\n",mode,group,block,(int)status,progress);return 1;
            }
            for(int row=0;row<ROWS;row++)for(int col=0;col<16;col++) {
                int32_t actual=(int32_t)read_le32(C_BASE+(unsigned)(col/2)*128u+(unsigned)row*8u+(unsigned)(col%2)*4u);
                int64_t expected=0;
                for(int step=0;step<STEPS;step++)for(int k=0;k<lanes;k++)
                    expected+=(int64_t)activation(group*STEPS+step,row,k,mode)*weight(group*STEPS+step,block*16+col,k,mode);
                if(actual!=expected) {
                    fprintf(stderr,"CModel mismatch mode=%d group=%d row=%d col=%d actual=%d expected=%" PRId64 "\n",mode,group,row,block*16+col,actual,expected);return 1;
                }
                group_results[row][block*16+col]=actual;checks++;
            }
        }
        for(int row=0;row<ROWS;row++)for(int col=0;col<COLUMNS;col++)
            fprintf(output,"%012" PRIx64 "\n",(uint64_t)(int64_t)group_results[row][col]&UINT64_C(0xffffffffffff));
    }
    if(fclose(output)!=0)return 2;
    printf("STREAM_TILE_CPU_CMODEL_PASS checks=%u native_32_column_isa=0\n",checks);
    return 0;
}
