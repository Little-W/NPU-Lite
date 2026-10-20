#include "npu_cmodel.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"geometry check failed line=%d\n",__LINE__); return 1; } } while (0)
int main(void)
{
    npu_config_t config;
    npu_model_t *model = calloc(1, sizeof(*model));
    uint8_t *l1 = calloc(1, NPU_REF_L1_BYTES);
    uint8_t ddr[128];
    npu_dma_desc_t dma;
    npu_task_request_t req;
    uint64_t progress = 0, old_cycles, new_cycles;
    CHECK(model && l1);
    memset(ddr,0xa5,sizeof(ddr));
    npu_config_reference(&config);
    CHECK(config.l1_bytes == 2u*1024u*1024u);
    CHECK(config.matrix_physical_pes == 16u);
    CHECK(npu_model_init(model,&config,l1,config.l1_bytes,ddr,sizeof(ddr)) == NPU_STATUS_SUCCESS);
    memset(&dma,0,sizeof(dma));
    dma.burst_beats = config.dma_max_burst_beats;
    dma.max_outstanding = config.dma_outstanding;
    dma.rank = 1; dma.src_space = NPU_SPACE_DDR; dma.dst_space = NPU_SPACE_L1;
    dma.src_dtype = dma.dst_dtype = NPU_DTYPE_INT8;
    dma.src_region_bytes = dma.dst_region_bytes = 8;
    dma.shape[0] = 8; /* 内层步幅由 dtype 隐含，ABI 要求 stride[rank-1]=0。 */
    dma.dst_addr = 1024u*1024u;
    CHECK(npu_dma_execute(model,NPU_DMA_COPY_1D,&dma,&progress) == NPU_STATUS_SUCCESS);
    CHECK(memcmp(l1+dma.dst_addr,ddr,8) == 0);
    CHECK(l1[0] == 0);
    dma.dst_addr = config.l1_bytes - 8;
    CHECK(npu_dma_execute(model,NPU_DMA_COPY_1D,&dma,&progress) == NPU_STATUS_SUCCESS);
    CHECK(memcmp(l1+dma.dst_addr,ddr,8) == 0);
    dma.dst_addr = config.l1_bytes;
    CHECK(npu_dma_execute(model,NPU_DMA_COPY_1D,&dma,&progress) == NPU_STATUS_ADDR_FAULT);
    memset(&req,0,sizeof(req));
    req.cmd.engine = NPU_ENGINE_MATRIX; req.cmd.opcode = NPU_MATRIX_DIRECT_GEMM;
    req.cmd.inline_format = 1;
    req.desc.matrix.batch_count = 1;
    req.desc.matrix.m = 1; req.desc.matrix.n = 16; req.desc.matrix.k = 128;
    req.desc.matrix.a.dtype = NPU_DTYPE_INT8; req.desc.matrix.direct_b_int4 = 1;
    model->config.matrix_physical_pes = 4;
    old_cycles = npu_estimate_task_cycles(model,&req);
    model->config.matrix_physical_pes = 16;
    new_cycles = npu_estimate_task_cycles(model,&req);
    CHECK(old_cycles > new_cycles);
    printf("VU13P_GEOMETRY_CMODEL_PASS l1_bytes=%u pe=16 direct_estimate_4pe=%llu direct_estimate_16pe=%llu\n",
        config.l1_bytes,(unsigned long long)old_cycles,(unsigned long long)new_cycles);
    /* PE 扩展不得在估计器中虚增单 lane 的 FINAL 重量化吞吐。 */
    memset(&req,0,sizeof(req));
    req.cmd.engine = NPU_ENGINE_MATRIX;
    req.cmd.opcode = NPU_MATRIX_MQR4_GEMM;
    req.desc.matrix_mqr4.descriptor_version = NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE;
    req.desc.matrix_mqr4.n = 16;
    req.desc.matrix_mqr4.k = 128;
    req.desc.matrix_mqr4.tile_columns = 16;
    req.desc.matrix_mqr4.total_tiles = 1;
    req.desc.matrix_mqr4.phase = NPU_MATRIX_MQR4_PHASE_FINAL;
    model->config.matrix_physical_pes = 4;
    old_cycles = npu_estimate_task_cycles(model,&req);
    model->config.matrix_physical_pes = 16;
    new_cycles = npu_estimate_task_cycles(model,&req);
    CHECK(old_cycles == new_cycles);
    req.desc.matrix_mqr4.phase = NPU_MATRIX_MQR4_PHASE_ACCUM;
    model->config.matrix_physical_pes = 4;
    old_cycles = npu_estimate_task_cycles(model,&req);
    model->config.matrix_physical_pes = 16;
    new_cycles = npu_estimate_task_cycles(model,&req);
    CHECK(old_cycles > new_cycles);
    printf("VU13P_QUANT_GEOMETRY_PASS final_scale_lanes=1 accum_4pe=%llu accum_16pe=%llu\n",
        (unsigned long long)old_cycles,(unsigned long long)new_cycles);
    free(l1); free(model);
    return 0;
}
