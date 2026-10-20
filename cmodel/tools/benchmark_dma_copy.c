#define _POSIX_C_SOURCE 200809L
#include "npu_cmodel.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* 比较功能仿真的宿主时间；不把此处的 memcpy 速度解释为硬件带宽。 */
int main(void)
{
    const uint32_t bytes = 256u * 1024u;
    const uint32_t iterations = 128u;
    npu_model_t *model = (npu_model_t *)calloc(1u, sizeof(*model));
    uint8_t *l1 = (uint8_t *)malloc(NPU_REF_L1_BYTES);
    uint8_t *ddr = (uint8_t *)malloc(bytes);
    npu_config_t config;
    npu_dma_desc_t desc;
    uint32_t index;
    const npu_dtype_t dtypes[] = {
        NPU_DTYPE_INT8, NPU_DTYPE_INT16, NPU_DTYPE_INT32
    };
    size_t dtype_index;

    if (model == NULL || l1 == NULL || ddr == NULL) return 1;
    for (index = 0u; index < bytes; index++) {
        ddr[index] = (uint8_t)((index * 19u + index / 257u) ^ 0xb5u);
    }
    for (dtype_index = 0u; dtype_index < sizeof(dtypes) / sizeof(dtypes[0]);
         dtype_index++) {
        npu_dtype_t dtype = dtypes[dtype_index];
        uint32_t element_bytes = dtype == NPU_DTYPE_INT8 ? 1u :
            dtype == NPU_DTYPE_INT16 ? 2u : 4u;
        struct timespec start;
        struct timespec finish;
        uint64_t progress = 0u;
        uint32_t checksum = UINT32_C(2166136261);
        double seconds;

        npu_config_reference(&config);
        if (npu_model_init(model, &config, l1, NPU_REF_L1_BYTES,
                           ddr, bytes) != NPU_STATUS_SUCCESS) return 2;
        memset(l1, 0xa5, NPU_REF_L1_BYTES);
        memset(&desc, 0, sizeof(desc));
        desc.rank = 1u;
        desc.shape[0] = bytes / element_bytes;
        desc.src_space = NPU_SPACE_DDR;
        desc.dst_space = NPU_SPACE_L1;
        desc.src_dtype = (npu_dtype_t)dtype;
        desc.dst_dtype = (npu_dtype_t)dtype;
        desc.convert_mode = NPU_DMA_CONVERT_NONE;
        desc.src_region_bytes = bytes;
        desc.dst_region_bytes = bytes;
        desc.burst_beats = NPU_REF_DMA_MAX_BURST_BEATS;
        desc.max_outstanding = NPU_REF_DMA_OUTSTANDING;
        if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) return 3;
        for (index = 0u; index < iterations; index++) {
            if (npu_dma_execute(model, NPU_DMA_COPY_1D, &desc, &progress) !=
                    NPU_STATUS_SUCCESS || progress != bytes) return 4;
        }
        if (clock_gettime(CLOCK_MONOTONIC, &finish) != 0) return 3;
        seconds = (double)(finish.tv_sec - start.tv_sec) +
            (double)(finish.tv_nsec - start.tv_nsec) * 1e-9;
        if (memcmp(l1, ddr, bytes) != 0 || l1[bytes] != 0xa5u ||
            model->perf.dma_read_bytes != (uint64_t)bytes * iterations ||
            model->perf.dma_write_bytes != 0u) return 5;
        for (index = 0u; index < bytes; index++) {
            checksum = (checksum ^ l1[index]) * UINT32_C(16777619);
        }
        printf("{\"dtype\":%d,\"copied_bytes\":%llu,\"checksum\":%u,"
               "\"host_seconds\":%.9f,\"simulated_cycle\":%llu}\n",
               dtype, (unsigned long long)bytes * iterations, checksum,
               seconds, (unsigned long long)model->cycle);
    }
    free(ddr);
    free(l1);
    free(model);
    return 0;
}
