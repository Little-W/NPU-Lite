/* 通过真实 cmd128 边界验证 SoC 包，独立 golden 包含逐行 scale 和原生多行 Direct。 */
#include "npu_cmodel.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static uint64_t u64(const uint8_t *p)
{
    return (uint64_t)u32(p) | (uint64_t)u32(p + 4) << 32;
}
int main(int argc, char **argv)
{
    FILE *stream;
    long size;
    uint8_t *ddr, *l1;
    uint64_t bases[8] = {0};
    npu_config_t config;
    npu_model_t model;
    if (argc != 2 || (stream = fopen(argv[1], "rb")) == NULL) return 2;
    if (fseek(stream, 0, SEEK_END) || (size = ftell(stream)) < 256 ||
        fseek(stream, 0, SEEK_SET)) return 2;
    ddr = malloc((size_t)size);
    l1 = calloc(1, 2u << 20);
    if (!ddr || !l1 || fread(ddr, 1, (size_t)size, stream) != (size_t)size) return 2;
    fclose(stream);
    if (memcmp(ddr, "Q25M4S1", 8) || u64(ddr + 52) != 0 ||
        u64(ddr + 60) != (uint64_t)size || !(u32(ddr + 16) & 8u)) return 2;
    uint32_t count = u32(ddr + 40), rows = u32(ddr + 48);
    uint64_t commands = u64(ddr + 148), output = u64(ddr + 132);
    uint64_t bytes = u64(ddr + 140), scales = u64(ddr + 200);
    uint64_t golden = (commands + u64(ddr + 156) + 63u) & ~UINT64_C(63);
    if (!count || !rows || rows > 4 || count > 64 || commands + count * 16u > (uint64_t)size ||
        golden + bytes + rows * 4u > (uint64_t)size || output + bytes > (uint64_t)size ||
        scales + rows * 4u > (uint64_t)size) return 2;
    npu_config_reference(&config);
    config.l1_bytes = 2u << 20;
    config.matrix_physical_pes = 128;
    if (npu_model_init(&model, &config, l1, config.l1_bytes, ddr, (size_t)size) !=
        NPU_STATUS_SUCCESS || npu_model_set_global_address_config(
            &model, bases, 0, ((uint64_t)size - 8u) & ~UINT64_C(7)) != NPU_STATUS_SUCCESS) return 3;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *cmd = ddr + commands + i * 16u;
        if (npu_model_submit_wire(&model, u64(cmd), u64(cmd + 8)) != NPU_STATUS_SUCCESS) return 4;
    }
    if (npu_model_run(&model, UINT64_C(10000000)) != NPU_STATUS_SUCCESS) return 5;
    for (uint32_t i = 0; i < count; ++i) {
        npu_task_result_t result;
        const uint8_t *cmd = ddr + commands + i * 16u;
        uint16_t id = (uint16_t)((u64(cmd + 8) >> 48) & 1023u);
        if (npu_model_query(&model, id, 1, &result) != NPU_STATUS_SUCCESS || result.status) {
            fprintf(stderr, "PREFILL_CMODEL_TASK_FAIL index=%u status=%u\n", i, result.status);
            return 6;
        }
    }
    if (memcmp(ddr + output, ddr + golden, bytes) ||
        memcmp(ddr + scales, ddr + golden + bytes, rows * 4u)) {
        for (uint64_t i = 0; i < bytes; ++i) if (ddr[output + i] != ddr[golden + i]) {
            fprintf(stderr, "PREFILL_CMODEL_MISMATCH byte=%" PRIu64 " actual=%u expected=%u\n",
                    i, ddr[output + i], ddr[golden + i]); break;
        }
        return 7;
    }
    printf("PREFILL_CMODEL_PASS rows=%u commands=%u cycles=%" PRIu64
           " output_bytes=%" PRIu64 " scales=exact native_m4=exact\n", rows, count, model.cycle, bytes);
    free(l1);
    free(ddr);
    return 0;
}
