#include "npu_cmodel.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L1_SIZE_BYTES (2u * 1024u * 1024u)
#define DDR_SIZE_BYTES (64u * 1024u)
#define MAX_REGIONS 16

typedef struct {
    uint32_t addr;
    uint32_t len;
} mem_region_t;

typedef struct {
    FILE *out;
    npu_model_t model;
    uint8_t *l1;
    uint8_t *ddr;
    uint32_t case_count;
} parity_gen_t;

static uint32_t f32_bits(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static void desc_put8(uint8_t desc[256], uint32_t off, uint8_t v) {
    desc[off] = v;
}

static void desc_put16(uint8_t desc[256], uint32_t off, uint16_t v) {
    desc[off + 0u] = (uint8_t)(v & 0xffu);
    desc[off + 1u] = (uint8_t)((v >> 8u) & 0xffu);
}

static void desc_put32(uint8_t desc[256], uint32_t off, uint32_t v) {
    desc[off + 0u] = (uint8_t)(v & 0xffu);
    desc[off + 1u] = (uint8_t)((v >> 8u) & 0xffu);
    desc[off + 2u] = (uint8_t)((v >> 16u) & 0xffu);
    desc[off + 3u] = (uint8_t)((v >> 24u) & 0xffu);
}

static void desc_put64(uint8_t desc[256], uint32_t off, uint64_t v) {
    desc_put32(desc, off, (uint32_t)(v & 0xffffffffu));
    desc_put32(desc, off + 4u, (uint32_t)(v >> 32u));
}

static void l1_put8(parity_gen_t *g, uint32_t addr, uint8_t v) {
    g->l1[addr] = v;
}

static void l1_put16(parity_gen_t *g, uint32_t addr, uint16_t v) {
    g->l1[addr + 0u] = (uint8_t)(v & 0xffu);
    g->l1[addr + 1u] = (uint8_t)((v >> 8u) & 0xffu);
}

static void l1_put32(parity_gen_t *g, uint32_t addr, uint32_t v) {
    g->l1[addr + 0u] = (uint8_t)(v & 0xffu);
    g->l1[addr + 1u] = (uint8_t)((v >> 8u) & 0xffu);
    g->l1[addr + 2u] = (uint8_t)((v >> 16u) & 0xffu);
    g->l1[addr + 3u] = (uint8_t)((v >> 24u) & 0xffu);
}

static void desc_init_common(uint8_t desc[256], uint32_t rows, uint32_t length,
                             uint32_t valid_length, uint32_t func,
                             uint64_t src0, uint64_t src1, uint64_t src2,
                             uint64_t dst, uint32_t numeric_cfg) {
    memset(desc, 0, 256u);
    desc_put8(desc, 0x00u, 1u);
    desc_put8(desc, 0x01u, 4u);
    desc_put16(desc, 0x02u, 256u);
    desc_put64(desc, 0x08u, src0);
    desc_put64(desc, 0x10u, src1);
    desc_put64(desc, 0x18u, src2);
    desc_put64(desc, 0x20u, dst);
    desc_put32(desc, 0x38u, numeric_cfg);
    desc_put32(desc, 0x40u, rows);
    desc_put32(desc, 0x44u, length);
    desc_put32(desc, 0x48u, valid_length);
    desc_put32(desc, 0x4cu, func);
}

static void tensor_init_l1(npu_tensor_t *t, npu_dtype_t dtype, uint64_t addr,
                           uint64_t region_bytes, uint32_t row_stride,
                           uint32_t elem_stride) {
    memset(t, 0, sizeof(*t));
    t->space = NPU_SPACE_L1;
    t->dtype = dtype;
    t->addr = addr;
    t->region_bytes = region_bytes;
    t->row_stride_bytes = row_stride;
    t->elem_stride_bytes = elem_stride;
}

static void reset_l1(parity_gen_t *g) {
    memset(g->l1, 0, L1_SIZE_BYTES);
    npu_model_reset(&g->model);
}

static void emit_case(parity_gen_t *g,
                      const char *name,
                      uint8_t opcode,
                      int keep_l1,
                      const uint8_t desc_rtl[256],
                      const npu_complex_desc_t *cdesc,
                      const mem_region_t *inits,
                      int num_inits,
                      const mem_region_t *checks,
                      int num_checks) {
    uint64_t progress = 0u;
    npu_status_t st;
    int i;
    uint32_t b;

    /* Snapshot init regions BEFORE executing CModel (in case of in-place ops). */
    uint8_t *init_bufs[MAX_REGIONS];
    for (i = 0; i < num_inits; i++) {
        init_bufs[i] = (uint8_t *)malloc(inits[i].len);
        if (!init_bufs[i]) {
            fprintf(stderr, "OOM allocating init snapshot\n");
            exit(1);
        }
        memcpy(init_bufs[i], g->l1 + inits[i].addr, inits[i].len);
    }

    st = npu_complex_execute(&g->model, opcode, cdesc, &progress);
    if (st != NPU_STATUS_SUCCESS) {
        fprintf(stderr, "CModel failed on case '%s' (opcode=0x%02x): status=%d\n",
                name, opcode, (int)st);
        exit(1);
    }

    fprintf(g->out, "CASE %s %02x %d %llu %d %d\n",
            name, opcode, keep_l1, (unsigned long long)progress,
            num_inits, num_checks);

    /* Emit 256-byte descriptor MSB first so SV $fscanf("%h", desc[2047:0]) loads little-endian bytes. */
    fprintf(g->out, "DESC ");
    for (i = 255; i >= 0; i--) {
        fprintf(g->out, "%02x", desc_rtl[i]);
    }
    fprintf(g->out, "\n");

    for (i = 0; i < num_inits; i++) {
        fprintf(g->out, "INIT %06x %u\n", inits[i].addr, inits[i].len);
        for (b = 0u; b < inits[i].len; b++) {
            fprintf(g->out, "%02x%c", init_bufs[i][b],
                    ((b + 1u) % 32u == 0u || b + 1u == inits[i].len) ? '\n' : ' ');
        }
        free(init_bufs[i]);
    }

    for (i = 0; i < num_checks; i++) {
        fprintf(g->out, "CHECK %06x %u\n", checks[i].addr, checks[i].len);
        for (b = 0u; b < checks[i].len; b++) {
            fprintf(g->out, "%02x%c", g->l1[checks[i].addr + b],
                    ((b + 1u) % 32u == 0u || b + 1u == checks[i].len) ? '\n' : ' ');
        }
    }

    g->case_count++;
}

/* -------------------------------------------------------------------------- */
/* 1. ONLINE_SOFTMAX_PV (FP32 & INT16, multi-chunk mode=0/1/1/2)              */
/* -------------------------------------------------------------------------- */
static void gen_online_softmax_pv_fp32(parity_gen_t *g) {
    const uint32_t score_addr = 0x001000u;
    const uint32_t value_addr = 0x002000u; /* 256-byte aligned */
    const uint32_t state_addr = 0x008000u; /* 64-byte aligned */
    uint8_t desc[256];
    npu_complex_desc_t cd;
    uint32_t t, lane;

    /* Chunk 0: mode=0 (INIT_UPDATE), len=5 */
    reset_l1(g);
    {
        const uint32_t len = 5u;
        const float scores[5] = {-1.5f, 0.25f, 1.75f, -0.5f, 0.875f};
        uint32_t score_stride = ((len + 1u) / 2u) * 8u;
        for (t = 0u; t < len; t++) {
            l1_put32(g, score_addr + t * 4u, f32_bits(scores[t]));
            for (lane = 0u; lane < 64u; lane++) {
                float v = ((float)((int)((t * 17u + lane * 7u) % 41u) - 20)) * 0.125f;
                l1_put32(g, value_addr + t * 256u + lane * 4u, f32_bits(v));
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_ONLINE_SOFTMAX_PV;
        cd.stats_mode = 0u;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, score_addr, score_stride, score_stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, value_addr, (uint64_t)len * 256u, 256u, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, state_addr, 320u, 4u, 4u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_ONLINE_SOFTMAX_PV,
                         score_addr, value_addr, 0u, state_addr, 0x0000008au);
        desc_put32(desc, 0x50u, score_stride);
        desc_put32(desc, 0x54u, 256u);
        desc_put32(desc, 0x5cu, 4u);
        desc_put8(desc, 0x9fu, 0u);

        mem_region_t inits[2] = {{score_addr, score_stride}, {value_addr, len * 256u}};
        mem_region_t checks[1] = {{state_addr, 272u}};
        emit_case(g, "online_pv_fp32_chunk0_init", NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                  0, desc, &cd, inits, 2, checks, 1);
    }

    /* Chunk 1: mode=1 (UPDATE, higher max score -> triggers rescale), len=9 */
    {
        const uint32_t len = 9u;
        const float scores[9] = {0.5f, 3.25f, -2.0f, 1.125f, 2.5f, -0.75f, 0.0f, 3.0f, -1.25f};
        uint32_t score_stride = ((len + 1u) / 2u) * 8u;
        for (t = 0u; t < len; t++) {
            l1_put32(g, score_addr + t * 4u, f32_bits(scores[t]));
            for (lane = 0u; lane < 64u; lane++) {
                float v = ((float)((int)((t * 23u + lane * 11u) % 53u) - 26)) * 0.0625f;
                l1_put32(g, value_addr + t * 256u + lane * 4u, f32_bits(v));
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_ONLINE_SOFTMAX_PV;
        cd.stats_mode = 1u;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, score_addr, score_stride, score_stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, value_addr, (uint64_t)len * 256u, 256u, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, state_addr, 320u, 4u, 4u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_ONLINE_SOFTMAX_PV,
                         score_addr, value_addr, 0u, state_addr, 0x0000008au);
        desc_put32(desc, 0x50u, score_stride);
        desc_put32(desc, 0x54u, 256u);
        desc_put32(desc, 0x5cu, 4u);
        desc_put8(desc, 0x9fu, 1u);

        mem_region_t inits[2] = {{score_addr, score_stride}, {value_addr, len * 256u}};
        mem_region_t checks[1] = {{state_addr, 272u}};
        emit_case(g, "online_pv_fp32_chunk1_upd_hi", NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                  1, desc, &cd, inits, 2, checks, 1);
    }

    /* Chunk 2: mode=1 (UPDATE, lower max score, odd tail), len=3 */
    {
        const uint32_t len = 3u;
        const float scores[3] = {1.0f, -0.25f, 0.75f};
        uint32_t score_stride = ((len + 1u) / 2u) * 8u;
        for (t = 0u; t < len; t++) {
            l1_put32(g, score_addr + t * 4u, f32_bits(scores[t]));
            for (lane = 0u; lane < 64u; lane++) {
                float v = ((float)((int)((t * 13u + lane * 5u) % 31u) - 15)) * 0.25f;
                l1_put32(g, value_addr + t * 256u + lane * 4u, f32_bits(v));
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_ONLINE_SOFTMAX_PV;
        cd.stats_mode = 1u;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, score_addr, score_stride, score_stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, value_addr, (uint64_t)len * 256u, 256u, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, state_addr, 320u, 4u, 4u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_ONLINE_SOFTMAX_PV,
                         score_addr, value_addr, 0u, state_addr, 0x0000008au);
        desc_put32(desc, 0x50u, score_stride);
        desc_put32(desc, 0x54u, 256u);
        desc_put32(desc, 0x5cu, 4u);
        desc_put8(desc, 0x9fu, 1u);

        mem_region_t inits[2] = {{score_addr, score_stride}, {value_addr, len * 256u}};
        mem_region_t checks[1] = {{state_addr, 272u}};
        emit_case(g, "online_pv_fp32_chunk2_upd_lo", NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                  1, desc, &cd, inits, 2, checks, 1);
    }

    /* Final: mode=2 (FINAL) */
    {
        cd.stats_mode = 2u;
        desc_put8(desc, 0x9fu, 2u);
        mem_region_t checks[1] = {{state_addr + 0x10u, 256u}};
        emit_case(g, "online_pv_fp32_final", NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                  1, desc, &cd, NULL, 0, checks, 1);
    }
}

static void gen_online_softmax_pv_int16(parity_gen_t *g) {
    const uint32_t score_addr = 0x001000u;
    const uint32_t value_addr = 0x002000u;
    const uint32_t state_addr = 0x008000u;
    const int8_t score_exp = -5;
    const int8_t value_exp = -7;
    uint8_t desc[256];
    npu_complex_desc_t cd;
    uint32_t t, lane;

    /* Chunk 0: mode=0, len=6 */
    reset_l1(g);
    {
        const uint32_t len = 6u;
        const int16_t scores[6] = {-48, 12, 64, -16, 32, 4};
        uint32_t score_stride = ((len + 7u) / 8u) * 16u;
        uint32_t meta = ((len - 1u) & 0x7fu) |
                        (((uint32_t)(score_exp & 0x0f)) << 7u) |
                        (((uint32_t)(value_exp & 0x3f)) << 11u);
        for (t = 0u; t < len; t++) {
            l1_put16(g, score_addr + t * 2u, (uint16_t)scores[t]);
            for (lane = 0u; lane < 64u; lane++) {
                int16_t v = (int16_t)(((int)((t * 37u + lane * 19u) % 511u) - 255) * 4);
                l1_put16(g, value_addr + t * 128u + lane * 2u, (uint16_t)v);
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_ONLINE_SOFTMAX_PV;
        cd.stats_mode = 0u;
        cd.online_int16 = 1u;
        cd.online_score_exponent = score_exp;
        cd.online_value_exponent = value_exp;
        cd.src0_scale = ldexpf(1.0f, score_exp);
        cd.src1_scale = ldexpf(1.0f, value_exp);
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT16, score_addr, score_stride, score_stride, 2u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT16, value_addr, (uint64_t)len * 128u, 128u, 2u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, state_addr, 320u, 4u, 4u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_ONLINE_SOFTMAX_PV,
                         score_addr, value_addr, 0u, state_addr, 0x0000108fu);
        desc_put32(desc, 0x50u, score_stride);
        desc_put32(desc, 0x54u, 128u);
        desc_put32(desc, 0x5cu, 4u);
        desc_put8(desc, 0x9fu, 0u);
        desc_put32(desc, 0xacu, meta);

        mem_region_t inits[2] = {{score_addr, score_stride}, {value_addr, len * 128u}};
        mem_region_t checks[1] = {{state_addr, 272u}};
        emit_case(g, "online_pv_i16_chunk0_init", NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                  0, desc, &cd, inits, 2, checks, 1);
    }

    /* Chunk 1: mode=1 (higher max, len=11) */
    {
        const uint32_t len = 11u;
        const int16_t scores[11] = {20, 110, -80, 45, 96, -12, 0, 104, -30, 77, 15};
        uint32_t score_stride = ((len + 7u) / 8u) * 16u;
        uint32_t meta = ((len - 1u) & 0x7fu) |
                        (((uint32_t)(score_exp & 0x0f)) << 7u) |
                        (((uint32_t)(value_exp & 0x3f)) << 11u);
        for (t = 0u; t < len; t++) {
            l1_put16(g, score_addr + t * 2u, (uint16_t)scores[t]);
            for (lane = 0u; lane < 64u; lane++) {
                int16_t v = (int16_t)(((int)((t * 53u + lane * 29u) % 1021u) - 510) * 3);
                l1_put16(g, value_addr + t * 128u + lane * 2u, (uint16_t)v);
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_ONLINE_SOFTMAX_PV;
        cd.stats_mode = 1u;
        cd.online_int16 = 1u;
        cd.online_score_exponent = score_exp;
        cd.online_value_exponent = value_exp;
        cd.src0_scale = ldexpf(1.0f, score_exp);
        cd.src1_scale = ldexpf(1.0f, value_exp);
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT16, score_addr, score_stride, score_stride, 2u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT16, value_addr, (uint64_t)len * 128u, 128u, 2u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, state_addr, 320u, 4u, 4u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_ONLINE_SOFTMAX_PV,
                         score_addr, value_addr, 0u, state_addr, 0x0000108fu);
        desc_put32(desc, 0x50u, score_stride);
        desc_put32(desc, 0x54u, 128u);
        desc_put32(desc, 0x5cu, 4u);
        desc_put8(desc, 0x9fu, 1u);
        desc_put32(desc, 0xacu, meta);

        mem_region_t inits[2] = {{score_addr, score_stride}, {value_addr, len * 128u}};
        mem_region_t checks[1] = {{state_addr, 272u}};
        emit_case(g, "online_pv_i16_chunk1_upd_hi", NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                  1, desc, &cd, inits, 2, checks, 1);
    }

    /* Chunk 2: mode=1 (lower max + INT16 extreme values, len=5) */
    {
        const uint32_t len = 5u;
        const int16_t scores[5] = {32, -64, 16, 0, -1};
        uint32_t score_stride = ((len + 7u) / 8u) * 16u;
        uint32_t meta = ((len - 1u) & 0x7fu) |
                        (((uint32_t)(score_exp & 0x0f)) << 7u) |
                        (((uint32_t)(value_exp & 0x3f)) << 11u);
        for (t = 0u; t < len; t++) {
            l1_put16(g, score_addr + t * 2u, (uint16_t)scores[t]);
            for (lane = 0u; lane < 64u; lane++) {
                int16_t v;
                if (lane == 0u) v = (int16_t)-32768;
                else if (lane == 1u) v = (int16_t)32767;
                else if (lane == 2u) v = 0;
                else v = (int16_t)(((int)((t * 41u + lane * 13u) % 257u) - 128) * 16);
                l1_put16(g, value_addr + t * 128u + lane * 2u, (uint16_t)v);
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_ONLINE_SOFTMAX_PV;
        cd.stats_mode = 1u;
        cd.online_int16 = 1u;
        cd.online_score_exponent = score_exp;
        cd.online_value_exponent = value_exp;
        cd.src0_scale = ldexpf(1.0f, score_exp);
        cd.src1_scale = ldexpf(1.0f, value_exp);
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT16, score_addr, score_stride, score_stride, 2u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT16, value_addr, (uint64_t)len * 128u, 128u, 2u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, state_addr, 320u, 4u, 4u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_ONLINE_SOFTMAX_PV,
                         score_addr, value_addr, 0u, state_addr, 0x0000108fu);
        desc_put32(desc, 0x50u, score_stride);
        desc_put32(desc, 0x54u, 128u);
        desc_put32(desc, 0x5cu, 4u);
        desc_put8(desc, 0x9fu, 1u);
        desc_put32(desc, 0xacu, meta);

        mem_region_t inits[2] = {{score_addr, score_stride}, {value_addr, len * 128u}};
        mem_region_t checks[1] = {{state_addr, 272u}};
        emit_case(g, "online_pv_i16_chunk2_upd_edge", NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                  1, desc, &cd, inits, 2, checks, 1);
    }

    /* Final: mode=2 */
    {
        cd.stats_mode = 2u;
        desc_put8(desc, 0x9fu, 2u);
        mem_region_t checks[1] = {{state_addr + 0x10u, 256u}};
        emit_case(g, "online_pv_i16_final", NPU_COMPLEX_ONLINE_SOFTMAX_PV,
                  1, desc, &cd, NULL, 0, checks, 1);
    }
}

/* -------------------------------------------------------------------------- */
/* 2. DYNAMIC_A8 (Single-A8 FP32/INT8 + Fused RMS_A8 Dynamic/Static)          */
/* -------------------------------------------------------------------------- */
static void init_m4ts_state(parity_gen_t *g, uint32_t addr, uint32_t flags,
                            uint32_t total_tiles, uint32_t scale_bits,
                            uint32_t clip_bits) {
    uint32_t i;
    l1_put32(g, addr + 0x00u, NPU_MATRIX_MQR4_STATE_MAGIC);
    l1_put32(g, addr + 0x04u, NPU_MATRIX_MQR4_DESC_VERSION_TILED);
    l1_put32(g, addr + 0x08u, flags);
    l1_put32(g, addr + 0x0cu, total_tiles);
    l1_put32(g, addr + 0x10u, scale_bits);
    l1_put32(g, addr + 0x14u, clip_bits);
    for (i = 24u; i < 64u; i++) {
        l1_put8(g, addr + i, 0xa5u);
    }
}

static void gen_dynamic_a8(parity_gen_t *g) {
    uint8_t desc[256];
    npu_complex_desc_t cd;
    uint32_t i;

    /* 2a. FP32 Single-A8 odd length K=17, clipping=0.95 */
    reset_l1(g);
    {
        const uint32_t src = 0x020000u, st = 0x024000u, dst = 0x025000u;
        const uint32_t len = 17u;
        const uint32_t src_stride = ((len + 1u) / 2u) * 8u;
        const uint32_t dst_stride = ((len + 7u) / 8u) * 8u;
        for (i = 0u; i < len; i++) {
            float v = ((float)((int)((i * 29u) % 37u) - 18)) * 0.375f;
            if (i == 0u) v = -12.7f;
            if (i == 16u) v = 12.65f;
            l1_put32(g, src + i * 4u, f32_bits(v));
        }
        l1_put32(g, src + 17u * 4u, 0x7fc00000u); /* NaN padding must not be consumed */
        init_m4ts_state(g, st, 0u, 7u, 0xdeadbeefu, f32_bits(0.95f));
        for (i = 0u; i < dst_stride; i++) l1_put8(g, dst + i, 0x5au);

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_DYNAMIC_A8;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, src, len * 4u, src_stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT8, st, 64u, 64u, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, dst_stride, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_DYNAMIC_A8,
                         src, st, 0u, dst, 0x00011046u);
        desc_put32(desc, 0x50u, src_stride);
        desc_put32(desc, 0x54u, 64u);
        desc_put32(desc, 0x5cu, dst_stride);

        mem_region_t inits[3] = {{src, src_stride}, {st, 64u}, {dst, dst_stride}};
        mem_region_t checks[2] = {{st, 64u}, {dst, dst_stride}};
        emit_case(g, "dyn_a8_fp32_odd17", NPU_COMPLEX_DYNAMIC_A8,
                  0, desc, &cd, inits, 3, checks, 2);
    }

    /* 2b. FP32 Single-A8 streaming stress K=64, clipping=1.0 */
    reset_l1(g);
    {
        const uint32_t src = 0x020000u, st = 0x024000u, dst = 0x025000u;
        const uint32_t len = 64u;
        const uint32_t src_stride = len * 4u;
        const uint32_t dst_stride = len;
        for (i = 0u; i < len; i++) {
            float v = sinf((float)i * 0.37f) * 7.5f;
            l1_put32(g, src + i * 4u, f32_bits(v));
        }
        init_m4ts_state(g, st, 0u, 4u, 0xdeadbeefu, f32_bits(1.0f));
        for (i = 0u; i < dst_stride; i++) l1_put8(g, dst + i, 0x5au);

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_DYNAMIC_A8;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, src, len * 4u, src_stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT8, st, 64u, 64u, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, dst_stride, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_DYNAMIC_A8,
                         src, st, 0u, dst, 0x00011046u);
        desc_put32(desc, 0x50u, src_stride);
        desc_put32(desc, 0x54u, 64u);
        desc_put32(desc, 0x5cu, dst_stride);

        mem_region_t inits[3] = {{src, src_stride}, {st, 64u}, {dst, dst_stride}};
        mem_region_t checks[2] = {{st, 64u}, {dst, dst_stride}};
        emit_case(g, "dyn_a8_fp32_len64", NPU_COMPLEX_DYNAMIC_A8,
                  0, desc, &cd, inits, 3, checks, 2);
    }

    /* 2c. FP32 Single-A8 scale floor K=8 (all tiny/zero) */
    reset_l1(g);
    {
        const uint32_t src = 0x020000u, st = 0x024000u, dst = 0x025000u;
        const uint32_t len = 8u;
        for (i = 0u; i < len; i++) {
            float v = (i == 3u) ? 1e-10f : (i == 5u) ? -1e-10f : 0.0f;
            l1_put32(g, src + i * 4u, f32_bits(v));
        }
        init_m4ts_state(g, st, 0u, 1u, 0xdeadbeefu, f32_bits(1.0f));
        for (i = 0u; i < len; i++) l1_put8(g, dst + i, 0x5au);

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_DYNAMIC_A8;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, src, len * 4u, len * 4u, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT8, st, 64u, 64u, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, len, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_DYNAMIC_A8,
                         src, st, 0u, dst, 0x00011046u);
        desc_put32(desc, 0x50u, len * 4u);
        desc_put32(desc, 0x54u, 64u);
        desc_put32(desc, 0x5cu, len);

        mem_region_t inits[3] = {{src, len * 4u}, {st, 64u}, {dst, len}};
        mem_region_t checks[2] = {{st, 64u}, {dst, len}};
        emit_case(g, "dyn_a8_fp32_floor8", NPU_COMPLEX_DYNAMIC_A8,
                  0, desc, &cd, inits, 3, checks, 2);
    }

    /* 2d. INT8 Single-A8 K=19, source_scale=0.0625, clipping=0.875 */
    reset_l1(g);
    {
        const uint32_t src = 0x026000u, st = 0x027000u, dst = 0x028000u;
        const uint32_t len = 19u;
        const uint32_t stride = ((len + 7u) / 8u) * 8u;
        const int8_t vals[19] = {
            -128, 127, 0, -64, 63, -1, 1, 95,
            -95, 42, -42, 17, -17, 120, -121, 33,
            -77, 88, -110
        };
        for (i = 0u; i < len; i++) l1_put8(g, src + i, (uint8_t)vals[i]);
        for (i = len; i < stride; i++) l1_put8(g, src + i, 0x80u);
        init_m4ts_state(g, st, 0u, 3u, f32_bits(0.0625f), f32_bits(0.875f));
        for (i = 0u; i < stride; i++) l1_put8(g, dst + i, 0x5au);

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_DYNAMIC_A8;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT8, src, len, stride, 1u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT8, st, 64u, 64u, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, stride, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_DYNAMIC_A8,
                         src, st, 0u, dst, 0x00011045u);
        desc_put32(desc, 0x50u, stride);
        desc_put32(desc, 0x54u, 64u);
        desc_put32(desc, 0x5cu, stride);

        mem_region_t inits[3] = {{src, stride}, {st, 64u}, {dst, stride}};
        mem_region_t checks[2] = {{st, 64u}, {dst, stride}};
        emit_case(g, "dyn_a8_int8_len19", NPU_COMPLEX_DYNAMIC_A8,
                  0, desc, &cd, inits, 3, checks, 2);
    }

    /* 2e. Fused RMS_A8 Dynamic (func=25, flags=0, K=19) */
    reset_l1(g);
    {
        const uint32_t src0 = 0x021000u, src1 = 0x021100u;
        const uint32_t st = 0x021200u, qn = 0x021240u, dst = 0x021300u;
        const uint32_t len = 19u;
        const uint32_t src_stride = ((len + 3u) / 4u) * 8u;
        const uint32_t dst_stride = ((len + 7u) / 8u) * 8u;
        for (i = 0u; i < len; i++) {
            int16_t x = (int16_t)(((int)((i * 73u + 11u) % 401u) - 200) * 15);
            int16_t gm = (int16_t)(1000 + (int)(i * 113u) - 900);
            l1_put16(g, src0 + i * 2u, (uint16_t)x);
            l1_put16(g, src1 + i * 2u, (uint16_t)gm);
        }
        init_m4ts_state(g, st, 0u, 7u, 0xdeadbeefu, f32_bits(0.95f));
        for (i = 0u; i < 64u; i++) l1_put8(g, qn + i, 0u);
        l1_put32(g, qn + 0x00u, 0x314d4e51u); /* QNM1 */
        l1_put32(g, qn + 0x04u, f32_bits(0.03125f));
        l1_put32(g, qn + 0x08u, f32_bits(0.0625f));
        l1_put32(g, qn + 0x10u, f32_bits(0.125f));
        l1_put32(g, qn + 0x14u, f32_bits(1e-5f));
        for (i = 0u; i < dst_stride; i++) l1_put8(g, dst + i, 0x5au);

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_RMS_A8;
        cd.quant_params_addr = qn;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT16, src0, len * 2u, src_stride, 2u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT16, src1, len * 2u, src_stride, 2u);
        tensor_init_l1(&cd.src2, NPU_DTYPE_INT8, st, 64u, 64u, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, dst_stride, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_RMS_A8,
                         src0, src1, st, dst, 0x0001105fu);
        desc_put64(desc, 0x28u, qn);
        desc_put32(desc, 0x50u, src_stride);
        desc_put32(desc, 0x54u, src_stride);
        desc_put32(desc, 0x58u, 64u);
        desc_put32(desc, 0x5cu, dst_stride);

        mem_region_t inits[5] = {
            {src0, src_stride}, {src1, src_stride}, {st, 64u}, {qn, 64u}, {dst, dst_stride}
        };
        mem_region_t checks[2] = {{st, 64u}, {dst, dst_stride}};
        emit_case(g, "rms_a8_dynamic_len19", NPU_COMPLEX_DYNAMIC_A8,
                  0, desc, &cd, inits, 5, checks, 2);
    }

    /* 2f. Fused RMS_A8 Static (func=25, flags=2, K=32) */
    reset_l1(g);
    {
        const uint32_t src0 = 0x021000u, src1 = 0x021100u;
        const uint32_t st = 0x021200u, qn = 0x021240u, dst = 0x021300u;
        const uint32_t len = 32u;
        const uint32_t src_stride = len * 2u;
        const uint32_t dst_stride = len;
        for (i = 0u; i < len; i++) {
            int16_t x = (int16_t)(((int)((i * 59u + 7u) % 601u) - 300) * 12);
            int16_t gm = (int16_t)(512 + (int)((i * 97u) % 1024u) - 512);
            l1_put16(g, src0 + i * 2u, (uint16_t)x);
            l1_put16(g, src1 + i * 2u, (uint16_t)gm);
        }
        init_m4ts_state(g, st, NPU_RMS_A8_STATE_STATIC_OUTPUT_SCALE, 5u,
                        0xdeadbeefu, f32_bits(1.0f));
        for (i = 0u; i < 64u; i++) l1_put8(g, qn + i, 0u);
        l1_put32(g, qn + 0x00u, 0x314d4e51u);
        l1_put32(g, qn + 0x04u, f32_bits(0.0625f));
        l1_put32(g, qn + 0x08u, f32_bits(0.03125f));
        l1_put32(g, qn + 0x10u, f32_bits(0.25f));
        l1_put32(g, qn + 0x14u, f32_bits(1e-5f));
        for (i = 0u; i < dst_stride; i++) l1_put8(g, dst + i, 0x5au);

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_RMS_A8;
        cd.quant_params_addr = qn;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT16, src0, len * 2u, src_stride, 2u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT16, src1, len * 2u, src_stride, 2u);
        tensor_init_l1(&cd.src2, NPU_DTYPE_INT8, st, 64u, 64u, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, dst_stride, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_RMS_A8,
                         src0, src1, st, dst, 0x0001105fu);
        desc_put64(desc, 0x28u, qn);
        desc_put32(desc, 0x50u, src_stride);
        desc_put32(desc, 0x54u, src_stride);
        desc_put32(desc, 0x58u, 64u);
        desc_put32(desc, 0x5cu, dst_stride);

        mem_region_t inits[5] = {
            {src0, src_stride}, {src1, src_stride}, {st, 64u}, {qn, 64u}, {dst, dst_stride}
        };
        mem_region_t checks[2] = {{st, 64u}, {dst, dst_stride}};
        emit_case(g, "rms_a8_static_len32", NPU_COMPLEX_DYNAMIC_A8,
                  0, desc, &cd, inits, 5, checks, 2);
    }
}

/* -------------------------------------------------------------------------- */
/* 3. FP32_MAC_STREAM (row_scale=0, row_scale=1, REDUCE_MAC)                  */
/* -------------------------------------------------------------------------- */
static void gen_fp32_mac(parity_gen_t *g) {
    uint8_t desc[256];
    npu_complex_desc_t cd;
    uint32_t r, c;

    /* 3a. row_scale=0, src0=INT32 (pair_mode=1), rows=3, len=11 */
    reset_l1(g);
    {
        const uint32_t rows = 3u, len = 11u;
        const uint32_t stride = ((len + 1u) / 2u) * 8u; /* 48 */
        const uint32_t s0 = 0x003000u, s1 = 0x003200u, dst = 0x003400u;
        for (r = 0u; r < rows; r++) {
            for (c = 0u; c < len; c++) {
                int32_t x = (int32_t)((int)((r * 31u + c * 17u) % 97u) - 48) * 101;
                float w = ((float)((int)((r * 13u + c * 7u) % 23u) - 11)) * 0.125f;
                float acc = ((float)((int)((r * 5u + c * 3u) % 19u) - 9)) * 0.5f;
                l1_put32(g, s0 + r * stride + c * 4u, (uint32_t)x);
                l1_put32(g, s1 + r * stride + c * 4u, f32_bits(w));
                l1_put32(g, dst + r * stride + c * 4u, f32_bits(acc));
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = rows; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_FP32_MAC;
        cd.fp32_src0_i32 = 1u;
        cd.fp32_row_scale_enable = 0u;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, s0, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, s1, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, dst, (uint64_t)rows * stride, stride, 4u);

        desc_init_common(desc, rows, len, len, NPU_FUNC_FP32_MAC,
                         s0, s1, 0u, dst, 0x0000108au);
        desc_put32(desc, 0x50u, stride);
        desc_put32(desc, 0x54u, stride);
        desc_put32(desc, 0x5cu, stride);
        desc_put8(desc, 0xacu, 1u);

        mem_region_t inits[3] = {
            {s0, rows * stride}, {s1, rows * stride}, {dst, rows * stride}
        };
        mem_region_t checks[3];
        for (r = 0u; r < rows; r++) {
            checks[r].addr = dst + r * stride;
            checks[r].len = len * 4u;
        }
        emit_case(g, "fp32_mac_rs0_i32_3x11", NPU_COMPLEX_FP32_MAC,
                  0, desc, &cd, inits, 3, checks, (int)rows);
    }

    /* 3b. row_scale=0, src0=FP32 (pair_mode=0), rows=2, len=17 */
    reset_l1(g);
    {
        const uint32_t rows = 2u, len = 17u;
        const uint32_t stride = ((len + 1u) / 2u) * 8u; /* 72 */
        const uint32_t s0 = 0x003000u, s1 = 0x003200u, dst = 0x003400u;
        for (r = 0u; r < rows; r++) {
            for (c = 0u; c < len; c++) {
                float x = ((float)((int)((r * 29u + c * 11u) % 41u) - 20)) * 0.25f;
                float w = ((float)((int)((r * 7u + c * 19u) % 31u) - 15)) * 0.0625f;
                float acc = ((float)((int)((r * 3u + c * 5u) % 17u) - 8)) * 0.125f;
                l1_put32(g, s0 + r * stride + c * 4u, f32_bits(x));
                l1_put32(g, s1 + r * stride + c * 4u, f32_bits(w));
                l1_put32(g, dst + r * stride + c * 4u, f32_bits(acc));
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = rows; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_FP32_MAC;
        cd.fp32_src0_i32 = 0u;
        cd.fp32_row_scale_enable = 0u;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, s0, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, s1, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, dst, (uint64_t)rows * stride, stride, 4u);

        desc_init_common(desc, rows, len, len, NPU_FUNC_FP32_MAC,
                         s0, s1, 0u, dst, 0x0000108au);
        desc_put32(desc, 0x50u, stride);
        desc_put32(desc, 0x54u, stride);
        desc_put32(desc, 0x5cu, stride);
        desc_put8(desc, 0xacu, 0u);

        mem_region_t inits[3] = {
            {s0, rows * stride}, {s1, rows * stride}, {dst, rows * stride}
        };
        mem_region_t checks[2];
        for (r = 0u; r < rows; r++) {
            checks[r].addr = dst + r * stride;
            checks[r].len = len * 4u;
        }
        emit_case(g, "fp32_mac_rs0_fp32_2x17", NPU_COMPLEX_FP32_MAC,
                  0, desc, &cd, inits, 3, checks, (int)rows);
    }

    /* 3c. row_scale=1, src0=INT32, src1 feature-broadcast (pair_mode=7), rows=4, len=13 */
    reset_l1(g);
    {
        const uint32_t rows = 4u, len = 13u;
        const uint32_t stride = ((len + 1u) / 2u) * 8u; /* 56 */
        const uint32_t s0 = 0x003000u, s1 = 0x003400u, s2 = 0x003600u, dst = 0x003800u;
        const float rscales[4] = {0.25f, -0.5f, 1.375f, 0.0625f};
        for (c = 0u; c < len; c++) {
            float w = ((float)((int)((c * 13u + 3u) % 29u) - 14)) * 0.125f;
            l1_put32(g, s1 + c * 4u, f32_bits(w));
        }
        for (r = 0u; r < rows; r++) {
            l1_put32(g, s2 + r * 16u, f32_bits(rscales[r]));
            for (c = 0u; c < len; c++) {
                int32_t x = (int32_t)((int)((r * 43u + c * 19u) % 127u) - 63) * 17;
                float acc = ((float)((int)((r * 11u + c * 5u) % 23u) - 11)) * 0.25f;
                l1_put32(g, s0 + r * stride + c * 4u, (uint32_t)x);
                l1_put32(g, dst + r * stride + c * 4u, f32_bits(acc));
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = rows; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_FP32_MAC;
        cd.fp32_src0_i32 = 1u;
        cd.fp32_row_scale_enable = 1u;
        cd.src1_broadcast = NPU_BROADCAST_FEATURE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, s0, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, s1, stride, 0u, 4u);
        tensor_init_l1(&cd.src2, NPU_DTYPE_INT32, s2, (uint64_t)rows * 16u, 16u, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, dst, (uint64_t)rows * stride, stride, 4u);

        desc_init_common(desc, rows, len, len, NPU_FUNC_FP32_MAC,
                         s0, s1, s2, dst, 0x000010aau);
        desc_put32(desc, 0x50u, stride);
        desc_put32(desc, 0x54u, 0u);
        desc_put32(desc, 0x58u, 16u);
        desc_put32(desc, 0x5cu, stride);
        desc_put8(desc, 0xacu, 7u);

        mem_region_t inits[4] = {
            {s0, rows * stride}, {s1, stride}, {s2, rows * 16u}, {dst, rows * stride}
        };
        mem_region_t checks[4];
        for (r = 0u; r < rows; r++) {
            checks[r].addr = dst + r * stride;
            checks[r].len = len * 4u;
        }
        emit_case(g, "fp32_mac_rs1_bcast_4x13", NPU_COMPLEX_FP32_MAC,
                  0, desc, &cd, inits, 4, checks, (int)rows);
    }

    /* 3d. row_scale=1, src0=INT32, per-element src1 (pair_mode=3), rows=2, len=9 */
    reset_l1(g);
    {
        const uint32_t rows = 2u, len = 9u;
        const uint32_t stride = ((len + 1u) / 2u) * 8u; /* 40 */
        const uint32_t s0 = 0x003000u, s1 = 0x003200u, s2 = 0x003600u, dst = 0x003800u;
        const float rscales[2] = {0.75f, -1.25f};
        for (r = 0u; r < rows; r++) {
            l1_put32(g, s2 + r * 16u, f32_bits(rscales[r]));
            for (c = 0u; c < len; c++) {
                int32_t x = (int32_t)((int)((r * 19u + c * 23u) % 83u) - 41) * 9;
                float w = ((float)((int)((r * 17u + c * 11u) % 31u) - 15)) * 0.0625f;
                float acc = ((float)((int)((r * 5u + c * 7u) % 19u) - 9)) * 0.5f;
                l1_put32(g, s0 + r * stride + c * 4u, (uint32_t)x);
                l1_put32(g, s1 + r * stride + c * 4u, f32_bits(w));
                l1_put32(g, dst + r * stride + c * 4u, f32_bits(acc));
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = rows; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_FP32_MAC;
        cd.fp32_src0_i32 = 1u;
        cd.fp32_row_scale_enable = 1u;
        cd.src1_broadcast = NPU_BROADCAST_NONE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, s0, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, s1, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.src2, NPU_DTYPE_INT32, s2, (uint64_t)rows * 16u, 16u, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, dst, (uint64_t)rows * stride, stride, 4u);

        desc_init_common(desc, rows, len, len, NPU_FUNC_FP32_MAC,
                         s0, s1, s2, dst, 0x000010aau);
        desc_put32(desc, 0x50u, stride);
        desc_put32(desc, 0x54u, stride);
        desc_put32(desc, 0x58u, 16u);
        desc_put32(desc, 0x5cu, stride);
        desc_put8(desc, 0xacu, 3u);

        mem_region_t inits[4] = {
            {s0, rows * stride}, {s1, rows * stride}, {s2, rows * 16u}, {dst, rows * stride}
        };
        mem_region_t checks[2];
        for (r = 0u; r < rows; r++) {
            checks[r].addr = dst + r * stride;
            checks[r].len = len * 4u;
        }
        emit_case(g, "fp32_mac_rs1_nobcast_2x9", NPU_COMPLEX_FP32_MAC,
                  0, desc, &cd, inits, 4, checks, (int)rows);
    }

    /* 3e. FP32_REDUCE_MAC (0x8e), rows=4, len=11 */
    reset_l1(g);
    {
        const uint32_t rows = 4u, len = 11u;
        const uint32_t stride = 64u;
        const uint32_t s0 = 0x004000u, s1 = 0x004400u, dst = 0x004800u;
        for (c = 0u; c < len; c++) {
            float acc = ((float)((int)(c) - 5)) * 0.25f;
            l1_put32(g, dst + c * 4u, f32_bits(acc));
        }
        for (r = 0u; r < rows; r++) {
            for (c = 0u; c < len; c++) {
                int32_t x = (int32_t)((int)((r * 23u + c * 13u) % 61u) - 30) * 5;
                float w = ((float)((int)((r * 11u + c * 7u) % 19u) - 9)) * 0.125f;
                l1_put32(g, s0 + r * stride + c * 4u, (uint32_t)x);
                l1_put32(g, s1 + r * stride + c * 4u, f32_bits(w));
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = rows; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_FP32_MAC;
        cd.fp32_src0_i32 = 1u;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, s0, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, s1, (uint64_t)rows * stride, stride, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, dst, stride, stride, 4u);

        desc_init_common(desc, rows, len, len, NPU_FUNC_FP32_MAC,
                         s0, s1, 0u, dst, 0x0000108au);
        desc_put32(desc, 0x50u, stride);
        desc_put32(desc, 0x54u, stride);
        desc_put32(desc, 0x5cu, stride);
        desc_put8(desc, 0xacu, 1u);

        mem_region_t inits[3] = {
            {s0, rows * stride}, {s1, rows * stride}, {dst, stride}
        };
        mem_region_t checks[1] = {{dst, len * 4u}};
        emit_case(g, "fp32_reduce_mac_4x11", NPU_COMPLEX_FP32_REDUCE_MAC,
                  0, desc, &cd, inits, 3, checks, 1);
    }
}

/* -------------------------------------------------------------------------- */
/* 4. RMSNORM (Raw FP32 single & sliced, Quantized INT8 & INT16 QNM1)         */
/* -------------------------------------------------------------------------- */
static void gen_rmsnorm(parity_gen_t *g) {
    uint8_t desc[256];
    npu_complex_desc_t cd;
    uint32_t i;

    /* 4a. Raw FP32 RMSNorm single-slice len=16 */
    reset_l1(g);
    {
        const uint32_t s0 = 0x005000u, s1 = 0x005100u, dst = 0x005200u;
        const uint32_t len = 16u;
        const float eps = 1e-6f;
        for (i = 0u; i < len; i++) {
            float x = ((float)((int)((i * 19u + 5u) % 37u) - 18)) * 0.25f;
            float gm = 0.5f + (float)i * 0.125f;
            l1_put32(g, s0 + i * 4u, f32_bits(x));
            l1_put32(g, s1 + i * 4u, f32_bits(gm));
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_RMSNORM;
        cd.src0_scale = 1.0f; cd.src1_scale = 1.0f; cd.dst_scale = 1.0f;
        cd.epsilon = eps;
        cd.scale_mode = NPU_SCALE_PER_TENSOR;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        cd.fp32_src0_i32 = 1u;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, s0, len * 4u, len * 4u, 4u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT32, s1, len * 4u, len * 4u, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT32, dst, len * 4u, len * 4u, 4u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_RMSNORM,
                         s0, s1, 0u, dst, 0x0001308au);
        desc_put32(desc, 0x50u, len * 4u);
        desc_put32(desc, 0x54u, len * 4u);
        desc_put32(desc, 0x5cu, len * 4u);
        desc_put32(desc, 0x70u, f32_bits(1.0f));
        desc_put32(desc, 0x74u, f32_bits(1.0f));
        desc_put32(desc, 0x7cu, f32_bits(1.0f));
        desc_put32(desc, 0x90u, f32_bits(eps));
        desc_put8(desc, 0xacu, 0u);
        desc_put8(desc, 0xafu, 1u);

        mem_region_t inits[2] = {{s0, len * 4u}, {s1, len * 4u}};
        mem_region_t checks[1] = {{dst, len * 4u}};
        emit_case(g, "rmsnorm_fp32_single16", NPU_COMPLEX_NORM,
                  0, desc, &cd, inits, 2, checks, 1);
    }

    /* 4b. Quantized INT8 RMSNorm (QNM1), len=16 */
    reset_l1(g);
    {
        const uint32_t s0 = 0x005400u, s1 = 0x005440u, dst = 0x005480u, qn = 0x005500u;
        const uint32_t len = 16u;
        for (i = 0u; i < len; i++) {
            int8_t x = (int8_t)((int)((i * 23u + 7u) % 201u) - 100);
            int8_t gm = (int8_t)(20 + (int)(i * 5u));
            l1_put8(g, s0 + i, (uint8_t)x);
            l1_put8(g, s1 + i, (uint8_t)gm);
        }
        for (i = 0u; i < 64u; i++) l1_put8(g, qn + i, 0u);
        l1_put32(g, qn + 0x00u, 0x314d4e51u); /* QNM1 */
        l1_put32(g, qn + 0x04u, f32_bits(0.125f));
        l1_put32(g, qn + 0x08u, f32_bits(0.0625f));
        l1_put32(g, qn + 0x10u, f32_bits(0.25f));
        l1_put32(g, qn + 0x14u, f32_bits(1e-5f));
        l1_put32(g, qn + 0x18u, (uint32_t)(int32_t)-5);  /* input_zp */
        l1_put32(g, qn + 0x1cu, (uint32_t)(int32_t)3);   /* gamma_zp */
        l1_put32(g, qn + 0x24u, (uint32_t)(int32_t)12);  /* output_zp */

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_RMSNORM;
        cd.quantized_norm = 1u;
        cd.quant_params_addr = qn;
        cd.scale_mode = NPU_SCALE_NONE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT8, s0, len, len, 1u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT8, s1, len, len, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, len, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_RMSNORM,
                         s0, s1, 0u, dst, 0x00019055u);
        desc_put32(desc, 0x50u, len);
        desc_put32(desc, 0x54u, 0u);
        desc_put32(desc, 0x5cu, len);
        desc_put64(desc, 0xa0u, qn);

        mem_region_t inits[3] = {{s0, len}, {s1, len}, {qn, 64u}};
        mem_region_t checks[1] = {{dst, len}};
        emit_case(g, "rmsnorm_qnm1_i8_16", NPU_COMPLEX_NORM,
                  0, desc, &cd, inits, 3, checks, 1);
    }

    /* 4c. Quantized INT16 RMSNorm (QNM1), len=16 including -32768 and 32767 */
    reset_l1(g);
    {
        const uint32_t s0 = 0x005400u, s1 = 0x005440u, dst = 0x005480u, qn = 0x005500u;
        const uint32_t len = 16u;
        for (i = 0u; i < len; i++) {
            int16_t x;
            if (i == 0u) x = (int16_t)-32768;
            else if (i == 1u) x = (int16_t)32767;
            else x = (int16_t)(((int)((i * 197u + 13u) % 1001u) - 500) * 32);
            int16_t gm = (int16_t)(16384 + (int)(i * 777u) - 6000);
            l1_put16(g, s0 + i * 2u, (uint16_t)x);
            l1_put16(g, s1 + i * 2u, (uint16_t)gm);
        }
        for (i = 0u; i < 64u; i++) l1_put8(g, qn + i, 0u);
        l1_put32(g, qn + 0x00u, 0x314d4e51u);
        l1_put32(g, qn + 0x04u, f32_bits(0x1p-15f));
        l1_put32(g, qn + 0x08u, f32_bits(0x1p-15f));
        l1_put32(g, qn + 0x10u, f32_bits(0.0625f));
        l1_put32(g, qn + 0x14u, f32_bits(1e-5f));

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_RMSNORM;
        cd.quantized_norm = 1u;
        cd.quant_params_addr = qn;
        cd.scale_mode = NPU_SCALE_NONE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT16, s0, len * 2u, len * 2u, 2u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT16, s1, len * 2u, len * 2u, 2u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT16, dst, len * 2u, len * 2u, 2u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_RMSNORM,
                         s0, s1, 0u, dst, 0x000190cfu);
        desc_put32(desc, 0x50u, len * 2u);
        desc_put32(desc, 0x54u, 0u);
        desc_put32(desc, 0x5cu, len * 2u);
        desc_put64(desc, 0xa0u, qn);

        mem_region_t inits[3] = {{s0, len * 2u}, {s1, len * 2u}, {qn, 64u}};
        mem_region_t checks[1] = {{dst, len * 2u}};
        emit_case(g, "rmsnorm_qnm1_i16_16", NPU_COMPLEX_NORM,
                  0, desc, &cd, inits, 3, checks, 1);
    }
}

/* -------------------------------------------------------------------------- */
/* 5. ROPE (INT16 Q1.15 split-half, 2x16 & 2x64)                              */
/* -------------------------------------------------------------------------- */
static void gen_rope(parity_gen_t *g) {
    uint8_t desc[256];
    npu_complex_desc_t cd;
    uint32_t r, c;

    /* 5a. INT16 Q1.15 RoPE rows=2, len=16 */
    reset_l1(g);
    {
        const uint32_t rows = 2u, len = 16u, stride = len * 2u;
        const uint32_t s0 = 0x006000u, s1 = 0x006100u, dst = 0x006200u;
        for (r = 0u; r < rows; r++) {
            for (c = 0u; c < len; c++) {
                int16_t x;
                if (r == 0u && c == 0u) x = (int16_t)-32768;
                else if (r == 0u && c == 8u) x = (int16_t)32767;
                else x = (int16_t)(((int)((r * 131u + c * 97u) % 1021u) - 510) * 37);
                l1_put16(g, s0 + r * stride + c * 2u, (uint16_t)x);
            }
            for (c = 0u; c < len / 2u; c++) {
                double theta = ((double)(r + 1u)) * pow(10000.0, -2.0 * (double)c / (double)len);
                int32_t cq = (int32_t)llround(cos(theta) * 32767.0);
                int32_t sq = (int32_t)llround(sin(theta) * 32767.0);
                if (cq > 32767) cq = 32767;
                if (cq < -32768) cq = -32768;
                if (sq > 32767) sq = 32767;
                if (sq < -32768) sq = -32768;
                l1_put16(g, s1 + r * stride + c * 2u, (uint16_t)(int16_t)cq);
                l1_put16(g, s1 + r * stride + (c + len / 2u) * 2u, (uint16_t)(int16_t)sq);
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = rows; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_ROPE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT16, s0, (uint64_t)rows * stride, stride, 2u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT16, s1, (uint64_t)rows * stride, stride, 2u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT16, dst, (uint64_t)rows * stride, stride, 2u);

        desc_init_common(desc, rows, len, len, NPU_FUNC_ROPE,
                         s0, s1, 0u, dst, 0x000010cfu);
        desc_put32(desc, 0x50u, stride);
        desc_put32(desc, 0x54u, stride);
        desc_put32(desc, 0x5cu, stride);

        mem_region_t inits[2] = {{s0, rows * stride}, {s1, rows * stride}};
        mem_region_t checks[1] = {{dst, rows * stride}};
        emit_case(g, "rope_i16_2x16", NPU_COMPLEX_ROPE,
                  0, desc, &cd, inits, 2, checks, 1);
    }

    /* 5b. INT16 Q1.15 RoPE rows=2, len=64 (Qwen head_dim=64) */
    reset_l1(g);
    {
        const uint32_t rows = 2u, len = 64u, stride = len * 2u;
        const uint32_t s0 = 0x006000u, s1 = 0x006200u, dst = 0x006400u;
        for (r = 0u; r < rows; r++) {
            for (c = 0u; c < len; c++) {
                int16_t x = (int16_t)(((int)((r * 257u + c * 83u) % 2003u) - 1001) * 21);
                l1_put16(g, s0 + r * stride + c * 2u, (uint16_t)x);
            }
            for (c = 0u; c < len / 2u; c++) {
                double theta = ((double)(r + 17u)) * pow(1000000.0, -2.0 * (double)c / (double)len);
                int32_t cq = (int32_t)llround(cos(theta) * 32767.0);
                int32_t sq = (int32_t)llround(sin(theta) * 32767.0);
                if (cq > 32767) cq = 32767;
                if (cq < -32768) cq = -32768;
                if (sq > 32767) sq = 32767;
                if (sq < -32768) sq = -32768;
                l1_put16(g, s1 + r * stride + c * 2u, (uint16_t)(int16_t)cq);
                l1_put16(g, s1 + r * stride + (c + len / 2u) * 2u, (uint16_t)(int16_t)sq);
            }
        }
        memset(&cd, 0, sizeof(cd));
        cd.rows = rows; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_ROPE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT16, s0, (uint64_t)rows * stride, stride, 2u);
        tensor_init_l1(&cd.src1, NPU_DTYPE_INT16, s1, (uint64_t)rows * stride, stride, 2u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT16, dst, (uint64_t)rows * stride, stride, 2u);

        desc_init_common(desc, rows, len, len, NPU_FUNC_ROPE,
                         s0, s1, 0u, dst, 0x000010cfu);
        desc_put32(desc, 0x50u, stride);
        desc_put32(desc, 0x54u, stride);
        desc_put32(desc, 0x5cu, stride);

        mem_region_t inits[2] = {{s0, rows * stride}, {s1, rows * stride}};
        mem_region_t checks[1] = {{dst, rows * stride}};
        emit_case(g, "rope_i16_2x64", NPU_COMPLEX_ROPE,
                  0, desc, &cd, inits, 2, checks, 1);
    }
}

/* -------------------------------------------------------------------------- */
/* 6. QACT (SiLU QAT1 + QLT1 cold build, cached hit, static LUT)              */
/* -------------------------------------------------------------------------- */
static void gen_qact(parity_gen_t *g) {
    uint8_t desc[256];
    npu_complex_desc_t cd;
    uint32_t i;

    /* 6a. QAT1 SiLU len=64 */
    reset_l1(g);
    {
        const uint32_t s0 = 0x007000u, dst = 0x007200u, qp = 0x007400u;
        const uint32_t len = 64u;
        for (i = 0u; i < len; i++) {
            l1_put8(g, s0 + i, (uint8_t)(int8_t)((int)(i * 4u) - 128));
        }
        for (i = 0u; i < 64u; i++) l1_put8(g, qp + i, 0u);
        l1_put32(g, qp + 0x00u, 0x31544151u); /* QAT1 */
        l1_put32(g, qp + 0x04u, f32_bits(0.125f));
        l1_put32(g, qp + 0x08u, f32_bits(0.0625f));
        l1_put32(g, qp + 0x0cu, (uint32_t)(int32_t)-10);
        l1_put32(g, qp + 0x10u, (uint32_t)(int32_t)-64);
        l1_put32(g, qp + 0x14u, f32_bits(-16.0f));
        l1_put32(g, qp + 0x18u, f32_bits(16.0f));

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_SILU;
        cd.quantized_activation = 1u;
        cd.quant_params_addr = qp;
        cd.scale_mode = NPU_SCALE_NONE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT8, s0, len, len, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, len, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_SILU,
                         s0, 0u, 0u, dst, 0x00019055u);
        desc_put32(desc, 0x50u, len);
        desc_put32(desc, 0x5cu, len);
        desc_put64(desc, 0xa0u, qp);

        mem_region_t inits[2] = {{s0, len}, {qp, 64u}};
        mem_region_t checks[1] = {{dst, len}};
        emit_case(g, "qact_silu_qat1_64", NPU_COMPLEX_ACT,
                  0, desc, &cd, inits, 2, checks, 1);
    }

    /* 6b. QLT1 SiLU cold build (all 256 INT8 codes) -> cached hit (func=26) */
    reset_l1(g);
    {
        const uint32_t s0 = 0x007800u, dst0 = 0x007a00u, dst1 = 0x007c00u, qp = 0x007400u;
        const uint32_t len = 256u;
        for (i = 0u; i < len; i++) l1_put8(g, s0 + i, (uint8_t)i);
        for (i = 0u; i < 64u; i++) l1_put8(g, qp + i, 0u);
        l1_put32(g, qp + 0x00u, 0x31544c51u); /* QLT1 */
        l1_put32(g, qp + 0x04u, f32_bits(0.125f));
        l1_put32(g, qp + 0x08u, f32_bits(0.0625f));
        l1_put32(g, qp + 0x0cu, (uint32_t)(int32_t)5);
        l1_put32(g, qp + 0x10u, (uint32_t)(int32_t)-40);
        l1_put32(g, qp + 0x14u, f32_bits(-16.0f));
        l1_put32(g, qp + 0x18u, f32_bits(16.0f));

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_SILU;
        cd.quantized_activation = 1u;
        cd.quant_params_addr = qp;
        cd.scale_mode = NPU_SCALE_NONE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT8, s0, len, len, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst0, len, len, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_SILU,
                         s0, 0u, 0u, dst0, 0x00019055u);
        desc_put32(desc, 0x50u, len);
        desc_put32(desc, 0x5cu, len);
        desc_put64(desc, 0xa0u, qp);

        mem_region_t inits[2] = {{s0, len}, {qp, 64u}};
        mem_region_t checks0[1] = {{dst0, len}};
        emit_case(g, "qact_silu_qlt1_build_256", NPU_COMPLEX_ACT,
                  0, desc, &cd, inits, 2, checks0, 1);

        /* Second launch: cached LUT hit using NPU_FUNC_SILU_STREAM (26) */
        cd.function = NPU_FUNC_SILU_STREAM;
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst1, len, len, 1u);
        desc_init_common(desc, 1u, len, len, NPU_FUNC_SILU_STREAM,
                         s0, 0u, 0u, dst1, 0x00019055u);
        desc_put32(desc, 0x50u, len);
        desc_put32(desc, 0x5cu, len);
        desc_put64(desc, 0xa0u, qp);

        mem_region_t checks1[1] = {{dst1, len}};
        emit_case(g, "qact_silu_qlt1_hit_256", NPU_COMPLEX_ACT,
                  1, desc, &cd, NULL, 0, checks1, 1);
    }

    /* 6c. QLT1 static preloaded LUT (word 7 = L1 LUT addr) */
    reset_l1(g);
    {
        const uint32_t s0 = 0x007800u, dst = 0x007c00u, qp = 0x007500u, lut = 0x008200u;
        const uint32_t len = 64u;
        for (i = 0u; i < 256u; i++) {
            /* Preload arbitrary deterministic 256-entry LUT */
            l1_put8(g, lut + i, (uint8_t)((i * 37u + 13u) & 0xffu));
        }
        for (i = 0u; i < len; i++) {
            l1_put8(g, s0 + i, (uint8_t)((i * 7u + 3u) & 0xffu));
        }
        for (i = 0u; i < 64u; i++) l1_put8(g, qp + i, 0u);
        l1_put32(g, qp + 0x00u, 0x31544c51u); /* QLT1 */
        l1_put32(g, qp + 0x04u, f32_bits(0.5f));
        l1_put32(g, qp + 0x08u, f32_bits(0.0625f));
        l1_put32(g, qp + 0x0cu, (uint32_t)(int32_t)10);
        l1_put32(g, qp + 0x10u, (uint32_t)(int32_t)-64);
        l1_put32(g, qp + 0x14u, f32_bits(-16.0f));
        l1_put32(g, qp + 0x18u, f32_bits(15.0f));
        l1_put32(g, qp + 0x1cu, lut);

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_SILU_STREAM;
        cd.quantized_activation = 1u;
        cd.quant_params_addr = qp;
        cd.scale_mode = NPU_SCALE_NONE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT8, s0, len, len, 1u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, len, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_SILU_STREAM,
                         s0, 0u, 0u, dst, 0x00019055u);
        desc_put32(desc, 0x50u, len);
        desc_put32(desc, 0x5cu, len);
        desc_put64(desc, 0xa0u, qp);

        mem_region_t inits[3] = {{s0, len}, {qp, 64u}, {lut, 256u}};
        mem_region_t checks[1] = {{dst, len}};
        emit_case(g, "qact_silu_qlt1_static_64", NPU_COMPLEX_ACT,
                  0, desc, &cd, inits, 3, checks, 1);
    }
}

/* -------------------------------------------------------------------------- */
/* 7. EXACT_REQUANT (QFR2 FP32 -> INT8 & INT16)                               */
/* -------------------------------------------------------------------------- */
static void gen_exact_requant_qfr2(parity_gen_t *g) {
    uint8_t desc[256];
    npu_complex_desc_t cd;
    uint32_t i;

    /* 7a. QFR2 FP32 -> INT8 (asymmetric ZP, exact 0.5 ties, clamp [-128, 127]), len=32 */
    reset_l1(g);
    {
        const uint32_t s0 = 0x00e000u, qp = 0x00e400u, dst = 0x00e800u;
        const uint32_t len = 32u;
        const uint32_t inputs[32] = {
            0x3e19999au, 0x3e19999bu, 0xbe19999au, 0xbe19999bu, /* exact 0.5 tie & +1 ULP for scale=0.3 */
            0x00000000u, 0x80000000u, 0x3e99999au, 0xbe99999au,
            0x3ee66666u, 0xbee66666u, 0x3f400000u, 0xbf400000u,
            0x41200000u, 0xc1200000u, 0x42480000u, 0xc2480000u, /* saturation */
            0x3d4ccccdu, 0xbd4ccccdu, 0x3f800000u, 0xbf800000u,
            0x40000000u, 0xc0000000u, 0x40400000u, 0xc0400000u,
            0x38000000u, 0xb8000000u, 0x00800000u, 0x80800000u,
            0x41a00000u, 0xc1a00000u, 0x43000000u, 0xc3000000u
        };
        for (i = 0u; i < len; i++) l1_put32(g, s0 + i * 4u, inputs[i]);
        for (i = 0u; i < 64u; i++) l1_put8(g, qp + i, 0u);
        l1_put32(g, qp + 0x00u, 0x32524651u); /* QFR2 */
        l1_put32(g, qp + 0x04u, 0x3e99999au); /* scale = 0.3f */
        l1_put32(g, qp + 0x08u, (uint32_t)(int32_t)-7);  /* output_zp */
        l1_put32(g, qp + 0x0cu, (uint32_t)(int32_t)-120); /* qmin */
        l1_put32(g, qp + 0x10u, (uint32_t)(int32_t)125);  /* qmax */

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_FP32_REQUANTIZE;
        cd.quantized_fp32_requant = 1u;
        cd.quant_params_addr = qp;
        cd.scale_mode = NPU_SCALE_NONE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, s0, len * 4u, len * 4u, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT8, dst, len, len, 1u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_FP32_REQUANTIZE,
                         s0, 0u, 0u, dst, 0x00019042u);
        desc_put32(desc, 0x50u, len * 4u);
        desc_put32(desc, 0x5cu, len);
        desc_put64(desc, 0xa0u, qp);

        mem_region_t inits[2] = {{s0, len * 4u}, {qp, 64u}};
        mem_region_t checks[1] = {{dst, len}};
        emit_case(g, "exact_requant_qfr2_i8_32", NPU_COMPLEX_FP32_REQUANTIZE,
                  0, desc, &cd, inits, 2, checks, 1);
    }

    /* 7b. QFR2 FP32 -> INT16 (exact 0.5 ties & saturation), len=32 */
    reset_l1(g);
    {
        const uint32_t s0 = 0x00e000u, qp = 0x00e400u, dst = 0x00e800u;
        const uint32_t len = 32u;
        const uint32_t inputs[32] = {
            0x3e19999au, 0x3e19999bu, 0xbe19999au, 0xbe19999bu,
            0x3ee66666u, 0x3ee66667u, 0xbee66666u, 0xbee66667u,
            0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u,
            0x447a0000u, 0xc47a0000u, 0x461c4000u, 0xc61c4000u, /* saturation */
            0x42c80000u, 0xc2c80000u, 0x43fa0000u, 0xc3fa0000u,
            0x3dcccccd,  0xbdcccccd,  0x3f19999au, 0xbf19999au,
            0x41480000u, 0xc1480000u, 0x40a00000u, 0xc0a00000u,
            0x3a83126fu, 0xba83126fu, 0x459c4000u, 0xc59c4000u
        };
        for (i = 0u; i < len; i++) l1_put32(g, s0 + i * 4u, inputs[i]);
        for (i = 0u; i < 64u; i++) l1_put8(g, qp + i, 0u);
        l1_put32(g, qp + 0x00u, 0x32524651u); /* QFR2 */
        l1_put32(g, qp + 0x04u, 0x3e99999au); /* scale = 0.3f */
        l1_put32(g, qp + 0x08u, 0u);
        l1_put32(g, qp + 0x0cu, (uint32_t)(int32_t)-32768);
        l1_put32(g, qp + 0x10u, (uint32_t)(int32_t)32767);

        memset(&cd, 0, sizeof(cd));
        cd.rows = 1u; cd.length = len; cd.valid_length = len;
        cd.function = NPU_FUNC_FP32_REQUANTIZE;
        cd.quantized_fp32_requant = 1u;
        cd.quant_params_addr = qp;
        cd.scale_mode = NPU_SCALE_NONE;
        cd.round_mode = NPU_ROUND_NEAREST_EVEN;
        tensor_init_l1(&cd.src0, NPU_DTYPE_INT32, s0, len * 4u, len * 4u, 4u);
        tensor_init_l1(&cd.dst, NPU_DTYPE_INT16, dst, len * 2u, len * 2u, 2u);

        desc_init_common(desc, 1u, len, len, NPU_FUNC_FP32_REQUANTIZE,
                         s0, 0u, 0u, dst, 0x000190c2u);
        desc_put32(desc, 0x50u, len * 4u);
        desc_put32(desc, 0x5cu, len * 2u);
        desc_put64(desc, 0xa0u, qp);

        mem_region_t inits[2] = {{s0, len * 4u}, {qp, 64u}};
        mem_region_t checks[1] = {{dst, len * 2u}};
        emit_case(g, "exact_requant_qfr2_i16_32", NPU_COMPLEX_FP32_REQUANTIZE,
                  0, desc, &cd, inits, 2, checks, 1);
    }
}

int main(int argc, char **argv) {
    const char *out_path = (argc > 1) ? argv[1] : "complex_parity_vectors.txt";
    parity_gen_t g;
    npu_config_t cfg;
    npu_status_t st;

    memset(&g, 0, sizeof(g));
    g.l1 = (uint8_t *)calloc(1u, L1_SIZE_BYTES);
    g.ddr = (uint8_t *)calloc(1u, DDR_SIZE_BYTES);
    if (!g.l1 || !g.ddr) {
        fprintf(stderr, "OOM allocating L1/DDR buffers\n");
        return 1;
    }

    npu_config_reference(&cfg);
    st = npu_model_init(&g.model, &cfg, g.l1, L1_SIZE_BYTES, g.ddr, DDR_SIZE_BYTES);
    if (st != NPU_STATUS_SUCCESS) {
        fprintf(stderr, "npu_model_init failed: %d\n", (int)st);
        return 1;
    }

    g.out = fopen(out_path, "wb");
    if (!g.out) {
        fprintf(stderr, "Failed to open output file '%s'\n", out_path);
        return 1;
    }

    gen_online_softmax_pv_fp32(&g);
    gen_online_softmax_pv_int16(&g);
    gen_dynamic_a8(&g);
    gen_fp32_mac(&g);
    gen_rmsnorm(&g);
    gen_rope(&g);
    gen_qact(&g);
    gen_exact_requant_qfr2(&g);

    fprintf(g.out, "END %u\n", g.case_count);
    fclose(g.out);
    free(g.l1);
    free(g.ddr);

    printf("Generated %u Complex Engine CModel golden vectors -> %s\n",
           g.case_count, out_path);
    return 0;
}
