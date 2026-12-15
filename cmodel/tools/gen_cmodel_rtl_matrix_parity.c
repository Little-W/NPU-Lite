#include "npu_cmodel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PARITY_L1_BYTES (256u * 1024u)
#define PARITY_DDR_BYTES (64u * 1024u)

#define DIRECT_A_BASE 0x00000u
#define DIRECT_B_BASE 0x08000u
#define DIRECT_C_BASE 0x18000u
#define DIRECT_P_BASE 0x1c000u

#define MQR_ACT_BASE     0x00000u
#define MQR_WEIGHT_BASE  0x02000u
#define MQR_PROFILE_BASE 0x0c000u
#define MQR_WIDE_BASE    0x10000u
#define MQR_SHIFT_BASE   0x12000u
#define MQR_STATE_BASE   0x12400u
#define MQR_SUMMARY_BASE 0x12800u
#define MQR_SCALE_BASE   0x13000u
#define MQR_OUTPUT_BASE  0x13400u

static uint8_t g_l1[PARITY_L1_BYTES];
static uint8_t g_ddr[PARITY_DDR_BYTES];
static npu_model_t g_model;

static uint32_t g_rng = 0x13579bdfu;

static uint32_t next_u32(void)
{
    uint32_t x = g_rng;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    g_rng = x;
    return x;
}

static void reset_model(void)
{
    npu_config_t cfg;
    memset(g_l1, 0, sizeof(g_l1));
    memset(g_ddr, 0, sizeof(g_ddr));
    npu_config_reference(&cfg);
    cfg.l1_bytes = sizeof(g_l1);
    if (npu_model_init(&g_model, &cfg, g_l1, sizeof(g_l1), g_ddr, sizeof(g_ddr)) !=
        NPU_STATUS_SUCCESS) {
        fprintf(stderr, "npu_model_init failed\n");
        exit(1);
    }
}

static void put_u16(uint8_t *buf, uint32_t addr, uint16_t v)
{
    buf[addr + 0u] = (uint8_t)(v & 0xffu);
    buf[addr + 1u] = (uint8_t)((v >> 8u) & 0xffu);
}

static void put_u32(uint8_t *buf, uint32_t addr, uint32_t v)
{
    buf[addr + 0u] = (uint8_t)(v & 0xffu);
    buf[addr + 1u] = (uint8_t)((v >> 8u) & 0xffu);
    buf[addr + 2u] = (uint8_t)((v >> 16u) & 0xffu);
    buf[addr + 3u] = (uint8_t)((v >> 24u) & 0xffu);
}

static void put_i32(uint8_t *buf, uint32_t addr, int32_t v)
{
    put_u32(buf, addr, (uint32_t)v);
}

static void put_u64(uint8_t *buf, uint32_t addr, uint64_t v)
{
    put_u32(buf, addr + 0u, (uint32_t)(v & 0xffffffffu));
    put_u32(buf, addr + 4u, (uint32_t)(v >> 32u));
}

static void dump_bytes_hex(FILE *fp, const uint8_t *buf, uint32_t len)
{
    uint32_t i;
    for (i = 0u; i < len; i++) {
        fprintf(fp, "%02x%c", (unsigned)buf[i], ((i + 1u) % 16u == 0u || i + 1u == len) ? '\n' : ' ');
    }
}

/* Pack A for Direct W4A8 (dtype_a = INT8, direct_b_int4 = 1). */
static void pack_direct_w4a8_a(
    uint8_t *mem, uint32_t base, uint32_t m, uint32_t k, uint8_t compact_a,
    const int8_t *a_vals, uint32_t *out_bytes)
{
    uint32_t groups = (k + 7u) / 8u;
    uint32_t group_bytes = compact_a ? (m * 8u) : 128u;
    uint32_t total = groups * group_bytes;
    uint32_t r, c;
    memset(mem + base, 0, total);
    for (r = 0u; r < m; r++) {
        for (c = 0u; c < k; c++) {
            uint32_t off;
            if (compact_a) {
                off = (c / 8u) * (m * 8u) + r * 8u + (c % 8u);
            } else {
                off = (c / 8u) * 128u + r * 8u + (c % 8u);
            }
            mem[base + off] = (uint8_t)a_vals[r * k + c];
        }
    }
    *out_bytes = total;
}

/* Pack B for Direct W4A8 (dtype_b = INT4, direct_b_int4 = 1). */
static void pack_direct_w4a8_b(
    uint8_t *mem, uint32_t base, uint32_t k, uint32_t n,
    const int8_t *b_vals, uint32_t *out_bytes)
{
    uint32_t groups = (k + 7u) / 8u;
    uint32_t total = groups * 64u;
    uint32_t kk, nn;
    memset(mem + base, 0, total);
    for (kk = 0u; kk < k; kk++) {
        for (nn = 0u; nn < n; nn++) {
            uint32_t off = (kk / 8u) * 64u + (kk % 8u) * 8u + (nn / 2u);
            uint8_t nib = (uint8_t)(b_vals[kk * n + nn] & 0x0f);
            if ((nn & 1u) == 0u) {
                mem[base + off] = (uint8_t)((mem[base + off] & 0xf0u) | nib);
            } else {
                mem[base + off] = (uint8_t)((mem[base + off] & 0x0fu) | (nib << 4u));
            }
        }
    }
    *out_bytes = total;
}

/* Pack C seed for Direct W4A8 (INT32). */
static void pack_direct_c_seed(
    uint8_t *mem, uint32_t base, uint32_t m, uint32_t n, uint8_t compact_c,
    const int32_t *c_seed, uint32_t *out_bytes)
{
    uint32_t total = compact_c ? 64u : 1024u;
    uint32_t r, c;
    memset(mem + base, 0, total);
    for (r = 0u; r < m; r++) {
        for (c = 0u; c < n; c++) {
            uint32_t off = compact_c
                ? (c * 4u)
                : ((c / 2u) * 128u + r * 8u + (c & 1u) * 4u);
            put_i32(mem, base + off, c_seed[r * n + c]);
        }
    }
    *out_bytes = total;
}

static void build_direct_wire_desc(
    uint8_t wire[256],
    const npu_matrix_desc_t *desc,
    uint32_t a_bytes,
    uint32_t b_bytes,
    uint32_t c_bytes)
{
    uint32_t flags = 0x80u; /* final_output */
    if (desc->requant_enable) flags |= (1u << 5u);
    if (desc->direct_accumulate_c) flags |= (1u << 6u);
    if (desc->direct_compact_a) flags |= (1u << 8u);
    if (desc->direct_compact_c) flags |= (1u << 9u);
    if (desc->direct_q4_block_partials) flags |= (1u << 10u);
    if (desc->direct_b_q6) flags |= (1u << 11u);
    if (desc->direct_awq_grouped_requant) flags |= (1u << 12u);
    if (desc->direct_compact_requant) flags |= (1u << 13u);
    if (desc->direct_ultra_compact_requant) flags |= (1u << 14u);

    memset(wire, 0, 256u);
    wire[0x00u] = 1u; /* desc version */
    wire[0x01u] = (uint8_t)NPU_ENGINE_MATRIX;
    put_u16(wire, 0x02u, 256u);
    put_u64(wire, 0x08u, desc->a.addr);
    put_u64(wire, 0x10u, desc->b.addr);
    put_u64(wire, 0x20u, desc->c.addr);
    put_u64(wire, 0x30u, desc->requant_addr);
    put_u32(wire, 0x38u,
        (uint32_t)desc->a.dtype |
        ((uint32_t)desc->b.dtype << 2u) |
        ((uint32_t)desc->c.dtype << 4u) |
        ((uint32_t)desc->c.dtype << 6u));
    put_u32(wire, 0x40u, desc->m);
    put_u32(wire, 0x44u, desc->n);
    put_u32(wire, 0x48u, desc->k);
    put_u32(wire, 0x4cu, 1u);
    put_u32(wire, 0x5cu, flags);
    put_u32(wire, 0x60u, a_bytes);
    put_u32(wire, 0x64u, b_bytes);
    put_u32(wire, 0x68u, c_bytes);
    wire[0x90u] = 12u; /* direct w4a8 a pack */
    wire[0x91u] = 13u; /* direct w4a8 b pack */
    wire[0x92u] = 11u; /* direct c pack */
}

typedef struct {
    uint32_t addr;
    uint32_t len;
} mem_region_t;

static void emit_direct_case(
    FILE *fp,
    int case_id,
    const char *name,
    const npu_matrix_desc_t *desc,
    uint32_t a_bytes,
    uint32_t b_bytes,
    uint32_t c_bytes,
    uint32_t p_bytes,
    uint32_t expect_c_bytes,
    uint8_t has_c_seed)
{
    uint8_t wire[256];
    uint8_t init_a[16384];
    uint8_t init_b[32768];
    uint8_t init_c[4096];
    uint8_t init_p[8192];
    uint64_t progress = 0u;
    npu_status_t st;
    uint32_t n_init = 2u;

    if (a_bytes > sizeof(init_a) || b_bytes > sizeof(init_b) ||
        c_bytes > sizeof(init_c) || p_bytes > sizeof(init_p)) {
        fprintf(stderr, "Buffer overflow in case %s\n", name);
        exit(1);
    }

    memcpy(init_a, g_l1 + desc->a.addr, a_bytes);
    memcpy(init_b, g_l1 + desc->b.addr, b_bytes);
    if (has_c_seed) {
        memcpy(init_c, g_l1 + desc->c.addr, c_bytes);
        n_init++;
    }
    if (p_bytes > 0u) {
        memcpy(init_p, g_l1 + desc->requant_addr, p_bytes);
        n_init++;
    }

    build_direct_wire_desc(wire, desc, a_bytes, b_bytes, c_bytes);

    st = npu_matrix_execute(&g_model, NPU_MATRIX_DIRECT_GEMM, desc, &progress);
    if (st != NPU_STATUS_SUCCESS) {
        fprintf(stderr, "CModel Direct W4A8 failed on case %d (%s): status=%d\n",
                case_id, name, (int)st);
        exit(1);
    }

    fprintf(fp, "CASE %d %s\n", case_id, name);
    fprintf(fp, "DESC\n");
    dump_bytes_hex(fp, wire, 256u);
    fprintf(fp, "INIT_REGIONS %u\n", n_init);
    fprintf(fp, "REGION %06x %u\n", (unsigned)desc->a.addr, a_bytes);
    dump_bytes_hex(fp, init_a, a_bytes);
    fprintf(fp, "REGION %06x %u\n", (unsigned)desc->b.addr, b_bytes);
    dump_bytes_hex(fp, init_b, b_bytes);
    if (has_c_seed) {
        fprintf(fp, "REGION %06x %u\n", (unsigned)desc->c.addr, c_bytes);
        dump_bytes_hex(fp, init_c, c_bytes);
    }
    if (p_bytes > 0u) {
        fprintf(fp, "REGION %06x %u\n", (unsigned)desc->requant_addr, p_bytes);
        dump_bytes_hex(fp, init_p, p_bytes);
    }
    if (!desc->requant_enable && !desc->direct_compact_c && (desc->m < 16u || desc->n < 16u)) {
        /* Non-compact raw panel C: check every active (m, n) INT32 element. */
        uint32_t r, c;
        fprintf(fp, "EXPECT_LIST %u %" PRIu64 "\n", desc->m * desc->n, progress);
        for (r = 0u; r < desc->m; r++) {
            for (c = 0u; c < desc->n; c++) {
                uint32_t off = (c / 2u) * 128u + r * 8u + (c % 2u) * 4u;
                fprintf(fp, "CHECK %06x 4\n", (unsigned)(desc->c.addr + off));
                dump_bytes_hex(fp, g_l1 + desc->c.addr + off, 4u);
            }
        }
    } else {
        fprintf(fp, "EXPECT_LIST 1 %" PRIu64 "\n", progress);
        fprintf(fp, "CHECK %06x %u\n", (unsigned)desc->c.addr, expect_c_bytes);
        dump_bytes_hex(fp, g_l1 + desc->c.addr, expect_c_bytes);
    }
    fprintf(fp, "END_CASE\n");
}

static int8_t zp_nibble_to_signed(uint32_t zp_nib)
{
    uint32_t v = zp_nib & 0x0fu;
    return v < 8u ? (int8_t)v : (int8_t)((int32_t)v - 16);
}

static uint32_t output_bytes_for_requant(uint8_t out_dtype, uint32_t n)
{
    if (out_dtype == NPU_DTYPE_INT4) return (n + 1u) / 2u;
    if (out_dtype == NPU_DTYPE_INT8) return n;
    if (out_dtype == NPU_DTYPE_INT16) return n * 2u;
    return n * 4u;
}

static void write_mqr1_header(
    uint8_t *mem, uint32_t addr, uint8_t out_dtype, uint8_t per_output,
    int32_t in_zp, int32_t out_zp, int32_t act_min, int32_t act_max,
    uint32_t group_size, uint32_t entry_count)
{
    memset(mem + addr, 0, 64u);
    put_u32(mem, addr + 0u, 0x3152514du);
    put_u32(mem, addr + 4u, (uint32_t)(out_dtype & 3u) | ((uint32_t)(per_output & 1u) << 2u));
    put_i32(mem, addr + 8u, in_zp);
    put_i32(mem, addr + 12u, out_zp);
    put_i32(mem, addr + 16u, act_min);
    put_i32(mem, addr + 20u, act_max);
    put_u32(mem, addr + 24u, group_size);
    put_u32(mem, addr + 28u, entry_count);
    put_u32(mem, addr + 32u, 64u);
}

static void write_mqr1_entry(
    uint8_t *mem, uint32_t addr, uint32_t mult, uint8_t shift,
    int8_t wzp, int16_t wsum)
{
    put_u32(mem, addr + 0u, mult);
    mem[addr + 4u] = shift;
    mem[addr + 5u] = (uint8_t)wzp;
    put_u16(mem, addr + 6u, (uint16_t)wsum);
}

static void write_mqr2_entry(
    uint8_t *mem, uint32_t addr, uint32_t mult, uint8_t shift,
    uint8_t out_dtype, uint32_t zp_nib, int16_t wsum)
{
    put_u32(mem, addr + 0u, mult);
    mem[addr + 4u] = (uint8_t)((shift & 0x3fu) | ((out_dtype & 3u) << 6u));
    mem[addr + 5u] = (uint8_t)(0xa0u | (zp_nib & 0x0fu));
    put_u16(mem, addr + 6u, (uint16_t)wsum);
}

static void write_mqr3_entry(
    uint8_t *mem, uint32_t addr, uint32_t mult_mant22, uint8_t shift_delta,
    uint8_t out_dtype, uint32_t zp_nib)
{
    uint32_t w = (mult_mant22 & 0x003fffffu) |
                 (((uint32_t)shift_delta & 0x0fu) << 22u) |
                 ((zp_nib & 0x0fu) << 26u) |
                 (((uint32_t)out_dtype & 3u) << 30u);
    put_u32(mem, addr, w);
}

static int generate_direct_w4a8_suite(const char *path)
{
    FILE *fp = fopen(path, "w");
    int case_id = 0;
    uint32_t zp;

    if (!fp) {
        perror(path);
        exit(1);
    }

    /* ----------------------------------------------------------------------
     * Group 1: ALL 16 weight zero_point values (zp_nib = 0..15 -> signed -8..+7)
     * Alternating asymmetric/symmetric and INT8/INT16 outputs, varying K shapes.
     * ---------------------------------------------------------------------- */
    for (zp = 0u; zp < 16u; zp++) {
        int8_t a_vals[128];
        int8_t b_vals[128 * 16];
        int16_t wsum[16];
        uint32_t k = (zp % 4u == 0u) ? 16u : (zp % 4u == 1u) ? 24u : (zp % 4u == 2u) ? 40u : 64u;
        uint32_t n = (zp % 3u == 0u) ? 16u : (zp % 3u == 1u) ? 13u : 7u;
        uint8_t out_dtype = (zp & 1u) ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;
        int32_t in_zp = (zp & 2u) ? (int32_t)((zp * 17u) % 251u) - 125 : 0;
        int32_t out_zp = (zp & 2u)
            ? (out_dtype == NPU_DTYPE_INT8 ? ((int32_t)zp * 7 - 50) : ((int32_t)zp * 257 - 2000))
            : 0;
        int32_t act_min = out_dtype == NPU_DTYPE_INT8 ? -128 : -32768;
        int32_t act_max = out_dtype == NPU_DTYPE_INT8 ? 127 : 32767;
        uint8_t per_out = (zp & 4u) ? 1u : 0u;
        uint32_t a_bytes, b_bytes;
        uint32_t kk, nn;
        npu_matrix_desc_t desc;
        char name[96];

        reset_model();
        for (kk = 0u; kk < k; kk++) {
            a_vals[kk] = (int8_t)(((int32_t)(next_u32() % 256u)) - 128);
        }
        for (nn = 0u; nn < 16u; nn++) {
            int32_t s = 0;
            for (kk = 0u; kk < k; kk++) {
                int8_t w = (int8_t)(((int32_t)(next_u32() % 16u)) - 8);
                if (nn < n) {
                    b_vals[kk * n + nn] = w;
                    s += w;
                }
            }
            wsum[nn] = (int16_t)s;
        }
        pack_direct_w4a8_a(g_l1, DIRECT_A_BASE, 1u, k, (uint8_t)(zp & 1u), a_vals, &a_bytes);
        pack_direct_w4a8_b(g_l1, DIRECT_B_BASE, k, n, b_vals, &b_bytes);

        write_mqr1_header(
            g_l1, DIRECT_P_BASE, out_dtype, per_out, in_zp, out_zp,
            act_min, act_max, k, per_out ? 16u : 1u);
        for (nn = 0u; nn < (per_out ? 16u : 1u); nn++) {
            uint32_t mult = (0x40000000u | ((next_u32() & 0x3fffff80u))) & 0x7fffff80u;
            uint8_t shift = (uint8_t)(out_dtype == NPU_DTYPE_INT8 ? (36u + (nn % 5u)) : (30u + (nn % 5u)));
            write_mqr1_entry(
                g_l1, DIRECT_P_BASE + 64u + nn * 8u,
                mult, shift, zp_nibble_to_signed(zp), wsum[nn]);
        }

        memset(&desc, 0, sizeof(desc));
        desc.m = 1u;
        desc.n = n;
        desc.k = k;
        desc.batch_count = 1u;
        desc.a.space = NPU_SPACE_L1; desc.a.dtype = NPU_DTYPE_INT8;
        desc.a.addr = DIRECT_A_BASE; desc.a.region_bytes = a_bytes;
        desc.b.space = NPU_SPACE_L1; desc.b.dtype = NPU_DTYPE_INT4;
        desc.b.addr = DIRECT_B_BASE; desc.b.region_bytes = b_bytes;
        desc.c.space = NPU_SPACE_L1; desc.c.dtype = NPU_DTYPE_INT32;
        desc.c.addr = DIRECT_C_BASE; desc.c.region_bytes = 64u;
        desc.requant_addr = DIRECT_P_BASE;
        desc.requant_count = 16u;
        desc.requant_region_bytes = 192u;
        desc.b_tiled = 1u;
        desc.direct_panel_layout = 1u;
        desc.direct_compact_a = (uint8_t)(zp & 1u);
        desc.direct_compact_c = 1u;
        desc.direct_b_int4 = 1u;
        desc.final_output = 1u;
        desc.requant_enable = 1u;

        snprintf(name, sizeof(name), "w4a8_zp%02u_%s_%s_k%u_n%u",
                 zp, (zp & 2u) ? "asym" : "sym",
                 out_dtype == NPU_DTYPE_INT8 ? "i8" : "i16", k, n);
        emit_direct_case(
            fp, case_id++, name, &desc, a_bytes, b_bytes, 64u, 192u,
            output_bytes_for_requant(out_dtype, n), 0u);
    }

    /* ----------------------------------------------------------------------
     * Group 2: Per-output simultaneous all-16 zero_points in MQR1, MQR2 (compact),
     *          and MQR3 (ultra-compact) for INT8 and INT16 outputs.
     * ---------------------------------------------------------------------- */
    {
        uint32_t mode;
        for (mode = 0u; mode < 6u; mode++) {
            int8_t a_vals[128];
            int8_t b_vals[128 * 16];
            int16_t wsum[16];
            uint32_t k = 128u;
            uint8_t out_dtype = (mode & 1u) ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;
            uint8_t is_compact = (mode >= 2u) ? 1u : 0u;
            uint8_t is_ultra = (mode >= 4u) ? 1u : 0u;
            uint32_t p_bytes = is_ultra ? 64u : (is_compact ? 128u : 192u);
            uint32_t a_bytes, b_bytes, kk, nn;
            npu_matrix_desc_t desc;
            const char *mname = is_ultra ? "mqr3_uc" : (is_compact ? "mqr2_c" : "mqr1");
            char name[96];

            reset_model();
            for (kk = 0u; kk < k; kk++) {
                a_vals[kk] = (int8_t)(((int32_t)(next_u32() % 256u)) - 128);
            }
            for (nn = 0u; nn < 16u; nn++) {
                int32_t s = 0;
                for (kk = 0u; kk < k; kk++) {
                    int8_t w = (int8_t)(((int32_t)(next_u32() % 16u)) - 8);
                    b_vals[kk * 16u + nn] = w;
                    s += w;
                }
                wsum[nn] = (int16_t)s;
            }
            pack_direct_w4a8_a(g_l1, DIRECT_A_BASE, 1u, k, 1u, a_vals, &a_bytes);
            pack_direct_w4a8_b(g_l1, DIRECT_B_BASE, k, 16u, b_vals, &b_bytes);

            if (!is_compact) {
                write_mqr1_header(
                    g_l1, DIRECT_P_BASE, out_dtype, 1u, -23,
                    out_dtype == NPU_DTYPE_INT8 ? 19 : -1234,
                    out_dtype == NPU_DTYPE_INT8 ? -120 : -30000,
                    out_dtype == NPU_DTYPE_INT8 ? 120 : 30000,
                    k, 16u);
                for (nn = 0u; nn < 16u; nn++) {
                    uint32_t mult = (0x40000000u | (next_u32() & 0x3fffff80u)) & 0x7fffff80u;
                    uint8_t shift = (uint8_t)(out_dtype == NPU_DTYPE_INT8 ? 38u : 32u);
                    write_mqr1_entry(
                        g_l1, DIRECT_P_BASE + 64u + nn * 8u,
                        mult, shift, zp_nibble_to_signed(nn), wsum[nn]);
                }
            } else if (!is_ultra) {
                for (nn = 0u; nn < 16u; nn++) {
                    uint32_t mult = (0x40000000u | (next_u32() & 0x3fffff80u)) & 0x7fffff80u;
                    uint8_t shift = (uint8_t)(out_dtype == NPU_DTYPE_INT8 ? 37u : 31u);
                    write_mqr2_entry(
                        g_l1, DIRECT_P_BASE + nn * 8u,
                        mult, shift, out_dtype, nn, wsum[nn]);
                }
            } else {
                for (nn = 0u; nn < 16u; nn++) {
                    uint32_t mant22 = 0x200000u | (next_u32() & 0x1fffffu);
                    uint8_t sdelta = (uint8_t)(out_dtype == NPU_DTYPE_INT8 ? (13u + (nn & 1u)) : (8u + (nn & 3u)));
                    write_mqr3_entry(
                        g_l1, DIRECT_P_BASE + nn * 4u,
                        mant22, sdelta, out_dtype, nn);
                }
            }

            memset(&desc, 0, sizeof(desc));
            desc.m = 1u; desc.n = 16u; desc.k = k; desc.batch_count = 1u;
            desc.a.space = NPU_SPACE_L1; desc.a.dtype = NPU_DTYPE_INT8;
            desc.a.addr = DIRECT_A_BASE; desc.a.region_bytes = a_bytes;
            desc.b.space = NPU_SPACE_L1; desc.b.dtype = NPU_DTYPE_INT4;
            desc.b.addr = DIRECT_B_BASE; desc.b.region_bytes = b_bytes;
            desc.c.space = NPU_SPACE_L1; desc.c.dtype = NPU_DTYPE_INT32;
            desc.c.addr = DIRECT_C_BASE; desc.c.region_bytes = 64u;
            desc.requant_addr = DIRECT_P_BASE;
            desc.requant_count = 16u;
            desc.requant_region_bytes = p_bytes;
            desc.b_tiled = 1u;
        desc.direct_panel_layout = 1u;
            desc.direct_compact_a = 1u;
            desc.direct_compact_c = 1u;
            desc.direct_b_int4 = 1u;
            desc.direct_compact_requant = is_compact;
            desc.direct_ultra_compact_requant = is_ultra;
            desc.final_output = 1u;
            desc.requant_enable = 1u;

            snprintf(name, sizeof(name), "w4a8_all16zp_%s_%s",
                     mname, out_dtype == NPU_DTYPE_INT8 ? "i8" : "i16");
            emit_direct_case(
                fp, case_id++, name, &desc, a_bytes, b_bytes, 64u, p_bytes,
                output_bytes_for_requant(out_dtype, 16u), 0u);
        }
    }

    /* ----------------------------------------------------------------------
     * Group 3: AWQ Grouped Requant (K=256 and K=384) for MQR1, MQR2, MQR3
     * ---------------------------------------------------------------------- */
    {
        uint32_t gcase;
        for (gcase = 0u; gcase < 4u; gcase++) {
            int8_t a_vals[384];
            int8_t b_vals[384 * 16];
            uint32_t groups = (gcase == 3u) ? 3u : 2u;
            uint32_t k = groups * 128u;
            uint8_t is_compact = (gcase >= 1u) ? 1u : 0u;
            uint8_t is_ultra = (gcase >= 2u) ? 1u : 0u;
            uint8_t final_dtype = (gcase & 1u) ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;
            uint32_t rec_bytes = is_ultra ? 64u : (is_compact ? 128u : 192u);
            uint32_t p_bytes = groups * rec_bytes;
            uint32_t a_bytes, b_bytes, g, kk, nn;
            npu_matrix_desc_t desc;
            char name[96];

            reset_model();
            for (kk = 0u; kk < k; kk++) {
                a_vals[kk] = (int8_t)(((int32_t)(next_u32() % 256u)) - 128);
            }
            for (kk = 0u; kk < k; kk++) {
                for (nn = 0u; nn < 16u; nn++) {
                    b_vals[kk * 16u + nn] = (int8_t)(((int32_t)(next_u32() % 16u)) - 8);
                }
            }
            pack_direct_w4a8_a(g_l1, DIRECT_A_BASE, 1u, k, 1u, a_vals, &a_bytes);
            pack_direct_w4a8_b(g_l1, DIRECT_B_BASE, k, 16u, b_vals, &b_bytes);

            for (g = 0u; g < groups; g++) {
                uint8_t od = (g + 1u == groups) ? final_dtype : NPU_DTYPE_INT32;
                uint32_t gaddr = DIRECT_P_BASE + g * rec_bytes;
                int16_t wsum[16];
                for (nn = 0u; nn < 16u; nn++) {
                    int32_t s = 0;
                    for (kk = 0u; kk < 128u; kk++) {
                        s += b_vals[(g * 128u + kk) * 16u + nn];
                    }
                    wsum[nn] = (int16_t)s;
                }
                if (!is_compact) {
                    int32_t amin = od == NPU_DTYPE_INT8 ? -128 : (od == NPU_DTYPE_INT16 ? -32768 : INT32_MIN);
                    int32_t amax = od == NPU_DTYPE_INT8 ? 127 : (od == NPU_DTYPE_INT16 ? 32767 : INT32_MAX);
                    write_mqr1_header(g_l1, gaddr, od, 1u, -11, (od == NPU_DTYPE_INT32) ? 0 : 7,
                                      amin, amax, 128u, 16u);
                    for (nn = 0u; nn < 16u; nn++) {
                        uint32_t mult = (0x40000000u | (next_u32() & 0x3fffff80u)) & 0x7fffff80u;
                        write_mqr1_entry(g_l1, gaddr + 64u + nn * 8u, mult, 36u,
                                         zp_nibble_to_signed((nn + g * 3u) & 15u), wsum[nn]);
                    }
                } else if (!is_ultra) {
                    for (nn = 0u; nn < 16u; nn++) {
                        uint32_t mult = (0x40000000u | (next_u32() & 0x3fffff80u)) & 0x7fffff80u;
                        write_mqr2_entry(g_l1, gaddr + nn * 8u, mult, 35u, od,
                                         (nn + g * 5u) & 15u, wsum[nn]);
                    }
                } else {
                    for (nn = 0u; nn < 16u; nn++) {
                        uint32_t mant22 = 0x200000u | (next_u32() & 0x1fffffu);
                        write_mqr3_entry(g_l1, gaddr + nn * 4u, mant22, 12u, od,
                                         (nn + g * 7u) & 15u);
                    }
                }
            }

            memset(&desc, 0, sizeof(desc));
            desc.m = 1u; desc.n = 16u; desc.k = k; desc.batch_count = 1u;
            desc.a.space = NPU_SPACE_L1; desc.a.dtype = NPU_DTYPE_INT8;
            desc.a.addr = DIRECT_A_BASE; desc.a.region_bytes = a_bytes;
            desc.b.space = NPU_SPACE_L1; desc.b.dtype = NPU_DTYPE_INT4;
            desc.b.addr = DIRECT_B_BASE; desc.b.region_bytes = b_bytes;
            desc.c.space = NPU_SPACE_L1; desc.c.dtype = NPU_DTYPE_INT32;
            desc.c.addr = DIRECT_C_BASE; desc.c.region_bytes = 64u;
            desc.requant_addr = DIRECT_P_BASE;
            desc.requant_count = 16u;
            desc.requant_region_bytes = p_bytes;
            desc.b_tiled = 1u;
        desc.direct_panel_layout = 1u;
            desc.direct_compact_a = 1u;
            desc.direct_compact_c = 1u;
            desc.direct_b_int4 = 1u;
            desc.direct_awq_grouped_requant = 1u;
            desc.direct_compact_requant = is_compact;
            desc.direct_ultra_compact_requant = is_ultra;
            desc.final_output = 1u;
            desc.requant_enable = 1u;

            snprintf(name, sizeof(name), "w4a8_awq_g%u_%s_%s",
                     groups, is_ultra ? "mqr3" : (is_compact ? "mqr2" : "mqr1"),
                     final_dtype == NPU_DTYPE_INT8 ? "i8" : "i16");
            emit_direct_case(
                fp, case_id++, name, &desc, a_bytes, b_bytes, 64u, p_bytes,
                output_bytes_for_requant(final_dtype, 16u), 0u);
        }
    }

    /* ----------------------------------------------------------------------
     * Group 4: Extremes, RNE ties, saturation boundaries, and accumulate_c
     * ---------------------------------------------------------------------- */
    {
        /* 4a: Negative/positive extremes & saturation boundaries (INT8 + custom clamp) */
        int8_t a_vals[64];
        int8_t b_vals[64 * 16];
        int16_t wsum[16];
        int32_t c_seed[16];
        uint32_t a_bytes, b_bytes, c_bytes, kk, nn;
        npu_matrix_desc_t desc;

        reset_model();
        for (kk = 0u; kk < 64u; kk++) {
            a_vals[kk] = (kk < 32u) ? (int8_t)-128 : (int8_t)127;
        }
        for (nn = 0u; nn < 16u; nn++) {
            int32_t s = 0;
            for (kk = 0u; kk < 64u; kk++) {
                int8_t w;
                if (nn == 0u) w = -8;       /* max positive with -128 */
                else if (nn == 1u) w = 7;   /* max negative with -128 */
                else if (nn < 8u) w = (kk < 32u) ? -8 : 7;
                else w = (kk < 32u) ? 7 : -8;
                b_vals[kk * 16u + nn] = w;
                s += w;
            }
            wsum[nn] = (int16_t)s;
            c_seed[nn] = (nn & 1u) ? -100 : 100;
        }
        pack_direct_w4a8_a(g_l1, DIRECT_A_BASE, 1u, 64u, 1u, a_vals, &a_bytes);
        pack_direct_w4a8_b(g_l1, DIRECT_B_BASE, 64u, 16u, b_vals, &b_bytes);
        pack_direct_c_seed(g_l1, DIRECT_C_BASE, 1u, 16u, 1u, c_seed, &c_bytes);

        write_mqr1_header(g_l1, DIRECT_P_BASE, NPU_DTYPE_INT8, 1u, -128, 15, -120, 110, 64u, 16u);
        for (nn = 0u; nn < 16u; nn++) {
            /* Shift=31 with mult=0x40000000 divides by 2 exactly -> RNE ties + saturation! */
            uint32_t mult = (nn < 4u) ? 0x7fffff80u : 0x40000000u;
            uint8_t shift = (nn < 4u) ? 30u : 32u;
            write_mqr1_entry(g_l1, DIRECT_P_BASE + 64u + nn * 8u,
                             mult, shift, zp_nibble_to_signed(nn), wsum[nn]);
        }
        memset(&desc, 0, sizeof(desc));
        desc.m = 1u; desc.n = 16u; desc.k = 64u; desc.batch_count = 1u;
        desc.a.space = NPU_SPACE_L1; desc.a.dtype = NPU_DTYPE_INT8;
        desc.a.addr = DIRECT_A_BASE; desc.a.region_bytes = a_bytes;
        desc.b.space = NPU_SPACE_L1; desc.b.dtype = NPU_DTYPE_INT4;
        desc.b.addr = DIRECT_B_BASE; desc.b.region_bytes = b_bytes;
        desc.c.space = NPU_SPACE_L1; desc.c.dtype = NPU_DTYPE_INT32;
        desc.c.addr = DIRECT_C_BASE; desc.c.region_bytes = 64u;
        desc.requant_addr = DIRECT_P_BASE;
        desc.requant_count = 16u;
        desc.requant_region_bytes = 192u;
        desc.b_tiled = 1u;
        desc.direct_panel_layout = 1u;
        desc.direct_accumulate_c = 1u;
        desc.direct_compact_a = 1u;
        desc.direct_compact_c = 1u;
        desc.direct_b_int4 = 1u;
        desc.final_output = 1u;
        desc.requant_enable = 1u;
        emit_direct_case(fp, case_id++, "w4a8_extremes_sat_accum_i8",
                         &desc, a_bytes, b_bytes, 64u, 192u, 16u, 1u);

        /* 4b: Exact RNE half-to-even ties (positive & negative) + INT16 saturation */
        reset_model();
        for (kk = 0u; kk < 16u; kk++) {
            a_vals[kk] = (kk == 0u) ? (int8_t)1 : (int8_t)0;
        }
        for (nn = 0u; nn < 16u; nn++) {
            int32_t s = 0;
            for (kk = 0u; kk < 16u; kk++) {
                int8_t w = (kk == 0u) ? (int8_t)((int32_t)nn - 8) : (int8_t)0;
                b_vals[kk * 16u + nn] = w;
                s += w;
            }
            wsum[nn] = (int16_t)s;
        }
        pack_direct_w4a8_a(g_l1, DIRECT_A_BASE, 1u, 16u, 1u, a_vals, &a_bytes);
        pack_direct_w4a8_b(g_l1, DIRECT_B_BASE, 16u, 16u, b_vals, &b_bytes);
        write_mqr1_header(g_l1, DIRECT_P_BASE, NPU_DTYPE_INT16, 1u, 0, 0, -32768, 32767, 16u, 16u);
        for (nn = 0u; nn < 16u; nn++) {
            /* mult=0x40000000 (2^30), shift=31 => exact division by 2! Odd integers hit exact 0.5 ties */
            write_mqr1_entry(g_l1, DIRECT_P_BASE + 64u + nn * 8u,
                             0x40000000u, 31u, zp_nibble_to_signed((15u - nn) & 15u), wsum[nn]);
        }
        memset(&desc, 0, sizeof(desc));
        desc.m = 1u; desc.n = 16u; desc.k = 16u; desc.batch_count = 1u;
        desc.a.space = NPU_SPACE_L1; desc.a.dtype = NPU_DTYPE_INT8;
        desc.a.addr = DIRECT_A_BASE; desc.a.region_bytes = a_bytes;
        desc.b.space = NPU_SPACE_L1; desc.b.dtype = NPU_DTYPE_INT4;
        desc.b.addr = DIRECT_B_BASE; desc.b.region_bytes = b_bytes;
        desc.c.space = NPU_SPACE_L1; desc.c.dtype = NPU_DTYPE_INT32;
        desc.c.addr = DIRECT_C_BASE; desc.c.region_bytes = 64u;
        desc.requant_addr = DIRECT_P_BASE;
        desc.requant_count = 16u;
        desc.requant_region_bytes = 192u;
        desc.b_tiled = 1u;
        desc.direct_panel_layout = 1u;
        desc.direct_compact_a = 1u;
        desc.direct_compact_c = 1u;
        desc.direct_b_int4 = 1u;
        desc.final_output = 1u;
        desc.requant_enable = 1u;
        emit_direct_case(fp, case_id++, "w4a8_rne_ties_i16",
                         &desc, a_bytes, b_bytes, 64u, 192u, 32u, 0u);
    }

    /* ----------------------------------------------------------------------
     * Group 5: Multi-tile / Multi-M / Multi-K Raw Direct W4A8 (INT32 output)
     * ---------------------------------------------------------------------- */
    {
        static const struct {
            uint32_t m;
            uint32_t n;
            uint32_t k;
            uint8_t compact_a;
            uint8_t compact_c;
            uint8_t accum_c;
            const char *label;
        } shapes[] = {
            { 1u, 16u,   8u, 1u, 1u, 0u, "w4a8_raw_1x16x8_ca_cc" },
            { 1u, 13u,  24u, 1u, 1u, 1u, "w4a8_raw_1x13x24_accum" },
            { 2u, 16u,  32u, 0u, 0u, 0u, "w4a8_raw_2x16x32_top2x8" },
            { 4u,  9u,  16u, 1u, 0u, 0u, "w4a8_raw_4x9x16_top4x4_ca" },
            { 8u, 16u,  48u, 0u, 0u, 1u, "w4a8_raw_8x16x48_accum" },
            {16u, 16u,  64u, 0u, 0u, 0u, "w4a8_raw_16x16x64_full" }
        };
        size_t si;
        for (si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
            int8_t a_vals[16 * 64];
            int8_t b_vals[64 * 16];
            int32_t c_seed[16 * 16];
            uint32_t m = shapes[si].m;
            uint32_t n = shapes[si].n;
            uint32_t k = shapes[si].k;
            uint32_t a_bytes, b_bytes, c_bytes = shapes[si].compact_c ? 64u : 1024u;
            uint32_t r, c, kk;
            npu_matrix_desc_t desc;

            reset_model();
            for (r = 0u; r < m; r++) {
                for (kk = 0u; kk < k; kk++) {
                    a_vals[r * k + kk] = (int8_t)(((int32_t)(next_u32() % 256u)) - 128);
                }
            }
            for (kk = 0u; kk < k; kk++) {
                for (c = 0u; c < n; c++) {
                    b_vals[kk * n + c] = (int8_t)(((int32_t)(next_u32() % 16u)) - 8);
                }
            }
            for (r = 0u; r < m; r++) {
                for (c = 0u; c < n; c++) {
                    c_seed[r * n + c] = (int32_t)(next_u32() % 20001u) - 10000;
                }
            }
            pack_direct_w4a8_a(g_l1, DIRECT_A_BASE, m, k, shapes[si].compact_a, a_vals, &a_bytes);
            pack_direct_w4a8_b(g_l1, DIRECT_B_BASE, k, n, b_vals, &b_bytes);
            if (shapes[si].accum_c) {
                pack_direct_c_seed(g_l1, DIRECT_C_BASE, m, n, shapes[si].compact_c, c_seed, &c_bytes);
            }

            memset(&desc, 0, sizeof(desc));
            desc.m = m; desc.n = n; desc.k = k; desc.batch_count = 1u;
            desc.a.space = NPU_SPACE_L1; desc.a.dtype = NPU_DTYPE_INT8;
            desc.a.addr = DIRECT_A_BASE; desc.a.region_bytes = a_bytes;
            desc.b.space = NPU_SPACE_L1; desc.b.dtype = NPU_DTYPE_INT4;
            desc.b.addr = DIRECT_B_BASE; desc.b.region_bytes = b_bytes;
            desc.c.space = NPU_SPACE_L1; desc.c.dtype = NPU_DTYPE_INT32;
            desc.c.addr = DIRECT_C_BASE; desc.c.region_bytes = c_bytes;
            desc.b_tiled = 1u;
        desc.direct_panel_layout = 1u;
            desc.direct_accumulate_c = shapes[si].accum_c;
            desc.direct_compact_a = shapes[si].compact_a;
            desc.direct_compact_c = shapes[si].compact_c;
            desc.direct_b_int4 = 1u;
            desc.final_output = 1u;

            emit_direct_case(
                fp, case_id++, shapes[si].label, &desc, a_bytes, b_bytes, c_bytes, 0u,
                shapes[si].compact_c ? (n * 4u) : c_bytes, shapes[si].accum_c);
        }
    }

    fprintf(fp, "TOTAL_CASES %d\n", case_id);
    fclose(fp);
    return case_id;
}

/* ==========================================================================
 * MQR2 / MQR3 / MQR4 Parity Vector Generator
 * ========================================================================== */

static uint32_t align8(uint32_t v)
{
    return (v + 7u) & ~7u;
}

static void build_mqr_wire_desc(
    uint8_t wire[256],
    const npu_matrix_mqr4_desc_t *desc)
{
    uint32_t phase_flags = (uint32_t)(desc->first_tile & 1u) |
                           ((uint32_t)(desc->last_tile & 1u) << 1u);
    memset(wire, 0, 256u);
    wire[0x00u] = desc->descriptor_version;
    wire[0x01u] = (uint8_t)NPU_ENGINE_MATRIX;
    put_u16(wire, 0x02u, 256u);
    put_u64(wire, 0x08u, desc->source.addr);
    put_u64(wire, 0x10u, desc->weights.addr);
    put_u64(wire, 0x18u, desc->profile_addr);
    put_u64(wire, 0x20u, desc->output.addr);
    put_u64(wire, 0x28u, desc->activation_codes.addr);
    put_u64(wire, 0x30u, desc->wide_accumulators.addr);
    put_u32(wire, 0x38u, 0x000010c2u);
    put_u32(wire, 0x40u, desc->rows);
    put_u32(wire, 0x44u, desc->n);
    put_u32(wire, 0x48u, desc->k);
    put_u32(wire, 0x50u, desc->tile_column_base);
    put_u32(wire, 0x54u, desc->tile_columns);
    put_u32(wire, 0x58u, desc->phase);
    put_u32(wire, 0x5cu, phase_flags);
    put_u64(wire, 0x60u, desc->source.region_bytes);
    put_u64(wire, 0x68u, desc->weights.region_bytes);
    put_u64(wire, 0x70u, desc->profile_region_bytes);
    put_u64(wire, 0x78u, desc->output.region_bytes);
    put_u64(wire, 0x80u, desc->activation_codes.region_bytes);
    put_u64(wire, 0x88u, desc->wide_accumulators.region_bytes);
    put_u64(wire, 0x90u, desc->common_shifts.addr);
    put_u64(wire, 0x98u, desc->bias_addr);
    put_u64(wire, 0xa0u, desc->output_scale_addr);
    put_u32(wire, 0xa8u, (uint32_t)desc->common_shifts.region_bytes);
    put_u32(wire, 0xacu, (uint32_t)desc->bias_region_bytes);
    put_u32(wire, 0xb0u, (uint32_t)desc->output_scale_region_bytes);
    put_u32(wire, 0xb4u, 0u);
    put_u64(wire, 0xb8u, desc->state.addr);
    put_u32(wire, 0xc0u, (uint32_t)desc->state.region_bytes);
    put_u32(wire, 0xc4u, desc->total_tiles);
    put_u64(wire, 0xc8u, desc->summaries.addr);
    put_u32(wire, 0xd0u, (uint32_t)desc->summaries.region_bytes);
    put_u32(wire, 0xd4u, NPU_MATRIX_MQR4_SUMMARY_BYTES);
}

static void write_m4ts_state(
    uint8_t *mem, uint32_t addr, uint32_t total_tiles,
    uint32_t mult_a, uint8_t shift_a, float act_scale_f)
{
    union { float f; uint32_t u; } fb;
    fb.f = act_scale_f;
    memset(mem + addr, 0, 64u);
    put_u32(mem, addr + 0u, NPU_MATRIX_MQR4_STATE_MAGIC);
    put_u32(mem, addr + 4u, NPU_MATRIX_MQR4_DESC_VERSION_TILED);
    put_u32(mem, addr + 8u, NPU_MATRIX_MQR4_STATE_A8_READY);
    put_u32(mem, addr + 12u, total_tiles);
    put_u32(mem, addr + 16u, fb.u);
    put_u32(mem, addr + 20u, 0x3f800000u); /* clipping ratio 1.0f */
    put_u32(mem, addr + 24u, mult_a);
    mem[addr + 28u] = shift_a;
}

typedef struct {
    const char *name;
    uint8_t desc_ver;     /* 2=MQR2, 3=MQR3, 4=MQR4 */
    uint8_t profile_ver;  /* 2=8B fixed, 3=4B compact */
    uint32_t rows;        /* 1 for v2/v3, 2..4 for v4 */
    uint32_t n;           /* total output columns */
    uint32_t k;           /* multiple of 128, >= 256 */
    int special_mode;     /* 0=random, 1=rne_sat_ties, 2=zero_row_and_extreme */
} mqr_case_cfg_t;

static void emit_mqr_case(FILE *fp, int case_id, const mqr_case_cfg_t *cfg)
{
    uint32_t groups = cfg->k / 128u;
    uint32_t total_tiles = (cfg->n + 15u) / 16u;
    uint32_t act_row_stride = align8(cfg->k);
    uint32_t act_total_bytes = cfg->rows * act_row_stride;
    uint32_t state_total_bytes = cfg->rows * 64u;
    uint32_t summary_total_bytes = cfg->rows * total_tiles * 32u;
    uint32_t wide_elem_bytes = (cfg->desc_ver == 2u) ? 16u : 8u;
    uint32_t wide_row_stride = cfg->n * wide_elem_bytes;
    uint32_t wide_total_bytes = cfg->rows * wide_row_stride;
    uint32_t shift_row_stride = align8(cfg->n);
    uint32_t shift_total_bytes = cfg->rows * shift_row_stride;
    uint32_t out_row_stride = align8(cfg->n * 2u);
    uint32_t out_total_bytes = cfg->rows * out_row_stride;
    uint32_t scale_total_bytes = cfg->rows * 4u;
    uint32_t tile_weight_stride = groups * 1024u;
    uint32_t tile_profile_stride = 0x1000u;
    uint32_t total_cmds = total_tiles + 1u + total_tiles;
    uint32_t r, t, g, kk, lc;

    reset_model();

    /* Initialize activations & per-row M4TS state (row_scale) */
    for (r = 0u; r < cfg->rows; r++) {
        uint32_t mult_a;
        uint8_t shift_a;
        if (cfg->special_mode == 1) {
            mult_a = 0x40000000u;
            shift_a = 30u;
        } else if (cfg->special_mode == 2 && r == 1u) {
            mult_a = 0x40000000u;
            shift_a = 30u;
        } else {
            mult_a = 0x40000000u | (((r * 0x11111100u) + (next_u32() & 0x3fffff80u)) & 0x3fffff80u);
            shift_a = (uint8_t)(28u + (r % 5u));
        }
        write_m4ts_state(g_l1, MQR_STATE_BASE + r * 64u, total_tiles, mult_a, shift_a, 1.0f);

        for (kk = 0u; kk < cfg->k; kk++) {
            int8_t av;
            if (cfg->special_mode == 1) {
                av = (kk % 4u == 0u) ? (int8_t)-128 : (kk % 4u == 1u) ? (int8_t)127 : (int8_t)1;
            } else if (cfg->special_mode == 2) {
                av = (r == 0u) ? (int8_t)-128 : (int8_t)0;
            } else {
                av = (int8_t)(((int32_t)(next_u32() % 256u)) - 128);
                if (r == 1u) av = (int8_t)(av / 4); /* Dual-A8 distinct dynamic range */
            }
            g_l1[MQR_ACT_BASE + r * act_row_stride + kk] = (uint8_t)av;
        }
    }

    /* Initialize weights and profile for each tile */
    for (t = 0u; t < total_tiles; t++) {
        uint32_t base_col = t * 16u;
        uint32_t tcols = (cfg->n - base_col > 16u) ? 16u : (cfg->n - base_col);
        uint32_t wbase = MQR_WEIGHT_BASE + t * tile_weight_stride;
        uint32_t pbase = MQR_PROFILE_BASE + t * tile_profile_stride;
        uint8_t base_shift = 28u;
        uint32_t group_profile_bytes = (cfg->profile_ver == 3u)
            ? (((tcols + 1u) / 2u) * 8u)
            : (tcols * 8u);

        memset(g_l1 + wbase, 0, tile_weight_stride);
        memset(g_l1 + pbase, 0, 64u + groups * group_profile_bytes);

        put_u32(g_l1, pbase + 0u, NPU_MATRIX_MQR4_MAGIC);
        put_u32(g_l1, pbase + 4u, cfg->profile_ver);
        put_u32(g_l1, pbase + 8u, 128u);
        put_u32(g_l1, pbase + 12u, groups);
        put_u32(g_l1, pbase + 16u, cfg->n);
        put_u32(g_l1, pbase + 20u, cfg->profile_ver == 3u ? base_shift : 0u);
        put_u32(g_l1, pbase + 28u, cfg->profile_ver == 3u ? 4u : 8u);

        for (g = 0u; g < groups; g++) {
            for (lc = 0u; lc < tcols; lc++) {
                uint32_t zp_nib = (lc + g * 3u + t * 5u) & 15u;
                int8_t zp_s = zp_nibble_to_signed(zp_nib);
                uint32_t mult;
                uint8_t shift;

                if (cfg->special_mode == 1) {
                    mult = 0x40000000u;
                    shift = (uint8_t)(30u + (lc % 3u));
                    zp_s = (lc & 1u) ? -8 : 7;
                    zp_nib = (uint32_t)(zp_s & 0x0f);
                } else if (cfg->special_mode == 2) {
                    mult = 0x7fffff80u;
                    shift = 28u;
                    zp_s = -8;
                    zp_nib = 8u;
                } else {
                    mult = 0x40000000u | (next_u32() & 0x3fffff80u);
                    shift = (uint8_t)(base_shift + ((lc + g) % 6u));
                }

                if (cfg->profile_ver == 2u) {
                    uint32_t eaddr = pbase + 64u + (g * tcols + lc) * 8u;
                    put_u32(g_l1, eaddr + 0u, mult);
                    g_l1[eaddr + 4u] = shift;
                    g_l1[eaddr + 5u] = (uint8_t)zp_s;
                } else {
                    uint32_t eaddr = pbase + 64u + g * group_profile_bytes + lc * 4u;
                    uint32_t mant23 = (mult >> 7u) & 0x007fffffu;
                    uint32_t sdelta = (uint32_t)(shift - base_shift) & 0x0fu;
                    uint32_t word = mant23 | ((zp_nib & 0x0fu) << 24u) | (sdelta << 28u);
                    put_u32(g_l1, eaddr, word);
                }

                for (kk = 0u; kk < 128u; kk++) {
                    int8_t w;
                    uint32_t woff = wbase + g * 1024u + (kk / 8u) * 64u + (kk % 8u) * 8u + (lc / 2u);
                    uint8_t nib;
                    if (cfg->special_mode == 1) {
                        w = (lc == 0u) ? 7 : (lc == 1u) ? -8 : (int8_t)(((int32_t)((kk + lc) % 16u)) - 8);
                    } else if (cfg->special_mode == 2) {
                        w = 7;
                    } else {
                        w = (int8_t)(((int32_t)(next_u32() % 16u)) - 8);
                    }
                    nib = (uint8_t)(w & 0x0f);
                    if ((lc & 1u) == 0u) {
                        g_l1[woff] = (uint8_t)((g_l1[woff] & 0xf0u) | nib);
                    } else {
                        g_l1[woff] = (uint8_t)((g_l1[woff] & 0x0fu) | (nib << 4u));
                    }
                }
            }
        }
    }

    /* Emit case header and initial L1 memory regions */
    fprintf(fp, "CASE %d %s\n", case_id, cfg->name);
    fprintf(fp, "MEM_INIT %u\n", 2u + 2u * total_tiles);
    fprintf(fp, "REGION %06x %u\n", MQR_ACT_BASE, act_total_bytes);
    dump_bytes_hex(fp, g_l1 + MQR_ACT_BASE, act_total_bytes);
    fprintf(fp, "REGION %06x %u\n", MQR_STATE_BASE, state_total_bytes);
    dump_bytes_hex(fp, g_l1 + MQR_STATE_BASE, state_total_bytes);
    for (t = 0u; t < total_tiles; t++) {
        uint32_t base_col = t * 16u;
        uint32_t tcols = (cfg->n - base_col > 16u) ? 16u : (cfg->n - base_col);
        uint32_t wbase = MQR_WEIGHT_BASE + t * tile_weight_stride;
        uint32_t pbase = MQR_PROFILE_BASE + t * tile_profile_stride;
        uint32_t group_profile_bytes = (cfg->profile_ver == 3u)
            ? (((tcols + 1u) / 2u) * 8u) : (tcols * 8u);
        uint32_t pbytes = 64u + groups * group_profile_bytes;
        fprintf(fp, "REGION %06x %u\n", wbase, tile_weight_stride);
        dump_bytes_hex(fp, g_l1 + wbase, tile_weight_stride);
        fprintf(fp, "REGION %06x %u\n", pbase, pbytes);
        dump_bytes_hex(fp, g_l1 + pbase, pbytes);
    }

    fprintf(fp, "NUM_CMDS %u\n", total_cmds);

    /* Execute and emit: ACCUM tiles -> REDUCE -> FINAL tiles */
    {
        uint32_t cmd_idx = 0u;

        /* Phase 1: ACCUM per tile */
        for (t = 0u; t < total_tiles; t++) {
            uint32_t base_col = t * 16u;
            uint32_t tcols = (cfg->n - base_col > 16u) ? 16u : (cfg->n - base_col);
            uint32_t group_profile_bytes = (cfg->profile_ver == 3u)
                ? (((tcols + 1u) / 2u) * 8u) : (tcols * 8u);
            npu_matrix_mqr4_desc_t desc;
            npu_matrix_mqr4_trace_t trace;
            uint8_t wire[256];
            uint64_t progress = 0u;
            npu_status_t st;

            memset(&desc, 0, sizeof(desc));
            desc.descriptor_version = cfg->desc_ver;
            desc.first_tile = (t == 0u) ? 1u : 0u;
            desc.last_tile = (t + 1u == total_tiles) ? 1u : 0u;
            desc.rows = cfg->rows;
            desc.n = cfg->n;
            desc.k = cfg->k;
            desc.tile_column_base = base_col;
            desc.tile_columns = tcols;
            desc.phase = NPU_MATRIX_MQR4_PHASE_ACCUM;
            desc.total_tiles = total_tiles;
            desc.source.space = NPU_SPACE_L1; desc.source.dtype = NPU_DTYPE_INT32;
            desc.source.addr = 0u; desc.source.region_bytes = cfg->rows * align8(cfg->k * 4u);
            desc.weights.space = NPU_SPACE_L1; desc.weights.dtype = NPU_DTYPE_INT4;
            desc.weights.addr = MQR_WEIGHT_BASE + t * tile_weight_stride;
            desc.weights.region_bytes = tile_weight_stride;
            desc.profile_space = NPU_SPACE_L1;
            desc.profile_addr = MQR_PROFILE_BASE + t * tile_profile_stride;
            desc.profile_region_bytes = 64u + groups * group_profile_bytes;
            desc.output.space = NPU_SPACE_L1; desc.output.dtype = NPU_DTYPE_INT16;
            desc.output.addr = MQR_OUTPUT_BASE + base_col * 2u;
            desc.output.region_bytes = (cfg->rows == 1u) ? (tcols * 2u) : (out_total_bytes - base_col * 2u);
            desc.activation_codes.space = NPU_SPACE_L1; desc.activation_codes.dtype = NPU_DTYPE_INT8;
            desc.activation_codes.addr = MQR_ACT_BASE;
            desc.activation_codes.region_bytes = act_total_bytes;
            desc.wide_accumulators.space = NPU_SPACE_L1; desc.wide_accumulators.dtype = NPU_DTYPE_INT32;
            desc.wide_accumulators.addr = MQR_WIDE_BASE + base_col * wide_elem_bytes;
            desc.wide_accumulators.region_bytes = (cfg->rows == 1u)
                ? (tcols * wide_elem_bytes) : (wide_total_bytes - base_col * wide_elem_bytes);
            desc.common_shifts.space = NPU_SPACE_L1; desc.common_shifts.dtype = NPU_DTYPE_INT8;
            desc.common_shifts.addr = MQR_SHIFT_BASE + base_col;
            desc.common_shifts.region_bytes = (cfg->rows == 1u)
                ? tcols : (shift_total_bytes - base_col);
            desc.output_scale_space = NPU_SPACE_L1;
            desc.output_scale_addr = MQR_SCALE_BASE;
            desc.output_scale_region_bytes = scale_total_bytes;
            desc.state.space = NPU_SPACE_L1; desc.state.dtype = NPU_DTYPE_INT8;
            desc.state.addr = MQR_STATE_BASE; desc.state.region_bytes = state_total_bytes;
            desc.summaries.space = NPU_SPACE_L1; desc.summaries.dtype = NPU_DTYPE_INT32;
            desc.summaries.addr = MQR_SUMMARY_BASE; desc.summaries.region_bytes = summary_total_bytes;

            build_mqr_wire_desc(wire, &desc);
            st = npu_matrix_mqr4_tiled_execute(&g_model, &desc, &trace, &progress);
            if (st != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "CModel MQR ACCUM failed on case %d (%s) tile %u: status=%d\n",
                        case_id, cfg->name, t, (int)st);
                exit(1);
            }

            fprintf(fp, "CMD %u 47 %" PRIu64 "\n", cmd_idx++, progress);
            fprintf(fp, "DESC\n");
            dump_bytes_hex(fp, wire, 256u);
            fprintf(fp, "CHECK_REGIONS %u\n", 2u * cfg->rows + 2u);
            for (r = 0u; r < cfg->rows; r++) {
                uint32_t wa = MQR_WIDE_BASE + r * wide_row_stride + base_col * wide_elem_bytes;
                uint32_t sa = MQR_SHIFT_BASE + r * shift_row_stride + base_col;
                fprintf(fp, "CHECK %06x %u\n", wa, tcols * wide_elem_bytes);
                dump_bytes_hex(fp, g_l1 + wa, tcols * wide_elem_bytes);
                fprintf(fp, "CHECK %06x %u\n", sa, tcols);
                dump_bytes_hex(fp, g_l1 + sa, tcols);
            }
            fprintf(fp, "CHECK %06x %u\n", MQR_STATE_BASE, state_total_bytes);
            dump_bytes_hex(fp, g_l1 + MQR_STATE_BASE, state_total_bytes);
            fprintf(fp, "CHECK %06x %u\n", MQR_SUMMARY_BASE, summary_total_bytes);
            dump_bytes_hex(fp, g_l1 + MQR_SUMMARY_BASE, summary_total_bytes);
            fprintf(fp, "END_CMD\n");
        }

        /* Phase 2: REDUCE */
        {
            uint32_t tcols0 = (cfg->n > 16u) ? 16u : cfg->n;
            uint32_t group_profile_bytes0 = (cfg->profile_ver == 3u)
                ? (((tcols0 + 1u) / 2u) * 8u) : (tcols0 * 8u);
            npu_matrix_mqr4_desc_t desc;
            npu_matrix_mqr4_trace_t trace;
            uint8_t wire[256];
            uint64_t progress = 0u;
            npu_status_t st;

            memset(&desc, 0, sizeof(desc));
            desc.descriptor_version = cfg->desc_ver;
            desc.first_tile = 1u;
            desc.last_tile = 1u;
            desc.rows = cfg->rows;
            desc.n = cfg->n;
            desc.k = cfg->k;
            desc.tile_column_base = 0u;
            desc.tile_columns = tcols0;
            desc.phase = NPU_MATRIX_MQR4_PHASE_REDUCE;
            desc.total_tiles = total_tiles;
            desc.source.space = NPU_SPACE_L1; desc.source.dtype = NPU_DTYPE_INT32;
            desc.source.addr = 0u; desc.source.region_bytes = cfg->rows * align8(cfg->k * 4u);
            desc.weights.space = NPU_SPACE_L1; desc.weights.dtype = NPU_DTYPE_INT4;
            desc.weights.addr = MQR_WEIGHT_BASE; desc.weights.region_bytes = tile_weight_stride;
            desc.profile_space = NPU_SPACE_L1;
            desc.profile_addr = MQR_PROFILE_BASE;
            desc.profile_region_bytes = 64u + groups * group_profile_bytes0;
            desc.output.space = NPU_SPACE_L1; desc.output.dtype = NPU_DTYPE_INT16;
            desc.output.addr = MQR_OUTPUT_BASE;
            desc.output.region_bytes = (cfg->rows == 1u) ? (tcols0 * 2u) : out_total_bytes;
            desc.activation_codes.space = NPU_SPACE_L1; desc.activation_codes.dtype = NPU_DTYPE_INT8;
            desc.activation_codes.addr = MQR_ACT_BASE; desc.activation_codes.region_bytes = act_total_bytes;
            desc.wide_accumulators.space = NPU_SPACE_L1; desc.wide_accumulators.dtype = NPU_DTYPE_INT32;
            desc.wide_accumulators.addr = MQR_WIDE_BASE;
            desc.wide_accumulators.region_bytes = (cfg->rows == 1u) ? (tcols0 * wide_elem_bytes) : wide_total_bytes;
            desc.common_shifts.space = NPU_SPACE_L1; desc.common_shifts.dtype = NPU_DTYPE_INT8;
            desc.common_shifts.addr = MQR_SHIFT_BASE;
            desc.common_shifts.region_bytes = (cfg->rows == 1u) ? tcols0 : shift_total_bytes;
            desc.output_scale_space = NPU_SPACE_L1;
            desc.output_scale_addr = MQR_SCALE_BASE; desc.output_scale_region_bytes = scale_total_bytes;
            desc.state.space = NPU_SPACE_L1; desc.state.dtype = NPU_DTYPE_INT8;
            desc.state.addr = MQR_STATE_BASE; desc.state.region_bytes = state_total_bytes;
            desc.summaries.space = NPU_SPACE_L1; desc.summaries.dtype = NPU_DTYPE_INT32;
            desc.summaries.addr = MQR_SUMMARY_BASE; desc.summaries.region_bytes = summary_total_bytes;

            build_mqr_wire_desc(wire, &desc);
            st = npu_matrix_mqr4_tiled_execute(&g_model, &desc, &trace, &progress);
            if (st != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "CModel MQR REDUCE failed on case %d (%s): status=%d\n",
                        case_id, cfg->name, (int)st);
                exit(1);
            }

            fprintf(fp, "CMD %u 47 %" PRIu64 "\n", cmd_idx++, progress);
            fprintf(fp, "DESC\n");
            dump_bytes_hex(fp, wire, 256u);
            fprintf(fp, "CHECK_REGIONS 2\n");
            fprintf(fp, "CHECK %06x %u\n", MQR_SCALE_BASE, scale_total_bytes);
            dump_bytes_hex(fp, g_l1 + MQR_SCALE_BASE, scale_total_bytes);
            fprintf(fp, "CHECK %06x %u\n", MQR_STATE_BASE, state_total_bytes);
            dump_bytes_hex(fp, g_l1 + MQR_STATE_BASE, state_total_bytes);
            fprintf(fp, "END_CMD\n");
        }

        /* Phase 3: FINAL per tile */
        for (t = 0u; t < total_tiles; t++) {
            uint32_t base_col = t * 16u;
            uint32_t tcols = (cfg->n - base_col > 16u) ? 16u : (cfg->n - base_col);
            uint32_t group_profile_bytes = (cfg->profile_ver == 3u)
                ? (((tcols + 1u) / 2u) * 8u) : (tcols * 8u);
            npu_matrix_mqr4_desc_t desc;
            npu_matrix_mqr4_trace_t trace;
            uint8_t wire[256];
            uint64_t progress = 0u;
            npu_status_t st;

            memset(&desc, 0, sizeof(desc));
            desc.descriptor_version = cfg->desc_ver;
            desc.first_tile = (t == 0u) ? 1u : 0u;
            desc.last_tile = (t + 1u == total_tiles) ? 1u : 0u;
            desc.rows = cfg->rows;
            desc.n = cfg->n;
            desc.k = cfg->k;
            desc.tile_column_base = base_col;
            desc.tile_columns = tcols;
            desc.phase = NPU_MATRIX_MQR4_PHASE_FINAL;
            desc.total_tiles = total_tiles;
            desc.source.space = NPU_SPACE_L1; desc.source.dtype = NPU_DTYPE_INT32;
            desc.source.addr = 0u; desc.source.region_bytes = cfg->rows * align8(cfg->k * 4u);
            desc.weights.space = NPU_SPACE_L1; desc.weights.dtype = NPU_DTYPE_INT4;
            desc.weights.addr = MQR_WEIGHT_BASE + t * tile_weight_stride;
            desc.weights.region_bytes = tile_weight_stride;
            desc.profile_space = NPU_SPACE_L1;
            desc.profile_addr = MQR_PROFILE_BASE + t * tile_profile_stride;
            desc.profile_region_bytes = 64u + groups * group_profile_bytes;
            desc.output.space = NPU_SPACE_L1; desc.output.dtype = NPU_DTYPE_INT16;
            desc.output.addr = MQR_OUTPUT_BASE + base_col * 2u;
            desc.output.region_bytes = (cfg->rows == 1u) ? (tcols * 2u) : (out_total_bytes - base_col * 2u);
            desc.activation_codes.space = NPU_SPACE_L1; desc.activation_codes.dtype = NPU_DTYPE_INT8;
            desc.activation_codes.addr = MQR_ACT_BASE; desc.activation_codes.region_bytes = act_total_bytes;
            desc.wide_accumulators.space = NPU_SPACE_L1; desc.wide_accumulators.dtype = NPU_DTYPE_INT32;
            desc.wide_accumulators.addr = MQR_WIDE_BASE + base_col * wide_elem_bytes;
            desc.wide_accumulators.region_bytes = (cfg->rows == 1u)
                ? (tcols * wide_elem_bytes) : (wide_total_bytes - base_col * wide_elem_bytes);
            desc.common_shifts.space = NPU_SPACE_L1; desc.common_shifts.dtype = NPU_DTYPE_INT8;
            desc.common_shifts.addr = MQR_SHIFT_BASE + base_col;
            desc.common_shifts.region_bytes = (cfg->rows == 1u)
                ? tcols : (shift_total_bytes - base_col);
            desc.output_scale_space = NPU_SPACE_L1;
            desc.output_scale_addr = MQR_SCALE_BASE; desc.output_scale_region_bytes = scale_total_bytes;
            desc.state.space = NPU_SPACE_L1; desc.state.dtype = NPU_DTYPE_INT8;
            desc.state.addr = MQR_STATE_BASE; desc.state.region_bytes = state_total_bytes;
            desc.summaries.space = NPU_SPACE_L1; desc.summaries.dtype = NPU_DTYPE_INT32;
            desc.summaries.addr = MQR_SUMMARY_BASE; desc.summaries.region_bytes = summary_total_bytes;

            build_mqr_wire_desc(wire, &desc);
            st = npu_matrix_mqr4_tiled_execute(&g_model, &desc, &trace, &progress);
            if (st != NPU_STATUS_SUCCESS) {
                fprintf(stderr, "CModel MQR FINAL failed on case %d (%s) tile %u: status=%d\n",
                        case_id, cfg->name, t, (int)st);
                exit(1);
            }

            fprintf(fp, "CMD %u 47 %" PRIu64 "\n", cmd_idx++, progress);
            fprintf(fp, "DESC\n");
            dump_bytes_hex(fp, wire, 256u);
            fprintf(fp, "CHECK_REGIONS %u\n", cfg->rows);
            for (r = 0u; r < cfg->rows; r++) {
                uint32_t oa = MQR_OUTPUT_BASE + r * out_row_stride + base_col * 2u;
                fprintf(fp, "CHECK %06x %u\n", oa, tcols * 2u);
                dump_bytes_hex(fp, g_l1 + oa, tcols * 2u);
            }
            fprintf(fp, "END_CMD\n");
        }
    }

    fprintf(fp, "END_CASE\n");
}

static int generate_mqr_suite(const char *path)
{
    static const mqr_case_cfg_t cases[] = {
        { "mqr2_prof2_r1_n17_k256_affine",      2u, 2u, 1u, 17u, 256u, 0 },
        { "mqr2_prof3_r1_n16_k256_affine",      2u, 3u, 1u, 16u, 256u, 0 },
        { "mqr3_prof2_r1_n20_k384_affine",      3u, 2u, 1u, 20u, 384u, 0 },
        { "mqr3_prof3_r1_n16_k256_affine",      3u, 3u, 1u, 16u, 256u, 0 },
        { "mqr4_dual_a8_prof2_r2_n16_k256",     4u, 2u, 2u, 16u, 256u, 0 },
        { "mqr4_dual_a8_prof3_r2_n17_k256",     4u, 3u, 2u, 17u, 256u, 0 },
        { "mqr4_batch4_prof3_r4_n16_k256",      4u, 3u, 4u, 16u, 256u, 0 },
        { "mqr3_rne_sat_ties_r1_n16_k256",      3u, 2u, 1u, 16u, 256u, 1 },
        { "mqr4_dual_a8_extreme_zero_r2_n16",   4u, 3u, 2u, 16u, 256u, 2 }
    };
    FILE *fp = fopen(path, "w");
    size_t i;

    if (!fp) {
        perror(path);
        exit(1);
    }
    for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        emit_mqr_case(fp, (int)i, &cases[i]);
    }
    fprintf(fp, "TOTAL_CASES %zu\n", sizeof(cases) / sizeof(cases[0]));
    fclose(fp);
    return (int)(sizeof(cases) / sizeof(cases[0]));
}

int main(int argc, char **argv)
{
    int direct_count;
    int mqr_count;

    if (argc != 3) {
        fprintf(stderr, "Usage: %s <direct_w4a8_vectors.txt> <mqr_vectors.txt>\n", argv[0]);
        return 2;
    }

    direct_count = generate_direct_w4a8_suite(argv[1]);
    mqr_count = generate_mqr_suite(argv[2]);
    printf("GEN_CMODEL_RTL_MATRIX_PARITY_OK direct_cases=%d mqr_cases=%d\n",
           direct_count, mqr_count);
    return 0;
}
