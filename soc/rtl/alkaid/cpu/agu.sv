/*         
 The MIT License (MIT)

 Copyright © 2025 Yusen Wang @yusen.w@qq.com
                                                                         
 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:
                                                                         
 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.
                                                                         
 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
 */

`timescale 1 ns / 1 ps
`include "defines.svh"

// AGU 根据译码信息和源操作数生成访存地址及对齐控制
module agu #(
    parameter bit ENABLE_RV64            = 1'b0,
    parameter bit ENABLE_MISALIGNED_DATA = 1'b0
) (
    input  wire        op_mem,
    input  wire [`DECINFO_WIDTH-1:0] mem_info,
    input  wire [`BUS_ADDR_WIDTH-1:0] mem_addr_i,
    output wire        mem_op_lb_o,
    output wire        mem_op_lh_o,
    output wire        mem_op_lw_o,
    output wire        mem_op_lbu_o,
    output wire        mem_op_lhu_o,
    output wire        mem_op_lwu_o,
    output wire        mem_op_ld_o,
    output wire        mem_op_load_o,
    output wire        mem_op_store_o,
    output wire [`BUS_ADDR_WIDTH-1:0] mem_addr_o,
    output wire [(`BUS_DATA_WIDTH/8)-1:0] mem_wmask_o,
    output wire        misaligned_load_o,
    output wire        misaligned_store_o
);

    localparam int BUS_BYTES = `BUS_DATA_WIDTH / 8;
    localparam int BUS_BYTE_IDX_WIDTH = $clog2(BUS_BYTES);

    // mem_info 中的读写类型控制位
    wire mem_op_lb = mem_info[`DECINFO_MEM_LB];
    wire mem_op_lh = mem_info[`DECINFO_MEM_LH];
    wire mem_op_lw = mem_info[`DECINFO_MEM_LW];
    wire mem_op_lbu = mem_info[`DECINFO_MEM_LBU];
    wire mem_op_lhu = mem_info[`DECINFO_MEM_LHU];
    wire mem_op_lwu;
    wire mem_op_ld;
    wire mem_op_sb = mem_info[`DECINFO_MEM_SB];
    wire mem_op_sh = mem_info[`DECINFO_MEM_SH];
    wire mem_op_sw = mem_info[`DECINFO_MEM_SW];
    wire mem_op_sd;

    generate
        if (ENABLE_RV64) begin : gen_rv64_mem_ops
            assign mem_op_lwu = mem_info[`DECINFO_MEM_LWU];
            assign mem_op_ld  = mem_info[`DECINFO_MEM_LD];
            assign mem_op_sd  = mem_info[`DECINFO_MEM_SD];
        end else begin : gen_rv32_mem_ops
            assign mem_op_lwu = 1'b0;
            assign mem_op_ld  = 1'b0;
            assign mem_op_sd  = 1'b0;
        end
    endgenerate

    assign mem_op_lb_o    = mem_op_lb;
    assign mem_op_lh_o    = mem_op_lh;
    assign mem_op_lw_o    = mem_op_lw;
    assign mem_op_lbu_o   = mem_op_lbu;
    assign mem_op_lhu_o   = mem_op_lhu;
    assign mem_op_lwu_o   = mem_op_lwu;
    assign mem_op_ld_o    = mem_op_ld;
    assign mem_op_load_o  = mem_info[`DECINFO_MEM_OP_LOAD];
    assign mem_op_store_o = mem_info[`DECINFO_MEM_OP_STORE];

    wire [`BUS_ADDR_WIDTH-1:0] mem_addr = mem_addr_i;
    wire [BUS_BYTE_IDX_WIDTH-1:0] mem_addr_index = mem_addr[BUS_BYTE_IDX_WIDTH-1:0];
    wire        valid_op = op_mem;

    // 存储掩码先按地址低位选择基础宽度再左移
    // 非对齐访问由 misaligned_* 信号报告，掩码仍保持截断后的自然结果
    wire [(`BUS_DATA_WIDTH/8)-1:0] sb_mask;
    wire [(`BUS_DATA_WIDTH/8)-1:0] sh_mask;
    wire [(`BUS_DATA_WIDTH/8)-1:0] sw_mask;
    wire [(`BUS_DATA_WIDTH/8)-1:0] sd_mask;

    generate
        if (ENABLE_RV64) begin : gen_rv64_store_masks
            assign sb_mask = 8'b0000_0001 << mem_addr_index;
            assign sh_mask = 8'b0000_0011 << mem_addr_index;
            assign sw_mask = 8'b0000_1111 << mem_addr_index;
            assign sd_mask = 8'b1111_1111;
        end else begin : gen_rv32_store_masks
            assign sb_mask = 4'b0001 << mem_addr_index;
            assign sh_mask = 4'b0011 << mem_addr_index;
            assign sw_mask = 4'b1111;
            assign sd_mask = 4'b0000;
        end
    endgenerate

    wire [(`BUS_DATA_WIDTH/8)-1:0] mem_wmask;
    assign mem_wmask = ({BUS_BYTES{valid_op & mem_op_sb}} & sb_mask) |
                       ({BUS_BYTES{valid_op & mem_op_sh}} & sh_mask) |
                       ({BUS_BYTES{valid_op & mem_op_sw}} & sw_mask) |
                       ({BUS_BYTES{valid_op & mem_op_sd}} & sd_mask);

    assign mem_addr_o = valid_op ? mem_addr : {`BUS_ADDR_WIDTH{1'b0}};
    assign mem_wmask_o = mem_wmask;

    // 根据访问宽度检查地址是否满足对齐要求
    wire misaligned_load_raw = mem_op_load_o & (
        (mem_op_lw_o  && (mem_addr_o[1:0] != 2'b00)) ||
        (mem_op_lwu_o && (mem_addr_o[1:0] != 2'b00)) ||
        (mem_op_ld_o  && (mem_addr_o[2:0] != 3'b000)) ||
        ((mem_op_lh_o | mem_op_lhu_o) && (mem_addr_o[0] != 1'b0))
    );

    wire misaligned_store_raw = mem_op_store_o & (
        (mem_op_sw && (mem_addr_o[1:0] != 2'b00)) ||
        (mem_op_sd && (mem_addr_o[2:0] != 3'b000)) ||
        (mem_op_sh && (mem_addr_o[0] != 1'b0))
    );

    generate
        if (ENABLE_MISALIGNED_DATA && !ENABLE_RV64) begin : gen_rv32_misaligned_data
            assign misaligned_load_o  = 1'b0;
            assign misaligned_store_o = 1'b0;
        end else begin : gen_aligned_exception
            assign misaligned_load_o  = misaligned_load_raw;
            assign misaligned_store_o = misaligned_store_raw;
        end
    endgenerate

endmodule
