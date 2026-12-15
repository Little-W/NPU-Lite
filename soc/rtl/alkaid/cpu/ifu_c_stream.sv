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

`include "defines.svh"

// RVC 压缩指令流整理器模块
// 功能：将 AXI 返回的 32 位取指字转换为对齐的 16 位 RVC 或 32 位标准指令流。
//       模块仅维护一个 16 位高半字暂存寄存器及其 PC，即可处理全部半字对齐与跨字 32 位指令拼接场景；
//       冲刷时丢弃暂存半字，避免跳转修正后残留旧指令路径数据。
module ifu_c_stream (
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        flush_i,       // 流水线冲刷信号（清空暂存半字）
    input  wire                        stall_i,       // 下游 IF/ID 停顿信号
    input  wire [`INST_DATA_WIDTH-1:0] fetch_inst_i,  // 来自 AXI 主机的 32 位取指字
    input  wire [`INST_ADDR_WIDTH-1:0] fetch_addr_i,  // 当前取指字起始地址
    input  wire                        fetch_valid_i, // 当前取指字有效标志
    output wire                        fetch_stall_o, // 反馈给 AXI 主机的背压停顿信号
    output wire [`INST_DATA_WIDTH-1:0] inst_o,        // 整理后的指令输出（压缩指令位于低 16 位）
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o,   // 整理后的指令对应 PC
    output wire                        inst_len_2_o,  // 当前输出为 16 位压缩指令标志
    output wire                        inst_valid_o   // 输出指令有效标志
);

    // 暂存上一取指字尚未消费的高半字及其对应 PC
    logic                        upper_valid;
    logic [15:0]                 upper_half;
    logic [`INST_ADDR_WIDTH-1:0] upper_pc;

    // 半字拆分与指令长度判定（低两位为 2'b11 表示 32 位指令）
    logic        pending_is_32;
    logic        fetch_starts_upper;
    logic [15:0] fetch_low_half;
    logic [15:0] fetch_high_half;
    logic        fetch_low_is_32;
    logic        fetch_high_is_32;

    assign pending_is_32      = (upper_half[1:0] == 2'b11);
    assign fetch_starts_upper = fetch_addr_i[1];
    assign fetch_low_half     = fetch_inst_i[15:0];
    assign fetch_high_half    = fetch_inst_i[31:16];
    assign fetch_low_is_32    = (fetch_low_half[1:0] == 2'b11);
    assign fetch_high_is_32   = (fetch_high_half[1:0] == 2'b11);

    // 候选输出指令拼装（小端序：低地址半字位于低 16 位）
    logic [31:0] pending_full_inst;
    logic [31:0] direct_full_inst;
    logic [31:0] pending_compressed_inst;
    logic [31:0] fetch_upper_compressed_inst;
    logic [31:0] fetch_low_compressed_inst;

    assign pending_full_inst           = {fetch_low_half, upper_half};
    assign direct_full_inst            = fetch_inst_i;
    assign pending_compressed_inst     = {16'b0, upper_half};
    assign fetch_upper_compressed_inst = {16'b0, fetch_high_half};
    assign fetch_low_compressed_inst   = {16'b0, fetch_low_half};

    // 五类互斥的输出判定条件
    logic output_pending_compressed;
    logic output_pending_full;
    logic output_fetch_upper_compressed;
    logic output_fetch_low_compressed;
    logic output_fetch_low_full;

    assign output_pending_compressed =
        upper_valid && !pending_is_32;
    assign output_pending_full =
        upper_valid && pending_is_32 && fetch_valid_i;
    assign output_fetch_upper_compressed =
        !upper_valid && fetch_valid_i && fetch_starts_upper && !fetch_high_is_32;
    assign output_fetch_low_compressed =
        !upper_valid && fetch_valid_i && !fetch_starts_upper && !fetch_low_is_32;
    assign output_fetch_low_full =
        !upper_valid && fetch_valid_i && !fetch_starts_upper && fetch_low_is_32;

    // 下游未停顿且满足任一输出条件时置位有效标志
    assign inst_valid_o =
        !stall_i &&
        (output_pending_compressed || output_pending_full ||
         output_fetch_upper_compressed || output_fetch_low_compressed ||
         output_fetch_low_full);

    // 优先输出跨字拼接的 32 位指令，其余按当前半字类型选择
    assign inst_o =
        output_pending_full           ? pending_full_inst :
        output_fetch_low_full         ? direct_full_inst :
        output_pending_compressed     ? pending_compressed_inst :
        output_fetch_upper_compressed ? fetch_upper_compressed_inst :
                                        fetch_low_compressed_inst;

    // 若从暂存半字发射，则使用其配对保存的 upper_pc
    assign inst_addr_o = upper_valid ? upper_pc : fetch_addr_i;

    assign inst_len_2_o =
        output_pending_compressed || output_fetch_upper_compressed ||
        output_fetch_low_compressed;

    // 暂存半字本身为完整 16 位指令时需先消费它，因此对 AXI 取指流施加背压
    assign fetch_stall_o = stall_i || (upper_valid && !pending_is_32);

    // 三类需要把当前取指字高半字写入暂存器的条件
    logic accept_fetch;
    logic save_upper_from_low_compressed;
    logic save_upper_from_upper_full;
    logic save_upper_from_pending_full;

    assign accept_fetch = fetch_valid_i && !fetch_stall_o;
    assign save_upper_from_low_compressed =
        accept_fetch && !upper_valid && !fetch_starts_upper && !fetch_low_is_32;
    assign save_upper_from_upper_full =
        accept_fetch && !upper_valid && fetch_starts_upper && fetch_high_is_32;
    assign save_upper_from_pending_full =
        accept_fetch && upper_valid && pending_is_32;

    // 暂存高半字有效位状态机
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            upper_valid <= 1'b0;
        end else if (flush_i) begin
            upper_valid <= 1'b0;
        end else if (!stall_i) begin
            if (output_pending_compressed) begin
                upper_valid <= 1'b0;
            end else if (save_upper_from_low_compressed ||
                         save_upper_from_upper_full ||
                         save_upper_from_pending_full) begin
                upper_valid <= 1'b1;
            end else if (output_fetch_low_full || output_fetch_upper_compressed) begin
                upper_valid <= 1'b0;
            end
        end
    end

    // 暂存高半字数据及配对 PC 寄存器
    always_ff @(posedge clk) begin
        if (!stall_i) begin
            if (save_upper_from_low_compressed) begin
                // 该分支保证 fetch_addr_i[1:0] == 2'b00，加 2 直接用位拼接实现，省去加法器
                upper_half <= fetch_high_half;
                upper_pc   <= {fetch_addr_i[`INST_ADDR_WIDTH-1:2], 2'b10};
            end else if (save_upper_from_upper_full) begin
                // 高半字为 32 位指令起始，需等待下一取指字的低半字拼接
                upper_half <= fetch_high_half;
                upper_pc   <= fetch_addr_i;
            end else if (save_upper_from_pending_full) begin
                // 跨字 32 位指令拼接完成后，保留当前字高半字并递进 PC+4
                upper_half <= fetch_high_half;
                upper_pc   <= {upper_pc[`INST_ADDR_WIDTH-1:2] + {{(`INST_ADDR_WIDTH-3){1'b0}}, 1'b1},
                               upper_pc[1:0]};
            end
        end
    end

endmodule
