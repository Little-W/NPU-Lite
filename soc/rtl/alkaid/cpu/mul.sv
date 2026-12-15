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

// ============================================================================
// 模块名称：mul（多架构整数乘法执行单元）
// 功能说明：按数据宽度与配置参数隔离生成对应乘法器架构：
//           1. RV64 迭代模式（默认）：MULW 走 1 拍快速 32x32 通道，MUL/MULH* 逐块
//              16x16 迭代累加；采用 64 位高位符号恢复替代 128 位补码加法器，
//              以 1-bit op_low_q 替代 4-bit op_q，零 IPC 损失。
//           2. RV32 单周期模式（P3）：33x33 有符号单拍 DSP 乘积寄存。
//           3. RV32 面积迭代模式：17x17 快速低位 DSP + 4 拍迭代 17x17 共享 DSP。
//           4. 分段吞吐模式：17x17 并行部分积 + 行归约流水线。
// ============================================================================
module mul #(
    // 默认面积配置在 RV32 下复用一个 DSP 完成四次 17x17 部分积计算，并配一个 17x17 快速低位 DSP
    parameter bit AREA_OPT             = 1'b0,
    // 默认 RV64 使用迭代实现；置 1 时启用分段并行 RV64 实现
    parameter bit USE_SEGMENTED_RV64   = 1'b0,
    // P3 在 RV32 下使用单拍寄存完整 33x33 有符号乘积
    parameter bit SINGLE_CYCLE_RV32    = 1'b0,
    // P3 仅保留提交编号，WBU 从 HDU 编号表取得目的寄存器
    parameter bit COMPACT_STAGE3_WADDR = 1'b0
) (
    input  logic                        clk,               // 系统时钟
    input  logic                        rst_n,             // 低有效异步复位

    // 来自执行控制单元的输入
    input  logic [ `REG_DATA_WIDTH-1:0] multiplicand_i,    // 被乘数
    input  logic [ `REG_DATA_WIDTH-1:0] multiplier_i,      // 乘数
    // 宽松操作数捕获有效位：仅驱动快速 DSP 输入寄存器，避免宽操作数分类进入 DSP CE
    input  logic                        operand_capture_i, // 快速通道操作数捕获使能
    input  logic                        valid_in,          // 乘法请求有效
    input  logic                        ctrl_ready_i,      // 写回端就绪信号
    input  logic [                 3:0] op_i,              // 操作编码（MUL/MULH/MULHSU/MULHU/MULW）
    input  logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_i,       // 目的寄存器地址
    input  logic [`COMMIT_ID_WIDTH-1:0] commit_id_i,       // 提交编号

    // 输出到执行控制单元
    output logic [ `REG_DATA_WIDTH-1:0] result_o,          // 乘法结果
    output logic                        valid_o,           // 结果有效信号
    output wire                         valid_nonzero_o,   // 结果有效且目的寄存器非零（已寄存）
    output logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_o,       // 写回目的寄存器地址
    output logic [`COMMIT_ID_WIDTH-1:0] commit_id_o,       // 写回提交编号
    output logic                        ready_o,           // 输入接收就绪
    output logic                        fast_ready_o,      // 快速通道就绪（仅含状态位）
    output logic                        slow_ready_o       // 慢速通道就绪（仅含状态位）
);

    // 预寄存结果有效且 rd != x0 标志，消除旁路与写回使能发射侧 5 位非零比较 LUT
    logic valid_nonzero_q;
    assign valid_nonzero_o = valid_nonzero_q;

    generate
        if ((`REG_DATA_WIDTH == 64) && !USE_SEGMENTED_RV64) begin : gen_rv64_iter
            // ----------------------------------------------------------------
            // RV64 默认迭代乘法器：MULW 1 拍快速完成，MUL/MULH* 16 拍 16x16 累加
            // ----------------------------------------------------------------
            localparam int PRODUCT_WIDTH = 128;
            localparam int PART_WIDTH    = 32;
            localparam int COL_SUM_WIDTH = 36;

            localparam logic [2:0] ST_IDLE   = 3'd0;
            localparam logic [2:0] ST_ITER   = 3'd1;
            localparam logic [2:0] ST_RESULT = 3'd2;
            localparam logic [2:0] ST_PREP   = 3'd4;

            // 状态机与流水化对角线 36-bit 累加数据通路寄存器
            logic [                2:0] state_q;
            logic                       op_low_q;                  // 1 表示 MUL（低 64 位），0 表示 MULH*（高 64 位）
            logic                       op_high_q;                 // 1 表示 MULH/MULHSU/MULHU（高 64 位）
            logic                       op_word_q;                 // 1 表示 MULW（低 32 位符号扩展）
            logic                       mcand_signed_q;            // ST_PREP 锁存的被乘数有符号标志
            logic                       mplier_signed_q;           // ST_PREP 锁存的乘数有符号标志
            logic                       result_sign_q;             // 高位有符号乘法结果取负标志
            logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_q;              // 迭代期间锁存的目的寄存器地址
            logic                        reg_waddr_nonzero_q;      // 迭代期间锁存的目的寄存器非零标志
            logic [`COMMIT_ID_WIDTH-1:0] commit_id_q;              // 迭代期间锁存的提交编号
            logic [               63:0] multiplicand_abs_q;        // 被乘数绝对值
            logic [               63:0] multiplier_abs_q;          // 乘数绝对值
            logic [  PRODUCT_WIDTH-1:0] product_acc_q;             // 128 位完整乘积寄存（由低 96 位移位+末列 32 位拼装）
            logic [  COL_SUM_WIDTH-1:0] col_sum_q;                 // 当前对角线权重的 36 位列累加器
            logic [                2:0] mul_diag_q;                // 乘法级对角线编号 (0..6)
            logic [                1:0] mul_row_q;                 // 乘法级行索引 (0..3)
            logic [                2:0] acc_diag_q;                // 累加级对角线编号 (0..6)
            logic [                1:0] acc_row_q;                 // 累加级行索引 (0..3)
            logic                       acc_valid_q;               // 累加级流水有效标志
            logic                       mul_done_q;                // 乘法级完成标志（下一拍完成末次累加）
            logic [   PART_WIDTH-1:0] iter_part_q;               // 16x16 部分积流水寄存器（隔离乘法与加法）
            // 提前一拍预选下一对 16 位分块，使 64 位选块多路器脱离 16x16 乘法路径
            logic [               15:0] iter_multiplicand_chunk_q;
            logic [               15:0] iter_multiplier_chunk_q;
            // 快速 MULW 与慢速 64 位结果分寄存器存放，符号扩展放在输出端
            logic [               31:0] fast_result_q;
            logic [               63:0] slow_result_q;
            logic                       result_fast_q;

            // 输入符号解码与 ST_PREP 寄存器级绝对值预处理（采用原生 64-bit CARRY4 递增，
            // 彻底脱离 EXU 旁路发射关键路径；MUL/MULHU 无需取绝对值，零额外周期开销）
            logic        op_mulh;
            logic        op_mulhsu;
            logic        mcand_signed;
            logic        mplier_signed;
            logic        need_signed_prep;
            logic        prep_mcand_neg;
            logic        prep_mplier_neg;
            logic [63:0] prep_mcand_abs;
            logic [63:0] prep_mplier_abs;

            assign op_mulh          = (op_i == 4'b0010);
            assign op_mulhsu        = (op_i == 4'b0100);
            assign mcand_signed     = op_mulh | op_mulhsu;
            assign mplier_signed    = op_mulh;
            assign need_signed_prep = mcand_signed | mplier_signed;

            assign prep_mcand_neg   = mcand_signed_q  & multiplicand_abs_q[63];
            assign prep_mplier_neg  = mplier_signed_q & multiplier_abs_q[63];
            assign prep_mcand_abs   = prep_mcand_neg  ? ((~multiplicand_abs_q) + 64'd1) : multiplicand_abs_q;
            assign prep_mplier_abs  = prep_mplier_neg ? ((~multiplier_abs_q)   + 64'd1) : multiplier_abs_q;

            // 32 位结果有符号扩展至 64 位
            function automatic logic [63:0] sext32(input logic [31:0] data);
                sext32 = 64'($signed(data));
            endfunction

            // MULW 仅取低 32 位乘积，直接 32x32 截断便于综合映射低位逻辑
            function automatic logic [31:0] low32_from_operands(
                input logic [63:0] multiplicand,
                input logic [63:0] multiplier
            );
                logic [63:0] low_product;
                low_product         = multiplicand[31:0] * multiplier[31:0];
                low32_from_operands = low_product[31:0];
            endfunction

            // 按 2-bit 索引选取 64 位操作数中的 16 位分块
            function automatic logic [15:0] select_chunk64(
                input logic [63:0] data,
                input logic [ 1:0] idx
            );
                unique case (idx)
                    2'd0:    select_chunk64 = data[15:0];
                    2'd1:    select_chunk64 = data[31:16];
                    2'd2:    select_chunk64 = data[47:32];
                    default: select_chunk64 = data[63:48];
                endcase
            endfunction

            // 组合计算路径：MULW 快速低位、流水化 16x16 乘法、36 位列累加与 64 位高位符号恢复
            logic                     fast_low_op;
            logic                     input_fire;
            logic [             31:0] fast_low_result;
            logic [   PART_WIDTH-1:0] iter_part_product;
            logic [COL_SUM_WIDTH-1:0] col_sum_next;
            logic [              1:0] mul_row_end;
            logic                     mul_diag_done;
            logic                     mul_last_iter;
            logic [              2:0] mul_diag_next;
            logic [              1:0] mul_row_next;
            logic [              1:0] mul_col_next;
            logic [              1:0] acc_row_end;
            logic                     acc_diag_done;

            // MUL 与 MULHU 的 result_sign_q 恒为 0；仅 MULH/MULHSU 需符号恢复且只取高 64 位
            // (-{H, L})[127:64] == (~H) + (L == 0 ? 1 : 0)，用并行原生 64 位 CARRY4 替代 LUT 链
            logic                     low64_is_zero;
            logic [             63:0] high64_neg_inc;
            logic [             63:0] high64_signed;
            logic [             63:0] slow_result_next;

            assign fast_low_op       = (op_i == 4'b0011);
            assign input_fire        = valid_in && ready_o;
            assign fast_low_result   = low32_from_operands(multiplicand_i, multiplier_i);
            assign iter_part_product = iter_multiplicand_chunk_q * iter_multiplier_chunk_q;
            assign col_sum_next      = col_sum_q + {{(COL_SUM_WIDTH-PART_WIDTH){1'b0}}, iter_part_q};

            assign mul_row_end   = (mul_diag_q <= 3'd3) ? mul_diag_q[1:0] : 2'd3;
            assign mul_diag_done = (mul_row_q == mul_row_end);
            assign mul_last_iter = (mul_diag_q == 3'd6) && mul_diag_done;
            assign mul_diag_next = mul_diag_done ? (mul_diag_q + 3'd1) : mul_diag_q;
            assign mul_row_next  = mul_diag_done ?
                                   ((mul_diag_next <= 3'd3) ? 2'd0 : (mul_diag_next[1:0] - 2'd3)) :
                                   (mul_row_q + 2'd1);
            assign mul_col_next  = mul_diag_next[1:0] - mul_row_next;

            assign acc_row_end   = (acc_diag_q <= 3'd3) ? acc_diag_q[1:0] : 2'd3;
            assign acc_diag_done = (acc_row_q == acc_row_end);

            assign low64_is_zero     = (product_acc_q[63:0] == 64'd0);
            assign high64_neg_inc    = (~product_acc_q[127:64]) + 64'd1;
            assign high64_signed     = (result_sign_q && low64_is_zero) ? high64_neg_inc :
                                       result_sign_q                    ? ~product_acc_q[127:64] :
                                                                          product_acc_q[127:64];
            assign slow_result_next  = op_word_q ? sext32(product_acc_q[31:0]) :
                                       op_low_q  ? product_acc_q[63:0] :
                                       op_high_q ? high64_signed :
                                                   64'd0;

            assign fast_ready_o = (state_q == ST_IDLE) && ctrl_ready_i;
            assign slow_ready_o = fast_ready_o;
            assign ready_o      = fast_ready_o;
            assign result_o     = result_fast_q ? sext32(fast_result_q) : slow_result_q;

            // 控制状态机时序逻辑
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state_q         <= ST_IDLE;
                    valid_o         <= 1'b0;
                    valid_nonzero_q <= 1'b0;
                end else begin
                    if (valid_o && ctrl_ready_i) begin
                        valid_o         <= 1'b0;
                        valid_nonzero_q <= 1'b0;
                    end

                    unique case (state_q)
                        ST_IDLE: begin
                            if (input_fire) begin
                                if (fast_low_op) begin
                                    valid_o         <= 1'b1;
                                    valid_nonzero_q <= (reg_waddr_i != `ZeroReg);
                                end else begin
                                    valid_o         <= 1'b0;
                                    valid_nonzero_q <= 1'b0;
                                    state_q         <= need_signed_prep ? ST_PREP : ST_ITER;
                                end
                            end
                        end

                        ST_PREP: begin
                            state_q <= ST_ITER;
                        end

                        ST_ITER: begin
                            if (mul_done_q) begin
                                state_q <= ST_RESULT;
                            end
                        end

                        ST_RESULT: begin
                            valid_o         <= 1'b1;
                            valid_nonzero_q <= reg_waddr_nonzero_q;
                            state_q         <= ST_IDLE;
                        end

                        default: begin
                            state_q         <= ST_IDLE;
                            valid_o         <= 1'b0;
                            valid_nonzero_q <= 1'b0;
                        end
                    endcase
                end
            end

            // 数据通路打拍寄存器
            always_ff @(posedge clk) begin
                unique case (state_q)
                    ST_IDLE: begin
                        if (input_fire) begin
                            if (fast_low_op) begin
                                fast_result_q <= fast_low_result;
                                result_fast_q <= 1'b1;
                                reg_waddr_o   <= reg_waddr_i;
                                commit_id_o   <= commit_id_i;
                            end else begin
                                reg_waddr_q               <= reg_waddr_i;
                                reg_waddr_nonzero_q       <= (reg_waddr_i != `ZeroReg);
                                commit_id_q               <= commit_id_i;
                                op_low_q                  <= (op_i == 4'b0001);
                                op_high_q                 <= (op_i == 4'b0010) || (op_i == 4'b0100) || (op_i == 4'b1000);
                                op_word_q                 <= (op_i == 4'b0011);
                                mcand_signed_q            <= mcand_signed;
                                mplier_signed_q           <= mplier_signed;
                                result_sign_q             <= 1'b0;
                                // 发射拍直接锁存原始操作数（零 64 位加法器），有符号 MULH/MULHSU 在 ST_PREP 取绝对值
                                multiplicand_abs_q        <= multiplicand_i;
                                multiplier_abs_q          <= multiplier_i;
                                product_acc_q             <= {PRODUCT_WIDTH{1'b0}};
                                col_sum_q                 <= {COL_SUM_WIDTH{1'b0}};
                                mul_diag_q                <= 3'd0;
                                mul_row_q                 <= 2'd0;
                                acc_diag_q                <= 3'd0;
                                acc_row_q                 <= 2'd0;
                                acc_valid_q               <= 1'b0;
                                mul_done_q                <= 1'b0;
                                // MUL/MULHU 首拍 ST_ITER 直接消费 (0,0) 分块，无额外气泡
                                iter_multiplicand_chunk_q <= multiplicand_i[15:0];
                                iter_multiplier_chunk_q   <= multiplier_i[15:0];
                            end
                        end
                    end

                    ST_PREP: begin
                        result_sign_q             <= prep_mcand_neg ^ prep_mplier_neg;
                        multiplicand_abs_q        <= prep_mcand_abs;
                        multiplier_abs_q          <= prep_mplier_abs;
                        iter_multiplicand_chunk_q <= prep_mcand_abs[15:0];
                        iter_multiplier_chunk_q   <= prep_mplier_abs[15:0];
                    end

                    ST_ITER: begin
                        if (!mul_done_q) begin
                            iter_part_q <= iter_part_product;
                            acc_valid_q <= 1'b1;
                            if (mul_last_iter) begin
                                mul_done_q <= 1'b1;
                            end else begin
                                iter_multiplicand_chunk_q <= select_chunk64(multiplicand_abs_q, mul_row_next);
                                iter_multiplier_chunk_q   <= select_chunk64(multiplier_abs_q,   mul_col_next);
                                mul_diag_q                <= mul_diag_next;
                                mul_row_q                 <= mul_row_next;
                            end
                        end
                        if (mul_done_q) begin
                            product_acc_q <= {col_sum_next[31:0], product_acc_q[95:0]};
                        end else if (acc_valid_q) begin
                            if (acc_diag_done) begin
                                product_acc_q[95:0] <= {col_sum_next[15:0], product_acc_q[95:16]};
                                col_sum_q           <= {16'd0, col_sum_next[COL_SUM_WIDTH-1:16]};
                                acc_diag_q          <= acc_diag_q + 3'd1;
                                acc_row_q           <= (acc_diag_q + 3'd1 <= 3'd3) ? 2'd0 : (acc_diag_q[1:0] - 2'd2);
                            end else begin
                                col_sum_q <= col_sum_next;
                                acc_row_q <= acc_row_q + 2'd1;
                            end
                        end
                    end

                    ST_RESULT: begin
                        slow_result_q <= slow_result_next;
                        result_fast_q <= 1'b0;
                        reg_waddr_o   <= reg_waddr_q;
                        commit_id_o   <= commit_id_q;
                    end

                    default: begin
                    end
                endcase
            end

        end else if (SINGLE_CYCLE_RV32 && (`REG_DATA_WIDTH == 32)) begin : gen_rv32_single_cycle
            // ----------------------------------------------------------------
            // RV32 P3 单周期乘法器：共享 33x33 有符号 DSP，输出端按指令选择高低 32 位
            // ----------------------------------------------------------------
            logic               op_mulh;
            logic               op_mulhsu;
            logic signed [32:0] multiplicand_ext;
            logic signed [32:0] multiplier_ext;
            logic signed [65:0] product_ext;
            logic        [63:0] product_bits;
            logic               input_fire;

            assign op_mulh          = (op_i == 4'b0010);
            assign op_mulhsu        = (op_i == 4'b0100);
            assign multiplicand_ext = (op_mulh || op_mulhsu) ?
                                      $signed({multiplicand_i[31], multiplicand_i}) :
                                      $signed({1'b0, multiplicand_i});
            assign multiplier_ext   = op_mulh ?
                                      $signed({multiplier_i[31], multiplier_i}) :
                                      $signed({1'b0, multiplier_i});
            assign product_ext      = multiplicand_ext * multiplier_ext;
            assign product_bits     = product_ext[63:0];

            assign ready_o      = ctrl_ready_i;
            assign fast_ready_o = ctrl_ready_i;
            assign slow_ready_o = ctrl_ready_i;
            assign input_fire   = valid_in && ready_o;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    valid_o         <= 1'b0;
                    valid_nonzero_q <= 1'b0;
                end else if (ctrl_ready_i) begin
                    valid_o         <= input_fire;
                    valid_nonzero_q <= input_fire && !COMPACT_STAGE3_WADDR && (reg_waddr_i != `ZeroReg);
                    if (input_fire) begin
                        unique case (op_i)
                            4'b0001,
                            4'b0011: result_o <= product_bits[31:0];
                            4'b0010,
                            4'b0100,
                            4'b1000: result_o <= product_bits[63:32];
                            default: result_o <= `ZeroWord;
                        endcase
                        reg_waddr_o <= COMPACT_STAGE3_WADDR ? `ZeroReg : reg_waddr_i;
                        commit_id_o <= commit_id_i;
                    end
                end
            end

        end else if (AREA_OPT) begin : gen_rv32_area_iter
            // ----------------------------------------------------------------
            // RV32 面积优先模式：17x17 快速低位 DSP + 4 拍迭代 17x17 共享 DSP
            // ----------------------------------------------------------------
            localparam logic [2:0] ST_IDLE = 3'b000;
            localparam logic [2:0] ST_HOLD = 3'b001;
            localparam logic [2:0] ST_WAIT = 3'b010;
            localparam logic [2:0] ST_P00  = 3'b100;
            localparam logic [2:0] ST_P01  = 3'b101;
            localparam logic [2:0] ST_P10  = 3'b110;
            localparam logic [2:0] ST_P11  = 3'b111;

            // 状态与迭代分块打拍寄存器
            logic [                 2:0] state_q;
            logic                        high_result_q;
            logic signed [         16:0] iter_multiplicand_q;
            logic signed [         16:0] high_multiplicand_q;
            logic [                15:0] multiplier_low_q;
            logic signed [         16:0] multiplier_high_q;
            logic signed [         16:0] iter_multiplier_q;
            logic signed [         33:0] column_sum_q;

            // 快速 17x17 低位通道与共享元数据寄存
            logic                        fast_valid_q;
            logic signed [         16:0] fast_multiplicand_q;
            logic signed [         16:0] fast_multiplier_q;
            logic [ `REG_ADDR_WIDTH-1:0] input_reg_waddr_q;
            logic                        input_reg_waddr_nonzero_q;
            logic [`COMMIT_ID_WIDTH-1:0] input_commit_id_q;

            // 快速低位分类与 17 位有符号操作数构造
            logic               op_mulh;
            logic               op_mulhsu;
            logic               low_result_op;
            logic               multiplicand_sext16;
            logic               multiplier_sext16;
            logic               multiplicand_zext16;
            logic               multiplier_zext16;
            logic               fast_low_op;
            logic signed [16:0] fast_low_multiplicand;
            logic signed [16:0] fast_low_multiplier;
            logic signed [33:0] fast_product;
            logic               fast_stage_ready;

            assign op_mulh             = (op_i == 4'b0010);
            assign op_mulhsu           = (op_i == 4'b0100);
            assign low_result_op       = (op_i == 4'b0001) || (op_i == 4'b0011);
            assign multiplicand_sext16 = (multiplicand_i[31:16] == {16{multiplicand_i[15]}});
            assign multiplier_sext16   = (multiplier_i[31:16]   == {16{multiplier_i[15]}});
            assign multiplicand_zext16 = (multiplicand_i[31:16] == 16'd0);
            assign multiplier_zext16   = (multiplier_i[31:16]   == 16'd0);
            assign fast_low_op         = low_result_op &&
                                         (multiplicand_sext16 || multiplicand_zext16) &&
                                         (multiplier_sext16   || multiplier_zext16);
            assign fast_low_multiplicand = multiplicand_sext16 ?
                                           $signed({multiplicand_i[15], multiplicand_i[15:0]}) :
                                           $signed({1'b0, multiplicand_i[15:0]});
            assign fast_low_multiplier   = multiplier_sext16 ?
                                           $signed({multiplier_i[15], multiplier_i[15:0]}) :
                                           $signed({1'b0, multiplier_i[15:0]});
            assign fast_product        = fast_multiplicand_q * fast_multiplier_q;
            assign fast_stage_ready    = !fast_valid_q || ctrl_ready_i;

            assign fast_ready_o = (state_q == ST_IDLE) && fast_stage_ready;
            assign slow_ready_o = fast_ready_o;
            assign ready_o      = fast_ready_o;

            logic               input_fire;
            logic               fast_input_fire;
            logic               slow_input_fire;
            logic signed [33:0] iter_part_product;
            logic signed [33:0] column_carry;
            logic signed [33:0] column_sum_next;

            assign input_fire        = valid_in && ready_o;
            assign fast_input_fire   = input_fire && fast_low_op;
            assign slow_input_fire   = input_fire && !fast_low_op;
            assign iter_part_product = iter_multiplicand_q * iter_multiplier_q;
            // 奇数阶段（P01/P11，state_q[0]=1）采用右移 16 位进位，偶数阶段采用完整跨列和
            assign column_carry      = state_q[0] ? (column_sum_q >>> 16) : column_sum_q;
            assign column_sum_next   = iter_part_product + column_carry;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state_q         <= ST_IDLE;
                    valid_o         <= 1'b0;
                    valid_nonzero_q <= 1'b0;
                    fast_valid_q    <= 1'b0;
                end else begin
                    if (fast_stage_ready) begin
                        fast_valid_q <= fast_input_fire;
                    end

                    if (ctrl_ready_i) begin
                        valid_o         <= 1'b0;
                        valid_nonzero_q <= 1'b0;
                        if ((state_q == ST_IDLE) && fast_valid_q) begin
                            valid_o         <= 1'b1;
                            valid_nonzero_q <= input_reg_waddr_nonzero_q;
                        end
                    end

                    case (state_q)
                        ST_IDLE: begin
                            if (ctrl_ready_i && fast_valid_q) begin
                                result_o    <= fast_product[31:0];
                                reg_waddr_o <= input_reg_waddr_q;
                                commit_id_o <= input_commit_id_q;
                            end

                            if (slow_input_fire) begin
                                high_result_q       <= (op_i == 4'b0010) || (op_i == 4'b0100) || (op_i == 4'b1000);
                                iter_multiplicand_q <= $signed({1'b0, multiplicand_i[15:0]});
                                high_multiplicand_q <= $signed({(op_mulh || op_mulhsu) && multiplicand_i[31], multiplicand_i[31:16]});
                                multiplier_low_q    <= multiplier_i[15:0];
                                multiplier_high_q   <= $signed({op_mulh && multiplier_i[31], multiplier_i[31:16]});
                                iter_multiplier_q   <= $signed({1'b0, multiplier_i[15:0]});
                                column_sum_q        <= 34'sd0;
                                state_q             <= (!fast_valid_q && ctrl_ready_i) ? ST_P00 : ST_WAIT;
                            end
                        end

                        ST_WAIT: begin
                            if (ctrl_ready_i) begin
                                state_q <= ST_P00;
                            end
                        end

                        ST_P00: begin
                            column_sum_q      <= column_sum_next;
                            result_o[15:0]    <= column_sum_next[15:0];
                            iter_multiplier_q <= multiplier_high_q;
                            state_q           <= ST_P01;
                        end

                        ST_P01: begin
                            column_sum_q        <= column_sum_next;
                            iter_multiplicand_q <= high_multiplicand_q;
                            iter_multiplier_q   <= $signed({1'b0, multiplier_low_q});
                            state_q             <= ST_P10;
                        end

                        ST_P10: begin
                            column_sum_q      <= column_sum_next;
                            result_o[31:16]   <= column_sum_next[15:0];
                            iter_multiplier_q <= multiplier_high_q;
                            state_q           <= ST_P11;
                        end

                        ST_P11: begin
                            if (high_result_q) begin
                                result_o <= column_sum_next[31:0];
                            end
                            reg_waddr_o     <= input_reg_waddr_q;
                            commit_id_o     <= input_commit_id_q;
                            valid_o         <= 1'b1;
                            valid_nonzero_q <= input_reg_waddr_nonzero_q;
                            state_q         <= ST_HOLD;
                        end

                        ST_HOLD: begin
                            if (ctrl_ready_i) begin
                                valid_o         <= 1'b0;
                                valid_nonzero_q <= 1'b0;
                                state_q         <= ST_IDLE;
                            end
                        end

                        default: begin
                            state_q         <= ST_IDLE;
                            valid_o         <= 1'b0;
                            valid_nonzero_q <= 1'b0;
                            fast_valid_q    <= 1'b0;
                        end
                    endcase
                end
            end

            always_ff @(posedge clk) begin
                if (operand_capture_i && fast_stage_ready) begin
                    fast_multiplicand_q <= fast_low_multiplicand;
                    fast_multiplier_q   <= fast_low_multiplier;
                end

                if (input_fire) begin
                    input_reg_waddr_q         <= reg_waddr_i;
                    input_reg_waddr_nonzero_q <= (reg_waddr_i != `ZeroReg);
                    input_commit_id_q         <= commit_id_i;
                end
            end

        end else begin : gen_segmented
            // ----------------------------------------------------------------
            // 分段吞吐模式：17x17 并行部分积 + 行归约流水线 + 17x17 快速低位通道
            // ----------------------------------------------------------------
            localparam int CHUNK_WIDTH    = 16;
            localparam int CHUNK_COUNT    = `REG_DATA_WIDTH / CHUNK_WIDTH;
            localparam int PART_COUNT     = CHUNK_COUNT * CHUNK_COUNT;
            localparam int PRODUCT_WIDTH  = 2 * `REG_DATA_WIDTH;
            localparam int PART_WIDTH     = 2 * (CHUNK_WIDTH + 1);
            localparam int TOP_PART_WIDTH = PART_WIDTH - 2;

            localparam logic [1:0] ST_IDLE   = 2'd0;
            localparam logic [1:0] ST_MUL    = 2'd1;
            localparam logic [1:0] ST_ROW    = 2'd2;
            localparam logic [1:0] ST_RESULT = 2'd3;

            logic [                 1:0] state_q;
            logic [                 3:0] op_q;
            logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_q;
            logic                        reg_waddr_nonzero_q;
            logic [`COMMIT_ID_WIDTH-1:0] commit_id_q;
            logic                        fast_valid_q;
            logic signed [         16:0] fast_multiplicand_q;
            logic signed [         16:0] fast_multiplier_q;
            logic [ `REG_ADDR_WIDTH-1:0] fast_reg_waddr_q;
            logic                        fast_reg_waddr_nonzero_q;
            logic [`COMMIT_ID_WIDTH-1:0] fast_commit_id_q;
            logic                        slow_mcand_signed_q;
            logic                        slow_mplier_signed_q;
            logic [     CHUNK_WIDTH-1:0] slow_multiplicand_chunk_q[0:CHUNK_COUNT-1];
            logic [     CHUNK_WIDTH-1:0] slow_multiplier_chunk_q  [0:CHUNK_COUNT-1];
            logic signed [PART_WIDTH-1:0] part_product_q          [0:PART_COUNT-2];
            logic [  TOP_PART_WIDTH-1:0] part_product_top_q;
            logic signed [PART_WIDTH-1:0] part_product            [0:PART_COUNT-1];
            logic [   PRODUCT_WIDTH-1:0] segmented_product;

            for (genvar part = 0; part < PART_COUNT; part = part + 1) begin : gen_part_product_view
                if (part == PART_COUNT - 1) begin : gen_top_part
                    assign part_product[part] = $signed({{(PART_WIDTH - TOP_PART_WIDTH){1'b0}}, part_product_top_q});
                end else begin : gen_regular_part
                    assign part_product[part] = part_product_q[part];
                end
            end

            logic op_mulh;
            logic op_mulhsu;
            logic mcand_signed;
            logic mplier_signed;

            assign op_mulh       = (op_i == 4'b0010);
            assign op_mulhsu     = (op_i == 4'b0100);
            assign mcand_signed  = op_mulh | op_mulhsu;
            assign mplier_signed = op_mulh;

            function automatic logic [`REG_DATA_WIDTH-1:0] sext32(input logic [31:0] data);
                sext32 = `REG_DATA_WIDTH'($signed(data));
            endfunction

            function automatic logic signed [CHUNK_WIDTH:0] extend_operand_chunk(
                input logic [CHUNK_WIDTH-1:0] chunk,
                input logic                   is_high_chunk,
                input logic                   operand_signed
            );
                logic sign_bit;
                sign_bit             = is_high_chunk && operand_signed && chunk[CHUNK_WIDTH-1];
                extend_operand_chunk = $signed({sign_bit, chunk});
            endfunction

            function automatic logic signed [PART_WIDTH-1:0] multiply_chunks(
                input logic [CHUNK_WIDTH-1:0] left_chunk,
                input logic                   left_is_high,
                input logic                   left_signed,
                input logic [CHUNK_WIDTH-1:0] right_chunk,
                input logic                   right_is_high,
                input logic                   right_signed
            );
                logic signed [CHUNK_WIDTH:0] left_operand;
                logic signed [CHUNK_WIDTH:0] right_operand;
                left_operand    = extend_operand_chunk(left_chunk,  left_is_high,  left_signed);
                right_operand   = extend_operand_chunk(right_chunk, right_is_high, right_signed);
                multiply_chunks = left_operand * right_operand;
            endfunction

            function automatic logic [PRODUCT_WIDTH-1:0] extend_part(
                input logic signed [PART_WIDTH-1:0] part,
                input int unsigned                  shift_chunks
            );
                logic signed [PRODUCT_WIDTH-1:0] part_ext;
                part_ext    = {{(PRODUCT_WIDTH - PART_WIDTH){part[PART_WIDTH-1]}}, part};
                extend_part = part_ext <<< (shift_chunks * CHUNK_WIDTH);
            endfunction

            function automatic logic [`REG_DATA_WIDTH-1:0] select_result(
                input logic [              3:0] op,
                input logic [PRODUCT_WIDTH-1:0] product
            );
                case (op)
                    4'b0001:                   select_result = product[`REG_DATA_WIDTH-1:0];
                    4'b0011:                   select_result = sext32(product[31:0]);
                    4'b0010, 4'b0100, 4'b1000: select_result = product[PRODUCT_WIDTH-1:`REG_DATA_WIDTH];
                    default:                   select_result = `ZeroWord;
                endcase
            endfunction

            // RV64 使用行归约寄存器，RV32 直接合并四个部分积
            if (`REG_DATA_WIDTH == 64) begin : gen_row_sum_accumulator
                logic [PRODUCT_WIDTH-1:0] row_sum_q[0:CHUNK_COUNT-1];
                logic [PRODUCT_WIDTH-1:0] row_sum_comb;

                always_ff @(posedge clk) begin
                    if (state_q == ST_ROW) begin
                        for (int unsigned row = 0; row < CHUNK_COUNT; row++) begin
                            logic [PRODUCT_WIDTH-1:0] row_sum;
                            row_sum = {PRODUCT_WIDTH{1'b0}};
                            for (int unsigned col = 0; col < CHUNK_COUNT; col++) begin
                                row_sum = row_sum + extend_part(part_product[(row * CHUNK_COUNT) + col], row + col);
                            end
                            row_sum_q[row] <= row_sum;
                        end
                    end
                end

                always_comb begin
                    row_sum_comb = {PRODUCT_WIDTH{1'b0}};
                    for (int unsigned row = 0; row < CHUNK_COUNT; row++) begin
                        row_sum_comb = row_sum_comb + row_sum_q[row];
                    end
                end
                assign segmented_product = row_sum_comb;
            end else begin : gen_direct_product_accumulator
                logic [PRODUCT_WIDTH-1:0] direct_product_comb;

                always_comb begin
                    direct_product_comb = {PRODUCT_WIDTH{1'b0}};
                    for (int unsigned row = 0; row < CHUNK_COUNT; row++) begin
                        for (int unsigned col = 0; col < CHUNK_COUNT; col++) begin
                            direct_product_comb = direct_product_comb +
                                extend_part(part_product[(row * CHUNK_COUNT) + col], row + col);
                        end
                    end
                end
                assign segmented_product = direct_product_comb;
            end

            logic               low_result_op;
            logic               multiplicand_sext16;
            logic               multiplier_sext16;
            logic               multiplicand_zext16;
            logic               multiplier_zext16;
            logic               fast_low_op;
            logic               input_fire;
            logic signed [16:0] fast_low_multiplicand;
            logic signed [16:0] fast_low_multiplier;
            logic signed [33:0] fast_product;
            logic               fast_stage_ready;
            logic               fast_input_fire;
            logic               slow_input_fire;

            assign low_result_op =
                ((`REG_DATA_WIDTH == 32) && ((op_i == 4'b0001) || (op_i == 4'b0011))) ||
                ((`REG_DATA_WIDTH == 64) && (op_i == 4'b0011));
            if (`REG_DATA_WIDTH == 32) begin : gen_fast_low_cmp32
                // 面向 6 输入 LUT 的 2 级高 16 位全 0 / 符号扩展判定（6+5+5 分块）
                logic mcand_z0, mcand_z1, mcand_z2;
                logic mcand_o0, mcand_o1, mcand_o2_s;
                logic mplier_z0, mplier_z1, mplier_z2;
                logic mplier_o0, mplier_o1, mplier_o2_s;
                logic mcand_neg_sext16;
                logic mplier_neg_sext16;

                assign mcand_z0          = ~(|multiplicand_i[21:16]);
                assign mcand_z1          = ~(|multiplicand_i[26:22]);
                assign mcand_z2          = ~(|multiplicand_i[31:27]);
                assign mcand_o0          = &multiplicand_i[21:16];
                assign mcand_o1          = &multiplicand_i[26:22];
                assign mcand_o2_s        = (&multiplicand_i[31:27]) & multiplicand_i[15];
                assign mcand_neg_sext16  = mcand_o0 & mcand_o1 & mcand_o2_s;

                assign mplier_z0         = ~(|multiplier_i[21:16]);
                assign mplier_z1         = ~(|multiplier_i[26:22]);
                assign mplier_z2         = ~(|multiplier_i[31:27]);
                assign mplier_o0         = &multiplier_i[21:16];
                assign mplier_o1         = &multiplier_i[26:22];
                assign mplier_o2_s       = (&multiplier_i[31:27]) & multiplier_i[15];
                assign mplier_neg_sext16 = mplier_o0 & mplier_o1 & mplier_o2_s;

                assign multiplicand_zext16 = mcand_z0 & mcand_z1 & mcand_z2;
                assign multiplier_zext16   = mplier_z0 & mplier_z1 & mplier_z2;
                assign multiplicand_sext16 = mcand_neg_sext16 | (multiplicand_zext16 & ~multiplicand_i[15]);
                assign multiplier_sext16   = mplier_neg_sext16 | (multiplier_zext16 & ~multiplier_i[15]);
                assign fast_low_op         = low_result_op &&
                                             ((mcand_z0 & mcand_z1 & mcand_z2) | (mcand_o0 & mcand_o1 & mcand_o2_s)) &&
                                             ((mplier_z0 & mplier_z1 & mplier_z2) | (mplier_o0 & mplier_o1 & mplier_o2_s));
                assign fast_low_multiplicand = $signed({mcand_neg_sext16, multiplicand_i[15:0]});
                assign fast_low_multiplier   = $signed({mplier_neg_sext16, multiplier_i[15:0]});
            end else begin : gen_fast_low_cmp_wide
                assign multiplicand_sext16 = (multiplicand_i[`REG_DATA_WIDTH-1:16] == {(`REG_DATA_WIDTH - 16){multiplicand_i[15]}});
                assign multiplier_sext16   = (multiplier_i[`REG_DATA_WIDTH-1:16]   == {(`REG_DATA_WIDTH - 16){multiplier_i[15]}});
                assign multiplicand_zext16 = (multiplicand_i[`REG_DATA_WIDTH-1:16] == {(`REG_DATA_WIDTH - 16){1'b0}});
                assign multiplier_zext16   = (multiplier_i[`REG_DATA_WIDTH-1:16]   == {(`REG_DATA_WIDTH - 16){1'b0}});
                assign fast_low_op         = low_result_op &&
                                             (multiplicand_sext16 || multiplicand_zext16) &&
                                             (multiplier_sext16   || multiplier_zext16);
                assign fast_low_multiplicand = multiplicand_sext16 ?
                                               $signed({multiplicand_i[15], multiplicand_i[15:0]}) :
                                               $signed({1'b0, multiplicand_i[15:0]});
                assign fast_low_multiplier   = multiplier_sext16 ?
                                               $signed({multiplier_i[15], multiplier_i[15:0]}) :
                                               $signed({1'b0, multiplier_i[15:0]});
            end
            assign input_fire          = valid_in && ready_o;
            assign fast_product        = fast_multiplicand_q * fast_multiplier_q;
            assign fast_stage_ready    = !fast_valid_q || ctrl_ready_i;
            assign fast_ready_o        = (state_q == ST_IDLE) && fast_stage_ready;
            assign slow_ready_o        = (state_q == ST_IDLE) && !fast_valid_q && ctrl_ready_i;
            assign ready_o             = fast_low_op ? fast_ready_o : slow_ready_o;
            assign fast_input_fire     = input_fire && fast_low_op;
            assign slow_input_fire     = input_fire && !fast_low_op;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state_q         <= ST_IDLE;
                    valid_o         <= 1'b0;
                    valid_nonzero_q <= 1'b0;
                    fast_valid_q    <= 1'b0;
                end else begin
                    if (fast_stage_ready) begin
                        fast_valid_q <= fast_input_fire;
                    end

                    if (ctrl_ready_i) begin
                        valid_o         <= 1'b0;
                        valid_nonzero_q <= 1'b0;
                        if ((state_q == ST_IDLE) && fast_valid_q) begin
                            valid_o         <= 1'b1;
                            valid_nonzero_q <= fast_reg_waddr_nonzero_q;
                        end
                    end

                    if (state_q == ST_IDLE) begin
                        if (slow_input_fire) begin
                            state_q <= ST_MUL;
                        end
                    end else if (state_q == ST_MUL) begin
                        state_q <= (`REG_DATA_WIDTH == 64) ? ST_ROW : ST_RESULT;
                    end else if (state_q == ST_ROW) begin
                        state_q <= ST_RESULT;
                    end else if (state_q == ST_RESULT) begin
                        valid_o         <= 1'b1;
                        valid_nonzero_q <= reg_waddr_nonzero_q;
                        state_q         <= ST_IDLE;
                    end else begin
                        state_q         <= ST_IDLE;
                        valid_o         <= 1'b0;
                        valid_nonzero_q <= 1'b0;
                    end
                end
            end

            always_ff @(posedge clk) begin
                // fast_reg_waddr_q / fast_commit_id_q 仅在 fast_valid_q=1 时消费，
                // 与快速通道操作数共用无操作数依赖的 operand_capture_i 门控
                if (operand_capture_i && fast_stage_ready) begin
                    fast_multiplicand_q      <= fast_low_multiplicand;
                    fast_multiplier_q        <= fast_low_multiplier;
                    fast_reg_waddr_q         <= reg_waddr_i;
                    fast_reg_waddr_nonzero_q <= (reg_waddr_i != `ZeroReg);
                    fast_commit_id_q         <= commit_id_i;
                end

                case (state_q)
                    ST_IDLE: begin
                        if (ctrl_ready_i && fast_valid_q) begin
                            result_o    <= (`REG_DATA_WIDTH == 64) ?
                                           sext32(fast_product[31:0]) :
                                           fast_product[31:0];
                            reg_waddr_o <= fast_reg_waddr_q;
                            commit_id_o <= fast_commit_id_q;
                        end

                        // ST_IDLE 下 slow_*_q 仅在转入 ST_MUL 时被消费；改用完全无操作数依赖的
                        // operand_capture_i 门控，切断 current_fast_low_op -> valid_in -> DSP CEA2/CEB2 路径
                        if (operand_capture_i && slow_ready_o) begin
                            reg_waddr_q          <= reg_waddr_i;
                            reg_waddr_nonzero_q  <= (reg_waddr_i != `ZeroReg);
                            commit_id_q          <= commit_id_i;
                            op_q                 <= op_i;
                            slow_mcand_signed_q  <= mcand_signed;
                            slow_mplier_signed_q <= mplier_signed;
                            for (int unsigned chunk = 0; chunk < CHUNK_COUNT; chunk++) begin
                                slow_multiplicand_chunk_q[chunk] <= multiplicand_i[(chunk * CHUNK_WIDTH) +: CHUNK_WIDTH];
                                slow_multiplier_chunk_q[chunk]   <= multiplier_i[(chunk * CHUNK_WIDTH)   +: CHUNK_WIDTH];
                            end
                        end
                    end

                    ST_MUL: begin
                        for (int unsigned row = 0; row < CHUNK_COUNT; row++) begin
                            for (int unsigned col = 0; col < CHUNK_COUNT; col++) begin
                                logic signed [PART_WIDTH-1:0] chunk_product;

                                chunk_product = multiply_chunks(
                                    slow_multiplicand_chunk_q[row],
                                    row == (CHUNK_COUNT - 1),
                                    slow_mcand_signed_q,
                                    slow_multiplier_chunk_q[col],
                                    col == (CHUNK_COUNT - 1),
                                    slow_mplier_signed_q
                                );
                                if ((row == (CHUNK_COUNT - 1)) && (col == (CHUNK_COUNT - 1))) begin
                                    part_product_top_q <= chunk_product[TOP_PART_WIDTH-1:0];
                                end else begin
                                    part_product_q[(row * CHUNK_COUNT) + col] <= chunk_product;
                                end
                            end
                        end
                    end

                    ST_ROW: begin
                    end

                    ST_RESULT: begin
                        result_o    <= select_result(op_q, segmented_product);
                        reg_waddr_o <= reg_waddr_q;
                        commit_id_o <= commit_id_q;
                    end
                endcase
            end
        end
    endgenerate

endmodule
