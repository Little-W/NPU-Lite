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
// 模块名称：exu_mul（乘法与无进位乘法执行控制单元）
// 功能说明：封装整数乘法器 mul 及可选 Zbc 无进位乘法引擎，统一管理旁路选择、
//           面积等待槽/吞吐单项缓冲、流水线 stall 生成、提交编号跟踪与写回接口。
//           优化：通过 generate 严格隔离 AREA_OPT / SINGLE_CYCLE_RV32 / 吞吐缓冲寄存器，
//           移除未使用的 area_wait_commit_id 寄存器与多路器，统一 always_ff 风格。
// ============================================================================
module exu_mul #(
    parameter bit     AREA_OPT             = 1'b0, // 是否启用面积优先迭代模式
    parameter bit     SINGLE_CYCLE_RV32    = 1'b0, // P3 RV32 单拍寄存乘法模式
    parameter bit     COMPACT_STAGE3_WADDR = 1'b0, // P3 紧凑地址配置（由 HDU 维护 rd）
    parameter bit     ENABLE_ZBC           = 1'b0, // 是否启用 Zbc 无进位乘法扩展
    parameter integer ZBC_CHUNK_BITS       = 16    // Zbc Horner 迭代每拍位宽（4/8/16）
) (
    input  logic                        clk,                         // 系统时钟
    input  logic                        rst_n,                       // 低有效异步复位
    input  logic                        wb_ready,                    // 写回级接收就绪信号

    // 指令与操作数输入
    input  logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_i,                 // 目的寄存器地址
    input  logic [ `REG_DATA_WIDTH-1:0] reg1_rdata_i,                // 源操作数 1
    input  logic [ `REG_DATA_WIDTH-1:0] reg2_rdata_i,                // 源操作数 2
    input  logic [ `REG_DATA_WIDTH-1:0] alu_result_bypass_op1_i,     // 源操作数 1 旁路数据
    input  logic [ `REG_DATA_WIDTH-1:0] alu_result_bypass_op2_i,     // 源操作数 2 旁路数据
    input  logic                        mul_pass_op1_i,              // 源操作数 1 旁路使能
    input  logic                        mul_pass_op2_i,              // 源操作数 2 旁路使能
    input  logic [`COMMIT_ID_WIDTH-1:0] commit_id_i,                 // 提交编号
    input  logic                        stage3_ticket_valid_i,       // P3 提交编号有效位

    // 译码控制输入
    input  logic                        req_mul_i,                   // 乘法/Zbc 请求有效
    input  logic                        mul_op_mul_i,                // MUL 指令标志
    input  logic                        mul_op_mulh_i,               // MULH 指令标志
    input  logic                        mul_op_mulhsu_i,             // MULHSU 指令标志
    input  logic                        mul_op_mulhu_i,              // MULHU 指令标志
    input  logic                        mul_op_clmul_i,              // CLMUL 指令标志
    input  logic                        mul_op_clmulh_i,             // CLMULH 指令标志
    input  logic                        mul_op_clmulr_i,             // CLMULR 指令标志

    // 中断屏蔽输入
    input  logic                        int_assert_i,                // 中断/异常屏蔽信号

    // 流水线控制输出
    output logic                        mul_stall_flag_o,            // 乘法器忙碌停顿标志

    // 写回与旁路输出
    output logic [ `REG_DATA_WIDTH-1:0] reg_wdata_o,                 // 写回数据
    output logic                        reg_we_o,                    // 寄存器写回使能
    output logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_o,                 // 写回目的寄存器地址
    output logic [`COMMIT_ID_WIDTH-1:0] commit_id_o,                 // 写回提交编号
    output logic                        stage3_ticket_valid_o,       // P3 提交编号有效输出
    output logic                        normal_mul_bypass_valid_o,   // 普通 MUL 完成旁路有效位
    output logic [`COMMIT_ID_WIDTH-1:0] normal_mul_bypass_commit_id_o,// 普通 MUL 完成旁路提交编号
    output logic                        zbc_bypass_valid_o,          // Zbc 完成旁路有效位
    output logic [`COMMIT_ID_WIDTH-1:0] zbc_bypass_commit_id_o       // Zbc 完成旁路提交编号
);

    // 底层乘法器握手与输出信号
    logic [ `REG_DATA_WIDTH-1:0] mul_result;
    logic                        mul_valid;
    logic                        mul_valid_nonzero;
    logic [ `REG_ADDR_WIDTH-1:0] mul_waddr;
    logic [`COMMIT_ID_WIDTH-1:0] mul_commit_id;
    logic                        mul_input_ready;
    logic                        mul_fast_input_ready;
    logic                        mul_slow_input_ready;

    logic [                 3:0] mul_op_mux;
    logic                        ctrl_ready;
    logic                        mul_valid_in;
    logic [ `REG_DATA_WIDTH-1:0] mul_multiplicand;
    logic [ `REG_DATA_WIDTH-1:0] mul_multiplier;
    logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_mux;
    logic [`COMMIT_ID_WIDTH-1:0] commit_id_mux;
    logic                        mul_operand_capture;
    logic                        normal_mul_stall;

    logic                        stage3_ticket_valid_q;
    logic [`COMMIT_ID_WIDTH-1:0] stage3_ticket_commit_id_q;
    logic                        normal_mul_enable;
    // 保留普通整数 MUL 请求的仿真探针名称
    logic                        is_mul_op;
    assign is_mul_op = normal_mul_enable;

    // 吞吐缓冲共享状态（非吞吐模式下由 generate 置常 0）
    logic [`COMMIT_ID_WIDTH-1:0] commit_id_buffer;
    logic                        buffer_ticket_valid;
    logic                        buffer_req_valid;
    logic                        selected_stage3_ticket_valid;

    assign selected_stage3_ticket_valid = buffer_req_valid ? buffer_ticket_valid : stage3_ticket_valid_i;

    // P3 紧凑地址配置下记录当前在途普通乘法请求的提交编号有效位
    generate
        if (COMPACT_STAGE3_WADDR) begin : gen_stage3_ticket_state
            logic                        stage3_ticket_valid_state_q;
            logic [`COMMIT_ID_WIDTH-1:0] stage3_ticket_commit_id_state_q;

            assign stage3_ticket_valid_q     = stage3_ticket_valid_state_q;
            assign stage3_ticket_commit_id_q = stage3_ticket_commit_id_state_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    stage3_ticket_valid_state_q <= 1'b0;
                end else if (mul_valid_in) begin
                    stage3_ticket_valid_state_q <= selected_stage3_ticket_valid;
                end else if (mul_valid && wb_ready) begin
                    stage3_ticket_valid_state_q <= 1'b0;
                end
            end

            always_ff @(posedge clk) begin
                if (mul_valid_in && selected_stage3_ticket_valid) begin
                    stage3_ticket_commit_id_state_q <= buffer_req_valid ? commit_id_buffer : commit_id_i;
                end
            end
        end else begin : gen_no_stage3_ticket_state
            assign stage3_ticket_valid_q     = 1'b0;
            assign stage3_ticket_commit_id_q = {`COMMIT_ID_WIDTH{1'b0}};
        end
    endgenerate

    // 普通 MUL 完成旁路通知（绕开可选 Zbc 写回选择器）
    logic [`COMMIT_ID_WIDTH-1:0] normal_mul_commit_id;
    assign normal_mul_commit_id          = mul_commit_id;
    assign normal_mul_bypass_valid_o     = COMPACT_STAGE3_WADDR ?
                                           (mul_valid && stage3_ticket_valid_q) :
                                           mul_valid_nonzero;
    assign normal_mul_bypass_commit_id_o = normal_mul_commit_id;

    // 当前指令操作数旁路选择与操作码打包
    logic [`REG_DATA_WIDTH-1:0] current_reg1_rdata_mux;
    logic [`REG_DATA_WIDTH-1:0] current_reg2_rdata_mux;
    logic [                3:0] current_mul_op_data;

    assign current_reg1_rdata_mux = mul_pass_op1_i ? alu_result_bypass_op1_i : reg1_rdata_i;
    assign current_reg2_rdata_mux = mul_pass_op2_i ? alu_result_bypass_op2_i : reg2_rdata_i;
    assign current_mul_op_data    = {mul_op_mulhu_i, mul_op_mulhsu_i, mul_op_mulh_i, mul_op_mul_i};

    // 写回端反压控制：结果有效且 WBU 未就绪时停止向乘法器送入新请求
    logic ctrl_stall;
    assign ctrl_stall = mul_valid & ~wb_ready;
    assign ctrl_ready = !ctrl_stall;

    // ------------------------------------------------------------------------
    // 按 AREA_OPT / SINGLE_CYCLE_RV32 / 吞吐缓冲模式隔离输入暂存与握手逻辑
    // ------------------------------------------------------------------------
    generate
        if (AREA_OPT) begin : gen_area_wait_slot
            // 面积优先配置：乘法器忙碌期间锁存首次观察到的旁路后操作数与目的地址，
            // 防止等待期间旁路寄存器被其他指令覆盖；commit_id 在接收拍直接采样实时值。
            logic                       area_wait_valid;
            logic [`REG_ADDR_WIDTH-1:0] area_wait_waddr;
            logic [`REG_DATA_WIDTH-1:0] area_wait_multiplicand;
            logic [`REG_DATA_WIDTH-1:0] area_wait_multiplier;
            logic [                3:0] area_wait_mul_op;

            logic area_wait_capture;
            logic area_wait_send;

            assign area_wait_capture = normal_mul_enable && !mul_input_ready && !area_wait_valid;
            assign area_wait_send    = normal_mul_enable &&  mul_input_ready &&  area_wait_valid;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    area_wait_valid <= 1'b0;
                end else if (!normal_mul_enable || area_wait_send) begin
                    area_wait_valid <= 1'b0;
                end else if (area_wait_capture) begin
                    area_wait_valid <= 1'b1;
                end
            end

            always_ff @(posedge clk) begin
                if (area_wait_capture) begin
                    area_wait_waddr        <= reg_waddr_i;
                    area_wait_multiplicand <= current_reg1_rdata_mux;
                    area_wait_multiplier   <= current_reg2_rdata_mux;
                    area_wait_mul_op       <= current_mul_op_data;
                end
            end

            assign mul_multiplicand    = area_wait_valid ? area_wait_multiplicand : current_reg1_rdata_mux;
            assign mul_multiplier      = area_wait_valid ? area_wait_multiplier   : current_reg2_rdata_mux;
            assign reg_waddr_mux       = area_wait_valid ? area_wait_waddr        : reg_waddr_i;
            assign commit_id_mux       = commit_id_i;
            assign mul_op_mux          = area_wait_valid ? area_wait_mul_op       : current_mul_op_data;
            assign mul_valid_in        = normal_mul_enable && mul_input_ready;
            assign mul_operand_capture = normal_mul_enable;
            assign normal_mul_stall    = normal_mul_enable && !mul_input_ready;

            assign buffer_req_valid    = 1'b0;
            assign buffer_ticket_valid = 1'b0;
            assign commit_id_buffer    = {`COMMIT_ID_WIDTH{1'b0}};

        end else if (SINGLE_CYCLE_RV32) begin : gen_single_cycle_input
            // P3 单周期配置：直接送入乘法器，无需等待槽或吞吐缓冲
            assign mul_multiplicand    = current_reg1_rdata_mux;
            assign mul_multiplier      = current_reg2_rdata_mux;
            assign reg_waddr_mux       = reg_waddr_i;
            assign commit_id_mux       = commit_id_i;
            assign mul_op_mux          = current_mul_op_data;
            assign mul_valid_in        = normal_mul_enable && mul_input_ready;
            assign mul_operand_capture = normal_mul_enable;
            assign normal_mul_stall    = normal_mul_enable && !mul_input_ready;

            assign buffer_req_valid    = 1'b0;
            assign buffer_ticket_valid = 1'b0;
            assign commit_id_buffer    = {`COMMIT_ID_WIDTH{1'b0}};

        end else begin : gen_throughput_buffer
            // 吞吐配置：单项缓冲隔开宽旁路路径并吸收忙碌期间的新请求
            logic [ `REG_ADDR_WIDTH-1:0] waddr_buffer;
            logic [ `REG_DATA_WIDTH-1:0] multiplicand_buffer;
            logic [ `REG_DATA_WIDTH-1:0] multiplier_buffer;
            logic [                 3:0] mul_op_buffer;
            logic                        buffer_fast_low;
            logic                        buffer_sel_op1;
            logic                        buffer_sel_op2;
            logic                        buffer_sel_meta;

            logic current_uses_bypass;
            logic current_low_result_op;
            logic current_multiplicand_sext16;
            logic current_multiplier_sext16;
            logic current_multiplicand_zext16;
            logic current_multiplier_zext16;
            logic current_fast_low_op;
            logic current_requires_buffer;
            logic current_direct_send;
            logic buffer_input_ready;
            logic buffer_send;
            logic buffer_write_en;

            assign current_uses_bypass = normal_mul_enable && (mul_pass_op1_i || mul_pass_op2_i);
            assign current_low_result_op =
                ((`REG_DATA_WIDTH == 32) && ((current_mul_op_data == 4'b0001) || (current_mul_op_data == 4'b0011))) ||
                ((`REG_DATA_WIDTH == 64) && (current_mul_op_data == 4'b0011));
            if (`REG_DATA_WIDTH == 32) begin : gen_curr_fast_low_cmp32
                logic curr_mcand_z0, curr_mcand_z1, curr_mcand_z2;
                logic curr_mcand_o0, curr_mcand_o1, curr_mcand_o2_s;
                logic curr_mplier_z0, curr_mplier_z1, curr_mplier_z2;
                logic curr_mplier_o0, curr_mplier_o1, curr_mplier_o2_s;

                assign curr_mcand_z0   = ~(|current_reg1_rdata_mux[21:16]);
                assign curr_mcand_z1   = ~(|current_reg1_rdata_mux[26:22]);
                assign curr_mcand_z2   = ~(|current_reg1_rdata_mux[31:27]);
                assign curr_mcand_o0   = &current_reg1_rdata_mux[21:16];
                assign curr_mcand_o1   = &current_reg1_rdata_mux[26:22];
                assign curr_mcand_o2_s = (&current_reg1_rdata_mux[31:27]) & current_reg1_rdata_mux[15];

                assign curr_mplier_z0   = ~(|current_reg2_rdata_mux[21:16]);
                assign curr_mplier_z1   = ~(|current_reg2_rdata_mux[26:22]);
                assign curr_mplier_z2   = ~(|current_reg2_rdata_mux[31:27]);
                assign curr_mplier_o0   = &current_reg2_rdata_mux[21:16];
                assign curr_mplier_o1   = &current_reg2_rdata_mux[26:22];
                assign curr_mplier_o2_s = (&current_reg2_rdata_mux[31:27]) & current_reg2_rdata_mux[15];

                assign current_multiplicand_zext16 = curr_mcand_z0 & curr_mcand_z1 & curr_mcand_z2;
                assign current_multiplier_zext16   = curr_mplier_z0 & curr_mplier_z1 & curr_mplier_z2;
                assign current_multiplicand_sext16 =
                    (curr_mcand_o0 & curr_mcand_o1 & curr_mcand_o2_s) |
                    (current_multiplicand_zext16 & ~current_reg1_rdata_mux[15]);
                assign current_multiplier_sext16 =
                    (curr_mplier_o0 & curr_mplier_o1 & curr_mplier_o2_s) |
                    (current_multiplier_zext16 & ~current_reg2_rdata_mux[15]);
                assign current_fast_low_op =
                    current_low_result_op &&
                    ((curr_mcand_z0 & curr_mcand_z1 & curr_mcand_z2) |
                     (curr_mcand_o0 & curr_mcand_o1 & curr_mcand_o2_s)) &&
                    ((curr_mplier_z0 & curr_mplier_z1 & curr_mplier_z2) |
                     (curr_mplier_o0 & curr_mplier_o1 & curr_mplier_o2_s));
            end else begin : gen_curr_fast_low_cmp_wide
                assign current_multiplicand_sext16 =
                    (current_reg1_rdata_mux[`REG_DATA_WIDTH-1:16] == {(`REG_DATA_WIDTH - 16){current_reg1_rdata_mux[15]}});
                assign current_multiplier_sext16 =
                    (current_reg2_rdata_mux[`REG_DATA_WIDTH-1:16] == {(`REG_DATA_WIDTH - 16){current_reg2_rdata_mux[15]}});
                assign current_multiplicand_zext16 =
                    (current_reg1_rdata_mux[`REG_DATA_WIDTH-1:16] == {(`REG_DATA_WIDTH - 16){1'b0}});
                assign current_multiplier_zext16 =
                    (current_reg2_rdata_mux[`REG_DATA_WIDTH-1:16] == {(`REG_DATA_WIDTH - 16){1'b0}});
                assign current_fast_low_op =
                    current_low_result_op &&
                    (current_multiplicand_sext16 || current_multiplicand_zext16) &&
                    (current_multiplier_sext16   || current_multiplier_zext16);
            end
            assign current_requires_buffer = current_uses_bypass && !current_fast_low_op;
            assign current_direct_send     = normal_mul_enable && !current_requires_buffer;

            assign buffer_input_ready = buffer_fast_low ? mul_fast_input_ready : mul_slow_input_ready;
            assign buffer_send        = buffer_req_valid && buffer_input_ready;
            assign buffer_write_en    = normal_mul_enable &&
                                        ((!buffer_req_valid && !mul_input_ready) ||
                                         (!buffer_req_valid && current_requires_buffer) ||
                                         (buffer_req_valid  && buffer_send));

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    buffer_req_valid    <= 1'b0;
                    buffer_sel_op1      <= 1'b0;
                    buffer_sel_op2      <= 1'b0;
                    buffer_sel_meta     <= 1'b0;
                    buffer_ticket_valid <= 1'b0;
                end else if (buffer_write_en) begin
                    buffer_req_valid    <= 1'b1;
                    buffer_sel_op1      <= 1'b1;
                    buffer_sel_op2      <= 1'b1;
                    buffer_sel_meta     <= 1'b1;
                    buffer_ticket_valid <= stage3_ticket_valid_i;
                end else if (buffer_send) begin
                    buffer_req_valid    <= 1'b0;
                    buffer_sel_op1      <= 1'b0;
                    buffer_sel_op2      <= 1'b0;
                    buffer_sel_meta     <= 1'b0;
                    buffer_ticket_valid <= 1'b0;
                end
            end

            always_ff @(posedge clk) begin
                if (buffer_write_en) begin
                    waddr_buffer        <= reg_waddr_i;
                    multiplicand_buffer <= current_reg1_rdata_mux;
                    multiplier_buffer   <= current_reg2_rdata_mux;
                    commit_id_buffer    <= commit_id_i;
                    mul_op_buffer       <= current_mul_op_data;
                    buffer_fast_low     <= current_fast_low_op;
                end
            end

            assign mul_multiplicand    = buffer_sel_op1  ? multiplicand_buffer : current_reg1_rdata_mux;
            assign mul_multiplier      = buffer_sel_op2  ? multiplier_buffer   : current_reg2_rdata_mux;
            assign reg_waddr_mux       = buffer_sel_meta ? waddr_buffer        : reg_waddr_i;
            assign commit_id_mux       = buffer_sel_meta ? commit_id_buffer    : commit_id_i;
            assign mul_op_mux          = buffer_sel_meta ? mul_op_buffer       : current_mul_op_data;
            assign mul_valid_in        = buffer_req_valid ? buffer_send : (current_direct_send && mul_input_ready);
            assign mul_operand_capture = normal_mul_enable || buffer_req_valid;
            assign normal_mul_stall    = normal_mul_enable && buffer_req_valid && !buffer_send;
        end
    endgenerate

    // ------------------------------------------------------------------------
    // 可选 Zbc 无进位乘法执行引擎（通过 ENABLE_ZBC 隔离）
    // ------------------------------------------------------------------------
    generate
        if (ENABLE_ZBC) begin : gen_zbc
            localparam integer ZBC_CHUNKS      = `REG_DATA_WIDTH / ZBC_CHUNK_BITS;
            localparam integer ZBC_COUNT_WIDTH = $clog2(ZBC_CHUNKS);
            localparam logic [ZBC_COUNT_WIDTH-1:0] ZBC_LAST_COUNT =
                ZBC_COUNT_WIDTH'(ZBC_CHUNKS - 1);
            localparam logic [ZBC_COUNT_WIDTH-1:0] ZBC_SHORT_LAST_COUNT =
                ZBC_COUNT_WIDTH'((ZBC_CHUNK_BITS == 4) ? (ZBC_CHUNKS - 4) : (ZBC_CHUNKS - 1));

            // Zbc 状态与数据通路打拍寄存器
            logic                           zbc_busy_q;
            logic                           zbc_response_valid_q;
            logic [    ZBC_COUNT_WIDTH-1:0] zbc_count_q;
            logic                           zbc_skip_top3_digits_q;
            logic [(2*`REG_DATA_WIDTH)-1:0] zbc_acc_q;
            logic [    `REG_DATA_WIDTH-1:0] zbc_multiplicand_q;
            logic [    `REG_DATA_WIDTH-1:0] zbc_multiplier_q;
            logic [    `REG_ADDR_WIDTH-1:0] zbc_waddr_q;
            logic [   `COMMIT_ID_WIDTH-1:0] zbc_commit_id_q;
            logic                           zbc_ticket_valid_q;
            logic                           zbc_op_clmulh_q;
            logic                           zbc_op_clmulr_q;
            logic [    `REG_DATA_WIDTH-1:0] zbc_response_wdata_q;
            logic [    `REG_ADDR_WIDTH-1:0] zbc_response_waddr_q;
            logic [   `COMMIT_ID_WIDTH-1:0] zbc_response_commit_id_q;
            logic                           zbc_bypass_rd_live_q;
            logic                           zbc_bypass_valid_q;
            logic [   `COMMIT_ID_WIDTH-1:0] zbc_bypass_commit_id_q;

            logic zbc_request_kind;
            logic zbc_req;
            logic normal_mul_req;
            logic zbc_normal_lane_idle;
            logic zbc_start;

            assign zbc_request_kind     = mul_op_clmul_i | mul_op_clmulh_i | mul_op_clmulr_i;
            assign zbc_req              = req_mul_i && !int_assert_i && zbc_request_kind;
            assign normal_mul_req       = req_mul_i && !int_assert_i && !zbc_request_kind;
            assign zbc_normal_lane_idle = mul_slow_input_ready;
            assign zbc_start            = zbc_req && !zbc_busy_q && !zbc_response_valid_q &&
                                          !mul_valid && !buffer_req_valid && zbc_normal_lane_idle;
            assign normal_mul_enable    = normal_mul_req && !zbc_busy_q;

            // 4 位粒度前缀全零压缩优化（仅在 ZBC_CHUNK_BITS == 4 时生成）
            logic zbc_skip_top3_digits;
            if (ZBC_CHUNK_BITS == 4) begin : gen_zbc_prefix_compression
                assign zbc_skip_top3_digits = ~|current_reg2_rdata_mux[`REG_DATA_WIDTH-1 -: 12];
            end else begin : gen_zbc_no_prefix_compression
                assign zbc_skip_top3_digits = 1'b0;
            end

            if (ZBC_CHUNK_BITS == 4) begin : gen_zbc_prefix_state
                logic zbc_skip_top3_digits_state_q;
                assign zbc_skip_top3_digits_q = zbc_skip_top3_digits_state_q;
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        zbc_skip_top3_digits_state_q <= 1'b0;
                    end else if (zbc_start) begin
                        zbc_skip_top3_digits_state_q <= zbc_skip_top3_digits;
                    end else if (zbc_response_valid_q && wb_ready) begin
                        zbc_skip_top3_digits_state_q <= 1'b0;
                    end
                end
            end else begin : gen_no_zbc_prefix_state
                assign zbc_skip_top3_digits_q = 1'b0;
            end

            if (COMPACT_STAGE3_WADDR) begin : gen_zbc_ticket_state
                logic zbc_ticket_valid_state_q;
                assign zbc_ticket_valid_q = zbc_ticket_valid_state_q;
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        zbc_ticket_valid_state_q <= 1'b0;
                    end else if (zbc_start) begin
                        zbc_ticket_valid_state_q <= stage3_ticket_valid_i;
                    end else if (zbc_response_valid_q && wb_ready) begin
                        zbc_ticket_valid_state_q <= 1'b0;
                    end
                end
            end else begin : gen_no_zbc_ticket_state
                assign zbc_ticket_valid_q = 1'b0;
            end

            // GF(2) Horner 步进 XOR 归约树（按 4/8/16 位粒度隔离）
            localparam integer ZBC_DIGIT_PRODUCT_WIDTH = `REG_DATA_WIDTH + ZBC_CHUNK_BITS - 1;
            logic [         ZBC_CHUNK_BITS-1:0] zbc_digit;
            logic [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_multiplicand_ext;
            logic [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_digit_product;

            assign zbc_digit            = zbc_multiplier_q[`REG_DATA_WIDTH-1 -: ZBC_CHUNK_BITS];
            assign zbc_multiplicand_ext = {{(ZBC_CHUNK_BITS - 1){1'b0}}, zbc_multiplicand_q};

            if (ZBC_CHUNK_BITS == 4) begin : gen_zbc_chunk4
                logic [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term0, zbc_term1, zbc_term2, zbc_term3;
                assign zbc_term0 = zbc_digit[0] ?  zbc_multiplicand_ext       : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term1 = zbc_digit[1] ? (zbc_multiplicand_ext << 1) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term2 = zbc_digit[2] ? (zbc_multiplicand_ext << 2) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term3 = zbc_digit[3] ? (zbc_multiplicand_ext << 3) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_digit_product = (zbc_term0 ^ zbc_term1) ^ (zbc_term2 ^ zbc_term3);
            end else if (ZBC_CHUNK_BITS == 8) begin : gen_zbc_chunk8
                logic [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term0, zbc_term1, zbc_term2, zbc_term3;
                logic [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term4, zbc_term5, zbc_term6, zbc_term7;
                assign zbc_term0 = zbc_digit[0] ?  zbc_multiplicand_ext       : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term1 = zbc_digit[1] ? (zbc_multiplicand_ext << 1) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term2 = zbc_digit[2] ? (zbc_multiplicand_ext << 2) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term3 = zbc_digit[3] ? (zbc_multiplicand_ext << 3) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term4 = zbc_digit[4] ? (zbc_multiplicand_ext << 4) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term5 = zbc_digit[5] ? (zbc_multiplicand_ext << 5) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term6 = zbc_digit[6] ? (zbc_multiplicand_ext << 6) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_term7 = zbc_digit[7] ? (zbc_multiplicand_ext << 7) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                assign zbc_digit_product =
                    ((zbc_term0 ^ zbc_term1) ^ (zbc_term2 ^ zbc_term3)) ^
                    ((zbc_term4 ^ zbc_term5) ^ (zbc_term6 ^ zbc_term7));
            end else if (ZBC_CHUNK_BITS == 16) begin : gen_zbc_chunk16
                logic [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term[0:15];
                for (genvar i = 0; i < 16; i = i + 1) begin : gen_zbc_terms16
                    assign zbc_term[i] = zbc_digit[i] ? (zbc_multiplicand_ext << i) : {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                end
                assign zbc_digit_product =
                    (((zbc_term[0]  ^ zbc_term[1])  ^ (zbc_term[2]  ^ zbc_term[3]))  ^
                     ((zbc_term[4]  ^ zbc_term[5])  ^ (zbc_term[6]  ^ zbc_term[7]))) ^
                    (((zbc_term[8]  ^ zbc_term[9])  ^ (zbc_term[10] ^ zbc_term[11])) ^
                     ((zbc_term[12] ^ zbc_term[13]) ^ (zbc_term[14] ^ zbc_term[15])));
            end else begin : gen_zbc_invalid_chunk
                initial begin
                    $fatal(1, "ZBC_CHUNK_BITS must be 4, 8 or 16, got %0d", ZBC_CHUNK_BITS);
                end
                assign zbc_digit_product = {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
            end

            logic [(2*`REG_DATA_WIDTH)-1:0] zbc_acc_shifted;
            logic [(2*`REG_DATA_WIDTH)-1:0] zbc_digit_product_ext;
            logic [(2*`REG_DATA_WIDTH)-1:0] zbc_acc_next;
            logic                           zbc_last_cycle;
            logic                           zbc_stall;
            logic                           response_valid;
            logic [    `REG_DATA_WIDTH-1:0] response_wdata;
            logic [    `REG_ADDR_WIDTH-1:0] response_waddr;
            logic [   `COMMIT_ID_WIDTH-1:0] response_commit_id;

            assign zbc_acc_shifted       = zbc_acc_q << ZBC_CHUNK_BITS;
            assign zbc_digit_product_ext = {{(`REG_DATA_WIDTH - ZBC_CHUNK_BITS + 1){1'b0}}, zbc_digit_product};
            assign zbc_acc_next          = zbc_acc_shifted ^ zbc_digit_product_ext;
            assign zbc_last_cycle        = zbc_skip_top3_digits_q ?
                                           (zbc_count_q == ZBC_SHORT_LAST_COUNT) :
                                           (zbc_count_q == ZBC_LAST_COUNT);
            assign zbc_stall             = (zbc_req && !zbc_start) || (normal_mul_req && zbc_busy_q);
            assign response_valid        = zbc_response_valid_q ? 1'b1 : mul_valid;
            assign response_wdata        = zbc_response_valid_q ? zbc_response_wdata_q     : mul_result;
            assign response_waddr        = zbc_response_valid_q ? zbc_response_waddr_q     : mul_waddr;
            assign response_commit_id    = zbc_response_valid_q ? zbc_response_commit_id_q : normal_mul_commit_id;

            assign zbc_bypass_valid_o     = zbc_bypass_valid_q;
            assign zbc_bypass_commit_id_o = zbc_bypass_commit_id_q;
            assign mul_stall_flag_o       = zbc_stall || normal_mul_stall;
            assign reg_wdata_o            = response_wdata;
            assign reg_waddr_o            = response_waddr;
            assign commit_id_o            = response_commit_id;
            assign stage3_ticket_valid_o  = zbc_response_valid_q ?
                                            (COMPACT_STAGE3_WADDR && zbc_ticket_valid_q) :
                                            (COMPACT_STAGE3_WADDR && mul_valid && stage3_ticket_valid_q);
            assign reg_we_o               = COMPACT_STAGE3_WADDR ?
                                            stage3_ticket_valid_o :
                                            (zbc_response_valid_q ? zbc_bypass_valid_q : mul_valid_nonzero);

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    zbc_busy_q               <= 1'b0;
                    zbc_response_valid_q     <= 1'b0;
                    zbc_count_q              <= {ZBC_COUNT_WIDTH{1'b0}};
                    zbc_acc_q                <= {(2 * `REG_DATA_WIDTH){1'b0}};
                    zbc_multiplicand_q       <= {`REG_DATA_WIDTH{1'b0}};
                    zbc_multiplier_q         <= {`REG_DATA_WIDTH{1'b0}};
                    zbc_waddr_q              <= {`REG_ADDR_WIDTH{1'b0}};
                    zbc_commit_id_q          <= {`COMMIT_ID_WIDTH{1'b0}};
                    zbc_op_clmulh_q          <= 1'b0;
                    zbc_op_clmulr_q          <= 1'b0;
                    zbc_response_wdata_q     <= {`REG_DATA_WIDTH{1'b0}};
                    zbc_response_waddr_q     <= {`REG_ADDR_WIDTH{1'b0}};
                    zbc_response_commit_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
                    zbc_bypass_rd_live_q     <= 1'b0;
                    zbc_bypass_valid_q       <= 1'b0;
                    zbc_bypass_commit_id_q   <= {`COMMIT_ID_WIDTH{1'b0}};
                end else if (zbc_start) begin
                    zbc_busy_q               <= 1'b1;
                    zbc_response_valid_q     <= 1'b0;
                    zbc_bypass_valid_q       <= 1'b0;
                    zbc_count_q              <= {ZBC_COUNT_WIDTH{1'b0}};
                    zbc_acc_q                <= {(2 * `REG_DATA_WIDTH){1'b0}};
                    zbc_multiplicand_q       <= current_reg1_rdata_mux;
                    zbc_multiplier_q         <= zbc_skip_top3_digits ?
                                                (current_reg2_rdata_mux << 12) :
                                                current_reg2_rdata_mux;
                    zbc_waddr_q              <= reg_waddr_i;
                    zbc_commit_id_q          <= commit_id_i;
                    zbc_op_clmulh_q          <= mul_op_clmulh_i;
                    zbc_op_clmulr_q          <= mul_op_clmulr_i;
                    zbc_bypass_rd_live_q     <= COMPACT_STAGE3_WADDR ?
                                                stage3_ticket_valid_i : (reg_waddr_i != `ZeroReg);
                    zbc_bypass_commit_id_q   <= commit_id_i;
                end else if (zbc_busy_q && !zbc_response_valid_q) begin
                    if (zbc_last_cycle) begin
                        zbc_response_valid_q     <= 1'b1;
                        zbc_bypass_valid_q       <= zbc_bypass_rd_live_q;
                        zbc_response_waddr_q     <= zbc_waddr_q;
                        zbc_response_commit_id_q <= zbc_commit_id_q;
                        if (zbc_op_clmulh_q) begin
                            zbc_response_wdata_q <= zbc_acc_next[(2 * `REG_DATA_WIDTH) - 1 : `REG_DATA_WIDTH];
                        end else if (zbc_op_clmulr_q) begin
                            zbc_response_wdata_q <= zbc_acc_next[(2 * `REG_DATA_WIDTH) - 2 : `REG_DATA_WIDTH - 1];
                        end else begin
                            zbc_response_wdata_q <= zbc_acc_next[`REG_DATA_WIDTH-1:0];
                        end
                    end else begin
                        zbc_acc_q        <= zbc_acc_next;
                        zbc_multiplier_q <= zbc_multiplier_q << ZBC_CHUNK_BITS;
                        zbc_count_q      <= zbc_count_q + ZBC_COUNT_WIDTH'(1);
                    end
                end else if (zbc_response_valid_q && wb_ready) begin
                    zbc_busy_q             <= 1'b0;
                    zbc_response_valid_q   <= 1'b0;
                    zbc_bypass_rd_live_q   <= 1'b0;
                    zbc_bypass_valid_q     <= 1'b0;
                    zbc_bypass_commit_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
                end
            end
        end else begin : gen_no_zbc
            assign normal_mul_enable      = req_mul_i && !int_assert_i;
            assign mul_stall_flag_o       = normal_mul_stall;
            assign reg_wdata_o            = mul_result;
            assign reg_waddr_o            = mul_waddr;
            assign commit_id_o            = normal_mul_commit_id;
            assign stage3_ticket_valid_o  = COMPACT_STAGE3_WADDR && mul_valid && stage3_ticket_valid_q;
            assign reg_we_o               = COMPACT_STAGE3_WADDR ?
                                            stage3_ticket_valid_o :
                                            mul_valid_nonzero;
            assign zbc_bypass_valid_o     = 1'b0;
            assign zbc_bypass_commit_id_o = {`COMMIT_ID_WIDTH{1'b0}};
        end
    endgenerate

    // 例化底层乘法器
    mul #(
        .AREA_OPT            (AREA_OPT),
        .SINGLE_CYCLE_RV32   (SINGLE_CYCLE_RV32),
        .COMPACT_STAGE3_WADDR(COMPACT_STAGE3_WADDR)
    ) u_mul (
        .clk              (clk),
        .rst_n            (rst_n),
        .multiplicand_i   (mul_multiplicand),
        .multiplier_i     (mul_multiplier),
        .operand_capture_i(mul_operand_capture),
        .valid_in         (mul_valid_in),
        .ctrl_ready_i     (ctrl_ready),
        .op_i             (mul_op_mux),
        .reg_waddr_i      (reg_waddr_mux),
        .commit_id_i      (commit_id_mux),
        .result_o         (mul_result),
        .valid_o          (mul_valid),
        .valid_nonzero_o  (mul_valid_nonzero),
        .reg_waddr_o      (mul_waddr),
        .commit_id_o      (mul_commit_id),
        .ready_o          (mul_input_ready),
        .fast_ready_o     (mul_fast_input_ready),
        .slow_ready_o     (mul_slow_input_ready)
    );

endmodule
