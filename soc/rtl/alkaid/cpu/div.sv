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
// 模块名称：div（串行恢复除法执行单元）
// 功能说明：多周期恢复除法器，RV64 与 RV32 通过 generate 严格隔离：
//           1. RV64：每个商位分低/高 32 位两拍试减以控制进位链长度；
//              将商寄存器合并入被除数移位寄存器 dividend_r，合并符号恢复标志，
//              并复用同一 64 位取反加法器完成被除数绝对值与最终结果符号恢复，保持零 IPC 损失。
//           2. RV32：复用单条 33 位减法器完成取绝对值、逐位试减与符号恢复，
//              并将商寄存器合并入 dividend_r，保持原有迭代周期数不变。
// ============================================================================
module div (
    input  logic                       clk,          // 系统时钟
    input  logic                       rst_n,        // 低有效异步复位

    input  logic [`REG_DATA_WIDTH-1:0] dividend_i,   // 被除数输入
    input  logic [`REG_DATA_WIDTH-1:0] divisor_i,    // 除数输入
    input  logic                       start_i,      // 启动除法运算请求
    input  logic                       ctrl_ready_i, // 下游写回接收就绪
    input  logic [                4:0] op_i,         // 操作编码：{word, remu, rem, divu, div}

    output logic [`REG_DATA_WIDTH-1:0] result_o,     // 商或余数结果输出
    output logic                       busy_o,       // 除法器忙碌标志
    output logic                       valid_o       // 结果有效标志（保持至 ctrl_ready_i 握手）
);

    generate
        if (`REG_DATA_WIDTH == 64) begin : gen_rv64_small_div
            // ----------------------------------------------------------------
            // RV64 分半拍串行恢复除法状态定义
            // ----------------------------------------------------------------
            typedef enum logic [2:0] {
                STATE_IDLE    = 3'd0, // 空闲等待新请求
                STATE_START   = 3'd1, // 除零判断、绝对值预处理与符号标志锁存
                STATE_STEP_LO = 3'd2, // 低 32 位试减并寄存低位差与借位
                STATE_STEP_HI = 3'd3, // 高 33 位试减、更新余数并向 dividend_r 移入新商位
                STATE_END     = 3'd4  // 结果选择、符号恢复与 32 位字操作符号扩展
            } state_t;

            localparam int COUNT_WIDTH = $clog2(`REG_DATA_WIDTH + 1);

            // 状态机与数据通路打拍寄存器
            state_t                   state;
            logic [             63:0] dividend_r;      // 复用为被除数左移及商位收集寄存器
            logic [             63:0] divisor_r;       // 锁存的除数绝对值
            logic [              4:0] op_r;            // 锁存的操作编码
            logic [COUNT_WIDTH-1:0]   count;           // 剩余迭代拍数（64 或 32）
            logic [             64:0] remain_r;        // 65 位部分余数寄存器
            logic                     invert_result_r; // 最终结果是否需要取负（商/余数合并单比特）
            logic                     op_word_r;       // 是否为 32 位字操作（DIVW/DIVUW/REMW/REMUW）
            logic                     op_quotient_r;   // 1 表示输出商，0 表示输出余数
            logic [             64:0] trial_r;         // STEP_LO 锁存的移位后试减被减数
            logic [             31:0] sub_low_r;       // STEP_LO 锁存的低 32 位减法结果
            logic                     borrow_low_r;    // STEP_LO 锁存的低 32 位借位输出

            // 32 位字操作结果有符号扩展至 64 位
            function automatic logic [63:0] sext32(input logic [31:0] data);
                sext32 = 64'($signed(data));
            endfunction

            // 操作译码（仅依赖启动拍锁存的 op_r）
            logic op_word;
            logic op_div;
            logic op_divu;
            logic op_rem;
            logic op_signed;
            logic op_quotient;

            assign op_word     = op_r[4];
            assign op_div      = op_r[0];
            assign op_divu     = op_r[1];
            assign op_rem      = op_r[2];
            assign op_signed   = op_div | op_rem;
            assign op_quotient = op_div | op_divu;

            logic dividend_sign;
            logic divisor_sign;
            logic divisor_is_zero;

            assign dividend_sign   = op_word ? dividend_r[31] : dividend_r[63];
            assign divisor_sign    = op_word ? divisor_r[31]  : divisor_r[63];
            assign divisor_is_zero = op_word ? (divisor_r[31:0] == 32'd0) : (divisor_r == 64'd0);

            // 共享 64 位补码取反器：STATE_START 用于被除数取绝对值，STATE_END 用于商/余数符号恢复
            // 低 32 位补码与 64 位补码低半完全等价，因此无需额外的 32 位取反加法器
            logic [63:0] neg_a_in;
            logic [63:0] neg_a_out;
            logic [63:0] divisor_neg;

            assign neg_a_in    = ((state == STATE_END) && !op_quotient_r) ? remain_r[63:0] : dividend_r;
            assign neg_a_out   = ~neg_a_in + 64'd1;
            assign divisor_neg = ~divisor_r + 64'd1;

            logic [63:0] dividend_abs_raw;
            logic [63:0] dividend_abs_aligned;
            logic [63:0] divisor_abs_raw;
            logic [63:0] divisor_abs;

            assign dividend_abs_raw     = (op_signed && dividend_sign) ? neg_a_out : dividend_r;
            assign dividend_abs_aligned = op_word ? {dividend_abs_raw[31:0], 32'd0} : dividend_abs_raw;
            assign divisor_abs_raw      = (op_signed && divisor_sign) ? divisor_neg : divisor_r;
            assign divisor_abs          = op_word ? {32'd0, divisor_abs_raw[31:0]} : divisor_abs_raw;

            // 分半拍恢复除法组合路径：STEP_LO 算低 32 位借位，STEP_HI 算高 33 位试减
            logic [64:0] trial_next;
            logic [32:0] sub_low_next;
            logic [33:0] sub_high_next;
            logic        trial_ge_divisor;
            logic [64:0] remain_sub_next;
            logic [64:0] remain_after_step;

            assign trial_next        = {remain_r[63:0], dividend_r[63]};
            assign sub_low_next      = {1'b0, trial_next[31:0]} - {1'b0, divisor_r[31:0]};
            assign sub_high_next     = {1'b0, trial_r[64:32]} -
                                       {2'b00, divisor_r[63:32]} -
                                       {33'd0, borrow_low_r};
            assign trial_ge_divisor  = ~sub_high_next[33];
            assign remain_sub_next   = {sub_high_next[32:0], sub_low_r};
            assign remain_after_step = trial_ge_divisor ? remain_sub_next : trial_r;

            // 最终结果选择与符号恢复（先选择无符号商/余数，再经共享单取反器恢复符号）
            logic [63:0] unsigned_result;
            logic [63:0] signed_result;
            logic [63:0] final_result;

            assign unsigned_result = op_quotient_r ? dividend_r : remain_r[63:0];
            assign signed_result   = invert_result_r ? neg_a_out : unsigned_result;
            assign final_result    = op_word_r ? sext32(signed_result[31:0]) : signed_result;

            // 控制状态机时序逻辑（带异步复位）
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state   <= STATE_IDLE;
                    busy_o  <= 1'b0;
                    valid_o <= 1'b0;
                end else begin
                    case (state)
                        STATE_IDLE: begin
                            if (ctrl_ready_i) begin
                                valid_o <= 1'b0;
                                if (start_i) begin
                                    state  <= STATE_START;
                                    busy_o <= 1'b1;
                                end else begin
                                    busy_o <= 1'b0;
                                end
                            end
                        end

                        STATE_START: begin
                            // 除零按 RISC-V 规范直接单拍完成，不进入迭代阶段
                            valid_o <= 1'b0;
                            if (divisor_is_zero) begin
                                state   <= STATE_IDLE;
                                busy_o  <= 1'b0;
                                valid_o <= 1'b1;
                            end else begin
                                state  <= STATE_STEP_LO;
                                busy_o <= 1'b1;
                            end
                        end

                        STATE_STEP_LO: begin
                            busy_o <= 1'b1;
                            state  <= STATE_STEP_HI;
                        end

                        STATE_STEP_HI: begin
                            busy_o <= 1'b1;
                            if (count == COUNT_WIDTH'(1)) begin
                                state <= STATE_END;
                            end else begin
                                state <= STATE_STEP_LO;
                            end
                        end

                        STATE_END: begin
                            state   <= STATE_IDLE;
                            busy_o  <= 1'b0;
                            valid_o <= 1'b1;
                        end

                        default: begin
                            state   <= STATE_IDLE;
                            busy_o  <= 1'b0;
                            valid_o <= 1'b0;
                        end
                    endcase
                end
            end

            // 数据通路打拍寄存器（无复位，减少控制扇出）
            always_ff @(posedge clk) begin
                case (state)
                    STATE_IDLE: begin
                        if (ctrl_ready_i && start_i) begin
                            op_r       <= op_i;
                            dividend_r <= dividend_i;
                            divisor_r  <= divisor_i;
                        end
                    end

                    STATE_START: begin
                        if (divisor_is_zero) begin
                            if (op_quotient) begin
                                result_o <= op_word ? sext32(32'hffff_ffff) : 64'hffff_ffff_ffff_ffff;
                            end else begin
                                result_o <= op_word ? sext32(dividend_r[31:0]) : dividend_r;
                            end
                        end else begin
                            count           <= op_word ? COUNT_WIDTH'(32) : COUNT_WIDTH'(64);
                            remain_r        <= 65'd0;
                            dividend_r      <= dividend_abs_aligned;
                            divisor_r       <= divisor_abs;
                            op_word_r       <= op_word;
                            op_quotient_r   <= op_quotient;
                            invert_result_r <= op_signed &&
                                               (op_quotient ? (dividend_sign ^ divisor_sign) : dividend_sign);
                        end
                    end

                    STATE_STEP_LO: begin
                        // 仅保存低半部分试减与借位，dividend_r 推迟至 STEP_HI 与商位合并左移
                        trial_r      <= trial_next;
                        sub_low_r    <= sub_low_next[31:0];
                        borrow_low_r <= sub_low_next[32];
                    end

                    STATE_STEP_HI: begin
                        // dividend_r 左移 1 位并从低位压入本轮商位，省去独立 64 位商寄存器
                        dividend_r <= {dividend_r[62:0], trial_ge_divisor};
                        remain_r   <= remain_after_step;
                        count      <= count - COUNT_WIDTH'(1);
                    end

                    STATE_END: begin
                        result_o <= final_result;
                    end

                    default: begin
                    end
                endcase
            end

        end else begin : gen_rv32_div
            // ----------------------------------------------------------------
            // RV32 单减法器复用串行恢复除法（商寄存器合并入 dividend_r）
            // ----------------------------------------------------------------
            localparam logic [2:0] STATE_IDLE         = 3'd0;
            localparam logic [2:0] STATE_ABS_DIVIDEND = 3'd1;
            localparam logic [2:0] STATE_ABS_DIVISOR  = 3'd2;
            localparam logic [2:0] STATE_CALC         = 3'd3;
            localparam logic [2:0] STATE_SIGN         = 3'd4;

            localparam int DIV_WIDTH       = `REG_DATA_WIDTH;
            localparam int DIV_COUNT_WIDTH = $clog2(DIV_WIDTH + 1);

            // 状态机与数据通路打拍寄存器
            logic [                2:0] state;
            logic [      DIV_WIDTH-1:0] dividend_r;    // 复用为被除数移位与商收集寄存器
            logic [      DIV_WIDTH-1:0] divisor_r;     // 除数绝对值寄存器
            logic [                2:0] op_r;          // 锁存的操作类型 {rem, divu, div}
            logic [DIV_COUNT_WIDTH-1:0] count;         // 剩余迭代次数
            logic [      DIV_WIDTH-1:0] div_remain;    // 部分余数寄存器
            logic                       invert_result; // 结果符号恢复标志

            // 译码控制信号
            logic op_div;
            logic op_divu;
            logic op_rem;
            logic op_signed;
            logic op_quotient;
            logic dividend_sign;
            logic divisor_sign;
            logic divisor_is_zero;

            assign op_div          = op_r[0];
            assign op_divu         = op_r[1];
            assign op_rem          = op_r[2];
            assign op_signed       = op_div | op_rem;
            assign op_quotient     = op_div | op_divu;
            assign dividend_sign   = dividend_r[DIV_WIDTH-1];
            assign divisor_sign    = divisor_r[DIV_WIDTH-1];
            assign divisor_is_zero = (divisor_r == `ZeroWord);

            // 时分复用 33 位减法器：同时承担取绝对值、逐位试减与结果取反
            logic [32:0] shared_operand;
            logic        calc_state;
            logic        unary_negate;
            logic [32:0] shared_lhs;
            logic [32:0] shared_rhs;
            logic [32:0] shared_sub_result;

            assign shared_lhs        = shared_operand ^ {33{unary_negate}};
            assign shared_rhs        = calc_state ? {1'b0, divisor_r} : {33{unary_negate}};
            assign shared_sub_result = shared_lhs - shared_rhs;

            logic [  DIV_WIDTH:0] trial_remainder;
            logic                 trial_ge_divisor;
            logic [DIV_WIDTH-1:0] div_remain_tmp;
            logic [DIV_WIDTH-1:0] dividend_shift_tmp;
            logic [DIV_WIDTH-1:0] unsigned_result;

            assign trial_remainder    = {div_remain, dividend_r[DIV_WIDTH-1]};
            assign trial_ge_divisor   = ~shared_sub_result[DIV_WIDTH];
            assign div_remain_tmp     = trial_ge_divisor ? shared_sub_result[DIV_WIDTH-1:0] :
                                                           trial_remainder[DIV_WIDTH-1:0];
            assign dividend_shift_tmp = {dividend_r[DIV_WIDTH-2:0], trial_ge_divisor};
            assign unsigned_result    = op_quotient ? dividend_r : div_remain;

            // 共享减法器输入选择组合逻辑
            always_comb begin
                shared_operand = 33'd0;
                calc_state     = 1'b0;
                unary_negate   = 1'b0;
                case (state)
                    STATE_ABS_DIVIDEND: begin
                        shared_operand = {1'b0, dividend_r};
                        if (op_signed && dividend_sign) begin
                            unary_negate = 1'b1;
                        end
                    end

                    STATE_ABS_DIVISOR: begin
                        shared_operand = {1'b0, divisor_r};
                        if (op_signed && divisor_sign) begin
                            unary_negate = 1'b1;
                        end
                    end

                    STATE_CALC: begin
                        shared_operand = trial_remainder;
                        calc_state     = 1'b1;
                    end

                    STATE_SIGN: begin
                        shared_operand = {1'b0, unsigned_result};
                        if (invert_result) begin
                            unary_negate = 1'b1;
                        end
                    end

                    default: begin
                    end
                endcase
            end

            // 控制状态机时序逻辑
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state   <= STATE_IDLE;
                    busy_o  <= 1'b0;
                    valid_o <= 1'b0;
                end else begin
                    case (state)
                        STATE_IDLE: begin
                            if (ctrl_ready_i) begin
                                valid_o <= 1'b0;
                                if (start_i) begin
                                    state  <= STATE_ABS_DIVIDEND;
                                    busy_o <= 1'b1;
                                end else begin
                                    busy_o <= 1'b0;
                                end
                            end
                        end

                        STATE_ABS_DIVIDEND: begin
                            valid_o <= 1'b0;
                            if (divisor_is_zero) begin
                                state   <= STATE_IDLE;
                                busy_o  <= 1'b0;
                                valid_o <= 1'b1;
                            end else begin
                                state  <= STATE_ABS_DIVISOR;
                                busy_o <= 1'b1;
                            end
                        end

                        STATE_ABS_DIVISOR: begin
                            state  <= STATE_CALC;
                            busy_o <= 1'b1;
                        end

                        STATE_CALC: begin
                            busy_o <= 1'b1;
                            if (count == DIV_COUNT_WIDTH'(1)) begin
                                state <= STATE_SIGN;
                            end
                        end

                        STATE_SIGN: begin
                            state   <= STATE_IDLE;
                            busy_o  <= 1'b0;
                            valid_o <= 1'b1;
                        end

                        default: begin
                            state   <= STATE_IDLE;
                            busy_o  <= 1'b0;
                            valid_o <= 1'b0;
                        end
                    endcase
                end
            end

            // 数据通路打拍寄存器
            always_ff @(posedge clk) begin
                case (state)
                    STATE_IDLE: begin
                        if (ctrl_ready_i && start_i) begin
                            op_r       <= op_i[2:0];
                            dividend_r <= dividend_i;
                            divisor_r  <= divisor_i;
                        end
                    end

                    STATE_ABS_DIVIDEND: begin
                        if (divisor_is_zero) begin
                            if (op_quotient) begin
                                result_o <= {DIV_WIDTH{1'b1}};
                            end else begin
                                result_o <= dividend_r;
                            end
                        end else begin
                            dividend_r    <= shared_sub_result[DIV_WIDTH-1:0];
                            invert_result <= (op_div && (dividend_sign ^ divisor_sign)) ||
                                             (op_rem && dividend_sign);
                        end
                    end

                    STATE_ABS_DIVISOR: begin
                        count      <= DIV_COUNT_WIDTH'(DIV_WIDTH);
                        div_remain <= `ZeroWord;
                        divisor_r  <= shared_sub_result[DIV_WIDTH-1:0];
                    end

                    STATE_CALC: begin
                        // 合并商位收集至 dividend_r 低位，省去独立 32 位商寄存器
                        dividend_r <= dividend_shift_tmp;
                        div_remain <= div_remain_tmp;
                        count      <= count - DIV_COUNT_WIDTH'(1);
                    end

                    STATE_SIGN: begin
                        result_o <= shared_sub_result[DIV_WIDTH-1:0];
                    end

                    default: begin
                    end
                endcase
            end
        end
    endgenerate

endmodule
