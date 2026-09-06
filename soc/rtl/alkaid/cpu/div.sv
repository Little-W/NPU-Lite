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

/*
 * 串行除法执行单元
 *
 * 本模块把一次除法拆成若干拍，向上游报告 busy，完成时只给出一拍 valid
 * 这样可以复用一组减法器，避免组合除法器带来的大面积和低时钟频率问题
 * RV32 使用同一条 33 位减法器处理取绝对值、试减和结果取反；RV64 将一次
 * 试减分为低半部分和高半部分两拍，以减小每拍的进位传播范围
 *
 * 设计目标是让乘除单元保持多周期属性，降低 EXU 内的大组合运算压力，并让
 * 控制器能够在结果未完成时稳定地阻塞相关指令
 */
module div (
    input wire clk,
    input wire rst_n,

    input wire [`REG_DATA_WIDTH-1:0] dividend_i,
    input wire [`REG_DATA_WIDTH-1:0] divisor_i,
    input wire                       start_i,
    input wire                       ctrl_ready_i,
    input wire [                4:0] op_i,

    output reg [`REG_DATA_WIDTH-1:0] result_o,
    output reg busy_o,
    output reg valid_o
);

    generate
        if (`REG_DATA_WIDTH == 64) begin : gen_rv64_small_div
            // RV64 每个商位分两拍计算：先求低 32 位借位，再求高位试减
            // 这种拆分不改变恢复除法算法，只缩短单拍算术深度
            typedef enum logic [2:0] {
                STATE_IDLE    = 3'd0,
                STATE_START   = 3'd1,
                STATE_STEP_LO = 3'd2,
                STATE_STEP_HI = 3'd3,
                STATE_END     = 3'd4
            } state_t;

            localparam int COUNT_WIDTH = $clog2(`REG_DATA_WIDTH + 1);

            state_t state;
            reg [63:0] dividend_r;
            reg [63:0] divisor_r;
            reg [4:0] op_r;
            reg [COUNT_WIDTH-1:0] count;
            reg [63:0] quotient_r;
            reg [64:0] remain_r;
            reg invert_quotient_r;
            reg invert_remainder_r;
            reg op_word_r;
            reg op_quotient_r;
            reg [64:0] trial_r;
            reg [31:0] sub_low_r;
            reg borrow_low_r;

            // 字扩展指令必须在输出端恢复为 32 位有符号结果
            function automatic [63:0] zext32;
                input [31:0] data;
                begin
                    zext32 = {32'b0, data};
                end
            endfunction

            function automatic [63:0] sext32;
                input [31:0] data;
                begin
                    sext32 = 64'($signed(data));
                end
            endfunction

            // 译码结果在启动拍锁存，整个多周期计算期间不依赖上游输入
            wire op_word = op_r[4];
            wire op_div = op_r[0];
            wire op_divu = op_r[1];
            wire op_rem = op_r[2];
            wire op_remu = op_r[3];
            wire op_signed = op_div | op_rem;
            wire op_quotient = op_div | op_divu;

            wire dividend_sign = op_word ? dividend_r[31] : dividend_r[63];
            wire divisor_sign = op_word ? divisor_r[31] : divisor_r[63];
            wire [63:0] dividend_full_abs =
                dividend_r[63] ? (~dividend_r + 64'd1) : dividend_r;
            wire [63:0] divisor_full_abs =
                divisor_r[63] ? (~divisor_r + 64'd1) : divisor_r;
            wire [31:0] dividend_word_abs =
                dividend_r[31] ? (~dividend_r[31:0] + 32'd1) : dividend_r[31:0];
            wire [31:0] divisor_word_abs =
                divisor_r[31] ? (~divisor_r[31:0] + 32'd1) : divisor_r[31:0];
            wire [63:0] dividend_abs =
                op_signed ? (op_word ? zext32(dividend_word_abs) : dividend_full_abs) :
                            (op_word ? zext32(dividend_r[31:0]) : dividend_r);
            wire [63:0] divisor_abs =
                op_signed ? (op_word ? zext32(divisor_word_abs) : divisor_full_abs) :
                            (op_word ? zext32(divisor_r[31:0]) : divisor_r);
            wire [63:0] dividend_abs_aligned =
                op_word ? {dividend_abs[31:0], 32'b0} : dividend_abs;
            wire divisor_is_zero =
                op_word ? (divisor_r[31:0] == 32'b0) : (divisor_r == 64'b0);

            // STATE_STEP_LO 保存低半部分试减和借位；STATE_STEP_HI 使用该借位
            // 完成高半部分试减，并同时移入一个新的商位
            wire [64:0] trial_next = {remain_r[63:0], dividend_r[63]};
            wire [32:0] sub_low_next =
                {1'b0, trial_next[31:0]} - {1'b0, divisor_r[31:0]};
            wire [33:0] sub_high_next =
                {1'b0, trial_r[64:32]} -
                {1'b0, 1'b0, divisor_r[63:32]} -
                {{33{1'b0}}, borrow_low_r};
            wire trial_ge_divisor = ~sub_high_next[33];
            wire [64:0] remain_sub_next =
                {sub_high_next[32:0], sub_low_r};
            wire [64:0] remain_after_step =
                trial_ge_divisor ? remain_sub_next : trial_r;
            wire [63:0] quotient_after_step =
                {quotient_r[62:0], trial_ge_divisor};
            wire [63:0] quotient_signed =
                invert_quotient_r ? (~quotient_r + 64'd1) : quotient_r;
            wire [63:0] remainder_signed =
                invert_remainder_r ? (~remain_r[63:0] + 64'd1) : remain_r[63:0];
            wire [63:0] quotient_result =
                op_word_r ? sext32(quotient_signed[31:0]) : quotient_signed;
            wire [63:0] remainder_result =
                op_word_r ? sext32(remainder_signed[31:0]) : remainder_signed;

            // 状态机只维护请求接收、迭代和结果可见时刻；数据寄存器在后续时序块
            // 单独更新，便于综合工具识别紧凑的状态控制逻辑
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
                            // RISC-V 规定除零的商为全 1，余数为原被除数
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
                            // 低半部分与被除数移位分开处理，避免 65 位减法落在同拍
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
                            // valid 仅在结果写入后的完成拍置位，便于写回单元采样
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

            // 数据通路与状态通路分离，STATE_START 完成符号预处理，两个 STEP 状态
            // 依次完成一轮恢复除法，STATE_END 再选择商或余数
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
                            count              <= op_word ? COUNT_WIDTH'(32) : COUNT_WIDTH'(64);
                            quotient_r         <= 64'b0;
                            remain_r           <= 65'b0;
                            dividend_r         <= dividend_abs_aligned;
                            divisor_r          <= divisor_abs;
                            op_word_r          <= op_word;
                            op_quotient_r      <= op_quotient;
                            invert_quotient_r  <= op_signed && (dividend_sign ^ divisor_sign);
                            invert_remainder_r <= op_signed && dividend_sign;
                        end
                    end

                    STATE_STEP_LO: begin
                        // 低位差和借位必须寄存，供下一拍高位减法使用
                        trial_r      <= trial_next;
                        sub_low_r    <= sub_low_next[31:0];
                        borrow_low_r <= sub_low_next[32];
                        dividend_r   <= {dividend_r[62:0], 1'b0};
                    end

                    STATE_STEP_HI: begin
                        // 高位结果决定本轮商位，并递减剩余迭代次数
                        quotient_r <= quotient_after_step;
                        remain_r   <= remain_after_step;
                        count      <= count - COUNT_WIDTH'(1);
                    end

                    STATE_END: begin
                        result_o <= op_quotient_r ? quotient_result : remainder_result;
                    end

                    default: begin
                    end
                endcase
            end
        end else begin : gen_rv32_div
            // RV32 依次执行取数、被除数取绝对值、除数取绝对值、逐位试减和结果符号恢复
            // 每个阶段复用同一组 33 位减法资源
            localparam logic [2:0] STATE_IDLE         = 3'd0;
            localparam logic [2:0] STATE_ABS_DIVIDEND = 3'd1;
            localparam logic [2:0] STATE_ABS_DIVISOR  = 3'd2;
            localparam logic [2:0] STATE_CALC         = 3'd3;
            localparam logic [2:0] STATE_SIGN         = 3'd4;

            localparam int DIV_WIDTH = `REG_DATA_WIDTH;
            localparam int DIV_COUNT_WIDTH = $clog2(DIV_WIDTH + 1);
            reg [2:0] state;
            reg [`REG_DATA_WIDTH-1:0] dividend_r;
            reg [`REG_DATA_WIDTH-1:0] divisor_r;
            reg [2:0] op_r;
            reg [DIV_COUNT_WIDTH-1:0] count;
            reg [`REG_DATA_WIDTH-1:0] div_result;
            reg [`REG_DATA_WIDTH-1:0] div_remain;
            reg invert_result;

            // 所有宽算术操作共用一条时分复用的进位链，用于取绝对值和结果取反
            // 本块先逐位取反，再减去全 1，等价于加 1
            // 因此两个一元操作只需选择一份宽操作数，无需分别选择减数和被减数
            reg  [32:0] shared_operand;

            wire op_div = op_r[0];
            wire op_divu = op_r[1];
            wire op_rem = op_r[2];
            wire op_signed = op_div | op_rem;
            wire op_quotient = op_div | op_divu;

            wire dividend_sign = dividend_r[DIV_WIDTH-1];
            wire divisor_sign  = divisor_r[DIV_WIDTH-1];
            wire divisor_is_zero = (divisor_r == `ZeroWord);

            reg calc_state;
            reg unary_negate;
            wire [32:0] shared_lhs =
                shared_operand ^ {33{unary_negate}};
            wire [32:0] shared_rhs = calc_state ? {1'b0, divisor_r} :
                                                  {33{unary_negate}};
            wire [32:0] shared_sub_result = shared_lhs - shared_rhs;

            wire [`REG_DATA_WIDTH:0] trial_remainder = {div_remain, dividend_r[DIV_WIDTH-1]};
            wire trial_ge_divisor = ~shared_sub_result[DIV_WIDTH];
            wire [`REG_DATA_WIDTH-1:0] div_remain_tmp =
                trial_ge_divisor ? shared_sub_result[DIV_WIDTH-1:0] :
                                   trial_remainder[DIV_WIDTH-1:0];
            wire [`REG_DATA_WIDTH-1:0] div_result_tmp = {div_result[DIV_WIDTH-2:0], trial_ge_divisor};
            wire [`REG_DATA_WIDTH-1:0] dividend_shift_tmp = {dividend_r[DIV_WIDTH-2:0], 1'b0};
            wire [`REG_DATA_WIDTH-1:0] unsigned_result =
                op_quotient ? div_result : div_remain;

            // 共享减法器的一元操作数由当前状态选择，各分支先给出默认值，防止产生锁存器
            // 无关状态也不会翻转宽数据总线
            always_comb begin
                shared_operand = 33'b0;
                calc_state = 1'b0;
                unary_negate = 1'b0;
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
                        // 恢复除法的核心：将余数左移后减去当前除数
                        shared_operand = trial_remainder;
                        calc_state = 1'b1;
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

            // 控制状态机不直接处理宽数据，仅决定何时推进阶段和报告完成
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state         <= STATE_IDLE;
                    busy_o        <= 1'b0;
                    valid_o       <= 1'b0;
                end else begin
                    case (state)
                        STATE_IDLE: begin
                            if (ctrl_ready_i) begin
                                valid_o <= 1'b0;
                                if (start_i) begin
                                    state  <= STATE_ABS_DIVIDEND;
                                    busy_o <= 1'b1;
                                end else begin
                                    busy_o     <= 1'b0;
                                end
                            end
                        end

                        STATE_ABS_DIVIDEND: begin
                            // 除零直接结束，不进入迭代阶段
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
                            // count 到最后一位后转入符号恢复阶段
                            busy_o <= 1'b1;
                            if (count == {{(DIV_COUNT_WIDTH-1){1'b0}}, 1'b1}) begin
                                state <= STATE_SIGN;
                            end
                        end

                        STATE_SIGN: begin
                            state   <= STATE_IDLE;
                            busy_o  <= 1'b0;
                            valid_o <= 1'b1;
                        end

                        default: begin
                        end
                    endcase
                end
            end

            // 数据寄存器在状态稳定后更新，使每一拍只执行一个主要算术动作
            // 该结构复用同一减法器，不展开多份相同的计算逻辑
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
                        // 除零结果遵循 ISA 规定，正常情况保存被除数的绝对值
                        if (divisor_is_zero) begin
                            if (op_quotient) begin
                                result_o <= {`REG_DATA_WIDTH{1'b1}};
                            end else begin
                                result_o <= dividend_r;
                            end
                        end else begin
                            dividend_r <= shared_sub_result[DIV_WIDTH-1:0];
                            if ((op_div && (dividend_sign ^ divisor_sign)) ||
                                (op_rem && dividend_sign)) begin
                                invert_result <= 1'b1;
                            end else begin
                                invert_result <= 1'b0;
                            end
                        end
                    end

                    STATE_ABS_DIVISOR: begin
                        // 初始化恢复除法所需的商、余数和迭代计数器
                        count      <= DIV_COUNT_WIDTH'(DIV_WIDTH);
                        div_result <= `ZeroWord;
                        div_remain <= `ZeroWord;
                        divisor_r  <= shared_sub_result[DIV_WIDTH-1:0];
                    end

                    STATE_CALC: begin
                        // 每拍产生一个商位，并把未完成余数保存在寄存器中
                        dividend_r <= dividend_shift_tmp;
                        div_result <= div_result_tmp;
                        div_remain <= div_remain_tmp;
                        count      <= count - {{(DIV_COUNT_WIDTH-1){1'b0}}, 1'b1};
                    end

                    STATE_SIGN: begin
                        // shared_sub_result 已在组合块中选择为最终的有符号结果
                        result_o <= shared_sub_result[DIV_WIDTH-1:0];
                    end

                    default: begin
                    end
                endcase
            end
        end
    endgenerate

endmodule
