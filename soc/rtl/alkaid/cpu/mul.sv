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

// 乘法器按 16x16 分段计算部分积，在 s2 后寄存归约结果，并用行和寄存器避免单个宽乘法器和过长累加链
module mul #(
    // 默认面积配置在RV32下复用一个DSP完成四次16x16部分积计算，
    // 并增加一个具有弹性缓冲的17x17低位快速DSP
    parameter bit AREA_OPT = 1'b0,
    // 默认RV64实现不变；该参数允许验证分段RV64实现
    parameter bit USE_SEGMENTED_RV64 = 1'b0,
    // P3 的时钟目标较宽松，仍保留正常 EX 到 WBU 的结果寄存位置
    // 因此 RV32 可使用一拍寄存的完整 DSP 乘积，而无需迭代和快速低位控制状态机
    parameter bit SINGLE_CYCLE_RV32 = 1'b0,
    // P3 仅保留传输编号，WBU 从 HDU 编号表取得目的寄存器
    parameter bit COMPACT_STAGE3_WADDR = 1'b0
) (
    input wire clk,
    input wire rst_n,

    // 来自执行单元的输入
    input wire [ `REG_DATA_WIDTH-1:0] multiplicand_i,  // 被乘数
    input wire [ `REG_DATA_WIDTH-1:0] multiplier_i,    // 乘数
    // 紧凑请求有效位只驱动快速 DSP 的操作数寄存器，也可以覆盖慢速请求
    // 慢速请求写入的操作数不会被使用，因此 DSP 时钟使能不依赖宽的快慢分类结果
    input wire                        operand_capture_i,
    input wire                        valid_in,        // 输入有效信号
    input wire                        ctrl_ready_i,    // 控制器准备好信号
    input wire [                 3:0] op_i,            // 操作类型（指令编码）
    input wire [ `REG_ADDR_WIDTH-1:0] reg_waddr_i,     // 写回地址
    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,     // 提交ID

    // 输出到执行单元
    output logic [ `REG_DATA_WIDTH-1:0] result_o,     // 乘法结果
    output logic                        valid_o,      // 结果有效信号
    output logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_o,  // 写回地址输出
    output logic [`COMMIT_ID_WIDTH-1:0] commit_id_o,  // 提交ID输出
    output wire                         ready_o,      // 输入接收就绪
    // RV32 快速和慢速通道的可用条件不同，分别输出只含状态的有效位
    // 缓冲请求可以检查就绪状态，而不把宽操作数数据反馈到全局 stall 控制
    output wire                         fast_ready_o,
    output wire                         slow_ready_o
);

    // 根据数据宽度和参数选择迭代或分段实现；各分支接口保持一致
    generate
        if ((`REG_DATA_WIDTH == 64) && !USE_SEGMENTED_RV64) begin : gen_rv64_iter
            // 默认 RV64 迭代器逐行逐列累加 16 位部分积，优先控制高位乘法的组合面积
            localparam int CHUNK_WIDTH = 16;
            localparam int PRODUCT_WIDTH = 128;
            localparam int PART_WIDTH = 32;

            localparam [1:0] ST_IDLE = 2'd0;
            localparam [1:0] ST_ITER = 2'd1;
            localparam [1:0] ST_RESULT = 2'd2;

            // RV64 迭代状态记录当前 16 位行列位置，避免一次形成完整 64 位乘积
            reg [1:0] state_q;
            reg [3:0] op_q;
            reg result_sign_q;
            reg [`REG_ADDR_WIDTH-1:0] reg_waddr_q;
            reg [`COMMIT_ID_WIDTH-1:0] commit_id_q;
            reg [63:0] multiplicand_abs_q;
            reg [63:0] multiplier_abs_q;
            reg [PRODUCT_WIDTH-1:0] product_acc_q;
            reg [1:0] row_q;
            reg [1:0] col_q;
            // The next pair of 16-bit terms is selected one cycle early.
            // This keeps the row/column-to-64-bit mux off the DSP plus
            // 128-bit accumulator timing path.
            reg [15:0] iter_multiplicand_chunk_q;
            reg [15:0] iter_multiplier_chunk_q;
            // Fast MULW and slow wide-product responses are registered in
            // separate banks.  Their selection and MULW sign extension are
            // consequently after, rather than before, the result registers.
            reg [31:0] fast_result_q;
            reg [63:0] slow_result_q;
            reg result_fast_q;

            wire op_mulh = (op_i == 4'b0010);
            wire op_mulhsu = (op_i == 4'b0100);
            wire mcand_signed = op_mulh | op_mulhsu;
            wire mplier_signed = op_mulh;
            wire mcand_is_neg = mcand_signed & multiplicand_i[63];
            wire mplier_is_neg = mplier_signed & multiplier_i[63];
            wire [63:0] multiplicand_abs =
                mcand_is_neg ? (~multiplicand_i + 64'd1) : multiplicand_i;
            wire [63:0] multiplier_abs =
                mplier_is_neg ? (~multiplier_i + 64'd1) : multiplier_i;

            // 字操作结果需要在 RV64 输出端符号扩展，局部函数避免多个状态重复拼接
            function automatic [63:0] sext32;
                input [31:0] data;
                begin
                    sext32 = 64'($signed(data));
                end
            endfunction

            function automatic [31:0] low32_from_parts;
                input [PART_WIDTH-1:0] p00;
                input [PART_WIDTH-1:0] p01;
                input [PART_WIDTH-1:0] p10;
                logic [17:0] mid_sum;
                begin
                    mid_sum          = {2'b0, p00[31:16]} + {2'b0, p01[15:0]} + {2'b0, p10[15:0]};
                    low32_from_parts = {mid_sum[15:0], p00[15:0]};
                end
            endfunction

            function automatic [31:0] low32_from_operands;
                input [63:0] multiplicand;
                input [63:0] multiplier;
                logic [63:0] low_product;
                begin
                    // MULW only observes the low 32 bits.  A direct 32x32
                    // expression exposes that truncation to synthesis;
                    // sign does not affect the product's low half, so this
                    // is equivalent to the former three-partial-product sum.
                    low_product = multiplicand[31:0] * multiplier[31:0];
                    low32_from_operands = low_product[31:0];
                end
            endfunction

            // 每轮只取一个 16 位乘数和被乘数片段，部分积扩展后累加到统一寄存器
            function automatic [15:0] select_chunk64;
                input [63:0] data;
                input [1:0] idx;
                begin
                    unique case (idx)
                        2'd0: select_chunk64 = data[15:0];
                        2'd1: select_chunk64 = data[31:16];
                        2'd2: select_chunk64 = data[47:32];
                        default: select_chunk64 = data[63:48];
                    endcase
                end
            endfunction

            function automatic [PRODUCT_WIDTH-1:0] extend_part64;
                input [PART_WIDTH-1:0] part;
                input [2:0] shift_chunks;
                begin
                    unique case (shift_chunks)
                        3'd0: extend_part64 = {96'b0, part};
                        3'd1: extend_part64 = {80'b0, part, 16'b0};
                        3'd2: extend_part64 = {64'b0, part, 32'b0};
                        3'd3: extend_part64 = {48'b0, part, 48'b0};
                        3'd4: extend_part64 = {32'b0, part, 64'b0};
                        3'd5: extend_part64 = {16'b0, part, 80'b0};
                        default: extend_part64 = {part, 96'b0};
                    endcase
                end
            endfunction

            function automatic [PRODUCT_WIDTH-1:0] restore_sign64;
                input logic sign;
                input logic [PRODUCT_WIDTH-1:0] product_abs;
                begin
                    restore_sign64 = sign ? (~product_abs + 128'd1) : product_abs;
                end
            endfunction

            function automatic [63:0] select_result64;
                input logic [3:0] op;
                input logic [PRODUCT_WIDTH-1:0] product;
                begin
                    unique case (op)
                        4'b0001: select_result64 = product[63:0];
                        4'b0011: select_result64 = sext32(product[31:0]);
                        4'b0010, 4'b0100, 4'b1000: select_result64 = product[127:64];
                        default: select_result64 = `ZeroWord;
                    endcase
                end
            endfunction

            // 低位乘法可直接使用快速阶段，高位乘法进入部分积累加流程
            wire fast_low_op = (op_i == 4'b0011);
            wire input_fire = valid_in && ready_o;
            wire [31:0] fast_low_result =
                low32_from_operands(multiplicand_i, multiplier_i);
            wire [15:0] iter_multiplicand_chunk = iter_multiplicand_chunk_q;
            wire [15:0] iter_multiplier_chunk = iter_multiplier_chunk_q;
            wire [PART_WIDTH-1:0] iter_part_product =
                iter_multiplicand_chunk * iter_multiplier_chunk;
            wire [PRODUCT_WIDTH-1:0] iter_part_ext =
                extend_part64(iter_part_product, {1'b0, row_q} + {1'b0, col_q});
            wire [PRODUCT_WIDTH-1:0] product_acc_next = product_acc_q + iter_part_ext;
            wire last_iter = (row_q == 2'd3) && (col_q == 2'd3);
            wire [1:0] iter_row_next =
                (col_q == 2'd3) ? (row_q + 2'd1) : row_q;
            wire [1:0] iter_col_next =
                (col_q == 2'd3) ? 2'd0 : (col_q + 2'd1);

            assign fast_ready_o = (state_q == ST_IDLE) && ctrl_ready_i;
            assign slow_ready_o = fast_ready_o;
            assign ready_o = fast_ready_o;
            assign result_o = result_fast_q ?
                              sext32(fast_result_q) : slow_result_q;

            // 状态机只控制接收、累加和结果保持，输出 valid 等待写回端确认
            // 迭代状态机在写回端接收结果前保持 valid，防止下一请求覆盖完成乘积
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state_q <= ST_IDLE;
                    valid_o <= 1'b0;
                end else begin
                    if (valid_o && ctrl_ready_i) begin
                        valid_o <= 1'b0;
                    end

                    unique case (state_q)
                        ST_IDLE: begin
                            if (input_fire) begin
                                if (fast_low_op) begin
                                    valid_o <= 1'b1;
                                end else begin
                                    valid_o <= 1'b0;
                                    state_q <= ST_ITER;
                                end
                            end
                        end

                        ST_ITER: begin
                            if (last_iter) begin
                                state_q <= ST_RESULT;
                            end
                        end

                        ST_RESULT: begin
                            valid_o <= 1'b1;
                            state_q <= ST_IDLE;
                        end

                        default: begin
                            state_q <= ST_IDLE;
                            valid_o <= 1'b0;
                        end
                    endcase
                end
            end

            // 数据寄存器与状态分离更新，单拍只完成一项部分积或行列计数变化
            always_ff @(posedge clk) begin
                unique case (state_q)
                    ST_IDLE: begin
                        if (input_fire) begin
                            if (fast_low_op) begin
                                fast_result_q <= fast_low_result;
                                result_fast_q <= 1'b1;
                                reg_waddr_o <= reg_waddr_i;
                                commit_id_o <= commit_id_i;
                            end else begin
                                reg_waddr_q        <= reg_waddr_i;
                                commit_id_q        <= commit_id_i;
                                op_q               <= op_i;
                                result_sign_q      <= mcand_is_neg ^ mplier_is_neg;
                                multiplicand_abs_q <= multiplicand_abs;
                                multiplier_abs_q   <= multiplier_abs;
                                product_acc_q      <= {PRODUCT_WIDTH{1'b0}};
                                row_q              <= 2'd0;
                                col_q              <= 2'd0;
                                // The first ST_ITER cycle still consumes
                                // (row,col)=(0,0), so this inserts no bubble.
                                iter_multiplicand_chunk_q <= multiplicand_abs[15:0];
                                iter_multiplier_chunk_q   <= multiplier_abs[15:0];
                            end
                        end
                    end

                    ST_ITER: begin
                        product_acc_q <= product_acc_next;
                        // Preselect operands for precisely the next row/col.
                        // The final iteration has no consumer, so leave the
                        // payload unchanged rather than add useless toggles.
                        if (!last_iter) begin
                            iter_multiplicand_chunk_q <=
                                select_chunk64(multiplicand_abs_q, iter_row_next);
                            iter_multiplier_chunk_q <=
                                select_chunk64(multiplier_abs_q, iter_col_next);
                        end
                        if (col_q == 2'd3) begin
                            row_q <= row_q + 2'd1;
                            col_q <= 2'd0;
                        end else begin
                            col_q <= col_q + 2'd1;
                        end
                    end

                    ST_RESULT: begin
                        logic [PRODUCT_WIDTH-1:0] product_signed;

                        product_signed = restore_sign64(result_sign_q, product_acc_q);
                        slow_result_q <= select_result64(op_q, product_signed);
                        result_fast_q <= 1'b0;
                        reg_waddr_o <= reg_waddr_q;
                        commit_id_o <= commit_id_q;
                    end

                    default: begin
                    end
                endcase
            end
        end else if (SINGLE_CYCLE_RV32 && (`REG_DATA_WIDTH == 32)) begin : gen_rv32_single_cycle
            // 在 33×33 有符号乘法前先选择操作数符号
            // 无符号 RV32 操作数在 33 位表示中为正，有符号操作数保留符号位
            // 四种 RV32 M 扩展变体共享同一组合乘法器或 DSP，只在乘积寄存器后选择结果片段
            wire op_mulh = (op_i == 4'b0010);
            wire op_mulhsu = (op_i == 4'b0100);
            wire signed [32:0] multiplicand_ext =
                (op_mulh || op_mulhsu) ?
                    $signed({multiplicand_i[31], multiplicand_i}) :
                    $signed({1'b0, multiplicand_i});
            wire signed [32:0] multiplier_ext =
                op_mulh ? $signed({multiplier_i[31], multiplier_i}) :
                    $signed({1'b0, multiplier_i});
            wire signed [65:0] product_ext = multiplicand_ext * multiplier_ext;
            wire [63:0] product_bits = product_ext[63:0];
            assign ready_o = ctrl_ready_i;
            assign fast_ready_o = ctrl_ready_i;
            assign slow_ready_o = ctrl_ready_i;

            wire input_fire = valid_in && ready_o;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    valid_o <= 1'b0;
                end else if (ctrl_ready_i) begin
                    valid_o <= input_fire;
                    if (input_fire) begin
                        unique case (op_i)
                            4'b0001: result_o <= product_bits[31:0];
                            4'b0011: result_o <= product_bits[31:0];
                            4'b0010,
                            4'b0100,
                            4'b1000: result_o <= product_bits[63:32];
                            default: result_o <= `ZeroWord;
                        endcase
                        reg_waddr_o <= COMPACT_STAGE3_WADDR ?
                                       `ZeroReg : reg_waddr_i;
                        commit_id_o <= commit_id_i;
                    end
                end
            end
        end else if (AREA_OPT) begin : gen_rv32_area_iter
            // 面积模式复用一个小乘法步骤，发射级在乘法器忙碌时保持原始请求
            // 四个迭代阶段使用同一编码状态区域，阶段位直接选择两个 radix-2^16 数据块
            // 不让四个相等比较项驱动每个 DSP 操作数选择器，IDLE、HOLD 和 WAIT 状态保持在该区域之外
            localparam [2:0] ST_IDLE = 3'b000;
            localparam [2:0] ST_HOLD = 3'b001;
            localparam [2:0] ST_WAIT = 3'b010;
            localparam [2:0] ST_P00  = 3'b100;
            localparam [2:0] ST_P01  = 3'b101;
            localparam [2:0] ST_P10  = 3'b110;
            localparam [2:0] ST_P11  = 3'b111;

            reg [2:0] state_q;
            reg high_result_q;
            // 在阶段切换时预选被乘数，而不让 state_q[1] 直接驱动迭代 DSP A 输入
            // P00/P01 使用已寄存低块；P01 时钟沿装入已寄存的有符号高块供 P10/P11 使用
            // 该方式保持四拍次序，并使当前数据块寄存器贴近或推导为 DSP 输入寄存器
            reg signed [16:0] iter_multiplicand_q;
            reg signed [16:0] high_multiplicand_q;
            // 保留两个 radix-2^16 乘数块，同时向迭代 DSP 提供独立寄存的数据块仅该
            // 17 位寄存器驱动 DSP B 输入，阶段选择器在前一阶段切换时放在其 D 输入
            reg [15:0] multiplier_low_q;
            reg signed [16:0] multiplier_high_q;
            reg signed [16:0] iter_multiplier_q;
            // 原始 DSP 列结果保存在寄存器中，下一阶段在 C 输入侧完成 radix 对齐
            // 乘法器到寄存器的递推不再包含 B 输入阶段选择器、乘后移位和完整结果选择器
            reg signed [33:0] column_sum_q;
            // 第二个 DSP 处理两个操作数均可表示为有符号或无符号 16 位值的常见低半结果
            // 该弹性阶段与迭代 DSP 分离，使宽 MUL 和所有高半结果仍共享原有执行引擎
            reg fast_valid_q;
            reg signed [16:0] fast_multiplicand_q;
            reg signed [16:0] fast_multiplier_q;
            // input_reg_waddr_q 和 input_commit_id_q 由快速阶段与一个迭代请求共享同一时钟沿，因此只能接收其中之一
            // 迭代引擎会阻止新的输入，直到当前结果完成写回
            reg [`REG_ADDR_WIDTH-1:0] input_reg_waddr_q;
            reg [`COMMIT_ID_WIDTH-1:0] input_commit_id_q;

            wire op_mulh = (op_i == 4'b0010);
            wire op_mulhsu = (op_i == 4'b0100);
            wire low_result_op =
                (op_i == 4'b0001) || (op_i == 4'b0011);
            wire multiplicand_sext16 =
                (multiplicand_i[31:16] == {16{multiplicand_i[15]}});
            wire multiplier_sext16 =
                (multiplier_i[31:16] == {16{multiplier_i[15]}});
            wire multiplicand_zext16 =
                (multiplicand_i[31:16] == 16'b0);
            wire multiplier_zext16 =
                (multiplier_i[31:16] == 16'b0);
            wire fast_low_op =
                low_result_op &&
                (multiplicand_sext16 || multiplicand_zext16) &&
                (multiplier_sext16 || multiplier_zext16);
            wire signed [16:0] fast_low_multiplicand =
                multiplicand_sext16 ?
                    {multiplicand_i[15], multiplicand_i[15:0]} :
                    {1'b0, multiplicand_i[15:0]};
            wire signed [16:0] fast_low_multiplier =
                multiplier_sext16 ?
                    {multiplier_i[15], multiplier_i[15:0]} :
                    {1'b0, multiplier_i[15:0]};
            wire signed [33:0] fast_product =
                fast_multiplicand_q * fast_multiplier_q;
            wire fast_stage_ready = !fast_valid_q || ctrl_ready_i;

            assign fast_ready_o =
                (state_q == ST_IDLE) && fast_stage_ready;
            // 为两路提供相同的只含状态的接收有效位
            // 共享输出忙碌时到达的慢请求保留在已有迭代操作数寄存器中，并在 ST_WAIT 状态等待
            // 因此宽的快慢分类不再驱动 MUL 就绪、EXU stall 或全局 ID stall 控制
            assign slow_ready_o = fast_ready_o;
            assign ready_o = fast_ready_o;

            wire input_fire = valid_in && ready_o;
            wire fast_input_fire = input_fire && fast_low_op;
            wire slow_input_fire = input_fire && !fast_low_op;
            wire signed [33:0] iter_part_product =
                iter_multiplicand_q * iter_multiplier_q;
            // 奇数阶段使用前一原始和的有符号 radix-2^16 进位，偶数阶段使用完整跨列和；
            // state_q[0] 正是 P01/P11 的奇数阶段位
            wire signed [33:0] column_carry =
                state_q[0] ? (column_sum_q >>> 16) : column_sum_q;
            wire signed [33:0] column_sum_next =
                iter_part_product + column_carry;

            // 面积模式状态机按低位、高位和结果阶段推进，不实例化吞吐缓冲
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state_q <= ST_IDLE;
                    valid_o <= 1'b0;
                    fast_valid_q <= 1'b0;
                end else begin
                    // 同一时钟沿推进并重新填充快速路径写回槽，stall 时空闲快速级也可以接收一个请求
                    if (fast_stage_ready) begin
                        fast_valid_q <= fast_input_fire;
                    end

                    // 快速结果使用共享输出寄存器，只有较早的快速结果退休后才能接收慢请求，以保持各路径的发射顺序
                    if (ctrl_ready_i) begin
                        valid_o <= 1'b0;
                        if ((state_q == ST_IDLE) && fast_valid_q) begin
                            valid_o <= 1'b1;
                        end
                    end

                    case (state_q)
                        ST_IDLE: begin
                            if (ctrl_ready_i && fast_valid_q) begin
                                result_o <= fast_product[31:0];
                                reg_waddr_o <= input_reg_waddr_q;
                                commit_id_o <= input_commit_id_q;
                            end

                            if (slow_input_fire) begin
                                high_result_q <=
                                    (op_i == 4'b0010) ||
                                    (op_i == 4'b0100) ||
                                    (op_i == 4'b1000);
                                iter_multiplicand_q <= $signed({
                                    1'b0, multiplicand_i[15:0]
                                });
                                high_multiplicand_q <= $signed({
                                    (op_mulh || op_mulhsu) &&
                                        multiplicand_i[31],
                                    multiplicand_i[31:16]
                                });
                                multiplier_low_q <= multiplier_i[15:0];
                                multiplier_high_q <= $signed({
                                    op_mulh && multiplier_i[31],
                                    multiplier_i[31:16]
                                });
                                iter_multiplier_q <= $signed({
                                    1'b0, multiplier_i[15:0]
                                });
                                column_sum_q <= 34'sd0;
                                // 只有全部较早输出离开共享结果寄存器后才可以启动 DSP 阶段
                                // 当前请求已经在该时钟沿接收并捕获
                                state_q <= (!fast_valid_q && ctrl_ready_i) ?
                                           ST_P00 : ST_WAIT;
                            end
                        end

                        ST_WAIT: begin
                            if (ctrl_ready_i) begin
                                state_q <= ST_P00;
                            end
                        end

                        ST_P00: begin
                            column_sum_q <= column_sum_next;
                            result_o[15:0] <= column_sum_next[15:0];
                            iter_multiplier_q <= multiplier_high_q;
                            state_q <= ST_P01;
                        end

                        ST_P01: begin
                            column_sum_q <= column_sum_next;
                            iter_multiplicand_q <= high_multiplicand_q;
                            iter_multiplier_q <= $signed({
                                1'b0, multiplier_low_q
                            });
                            state_q <= ST_P10;
                        end

                        ST_P10: begin
                            column_sum_q <= column_sum_next;
                            result_o[31:16] <= column_sum_next[15:0];
                            iter_multiplier_q <= multiplier_high_q;
                            state_q <= ST_P11;
                        end

                        ST_P11: begin
                            if (high_result_q) begin
                                result_o <= column_sum_next[31:0];
                            end
                            reg_waddr_o <= input_reg_waddr_q;
                            commit_id_o <= input_commit_id_q;
                            valid_o <= 1'b1;
                            state_q <= ST_HOLD;
                        end

                        ST_HOLD: begin
                            if (ctrl_ready_i) begin
                                valid_o <= 1'b0;
                                state_q <= ST_IDLE;
                            end
                        end

                        default: begin
                            state_q <= ST_IDLE;
                            valid_o <= 1'b0;
                            fast_valid_q <= 1'b0;
                        end
                    endcase
                end
            end

            always_ff @(posedge clk) begin
                // 宽快速/慢速分类不进入推断 DSP 时钟使能，与吞吐实现保持一致
                if (operand_capture_i && fast_stage_ready) begin
                    fast_multiplicand_q <= fast_low_multiplicand;
                    fast_multiplier_q <= fast_low_multiplier;
                end

                if (input_fire) begin
                    input_reg_waddr_q <= reg_waddr_i;
                    input_commit_id_q <= commit_id_i;
                end
            end
        end else begin : gen_segmented
            // 吞吐模式把部分积寄存后再求和，快速低位操作可绕过慢速行累加
            localparam int CHUNK_WIDTH = 16;
            localparam int CHUNK_COUNT = `REG_DATA_WIDTH / CHUNK_WIDTH;
            localparam int PART_COUNT = CHUNK_COUNT * CHUNK_COUNT;
            localparam int PRODUCT_WIDTH = 2 * `REG_DATA_WIDTH;
            // 每个分块携带显式符号扩展位，使有符号高半操作使用直接 radix-2^16 展开，
            // 不必在 DSP 前计算全宽绝对值
            localparam int PART_WIDTH = 2 * (CHUNK_WIDTH + 1);
            // 最高部分积移至乘积最高位，其两个符号扩展位超出该乘积，绝不会影响 MUL/MULH 结果
            // 仅保存有意义位，不依赖 Vivado 从最终 DSP 结果寄存器修剪两位
            localparam int TOP_PART_WIDTH = PART_WIDTH - 2;

            localparam [1:0] ST_IDLE = 2'd0;
            localparam [1:0] ST_MUL = 2'd1;
            localparam [1:0] ST_ROW = 2'd2;
            localparam [1:0] ST_RESULT = 2'd3;

            reg [1:0] state_q;
            reg [3:0] op_q;
            reg [`REG_ADDR_WIDTH-1:0] reg_waddr_q;
            reg [`COMMIT_ID_WIDTH-1:0] commit_id_q;
            // 快速低半乘法使用一项弹性输入级保存 17 位操作数，切断发射数据到 DSP 再到结果寄存器的长路径
            // 该输入级仍允许每拍接收一项请求
            reg fast_valid_q;
            reg signed [16:0] fast_multiplicand_q;
            reg signed [16:0] fast_multiplier_q;
            reg [`REG_ADDR_WIDTH-1:0] fast_reg_waddr_q;
            reg [`COMMIT_ID_WIDTH-1:0] fast_commit_id_q;
            // 慢速/高半操作先在本地分块寄存器保存原始操作数，下一拍独立对最高分块施加符号属性
            // 除保持既有流水外，还避免旁路驱动的 32 位绝对值进位链进入 DSP 输入寄存器
            reg slow_mcand_signed_q;
            reg slow_mplier_signed_q;
            reg [CHUNK_WIDTH-1:0] slow_multiplicand_chunk_q[0:CHUNK_COUNT-1];
            reg [CHUNK_WIDTH-1:0] slow_multiplier_chunk_q[0:CHUNK_COUNT-1];
            reg signed [PART_WIDTH-1:0] part_product_q[0:PART_COUNT-2];
            reg [TOP_PART_WIDTH-1:0] part_product_top_q;
            wire signed [PART_WIDTH-1:0] part_product[0:PART_COUNT-1];
            wire [PRODUCT_WIDTH-1:0] segmented_product;

            for (genvar part = 0; part < PART_COUNT; part = part + 1) begin : gen_part_product_view
                if (part == PART_COUNT-1) begin : gen_top_part
                    // 被丢弃高位会移出乘积宽度，因此该部分积寄存器刻意使用零扩展而非有符号再扩展
                    assign part_product[part] =
                        {{(PART_WIDTH-TOP_PART_WIDTH){1'b0}},
                         part_product_top_q};
                end else begin : gen_regular_part
                    assign part_product[part] = part_product_q[part];
                end
            end

            wire op_mulh = (op_i == 4'b0010);
            wire op_mulhsu = (op_i == 4'b0100);
            wire mcand_signed = op_mulh | op_mulhsu;
            wire mplier_signed = op_mulh;
            // 分段实现把操作数划分为较小乘法块，RV64 时再通过行累加得到完整结果
            function automatic [`REG_DATA_WIDTH-1:0] sext32;
                input [31:0] data;
                begin
                    sext32 = `REG_DATA_WIDTH'($signed(data));
                end
            endfunction

            function automatic signed [CHUNK_WIDTH:0] extend_operand_chunk;
                input [CHUNK_WIDTH-1:0] chunk;
                input logic is_high_chunk;
                input logic operand_signed;
                logic sign_bit;
                begin
                    sign_bit = is_high_chunk && operand_signed &&
                               chunk[CHUNK_WIDTH-1];
                    extend_operand_chunk = $signed({sign_bit, chunk});
                end
            endfunction

            function automatic signed [PART_WIDTH-1:0] multiply_chunks;
                input [CHUNK_WIDTH-1:0] left_chunk;
                input logic left_is_high;
                input logic left_signed;
                input [CHUNK_WIDTH-1:0] right_chunk;
                input logic right_is_high;
                input logic right_signed;
                logic signed [CHUNK_WIDTH:0] left_operand;
                logic signed [CHUNK_WIDTH:0] right_operand;
                begin
                    left_operand = extend_operand_chunk(
                        left_chunk, left_is_high, left_signed);
                    right_operand = extend_operand_chunk(
                        right_chunk, right_is_high, right_signed);
                    multiply_chunks = left_operand * right_operand;
                end
            endfunction

            function automatic [PRODUCT_WIDTH-1:0] extend_part;
                input logic signed [PART_WIDTH-1:0] part;
                input int unsigned shift_chunks;
                logic signed [PRODUCT_WIDTH-1:0] part_ext;
                begin
                    part_ext = {{(PRODUCT_WIDTH-PART_WIDTH){part[PART_WIDTH-1]}},
                                part};
                    extend_part = part_ext <<< (shift_chunks * CHUNK_WIDTH);
                end
            endfunction

            function automatic [`REG_DATA_WIDTH-1:0] select_result;
                input logic [3:0] op;
                input logic [PRODUCT_WIDTH-1:0] product;
                begin
                    case (op)
                        4'b0001: select_result = product[`REG_DATA_WIDTH-1:0];
                        4'b0011: select_result = sext32(product[31:0]);
                        4'b0010, 4'b0100, 4'b1000: select_result = product[PRODUCT_WIDTH-1:`REG_DATA_WIDTH];
                        default: select_result = `ZeroWord;
                    endcase
                end
            endfunction

            // RV64 需要寄存行归约级，RV32 由四个部分积直接得到最终结果
            // 将 RV64 专用状态放在独立生成分支中，使 RV32 引擎不生成确定不会读取的寄存器
            // RV64 行累加寄存器把十六个部分积分批相加，避免单拍大型加法树
            if (`REG_DATA_WIDTH == 64) begin : gen_row_sum_accumulator
                reg [PRODUCT_WIDTH-1:0] row_sum_q[0:CHUNK_COUNT-1];
                reg [PRODUCT_WIDTH-1:0] row_sum_comb;

                always_ff @(posedge clk) begin
                    if (state_q == ST_ROW) begin
                        for (int unsigned row = 0;
                             row < CHUNK_COUNT;
                             row++) begin
                            logic [PRODUCT_WIDTH-1:0] row_sum;

                            row_sum = {PRODUCT_WIDTH{1'b0}};
                            for (int unsigned col = 0;
                                 col < CHUNK_COUNT;
                                 col++) begin
                                row_sum = row_sum + extend_part(
                                    part_product[(row*CHUNK_COUNT)+col],
                                    row + col);
                            end
                            row_sum_q[row] <= row_sum;
                        end
                    end
                end

                always_comb begin
                    row_sum_comb = {PRODUCT_WIDTH{1'b0}};
                    for (int unsigned row = 0;
                         row < CHUNK_COUNT;
                         row++) begin
                        row_sum_comb = row_sum_comb + row_sum_q[row];
                    end
                end
                assign segmented_product = row_sum_comb;
            end else begin : gen_direct_product_accumulator
                reg [PRODUCT_WIDTH-1:0] direct_product_comb;

                always_comb begin
                    direct_product_comb = {PRODUCT_WIDTH{1'b0}};
                    for (int unsigned row = 0;
                         row < CHUNK_COUNT;
                         row++) begin
                        for (int unsigned col = 0;
                             col < CHUNK_COUNT;
                             col++) begin
                            direct_product_comb = direct_product_comb +
                                extend_part(
                                    part_product[(row*CHUNK_COUNT)+col],
                                    row + col);
                        end
                    end
                end
                assign segmented_product = direct_product_comb;
            end

            wire low_result_op =
                ((`REG_DATA_WIDTH == 32) && ((op_i == 4'b0001) || (op_i == 4'b0011))) ||
                ((`REG_DATA_WIDTH == 64) && (op_i == 4'b0011));
            wire multiplicand_sext16 =
                (multiplicand_i[`REG_DATA_WIDTH-1:16] ==
                 {(`REG_DATA_WIDTH-16){multiplicand_i[15]}});
            wire multiplier_sext16 =
                (multiplier_i[`REG_DATA_WIDTH-1:16] ==
                 {(`REG_DATA_WIDTH-16){multiplier_i[15]}});
            wire multiplicand_zext16 =
                (multiplicand_i[`REG_DATA_WIDTH-1:16] ==
                 {(`REG_DATA_WIDTH-16){1'b0}});
            wire multiplier_zext16 =
                (multiplier_i[`REG_DATA_WIDTH-1:16] ==
                 {(`REG_DATA_WIDTH-16){1'b0}});
            wire fast_low_op =
                low_result_op &&
                (multiplicand_sext16 || multiplicand_zext16) &&
                (multiplier_sext16 || multiplier_zext16);
            wire input_fire = valid_in && ready_o;
            wire signed [16:0] fast_low_multiplicand =
                multiplicand_sext16 ?
                    {multiplicand_i[15], multiplicand_i[15:0]} :
                    {1'b0, multiplicand_i[15:0]};
            wire signed [16:0] fast_low_multiplier =
                multiplier_sext16 ?
                    {multiplier_i[15], multiplier_i[15:0]} :
                    {1'b0, multiplier_i[15:0]};
            wire signed [33:0] fast_product =
                fast_multiplicand_q * fast_multiplier_q;

            // ctrl_ready_i 表示输出寄存器为空，或前一请求将在当前时钟沿推进到输出，因此输入级可以重新填充
            wire fast_stage_ready = !fast_valid_q || ctrl_ready_i;
            assign fast_ready_o = (state_q == ST_IDLE) && fast_stage_ready;
            assign slow_ready_o =
                (state_q == ST_IDLE) && !fast_valid_q && ctrl_ready_i;
            assign ready_o = fast_low_op ? fast_ready_o : slow_ready_o;
            wire fast_input_fire = input_fire && fast_low_op;
            wire slow_input_fire = input_fire && !fast_low_op;

            // 分段状态机的慢路径复用部分积寄存器，避免复制大量并行乘法资源
            // 分段主状态机协调快速结果、慢速部分积和写回背压，维护唯一活动请求
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    state_q <= ST_IDLE;
                    valid_o <= 1'b0;
                    fast_valid_q <= 1'b0;
                end else begin
                    // 弹性快速级：同一沿推进并重新填充
                    if (fast_stage_ready) begin
                        fast_valid_q <= fast_input_fire;
                    end

                    // 输出槽就绪时完成退休或替换
                    if (ctrl_ready_i) begin
                        valid_o <= 1'b0;
                        if ((state_q == ST_IDLE) && fast_valid_q) begin
                            valid_o <= 1'b1;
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
                        valid_o <= 1'b1;
                        state_q <= ST_IDLE;
                    end else begin
                        // X/Z 状态不匹配任何合法编码，下一拍恢复到空闲状态并撤销输出
                        state_q <= ST_IDLE;
                        valid_o <= 1'b0;
                    end
                end
            end

            // 操作数、input_reg_waddr_q 和 input_commit_id_q 在接收拍锁存，后续分段计算不再依赖发射级输入变化
            always_ff @(posedge clk) begin
                // fast_input_fire 已经包含两个宽操作数的 sext 或 zext 检查，数据分类不进入推断的 DSP CE
                // 每个已接收快速请求均由 operand_capture_i 覆盖，而额外捕获在 fast_valid_q 置位前不可见
                if (operand_capture_i && fast_stage_ready) begin
                    fast_multiplicand_q <= fast_low_multiplicand;
                    fast_multiplier_q   <= fast_low_multiplier;
                end

                if (fast_input_fire) begin
                    fast_reg_waddr_q    <= reg_waddr_i;
                    fast_commit_id_q    <= commit_id_i;
                end

                case (state_q)
                    ST_IDLE: begin
                        if (ctrl_ready_i && fast_valid_q) begin
                            result_o <= (`REG_DATA_WIDTH == 64) ?
                                        sext32(fast_product[31:0]) :
                                        fast_product[31:0];
                            reg_waddr_o <= fast_reg_waddr_q;
                            commit_id_o <= fast_commit_id_q;
                        end

                        if (slow_input_fire) begin
                            reg_waddr_q   <= reg_waddr_i;
                            commit_id_q   <= commit_id_i;
                            op_q          <= op_i;
                            slow_mcand_signed_q <= mcand_signed;
                            slow_mplier_signed_q <= mplier_signed;
                            for (int unsigned chunk = 0; chunk < CHUNK_COUNT; chunk++) begin
                                slow_multiplicand_chunk_q[chunk] <=
                                    multiplicand_i[(chunk*CHUNK_WIDTH)+:CHUNK_WIDTH];
                                slow_multiplier_chunk_q[chunk] <=
                                    multiplier_i[(chunk*CHUNK_WIDTH)+:CHUNK_WIDTH];
                            end
                        end
                    end

                    ST_MUL: begin
                        for (int unsigned row = 0; row < CHUNK_COUNT; row++) begin
                            for (int unsigned col = 0; col < CHUNK_COUNT; col++) begin
                                logic signed [PART_WIDTH-1:0] chunk_product;

                                chunk_product = multiply_chunks(
                                    slow_multiplicand_chunk_q[row],
                                    row == (CHUNK_COUNT-1),
                                    slow_mcand_signed_q,
                                    slow_multiplier_chunk_q[col],
                                    col == (CHUNK_COUNT-1),
                                    slow_mplier_signed_q);
                                if ((row == (CHUNK_COUNT-1)) &&
                                    (col == (CHUNK_COUNT-1))) begin
                                    part_product_top_q <=
                                        chunk_product[TOP_PART_WIDTH-1:0];
                                end else begin
                                    part_product_q[(row*CHUNK_COUNT)+col] <=
                                        chunk_product;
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
