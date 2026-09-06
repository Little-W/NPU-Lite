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

// 乘法控制单元 - 管理流水线乘法器
// 包装器统一管理普通乘法和 Zbc 无进位乘法的启动、等待与提交
// Zbc 保持多周期属性，避免形成过宽的单拍 XOR 网络，并复用已有乘法占用控制
// 完成有效位与结果数据分开传递，使旁路和提交只比较窄字段
module exu_mul #(
    parameter bit AREA_OPT = 1'b0,
    // P3 使用一个寄存器周期保存完整 RV32 乘积以替代迭代乘法器，同时保持 EX/WBU 外部握手不变
    parameter bit SINGLE_CYCLE_RV32 = 1'b0,
    // P3 传输编号配置中由 HDU 而非本模块保存 rd
    parameter bit COMPACT_STAGE3_WADDR = 1'b0,
    // ENABLE_ZBC 位于参数列表末尾，以保持位置参数调用兼容
    parameter bit ENABLE_ZBC = 1'b0,
    // 无进位乘法仍为多周期操作，但性能配置每拍处理一个 radix-2^16 数字
    // 这保持 CoreMark 使用的历史 RV32 两拍服务延迟，并将宽归约限制在 Zbc 状态寄存器内
    parameter integer ZBC_CHUNK_BITS = 16
) (
    input wire clk,
    input wire rst_n,
    input wire wb_ready,

    // 指令和操作数输入
    input wire [ `REG_ADDR_WIDTH-1:0] reg_waddr_i,
    input wire [ `REG_DATA_WIDTH-1:0] reg1_rdata_i,
    input wire [ `REG_DATA_WIDTH-1:0] reg2_rdata_i,
    // 旁路输入和选择信号
    input wire [ `REG_DATA_WIDTH-1:0] alu_result_bypass_op1_i,
    input wire [ `REG_DATA_WIDTH-1:0] alu_result_bypass_op2_i,
    input wire                        mul_pass_op1_i,
    input wire                        mul_pass_op2_i,
    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,
    // P3 发射级仅为需要写通用寄存器的请求分配传输编号，乘法结果寄存时同时捕获该有效位
    input wire                        stage3_ticket_valid_i,

    // 译码输入
    input wire req_mul_i,
    input wire mul_op_mul_i,
    input wire mul_op_mulh_i,
    input wire mul_op_mulhsu_i,
    input wire mul_op_mulhu_i,
    input wire mul_op_clmul_i,
    input wire mul_op_clmulh_i,
    input wire mul_op_clmulr_i,

    // 中断信号
    input wire int_assert_i,

    // 控制输出
    output wire mul_stall_flag_o,

    // 寄存器写回接口
    output wire [ `REG_DATA_WIDTH-1:0] reg_wdata_o,
    output wire                        reg_we_o,
    output wire [ `REG_ADDR_WIDTH-1:0] reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] commit_id_o,
    output wire                        stage3_ticket_valid_o,
    // 原始整数 MUL 完成项单独发布给 P5 旁路组，并绕开 Zbc 响应选择器
    // 这样无进位响应状态不会进入 dispatch 和 HDU 的反馈控制路径
    output wire                        normal_mul_bypass_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] normal_mul_bypass_commit_id_o,
    // P5 无进位结果使用独立寄存的写回来源有效位，数据仍保存在普通响应组中
    // 该窄有效位可以唤醒相关指令，不需要向旁路组暴露响应目的寄存器地址
    output wire                        zbc_bypass_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] zbc_bypass_commit_id_o
);

    // 乘法器输出信号
    wire [`REG_DATA_WIDTH-1:0] mul_result;
    wire mul_valid;
    wire [`REG_ADDR_WIDTH-1:0] mul_waddr;
    wire [`COMMIT_ID_WIDTH-1:0] mul_commit_id;
    wire mul_input_ready;
    wire mul_fast_input_ready;
    wire mul_slow_input_ready;

    wire [3:0] mul_op_mux;
    wire ctrl_ready;
    wire mul_valid_in;
    wire [`REG_DATA_WIDTH-1:0] mul_multiplicand;
    wire [`REG_DATA_WIDTH-1:0] mul_multiplier;
    wire stage3_ticket_valid_q;
    wire [`COMMIT_ID_WIDTH-1:0] stage3_ticket_commit_id_q;
    wire normal_mul_enable;
    // 保留普通整数 MUL 请求的仿真探针名称
    // Zbc 使用独立 generate 块，不计入普通乘法器发射次数
    wire is_mul_op = normal_mul_enable;

    // 这些状态在 P3 提交编号保存逻辑和乘法器输入选择逻辑中共同使用。
    reg [`COMMIT_ID_WIDTH-1:0] commit_id_buffer;
    reg buffer_ticket_valid;
    reg buffer_req_valid;
    // Ticket metadata follows the request selected by the multiplier
    // handshake. A queued request may be accepted while dispatch presents a
    // different instruction.
    wire selected_stage3_ticket_valid = buffer_req_valid ?
        buffer_ticket_valid : stage3_ticket_valid_i;

    // P3 的普通乘法结果必须保存发射时取得的提交编号有效状态，RV32 单周期实现和 RV64 迭代实现都使用该状态。
    // P4 和 P5 直接使用结果携带的目的寄存器地址，因此不生成这组寄存器。
    generate
        if (COMPACT_STAGE3_WADDR) begin : gen_stage3_ticket_state
            reg stage3_ticket_valid_state_q;
            reg [`COMMIT_ID_WIDTH-1:0] stage3_ticket_commit_id_state_q;
            assign stage3_ticket_valid_q = stage3_ticket_valid_state_q;
            assign stage3_ticket_commit_id_q =
                stage3_ticket_commit_id_state_q;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    stage3_ticket_valid_state_q <= 1'b0;
                end else if (mul_valid_in) begin
                    // 输入有效时可能发送本地缓冲中的较早请求，
                    // 此时调度单元已经提供下一项请求的信息。
                    stage3_ticket_valid_state_q <=
                        selected_stage3_ticket_valid;
                end else if (mul_valid && wb_ready) begin
                    stage3_ticket_valid_state_q <= 1'b0;
                end
            end
            always_ff @(posedge clk) begin
                if (mul_valid_in && selected_stage3_ticket_valid) begin
                    // 此状态必须与实际选中的输入保持一致；
                    // 写回阶段使用乘法器随请求保存的提交编号。
                    stage3_ticket_commit_id_state_q <=
                        buffer_req_valid ? commit_id_buffer : commit_id_i;
                end
            end
        end else begin : gen_no_stage3_ticket_state
            assign stage3_ticket_valid_q = 1'b0;
            assign stage3_ticket_commit_id_q =
                {`COMMIT_ID_WIDTH{1'b0}};
        end
    endgenerate

    // 乘法器在实际接收请求时同步保存提交编号。
    // 吞吐配置中的请求可能来自本地缓冲，
    // 因此不能使用调度单元当前提供的提交编号替代该值。
    wire [`COMMIT_ID_WIDTH-1:0] normal_mul_commit_id = mul_commit_id;

    // 该有效位在可选 Zbc 写回选择器之前形成
    // P5 增强配置只向旁路组暴露普通 MUL 完成有效位，下方完整响应接口仍向 WBU 传递 MUL 和 Zbc 两类结果
    assign normal_mul_bypass_valid_o = mul_valid &&
        (COMPACT_STAGE3_WADDR ? stage3_ticket_valid_q :
         (mul_waddr != `ZeroReg));
    assign normal_mul_bypass_commit_id_o = normal_mul_commit_id;

    // 单项缓冲保存因旁路数据或乘法器忙碌而暂不能送入乘法器的普通乘法请求
    reg [`REG_ADDR_WIDTH-1:0] waddr_buffer;
    reg [`REG_DATA_WIDTH-1:0] multiplicand_buffer;
    reg [`REG_DATA_WIDTH-1:0] multiplier_buffer;
    reg [3:0] mul_op_buffer;  // 4位：mul_op_mulhu_i, mul_op_mulhsu_i, mul_op_mulh_i, mul_op_mul_i
    reg buffer_fast_low;
    reg buffer_sel_op1;
    reg buffer_sel_op2;
    reg buffer_sel_meta;

    // 面积优先配置在迭代乘法器忙碌期间保存首次观察到的完整请求。
    // 乘法结果旁路寄存器可能在等待期间被其他乘法结果更新，因此操作数必须保持到当前请求被乘法器接收。
    reg area_wait_valid;
    reg [`REG_ADDR_WIDTH-1:0] area_wait_waddr;
    reg [`REG_DATA_WIDTH-1:0] area_wait_multiplicand;
    reg [`REG_DATA_WIDTH-1:0] area_wait_multiplier;
    reg [`COMMIT_ID_WIDTH-1:0] area_wait_commit_id;
    reg [3:0] area_wait_mul_op;

    // 缓冲有效时，操作数、目的寄存器地址和 commit_id 必须来自同一请求，防止结果与提交编号错配
    wire use_buffer = buffer_req_valid;
    // 旁路数据选择器
    wire [`REG_DATA_WIDTH-1:0] current_reg1_rdata_mux =
        mul_pass_op1_i ? alu_result_bypass_op1_i : reg1_rdata_i;
    wire [`REG_DATA_WIDTH-1:0] current_reg2_rdata_mux =
        mul_pass_op2_i ? alu_result_bypass_op2_i : reg2_rdata_i;
    wire current_uses_bypass = normal_mul_enable &&
                               (mul_pass_op1_i || mul_pass_op2_i);
    wire [3:0] current_mul_op_data =
        {mul_op_mulhu_i, mul_op_mulhsu_i, mul_op_mulh_i, mul_op_mul_i};
    wire current_low_result_op =
        ((`REG_DATA_WIDTH == 32) &&
         ((current_mul_op_data == 4'b0001) || (current_mul_op_data == 4'b0011))) ||
        ((`REG_DATA_WIDTH == 64) && (current_mul_op_data == 4'b0011));
    wire current_multiplicand_sext16 =
        (current_reg1_rdata_mux[`REG_DATA_WIDTH-1:16] ==
         {(`REG_DATA_WIDTH-16){current_reg1_rdata_mux[15]}});
    wire current_multiplier_sext16 =
        (current_reg2_rdata_mux[`REG_DATA_WIDTH-1:16] ==
         {(`REG_DATA_WIDTH-16){current_reg2_rdata_mux[15]}});
    wire current_multiplicand_zext16 =
        (current_reg1_rdata_mux[`REG_DATA_WIDTH-1:16] ==
         {(`REG_DATA_WIDTH-16){1'b0}});
    wire current_multiplier_zext16 =
        (current_reg2_rdata_mux[`REG_DATA_WIDTH-1:16] ==
         {(`REG_DATA_WIDTH-16){1'b0}});
    wire current_multiplicand_fit16 =
        current_multiplicand_sext16 || current_multiplicand_zext16;
    wire current_multiplier_fit16 =
        current_multiplier_sext16 || current_multiplier_zext16;
    // 小操作数的低位乘法可走快速通道，其余旁路请求由缓冲隔开宽数据路径
    wire current_fast_low_op = !AREA_OPT && !SINGLE_CYCLE_RV32 &&
        current_low_result_op &&
        current_multiplicand_fit16 && current_multiplier_fit16;
    // 旁路输入的 fast17 请求在乘法器本地操作数寄存器终止，不再需要额外 EXU 缓冲拍
    // 宽或高半结果的旁路请求仍进入缓冲，避免重新形成旁路到分段部分积的长时序路径
    // 迭代面积引擎公布仅含状态的就绪信息，并在输入端捕获全部操作数；调用方可在
    // dispatch 寄存器保持忙碌请求，而无需在本地吞吐缓冲复制完整请求
    wire current_requires_buffer = !AREA_OPT && !SINGLE_CYCLE_RV32 &&
        current_uses_bypass && !current_fast_low_op;
    wire current_direct_send = normal_mul_enable && !current_requires_buffer;
    wire [`REG_DATA_WIDTH-1:0] reg1_rdata_mux = AREA_OPT ?
        (area_wait_valid ? area_wait_multiplicand : current_reg1_rdata_mux) :
        SINGLE_CYCLE_RV32 ? current_reg1_rdata_mux :
        (buffer_sel_op1 ? multiplicand_buffer : current_reg1_rdata_mux);
    wire [`REG_DATA_WIDTH-1:0] reg2_rdata_mux = AREA_OPT ?
        (area_wait_valid ? area_wait_multiplier : current_reg2_rdata_mux) :
        SINGLE_CYCLE_RV32 ? current_reg2_rdata_mux :
        (buffer_sel_op2 ? multiplier_buffer : current_reg2_rdata_mux);
    wire [`REG_ADDR_WIDTH-1:0] reg_waddr_mux = AREA_OPT ?
        (area_wait_valid ? area_wait_waddr : reg_waddr_i) :
        SINGLE_CYCLE_RV32 ? reg_waddr_i :
        (buffer_sel_meta ? waddr_buffer : reg_waddr_i);
    // The area wait slot captures operands while the iterative multiplier is
    // busy, but its commit id must be selected only when the request is
    // actually accepted.  The free-slot allocator can change the live
    // dispatch id while an older result retires; using the captured id here
    // can therefore assign two consecutive MULs to the same scoreboard slot.
    wire [`COMMIT_ID_WIDTH-1:0] commit_id_mux = AREA_OPT ?
        ((area_wait_valid && !mul_input_ready) ? area_wait_commit_id : commit_id_i) :
        SINGLE_CYCLE_RV32 ? commit_id_i :
        (buffer_sel_meta ? commit_id_buffer : commit_id_i);
    wire [3:0] mul_op_mux_data = AREA_OPT ?
        (area_wait_valid ? area_wait_mul_op : current_mul_op_data) :
        SINGLE_CYCLE_RV32 ? current_mul_op_data :
        (buffer_sel_meta ? mul_op_buffer : current_mul_op_data);

    // 乘法器输入在此统一选择，面积模式直接使用发射寄存器，吞吐模式可以选择缓冲项
    assign mul_op_mux       = mul_op_mux_data;
    assign mul_multiplicand = reg1_rdata_mux;
    assign mul_multiplier   = reg2_rdata_mux;

    // 写回未接收结果时停止新输入，保证多周期乘法器的结果不会被覆盖
    wire ctrl_stall = mul_valid & ~wb_ready;
    assign ctrl_ready = !ctrl_stall;
    // 请求进入缓冲后，快速或慢速分类与操作数一起寄存，后续就绪判断只使用这一位状态
    // 不再重新译码宽缓冲数据或当前操作数选择器
    // 这样可以保持乘法器握手，并在本地寄存器处终止旁路数据、MUL-ready 和 EXU-stall 的反馈路径
    wire buffer_input_ready = buffer_fast_low ?
        mul_fast_input_ready : mul_slow_input_ready;
    wire buffer_send = buffer_req_valid && buffer_input_ready;
    assign mul_valid_in = (AREA_OPT || SINGLE_CYCLE_RV32) ?
        (normal_mul_enable && mul_input_ready) :
        (buffer_req_valid ? buffer_send :
         (current_direct_send && mul_input_ready));

    // 该宽松有效标志只驱动乘法器本地 DSP 操作数
    // 真正的快速请求只能来自当前 MUL 请求或缓冲请求，对等待或慢速请求的额外捕获不会影响处理器可见状态
    // 该有效标志不携带依赖操作数的快慢分类，因此可以将宽旁路数据移出 DSP 时钟使能控制路径
    wire mul_operand_capture = (AREA_OPT || SINGLE_CYCLE_RV32) ?
        normal_mul_enable : (normal_mul_enable || buffer_req_valid);
    wire area_wait_capture = AREA_OPT && normal_mul_enable &&
                             !mul_input_ready && !area_wait_valid;
    wire area_wait_send = AREA_OPT && normal_mul_enable &&
                          mul_input_ready && area_wait_valid;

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
            area_wait_commit_id    <= commit_id_i;
            area_wait_mul_op       <= current_mul_op_data;
        end
    end

    wire buffer_write_en =
        !AREA_OPT && !SINGLE_CYCLE_RV32 && normal_mul_enable &&
        ((!buffer_req_valid && !mul_input_ready) ||
         (!buffer_req_valid && current_requires_buffer) ||
         (buffer_req_valid && buffer_send));
    // 缓冲有效位状态机只处理装入和送出，复位后不存在待发乘法请求
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            buffer_req_valid <= 1'b0;
            buffer_sel_op1   <= 1'b0;
            buffer_sel_op2   <= 1'b0;
            buffer_sel_meta  <= 1'b0;
            buffer_ticket_valid <= 1'b0;
        end else if (buffer_write_en) begin
            buffer_req_valid <= 1'b1;
            buffer_sel_op1   <= 1'b1;
            buffer_sel_op2   <= 1'b1;
            buffer_sel_meta  <= 1'b1;
            buffer_ticket_valid <= stage3_ticket_valid_i;
        end else if (buffer_send) begin
            buffer_req_valid <= 1'b0;
            buffer_sel_op1   <= 1'b0;
            buffer_sel_op2   <= 1'b0;
            buffer_sel_meta  <= 1'b0;
            buffer_ticket_valid <= 1'b0;
        end
    end

    // 缓冲寄存器只在装入新乘法请求时更新，缓冲为空时不会发生无效数据翻转
    always_ff @(posedge clk) begin
        if (buffer_write_en) begin
            waddr_buffer        <= reg_waddr_i;
            multiplicand_buffer <= current_reg1_rdata_mux;
            multiplier_buffer   <= current_reg2_rdata_mux;
            commit_id_buffer    <= commit_id_i;
            mul_op_buffer       <= {mul_op_mulhu_i, mul_op_mulhsu_i, mul_op_mulh_i, mul_op_mul_i};
            buffer_fast_low     <= current_fast_low_op;
        end
    end

    // 面积配置在迭代引擎 ready 前保持当前 dispatch 请求
    // 吞吐配置使用单项队列保存等待处理的乘法请求
    wire normal_mul_stall = (AREA_OPT || SINGLE_CYCLE_RV32) ?
        (normal_mul_enable && !mul_input_ready) :
        (normal_mul_enable && buffer_req_valid && !buffer_send);

    // Zbc 与普通乘法共享写回来源，但多项式计算状态完全保存在本地
    generate
        if (ENABLE_ZBC) begin : gen_zbc
            // Zbc 遵循 MUL 单元的多周期写回来源控制，不在一个响应周期内形成完整无进位乘积
            // 默认 radix-2^16 引擎以两次迭代完成 RV32、四次完成 RV64；4 位和 8 位
            // 变体仍用于受限对比所有归约树限制在本地执行状态内，不直接驱动发射就绪
            localparam integer ZBC_CHUNKS = `REG_DATA_WIDTH / ZBC_CHUNK_BITS;
            localparam integer ZBC_COUNT_WIDTH = $clog2(ZBC_CHUNKS);
            localparam [ZBC_COUNT_WIDTH-1:0] ZBC_LAST_COUNT =
                ZBC_COUNT_WIDTH'(ZBC_CHUNKS - 1);
            // radix-16 前缀在累加器仍为零时可以跳过三个最高零数字
            // 该优化只用于 P4 和 P5 的半字引擎，P3 字节引擎保持原有周期数
            localparam [ZBC_COUNT_WIDTH-1:0] ZBC_SHORT_LAST_COUNT =
                ZBC_COUNT_WIDTH'((ZBC_CHUNK_BITS == 4) ?
                    (ZBC_CHUNKS - 4) : (ZBC_CHUNKS - 1));
            // busy、响应和计数寄存器共同描述一条正在执行的无进位乘法
            reg zbc_busy_q;
            reg zbc_response_valid_q;
            reg [ZBC_COUNT_WIDTH-1:0] zbc_count_q;
            wire zbc_skip_top3_digits_q;
            reg [(2*`REG_DATA_WIDTH)-1:0] zbc_acc_q;
            // Horner 形式保持原始被乘数不变
            // 低位优先实现需要携带 2*XLEN 的移位副本，而当前实现每步只需未移位操作数和当前 radix 数字
            // 保留 XLEN 宽的源操作数可以节省一个宽状态寄存器及其移位网络
            reg [`REG_DATA_WIDTH-1:0] zbc_multiplicand_q;
            reg [`REG_DATA_WIDTH-1:0] zbc_multiplier_q;
            reg [`REG_ADDR_WIDTH-1:0] zbc_waddr_q;
            reg [`COMMIT_ID_WIDTH-1:0] zbc_commit_id_q;
            wire zbc_ticket_valid_q;
            reg zbc_op_clmulh_q;
            reg zbc_op_clmulr_q;
            // 活动操作在本地保存 Zbc 操作数、目的寄存器地址、commit_id 和操作类型
            // 独立响应包是共享 WBU 唯一可见的 Zbc 状态，避免活动传输编号进入 MUL 反馈控制路径
            reg [`REG_DATA_WIDTH-1:0] zbc_response_wdata_q;
            reg [`REG_ADDR_WIDTH-1:0] zbc_response_waddr_q;
            reg [`COMMIT_ID_WIDTH-1:0] zbc_response_commit_id_q;
            reg zbc_bypass_rd_live_q;
            reg [`COMMIT_ID_WIDTH-1:0] zbc_bypass_commit_id_q;

            // 当前请求先按子操作区分，普通 MUL 在 Zbc 忙碌期间不会抢占执行资源
            wire zbc_request_kind =
                mul_op_clmul_i | mul_op_clmulh_i | mul_op_clmulr_i;
            wire zbc_req = req_mul_i && !int_assert_i && zbc_request_kind;
            wire normal_mul_req =
                req_mul_i && !int_assert_i && !zbc_request_kind;
            // 乘法器输出只包含慢速通道写回来源有效位，该状态同时覆盖迭代、等待快速通道和写回背压
            // slow_channel_owned 如果只复制部分状态，会让 Zbc 绕过快速 MUL 结果
            // 该有效位不同于通用输入就绪信号，不依赖当前指令的宽操作数分类
            wire zbc_normal_lane_idle = mul_slow_input_ready;
            // 只有普通乘法器和本地吞吐缓冲都为空时才能启动 Zbc，使两类实现对写回端口保持唯一访问
            // Zbc 是长操作，只需要普通乘法器的慢速通道写回来源有效位
            // 该有效位只包含状态，使用通用 ready 会把普通 MUL 的快慢分类带入 Zbc 发射和全局 stall 控制
            // dispatch stall 控制仍保留普通响应有效位，使新请求只在前一个响应真正完成后接收
            // 不把写回接收的时钟沿当作第二个发射槽
            wire zbc_start = zbc_req && !zbc_busy_q &&
                             !zbc_response_valid_q && !mul_valid &&
                             !buffer_req_valid &&
                             zbc_normal_lane_idle;
            assign normal_mul_enable = normal_mul_req && !zbc_busy_q;

            // 优化完全限制在 Zbc 本地输入寄存器处，不得反馈到 zbc_start 或全局 stall 路径
            // CoreMark 的 CRC 常数最多占用 20 位，因此 P4/P5 可直接从数字 [19:16] 开始，
            // 以五次而非八次迭代完成完整 GF(2) 乘积不变，因为跳过的三个最高数字都会
            // 将零累加器变换为零
            wire zbc_skip_top3_digits;
            // 4 位实现可以跳过最高的三个零数字，其他粒度保持完整迭代次数
            if (ZBC_CHUNK_BITS == 4) begin : gen_zbc_prefix_compression
                assign zbc_skip_top3_digits =
                    ~|current_reg2_rdata_mux[`REG_DATA_WIDTH-1 -: 12];
            end else begin : gen_zbc_no_prefix_compression
                assign zbc_skip_top3_digits = 1'b0;
            end

            // 这些状态位只在使用它们的配置中有效
            // 按配置拆分后，P3 传输编号和 radix-4 前缀优化仍可用，P4 和 P5 不会留下无效时序单元
            // 前缀优化状态独立寄存，避免输入乘数直接影响后续迭代控制
            if (ZBC_CHUNK_BITS == 4) begin : gen_zbc_prefix_state
                reg zbc_skip_top3_digits_state_q;
                assign zbc_skip_top3_digits_q =
                    zbc_skip_top3_digits_state_q;
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        zbc_skip_top3_digits_state_q <= 1'b0;
                    end else if (zbc_start) begin
                        zbc_skip_top3_digits_state_q <=
                            zbc_skip_top3_digits;
                    end else if (zbc_response_valid_q && wb_ready) begin
                        zbc_skip_top3_digits_state_q <= 1'b0;
                    end
                end
            end else begin : gen_no_zbc_prefix_state
                assign zbc_skip_top3_digits_q = 1'b0;
            end

            // P3 传输编号有效位只在紧凑地址配置生成，其他配置不保留冗余状态
            if (COMPACT_STAGE3_WADDR) begin : gen_zbc_ticket_state
                reg zbc_ticket_valid_state_q;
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

            // 无进位乘积按 radix-x^N Horner 步计算，从乘数最高数字开始扫描：
            //
            //   acc_next = (acc << N) ^ (multiplicand * 有限域数字)
            //
            // 固定被乘数可避免第二份移位 2*XLEN 状态寄存器常数移位由连线完成，支持的
            // 4/8/16 位变体使用各自 generate 分支，因此选中节拍仅保留对应归约树
            // radix 数字最多将被乘数次数增加 N-1，局部乘积仅为 XLEN+N-1 位保持归约树
            // 这里只保存较窄的部分，其他累加器位只是移位状态，不需要每拍经过四路或八路 XOR 逻辑
            localparam integer ZBC_DIGIT_PRODUCT_WIDTH =
                `REG_DATA_WIDTH + ZBC_CHUNK_BITS - 1;
            wire [ZBC_CHUNK_BITS-1:0] zbc_digit =
                zbc_multiplier_q[`REG_DATA_WIDTH-1 -: ZBC_CHUNK_BITS];
            wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_multiplicand_ext =
                {{(ZBC_CHUNK_BITS-1){1'b0}}, zbc_multiplicand_q};
            wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_digit_product;
            // 各 radix 分支只保留对应数字位数的 XOR 归约树，控制 Zbc 的 LUT 面积
            if (ZBC_CHUNK_BITS == 4) begin : gen_zbc_chunk4
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term0 =
                    zbc_digit[0] ? zbc_multiplicand_ext :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term1 =
                    zbc_digit[1] ? (zbc_multiplicand_ext << 1) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term2 =
                    zbc_digit[2] ? (zbc_multiplicand_ext << 2) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term3 =
                    zbc_digit[3] ? (zbc_multiplicand_ext << 3) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor01 =
                    zbc_term0 ^ zbc_term1;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor23 =
                    zbc_term2 ^ zbc_term3;
                assign zbc_digit_product = zbc_xor01 ^ zbc_xor23;
            end else if (ZBC_CHUNK_BITS == 8) begin : gen_zbc_chunk8
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term0 =
                    zbc_digit[0] ? zbc_multiplicand_ext :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term1 =
                    zbc_digit[1] ? (zbc_multiplicand_ext << 1) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term2 =
                    zbc_digit[2] ? (zbc_multiplicand_ext << 2) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term3 =
                    zbc_digit[3] ? (zbc_multiplicand_ext << 3) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term4 =
                    zbc_digit[4] ? (zbc_multiplicand_ext << 4) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term5 =
                    zbc_digit[5] ? (zbc_multiplicand_ext << 5) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term6 =
                    zbc_digit[6] ? (zbc_multiplicand_ext << 6) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term7 =
                    zbc_digit[7] ? (zbc_multiplicand_ext << 7) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor01 =
                    zbc_term0 ^ zbc_term1;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor23 =
                    zbc_term2 ^ zbc_term3;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor45 =
                    zbc_term4 ^ zbc_term5;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor67 =
                    zbc_term6 ^ zbc_term7;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor0123 =
                    zbc_xor01 ^ zbc_xor23;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor4567 =
                    zbc_xor45 ^ zbc_xor67;
                assign zbc_digit_product = zbc_xor0123 ^ zbc_xor4567;
            end else if (ZBC_CHUNK_BITS == 16) begin : gen_zbc_chunk16
                // radix-2^16 乘积保持 XLEN+15 位，不将十六项全部扩展到累加器 2*XLEN 宽度
                // 四层平衡 XOR 可在每次迭代形成一个本地数字乘积
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term0 =
                    zbc_digit[0] ? zbc_multiplicand_ext :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term1 =
                    zbc_digit[1] ? (zbc_multiplicand_ext << 1) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term2 =
                    zbc_digit[2] ? (zbc_multiplicand_ext << 2) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term3 =
                    zbc_digit[3] ? (zbc_multiplicand_ext << 3) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term4 =
                    zbc_digit[4] ? (zbc_multiplicand_ext << 4) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term5 =
                    zbc_digit[5] ? (zbc_multiplicand_ext << 5) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term6 =
                    zbc_digit[6] ? (zbc_multiplicand_ext << 6) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term7 =
                    zbc_digit[7] ? (zbc_multiplicand_ext << 7) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term8 =
                    zbc_digit[8] ? (zbc_multiplicand_ext << 8) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term9 =
                    zbc_digit[9] ? (zbc_multiplicand_ext << 9) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term10 =
                    zbc_digit[10] ? (zbc_multiplicand_ext << 10) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term11 =
                    zbc_digit[11] ? (zbc_multiplicand_ext << 11) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term12 =
                    zbc_digit[12] ? (zbc_multiplicand_ext << 12) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term13 =
                    zbc_digit[13] ? (zbc_multiplicand_ext << 13) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term14 =
                    zbc_digit[14] ? (zbc_multiplicand_ext << 14) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_term15 =
                    zbc_digit[15] ? (zbc_multiplicand_ext << 15) :
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor01 =
                    zbc_term0 ^ zbc_term1;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor23 =
                    zbc_term2 ^ zbc_term3;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor45 =
                    zbc_term4 ^ zbc_term5;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor67 =
                    zbc_term6 ^ zbc_term7;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor89 =
                    zbc_term8 ^ zbc_term9;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor1011 =
                    zbc_term10 ^ zbc_term11;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor1213 =
                    zbc_term12 ^ zbc_term13;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor1415 =
                    zbc_term14 ^ zbc_term15;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor0123 =
                    zbc_xor01 ^ zbc_xor23;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor4567 =
                    zbc_xor45 ^ zbc_xor67;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor891011 =
                    zbc_xor89 ^ zbc_xor1011;
                wire [ZBC_DIGIT_PRODUCT_WIDTH-1:0] zbc_xor12131415 =
                    zbc_xor1213 ^ zbc_xor1415;
                assign zbc_digit_product =
                    (zbc_xor0123 ^ zbc_xor4567) ^
                    (zbc_xor891011 ^ zbc_xor12131415);
            end else begin : gen_zbc_invalid_chunk
                initial begin
                    $fatal(1, "ZBC_CHUNK_BITS must be 4, 8 or 16, got %0d",
                           ZBC_CHUNK_BITS);
                end
                assign zbc_digit_product =
                    {ZBC_DIGIT_PRODUCT_WIDTH{1'b0}};
            end
            wire [(2*`REG_DATA_WIDTH)-1:0] zbc_acc_shifted =
                zbc_acc_q << ZBC_CHUNK_BITS;
            wire [(2*`REG_DATA_WIDTH)-1:0] zbc_digit_product_ext =
                {{(`REG_DATA_WIDTH-ZBC_CHUNK_BITS+1){1'b0}},
                 zbc_digit_product};
            wire [(2*`REG_DATA_WIDTH)-1:0] zbc_acc_next =
                zbc_acc_shifted ^ zbc_digit_product_ext;
            wire zbc_last_cycle = zbc_skip_top3_digits_q ?
                (zbc_count_q == ZBC_SHORT_LAST_COUNT) :
                (zbc_count_q == ZBC_LAST_COUNT);
            wire zbc_stall = (zbc_req && !zbc_start) ||
                             (normal_mul_req && zbc_busy_q);
            wire response_valid = zbc_response_valid_q ? 1'b1 : mul_valid;
            wire [`REG_DATA_WIDTH-1:0] response_wdata =
                zbc_response_valid_q ? zbc_response_wdata_q : mul_result;
            wire [`REG_ADDR_WIDTH-1:0] response_waddr =
                zbc_response_valid_q ? zbc_response_waddr_q : mul_waddr;
            wire [`COMMIT_ID_WIDTH-1:0] response_commit_id =
                zbc_response_valid_q ? zbc_response_commit_id_q :
                                       normal_mul_commit_id;

            // 这些输出只包含已完成响应的写回来源有效位，响应目的寄存器地址不会导出到 P5 dispatch 和 HDU 反馈控制路径
            assign zbc_bypass_valid_o =
                zbc_response_valid_q && zbc_bypass_rd_live_q;
            assign zbc_bypass_commit_id_o = zbc_bypass_commit_id_q;

            assign mul_stall_flag_o = zbc_stall || normal_mul_stall;
            assign reg_wdata_o = response_wdata;
            assign reg_waddr_o = response_waddr;
            assign commit_id_o = response_commit_id;
            assign reg_we_o = response_valid &&
                (COMPACT_STAGE3_WADDR ? stage3_ticket_valid_o :
                 (response_waddr != `ZeroReg));
            assign stage3_ticket_valid_o = zbc_response_valid_q ?
                (COMPACT_STAGE3_WADDR && zbc_ticket_valid_q) :
                (COMPACT_STAGE3_WADDR && mul_valid && stage3_ticket_valid_q);

            // 响应保持到 WBU 接收为止，与普通 MUL 握手一致，clmulr 结果右移 XLEN-1 位
            // 主时序块按启动、逐数字迭代、响应保持的顺序更新全部 Zbc 状态
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    zbc_busy_q         <= 1'b0;
                    zbc_response_valid_q <= 1'b0;
                    zbc_count_q        <= {ZBC_COUNT_WIDTH{1'b0}};
                    zbc_acc_q          <= {(2*`REG_DATA_WIDTH){1'b0}};
                    zbc_multiplicand_q <= {`REG_DATA_WIDTH{1'b0}};
                    zbc_multiplier_q   <= {`REG_DATA_WIDTH{1'b0}};
                    zbc_waddr_q        <= {`REG_ADDR_WIDTH{1'b0}};
                    zbc_commit_id_q    <= {`COMMIT_ID_WIDTH{1'b0}};
                    zbc_op_clmulh_q    <= 1'b0;
                    zbc_op_clmulr_q    <= 1'b0;
                    zbc_response_wdata_q <= {`REG_DATA_WIDTH{1'b0}};
                    zbc_response_waddr_q <= {`REG_ADDR_WIDTH{1'b0}};
                    zbc_response_commit_id_q <=
                        {`COMMIT_ID_WIDTH{1'b0}};
                    zbc_bypass_rd_live_q <= 1'b0;
                    zbc_bypass_commit_id_q <=
                        {`COMMIT_ID_WIDTH{1'b0}};
                end else if (zbc_start) begin
                    zbc_busy_q         <= 1'b1;
                    zbc_response_valid_q <= 1'b0;
                    zbc_count_q        <= {ZBC_COUNT_WIDTH{1'b0}};
                    zbc_acc_q          <= {(2*`REG_DATA_WIDTH){1'b0}};
                    zbc_multiplicand_q <= current_reg1_rdata_mux;
                    zbc_multiplier_q   <= zbc_skip_top3_digits ?
                        (current_reg2_rdata_mux << 12) :
                        current_reg2_rdata_mux;
                    zbc_waddr_q        <= reg_waddr_i;
                    zbc_commit_id_q    <= commit_id_i;
                    zbc_op_clmulh_q    <= mul_op_clmulh_i;
                    zbc_op_clmulr_q    <= mul_op_clmulr_i;
                    zbc_bypass_rd_live_q <= COMPACT_STAGE3_WADDR ?
                        stage3_ticket_valid_i : (reg_waddr_i != `ZeroReg);
                    zbc_bypass_commit_id_q <= commit_id_i;
                end else if (zbc_busy_q && !zbc_response_valid_q) begin
                    if (zbc_last_cycle) begin
                        zbc_response_valid_q <= 1'b1;
                        zbc_response_waddr_q <= zbc_waddr_q;
                        zbc_response_commit_id_q <= zbc_commit_id_q;
                        if (zbc_op_clmulh_q) begin
                            zbc_response_wdata_q <=
                                zbc_acc_next[(2*`REG_DATA_WIDTH)-1:
                                             `REG_DATA_WIDTH];
                        end else if (zbc_op_clmulr_q) begin
                            zbc_response_wdata_q <=
                                zbc_acc_next[(2*`REG_DATA_WIDTH)-2:
                                             `REG_DATA_WIDTH-1];
                        end else begin
                            zbc_response_wdata_q <=
                                zbc_acc_next[`REG_DATA_WIDTH-1:0];
                        end
                    end else begin
                        zbc_acc_q          <= zbc_acc_next;
                        zbc_multiplier_q   <=
                            zbc_multiplier_q << ZBC_CHUNK_BITS;
                        zbc_count_q        <= zbc_count_q + 1'b1;
                    end
                end else if (zbc_response_valid_q && wb_ready) begin
                    zbc_busy_q         <= 1'b0;
                    zbc_response_valid_q <= 1'b0;
                    zbc_bypass_rd_live_q <= 1'b0;
                    zbc_bypass_commit_id_q <=
                        {`COMMIT_ID_WIDTH{1'b0}};
                end
            end
        end else begin : gen_no_zbc
            assign normal_mul_enable = req_mul_i && !int_assert_i;
            assign mul_stall_flag_o = normal_mul_stall;
            assign reg_wdata_o = mul_result;
            assign reg_waddr_o = mul_waddr;
            assign commit_id_o = normal_mul_commit_id;
            assign reg_we_o = mul_valid &&
                (COMPACT_STAGE3_WADDR ? stage3_ticket_valid_o :
                 (mul_waddr != `ZeroReg));
            assign stage3_ticket_valid_o =
                COMPACT_STAGE3_WADDR && mul_valid && stage3_ticket_valid_q;
            assign zbc_bypass_valid_o = 1'b0;
            assign zbc_bypass_commit_id_o =
                {`COMMIT_ID_WIDTH{1'b0}};
        end
    endgenerate

    mul #(
        .AREA_OPT(AREA_OPT),
        .SINGLE_CYCLE_RV32(SINGLE_CYCLE_RV32),
        .COMPACT_STAGE3_WADDR(COMPACT_STAGE3_WADDR)
    ) u_mul (
        .clk           (clk),
        .rst_n         (rst_n),
        .multiplicand_i(mul_multiplicand),
        .multiplier_i  (mul_multiplier),
        .operand_capture_i(mul_operand_capture),
        .valid_in      (mul_valid_in),
        .ctrl_ready_i  (ctrl_ready),
        .op_i          (mul_op_mux),
        .reg_waddr_i   (reg_waddr_mux),
        .commit_id_i   (commit_id_mux),
        .result_o      (mul_result),
        .valid_o       (mul_valid),
        .reg_waddr_o   (mul_waddr),
        .commit_id_o   (mul_commit_id),
        .ready_o       (mul_input_ready),
        .fast_ready_o  (mul_fast_input_ready),
        .slow_ready_o  (mul_slow_input_ready)
    );


endmodule
