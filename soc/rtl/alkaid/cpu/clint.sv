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

// 核心本地中断控制模块
module clint #(
    parameter int PIPELINE_STAGES = 5
) (

    input wire clk,
    input wire rst_n,

    // 来自 IDU 的系统指令控制信息
    input wire [`INST_ADDR_WIDTH-1:0] inst_addr_i,
    input wire [ `REG_DATA_WIDTH-1:0] inst_data_i,  // 非法指令内容
    input wire                        inst_valid_i, // 指令有效标志
    input wire                        inst_len_2_i, // 当前指令占用两个字节时置位

    // 来自 EXU 的异常和跳转处理信息
    input wire                        jump_flag_i,
    input wire [`INST_ADDR_WIDTH-1:0] jump_addr_i,
    input wire                        atom_opt_busy_i, // 原子操作忙标志

    // 系统操作输入端口接收 ECALL、EBREAK 和 MRET 等需要由 CLINT 处理的控制请求
    input wire sys_op_ecall_i,
    input wire sys_op_ebreak_i,
    input wire sys_op_mret_i,
    input wire illegal_inst_i,     // 非法指令
    input wire misaligned_load_i,  // 未对齐加载异常输入端口
    input wire misaligned_store_i, // 未对齐存储异常输入端口

    // 非对齐取指异常相关端口
    input wire misaligned_fetch_i,  // 非对齐取指异常输入端口

    // === 外部中断输入 ===
    input wire ext_int_req_i,

    // 来自控制单元的刷新和 stall 控制
    input wire [`CU_BUS_WIDTH-1:0] stall_flag_i,

    // 来自 CSR 模块的机器状态寄存器数据
    input wire [`REG_DATA_WIDTH-1:0] data_i,
    input wire [`REG_DATA_WIDTH-1:0] csr_mtvec,
    input wire [`REG_DATA_WIDTH-1:0] csr_mepc,
    input wire [`REG_DATA_WIDTH-1:0] csr_mstatus,
    input wire [`REG_DATA_WIDTH-1:0] csr_mie,

    // EXU stall 信号输入
    input wire exu_stall_i,

    // 输出到 CSR 模块的写入请求和地址数据
    output reg                       we_o,
    output reg [`BUS_ADDR_WIDTH-1:0] waddr_o,
    output reg [`BUS_ADDR_WIDTH-1:0] raddr_o,
    output reg [`REG_DATA_WIDTH-1:0] data_o,

    // 输出到 EXU 的异常处理结果
    output reg  [`INST_ADDR_WIDTH-1:0] int_addr_o,
    output reg                         int_jump_o,
    output wire                        int_assert_o, // 中断断言输出信号
    // === clint_swi 的 AXI4-Full 从接口 ===
    input  wire                                 S_AXI_ACLK,
    input  wire                                 S_AXI_ARESETN,
    input  wire [`BUS_ID_WIDTH-1:0]             S_AXI_AWID,
    input  wire [  `CLINT_AXI_ADDR_WIDTH-1 : 0] S_AXI_AWADDR,
    input  wire [7:0]                           S_AXI_AWLEN,
    input  wire [2:0]                           S_AXI_AWSIZE,
    input  wire [1:0]                           S_AXI_AWBURST,
    input  wire                                 S_AXI_AWLOCK,
    input  wire [3:0]                           S_AXI_AWCACHE,
    input  wire [                          2:0] S_AXI_AWPROT,
    input  wire [3:0]                           S_AXI_AWQOS,
    input  wire                                 S_AXI_AWVALID,
    output wire                                 S_AXI_AWREADY,
    input  wire [  `CLINT_AXI_DATA_WIDTH-1 : 0] S_AXI_WDATA,
    input  wire [(`CLINT_AXI_DATA_WIDTH/8)-1:0] S_AXI_WSTRB,
    input  wire                                 S_AXI_WLAST,
    input  wire                                 S_AXI_WVALID,
    output wire                                 S_AXI_WREADY,
    output wire [`BUS_ID_WIDTH-1:0]             S_AXI_BID,
    output wire [                          1:0] S_AXI_BRESP,
    output wire                                 S_AXI_BVALID,
    input  wire                                 S_AXI_BREADY,
    input  wire [`BUS_ID_WIDTH-1:0]             S_AXI_ARID,
    input  wire [  `CLINT_AXI_ADDR_WIDTH-1 : 0] S_AXI_ARADDR,
    input  wire [7:0]                           S_AXI_ARLEN,
    input  wire [2:0]                           S_AXI_ARSIZE,
    input  wire [1:0]                           S_AXI_ARBURST,
    input  wire                                 S_AXI_ARLOCK,
    input  wire [3:0]                           S_AXI_ARCACHE,
    input  wire [                          2:0] S_AXI_ARPROT,
    input  wire [3:0]                           S_AXI_ARQOS,
    input  wire                                 S_AXI_ARVALID,
    output wire                                 S_AXI_ARREADY,
    output wire [`BUS_ID_WIDTH-1:0]             S_AXI_RID,
    output wire [  `CLINT_AXI_DATA_WIDTH-1 : 0] S_AXI_RDATA,
    output wire [                          1:0] S_AXI_RRESP,
    output wire                                 S_AXI_RLAST,
    output wire                                 S_AXI_RVALID,
    input  wire                                 S_AXI_RREADY
);

    // 合并后的中断状态机类型定义
    typedef enum logic [6:0] {
        S_INT_IDLE         = 7'b0000001,
        S_INT_MEPC         = 7'b0001000,
        S_INT_MSTATUS      = 7'b0010000,
        S_INT_MTVAL        = 7'b0100000,
        S_INT_MCAUSE       = 7'b1000000,
        S_INT_MSTATUS_MRET = 7'b0000011
    } int_state_e;

    int_state_e                        int_state;  // 合并后的状态机

    // 中断状态机空闲时保存当前指令地址、顺序地址和跳转地址三种恢复 PC 候选
    // 较晚到达的异常或分支结果只保存为 cause 和 jump_flag_r，不直接驱动宽 PC 寄存器的 CE 或 D 输入
    reg         [`INST_ADDR_WIDTH-1:0] saved_inst_pc;
    reg         [`INST_ADDR_WIDTH-1:0] saved_next_pc;
    reg         [`INST_ADDR_WIDTH-1:0] saved_jump_pc;
    // IDLE 状态分别采样各类异常原因，并在本地单比特寄存器中保存
    // 异常优先级编码和异常原因扩展在这些寄存器之后完成；IDLE 期间的采样值尚未确认，只有异常状态机推进后才对外生效
    reg cause_ecall_r;
    reg cause_ebreak_r;
    reg cause_misaligned_load_r;
    reg cause_misaligned_store_r;
    reg cause_illegal_inst_r;
    reg cause_ext_irq_r;
    reg cause_timer_irq_r;
    reg cause_soft_irq_r;

    // 已解析分支和取指未对齐是较晚到达的异常输入，只保存为本地异常有效位
    // 这些有效位不直接驱动共享待处理寄存器、MRET 有效位、MTVAL 有效位或 32 位 MTVAL 数据，并在 CSR 序列结束前保持异常原因
    reg misaligned_fetch_pending_q;
    reg other_trap_pending_q;
    reg mret_pending_q;
    // 外部中断不能只依赖某一拍的 inst_valid/exu_stall 窗口。PLIC
    // 输出在流水线上到达时，CPU 可能正处于 WFI、访存回压或取指空洞；
    // 这里把已允许的外部请求锁存到真正进入异常状态机为止。
    reg external_irq_pending_q;

    wire cause_misaligned_fetch_r = misaligned_fetch_pending_q;

    wire cause_exception_r = cause_ecall_r || cause_ebreak_r ||
                             cause_misaligned_fetch_r ||
                             cause_misaligned_load_r ||
                             cause_misaligned_store_r ||
                             cause_illegal_inst_r;
    wire cause_interrupt_r = !cause_exception_r &&
                             (cause_ext_irq_r || cause_timer_irq_r ||
                              cause_soft_irq_r);
    wire [3:0] cause_code_r =
        cause_ecall_r            ? 4'd11 :
        cause_ebreak_r           ? 4'd3  :
        cause_misaligned_fetch_r ? 4'd0  :
        cause_misaligned_load_r  ? 4'd4  :
        cause_misaligned_store_r ? 4'd6  :
        cause_illegal_inst_r     ? 4'd2  :
        cause_ext_irq_r          ? 4'd11 :
        cause_timer_irq_r        ? 4'd7  :
        cause_soft_irq_r         ? 4'd3  :
                                   4'd0;
    wire        [`REG_DATA_WIDTH-1:0] cause = {
        cause_interrupt_r,
        {(`REG_DATA_WIDTH-5){1'b0}},
        cause_code_r
    };

    reg jump_flag_r;
    reg [`REG_DATA_WIDTH-1:0] mtval_reg;
    wire mtval_valid_r = cause_illegal_inst_r ||
                         cause_misaligned_fetch_r ||
                         cause_misaligned_load_r ||
                         cause_misaligned_store_r;

    wire global_int_en = (csr_mstatus[3] == 1'b1);  // 全局中断使能标志

    // === 定义MEIE、MTIE、MSIE ===
    wire MEIE = csr_mie[11];  // 机器外部中断使能位
    wire MTIE = csr_mie[7];  // 机器定时器中断使能位
    wire MSIE = csr_mie[3];  // 机器软件中断使能位

    // === 定时器中断和软件中断信号 ===
    wire timer_irq;
    wire soft_irq;

    // === 中断请求检测（受csr_mie控制）===
    wire ext_irq_en = ext_int_req_i & MEIE;
    wire timer_irq_en = timer_irq & MTIE;
    wire soft_irq_en = soft_irq & MSIE;

    // === 对 exception_req/int_req/jump_flag_i/inst_valid_i/inst_addr_i/inst_data_i 打一拍 ===
    wire other_exception_req = sys_op_ecall_i || sys_op_ebreak_i ||
                               illegal_inst_i || misaligned_load_i ||
                               misaligned_store_i;

    wire int_env_valid = (atom_opt_busy_i == 1'b0);

    // ext_irq_en 是 PLIC 的当前电平，external_irq_pending_q 是已经被
    // CLINT 观察到但尚未进入 trap 的事件。两者合并后再受全局使能控制，
    // 因而全局中断关闭期间到达的 NPU IRQ 会在重新打开后继续生效。
    wire int_req = (ext_irq_en | external_irq_pending_q |
                    timer_irq_en | soft_irq_en) & global_int_en;

    // 旧 exception_valid 的布尔等价分解：
    //   ((other_exception_req || misaligned_fetch_i) && !exu_stall_i &&
    //    (inst_valid_i || misaligned_fetch_i))
    // 取指未对齐独立于 inst_valid_i 判定有效，其余同步异常仍要求有效指令
    wire misaligned_fetch_valid = misaligned_fetch_i && !exu_stall_i;
    wire other_exception_valid = other_exception_req && !exu_stall_i &&
                                 inst_valid_i;
    // 外部请求已经由 external_irq_pending_q 独立锁存，不会因错过一拍而
    // 丢失；真正推进 trap 仍只在有效指令边界、流水不 stall 且原子操作
    // 空闲时发生，保证 MEPC 保存的是可恢复的当前指令。
    wire int_valid = int_req && int_env_valid && !exu_stall_i && inst_valid_i;
    wire [`INST_ADDR_WIDTH-1:0] saved_pc =
        cause[`REG_DATA_WIDTH-1] ?
            (jump_flag_r ? saved_jump_pc : saved_next_pc) :
            saved_inst_pc;

    wire trap_pending_q = misaligned_fetch_pending_q || other_trap_pending_q;
    wire pending_any_q = trap_pending_q || mret_pending_q;
    wire clint_state_idle = (int_state == S_INT_IDLE);
    wire clint_idle = clint_state_idle && !pending_any_q;
    wire pending_release = clint_state_idle && pending_any_q && int_env_valid;

    assign int_assert_o = clint_state_idle && pending_any_q;

    // 三个恢复程序计数器寄存器只在旧状态为空闲且没有待处理事件时更新。
    // 因此它们与 saved_pc 的选择使用同一拍输入
    // 原因字段最高位区分中断与同步异常，jump_flag_r 记录后续写入 MEPC 时应选择顺序地址还是跳转地址
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            saved_inst_pc <= `ZeroWord;
            saved_next_pc <= `ZeroWord;
            saved_jump_pc <= `ZeroWord;
        end else if (clint_idle) begin
            saved_inst_pc <= inst_addr_i;
            saved_next_pc <= inst_addr_i +
                (inst_len_2_i ? `INST_ADDR_WIDTH'd2 : `INST_ADDR_WIDTH'd4);
            saved_jump_pc <= jump_addr_i;
        end
    end

    // 较晚到达的分支结果只写入 jump_flag_r 的 D 输入，不直接参与事件或状态机使能逻辑
    // IDLE 期间的 cause 和 jump_flag_r 只是暂存值
    // 异常状态机接收事件后，它们才在待处理和 CSR 写入过程中用于选择 saved_pc
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            jump_flag_r <= 1'b0;
        end else if (clint_idle) begin
            jump_flag_r <= jump_flag_i;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            misaligned_fetch_pending_q <= 1'b0;
            other_trap_pending_q       <= 1'b0;
            external_irq_pending_q     <= 1'b0;
        end else begin
            if (clint_idle) begin
                misaligned_fetch_pending_q <= misaligned_fetch_valid;
                other_trap_pending_q       <= other_exception_valid || int_valid;
            end else if ((int_state == S_INT_MCAUSE) ||
                         (int_state == S_INT_MSTATUS_MRET)) begin
                misaligned_fetch_pending_q <= 1'b0;
                other_trap_pending_q       <= 1'b0;
            end

            // 只在 CLINT 空闲时接收新的外部电平；清除由 trap 接受时的
            // 状态机负责，避免同一个尚未 W1C 的电平在 CSR 序列中被
            // 重复排队。若软件尚未清除源，回到 IDLE 后该电平会按
            // RISC-V level-triggered 语义再次请求处理。
            if (pending_release && trap_pending_q && cause_ext_irq_r)
                external_irq_pending_q <= 1'b0;
            else if (ext_irq_en && (int_state == S_INT_IDLE))
                external_irq_pending_q <= 1'b1;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            mret_pending_q <= 1'b0;
        end else if (clint_idle) begin
            mret_pending_q <= sys_op_mret_i;
        end else if (pending_release) begin
            mret_pending_q <= 1'b0;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            int_state <= S_INT_IDLE;
        end else begin
            case (int_state)
                S_INT_IDLE: begin
                    if (pending_release) begin
                        if (trap_pending_q) int_state <= S_INT_MEPC;
                        else int_state <= S_INT_MSTATUS_MRET;
                    end else begin
                        int_state <= S_INT_IDLE;
                    end
                end
                S_INT_MEPC: begin
                    int_state <= S_INT_MSTATUS;
                end
                S_INT_MSTATUS: begin
                    if (mtval_valid_r) int_state <= S_INT_MTVAL;
                    else int_state <= S_INT_MCAUSE;
                end
                S_INT_MTVAL: begin
                    int_state <= S_INT_MCAUSE;
                end
                S_INT_MCAUSE: begin
                    int_state <= S_INT_IDLE;
                end
                // S_INT_MRET: begin
                //     int_state <= S_INT_MSTATUS_MRET;
                // end
                S_INT_MSTATUS_MRET: begin
                    int_state <= S_INT_IDLE;
                end
                default: int_state <= S_INT_IDLE;
            endcase
        end
    end

    // 异常原因采样使能只依赖本地状态，不经过优先级编码器
    // 真实异常进入时，时钟沿前的状态为 IDLE，寄存的原因随后用于待处理阶段和全部 CSR 写入
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            cause_ecall_r            <= 1'b0;
            cause_ebreak_r           <= 1'b0;
            cause_misaligned_load_r  <= 1'b0;
            cause_misaligned_store_r <= 1'b0;
            cause_illegal_inst_r     <= 1'b0;
            cause_ext_irq_r          <= 1'b0;
            cause_timer_irq_r        <= 1'b0;
            cause_soft_irq_r         <= 1'b0;
        end else if (clint_idle) begin
            cause_ecall_r            <= sys_op_ecall_i;
            cause_ebreak_r           <= sys_op_ebreak_i;
            cause_misaligned_load_r  <= misaligned_load_i;
            cause_misaligned_store_r <= misaligned_store_i;
            cause_illegal_inst_r     <= illegal_inst_i;
            cause_ext_irq_r          <= (ext_irq_en || external_irq_pending_q) &&
                                         global_int_en;
            cause_timer_irq_r        <= timer_irq_en && global_int_en;
            cause_soft_irq_r         <= soft_irq_en && global_int_en;
        end
    end

    // 保存异常内容
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            mtval_reg     <= `ZeroWord;
        end else if (clint_idle) begin
            // IDLE 状态采样的异常内容在异常有效位推进状态机前不可见，并保持 illegal 与取指未对齐同时出现时由 inst_data_i 提供 MTVAL 的行为
            if (illegal_inst_i) begin
                mtval_reg <= inst_data_i;
            end else begin
                mtval_reg <= `ZeroWord;
            end
        end
    end

    // CSR写使能、写地址和写数据逻辑
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            we_o    <= `WriteDisable;
            waddr_o <= `ZeroWord;
            data_o  <= `ZeroWord;
        end else begin
            case (int_state)
                S_INT_MEPC: begin
                    we_o    <= `WriteEnable;
                    waddr_o <= {{(`BUS_ADDR_WIDTH-12){1'b0}}, `CSR_MEPC};
                    data_o  <= saved_pc;
                end
                S_INT_MSTATUS: begin
                    we_o <= `WriteEnable;
                    waddr_o <= {{(`BUS_ADDR_WIDTH-12){1'b0}}, `CSR_MSTATUS};
                    data_o <= {
                        csr_mstatus[`REG_DATA_WIDTH-1:8], csr_mstatus[3], csr_mstatus[6:4], 1'b0, csr_mstatus[2:0]
                    };
                end
                S_INT_MTVAL: begin
                    we_o    <= `WriteEnable;
                    waddr_o <= {{(`BUS_ADDR_WIDTH-12){1'b0}}, `CSR_MTVAL};
                    data_o  <= mtval_reg;
                end
                S_INT_MCAUSE: begin
                    we_o    <= `WriteEnable;
                    waddr_o <= {{(`BUS_ADDR_WIDTH-12){1'b0}}, `CSR_MCAUSE};
                    data_o  <= cause;
                end
                S_INT_MSTATUS_MRET: begin
                    we_o <= `WriteEnable;
                    waddr_o <= {{(`BUS_ADDR_WIDTH-12){1'b0}}, `CSR_MSTATUS};
                    data_o <= {
                        csr_mstatus[`REG_DATA_WIDTH-1:8], 1'b1, csr_mstatus[6:4], csr_mstatus[7], csr_mstatus[2:0]
                    };
                end
                default: begin
                    we_o <= `WriteDisable;
                end
            endcase
        end
    end

    // 中断跳转信号和中断地址逻辑
    //
    // 四级和五级核心抵达首条处理程序 CSR 指令时，MCAUSE 的寄存器写入还未完成。
    // CLINT 先保存处理程序地址并阻止新的发射，等 MCAUSE 写入时再产生跳转脉冲。
    // 这样处理程序读取 MCAUSE 时可以得到当前异常原因，同时不会再次执行触发异常的指令。
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            int_jump_o <= `INT_DEASSERT;
            int_addr_o <= `ZeroWord;
        end else begin
            if ((PIPELINE_STAGES >= 4) && pending_release) begin
                if (trap_pending_q) begin
                    int_jump_o <= 1'b0;
                    if (int_req && csr_mtvec[0]) begin
                        int_addr_o <= {csr_mtvec[`INST_ADDR_WIDTH-1:2], 2'b00} +
                                      {{(`INST_ADDR_WIDTH-6){1'b0}}, cause[3:0], 2'b00};
                    end else begin
                        int_addr_o <= csr_mtvec;
                    end
                end else begin
                    int_jump_o <= 1'b0;
                    int_addr_o <= csr_mepc;
                end
            end else if ((PIPELINE_STAGES >= 4) &&
                         ((int_state == S_INT_MCAUSE) ||
                          (int_state == S_INT_MSTATUS_MRET))) begin
                int_jump_o <= 1'b1;
            end else if (clint_idle) begin
                int_jump_o <= 1'b0;
                int_addr_o <= `ZeroWord;
            end else if (pending_release) begin
                if (trap_pending_q) begin
                    int_jump_o <= (PIPELINE_STAGES == 3);
                    if (int_req && csr_mtvec[0]) begin
                        int_addr_o <= {csr_mtvec[`INST_ADDR_WIDTH-1:2], 2'b00} +
                                      {{(`INST_ADDR_WIDTH-6){1'b0}}, cause[3:0], 2'b00};
                    end else begin
                        int_addr_o <= csr_mtvec;
                    end
                end else begin
                    int_jump_o <= (PIPELINE_STAGES == 3);
                    int_addr_o <= csr_mepc;
                end
            end else begin
                int_jump_o <= `INT_DEASSERT;
                // 四级和五级在状态机完成前保留已经保存的目标地址。
                if ((PIPELINE_STAGES == 3) ||
                    (int_state == S_INT_IDLE)) begin
                    int_addr_o <= `ZeroWord;
                end
            end
        end
    end

    // 读地址寄存器更新逻辑
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            raddr_o <= `ZeroWord;
        end else begin
            raddr_o <= `ZeroWord;
        end
    end


    // === clint_swi实例化 ===
    clint_swi #(
        .C_S_AXI_ID_WIDTH  (`BUS_ID_WIDTH),
        .C_S_AXI_DATA_WIDTH(`CLINT_AXI_DATA_WIDTH),
        .C_S_AXI_ADDR_WIDTH(`CLINT_AXI_ADDR_WIDTH)
    ) u_clint_swi (
        .S_AXI_ACLK   (clk),
        .S_AXI_ARESETN(rst_n),
        .S_AXI_AWID   (S_AXI_AWID),
        .S_AXI_AWADDR (S_AXI_AWADDR),
        .S_AXI_AWLEN  (S_AXI_AWLEN),
        .S_AXI_AWSIZE (S_AXI_AWSIZE),
        .S_AXI_AWBURST(S_AXI_AWBURST),
        .S_AXI_AWLOCK (S_AXI_AWLOCK),
        .S_AXI_AWCACHE(S_AXI_AWCACHE),
        .S_AXI_AWPROT (S_AXI_AWPROT),
        .S_AXI_AWQOS  (S_AXI_AWQOS),
        .S_AXI_AWVALID(S_AXI_AWVALID),
        .S_AXI_AWREADY(S_AXI_AWREADY),
        .S_AXI_WDATA  (S_AXI_WDATA),
        .S_AXI_WSTRB  (S_AXI_WSTRB),
        .S_AXI_WLAST  (S_AXI_WLAST),
        .S_AXI_WVALID (S_AXI_WVALID),
        .S_AXI_WREADY (S_AXI_WREADY),
        .S_AXI_BID    (S_AXI_BID),
        .S_AXI_BRESP  (S_AXI_BRESP),
        .S_AXI_BVALID (S_AXI_BVALID),
        .S_AXI_BREADY (S_AXI_BREADY),
        .S_AXI_ARID   (S_AXI_ARID),
        .S_AXI_ARADDR (S_AXI_ARADDR),
        .S_AXI_ARLEN  (S_AXI_ARLEN),
        .S_AXI_ARSIZE (S_AXI_ARSIZE),
        .S_AXI_ARBURST(S_AXI_ARBURST),
        .S_AXI_ARLOCK (S_AXI_ARLOCK),
        .S_AXI_ARCACHE(S_AXI_ARCACHE),
        .S_AXI_ARPROT (S_AXI_ARPROT),
        .S_AXI_ARQOS  (S_AXI_ARQOS),
        .S_AXI_ARVALID(S_AXI_ARVALID),
        .S_AXI_ARREADY(S_AXI_ARREADY),
        .S_AXI_RID    (S_AXI_RID),
        .S_AXI_RDATA  (S_AXI_RDATA),
        .S_AXI_RRESP  (S_AXI_RRESP),
        .S_AXI_RLAST  (S_AXI_RLAST),
        .S_AXI_RVALID (S_AXI_RVALID),
        .S_AXI_RREADY (S_AXI_RREADY),
        .timer_irq    (timer_irq),
        .soft_irq     (soft_irq)
    );

endmodule
