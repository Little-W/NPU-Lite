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

// CSR 寄存器模块，为 EXU 和 CLINT 提供读写端口并维护计数器
module csr #(
    parameter bit ENABLE_RV64 = 1'b0
) (

    input wire clk,
    input wire rst_n,

    // 来自 EXU 的 CSR 读写请求
    input wire                       we_i,     // EXU 请求写入 CSR 的有效标志
    input wire [`BUS_ADDR_WIDTH-1:0] raddr_i,  // EXU 读取的 CSR 地址
    input wire [`CSR_READ_SEL_WIDTH-1:0] rsel_i,
    input wire [`BUS_ADDR_WIDTH-1:0] waddr_i,  // EXU 写入的 CSR 地址
    input wire [`REG_DATA_WIDTH-1:0] data_i,   // EXU 写入 CSR 的数据

    // 来自 CLINT 的 CSR 读写请求
    input wire                       clint_we_i,     // CLINT 请求写入 CSR 的有效标志
    input wire [`BUS_ADDR_WIDTH-1:0] clint_raddr_i,  // CLINT 读取的 CSR 地址
    input wire [`BUS_ADDR_WIDTH-1:0] clint_waddr_i,  // CLINT 写入的 CSR 地址
    input wire [`REG_DATA_WIDTH-1:0] clint_data_i,   // CLINT 写入 CSR 的数据

    input wire inst_valid_i,  // 指令有效信号

    // 输出到 CLINT 的 CSR 读数据和机器状态寄存器
    output wire [`REG_DATA_WIDTH-1:0] clint_data_o,       // CLINT 读取的 CSR 数据
    output wire [`REG_DATA_WIDTH-1:0] clint_csr_mtvec,    // mtvec 陷阱入口地址
    output wire [`REG_DATA_WIDTH-1:0] clint_csr_mepc,     // mepc 保存的异常返回地址
    output wire [`REG_DATA_WIDTH-1:0] clint_csr_mstatus,  // mstatus 保存的机器状态
    output wire [`REG_DATA_WIDTH-1:0] clint_csr_mie,

    // 输出到 EXU 的 CSR 读数据
    output wire [`REG_DATA_WIDTH-1:0] data_o  // EXU 读取的 CSR 数据

);

    // 基础 CSR 寄存器
    // 64 位计数器由高、低两个 32 位寄存器组成
    wire [`REG_DATA_WIDTH-1:0] mcycle;  // 低32位
    wire [`REG_DATA_WIDTH-1:0] mcycleh;  // 高32位
    wire [`REG_DATA_WIDTH-1:0] mtvec;
    wire [`REG_DATA_WIDTH-1:0] mcause;
    wire [`REG_DATA_WIDTH-1:0] mepc;
    wire [`REG_DATA_WIDTH-1:0] mie;
    wire [`REG_DATA_WIDTH-1:0] mstatus;
    wire [`REG_DATA_WIDTH-1:0] mscratch;

    // 机器模式 CSR 寄存器
    wire [`REG_DATA_WIDTH-1:0] mvendorid = `ZeroWord;  // 供应商ID寄存器
    wire [`REG_DATA_WIDTH-1:0] marchid = `ZeroWord;  // 架构ID寄存器
    wire [`REG_DATA_WIDTH-1:0] mimpid = `ZeroWord;  // 实现ID寄存器
    wire [`REG_DATA_WIDTH-1:0] mhartid = `ZeroWord;  // 硬件线程ID寄存器
    // misa 为只读寄存器，其实现位由宏定义配置
    wire [`REG_DATA_WIDTH-1:0] misa = {
        `MISA_MXL,
        {(`REG_DATA_WIDTH-28){1'b0}},
        `MISA_Z_SUPPORT,
        `MISA_Y_SUPPORT,
        `MISA_X_SUPPORT,
        `MISA_W_SUPPORT,
        `MISA_V_SUPPORT,
        `MISA_U_SUPPORT,
        `MISA_T_SUPPORT,
        `MISA_S_SUPPORT,
        `MISA_R_SUPPORT,
        `MISA_Q_SUPPORT,
        `MISA_P_SUPPORT,
        `MISA_O_SUPPORT,
        `MISA_N_SUPPORT,
        `MISA_M_SUPPORT,
        `MISA_L_SUPPORT,
        `MISA_K_SUPPORT,
        `MISA_J_SUPPORT,
        `MISA_I_SUPPORT,
        `MISA_H_SUPPORT,
        `MISA_G_SUPPORT,
        `MISA_F_SUPPORT,
        `MISA_E_SUPPORT,
        `MISA_D_SUPPORT,
        `MISA_C_SUPPORT,
        `MISA_B_SUPPORT,
        `MISA_A_SUPPORT
    };  // ISA和扩展支持寄存器
    wire [`REG_DATA_WIDTH-1:0] medeleg;  // 机器异常委托寄存器
    wire [`REG_DATA_WIDTH-1:0] mideleg;  // 机器中断委托寄存器
    // 本实现通过 CLINT 直接处理外部中断请求。MIP 没有软件可写字段，读取固定返回零。
    wire [`REG_DATA_WIDTH-1:0] mtval;  // 陷阱值寄存器
    wire [2:0] mcounteren_bits;  // 仅实现 CY/TM/IR 位
    wire [2:0] mcountinhibit_bits;  // 仅实现 CY/TM/IR 位
    wire [`REG_DATA_WIDTH-1:0] mcounteren = {{(`REG_DATA_WIDTH-3){1'b0}}, mcounteren_bits};
    wire [`REG_DATA_WIDTH-1:0] mcountinhibit = {{(`REG_DATA_WIDTH-3){1'b0}}, mcountinhibit_bits};

    // 性能计数器及其实时计时值
    wire [`REG_DATA_WIDTH-1:0] minstret;  // 低32位
    wire [`REG_DATA_WIDTH-1:0] minstreth;  // 高32位
    wire [`REG_DATA_WIDTH-1:0] time_val;  // 低32位
    wire [`REG_DATA_WIDTH-1:0] timeh_val;  // 高32位

    // MPP 字段采用写入后规范化方式处理。本核心当前只实现机器模式，
    // 因此不支持的低权限模式写入后必须读回机器模式编码。
    function automatic [`REG_DATA_WIDTH-1:0] normalize_mstatus_mpp;
        input [`REG_DATA_WIDTH-1:0] value;
        begin
            normalize_mstatus_mpp = value;
            if (!`MISA_S_SUPPORT && !`MISA_U_SUPPORT) begin
                normalize_mstatus_mpp[12:11] = 2'b11;
            end
        end
    endfunction

    wire [`REG_DATA_WIDTH-1:0] csr_exu_write_data =
        (waddr_i[11:0] == `CSR_MSTATUS) ? normalize_mstatus_mpp(data_i) : data_i;
    wire [`REG_DATA_WIDTH-1:0] csr_clint_write_data =
        (clint_waddr_i[11:0] == `CSR_MSTATUS) ? normalize_mstatus_mpp(clint_data_i) : clint_data_i;

    // 仅对本模块实际保存的 CSR 写入执行前递。只读 CSR、未实现的地址和无软件可写位的 MIP
    // 不得进入前递路径，否则读取会错误地返回未保存的写入数据。
    wire csr_exu_write_accepted =
        (we_i == `WriteEnable) && (
            (waddr_i[11:0] == `CSR_MCYCLE) ||
            (!ENABLE_RV64 && (waddr_i[11:0] == `CSR_MCYCLEH)) ||
            (waddr_i[11:0] == `CSR_MINSTRET) ||
            (!ENABLE_RV64 && (waddr_i[11:0] == `CSR_MINSTRETH)) ||
            (waddr_i[11:0] == `CSR_MTVEC) ||
            (waddr_i[11:0] == `CSR_MCAUSE) ||
            (waddr_i[11:0] == `CSR_MEPC) ||
            (waddr_i[11:0] == `CSR_MIE) ||
            (waddr_i[11:0] == `CSR_MSTATUS) ||
            (waddr_i[11:0] == `CSR_MSCRATCH) ||
            (`MISA_S_SUPPORT && (waddr_i[11:0] == `CSR_MEDELEG)) ||
            (`MISA_S_SUPPORT && (waddr_i[11:0] == `CSR_MIDELEG)) ||
            (waddr_i[11:0] == `CSR_MTVAL) ||
            ((`MISA_S_SUPPORT || `MISA_U_SUPPORT) &&
             (waddr_i[11:0] == `CSR_MCOUNTEREN)) ||
            (waddr_i[11:0] == `CSR_MCOUNTINHIBIT)
        );
    wire csr_clint_write_accepted =
        (clint_we_i == `WriteEnable) && (
            (clint_waddr_i[11:0] == `CSR_MCYCLE) ||
            (!ENABLE_RV64 && (clint_waddr_i[11:0] == `CSR_MCYCLEH)) ||
            (clint_waddr_i[11:0] == `CSR_MINSTRET) ||
            (!ENABLE_RV64 && (clint_waddr_i[11:0] == `CSR_MINSTRETH)) ||
            (clint_waddr_i[11:0] == `CSR_MTVEC) ||
            (clint_waddr_i[11:0] == `CSR_MCAUSE) ||
            (clint_waddr_i[11:0] == `CSR_MEPC) ||
            (clint_waddr_i[11:0] == `CSR_MIE) ||
            (clint_waddr_i[11:0] == `CSR_MSTATUS) ||
            (clint_waddr_i[11:0] == `CSR_MSCRATCH) ||
            (`MISA_S_SUPPORT && (clint_waddr_i[11:0] == `CSR_MEDELEG)) ||
            (`MISA_S_SUPPORT && (clint_waddr_i[11:0] == `CSR_MIDELEG)) ||
            (clint_waddr_i[11:0] == `CSR_MTVAL) ||
            ((`MISA_S_SUPPORT || `MISA_U_SUPPORT) &&
             (clint_waddr_i[11:0] == `CSR_MCOUNTEREN)) ||
            (clint_waddr_i[11:0] == `CSR_MCOUNTINHIBIT)
        );

    // 记录上一拍实际接受的 EXU 写入，供紧邻读取使用。
    logic csr_wb_history_valid;
    logic [`BUS_ADDR_WIDTH-1:0] csr_wb_history_addr;
    logic [`REG_DATA_WIDTH-1:0] csr_wb_history_data;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            csr_wb_history_valid <= 1'b0;
            csr_wb_history_addr <= {`BUS_ADDR_WIDTH{1'b0}};
            csr_wb_history_data <= `ZeroWord;
        end else begin
            csr_wb_history_valid <= csr_exu_write_accepted;
            if (csr_exu_write_accepted) begin
                csr_wb_history_addr <= waddr_i;
                csr_wb_history_data <= csr_exu_write_data;
            end
        end
    end

    // 内部 CSR 的下一状态和值更新使能
    wire [`REG_DATA_WIDTH-1:0] mtvec_next;
    wire [`REG_DATA_WIDTH-1:0] mcause_next;
    wire [`REG_DATA_WIDTH-1:0] mepc_next;
    wire [`REG_DATA_WIDTH-1:0] mie_next;
    wire [`REG_DATA_WIDTH-1:0] mstatus_next;
    wire [`REG_DATA_WIDTH-1:0] mscratch_next;
    wire [`REG_DATA_WIDTH-1:0] mcycle_next;
    wire [`REG_DATA_WIDTH-1:0] mcycleh_next;

    // 机器模式
    // misa 是只读寄存器，因此不需要单独的 misa_next 信号
    wire [`REG_DATA_WIDTH-1:0] medeleg_next;
    wire [`REG_DATA_WIDTH-1:0] mideleg_next;
    wire [`REG_DATA_WIDTH-1:0] mtval_next;
    wire [2:0] mcounteren_next;
    wire [2:0] mcountinhibit_next;

    // 性能计数器
    wire [`REG_DATA_WIDTH-1:0] minstret_next;
    wire [`REG_DATA_WIDTH-1:0] minstreth_next;
    wire [`REG_DATA_WIDTH-1:0] time_next;
    wire [`REG_DATA_WIDTH-1:0] timeh_next;

    // 寄存器写使能信号

    // 机器模式
    wire mtvec_we;
    wire mcause_we;
    wire mepc_we;
    wire mie_we;
    wire mstatus_we;
    wire mscratch_we;
    wire medeleg_we;
    wire mideleg_we;
    wire mtval_we;
    wire mcounteren_we;
    wire mcountinhibit_we;

    // 性能计数器
    wire mcycle_we;
    wire mcycleh_we;
    wire minstret_we;
    wire minstreth_we;

    // cycle寄存器
    wire [`REG_DATA_WIDTH-1:0] cycle;  // 低32位
    wire [`REG_DATA_WIDTH-1:0] cycleh;  // 高32位

    wire inhibit_cy;  // cycle 计数禁止
    wire inhibit_tm;  // time 计数禁止（通常未定义，置0）
    wire inhibit_ir;  // instret 计数禁止

    assign inhibit_cy = mcountinhibit_bits[0];  // CY 位
    assign inhibit_tm = 1'b0;  // TM 位，通常不可禁止
    assign inhibit_ir = mcountinhibit_bits[2];  // IR 位

    assign clint_csr_mtvec = mtvec;
    assign clint_csr_mepc = mepc;
    assign clint_csr_mstatus = mstatus;
    assign clint_csr_mie = mie;

    // mcycle 在复位释放后按周期递增，并允许 CSR 写操作覆盖计数值
    assign mcycle_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MCYCLE) || 
                      (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MCYCLE);
    assign mcycleh_we = !ENABLE_RV64 && (
                        (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MCYCLEH) ||
                        (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MCYCLEH));

    // 检测低32位溢出产生进位
    wire mcycle_carry;
    assign mcycle_carry = (mcycle == {`REG_DATA_WIDTH{1'b1}}) ? 1'b1 : 1'b0;

    // 低32位寄存器更新
    assign mcycle_next = mcycle_we ? (we_i == `WriteEnable ? data_i : clint_data_i) : 
                                    (inhibit_cy ? mcycle : mcycle + 1'b1);

    // 高32位寄存器更新，考虑写操作和进位
    assign mcycleh_next = mcycleh_we
        ? ((we_i == `WriteEnable ? data_i : clint_data_i) +
           {{(`REG_DATA_WIDTH-1){1'b0}}, (mcycle_carry && !inhibit_cy)})
        : (mcycle_carry && !inhibit_cy ? mcycleh + 1'b1 : mcycleh);

    assign cycle  = mcycle;
    assign cycleh = mcycleh;


    // 指令完成计数器，可写入
    assign minstret_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MINSTRET) || 
                         (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MINSTRET);
    assign minstreth_we = !ENABLE_RV64 && (
                          (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MINSTRETH) ||
                          (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MINSTRETH));

    // 检测低32位溢出产生进位
    wire minstret_carry;
    assign minstret_carry = inst_valid_i && (minstret == {`REG_DATA_WIDTH{1'b1}}) ? 1'b1 : 1'b0;

    // 低32位寄存器更新
    assign minstret_next = minstret_we ? (we_i == `WriteEnable ? data_i : clint_data_i) :
                                        ((inst_valid_i && !inhibit_ir) ? minstret + 1'b1 : minstret);

    // 高32位寄存器更新，考虑写操作和进位
    assign minstreth_next = minstreth_we
        ? ((we_i == `WriteEnable ? data_i : clint_data_i) +
           {{(`REG_DATA_WIDTH-1){1'b0}}, (minstret_carry && !inhibit_ir)})
        : (minstret_carry && !inhibit_ir ? minstreth + 1'b1 : minstreth);

    // 实时时钟，每个周期自增
    wire time_carry;
    assign time_carry = (time_val == {`REG_DATA_WIDTH{1'b1}}) ? 1'b1 : 1'b0;

    // 时钟低32位更新
    assign time_next  = inhibit_tm ? time_val : time_val + 1'b1;

    // 时钟高32位更新，考虑进位
    assign timeh_next = inhibit_tm ? timeh_val :
                        (timeh_val + {{(`REG_DATA_WIDTH-1){1'b0}}, time_carry});

    // 64 位寄存器由两个 32 位 D 触发器组成
    gnrl_dff #(
        .DW(`REG_DATA_WIDTH)
    ) mcycle_dff (
        .clk  (clk),
        .rst_n(rst_n),
        .dnxt (mcycle_next),
        .qout (mcycle)
    );

    gnrl_dff #(
        .DW(`REG_DATA_WIDTH)
    ) minstret_dff (
        .clk  (clk),
        .rst_n(rst_n),
        .dnxt (minstret_next),
        .qout (minstret)
    );

    generate
        if (ENABLE_RV64) begin : gen_rv64_counter_alias
            assign mcycleh = `ZeroWord;
            assign minstreth = `ZeroWord;
            assign time_val = mcycle;
            assign timeh_val = `ZeroWord;
        end else begin : gen_rv32_counter_high
            gnrl_dff #(
                .DW(`REG_DATA_WIDTH)
            ) mcycleh_dff (
                .clk  (clk),
                .rst_n(rst_n),
                .dnxt (mcycleh_next),
                .qout (mcycleh)
            );

            gnrl_dff #(
                .DW(`REG_DATA_WIDTH)
            ) minstreth_dff (
                .clk  (clk),
                .rst_n(rst_n),
                .dnxt (minstreth_next),
                .qout (minstreth)
            );

            gnrl_dff #(
                .DW(`REG_DATA_WIDTH)
            ) time_dff (
                .clk  (clk),
                .rst_n(rst_n),
                .dnxt (time_next),
                .qout (time_val)
            );

            gnrl_dff #(
                .DW(`REG_DATA_WIDTH)
            ) timeh_dff (
                .clk  (clk),
                .rst_n(rst_n),
                .dnxt (timeh_next),
                .qout (timeh_val)
            );
        end
    endgenerate

    // 计算各 CSR 的写使能和下一值，EXU 写操作优先于 CLINT 写操作

    // 机器模式
    assign mtvec_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MTVEC) || 
                      (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MTVEC);
    assign mtvec_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MTVEC) ? data_i : clint_data_i;

    assign mcause_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MCAUSE) || 
                       (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MCAUSE);
    assign mcause_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MCAUSE) ? data_i : clint_data_i;

    assign mepc_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MEPC) || 
                     (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MEPC);
    assign mepc_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MEPC) ? data_i : clint_data_i;

    assign mie_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MIE) || 
                    (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MIE);
    assign mie_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MIE) ? data_i : clint_data_i;

    assign mstatus_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MSTATUS) || 
                        (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MSTATUS);

    wire [`REG_DATA_WIDTH-1:0] mstatus_write_data =
        (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MSTATUS) ? csr_exu_write_data :
        csr_clint_write_data;
    assign mstatus_next = normalize_mstatus_mpp(mstatus_write_data);

    assign mscratch_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MSCRATCH) || 
                         (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MSCRATCH);
    assign mscratch_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MSCRATCH) ? data_i : clint_data_i;

    assign medeleg_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MEDELEG) || 
                        (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MEDELEG);
    assign medeleg_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MEDELEG) ? data_i : clint_data_i;

    assign mideleg_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MIDELEG) || 
                        (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MIDELEG);
    assign mideleg_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MIDELEG) ? data_i : clint_data_i;

    assign mtval_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MTVAL) || 
                      (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MTVAL);
    assign mtval_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MTVAL) ? data_i : clint_data_i;

    assign mcounteren_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MCOUNTEREN) || 
                           (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MCOUNTEREN);
    assign mcounteren_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MCOUNTEREN) ? data_i[2:0] : clint_data_i[2:0];

    //  mcountinhibit 写使能和下一个值
    assign mcountinhibit_we = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MCOUNTINHIBIT) ||
                              (clint_we_i == `WriteEnable && clint_waddr_i[11:0] == `CSR_MCOUNTINHIBIT);
    assign mcountinhibit_next = (we_i == `WriteEnable && waddr_i[11:0] == `CSR_MCOUNTINHIBIT) ? data_i[2:0] : clint_data_i[2:0];

    // 使用带使能信号的D触发器实现CSR寄存器
    // 原有寄存器
    gnrl_dfflr #(
        .DW(`REG_DATA_WIDTH)
    ) mtvec_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (mtvec_we),
        .dnxt (mtvec_next),
        .qout (mtvec)
    );

    gnrl_dfflr #(
        .DW(`REG_DATA_WIDTH)
    ) mcause_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (mcause_we),
        .dnxt (mcause_next),
        .qout (mcause)
    );

    gnrl_dfflr #(
        .DW(`REG_DATA_WIDTH)
    ) mepc_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (mepc_we),
        .dnxt (mepc_next),
        .qout (mepc)
    );

    gnrl_dfflr #(
        .DW(`REG_DATA_WIDTH)
    ) mie_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (mie_we),
        .dnxt (mie_next),
        .qout (mie)
    );

    gnrl_dfflr #(
        .DW(`REG_DATA_WIDTH)
    ) mstatus_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (mstatus_we),
        .dnxt (mstatus_next),
        .qout (mstatus)
    );

    gnrl_dfflr #(
        .DW(`REG_DATA_WIDTH)
    ) mscratch_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (mscratch_we),
        .dnxt (mscratch_next),
        .qout (mscratch)
    );

    generate
        if (`MISA_S_SUPPORT) begin : gen_deleg_csr
            gnrl_dfflr #(
                .DW(`REG_DATA_WIDTH)
            ) medeleg_dfflr (
                .clk  (clk),
                .rst_n(rst_n),
                .lden (medeleg_we),
                .dnxt (medeleg_next),
                .qout (medeleg)
            );

            gnrl_dfflr #(
                .DW(`REG_DATA_WIDTH)
            ) mideleg_dfflr (
                .clk  (clk),
                .rst_n(rst_n),
                .lden (mideleg_we),
                .dnxt (mideleg_next),
                .qout (mideleg)
            );
        end else begin : gen_no_deleg_csr
            assign medeleg = `ZeroWord;
            assign mideleg = `ZeroWord;
        end
    endgenerate

    gnrl_dfflr #(
        .DW(`REG_DATA_WIDTH)
    ) mtval_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (mtval_we),
        .dnxt (mtval_next),
        .qout (mtval)
    );

    generate
        if (`MISA_S_SUPPORT || `MISA_U_SUPPORT) begin : gen_counteren_csr
            gnrl_dfflr #(
                .DW(3)
            ) mcounteren_dfflr (
                .clk  (clk),
                .rst_n(rst_n),
                .lden (mcounteren_we),
                .dnxt (mcounteren_next),
                .qout (mcounteren_bits)
            );
        end else begin : gen_no_counteren_csr
            assign mcounteren_bits = 3'b0;
        end
    endgenerate

    //  mcountinhibit D触发器
    gnrl_dfflr #(
        .DW(3)
    ) mcountinhibit_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (mcountinhibit_we),
        .dnxt (mcountinhibit_next),
        .qout (mcountinhibit_bits)
    );

    wire [`REG_DATA_WIDTH-1:0] csr_mcycleh_rdata;
    wire [`REG_DATA_WIDTH-1:0] csr_cycleh_rdata;
    wire [`REG_DATA_WIDTH-1:0] csr_minstreth_rdata;
    wire [`REG_DATA_WIDTH-1:0] csr_timeh_rdata;

    generate
        if (ENABLE_RV64) begin : gen_rv64_high_counter_reads
            assign csr_mcycleh_rdata = `ZeroWord;
            assign csr_cycleh_rdata = `ZeroWord;
            assign csr_minstreth_rdata = `ZeroWord;
            assign csr_timeh_rdata = `ZeroWord;
        end else begin : gen_rv32_high_counter_reads
            assign csr_mcycleh_rdata = mcycleh;
            assign csr_cycleh_rdata = cycleh;
            assign csr_minstreth_rdata = minstreth;
            assign csr_timeh_rdata = timeh_val;
        end
    endgenerate

    // EXU 和 CLINT 各需要一个 CSR 读口，两者共用同一组地址译码分支
    // 这样可以生成平衡的地址选择网络，写回同地址前递仍在各读口最外层完成
    function automatic [`REG_DATA_WIDTH-1:0] csr_read_data;
        input [11:0] csr_addr;
        begin
            case (csr_addr)
                `CSR_MCYCLE:        csr_read_data = mcycle;
                `CSR_MCYCLEH:       csr_read_data = csr_mcycleh_rdata;
                `CSR_CYCLE:         csr_read_data = cycle;
                `CSR_CYCLEH:        csr_read_data = csr_cycleh_rdata;
                `CSR_MINSTRET:      csr_read_data = minstret;
                `CSR_MINSTRETH:     csr_read_data = csr_minstreth_rdata;
                `CSR_MTVEC:         csr_read_data = mtvec;
                `CSR_MCAUSE:        csr_read_data = mcause;
                `CSR_MEPC:          csr_read_data = mepc;
                `CSR_MIE:           csr_read_data = mie;
                `CSR_MSTATUS:       csr_read_data = mstatus;
                `CSR_MSCRATCH:      csr_read_data = mscratch;
                `CSR_MVENDORID:     csr_read_data = mvendorid;
                `CSR_MARCHID:       csr_read_data = marchid;
                `CSR_MIMPID:        csr_read_data = mimpid;
                `CSR_MHARTID:       csr_read_data = mhartid;
                `CSR_MISA:          csr_read_data = misa;
                `CSR_MEDELEG:       csr_read_data = medeleg;
                `CSR_MIDELEG:       csr_read_data = mideleg;
                `CSR_MIP:           csr_read_data = `ZeroWord;
                `CSR_MTVAL:         csr_read_data = mtval;
                `CSR_MCOUNTEREN:    csr_read_data = mcounteren;
                `CSR_MCOUNTINHIBIT: csr_read_data = mcountinhibit;
                `CSR_TIME:          csr_read_data = time_val;
                `CSR_TIMEH:         csr_read_data = csr_timeh_rdata;
                default:            csr_read_data = `ZeroWord;
            endcase
        end
    endfunction

    function automatic [`REG_DATA_WIDTH-1:0] csr_read_sel_data;
        input [`CSR_READ_SEL_WIDTH-1:0] csr_sel;
        begin
            case (csr_sel)
                `CSR_READ_MCYCLE:        csr_read_sel_data = mcycle;
                `CSR_READ_MCYCLEH:       csr_read_sel_data = csr_mcycleh_rdata;
                `CSR_READ_CYCLE:         csr_read_sel_data = cycle;
                `CSR_READ_CYCLEH:        csr_read_sel_data = csr_cycleh_rdata;
                `CSR_READ_MINSTRET:      csr_read_sel_data = minstret;
                `CSR_READ_MINSTRETH:     csr_read_sel_data = csr_minstreth_rdata;
                `CSR_READ_MTVEC:         csr_read_sel_data = mtvec;
                `CSR_READ_MCAUSE:        csr_read_sel_data = mcause;
                `CSR_READ_MEPC:          csr_read_sel_data = mepc;
                `CSR_READ_MIE:           csr_read_sel_data = mie;
                `CSR_READ_MSTATUS:       csr_read_sel_data = mstatus;
                `CSR_READ_MSCRATCH:      csr_read_sel_data = mscratch;
                `CSR_READ_MVENDORID:     csr_read_sel_data = mvendorid;
                `CSR_READ_MARCHID:       csr_read_sel_data = marchid;
                `CSR_READ_MIMPID:        csr_read_sel_data = mimpid;
                `CSR_READ_MHARTID:       csr_read_sel_data = mhartid;
                `CSR_READ_MISA:          csr_read_sel_data = misa;
                `CSR_READ_MEDELEG:       csr_read_sel_data = medeleg;
                `CSR_READ_MIDELEG:       csr_read_sel_data = mideleg;
                `CSR_READ_MIP:           csr_read_sel_data = `ZeroWord;
                `CSR_READ_MTVAL:         csr_read_sel_data = mtval;
                `CSR_READ_MCOUNTEREN:    csr_read_sel_data = mcounteren;
                `CSR_READ_MCOUNTINHIBIT: csr_read_sel_data = mcountinhibit;
                `CSR_READ_TIME:          csr_read_sel_data = time_val;
                `CSR_READ_TIMEH:         csr_read_sel_data = csr_timeh_rdata;
                default:                 csr_read_sel_data = `ZeroWord;
            endcase
        end
    endfunction

    wire csr_live_write_match =
        csr_exu_write_accepted &&
        (waddr_i[11:0] == raddr_i[11:0]);
    wire csr_live_clint_write_match =
        csr_clint_write_accepted &&
        (clint_waddr_i[11:0] == raddr_i[11:0]);
    wire csr_history_write_match =
        csr_wb_history_valid &&
        (csr_wb_history_addr[11:0] == raddr_i[11:0]);

    // 启用预译码时，rsel_i 选择要读取的 CSR；未启用时，raddr_i[11:0] 选择要读取的 CSR
    // 当 raddr_i[11:0] 与有效写入地址相等时，data_o 的优先级依次为 EXU 当前写数据、CLINT 当前写数据、上一拍 EXU 写数据和 CSR 寄存器值
    generate
        if (`ENABLE_CSR_READ_PREDECODE) begin : gen_predecoded_exu_csr_read
            assign data_o = csr_live_write_match ? csr_exu_write_data :
                            csr_live_clint_write_match ? csr_clint_write_data :
                            csr_history_write_match ? csr_wb_history_data :
                            csr_read_sel_data(rsel_i);
        end else begin : gen_address_exu_csr_read
            assign data_o = csr_live_write_match ? csr_exu_write_data :
                            csr_live_clint_write_match ? csr_clint_write_data :
                            csr_history_write_match ? csr_wb_history_data :
                            csr_read_data(raddr_i[11:0]);
        end
    endgenerate

    // CLINT 读 CSR 寄存器
    assign clint_data_o = ((clint_waddr_i[11:0] == clint_raddr_i[11:0]) &&
                           csr_clint_write_accepted) ? csr_clint_write_data :
                          csr_read_data(clint_raddr_i[11:0]);

endmodule
