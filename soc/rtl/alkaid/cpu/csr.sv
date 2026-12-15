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
// 模块名称：csr
// 功能说明：控制与状态寄存器（CSR）模块
//   1. 为 EXU 提供单周期 CSR 读写端口，并维护上一拍 EXU 写回前递历史；
//   2. 为 CLINT 提供专用硬件异常寄存器写通道（仅限 mepc/mstatus/mtval/mcause）
//      以及 mtvec/mepc/mstatus/mie 直连输出；
//   3. 维护 mcycle/minstret 性能计数器（RV32 下 time/timeh 复用 mcycle/mcycleh，
//      高 32 位采用单加法器同时支持软件写覆盖与低位溢出进位）。
// ============================================================================
module csr #(
    parameter bit ENABLE_RV64 = 1'b0  // RV64 模式使能（0: RV32 含高 32 位计数器；1: RV64 64 位单计数器）
) (
    input  logic                           clk,             // 时钟信号
    input  logic                           rst_n,           // 异步低有效复位

    // 来自 EXU/WBU 的 CSR 读写端口
    input  logic                           we_i,            // EXU CSR 写使能
    input  logic [`BUS_ADDR_WIDTH-1:0]     raddr_i,         // EXU CSR 读地址（低 12 位有效）
    input  logic [`CSR_READ_SEL_WIDTH-1:0] rsel_i,          // 预译码 CSR 读选择编码
    input  logic [`BUS_ADDR_WIDTH-1:0]     waddr_i,         // EXU CSR 写地址（低 12 位有效）
    input  logic [`REG_DATA_WIDTH-1:0]     data_i,          // EXU CSR 写数据

    // 来自 CLINT 的异常处理 CSR 写端口（CLINT 仅写 mepc/mstatus/mtval/mcause）
    input  logic                           clint_we_i,      // CLINT CSR 写使能
    input  logic [`BUS_ADDR_WIDTH-1:0]     clint_raddr_i,   // CLINT CSR 读地址（保留接口，当前未使用）
    input  logic [`BUS_ADDR_WIDTH-1:0]     clint_waddr_i,   // CLINT CSR 写地址（低 12 位有效）
    input  logic [`REG_DATA_WIDTH-1:0]     clint_data_i,    // CLINT CSR 写数据

    input  logic                           inst_valid_i,    // 指令退休有效脉冲（驱动 minstret 递增）

    // 输出到 CLINT 的 CSR 状态直连端口
    output logic [`REG_DATA_WIDTH-1:0]     clint_data_o,    // CLINT CSR 读数据（CLINT 直读专用端口，恒为 0）
    output logic [`REG_DATA_WIDTH-1:0]     clint_csr_mtvec, // mtvec 异常向量基址
    output logic [`REG_DATA_WIDTH-1:0]     clint_csr_mepc,  // mepc 异常返回地址
    output logic [`REG_DATA_WIDTH-1:0]     clint_csr_mstatus, // mstatus 机器状态寄存器
    output logic [`REG_DATA_WIDTH-1:0]     clint_csr_mie,   // mie 中断使能寄存器

    // 输出到 EXU 的 CSR 读数据
    output logic [`REG_DATA_WIDTH-1:0]     data_o           // EXU CSR 读数据（含同拍及上一拍写前递）
);

    // ------------------------------------------------------------------------
    // 1. 内部寄存器声明（保留仿真探针信号名：cycle/cycleh/mcycle/minstret 等）
    // ------------------------------------------------------------------------
    logic [`REG_DATA_WIDTH-1:0] mcycle;       // 周期计数器低位（RV64 下为全 64 位）
    logic [`REG_DATA_WIDTH-1:0] mcycleh;      // 周期计数器高位（仅 RV32 有效）
    logic [`REG_DATA_WIDTH-1:0] cycle;        // cycle 只读别名（仿真探针保留名）
    logic [`REG_DATA_WIDTH-1:0] cycleh;       // cycleh 只读别名（仿真探针保留名）
    logic [`REG_DATA_WIDTH-1:0] minstret;     // 退休指令计数器低位
    logic [`REG_DATA_WIDTH-1:0] minstreth;    // 退休指令计数器高位（仅 RV32 有效）
    logic [`REG_DATA_WIDTH-1:0] time_val;     // time 别名（复用 mcycle）
    logic [`REG_DATA_WIDTH-1:0] timeh_val;    // timeh 别名（复用 mcycleh）

    logic [`REG_DATA_WIDTH-1:0] mtvec;        // 异常入口地址寄存器
    logic [`REG_DATA_WIDTH-1:0] mcause;       // 异常原因寄存器
    logic [`REG_DATA_WIDTH-1:0] mepc;         // 异常程序计数器
    logic [`REG_DATA_WIDTH-1:0] mie;          // 机器中断使能寄存器
    logic [`REG_DATA_WIDTH-1:0] mstatus;      // 机器状态寄存器
    logic [`REG_DATA_WIDTH-1:0] mscratch;     // 机器临时寄存器
    logic [`REG_DATA_WIDTH-1:0] mtval;        // 异常附加值寄存器
    logic [`REG_DATA_WIDTH-1:0] medeleg;      // 异常委托寄存器（仅 S 模式启用）
    logic [`REG_DATA_WIDTH-1:0] mideleg;      // 中断委托寄存器（仅 S 模式启用）

    logic [2:0]                 mcounteren_bits;     // mcounteren 有效位 [2:0]
    logic [2:0]                 mcountinhibit_bits;  // mcountinhibit 有效位 [2:0]

    // 只读常量 CSR
    localparam logic [`REG_DATA_WIDTH-1:0] MISA_VAL = {
        `MISA_MXL,
        {(`REG_DATA_WIDTH - 28){1'b0}},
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
    };

    logic [`REG_DATA_WIDTH-1:0] mcounteren;
    logic [`REG_DATA_WIDTH-1:0] mcountinhibit;
    assign mcounteren    = {{(`REG_DATA_WIDTH - 3){1'b0}}, mcounteren_bits};
    assign mcountinhibit = {{(`REG_DATA_WIDTH - 3){1'b0}}, mcountinhibit_bits};

    // 截断为 12 位标准 CSR 地址，消除高位未使用比较逻辑
    logic [`CSR_ADDR_WIDTH-1:0] exu_raddr;
    logic [`CSR_ADDR_WIDTH-1:0] exu_waddr;
    logic [`CSR_ADDR_WIDTH-1:0] clint_waddr;
    assign exu_raddr   = raddr_i[`CSR_ADDR_WIDTH-1:0];
    assign exu_waddr   = waddr_i[`CSR_ADDR_WIDTH-1:0];
    assign clint_waddr = clint_waddr_i[`CSR_ADDR_WIDTH-1:0];

    // 显式吸收保留未用的高位地址与 CLINT 读地址，避免 lint 警告
    logic unused_csr_addr_bits;
    assign unused_csr_addr_bits = (^raddr_i[`BUS_ADDR_WIDTH-1:`CSR_ADDR_WIDTH]) ^
                                  (^waddr_i[`BUS_ADDR_WIDTH-1:`CSR_ADDR_WIDTH]) ^
                                  (^clint_waddr_i[`BUS_ADDR_WIDTH-1:`CSR_ADDR_WIDTH]) ^
                                  (^clint_raddr_i);

    // ------------------------------------------------------------------------
    // 2. mstatus.MPP 规范化与有效写前递判断
    // ------------------------------------------------------------------------
    // 本核仅实现 M 模式时，MPP[12:11] 强制规范化为 2'b11
    function automatic logic [`REG_DATA_WIDTH-1:0] normalize_mstatus_mpp(
        input logic [`REG_DATA_WIDTH-1:0] value
    );
        logic [`REG_DATA_WIDTH-1:0] norm_val;
        begin
            norm_val = value;
            if (!`MISA_S_SUPPORT && !`MISA_U_SUPPORT) begin
                norm_val[12:11] = 2'b11;
            end
            normalize_mstatus_mpp = norm_val;
        end
    endfunction

    logic exu_we_active;
    logic clint_we_active;
    assign exu_we_active   = (we_i == `WriteEnable);
    assign clint_we_active = (clint_we_i == `WriteEnable);

    // 单地址写命中译码（EXU 端口）
    logic exu_wr_mcycle;
    logic exu_wr_mcycleh;
    logic exu_wr_minstret;
    logic exu_wr_minstreth;
    logic exu_wr_mtvec;
    logic exu_wr_mcause;
    logic exu_wr_mepc;
    logic exu_wr_mie;
    logic exu_wr_mstatus;
    logic exu_wr_mscratch;
    logic exu_wr_mtval;
    logic exu_wr_mcountinhibit;
    logic exu_wr_medeleg;
    logic exu_wr_mideleg;
    logic exu_wr_mcounteren;

    assign exu_wr_mcycle        = exu_we_active && (exu_waddr == `CSR_MCYCLE);
    assign exu_wr_mcycleh       = !ENABLE_RV64 && exu_we_active && (exu_waddr == `CSR_MCYCLEH);
    assign exu_wr_minstret      = exu_we_active && (exu_waddr == `CSR_MINSTRET);
    assign exu_wr_minstreth     = !ENABLE_RV64 && exu_we_active && (exu_waddr == `CSR_MINSTRETH);
    assign exu_wr_mtvec         = exu_we_active && (exu_waddr == `CSR_MTVEC);
    assign exu_wr_mcause        = exu_we_active && (exu_waddr == `CSR_MCAUSE);
    assign exu_wr_mepc          = exu_we_active && (exu_waddr == `CSR_MEPC);
    assign exu_wr_mie           = exu_we_active && (exu_waddr == `CSR_MIE);
    assign exu_wr_mstatus       = exu_we_active && (exu_waddr == `CSR_MSTATUS);
    assign exu_wr_mscratch      = exu_we_active && (exu_waddr == `CSR_MSCRATCH);
    assign exu_wr_mtval         = exu_we_active && (exu_waddr == `CSR_MTVAL);
    assign exu_wr_mcountinhibit = exu_we_active && (exu_waddr == `CSR_MCOUNTINHIBIT);
    assign exu_wr_medeleg       = `MISA_S_SUPPORT && exu_we_active && (exu_waddr == `CSR_MEDELEG);
    assign exu_wr_mideleg       = `MISA_S_SUPPORT && exu_we_active && (exu_waddr == `CSR_MIDELEG);
    assign exu_wr_mcounteren    = (`MISA_S_SUPPORT || `MISA_U_SUPPORT) && exu_we_active &&
                                  (exu_waddr == `CSR_MCOUNTEREN);

    // CLINT 写译码收窄至实际使用的 4 个异常寄存器：mepc / mstatus / mtval / mcause
    logic clint_wr_mepc;
    logic clint_wr_mstatus;
    logic clint_wr_mtval;
    logic clint_wr_mcause;

    assign clint_wr_mepc    = clint_we_active && (clint_waddr == `CSR_MEPC);
    assign clint_wr_mstatus = clint_we_active && (clint_waddr == `CSR_MSTATUS);
    assign clint_wr_mtval   = clint_we_active && (clint_waddr == `CSR_MTVAL);
    assign clint_wr_mcause  = clint_we_active && (clint_waddr == `CSR_MCAUSE);

    logic [`REG_DATA_WIDTH-1:0] csr_exu_write_data;
    logic [`REG_DATA_WIDTH-1:0] csr_clint_write_data;
    assign csr_exu_write_data   = exu_wr_mstatus   ? normalize_mstatus_mpp(data_i)       : data_i;
    assign csr_clint_write_data = clint_wr_mstatus ? normalize_mstatus_mpp(clint_data_i) : clint_data_i;

    // 仅当写入目标为本模块实际实现的寄存器时才允许前递
    logic csr_exu_write_accepted;
    logic csr_clint_write_accepted;
    assign csr_exu_write_accepted =
        exu_wr_mcycle | exu_wr_mcycleh | exu_wr_minstret | exu_wr_minstreth |
        exu_wr_mtvec  | exu_wr_mcause  | exu_wr_mepc     | exu_wr_mie       |
        exu_wr_mstatus | exu_wr_mscratch | exu_wr_mtval  | exu_wr_mcountinhibit |
        exu_wr_medeleg | exu_wr_mideleg  | exu_wr_mcounteren;

    assign csr_clint_write_accepted =
        clint_wr_mepc | clint_wr_mstatus | clint_wr_mtval | clint_wr_mcause;

    // ------------------------------------------------------------------------
    // 3. 上一拍 EXU 写回历史寄存器（地址收窄为 12 位，供背靠背 CSR 读前递）
    // ------------------------------------------------------------------------
    logic                       csr_wb_history_valid;
    logic [`CSR_ADDR_WIDTH-1:0] csr_wb_history_addr;
    logic [`REG_DATA_WIDTH-1:0] csr_wb_history_data;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            csr_wb_history_valid <= 1'b0;
            csr_wb_history_addr  <= {`CSR_ADDR_WIDTH{1'b0}};
            csr_wb_history_data  <= `ZeroWord;
        end else begin
            csr_wb_history_valid <= csr_exu_write_accepted;
            if (csr_exu_write_accepted) begin
                csr_wb_history_addr <= exu_waddr;
                csr_wb_history_data <= csr_exu_write_data;
            end
        end
    end

    // ------------------------------------------------------------------------
    // 4. 性能计数器（mcycle / minstret，高 32 位采用单加法器保留溢出语义）
    // ------------------------------------------------------------------------
    logic inhibit_cy;
    logic inhibit_ir;
    assign inhibit_cy = mcountinhibit_bits[0];  // CY 位：禁止 mcycle 递增
    assign inhibit_ir = mcountinhibit_bits[2];  // IR 位：禁止 minstret 递增

    // CLINT 直连状态输出
    assign clint_csr_mtvec   = mtvec;
    assign clint_csr_mepc    = mepc;
    assign clint_csr_mstatus = mstatus;
    assign clint_csr_mie     = mie;

    // mcycle 低位更新与溢出检测
    logic                       mcycle_carry;
    logic [`REG_DATA_WIDTH-1:0] mcycle_next;
    assign mcycle_carry = (&mcycle);
    assign mcycle_next  = exu_wr_mcycle ? data_i :
                          (inhibit_cy   ? mcycle : (mcycle + {{(`REG_DATA_WIDTH - 1){1'b0}}, 1'b1}));

    // minstret 低位更新与溢出检测（保留 instret_overflow 语义）
    logic                       minstret_carry;
    logic [`REG_DATA_WIDTH-1:0] minstret_next;
    assign minstret_carry = inst_valid_i && (&minstret);
    assign minstret_next  = exu_wr_minstret ? data_i :
                            ((inst_valid_i && !inhibit_ir) ?
                                (minstret + {{(`REG_DATA_WIDTH - 1){1'b0}}, 1'b1}) : minstret);

    // 周期与退休指令低位触发器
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

    // 高 32 位计数器按 RV32/RV64 隔离生成：RV32 仅各用 1 个加法器并让 time/timeh 复用 mcycle/mcycleh
    generate
        if (ENABLE_RV64) begin : gen_rv64_counter_alias
            assign mcycleh   = `ZeroWord;
            assign minstreth = `ZeroWord;
            assign time_val  = mcycle;
            assign timeh_val = `ZeroWord;
        end else begin : gen_rv32_counter_high
            logic                       mcycleh_inc;
            logic [`REG_DATA_WIDTH-1:0] mcycleh_base;
            logic [`REG_DATA_WIDTH-1:0] mcycleh_next;

            assign mcycleh_inc  = mcycle_carry && !inhibit_cy;
            assign mcycleh_base = exu_wr_mcycleh ? data_i : mcycleh;
            assign mcycleh_next = mcycleh_inc ?
                (mcycleh_base + {{(`REG_DATA_WIDTH - 1){1'b0}}, 1'b1}) : mcycleh_base;

            logic                       instret_overflow;
            logic [`REG_DATA_WIDTH-1:0] minstreth_base;
            logic [`REG_DATA_WIDTH-1:0] minstreth_next;

            assign instret_overflow = minstret_carry && !inhibit_ir;
            assign minstreth_base   = exu_wr_minstreth ? data_i : minstreth;
            assign minstreth_next   = instret_overflow ?
                (minstreth_base + {{(`REG_DATA_WIDTH - 1){1'b0}}, 1'b1}) : minstreth_base;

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

            // RV32 下 time/timeh 直接复用 mcycle/mcycleh，节省独立 64 位计数器面积
            assign time_val  = mcycle;
            assign timeh_val = mcycleh;
        end
    endgenerate

    assign cycle  = mcycle;
    assign cycleh = mcycleh;

    // ------------------------------------------------------------------------
    // 5. 机器模式 CSR 写使能与触发器（EXU 写优先于 CLINT 写）
    // ------------------------------------------------------------------------
    logic                       mcause_we;
    logic [`REG_DATA_WIDTH-1:0] mcause_next;
    logic                       mepc_we;
    logic [`REG_DATA_WIDTH-1:0] mepc_next;
    logic                       mstatus_we;
    logic [`REG_DATA_WIDTH-1:0] mstatus_next;
    logic                       mtval_we;
    logic [`REG_DATA_WIDTH-1:0] mtval_next;

    assign mcause_we    = exu_wr_mcause  || clint_wr_mcause;
    assign mcause_next  = exu_wr_mcause  ? data_i : clint_data_i;

    assign mepc_we      = exu_wr_mepc    || clint_wr_mepc;
    assign mepc_next    = exu_wr_mepc    ? data_i : clint_data_i;

    assign mstatus_we   = exu_wr_mstatus || clint_wr_mstatus;
    assign mstatus_next = exu_wr_mstatus ? csr_exu_write_data : csr_clint_write_data;

    assign mtval_we     = exu_wr_mtval   || clint_wr_mtval;
    assign mtval_next   = exu_wr_mtval   ? data_i : clint_data_i;

    gnrl_dfflr #(
        .DW(`REG_DATA_WIDTH)
    ) mtvec_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (exu_wr_mtvec),
        .dnxt (data_i),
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
        .lden (exu_wr_mie),
        .dnxt (data_i),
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
        .lden (exu_wr_mscratch),
        .dnxt (data_i),
        .qout (mscratch)
    );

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
        if (`MISA_S_SUPPORT) begin : gen_deleg_csr
            gnrl_dfflr #(
                .DW(`REG_DATA_WIDTH)
            ) medeleg_dfflr (
                .clk  (clk),
                .rst_n(rst_n),
                .lden (exu_wr_medeleg),
                .dnxt (data_i),
                .qout (medeleg)
            );

            gnrl_dfflr #(
                .DW(`REG_DATA_WIDTH)
            ) mideleg_dfflr (
                .clk  (clk),
                .rst_n(rst_n),
                .lden (exu_wr_mideleg),
                .dnxt (data_i),
                .qout (mideleg)
            );
        end else begin : gen_no_deleg_csr
            assign medeleg = `ZeroWord;
            assign mideleg = `ZeroWord;
        end
    endgenerate

    generate
        if (`MISA_S_SUPPORT || `MISA_U_SUPPORT) begin : gen_counteren_csr
            gnrl_dfflr #(
                .DW(3)
            ) mcounteren_dfflr (
                .clk  (clk),
                .rst_n(rst_n),
                .lden (exu_wr_mcounteren),
                .dnxt (data_i[2:0]),
                .qout (mcounteren_bits)
            );
        end else begin : gen_no_counteren_csr
            assign mcounteren_bits = 3'b0;
        end
    endgenerate

    gnrl_dfflr #(
        .DW(3)
    ) mcountinhibit_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (exu_wr_mcountinhibit),
        .dnxt (data_i[2:0]),
        .qout (mcountinhibit_bits)
    );

    // ------------------------------------------------------------------------
    // 6. 扁平化 CSR 读多路选择器与写前递输出
    // ------------------------------------------------------------------------
    logic [`REG_DATA_WIDTH-1:0] csr_mcycleh_rdata;
    logic [`REG_DATA_WIDTH-1:0] csr_minstreth_rdata;

    generate
        if (ENABLE_RV64) begin : gen_rv64_high_counter_reads
            assign csr_mcycleh_rdata   = `ZeroWord;
            assign csr_minstreth_rdata = `ZeroWord;
        end else begin : gen_rv32_high_counter_reads
            assign csr_mcycleh_rdata   = mcycleh;
            assign csr_minstreth_rdata = minstreth;
        end
    endgenerate

    logic [`REG_DATA_WIDTH-1:0] csr_reg_rdata;

    generate
        if (`ENABLE_CSR_READ_PREDECODE) begin : gen_predecoded_exu_csr_read
            // 预译码读选择：合并复用相同源寄存器的别名分支以缩小多路器面积
            always_comb begin
                case (rsel_i)
                    `CSR_READ_MCYCLE,
                    `CSR_READ_CYCLE,
                    `CSR_READ_TIME:          csr_reg_rdata = mcycle;
                    `CSR_READ_MCYCLEH,
                    `CSR_READ_CYCLEH,
                    `CSR_READ_TIMEH:         csr_reg_rdata = csr_mcycleh_rdata;
                    `CSR_READ_MINSTRET:      csr_reg_rdata = minstret;
                    `CSR_READ_MINSTRETH:     csr_reg_rdata = csr_minstreth_rdata;
                    `CSR_READ_MTVEC:         csr_reg_rdata = mtvec;
                    `CSR_READ_MCAUSE:        csr_reg_rdata = mcause;
                    `CSR_READ_MEPC:          csr_reg_rdata = mepc;
                    `CSR_READ_MIE:           csr_reg_rdata = mie;
                    `CSR_READ_MSTATUS:       csr_reg_rdata = mstatus;
                    `CSR_READ_MSCRATCH:      csr_reg_rdata = mscratch;
                    `CSR_READ_MISA:          csr_reg_rdata = MISA_VAL;
                    `CSR_READ_MEDELEG:       csr_reg_rdata = medeleg;
                    `CSR_READ_MIDELEG:       csr_reg_rdata = mideleg;
                    `CSR_READ_MTVAL:         csr_reg_rdata = mtval;
                    `CSR_READ_MCOUNTEREN:    csr_reg_rdata = mcounteren;
                    `CSR_READ_MCOUNTINHIBIT: csr_reg_rdata = mcountinhibit;
                    default:                 csr_reg_rdata = `ZeroWord;
                endcase
            end
        end else begin : gen_address_exu_csr_read
            // 地址直接译码读选择：合并别名分支，常量零寄存器归入 default
            always_comb begin
                case (exu_raddr)
                    `CSR_MCYCLE,
                    `CSR_CYCLE,
                    `CSR_TIME:          csr_reg_rdata = mcycle;
                    `CSR_MCYCLEH,
                    `CSR_CYCLEH,
                    `CSR_TIMEH:         csr_reg_rdata = csr_mcycleh_rdata;
                    `CSR_MINSTRET:      csr_reg_rdata = minstret;
                    `CSR_MINSTRETH:     csr_reg_rdata = csr_minstreth_rdata;
                    `CSR_MTVEC:         csr_reg_rdata = mtvec;
                    `CSR_MCAUSE:        csr_reg_rdata = mcause;
                    `CSR_MEPC:          csr_reg_rdata = mepc;
                    `CSR_MIE:           csr_reg_rdata = mie;
                    `CSR_MSTATUS:       csr_reg_rdata = mstatus;
                    `CSR_MSCRATCH:      csr_reg_rdata = mscratch;
                    `CSR_MISA:          csr_reg_rdata = MISA_VAL;
                    `CSR_MEDELEG:       csr_reg_rdata = medeleg;
                    `CSR_MIDELEG:       csr_reg_rdata = mideleg;
                    `CSR_MTVAL:         csr_reg_rdata = mtval;
                    `CSR_MCOUNTEREN:    csr_reg_rdata = mcounteren;
                    `CSR_MCOUNTINHIBIT: csr_reg_rdata = mcountinhibit;
                    default:            csr_reg_rdata = `ZeroWord;
                endcase
            end
        end
    endgenerate

    // 前递优先级：EXU 同拍写 > CLINT 同拍写 > 上一拍 EXU 写历史 > CSR 寄存器值
    logic csr_live_write_match;
    logic csr_live_clint_write_match;
    logic csr_history_write_match;

    assign csr_live_write_match       = csr_exu_write_accepted   && (exu_waddr == exu_raddr);
    assign csr_live_clint_write_match = csr_clint_write_accepted && (clint_waddr == exu_raddr);
    assign csr_history_write_match    = csr_wb_history_valid     && (csr_wb_history_addr == exu_raddr);

    always_comb begin
        if (csr_live_write_match) begin
            data_o = csr_exu_write_data;
        end else if (csr_live_clint_write_match) begin
            data_o = csr_clint_write_data;
        end else if (csr_history_write_match) begin
            data_o = csr_wb_history_data;
        end else begin
            data_o = csr_reg_rdata;
        end
    end

    // CLINT 通过专用直连口读取 mtvec/mepc/mstatus/mie，无需冗余的 25 选 1 读多路器
    assign clint_data_o = `ZeroWord;

endmodule
