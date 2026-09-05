`define verilator5
`define DISABLE_TIMEOUT
`timescale 1 ns / 1 ps

`include "defines.svh"

`ifdef JTAGVPI
`define NO_TIMEOUT
`endif

// 宏定义控制寄存器调试输出
// `define DEBUG_DISPLAY_REGS 1
// `define ENABLE_IRQ_MONITOR // 启用中断请求信号变化监控。
// `define ENABLE_EXT_IRQ_MONITOR // 启用外部中断源信号变化监控。
`define ENABLE_DUMP_EN
// 该地址用于监控程序是否写入完成状态。
`ifdef ENABLE_PC_WRITE_TOHOST
`define PC_WRITE_TOHOST (`HAS_C ? `INST_ADDR_WIDTH'h8000_0032 : `INST_ADDR_WIDTH'h8000_0040)
`endif

`define ITCM alkaid_soc_top_0.u_imem.ram_inst
`define DTCM alkaid_soc_top_0.u_dmem.ram_inst

`define inst_commit_valid alkaid_soc_top_0.u_core.u_wbu.commit_valid_o
`define inst_commit_id alkaid_soc_top_0.u_core.u_wbu.commit_id_o
`define inst_wb_data alkaid_soc_top_0.u_core.u_wbu.reg_wdata_o
`define inst_wb_waddr alkaid_soc_top_0.u_core.u_wbu.reg_waddr_o
`define inst_wb_we alkaid_soc_top_0.u_core.u_wbu.reg_we_o
`define inst_fifo commit_probe_fifo

// 该设置用于控制波形输出的有效时间范围。
parameter DUMP_START_CYCLE = 133262798;
parameter DUMP_END_CYCLE = 136262728;  // 可根据需要修改，默认最大32位无符号数

module wbu_perf_probe (
    input wire clk,
    input wire rst_n
);
    reg [31:0] perf_mul_alu_conflict;
    reg [31:0] perf_mul_lsu_conflict;
    reg [31:0] perf_mul_fifo_push;
    reg [31:0] perf_alu_fifo_push;
    reg [31:0] perf_mul_write;
    reg [31:0] perf_alu_write;
    wire [31:0] perf_commit2 = 32'd0;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_mul_alu_conflict <= 32'b0;
            perf_mul_lsu_conflict <= 32'b0;
            perf_mul_fifo_push    <= 32'b0;
            perf_alu_fifo_push    <= 32'b0;
            perf_mul_write        <= 32'b0;
            perf_alu_write        <= 32'b0;
        end else begin
            // 当前写回单元将这些信号保存在配置专用的生成块中。
            // 计数器继续使用原有记录格式，但不引用不同配置间不稳定的内部层级。
        end
    end
endmodule

bind wbu wbu_perf_probe u_wbu_perf_probe (.*);

module exu_mul_perf_probe (
    input wire clk,
    input wire rst_n,
    input wire is_mul_op,
    input wire mul_valid_in,
    input wire ctrl_ready,
    input wire mul_valid,
    input wire ctrl_stall,
    input wire buffer_write_en
);
    reg [31:0] perf_req_mul;
    reg [31:0] perf_accept;
    reg [31:0] perf_back_to_back_accept;
    reg [31:0] perf_result_valid;
    reg [31:0] perf_wb_stall;
    reg [31:0] perf_buffer_write;
    reg        perf_prev_accept;

    wire perf_accept_now = mul_valid_in && ctrl_ready;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_req_mul             <= 32'b0;
            perf_accept              <= 32'b0;
            perf_back_to_back_accept <= 32'b0;
            perf_result_valid        <= 32'b0;
            perf_wb_stall            <= 32'b0;
            perf_buffer_write        <= 32'b0;
            perf_prev_accept         <= 1'b0;
        end else begin
            if (is_mul_op) begin
                perf_req_mul <= perf_req_mul + 1'b1;
            end
            if (perf_accept_now) begin
                perf_accept <= perf_accept + 1'b1;
                if (perf_prev_accept) begin
                    perf_back_to_back_accept <= perf_back_to_back_accept + 1'b1;
                end
            end
            if (mul_valid) begin
                perf_result_valid <= perf_result_valid + 1'b1;
            end
            if (ctrl_stall) begin
                perf_wb_stall <= perf_wb_stall + 1'b1;
            end
            if (buffer_write_en) begin
                perf_buffer_write <= perf_buffer_write + 1'b1;
            end
            perf_prev_accept <= perf_accept_now;
        end
    end
endmodule

bind exu_mul exu_mul_perf_probe u_exu_mul_perf_probe (.*);

module exu_lsu_perf_probe #(
    parameter C_M_AXI_ADDR_WIDTH = 32,
    parameter C_M_AXI_DATA_WIDTH = 32,
    parameter FIFO_DEPTH = 4,
    parameter BUS_BYTES = C_M_AXI_DATA_WIDTH / 8,
    parameter BUS_BYTE_IDX_WIDTH = $clog2(BUS_BYTES),
    parameter FIFO_PTR_WIDTH = $clog2(FIFO_DEPTH),
    parameter FIFO_CNT_WIDTH = $clog2(FIFO_DEPTH + 1)
) (
    input wire clk,
    input wire rst_n,
    input wire read_req_valid,
    input wire [C_M_AXI_ADDR_WIDTH-1:0] effective_mem_addr_i,
    input wire [BUS_BYTE_IDX_WIDTH-1:0] mem_addr_index,
    input wire [`REG_ADDR_WIDTH-1:0] effective_rd_addr_i,
    input wire [`COMMIT_ID_WIDTH-1:0] effective_commit_id_i,
    input wire [2:0] effective_load_type_i,
    input wire [FIFO_PTR_WIDTH-1:0] read_fifo_wr_ptr,
    input wire [FIFO_PTR_WIDTH-1:0] read_fifo_rd_ptr,
    input wire [FIFO_CNT_WIDTH-1:0] read_fifo_count,
    input wire queued_read_response,
    input wire [BUS_BYTE_IDX_WIDTH-1:0] curr_mem_addr_index,
    input wire [`REG_ADDR_WIDTH-1:0] curr_rd_addr,
    input wire [`COMMIT_ID_WIDTH-1:0] curr_commit_id,
    input wire [2:0] curr_load_type,
    input wire [C_M_AXI_DATA_WIDTH-1:0] M_AXI_RDATA,
    input wire [`REG_DATA_WIDTH-1:0] current_reg_wdata,
    input wire read_fifo_full,
    input wire read_after_write_clear,
    input wire write_resp_pending,
    input wire write_fifo_empty,
    input wire M_AXI_ARVALID,
    input wire M_AXI_ARREADY,
    input wire write_resp_fire,
    input wire write_addr_fire
);
    reg lsu_dbg;
    reg [31:0] perf_cycle;
    reg [31:0] perf_read_req_cycle;
    reg [31:0] perf_read_req_block_store;
    reg [31:0] perf_read_req_block_read_full;
    reg [31:0] perf_read_req_wait_ready;
    reg [31:0] perf_read_latency_1;
    reg [31:0] perf_read_latency_2;
    reg [31:0] perf_read_latency_3;
    reg [31:0] perf_read_latency_4;
    reg [31:0] perf_read_latency_5p;
    reg [31:0] perf_write_resp_pending_cycle;
    reg [31:0] perf_write_fifo_nonempty_cycle;
    reg [31:0] perf_read_block_store_same_word;
    reg [31:0] perf_read_block_store_diff_word;
    reg [31:0] perf_store_pending_overflow;
    reg [31:0] perf_read_issue_cycle[0:FIFO_DEPTH-1];
    reg perf_store_pending_valid[0:15];
    reg [C_M_AXI_ADDR_WIDTH-1:0] perf_store_pending_addr[0:15];
    reg [3:0] perf_store_pending_wr_ptr;
    reg [3:0] perf_store_pending_rd_ptr;
    logic perf_pending_store_same_word;
    wire [31:0] perf_read_latency_now =
        perf_cycle - perf_read_issue_cycle[read_fifo_rd_ptr];

    always_comb begin
        perf_pending_store_same_word = 1'b0;
        for (int perf_store_i = 0; perf_store_i < 16; perf_store_i++) begin
            if (perf_store_pending_valid[perf_store_i] &&
                (perf_store_pending_addr[perf_store_i]
                 [C_M_AXI_ADDR_WIDTH-1:BUS_BYTE_IDX_WIDTH] ==
                 effective_mem_addr_i[C_M_AXI_ADDR_WIDTH-1:BUS_BYTE_IDX_WIDTH])) begin
                perf_pending_store_same_word = 1'b1;
            end
        end
    end

    initial lsu_dbg = $test$plusargs("lsu_dbg");

    always_ff @(posedge clk) begin
        if (lsu_dbg && read_req_valid && M_AXI_ARVALID && M_AXI_ARREADY) begin
            $display("LSU_DBG AR  t=%0t addr=0x%08x idx=%0d rd=x%0d cid=%0d load_type=%0d fifo_wr=%0d fifo_rd=%0d fifo_cnt=%0d",
                     $time, effective_mem_addr_i, mem_addr_index, effective_rd_addr_i,
                     effective_commit_id_i, effective_load_type_i, read_fifo_wr_ptr,
                     read_fifo_rd_ptr, read_fifo_count);
        end
        if (lsu_dbg && queued_read_response) begin
            $display("LSU_DBG R   t=%0t idx=%0d rd=x%0d cid=%0d load_type=%0d rdata=0x%08x reg=0x%08x fifo_wr=%0d fifo_rd=%0d fifo_cnt=%0d",
                     $time, curr_mem_addr_index, curr_rd_addr, curr_commit_id,
                     curr_load_type, M_AXI_RDATA, current_reg_wdata,
                     read_fifo_wr_ptr, read_fifo_rd_ptr, read_fifo_count);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_cycle <= 32'd0;
            perf_read_req_cycle <= 32'd0;
            perf_read_req_block_store <= 32'd0;
            perf_read_req_block_read_full <= 32'd0;
            perf_read_req_wait_ready <= 32'd0;
            perf_read_latency_1 <= 32'd0;
            perf_read_latency_2 <= 32'd0;
            perf_read_latency_3 <= 32'd0;
            perf_read_latency_4 <= 32'd0;
            perf_read_latency_5p <= 32'd0;
            perf_write_resp_pending_cycle <= 32'd0;
            perf_write_fifo_nonempty_cycle <= 32'd0;
            perf_read_block_store_same_word <= 32'd0;
            perf_read_block_store_diff_word <= 32'd0;
            perf_store_pending_overflow <= 32'd0;
            perf_store_pending_wr_ptr <= 4'd0;
            perf_store_pending_rd_ptr <= 4'd0;
            for (int perf_i = 0; perf_i < FIFO_DEPTH; perf_i++) begin
                perf_read_issue_cycle[perf_i] <= 32'd0;
            end
            for (int perf_store_i = 0; perf_store_i < 16; perf_store_i++) begin
                perf_store_pending_valid[perf_store_i] <= 1'b0;
                perf_store_pending_addr[perf_store_i] <= {C_M_AXI_ADDR_WIDTH{1'b0}};
            end
        end else begin
            perf_cycle <= perf_cycle + 32'd1;
            if (read_req_valid) begin
                perf_read_req_cycle <= perf_read_req_cycle + 32'd1;
                if (read_fifo_full) begin
                    perf_read_req_block_read_full <=
                        perf_read_req_block_read_full + 32'd1;
                end
                if (!read_after_write_clear) begin
                    perf_read_req_block_store <=
                        perf_read_req_block_store + 32'd1;
                    if (perf_pending_store_same_word) begin
                        perf_read_block_store_same_word <=
                            perf_read_block_store_same_word + 32'd1;
                    end else begin
                        perf_read_block_store_diff_word <=
                            perf_read_block_store_diff_word + 32'd1;
                    end
                end
                if (M_AXI_ARVALID && !M_AXI_ARREADY) begin
                    perf_read_req_wait_ready <=
                        perf_read_req_wait_ready + 32'd1;
                end
            end
            if (write_resp_pending) begin
                perf_write_resp_pending_cycle <=
                    perf_write_resp_pending_cycle + 32'd1;
            end
            if (!write_fifo_empty) begin
                perf_write_fifo_nonempty_cycle <=
                    perf_write_fifo_nonempty_cycle + 32'd1;
            end
            if (M_AXI_ARVALID && M_AXI_ARREADY) begin
                perf_read_issue_cycle[read_fifo_wr_ptr] <= perf_cycle;
            end
            if (queued_read_response) begin
                unique case (perf_read_latency_now)
                    32'd0, 32'd1: perf_read_latency_1 <= perf_read_latency_1 + 32'd1;
                    32'd2:       perf_read_latency_2 <= perf_read_latency_2 + 32'd1;
                    32'd3:       perf_read_latency_3 <= perf_read_latency_3 + 32'd1;
                    32'd4:       perf_read_latency_4 <= perf_read_latency_4 + 32'd1;
                    default:     perf_read_latency_5p <= perf_read_latency_5p + 32'd1;
                endcase
            end
            if (write_resp_fire) begin
                perf_store_pending_valid[perf_store_pending_rd_ptr] <= 1'b0;
                perf_store_pending_rd_ptr <= perf_store_pending_rd_ptr + 4'd1;
            end
            if (write_addr_fire) begin
                if (perf_store_pending_valid[perf_store_pending_wr_ptr]) begin
                    perf_store_pending_overflow <= perf_store_pending_overflow + 32'd1;
                end
                perf_store_pending_valid[perf_store_pending_wr_ptr] <= 1'b1;
                perf_store_pending_addr[perf_store_pending_wr_ptr] <= effective_mem_addr_i;
                perf_store_pending_wr_ptr <= perf_store_pending_wr_ptr + 4'd1;
            end
        end
    end
endmodule

bind exu_lsu exu_lsu_perf_probe #(
    .C_M_AXI_ADDR_WIDTH(C_M_AXI_ADDR_WIDTH),
    .C_M_AXI_DATA_WIDTH(C_M_AXI_DATA_WIDTH)
) u_exu_lsu_perf_probe (.*);


module tb_top (
    input clk,
    input rst_n,

    // 调试接口信号作为外部输入。
    input  tck_i,
    input  tms_i,
    input  tdi_i,
    output tdo_o,
    output dump_en, // 该输出用于控制波形记录。

    // 以下端口连接异步串行接口。
    output uart_tx,
    input  uart_rx
);

    function automatic [`REG_DATA_WIDTH-1:0] gpr_value(input integer idx);
        begin
            gpr_value = (idx == `ZeroReg) ? `ZeroWord :
                alkaid_soc_top_0.u_core.u_gpr.regs_rp1[idx];
        end
    endfunction

    // 通用寄存器访问 - 仅用于错误信息显示
    wire [`REG_DATA_WIDTH-1:0] x3 = gpr_value(3);
    // 添加通用寄存器监控 - 用于结果判断
    wire [`INST_ADDR_WIDTH-1:0] pc = alkaid_soc_top_0.u_core.u_dispatch.pipe_inst_addr_o;
    wire [`INST_ADDR_WIDTH-1:0] if_pc = alkaid_soc_top_0.u_core.u_ifu.u_ifu_ifetch.pc_o;
    wire [`INST_ADDR_WIDTH-1:0] if_inst_addr = alkaid_soc_top_0.u_core.u_ifu.inst_addr_o;
    wire [`INST_DATA_WIDTH-1:0] if_inst = alkaid_soc_top_0.u_core.u_ifu.inst_o;
    wire if_inst_valid = alkaid_soc_top_0.u_core.u_ifu.inst_valid_o;
    wire if_arvalid = alkaid_soc_top_0.u_core.M0_AXI_ARVALID;
    wire if_arready = alkaid_soc_top_0.u_core.M0_AXI_ARREADY;
    wire if_rvalid = alkaid_soc_top_0.u_core.M0_AXI_RVALID;
    wire if_rready = alkaid_soc_top_0.u_core.M0_AXI_RREADY;
    wire if_jump_flag = alkaid_soc_top_0.u_core.u_ifu.jump_flag;
    wire [`INST_ADDR_WIDTH-1:0] if_jump_addr = alkaid_soc_top_0.u_core.u_ifu.jump_addr;
    wire if_branch_taken = alkaid_soc_top_0.u_core.u_ifu.branch_taken;
    wire [`INST_ADDR_WIDTH-1:0] if_branch_addr = alkaid_soc_top_0.u_core.u_ifu.branch_addr;
    wire ctrl_jump_flag = alkaid_soc_top_0.u_core.ctrl_jump_flag_o;
    wire [`INST_ADDR_WIDTH-1:0] ctrl_jump_addr = alkaid_soc_top_0.u_core.ctrl_jump_addr_o;
    wire exu_req_bjp = alkaid_soc_top_0.u_core.u_exu.req_bjp_i;
    wire exu_bjp_jal = alkaid_soc_top_0.u_core.u_exu.bjp_op_jal_i;
    wire exu_bjp_jalr = alkaid_soc_top_0.u_core.u_exu.bjp_op_jalr_i;
    wire exu_bjp_beq = alkaid_soc_top_0.u_core.u_exu.bjp_op_beq_i;
    wire exu_bjp_bne = alkaid_soc_top_0.u_core.u_exu.bjp_op_bne_i;
    wire exu_bjp_blt = alkaid_soc_top_0.u_core.u_exu.bjp_op_blt_i;
    wire exu_bjp_bltu = alkaid_soc_top_0.u_core.u_exu.bjp_op_bltu_i;
    wire exu_bjp_bge = alkaid_soc_top_0.u_core.u_exu.bjp_op_bge_i;
    wire exu_bjp_bgeu = alkaid_soc_top_0.u_core.u_exu.bjp_op_bgeu_i;
    wire exu_bjp_pred = alkaid_soc_top_0.u_core.u_exu.is_pred_branch_i;
    wire exu_bjp_taken = alkaid_soc_top_0.u_core.u_exu.u_bru.branch_cond;
    wire exu_bjp_rollback = alkaid_soc_top_0.u_core.u_exu.u_bru.pred_rollback;
    wire exu_bjp_cond = exu_req_bjp && !exu_bjp_jal && !exu_bjp_jalr;
    wire exu_bjp_backward =
        alkaid_soc_top_0.u_core.u_exu.bjp_adder_result_i <
        (alkaid_soc_top_0.u_core.u_exu.inst_addr_i + `INST_ADDR_WIDTH'd4);
    wire [31:0] csr_cyclel = alkaid_soc_top_0.u_core.u_csr.cycle[31:0];
    wire [31:0] csr_cycleh = alkaid_soc_top_0.u_core.u_csr.cycleh[31:0];
    wire [31:0] csr_instret = alkaid_soc_top_0.u_core.u_csr.minstret[31:0];
    wire swi = alkaid_soc_top_0.u_clint.soft_irq;
    wire timer_irq = alkaid_soc_top_0.u_clint.timer_irq;
    wire [10:0] irq_sources = alkaid_soc_top_0.u_plic.irq_sources;  // 修改为11位
    wire irq_valid = alkaid_soc_top_0.u_plic.irq_valid;

    reg  [31:0] jyd_gpio0_in;
    reg  [31:0] jyd_gpio1_in;
    wire [31:0] jyd_gpio0_out;
    wire [31:0] jyd_gpio0_dir;
    wire [31:0] jyd_gpio1_out;
    wire [31:0] jyd_gpio1_dir;

    integer r;
    integer h;
    integer commit_probe_i;
    reg [8*300:1] testcase;
    integer dumpwave;
    reg [3:0] commit_hist_ptr;
    reg [`INST_ADDR_WIDTH-1:0] commit_pc_hist   [0:15];
    reg [`INST_DATA_WIDTH-1:0] commit_inst_hist [0:15];
    typedef struct packed {
        logic [`INST_ADDR_WIDTH-1:0] inst_addr;
        logic [`INST_DATA_WIDTH-1:0] inst;
    } commit_probe_entry_t;
    commit_probe_entry_t commit_probe_fifo [0:(1 << `COMMIT_ID_WIDTH)-1];
    wire commit_probe_alloc_valid =
        alkaid_soc_top_0.u_core.u_dispatch.wb_alloc_valid_o &&
        !alkaid_soc_top_0.u_core.u_dispatch.u_hdu.fifo_full_o;
    wire [`COMMIT_ID_WIDTH-1:0] commit_probe_alloc_id =
        alkaid_soc_top_0.u_core.u_dispatch.wb_alloc_commit_id_o;
    wire [`INST_ADDR_WIDTH-1:0] commit_probe_alloc_pc =
        alkaid_soc_top_0.u_core.u_dispatch.issue_dec_pc;
    wire [`INST_DATA_WIDTH-1:0] commit_probe_alloc_inst =
        alkaid_soc_top_0.u_core.u_dispatch.issue_inst;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (commit_probe_i = 0;
                 commit_probe_i < (1 << `COMMIT_ID_WIDTH);
                 commit_probe_i = commit_probe_i + 1) begin
                commit_probe_fifo[commit_probe_i].inst_addr <= {`INST_ADDR_WIDTH{1'b0}};
                commit_probe_fifo[commit_probe_i].inst <= {`INST_DATA_WIDTH{1'b0}};
            end
        end else if (commit_probe_alloc_valid) begin
            commit_probe_fifo[commit_probe_alloc_id].inst_addr <= commit_probe_alloc_pc;
            commit_probe_fifo[commit_probe_alloc_id].inst <= commit_probe_alloc_inst;
        end
    end

    // 计算指令紧耦合存储器和数据紧耦合存储器的深度与字节大小。
    localparam BUS_BYTES = `BUS_DATA_WIDTH / 8;
    localparam BUS_ADDR_OFFSET = $clog2(BUS_BYTES);
    localparam ITCM_DEPTH = (1 << (`ITCM_ADDR_WIDTH - BUS_ADDR_OFFSET));  // 该值表示指令紧耦合存储器包含的总线字数。
    localparam ITCM_BYTE_SIZE = ITCM_DEPTH * BUS_BYTES;  // 总字节数
    localparam DTCM_DEPTH = (1 << (`DTCM_ADDR_WIDTH - BUS_ADDR_OFFSET));  // 该值表示数据紧耦合存储器包含的总线字数。
    localparam DTCM_BYTE_SIZE = DTCM_DEPTH * BUS_BYTES;  // 总字节数

    // 创建与两类紧耦合存储器容量相同的临时字节数组。
    reg     [ 7:0] itcm_prog_mem                                             [0:ITCM_BYTE_SIZE-1];
    reg     [ 7:0] dtcm_prog_mem                                             [0:DTCM_BYTE_SIZE-1];
    integer        i;
    integer        j;

    wire    [63:0] cycle = {csr_cycleh, csr_cyclel};  // 合并周期计数控制和状态寄存器的高位与低位字段。
    wire    [31:0] current_cycle = csr_cyclel[31:0];
    wire    [31:0] current_cycleh = csr_cycleh[31:0];
    wire    [31:0] current_instructions = csr_instret[31:0];
    localparam [`INST_ADDR_WIDTH-1:0] PROGRAM_DONE_PC = `INST_ADDR_WIDTH'h8000_004c;
    real ipc;
    real coremark_score;
    reg [31:0] perf_bjp_total;
    reg [31:0] perf_bjp_cond;
    reg [31:0] perf_bjp_taken;
    reg [31:0] perf_bjp_pred;
    reg [31:0] perf_bjp_rollback;
    reg [31:0] perf_bjp_false_pos;
    reg [31:0] perf_bjp_false_neg;
    reg [31:0] perf_bjp_fwd_false_pos;
    reg [31:0] perf_bjp_fwd_false_neg;
    reg [31:0] perf_bjp_back_false_pos;
    reg [31:0] perf_bjp_back_false_neg;
    reg [31:0] perf_beq_false_pos;
    reg [31:0] perf_beq_false_neg;
    reg [31:0] perf_bne_false_pos;
    reg [31:0] perf_bne_false_neg;
    reg [31:0] perf_blt_false_pos;
    reg [31:0] perf_blt_false_neg;
    reg [31:0] perf_bltu_false_pos;
    reg [31:0] perf_bltu_false_neg;
    reg [31:0] perf_bge_false_pos;
    reg [31:0] perf_bge_false_neg;
    reg [31:0] perf_bgeu_false_pos;
    reg [31:0] perf_bgeu_false_neg;
    reg [31:0] perf_bjp_jal;
    reg [31:0] perf_bjp_jalr;
    reg [31:0] perf_bjp_fwd;
    reg [31:0] perf_bjp_fwd_taken;
    reg [31:0] perf_bjp_back;
    reg [31:0] perf_bjp_back_taken;
    reg [31:0] perf_beq_taken;
    reg [31:0] perf_bne_taken;
    reg [31:0] perf_blt_taken;
    reg [31:0] perf_bltu_taken;
    reg [31:0] perf_bge_taken;
    reg [31:0] perf_bgeu_taken;
    reg [31:0] perf_fwd_beq;
    reg [31:0] perf_fwd_beq_taken;
    reg [31:0] perf_fwd_bne;
    reg [31:0] perf_fwd_bne_taken;
    reg [31:0] perf_fwd_blt;
    reg [31:0] perf_fwd_blt_taken;
    reg [31:0] perf_fwd_bltu;
    reg [31:0] perf_fwd_bltu_taken;
    reg [31:0] perf_fwd_bge;
    reg [31:0] perf_fwd_bge_taken;
    reg [31:0] perf_fwd_bgeu;
    reg [31:0] perf_fwd_bgeu_taken;
    reg branch_dbg;
    reg branch_stats_live;
    reg [31:0] perf_ifu_ar_fire;
    reg [31:0] perf_ifu_r_fire;
    reg [31:0] perf_ifu_inst_valid;
    reg [31:0] perf_ifu_jump_flush;
    reg [31:0] perf_ifu_pc_stall;
    reg [31:0] perf_ifu_addr_full;
    reg [31:0] perf_ifu_req_full;
    reg [31:0] perf_ifu_inst_buffered;
    reg [31:0] perf_lsu_ar_fire;
    reg [31:0] perf_lsu_r_fire;
    reg [31:0] perf_lsu_aw_fire;
    reg [31:0] perf_lsu_w_fire;
    reg [31:0] perf_lsu_input_full;
    reg [31:0] perf_lsu_read_full;
    reg [31:0] perf_lsu_write_full;
    localparam [`INST_ADDR_WIDTH-1:0] COREMARK_TIMED_START_PC = `INST_ADDR_WIDTH'h8000_01bc;
    localparam [`INST_ADDR_WIDTH-1:0] COREMARK_TIMED_STOP_PC  = `INST_ADDR_WIDTH'h8000_0394;
    reg [`INST_ADDR_WIDTH-1:0] coremark_timed_start_pc;
    reg [`INST_ADDR_WIDTH-1:0] coremark_timed_stop_pc;
    reg coremark_finish_on_pc;
    reg coremark_metric_on_pc;
    reg coremark_metric_printed;
    reg timed_region_seen_start;
    reg timed_region_seen_stop;
    reg [31:0] timed_lsu_block_store_start;
    reg [31:0] timed_lsu_block_store_same_start;
    reg [31:0] timed_lsu_block_store_diff_start;
    reg [31:0] timed_lsu_latency_1_start;
    reg [31:0] timed_lsu_latency_2_start;
    reg [31:0] timed_lsu_latency_3_start;
    reg [31:0] timed_lsu_latency_4_start;
    reg [31:0] timed_lsu_latency_5p_start;
    reg [31:0] timed_bjp_total_start;
    reg [31:0] timed_bjp_cond_start;
    reg [31:0] timed_bjp_pred_start;
    reg [31:0] timed_bjp_rollback_start;
    reg [31:0] timed_bjp_false_pos_start;
    reg [31:0] timed_bjp_false_neg_start;
    reg [31:0] timed_lsu_block_store_stop;
    reg [31:0] timed_lsu_block_store_same_stop;
    reg [31:0] timed_lsu_block_store_diff_stop;
    reg [31:0] timed_lsu_latency_1_stop;
    reg [31:0] timed_lsu_latency_2_stop;
    reg [31:0] timed_lsu_latency_3_stop;
    reg [31:0] timed_lsu_latency_4_stop;
    reg [31:0] timed_lsu_latency_5p_stop;
    reg [31:0] timed_bjp_total_stop;
    reg [31:0] timed_bjp_cond_stop;
    reg [31:0] timed_bjp_pred_stop;
    reg [31:0] timed_bjp_rollback_stop;
    reg [31:0] timed_bjp_false_pos_stop;
    reg [31:0] timed_bjp_false_neg_stop;

    initial begin
        coremark_timed_start_pc = COREMARK_TIMED_START_PC;
        coremark_timed_stop_pc  = COREMARK_TIMED_STOP_PC;
        void'($value$plusargs("coremark_start_pc=%h", coremark_timed_start_pc));
        void'($value$plusargs("coremark_stop_pc=%h", coremark_timed_stop_pc));
        coremark_finish_on_pc = $test$plusargs("coremark_finish_on_pc");
        coremark_metric_on_pc = $test$plusargs("coremark_metric_on_pc");
        coremark_metric_printed = 1'b0;
        branch_dbg = $test$plusargs("branch_dbg");
        branch_stats_live = $test$plusargs("branch_stats_live");
    end

    task automatic capture_timed_region_start;
        begin
            timed_lsu_block_store_start <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_block_store;
            timed_lsu_block_store_same_start <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_block_store_same_word;
            timed_lsu_block_store_diff_start <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_block_store_diff_word;
            timed_lsu_latency_1_start <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_1;
            timed_lsu_latency_2_start <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_2;
            timed_lsu_latency_3_start <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_3;
            timed_lsu_latency_4_start <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_4;
            timed_lsu_latency_5p_start <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_5p;
            timed_bjp_total_start <= perf_bjp_total;
            timed_bjp_cond_start <= perf_bjp_cond;
            timed_bjp_pred_start <= perf_bjp_pred;
            timed_bjp_rollback_start <= perf_bjp_rollback;
            timed_bjp_false_pos_start <= perf_bjp_false_pos;
            timed_bjp_false_neg_start <= perf_bjp_false_neg;
        end
    endtask

    task automatic capture_timed_region_stop;
        begin
            timed_lsu_block_store_stop <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_block_store;
            timed_lsu_block_store_same_stop <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_block_store_same_word;
            timed_lsu_block_store_diff_stop <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_block_store_diff_word;
            timed_lsu_latency_1_stop <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_1;
            timed_lsu_latency_2_stop <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_2;
            timed_lsu_latency_3_stop <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_3;
            timed_lsu_latency_4_stop <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_4;
            timed_lsu_latency_5p_stop <= alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_5p;
            timed_bjp_total_stop <= perf_bjp_total;
            timed_bjp_cond_stop <= perf_bjp_cond;
            timed_bjp_pred_stop <= perf_bjp_pred;
            timed_bjp_rollback_stop <= perf_bjp_rollback;
            timed_bjp_false_pos_stop <= perf_bjp_false_pos;
            timed_bjp_false_neg_stop <= perf_bjp_false_neg;
        end
    endtask

    task automatic print_timed_branch_snapshot;
        reg [31:0] snap_total;
        reg [31:0] snap_cond;
        reg [31:0] snap_pred;
        reg [31:0] snap_rollback;
        reg [31:0] snap_false_pos;
        reg [31:0] snap_false_neg;
        reg [31:0] snap_miss;
        reg [31:0] snap_correct;
        reg [63:0] snap_accuracy_x10000;
        begin
            snap_total = perf_bjp_total - timed_bjp_total_start;
            snap_cond = perf_bjp_cond - timed_bjp_cond_start;
            snap_pred = perf_bjp_pred - timed_bjp_pred_start;
            snap_rollback = perf_bjp_rollback - timed_bjp_rollback_start;
            snap_false_pos = perf_bjp_false_pos - timed_bjp_false_pos_start;
            snap_false_neg = perf_bjp_false_neg - timed_bjp_false_neg_start;
            snap_miss = snap_false_pos + snap_false_neg;
            snap_correct = (snap_cond >= snap_miss) ? (snap_cond - snap_miss) : 32'd0;
            snap_accuracy_x10000 = (snap_cond != 0) ? ((64'd1000000 * snap_correct) / snap_cond) : 64'd0;
            $display("TIMED_BRANCH_SNAPSHOT: total=%0d cond=%0d pred=%0d rollback=%0d false_pos=%0d false_neg=%0d miss=%0d correct=%0d accuracy=%0d.%04d%%",
                     snap_total, snap_cond, snap_pred, snap_rollback,
                     snap_false_pos, snap_false_neg, snap_miss, snap_correct,
                     snap_accuracy_x10000 / 10000, snap_accuracy_x10000 % 10000);
            $fflush();
        end
    endtask

    task automatic print_timed_region_metrics;
        begin
            if (timed_region_seen_start && timed_region_seen_stop) begin
                $display("TIMED_LSU_DETAIL: block_store=%0d same_word=%0d diff_word=%0d lat1=%0d lat2=%0d lat3=%0d lat4=%0d lat5p=%0d",
                         timed_lsu_block_store_stop - timed_lsu_block_store_start,
                         timed_lsu_block_store_same_stop - timed_lsu_block_store_same_start,
                         timed_lsu_block_store_diff_stop - timed_lsu_block_store_diff_start,
                         timed_lsu_latency_1_stop - timed_lsu_latency_1_start,
                         timed_lsu_latency_2_stop - timed_lsu_latency_2_start,
                         timed_lsu_latency_3_stop - timed_lsu_latency_3_start,
                         timed_lsu_latency_4_stop - timed_lsu_latency_4_start,
                         timed_lsu_latency_5p_stop - timed_lsu_latency_5p_start);
                $display("TIMED_BRANCH_METRIC: total=%0d cond=%0d pred=%0d rollback=%0d",
                         timed_bjp_total_stop - timed_bjp_total_start,
                         timed_bjp_cond_stop - timed_bjp_cond_start,
                         timed_bjp_pred_stop - timed_bjp_pred_start,
                         timed_bjp_rollback_stop - timed_bjp_rollback_start);
                $display("TIMED_BRANCH_MISPRED_METRIC: false_pos=%0d false_neg=%0d",
                         timed_bjp_false_pos_stop - timed_bjp_false_pos_start,
                         timed_bjp_false_neg_stop - timed_bjp_false_neg_start);
            end else begin
                $display("TIMED_REGION_METRIC: unavailable start=%0d stop=%0d",
                         timed_region_seen_start, timed_region_seen_stop);
            end
        end
    endtask

    wire timed_commit_valid = `inst_commit_valid;
    wire [`INST_ADDR_WIDTH-1:0] timed_commit_pc = `inst_fifo[`inst_commit_id].inst_addr;

    // 部分增强配置不会通过提交观察接口提供停止时刻。
    // 该可选路径使用调度阶段的程序计数器采集相同的汇总计数器，不改变默认测试流程。
    always @(posedge clk) begin
        if ((coremark_finish_on_pc || coremark_metric_on_pc) &&
            !coremark_metric_printed && rst_n && (pc == coremark_timed_stop_pc)) begin
            coremark_metric_printed <= 1'b1;
            ipc = (current_instructions > 0 && current_cycle > 0) ?
                  (current_instructions * 1.0) / current_cycle : 0.0;
            coremark_score = (current_cycle > 0) ?
                             (100000000.0 / current_cycle) : 0.0;
            $display("COREMARK_PC_METRIC: CYCLES=%0d INSTS=%0d IPC=%.4f", current_cycle,
                     current_instructions, ipc);
            $display("PERF_METRIC: CYCLES=%0d INSTS=%0d IPC=%.4f", current_cycle,
                     current_instructions, ipc);
            $display("MUL_METRIC: req=%0d accept=%0d b2b=%0d result=%0d wb_stall=%0d buffer=%0d",
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_req_mul,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_accept,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_back_to_back_accept,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_result_valid,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_wb_stall,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_buffer_write);
            $display("WBU_METRIC: mul_alu_conflict=%0d mul_lsu_conflict=%0d mul_fifo=%0d alu_fifo=%0d commit2=%0d mul_write=%0d alu_write=%0d",
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_alu_conflict,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_lsu_conflict,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_fifo_push,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_alu_fifo_push,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_commit2,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_write,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_alu_write);
            $display("IFU_METRIC: ar=%0d r=%0d inst_valid=%0d jump=%0d pcstall=%0d addr_full=%0d req_full=%0d inst_buf=%0d",
                     perf_ifu_ar_fire, perf_ifu_r_fire, perf_ifu_inst_valid,
                     perf_ifu_jump_flush, perf_ifu_pc_stall, perf_ifu_addr_full,
                     perf_ifu_req_full, perf_ifu_inst_buffered);
            $display("LSU_METRIC: ar=%0d r=%0d aw=%0d w=%0d input_full=%0d read_full=%0d write_full=%0d",
                     perf_lsu_ar_fire, perf_lsu_r_fire, perf_lsu_aw_fire,
                     perf_lsu_w_fire, perf_lsu_input_full, perf_lsu_read_full,
                     perf_lsu_write_full);
            $display("BRANCH_METRIC: total=%0d cond=%0d taken=%0d pred=%0d rollback=%0d jal=%0d jalr=%0d",
                     perf_bjp_total, perf_bjp_cond, perf_bjp_taken, perf_bjp_pred,
                     perf_bjp_rollback, perf_bjp_jal, perf_bjp_jalr);
            $display("BRANCH_MISPRED_METRIC: false_pos=%0d false_neg=%0d fwd_fp=%0d fwd_fn=%0d back_fp=%0d back_fn=%0d",
                     perf_bjp_false_pos, perf_bjp_false_neg,
                     perf_bjp_fwd_false_pos, perf_bjp_fwd_false_neg,
                     perf_bjp_back_false_pos, perf_bjp_back_false_neg);
            $display("COREMARK_CYCLE_ESTIMATE: ITERATIONS_PER_SEC_AT_100MHZ=%.4f",
                     coremark_score);
            if (coremark_finish_on_pc) begin
                $finish;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            timed_region_seen_start <= 1'b0;
            timed_region_seen_stop <= 1'b0;
        end else begin
            if (timed_commit_valid && !timed_region_seen_start &&
                (timed_commit_pc == coremark_timed_start_pc)) begin
                timed_region_seen_start <= 1'b1;
                capture_timed_region_start();
            end
            if (timed_commit_valid && timed_region_seen_start &&
                !timed_region_seen_stop && (timed_commit_pc == coremark_timed_stop_pc)) begin
                timed_region_seen_stop <= 1'b1;
                capture_timed_region_stop();
                if (branch_stats_live) begin
                    print_timed_branch_snapshot();
                end
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_ifu_ar_fire <= 32'd0;
            perf_ifu_r_fire <= 32'd0;
            perf_ifu_inst_valid <= 32'd0;
            perf_ifu_jump_flush <= 32'd0;
            perf_ifu_pc_stall <= 32'd0;
            perf_ifu_addr_full <= 32'd0;
            perf_ifu_req_full <= 32'd0;
            perf_ifu_inst_buffered <= 32'd0;
            perf_lsu_ar_fire <= 32'd0;
            perf_lsu_r_fire <= 32'd0;
            perf_lsu_aw_fire <= 32'd0;
            perf_lsu_w_fire <= 32'd0;
            perf_lsu_input_full <= 32'd0;
            perf_lsu_read_full <= 32'd0;
            perf_lsu_write_full <= 32'd0;
        end else begin
            if (if_arvalid && if_arready) perf_ifu_ar_fire <= perf_ifu_ar_fire + 32'd1;
            if (if_rvalid && if_rready) perf_ifu_r_fire <= perf_ifu_r_fire + 32'd1;
            if (if_inst_valid) perf_ifu_inst_valid <= perf_ifu_inst_valid + 32'd1;
            if (if_jump_flag) perf_ifu_jump_flush <= perf_ifu_jump_flush + 32'd1;
            if (alkaid_soc_top_0.u_core.u_ifu.u_ifu_axi_master.pc_stall_o) begin
                perf_ifu_pc_stall <= perf_ifu_pc_stall + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.u_ifu.u_ifu_axi_master.addr_fifo_full) begin
                perf_ifu_addr_full <= perf_ifu_addr_full + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.u_ifu.u_ifu_axi_master.req_id_fifo_full) begin
                perf_ifu_req_full <= perf_ifu_req_full + 32'd1;
            end
            if (!alkaid_soc_top_0.u_core.u_ifu.u_ifu_axi_master.inst_fifo_empty) begin
                perf_ifu_inst_buffered <= perf_ifu_inst_buffered + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.M1_AXI_ARVALID &&
                alkaid_soc_top_0.u_core.M1_AXI_ARREADY) begin
                perf_lsu_ar_fire <= perf_lsu_ar_fire + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.M1_AXI_RVALID &&
                alkaid_soc_top_0.u_core.M1_AXI_RREADY) begin
                perf_lsu_r_fire <= perf_lsu_r_fire + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.M1_AXI_AWVALID &&
                alkaid_soc_top_0.u_core.M1_AXI_AWREADY) begin
                perf_lsu_aw_fire <= perf_lsu_aw_fire + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.M1_AXI_WVALID &&
                alkaid_soc_top_0.u_core.M1_AXI_WREADY) begin
                perf_lsu_w_fire <= perf_lsu_w_fire + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.input_fifo_full) begin
                perf_lsu_input_full <= perf_lsu_input_full + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.read_fifo_full) begin
                perf_lsu_read_full <= perf_lsu_read_full + 32'd1;
            end
            if (alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.write_fifo_full) begin
                perf_lsu_write_full <= perf_lsu_write_full + 32'd1;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_bjp_total <= 32'd0;
            perf_bjp_cond <= 32'd0;
            perf_bjp_taken <= 32'd0;
            perf_bjp_pred <= 32'd0;
            perf_bjp_rollback <= 32'd0;
            perf_bjp_false_pos <= 32'd0;
            perf_bjp_false_neg <= 32'd0;
            perf_bjp_fwd_false_pos <= 32'd0;
            perf_bjp_fwd_false_neg <= 32'd0;
            perf_bjp_back_false_pos <= 32'd0;
            perf_bjp_back_false_neg <= 32'd0;
            perf_beq_false_pos <= 32'd0;
            perf_beq_false_neg <= 32'd0;
            perf_bne_false_pos <= 32'd0;
            perf_bne_false_neg <= 32'd0;
            perf_blt_false_pos <= 32'd0;
            perf_blt_false_neg <= 32'd0;
            perf_bltu_false_pos <= 32'd0;
            perf_bltu_false_neg <= 32'd0;
            perf_bge_false_pos <= 32'd0;
            perf_bge_false_neg <= 32'd0;
            perf_bgeu_false_pos <= 32'd0;
            perf_bgeu_false_neg <= 32'd0;
            perf_bjp_jal <= 32'd0;
            perf_bjp_jalr <= 32'd0;
            perf_bjp_fwd <= 32'd0;
            perf_bjp_fwd_taken <= 32'd0;
            perf_bjp_back <= 32'd0;
            perf_bjp_back_taken <= 32'd0;
            perf_beq_taken <= 32'd0;
            perf_bne_taken <= 32'd0;
            perf_blt_taken <= 32'd0;
            perf_bltu_taken <= 32'd0;
            perf_bge_taken <= 32'd0;
            perf_bgeu_taken <= 32'd0;
            perf_fwd_beq <= 32'd0;
            perf_fwd_beq_taken <= 32'd0;
            perf_fwd_bne <= 32'd0;
            perf_fwd_bne_taken <= 32'd0;
            perf_fwd_blt <= 32'd0;
            perf_fwd_blt_taken <= 32'd0;
            perf_fwd_bltu <= 32'd0;
            perf_fwd_bltu_taken <= 32'd0;
            perf_fwd_bge <= 32'd0;
            perf_fwd_bge_taken <= 32'd0;
            perf_fwd_bgeu <= 32'd0;
            perf_fwd_bgeu_taken <= 32'd0;
        end else if (exu_req_bjp) begin
            perf_bjp_total <= perf_bjp_total + 32'd1;
            if (!exu_bjp_jal && !exu_bjp_jalr) perf_bjp_cond <= perf_bjp_cond + 32'd1;
            if (exu_bjp_taken) perf_bjp_taken <= perf_bjp_taken + 32'd1;
            if (exu_bjp_pred) perf_bjp_pred <= perf_bjp_pred + 32'd1;
            if (exu_bjp_rollback) perf_bjp_rollback <= perf_bjp_rollback + 32'd1;
            if (branch_dbg && timed_region_seen_start && !timed_region_seen_stop &&
                exu_bjp_cond &&
                ((exu_bjp_pred && !exu_bjp_taken) ||
                 (!exu_bjp_pred && exu_bjp_taken))) begin
                $display("BJP_MISPRED cyc=%0d pc=0x%08x pred=%0d taken=%0d back=%0d type=%0d%d%d%d%d%d",
                         current_cycle,
                         alkaid_soc_top_0.u_core.u_exu.inst_addr_i,
                         exu_bjp_pred,
                         exu_bjp_taken,
                         exu_bjp_backward,
                         exu_bjp_beq,
                         exu_bjp_bne,
                         exu_bjp_blt,
                         exu_bjp_bltu,
                         exu_bjp_bge,
                         exu_bjp_bgeu);
            end
            if (exu_bjp_cond && exu_bjp_pred && !exu_bjp_taken) begin
                perf_bjp_false_pos <= perf_bjp_false_pos + 32'd1;
                if (exu_bjp_backward) begin
                    perf_bjp_back_false_pos <= perf_bjp_back_false_pos + 32'd1;
                end else begin
                    perf_bjp_fwd_false_pos <= perf_bjp_fwd_false_pos + 32'd1;
                end
                if (exu_bjp_beq) perf_beq_false_pos <= perf_beq_false_pos + 32'd1;
                if (exu_bjp_bne) perf_bne_false_pos <= perf_bne_false_pos + 32'd1;
                if (exu_bjp_blt) perf_blt_false_pos <= perf_blt_false_pos + 32'd1;
                if (exu_bjp_bltu) perf_bltu_false_pos <= perf_bltu_false_pos + 32'd1;
                if (exu_bjp_bge) perf_bge_false_pos <= perf_bge_false_pos + 32'd1;
                if (exu_bjp_bgeu) perf_bgeu_false_pos <= perf_bgeu_false_pos + 32'd1;
            end
            if (exu_bjp_cond && !exu_bjp_pred && exu_bjp_taken) begin
                perf_bjp_false_neg <= perf_bjp_false_neg + 32'd1;
                if (exu_bjp_backward) begin
                    perf_bjp_back_false_neg <= perf_bjp_back_false_neg + 32'd1;
                end else begin
                    perf_bjp_fwd_false_neg <= perf_bjp_fwd_false_neg + 32'd1;
                end
                if (exu_bjp_beq) perf_beq_false_neg <= perf_beq_false_neg + 32'd1;
                if (exu_bjp_bne) perf_bne_false_neg <= perf_bne_false_neg + 32'd1;
                if (exu_bjp_blt) perf_blt_false_neg <= perf_blt_false_neg + 32'd1;
                if (exu_bjp_bltu) perf_bltu_false_neg <= perf_bltu_false_neg + 32'd1;
                if (exu_bjp_bge) perf_bge_false_neg <= perf_bge_false_neg + 32'd1;
                if (exu_bjp_bgeu) perf_bgeu_false_neg <= perf_bgeu_false_neg + 32'd1;
            end
            if (exu_bjp_jal) perf_bjp_jal <= perf_bjp_jal + 32'd1;
            if (exu_bjp_jalr) perf_bjp_jalr <= perf_bjp_jalr + 32'd1;
            if (exu_bjp_cond && exu_bjp_backward) perf_bjp_back <= perf_bjp_back + 32'd1;
            if (exu_bjp_cond && !exu_bjp_backward) perf_bjp_fwd <= perf_bjp_fwd + 32'd1;
            if (exu_bjp_cond && exu_bjp_backward && exu_bjp_taken) begin
                perf_bjp_back_taken <= perf_bjp_back_taken + 32'd1;
            end
            if (exu_bjp_cond && !exu_bjp_backward && exu_bjp_taken) begin
                perf_bjp_fwd_taken <= perf_bjp_fwd_taken + 32'd1;
            end
            if (exu_bjp_cond && exu_bjp_taken && exu_bjp_beq) perf_beq_taken <= perf_beq_taken + 32'd1;
            if (exu_bjp_cond && exu_bjp_taken && exu_bjp_bne) perf_bne_taken <= perf_bne_taken + 32'd1;
            if (exu_bjp_cond && exu_bjp_taken && exu_bjp_blt) perf_blt_taken <= perf_blt_taken + 32'd1;
            if (exu_bjp_cond && exu_bjp_taken && exu_bjp_bltu) perf_bltu_taken <= perf_bltu_taken + 32'd1;
            if (exu_bjp_cond && exu_bjp_taken && exu_bjp_bge) perf_bge_taken <= perf_bge_taken + 32'd1;
            if (exu_bjp_cond && exu_bjp_taken && exu_bjp_bgeu) perf_bgeu_taken <= perf_bgeu_taken + 32'd1;
            if (exu_bjp_cond && !exu_bjp_backward && exu_bjp_beq) begin
                perf_fwd_beq <= perf_fwd_beq + 32'd1;
                if (exu_bjp_taken) perf_fwd_beq_taken <= perf_fwd_beq_taken + 32'd1;
            end
            if (exu_bjp_cond && !exu_bjp_backward && exu_bjp_bne) begin
                perf_fwd_bne <= perf_fwd_bne + 32'd1;
                if (exu_bjp_taken) perf_fwd_bne_taken <= perf_fwd_bne_taken + 32'd1;
            end
            if (exu_bjp_cond && !exu_bjp_backward && exu_bjp_blt) begin
                perf_fwd_blt <= perf_fwd_blt + 32'd1;
                if (exu_bjp_taken) perf_fwd_blt_taken <= perf_fwd_blt_taken + 32'd1;
            end
            if (exu_bjp_cond && !exu_bjp_backward && exu_bjp_bltu) begin
                perf_fwd_bltu <= perf_fwd_bltu + 32'd1;
                if (exu_bjp_taken) perf_fwd_bltu_taken <= perf_fwd_bltu_taken + 32'd1;
            end
            if (exu_bjp_cond && !exu_bjp_backward && exu_bjp_bge) begin
                perf_fwd_bge <= perf_fwd_bge + 32'd1;
                if (exu_bjp_taken) perf_fwd_bge_taken <= perf_fwd_bge_taken + 32'd1;
            end
            if (exu_bjp_cond && !exu_bjp_backward && exu_bjp_bgeu) begin
                perf_fwd_bgeu <= perf_fwd_bgeu + 32'd1;
                if (exu_bjp_taken) perf_fwd_bgeu_taken <= perf_fwd_bgeu_taken + 32'd1;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            commit_hist_ptr <= 4'd0;
            for (h = 0; h < 16; h = h + 1) begin
                commit_pc_hist[h]   <= {`INST_ADDR_WIDTH{1'b0}};
                commit_inst_hist[h] <= {`INST_DATA_WIDTH{1'b0}};
            end
        end else if (`inst_commit_valid) begin
            commit_pc_hist[commit_hist_ptr]   <= `inst_fifo[`inst_commit_id].inst_addr;
            commit_inst_hist[commit_hist_ptr] <= `inst_fifo[`inst_commit_id].inst;
            commit_hist_ptr <= commit_hist_ptr + 4'd1;
        end
    end

    reg commit_dbg;
    initial commit_dbg = $test$plusargs("commit_dbg");

    always @(posedge clk) begin
        if (commit_dbg && `inst_commit_valid) begin
            $display("COMMIT_DBG cyc=%0d cid=%0d pc=0x%08x inst=0x%08x we=%0d rd=x%0d data=0x%08x",
                     current_cycle, `inst_commit_id,
                     `inst_fifo[`inst_commit_id].inst_addr,
                     `inst_fifo[`inst_commit_id].inst,
                     `inst_wb_we, `inst_wb_waddr, `inst_wb_data);
        end
    end

    // 该可选监控器检查随机指令程序与 Spike 参考程序的完成状态。
    // 程序通过 ELF 中的 tohost 符号写入状态字。AXI 写地址通道与写数据通道相互独立，因此监控器分别保存两者，直至组成完整写事务。
    // 监控器在程序进入末尾等待循环前结束仿真，避免等待循环干扰提交记录。
    reg riscv_dv_tohost_en;
    reg riscv_dv_mem_write_dbg;
    reg riscv_dv_mem_write_filter_en;
    reg [`BUS_ADDR_WIDTH-1:0] riscv_dv_tohost_addr;
    reg [`BUS_ADDR_WIDTH-1:0] riscv_dv_mem_write_start;
    reg [`BUS_ADDR_WIDTH-1:0] riscv_dv_mem_write_end;
    reg riscv_dv_aw_pending;
    reg [`BUS_ADDR_WIDTH-1:0] riscv_dv_aw_addr;
    reg riscv_dv_w_pending;
    reg [`BUS_DATA_WIDTH-1:0] riscv_dv_w_data;
    reg [(`BUS_DATA_WIDTH/8)-1:0] riscv_dv_w_strb;

    wire riscv_dv_aw_fire =
        alkaid_soc_top_0.u_core.M1_AXI_AWVALID &&
        alkaid_soc_top_0.u_core.M1_AXI_AWREADY;
    wire riscv_dv_w_fire =
        alkaid_soc_top_0.u_core.M1_AXI_WVALID &&
        alkaid_soc_top_0.u_core.M1_AXI_WREADY;
    wire riscv_dv_have_aw = riscv_dv_aw_pending || riscv_dv_aw_fire;
    wire riscv_dv_have_w = riscv_dv_w_pending || riscv_dv_w_fire;
    wire [`BUS_ADDR_WIDTH-1:0] riscv_dv_pair_addr =
        riscv_dv_aw_pending ? riscv_dv_aw_addr :
        alkaid_soc_top_0.u_core.M1_AXI_AWADDR;
    wire [`BUS_DATA_WIDTH-1:0] riscv_dv_pair_data =
        riscv_dv_w_pending ? riscv_dv_w_data :
        alkaid_soc_top_0.u_core.M1_AXI_WDATA;
    wire [(`BUS_DATA_WIDTH/8)-1:0] riscv_dv_pair_strb =
        riscv_dv_w_pending ? riscv_dv_w_strb :
        alkaid_soc_top_0.u_core.M1_AXI_WSTRB;
    wire [31:0] riscv_dv_tohost_word = riscv_dv_pair_data[31:0];

    initial begin
        riscv_dv_tohost_addr = {`BUS_ADDR_WIDTH{1'b0}};
        riscv_dv_mem_write_start = {`BUS_ADDR_WIDTH{1'b0}};
        riscv_dv_mem_write_end = {`BUS_ADDR_WIDTH{1'b1}};
        riscv_dv_tohost_en =
            $value$plusargs("tohost_addr=%h", riscv_dv_tohost_addr);
        riscv_dv_mem_write_dbg = $test$plusargs("mem_write_dbg");
        riscv_dv_mem_write_filter_en =
            $value$plusargs("mem_write_start=%h", riscv_dv_mem_write_start);
        if ($value$plusargs("mem_write_end=%h", riscv_dv_mem_write_end))
            riscv_dv_mem_write_filter_en = 1'b1;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            riscv_dv_aw_pending <= 1'b0;
            riscv_dv_aw_addr <= {`BUS_ADDR_WIDTH{1'b0}};
            riscv_dv_w_pending <= 1'b0;
            riscv_dv_w_data <= {`BUS_DATA_WIDTH{1'b0}};
            riscv_dv_w_strb <= {(`BUS_DATA_WIDTH/8){1'b0}};
        end else begin
            if (riscv_dv_aw_fire && !riscv_dv_aw_pending) begin
                riscv_dv_aw_pending <= 1'b1;
                riscv_dv_aw_addr <= alkaid_soc_top_0.u_core.M1_AXI_AWADDR;
            end
            if (riscv_dv_w_fire && !riscv_dv_w_pending) begin
                riscv_dv_w_pending <= 1'b1;
                riscv_dv_w_data <= alkaid_soc_top_0.u_core.M1_AXI_WDATA;
                riscv_dv_w_strb <= alkaid_soc_top_0.u_core.M1_AXI_WSTRB;
            end
            if (riscv_dv_have_aw && riscv_dv_have_w) begin
                riscv_dv_aw_pending <= 1'b0;
                riscv_dv_w_pending <= 1'b0;
                if (riscv_dv_mem_write_dbg &&
                    (!riscv_dv_mem_write_filter_en ||
                     ((riscv_dv_pair_addr >= riscv_dv_mem_write_start) &&
                      (riscv_dv_pair_addr <= riscv_dv_mem_write_end)))) begin
                    $display("MEM_WRITE_DBG addr=0x%08x data=0x%08x strb=0x%x",
                             riscv_dv_pair_addr, riscv_dv_pair_data,
                             riscv_dv_pair_strb);
                end
                if (riscv_dv_tohost_en &&
                    (riscv_dv_pair_addr == riscv_dv_tohost_addr) &&
                    (|riscv_dv_pair_strb)) begin
                    if (riscv_dv_tohost_word == 32'd1) begin
                        $display("RISCV_DV_TOHOST PASS addr=0x%08x data=0x%08x",
                                 riscv_dv_pair_addr, riscv_dv_tohost_word);
                    end else begin
                        $display("RISCV_DV_TOHOST FAIL addr=0x%08x data=0x%08x",
                                 riscv_dv_pair_addr, riscv_dv_tohost_word);
                    end
`ifndef ALKAID_DEFER_TOHOST_FINISH
                    $finish;
`endif
                end
            end
        end
    end

`ifdef ALKAID_ENABLE_A
    reg atomic_debug_enable;
    initial atomic_debug_enable = $test$plusargs("atomic_dbg");

    // 该诊断仅在显式传入 atomic_dbg 时输出原子访存状态，便于检查请求接收和写回时刻。
    always @(posedge clk) begin
        if (rst_n && atomic_debug_enable &&
            (alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.atomic_req ||
             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.gen_atomic_path.amo_state != 3'd0 ||
             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.reg_we_o)) begin
            $display("ATOMIC_DBG cycle=%0d dispatch_req=%b dispatch_amo=%b op=%0d issue_ticket=%b issue_commit=%0d accept=%b idle=%b state=%0d ar=%b/%b r=%b/%b reg_we=%b result=0x%0h pending_ticket=%b pending_commit=%0d wbu_commit=%b/%0d wbu_we=%b",
                     current_cycle,
                     alkaid_soc_top_0.u_core.dispatch_req_mem,
                     alkaid_soc_top_0.u_core.dispatch_mem_op_amo,
                     alkaid_soc_top_0.u_core.dispatch_mem_amo_op,
                     alkaid_soc_top_0.u_core.dispatch_pipe_stage3_ticket_valid_o,
                     alkaid_soc_top_0.u_core.dispatch_mem_commit_id,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.gen_atomic_path.amo_idle_accept,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.gen_atomic_path.normal_path_idle,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.gen_atomic_path.amo_state,
                     alkaid_soc_top_0.u_core.M1_AXI_ARVALID,
                     alkaid_soc_top_0.u_core.M1_AXI_ARREADY,
                     alkaid_soc_top_0.u_core.M1_AXI_RVALID,
                     alkaid_soc_top_0.u_core.M1_AXI_RREADY,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.reg_we_o,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.reg_wdata_o,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.pending_ticket_valid_o,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.pending_commit_id_o,
                     alkaid_soc_top_0.u_core.u_wbu.commit_valid_o,
                     alkaid_soc_top_0.u_core.u_wbu.commit_id_o,
                     alkaid_soc_top_0.u_core.u_wbu.reg_we_o);
        end
    end
`endif

`ifdef DEBUG_DISPLAY_REGS
    always @(posedge clk) begin
        if (`inst_commit_valid) begin
            $display("Cycle: %d, PC: 0x%08x, Inst: 0x%08x, Reg: x%02d, Data: 0x%08x",
                     current_cycle, `inst_fifo[`inst_commit_id].inst_addr,
                     `inst_fifo[`inst_commit_id].inst,
                     `inst_wb_waddr, `inst_wb_data);
        end
    end
`endif

`ifdef ENABLE_DUMP_EN
    reg dump_en_reg;
    assign dump_en = dump_en_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dump_en_reg <= 1'b0;
        end else begin
            // 根据配置的时间范围控制波形输出。
            if (cycle >= DUMP_START_CYCLE && cycle < DUMP_END_CYCLE) dump_en_reg <= 1'b1;
            else dump_en_reg <= 1'b0;
        end
    end
`else
    assign dump_en = 1'b1;
`endif

`ifdef ENABLE_PC_WRITE_TOHOST
    // 添加PC监控变量
    reg  [31:0] pc_write_to_host_cnt;
    reg  [31:0] pc_write_to_host_cycle;
    reg         pc_write_to_host_flag;
    reg  [`INST_ADDR_WIDTH-1:0] last_pc;  // 保留用于监测PC变化
    reg         test_summary_printed;
    // 周期计数器同步更新最近程序计数器和完成状态，避免程序计数器异步变化产生额外的仿真事件。
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            last_pc <= {`INST_ADDR_WIDTH{1'b0}};
            pc_write_to_host_cnt <= 32'b0;
            pc_write_to_host_flag <= 1'b0;
            pc_write_to_host_cycle <= 32'b0;
        end else begin
            if (pc == `PC_WRITE_TOHOST && pc != last_pc) begin
                pc_write_to_host_cnt <= pc_write_to_host_cnt + 1'b1;
                if (pc_write_to_host_flag == 1'b0) begin
                    pc_write_to_host_cycle <= current_cycle;  // 保存控制和状态寄存器提供的周期计数值。
                    pc_write_to_host_flag  <= 1'b1;
                end
            end
            last_pc <= pc;  // 保留程序计数器变化监测，以便检查程序完成状态。
        end
    end
`endif

    // 仿真超时计数器独立于可由软件改写的 mcycle 寄存器，以便验证程序能够检查 mcycle 的写入行为。
    reg [63:0] simulation_cycle_count;
    reg [63:0] simulation_timeout_cycles;

    initial begin
        simulation_timeout_cycles = 64'd16777216;
        void'($value$plusargs("sim_timeout_cycles=%d",
                             simulation_timeout_cycles));
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            simulation_cycle_count <= 64'd0;
        end else begin
            simulation_cycle_count <= simulation_cycle_count + 1'b1;
`ifndef NO_TIMEOUT
`ifndef DISABLE_TIMEOUT
            if ((simulation_timeout_cycles != 64'd0) &&
                (simulation_cycle_count >= simulation_timeout_cycles)) begin
                $display("Time Out !!!");
                print_timed_region_metrics();
                $finish;
            end
`endif
`endif
        end
    end

    // PC卡死检测相关变量
    reg [`INST_ADDR_WIDTH-1:0] pc_last;
`ifdef JYD_PLATFORM
    localparam int unsigned PC_STUCK_LIMIT = 4096;
`else
    localparam int unsigned PC_STUCK_LIMIT = `IS_RV64 ? 1024 : 100;
`endif
    reg [15:0] pc_stuck_cnt;
    // 固定启动代码的结束循环可能在增强取指路径中以非连续的发射地址出现。
    // 只要取指返回该循环指令，就锁存完成事件，避免依赖发射级 PC 连续停留。
    reg program_done_fetch_seen;
`ifdef ENABLE_PC_WRITE_TOHOST
    wire program_done_fetch_event = 1'b0;
`else
    // 带 +tohost_addr 的整核程序会在通用启动代码中正常经过该历史地址；
    // 此时必须等待 tohost 监控器完成，不能把一次普通取指误判为性能程序的结束循环。
    wire program_done_fetch_event =
        !riscv_dv_tohost_en && if_inst_valid &&
        (if_inst_addr == PROGRAM_DONE_PC);
`endif
`ifdef ENABLE_PC_WRITE_TOHOST
    wire program_done_loop = 1'b0;
`else
    wire program_done_loop = program_done_fetch_seen ||
                             (pc_last == PROGRAM_DONE_PC);
`endif

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pc_last      <= {`INST_ADDR_WIDTH{1'b0}};
            pc_stuck_cnt <= 16'b0;
            program_done_fetch_seen <= 1'b0;
        end else begin
            if (program_done_fetch_event) begin
                program_done_fetch_seen <= 1'b1;
            end
            // 程序计数器停滞检查需要允许耗时较长的 RV64 除法和求余指令完成。
            if (pc == pc_last) begin
                pc_stuck_cnt <= pc_stuck_cnt + 1'b1;
            end else begin
                pc_stuck_cnt <= 16'b0;
                pc_last      <= pc;
            end
            if (program_done_fetch_event || program_done_fetch_seen ||
                (pc_stuck_cnt >= PC_STUCK_LIMIT[15:0])) begin
                if (program_done_fetch_event || program_done_fetch_seen ||
                    program_done_loop) begin
                    ipc = (current_instructions > 0 && current_cycle > 0) ?
                          (current_instructions * 1.0) / current_cycle : 0.0;
                    coremark_score = (current_cycle > 0) ?
                                     (100000000.0 / current_cycle) : 0.0;
                    $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                    $display("~~~~~~~~~~~~~ Program Done Loop Reached ~~~~~~~~~~~~~~~~");
                    $display("~~~~~~~~~~~~~~Total cycle_count value: %d ~~~~~~~~~~~~~",
                             current_cycle);
                    $display("~~~~~~~~~~Total instructions executed: %d ~~~~~~~~~~~~~",
                             current_instructions);
                    $display("~~~~~~~~~~~~~~~~~~ IPC value: %.4f ~~~~~~~~~~~~~~~~~~", ipc);
                    $display("PERF_METRIC: CYCLES=%-d INSTS=%-d IPC=%.4f", current_cycle,
                             current_instructions, ipc);
                    $display("MUL_METRIC: req=%0d accept=%0d b2b=%0d result=%0d wb_stall=%0d buffer=%0d",
                             alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_req_mul,
                             alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_accept,
                             alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_back_to_back_accept,
                             alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_result_valid,
                             alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_wb_stall,
                             alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_buffer_write);
                    $display("WBU_METRIC: mul_alu_conflict=%0d mul_lsu_conflict=%0d mul_fifo=%0d alu_fifo=%0d commit2=%0d mul_write=%0d alu_write=%0d",
                             alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_alu_conflict,
                             alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_lsu_conflict,
                             alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_fifo_push,
                             alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_alu_fifo_push,
                             alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_commit2,
                             alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_write,
                             alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_alu_write);
                    $display("IFU_METRIC: ar=%0d r=%0d inst_valid=%0d jump=%0d pcstall=%0d addr_full=%0d req_full=%0d inst_buf=%0d",
                             perf_ifu_ar_fire, perf_ifu_r_fire, perf_ifu_inst_valid,
                             perf_ifu_jump_flush, perf_ifu_pc_stall, perf_ifu_addr_full,
                             perf_ifu_req_full, perf_ifu_inst_buffered);
                    $display("LSU_METRIC: ar=%0d r=%0d aw=%0d w=%0d input_full=%0d read_full=%0d write_full=%0d",
                             perf_lsu_ar_fire, perf_lsu_r_fire, perf_lsu_aw_fire,
                             perf_lsu_w_fire, perf_lsu_input_full, perf_lsu_read_full,
                             perf_lsu_write_full);
                    $display("LSU_DETAIL_METRIC: read_req=%0d block_store=%0d block_read_full=%0d wait_ready=%0d same_word=%0d diff_word=%0d lat1=%0d lat2=%0d lat3=%0d lat4=%0d lat5p=%0d wr_resp_cyc=%0d wr_fifo_cyc=%0d store_ovf=%0d",
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_cycle,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_block_store,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_block_read_full,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_wait_ready,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_block_store_same_word,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_block_store_diff_word,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_1,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_2,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_3,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_4,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_5p,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_write_resp_pending_cycle,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_write_fifo_nonempty_cycle,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_store_pending_overflow);
                    $display("BRANCH_METRIC: total=%0d cond=%0d taken=%0d pred=%0d rollback=%0d jal=%0d jalr=%0d",
                             perf_bjp_total, perf_bjp_cond, perf_bjp_taken, perf_bjp_pred,
                             perf_bjp_rollback, perf_bjp_jal, perf_bjp_jalr);
                    $display("BRANCH_MISPRED_METRIC: false_pos=%0d false_neg=%0d fwd_fp=%0d fwd_fn=%0d back_fp=%0d back_fn=%0d",
                             perf_bjp_false_pos, perf_bjp_false_neg,
                             perf_bjp_fwd_false_pos, perf_bjp_fwd_false_neg,
                             perf_bjp_back_false_pos, perf_bjp_back_false_neg);
                    $display("BRANCH_MISPRED_BY_TYPE: beq=%0d/%0d bne=%0d/%0d blt=%0d/%0d bltu=%0d/%0d bge=%0d/%0d bgeu=%0d/%0d",
                             perf_beq_false_pos, perf_beq_false_neg,
                             perf_bne_false_pos, perf_bne_false_neg,
                             perf_blt_false_pos, perf_blt_false_neg,
                             perf_bltu_false_pos, perf_bltu_false_neg,
                             perf_bge_false_pos, perf_bge_false_neg,
                             perf_bgeu_false_pos, perf_bgeu_false_neg);
                    $display("BRANCH_PROFILE: fwd=%0d fwd_taken=%0d back=%0d back_taken=%0d beq_taken=%0d bne_taken=%0d blt_taken=%0d bltu_taken=%0d bge_taken=%0d bgeu_taken=%0d",
                             perf_bjp_fwd, perf_bjp_fwd_taken, perf_bjp_back,
                             perf_bjp_back_taken, perf_beq_taken, perf_bne_taken,
                             perf_blt_taken, perf_bltu_taken, perf_bge_taken,
                             perf_bgeu_taken);
                    $display("BRANCH_FWD_PROFILE: beq=%0d/%0d bne=%0d/%0d blt=%0d/%0d bltu=%0d/%0d bge=%0d/%0d bgeu=%0d/%0d",
                             perf_fwd_beq_taken, perf_fwd_beq,
                             perf_fwd_bne_taken, perf_fwd_bne,
                             perf_fwd_blt_taken, perf_fwd_blt,
                             perf_fwd_bltu_taken, perf_fwd_bltu,
                             perf_fwd_bge_taken, perf_fwd_bge,
                             perf_fwd_bgeu_taken, perf_fwd_bgeu);
                    $display("COREMARK_CYCLE_ESTIMATE: ITERATIONS_PER_SEC_AT_100MHZ=%.4f",
                             coremark_score);
                    print_timed_region_metrics();
                    $finish;
                end else begin
                    $display(
                        "PC stuck detection: PC has not changed for %0d cycles, simulation terminated!",
                        PC_STUCK_LIMIT);
                    $display("Dispatch PC value when stuck: 0x%0h", pc_last);
                    $display("IF PC: 0x%0h, IF inst_valid=%b, IF inst_addr=0x%0h, IF inst=0x%08x",
                             if_pc, if_inst_valid, if_inst_addr, if_inst);
                    $display("IF AXI: ARVALID=%b ARREADY=%b ARADDR=0x%08x RVALID=%b RREADY=%b",
                             if_arvalid, if_arready, alkaid_soc_top_0.u_core.M0_AXI_ARADDR,
                             if_rvalid, if_rready);
                    $display("LSU AXI: ARVALID=%b ARREADY=%b ARADDR=0x%08x RVALID=%b RREADY=%b RDATA=0x%08x",
                             alkaid_soc_top_0.u_core.M1_AXI_ARVALID,
                             alkaid_soc_top_0.u_core.M1_AXI_ARREADY,
                             alkaid_soc_top_0.u_core.M1_AXI_ARADDR,
                             alkaid_soc_top_0.u_core.M1_AXI_RVALID,
                             alkaid_soc_top_0.u_core.M1_AXI_RREADY,
                             alkaid_soc_top_0.u_core.M1_AXI_RDATA);
                    $display("LSU AXI W: AWVALID=%b AWREADY=%b AWADDR=0x%08x WVALID=%b WREADY=%b WDATA=0x%08x WSTRB=%b BVALID=%b BREADY=%b",
                             alkaid_soc_top_0.u_core.M1_AXI_AWVALID,
                             alkaid_soc_top_0.u_core.M1_AXI_AWREADY,
                             alkaid_soc_top_0.u_core.M1_AXI_AWADDR,
                             alkaid_soc_top_0.u_core.M1_AXI_WVALID,
                             alkaid_soc_top_0.u_core.M1_AXI_WREADY,
                             alkaid_soc_top_0.u_core.M1_AXI_WDATA,
                             alkaid_soc_top_0.u_core.M1_AXI_WSTRB,
                             alkaid_soc_top_0.u_core.M1_AXI_BVALID,
                             alkaid_soc_top_0.u_core.M1_AXI_BREADY);
`ifdef JYD_PLATFORM
                    $display("JYD GPIO: led=0x%08x seg_raw=0x%08x seg_pins=0x%010x counter_ms=%0d pass=%b fail=%b",
                             jyd_gpio0_out, jyd_seg_raw, jyd_seg_pins,
                             jyd_counter_ms, jyd_pass_led, jyd_fail_led);
`endif
                    $display("LSU FIFO: in_count=%0d read_count=%0d wr=%b rd=%b same=0 rd_ptr=%0d wr_ptr=%0d",
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.input_fifo_count,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.read_fifo_count,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.read_fifo_wr_en,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.read_fifo_rd_en,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.read_fifo_rd_ptr,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.read_fifo_wr_ptr);
`ifdef ALKAID_ENABLE_A
                    $display("LSU atomic: state=%0d req=%b busy=%b stall=%b ticket=%b commit=%0d reg_we=%b pending_ticket=%b pending_commit=%0d tag_valid=%b tag_waddr=%0d",
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.gen_atomic_path.amo_state,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.atomic_req,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.atomic_busy,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.atomic_stall,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.gen_atomic_path.amo_ticket_valid,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.gen_atomic_path.amo_commit_id,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.reg_we_o,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.pending_ticket_valid_o,
                             alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.pending_commit_id_o,
                             alkaid_soc_top_0.u_core.dispatch_stage3_tag_valid_o,
                             alkaid_soc_top_0.u_core.dispatch_stage3_tag_waddr_o);
`endif
                    $display("BUS DMEM R: sel=%b cnt=%0d cnt_nxt=%0d RVALID=%b RREADY=%b trans=%b ARVALID=%b ARREADY=%b",
                             alkaid_soc_top_0.u_axi_interconnect.m1_select_dmem_r,
                             alkaid_soc_top_0.u_axi_interconnect.m1_dmem_r_outstanding_cnt,
                             alkaid_soc_top_0.u_axi_interconnect.m1_dmem_r_outstanding_cnt_nxt,
                             alkaid_soc_top_0.u_axi_interconnect.DMEM_AXI_RVALID,
                             alkaid_soc_top_0.u_axi_interconnect.DMEM_AXI_RREADY,
                             alkaid_soc_top_0.u_axi_interconnect.m1_dmem_r_trans,
                             alkaid_soc_top_0.u_axi_interconnect.DMEM_AXI_ARVALID,
                             alkaid_soc_top_0.u_axi_interconnect.DMEM_AXI_ARREADY);
                    $display("BUS IMEM R: m0_cnt=%0d m0_cnt_nxt=%0d m0_sel=%b m0_req=%b m0_grant=%b m0_cached=%b m0_fifo=%0d m1_cnt=%0d m1_cnt_nxt=%0d m1_sel=%b m1_req=%b m1_grant=%b IM_ARVALID=%b IM_ARREADY=%b IM_RVALID=%b IM_RREADY=%b",
                             alkaid_soc_top_0.u_axi_interconnect.m0_imem_r_outstanding_cnt,
                             alkaid_soc_top_0.u_axi_interconnect.m0_imem_r_outstanding_cnt_nxt,
                             alkaid_soc_top_0.u_axi_interconnect.m0_select_imem_r,
                             alkaid_soc_top_0.u_axi_interconnect.m0_has_imem_ar_req,
                             alkaid_soc_top_0.u_axi_interconnect.m0_imem_ar_grant,
                             alkaid_soc_top_0.u_axi_interconnect.m0_rdata_all_cached,
                             alkaid_soc_top_0.u_axi_interconnect.m0_rdata_count,
                             alkaid_soc_top_0.u_axi_interconnect.m1_imem_r_outstanding_cnt,
                             alkaid_soc_top_0.u_axi_interconnect.m1_imem_r_outstanding_cnt_nxt,
                             alkaid_soc_top_0.u_axi_interconnect.m1_select_imem_r,
                             alkaid_soc_top_0.u_axi_interconnect.m1_has_imem_ar_req,
                             alkaid_soc_top_0.u_axi_interconnect.m1_imem_ar_grant,
                             alkaid_soc_top_0.u_axi_interconnect.IMEM_AXI_ARVALID,
                             alkaid_soc_top_0.u_axi_interconnect.IMEM_AXI_ARREADY,
                             alkaid_soc_top_0.u_axi_interconnect.IMEM_AXI_RVALID,
                             alkaid_soc_top_0.u_axi_interconnect.IMEM_AXI_RREADY);
                    $display("BUS APB W: is_apb=%b has_req=%b grant=%b sel_w=%b sel_b=%b aw_cnt=%0d w_cnt=%0d b_cnt=%0d OM_AWV=%b OM_AWR=%b OM_WV=%b OM_WR=%b OM_BV=%b OM_BR=%b",
                             alkaid_soc_top_0.u_axi_interconnect.is_m1_apb_w,
                             alkaid_soc_top_0.u_axi_interconnect.m1_has_apb_aw_req,
                             alkaid_soc_top_0.u_axi_interconnect.m1_apb_aw_grant,
                             alkaid_soc_top_0.u_axi_interconnect.m1_select_apb_w,
                             alkaid_soc_top_0.u_axi_interconnect.m1_select_apb_b,
                             alkaid_soc_top_0.u_axi_interconnect.m1_apb_w_outstanding_cnt,
                             alkaid_soc_top_0.u_axi_interconnect.m1_apb_w_outstanding_cnt_nxt,
                             alkaid_soc_top_0.u_axi_interconnect.m1_apb_b_outstanding_cnt,
                             alkaid_soc_top_0.S_AXI_AWVALID,
                             alkaid_soc_top_0.S_AXI_AWREADY,
                             alkaid_soc_top_0.S_AXI_WVALID,
                             alkaid_soc_top_0.S_AXI_WREADY,
                             alkaid_soc_top_0.S_AXI_BVALID,
                             alkaid_soc_top_0.S_AXI_BREADY);
                    $display("AXI2APB: wstate=%0d rstate=%0d apb_state=%0d awr=%b wr=%b bv=%b awaddr=0x%05x psel=%b pen=%b pwrite=%b paddr=0x%05x pready=%b devw=%b startw=%b donew=%b",
                             alkaid_soc_top_0.u_axi2apb.write_state,
                             alkaid_soc_top_0.u_axi2apb.read_state,
                             alkaid_soc_top_0.u_axi2apb.apb_state,
                             alkaid_soc_top_0.u_axi2apb.awready_reg,
                             alkaid_soc_top_0.u_axi2apb.wready_reg,
                             alkaid_soc_top_0.u_axi2apb.bvalid_reg,
                             alkaid_soc_top_0.u_axi2apb.awaddr_reg,
                             alkaid_soc_top_0.PSEL,
                             alkaid_soc_top_0.PENABLE,
                             alkaid_soc_top_0.PWRITE,
                             alkaid_soc_top_0.PADDR,
                             alkaid_soc_top_0.PREADY,
                             alkaid_soc_top_0.u_axi2apb.dev_sel_write,
                             alkaid_soc_top_0.u_axi2apb.apb_start_write,
                             alkaid_soc_top_0.u_axi2apb.apb_write_done);
                    $display("IF jump: jump=%b jump_addr=0x%0h branch_taken=%b branch_addr=0x%0h",
                             if_jump_flag, if_jump_addr, if_branch_taken, if_branch_addr);
                    $display("CTRL jump: jump=%b jump_addr=0x%0h", ctrl_jump_flag, ctrl_jump_addr);
                    for (h = 0; h < 16; h = h + 1) begin
                        $display("Commit hist[%0d]: PC=0x%0h INST=0x%08x",
                                 h, commit_pc_hist[(commit_hist_ptr + h) & 4'hf],
                                 commit_inst_hist[(commit_hist_ptr + h) & 4'hf]);
                    end
                    print_timed_region_metrics();
                    $finish;
                end
            end
        end
    end

`ifdef JYD_PLATFORM
    reg jyd_result_seen;
    integer jyd_is_m_test;
    reg jyd_perf_summary_en;
    reg jyd_pc_profile_en;
    wire [31:0] jyd_seg_raw = alkaid_soc_top_0.jyd_seg_raw;
    wire [31:0] jyd_counter_ms = alkaid_soc_top_0.jyd_counter_ms;
    wire [39:0] jyd_seg_pins = alkaid_soc_top_0.jyd_virtual_seg;
    localparam logic [31:0] JYD_PASS_MAGIC = 32'h0488_7020;
    localparam logic [31:0] JYD_FAIL_MAGIC = 32'h9060_6090;
    localparam int JYD_PC_HIST_ENTRIES = 1 << (`ITCM_ADDR_WIDTH - 2);
    localparam int JYD_PC_INDEX_WIDTH = `ITCM_ADDR_WIDTH - 2;
    localparam logic [`INST_ADDR_WIDTH-1:0] JYD_ITCM_BASE = `ITCM_BASE_ADDR;
    localparam logic [`INST_ADDR_WIDTH-1:0] JYD_ITCM_LIMIT =
        `ITCM_BASE_ADDR + `ITCM_SIZE;
    reg [31:0] jyd_pc_hist [0:JYD_PC_HIST_ENTRIES-1];
    reg        jyd_pc_hist_printed [0:JYD_PC_HIST_ENTRIES-1];
    integer jyd_profile_i;
    wire jyd_pass_led = !jyd_gpio0_out[31] &&
                        ((jyd_gpio0_out & JYD_PASS_MAGIC) == JYD_PASS_MAGIC);
    wire jyd_fail_led = jyd_gpio0_out[31] &&
                        ((jyd_gpio0_out & JYD_FAIL_MAGIC) == JYD_FAIL_MAGIC);
    wire jyd_commit_in_itcm =
        timed_commit_valid &&
        (timed_commit_pc >= JYD_ITCM_BASE) &&
        (timed_commit_pc < JYD_ITCM_LIMIT);
    wire [JYD_PC_INDEX_WIDTH-1:0] jyd_commit_pc_index =
        timed_commit_pc[JYD_PC_INDEX_WIDTH+1:2];

    function automatic [31:0] jyd_bcd_to_uint;
        input logic [31:0] raw_digits;
        input integer high_nibble;
        input integer low_nibble;
        integer nibble_idx;
        reg [3:0] digit;
        begin
            jyd_bcd_to_uint = 32'd0;
            for (nibble_idx = high_nibble; nibble_idx >= low_nibble;
                 nibble_idx = nibble_idx - 1) begin
                digit = raw_digits[nibble_idx*4 +: 4];
                jyd_bcd_to_uint = (jyd_bcd_to_uint * 32'd10) + {28'b0, digit};
            end
        end
    endfunction

    task automatic print_jyd_display_stats;
        begin
            $display("JYD_DISPLAY: seg_raw=0x%08x seg_digits=%x%x%x%x%x%x%x%x seg_pins=0x%010x counter_ms=%0d",
                     jyd_seg_raw,
                     jyd_seg_raw[31:28], jyd_seg_raw[27:24],
                     jyd_seg_raw[23:20], jyd_seg_raw[19:16],
                     jyd_seg_raw[15:12], jyd_seg_raw[11:8],
                     jyd_seg_raw[7:4], jyd_seg_raw[3:0],
                     jyd_seg_pins, jyd_counter_ms);
            if (jyd_is_m_test != 0) begin
                $display("JYD_STATS: mode=M i_supported_digits=%02x i_supported_count=%0d m_supported_digits=%x m_supported_count=%0d runtime_ms_digits=%05x runtime_ms=%0d",
                         jyd_seg_raw[31:24],
                         jyd_bcd_to_uint(jyd_seg_raw, 7, 6),
                         jyd_seg_raw[23:20],
                         jyd_bcd_to_uint(jyd_seg_raw, 5, 5),
                         jyd_seg_raw[19:0],
                         jyd_bcd_to_uint(jyd_seg_raw, 4, 0));
            end else begin
                $display("JYD_STATS: mode=I i_supported_digits=%02x i_supported_count=%0d runtime_ms_digits=%06x runtime_ms=%0d",
                         jyd_seg_raw[31:24],
                         jyd_bcd_to_uint(jyd_seg_raw, 7, 6),
                         jyd_seg_raw[23:0],
                         jyd_bcd_to_uint(jyd_seg_raw, 5, 0));
            end
        end
    endtask

    task automatic print_jyd_perf_summary;
        reg [63:0] ipc_x1000;
        begin
            ipc_x1000 = (current_cycle != 0) ?
                ((64'd1000 * current_instructions) / current_cycle) : 64'd0;
            $display("JYD_PERF_CORE: cycles=%0d inst=%0d ipc_x1000=%0d if_ar=%0d if_r=%0d if_valid=%0d if_pc_stall=%0d if_addr_full=%0d if_req_full=%0d lsu_ar=%0d lsu_r=%0d lsu_aw=%0d lsu_w=%0d",
                     current_cycle, current_instructions, ipc_x1000,
                     perf_ifu_ar_fire, perf_ifu_r_fire, perf_ifu_inst_valid,
                     perf_ifu_pc_stall, perf_ifu_addr_full, perf_ifu_req_full,
                     perf_lsu_ar_fire, perf_lsu_r_fire,
                     perf_lsu_aw_fire, perf_lsu_w_fire);
            $display("JYD_PERF_BRANCH: total=%0d cond=%0d taken=%0d pred=%0d rollback=%0d false_pos=%0d false_neg=%0d back=%0d back_taken=%0d fwd=%0d fwd_taken=%0d jal=%0d jalr=%0d",
                     perf_bjp_total, perf_bjp_cond, perf_bjp_taken,
                     perf_bjp_pred, perf_bjp_rollback,
                     perf_bjp_false_pos, perf_bjp_false_neg,
                     perf_bjp_back, perf_bjp_back_taken,
                     perf_bjp_fwd, perf_bjp_fwd_taken,
                     perf_bjp_jal, perf_bjp_jalr);
            $display("JYD_PERF_LSU: read_req_cycle=%0d block_store=%0d same_word=%0d diff_word=%0d block_read_full=%0d wait_ready=%0d lat1=%0d lat2=%0d lat3=%0d lat4=%0d lat5p=%0d write_resp_pending=%0d write_fifo_nonempty=%0d input_full=%0d read_full=%0d write_full=%0d",
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_cycle,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_block_store,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_block_store_same_word,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_block_store_diff_word,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_block_read_full,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_req_wait_ready,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_1,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_2,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_3,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_4,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_read_latency_5p,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_write_resp_pending_cycle,
                     alkaid_soc_top_0.u_core.u_exu.u_lsu_lsu.u_exu_lsu_perf_probe.perf_write_fifo_nonempty_cycle,
                     perf_lsu_input_full, perf_lsu_read_full, perf_lsu_write_full);
        end
    endtask

    task automatic print_jyd_pc_profile;
        integer rank;
        integer idx;
        integer best_idx;
        reg [31:0] best_count;
        begin
            for (idx = 0; idx < JYD_PC_HIST_ENTRIES; idx = idx + 1) begin
                jyd_pc_hist_printed[idx] = 1'b0;
            end
            for (rank = 0; rank < 32; rank = rank + 1) begin
                best_idx = 0;
                best_count = 32'd0;
                for (idx = 0; idx < JYD_PC_HIST_ENTRIES; idx = idx + 1) begin
                    if (!jyd_pc_hist_printed[idx] &&
                        (jyd_pc_hist[idx] > best_count)) begin
                        best_idx = idx;
                        best_count = jyd_pc_hist[idx];
                    end
                end
                if (best_count != 32'd0) begin
                    jyd_pc_hist_printed[best_idx] = 1'b1;
                    $display("JYD_PC_PROFILE: rank=%0d pc=0x%08x count=%0d",
                             rank + 1,
                             JYD_ITCM_BASE + (`INST_ADDR_WIDTH'(best_idx) << 2),
                             best_count);
                end
            end
        end
    endtask

    initial begin
        jyd_is_m_test = 0;
        jyd_perf_summary_en = $test$plusargs("jyd_perf_summary");
        jyd_pc_profile_en = $test$plusargs("jyd_pc_profile");
        void'($value$plusargs("jyd_is_m_test=%d", jyd_is_m_test));
        for (jyd_profile_i = 0; jyd_profile_i < JYD_PC_HIST_ENTRIES;
             jyd_profile_i = jyd_profile_i + 1) begin
            jyd_pc_hist[jyd_profile_i] = 32'd0;
            jyd_pc_hist_printed[jyd_profile_i] = 1'b0;
        end
    end

    always @(posedge clk) begin
        if (jyd_pc_profile_en && jyd_commit_in_itcm) begin
            jyd_pc_hist[jyd_commit_pc_index] <=
                jyd_pc_hist[jyd_commit_pc_index] + 32'd1;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            jyd_result_seen <= 1'b0;
        end else if (!jyd_result_seen) begin
            if (jyd_pass_led) begin
                jyd_result_seen <= 1'b1;
                $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                $display("~~~~~~~~~~~~~~ JYD TEST_PASS ~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                print_jyd_display_stats();
                if (jyd_perf_summary_en) begin
                    print_jyd_perf_summary();
                end
                if (jyd_pc_profile_en) begin
                    print_jyd_pc_profile();
                end
                $display("JYD_RESULT: PASS led=0x%08x seg_raw=0x%08x seg_pins=0x%010x counter_ms=%0d cycle=%0d inst=%0d",
                         jyd_gpio0_out, jyd_seg_raw, jyd_seg_pins,
                         jyd_counter_ms, current_cycle, current_instructions);
                $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                $finish;
            end else if (jyd_fail_led) begin
                jyd_result_seen <= 1'b1;
                $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                $display("~~~~~~~~~~~~~~ JYD TEST_FAIL ~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                print_jyd_display_stats();
                if (jyd_perf_summary_en) begin
                    print_jyd_perf_summary();
                end
                if (jyd_pc_profile_en) begin
                    print_jyd_pc_profile();
                end
                $display("JYD_RESULT: FAIL led=0x%08x seg_raw=0x%08x seg_pins=0x%010x counter_ms=%0d cycle=%0d inst=%0d",
                         jyd_gpio0_out, jyd_seg_raw, jyd_seg_pins,
                         jyd_counter_ms, current_cycle, current_instructions);
                $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                $finish;
            end
        end
    end
`endif

    // 测试用例解析
    initial begin
        $display("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
        if ($value$plusargs("itcm_init=%s", testcase)) begin
            // 只输出有效的测试内容。
            display_testcase_name();
            $display("");
        end else begin
            $display("No itcm_init defined!");
            $finish;
        end

        // 初始化内存数组
        for (i = 0; i < ITCM_BYTE_SIZE; i = i + 1) begin
            itcm_prog_mem[i] = 8'h00;
        end
        for (i = 0; i < DTCM_BYTE_SIZE; i = i + 1) begin
            dtcm_prog_mem[i] = 8'h00;
        end

        // 从分割后的 Verilog 数据文件中读取字节数据。
        $readmemh({testcase, "_itcm.verilog"}, itcm_prog_mem);
        $readmemh({testcase, "_dtcm.verilog"}, dtcm_prog_mem);

        // 按小端格式更新指令紧耦合存储器。
        for (i = 0; i < ITCM_DEPTH; i = i + 1) begin  // 遍历指令紧耦合存储器中的每个总线字。
            `ITCM.mem_r[i] = {`BUS_DATA_WIDTH{1'b0}};
            for (j = 0; j < BUS_BYTES; j = j + 1) begin
                `ITCM.mem_r[i][j*8+:8] = itcm_prog_mem[i*BUS_BYTES+j];
            end
        end

        // 按小端格式更新数据紧耦合存储器。
        for (i = 0; i < DTCM_DEPTH; i = i + 1) begin  // 遍历数据紧耦合存储器中的每个总线字。
            `DTCM.mem_r[i] = {`BUS_DATA_WIDTH{1'b0}};
            for (j = 0; j < BUS_BYTES; j = j + 1) begin
                `DTCM.mem_r[i][j*8+:8] = dtcm_prog_mem[i*BUS_BYTES+j];
            end
        end

        $display("Successfully loaded instructions to ITCM and data to DTCM");
        $display("ITCM 0x00: %h", `ITCM.mem_r[0]);
        $display("ITCM 0x01: %h", `ITCM.mem_r[1]);
        $display("ITCM 0x02: %h", `ITCM.mem_r[2]);
        $display("ITCM 0x03: %h", `ITCM.mem_r[3]);
        $display("ITCM 0x04: %h", `ITCM.mem_r[4]);
        $display("DTCM 0x00: %h", `DTCM.mem_r[0]);
        $display("DTCM 0x01: %h", `DTCM.mem_r[1]);
    end

`ifdef ENABLE_PC_WRITE_TOHOST
    // 监控程序完成状态计数值的变化。
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            test_summary_printed <= 1'b0;
        end else if (!test_summary_printed && pc_write_to_host_cnt == 32'd2) begin
            test_summary_printed <= 1'b1;
            // 计算IPC - 使用CSR计数器
            ipc = (current_instructions > 0 && current_cycle > 0) ? 
                (current_instructions * 1.0) / current_cycle : 0.0;

            $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
            $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
            $display("~~~~~~~~~~~~~ Test Result Summary ~~~~~~~~~~~~~~~~~~~~~~");
            $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
            $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
            // 输出经过整理的测试内容。
            $write("~TESTCASE: ");
            display_testcase_name();
            $display("~");
            $display("~~~~~~~~~~~~~~Total cycle_count value: %d ~~~~~~~~~~~~~", current_cycle);
            $display("~~~~~The test ending reached at cycle: %d ~~~~~~~~~~~~~",
                     pc_write_to_host_cycle);
            $display("~~~~~~~~~~Total instructions executed: %d ~~~~~~~~~~~~~",
                     current_instructions);
            $display("~~~~~~~~~~~~~~~~~~ IPC value: %.4f ~~~~~~~~~~~~~~~~~~", ipc);
            $display("~~~~~~~~~~~~~~~The final x3 Reg value: %d ~~~~~~~~~~~~~", x3);
            $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");

            if (x3 == 1) begin
                $display("~~~~~~~~~~~~~~~~~~~ TEST_PASS ~~~~~~~~~~~~~~~~~~~");
                $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                $display("~~~~~~~~~ #####     ##     ####    #### ~~~~~~~~~");
                $display("~~~~~~~~~ #    #   #  #   #       #     ~~~~~~~~~");
                $display("~~~~~~~~~ #    #  #    #   ####    #### ~~~~~~~~~");
                $display("~~~~~~~~~ #####   ######       #       #~~~~~~~~~");
                $display("~~~~~~~~~ #       #    #  #    #  #    #~~~~~~~~~");
                $display("~~~~~~~~~ #       #    #   ####    #### ~~~~~~~~~");
                $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
            end else begin
                $display("~~~~~~~~~~~~~~~~~~~ TEST_FAIL ~~~~~~~~~~~~~~~~~~~~");
                $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                $display("~~~~~~~~~~######    ##       #    #     ~~~~~~~~~~");
                $display("~~~~~~~~~~#        #  #      #    #     ~~~~~~~~~~");
                $display("~~~~~~~~~~#####   #    #     #    #     ~~~~~~~~~~");
                $display("~~~~~~~~~~#       ######     #    #     ~~~~~~~~~~");
                $display("~~~~~~~~~~#       #    #     #    #     ~~~~~~~~~~");
                $display("~~~~~~~~~~#       #    #     #    ######~~~~~~~~~~");
                $display("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
                $display("fail testnum = %2d", x3);
                for (r = 0; r < 32; r = r + 1)
                $display("x%2d = 0x%x", r, gpr_value(r));
            end
            // 输出性能指标，方便脚本提取
            $display("PERF_METRIC: CYCLES=%-d INSTS=%-d IPC=%.4f", current_cycle,
                     current_instructions, ipc);
            $display("MUL_METRIC: req=%0d accept=%0d b2b=%0d result=%0d wb_stall=%0d buffer=%0d",
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_req_mul,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_accept,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_back_to_back_accept,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_result_valid,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_wb_stall,
                     alkaid_soc_top_0.u_core.u_exu.u_mul.u_exu_mul_perf_probe.perf_buffer_write);
            $display("WBU_METRIC: mul_alu_conflict=%0d mul_lsu_conflict=%0d mul_fifo=%0d alu_fifo=%0d commit2=%0d mul_write=%0d alu_write=%0d",
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_alu_conflict,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_lsu_conflict,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_fifo_push,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_alu_fifo_push,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_commit2,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_mul_write,
                     alkaid_soc_top_0.u_core.u_wbu.u_wbu_perf_probe.perf_alu_write);
            print_timed_region_metrics();
            $finish;
        end
    end
`endif

    // 该任务用于显示经过整理的测试名称。
    task automatic display_testcase_name;
        integer       i;
        reg     [7:0] ch;
        reg           printing;

        printing = 0;

        // 跳过前导空格和空字符
        for (i = 300; i >= 1; i = i - 1) begin
            ch = testcase[i*8-:8];

            // 如果找到有效字符，开始打印
            if (!printing && ch != " " && ch != 8'h00 && ch != 8'h20) begin
                printing = 1;
            end

            // 如果处于打印模式且碰到结束字符，则停止
            if (printing && (ch == 8'h00 || ch == 8'h0A)) begin
                printing = 0;
                // 完成打印
                break;
            end

            // 处于打印模式且有有效字符时输出
            if (printing && ch >= 8'h20) begin
                $write("%c", ch);
            end
        end
    endtask

    /*
`ifdef JTAGVPI
    wire jtag_TDI;
    wire jtag_TDO;
    wire jtag_TCK;
    wire jtag_TMS;
    assign jtag_TDI = tdi_i;
    assign tdo_o    = jtag_TDO;
    assign jtag_TCK = tck_i;
    assign jtag_TMS = tms_i;
`else
    wire jtag_TDI = 1'b0;
    wire jtag_TDO;
    wire jtag_TCK = 1'b0;
    wire jtag_TMS = 1'b0;
    wire jtag_TRST = 1'b0;
`endif
    */

    // 主时钟64分频，生成低速时钟 lfextclk
    wire       lfextclk;
    reg  [5:0] cnt;
    always @(posedge clk or negedge rst_n) begin
        if (rst_n == 1'b0) begin
            cnt <= 0;
        end else begin
            cnt <= cnt + 1;
        end
    end
    assign lfextclk = cnt[5];

    initial begin
        jyd_gpio0_in = 32'b0;
        jyd_gpio1_in = 32'b0;
        void'($value$plusargs("jyd_sw0=%h", jyd_gpio0_in));
        void'($value$plusargs("jyd_sw1=%h", jyd_gpio1_in));
    end

    // 实例化顶层模块
    alkaid_soc_top alkaid_soc_top_0 (
        .clk            (clk),
        .rst_n          (rst_n),
        .low_speed_clk_i(lfextclk),
        .gpio0_in_i     (jyd_gpio0_in),
        .gpio0_out_o    (jyd_gpio0_out),
        .gpio0_dir_o    (jyd_gpio0_dir),
        .gpio1_in_i     (jyd_gpio1_in),
        .gpio1_out_o    (jyd_gpio1_out),
        .gpio1_dir_o    (jyd_gpio1_dir),
        // 连接异步串行接口端口。
        .uart0_txd_o    (uart_tx),
        .uart0_rxd_i    (uart_rx)
    );

    // 添加可选的寄存器调试输出功能
`ifdef DEBUG_DISPLAY_REGS
    // 监控GPR寄存器写入
    wire        write_gpr_reg = alkaid_soc_top_0.u_core.u_gpr.we_i;
    wire [ 4:0] write_gpr_addr = alkaid_soc_top_0.u_core.u_gpr.waddr_i;

    // 监控CSR寄存器写入
    wire        write_csr_reg = alkaid_soc_top_0.u_core.u_csr.we_i;
    wire [31:0] write_csr_addr = alkaid_soc_top_0.u_core.u_csr.waddr_i;

    always @(posedge clk) begin
        if (write_gpr_reg && (write_gpr_addr == 5'd31)) begin
            $display("\n");
            $display("GPR Register Status:");
            for (r = 0; r < 32; r = r + 1)
            $display("x%2d = 0x%x", r, gpr_value(r));
        end else if (write_csr_reg && (write_csr_addr[11:0] == 12'hc00)) begin
            $display("\n");
            $display("CSR Register Status:");
            $display("cycle = 0x%x", alkaid_soc_top_0.u_core.u_csr.cycle[31:0]);
            $display("cycleh = 0x%x", alkaid_soc_top_0.u_core.u_csr.cycle[63:32]);
            $display("mtvec = 0x%x", alkaid_soc_top_0.u_core.u_csr.mtvec);
            $display("mstatus = 0x%x", alkaid_soc_top_0.u_core.u_csr.mstatus);
            $display("mepc = 0x%x", alkaid_soc_top_0.u_core.u_csr.mepc);
            $display("mie = 0x%x", alkaid_soc_top_0.u_core.u_csr.mie);
            $display("mcause = 0x%x", alkaid_soc_top_0.u_core.u_csr.mcause);
            $display("mscratch = 0x%x", alkaid_soc_top_0.u_core.u_csr.mscratch);
        end
    end
`endif

`ifdef ENABLE_IRQ_MONITOR
    // 监控软件中断信号变化，并打印程序计数器和周期计数值。
    reg swi_last;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            swi_last <= 1'b0;
        end else begin
            if (swi != swi_last) begin
                $display("------------------------------------------------------------");
                $display("swi changed to %b at pc=0x%08x, cycle=%0d", swi, pc, cycle);
                $display("------------------------------------------------------------");
                swi_last <= swi;
            end
        end
    end

    // 监控定时器中断信号变化，并打印程序计数器和周期计数值。
    reg timer_irq_last;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            timer_irq_last <= 1'b0;
        end else begin
            if (timer_irq != timer_irq_last) begin
                $display("------------------------------------------------------------");
                $display("timer_irq changed to %b at pc=0x%08x, cycle=%0d", timer_irq, pc, cycle);
                $display("------------------------------------------------------------");
                timer_irq_last <= timer_irq;
            end
        end
    end
`endif

`ifdef ENABLE_EXT_IRQ_MONITOR
    // 监控中断源与中断有效信号的变化。
    reg [10:0] irq_sources_last;  // 修改为11位
    reg        irq_valid_last;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            irq_sources_last <= 11'b0;  // 修改为11位
            irq_valid_last   <= 1'b0;
        end else begin
            if (irq_sources != irq_sources_last) begin
                $display("------------------------------------------------------------");
                $display("irq_sources changed to %b at pc=0x%08x, cycle=%0d", irq_sources, pc,
                         cycle);
                $display("------------------------------------------------------------");
                irq_sources_last <= irq_sources;
            end
            if (irq_valid != irq_valid_last) begin
                $display("------------------------------------------------------------");
                $display("irq_valid changed to %b at pc=0x%08x, cycle=%0d", irq_valid, pc, cycle);
                $display("------------------------------------------------------------");
                irq_valid_last <= irq_valid;
            end
        end
    end

`endif

endmodule
