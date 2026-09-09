`timescale 1ns/1ps

/*
 * Bounded integration harness for a compiler-generated LFM2 static decode.
 *
 * The corresponding C++ driver stops as soon as the NPU has completed the
 * one-time ShortConv state-init program and accepted the first command of the
 * 91,710-command token program.  It intentionally does not call this a full
 * LFM token simulation: completing every command is a separate, long-running
 * validation target.
 */
module tb_npu_rv64_soc_lfm2_static #(
    parameter string ITCM_INIT_FILE =
        "soc/sw/apps/lfm2_decode/build/lfm2_decode_itcm.mem",
    parameter string DTCM_INIT_FILE =
        "soc/sw/apps/lfm2_decode/build/lfm2_decode_dtcm.mem"
) (
    input  logic clk_i,
    input  logic reset_n_i,
    output logic uart0_txd_o,
    output logic [63:0] npu_command_accept_count_o,
    output logic [63:0] npu_dma_done_count_o,
    output logic [63:0] npu_mif_ar_accept_count_o,
    output logic [63:0] npu_mif_r_beat_count_o,
    output logic [63:0] npu_mif_ar_stall_cycle_count_o,
    output logic [63:0] npu_mif_first_r_wait_cycle_count_o,
    output logic [63:0] npu_mif_r_gap_cycle_count_o,
    output logic [63:0] npu_mif_r_backpressure_cycle_count_o,
    output logic [63:0] npu_mif_active_cycle_count_o,
    output logic [63:0] npu_mif_inter_request_idle_cycle_count_o,
    output logic [63:0] npu_mif_dma_request_count_o,
    output logic [63:0] npu_mif_program_request_count_o,
    output logic [63:0] npu_mif_dma_owner_active_cycle_count_o,
    output logic [63:0] npu_mif_program_owner_active_cycle_count_o,
    output logic [63:0] npu_mif_dma_wait_cycle_count_o,
    output logic [63:0] npu_mif_program_wait_cycle_count_o,
    output logic npu_mif_outstanding_o,
    output logic npu_mif_owner_program_o,
    output logic [31:0] npu_matrix_pe_issue_count_o,
    output logic [31:0] npu_vector_pe_issue_count_o,
    output logic [31:0] npu_matrix_pe_wait_cycle_count_o,
    output logic [31:0] npu_vector_pe_wait_cycle_count_o,
    output logic [31:0] npu_pe_conflict_cycle_count_o,
    output logic [31:0] npu_pe_idle_cycle_count_o,
    output logic npu_program_busy_o,
    output logic npu_program_done_o,
    output logic npu_program_error_o,
    output logic [7:0] npu_program_error_status_o,
    output logic [31:0] npu_program_submitted_count_o,
    output logic [31:0] npu_program_completed_count_o,
    output logic [63:0] cpu_if_pc_o,
    output logic [63:0] cpu_mcause_o
);
    npu_rv64_soc_top #(
        .ENABLE_NPU_AXI(1'b1),
        .ENABLE_DDR_SIM(1'b1),
        .DDR_SIM_ENABLE_TIMING(1'b0),
        .INIT_ITCM(1'b1),
        .ITCM_INIT_FILE(ITCM_INIT_FILE),
        .INIT_DTCM(1'b1),
        .DTCM_INIT_FILE(DTCM_INIT_FILE)
    ) u_dut (
        .clk_i(clk_i),
        .reset_n_i(reset_n_i),
        .low_speed_clk_i(clk_i),
        .uart0_rxd_i(1'b1),
        .uart0_txd_o(uart0_txd_o),
        .npu_accept_new_cmd_o(),
        .npu_core_idle_o(),
        .npu_wdt_reset_req_o(),
        .npu_irq_o()
    );

    assign cpu_if_pc_o = u_dut.u_soc.u_core.u_ifu.u_ifu_ifetch.pc_o;
    assign cpu_mcause_o = u_dut.u_soc.u_core.u_csr.mcause;
    assign npu_program_busy_o = u_dut.u_npu.program_busy;
    assign npu_program_done_o = u_dut.u_npu.program_done;
    assign npu_program_error_o = u_dut.u_npu.program_error;
    assign npu_program_error_status_o = u_dut.u_npu.program_error_status;
    assign npu_program_submitted_count_o =
        u_dut.u_npu.program_submitted_count;
    assign npu_program_completed_count_o =
        u_dut.u_npu.program_completed_count;
    assign npu_matrix_pe_issue_count_o =
        u_dut.u_npu.mv_matrix_pe_grant_count;
    assign npu_vector_pe_issue_count_o =
        u_dut.u_npu.mv_vector_pe_grant_count;
    assign npu_matrix_pe_wait_cycle_count_o =
        u_dut.u_npu.mv_matrix_pe_wait_cycle_count;
    assign npu_vector_pe_wait_cycle_count_o =
        u_dut.u_npu.mv_vector_pe_wait_cycle_count;
    assign npu_pe_conflict_cycle_count_o =
        u_dut.u_npu.mv_pe_conflict_cycle_count;
    assign npu_pe_idle_cycle_count_o =
        u_dut.u_npu.mv_pe_idle_cycle_count;

`ifdef NPU_MIF_TELEMETRY
    assign npu_mif_ar_accept_count_o =
        u_dut.u_npu.u_axi_mif_master.mif_telemetry_ar_accept_count_q;
    assign npu_mif_r_beat_count_o =
        u_dut.u_npu.u_axi_mif_master.mif_telemetry_r_beat_count_q;
    assign npu_mif_ar_stall_cycle_count_o =
        u_dut.u_npu.u_axi_mif_master.mif_telemetry_ar_stall_cycle_count_q;
    assign npu_mif_first_r_wait_cycle_count_o =
        u_dut.u_npu.u_axi_mif_master.mif_telemetry_first_r_wait_cycle_count_q;
    assign npu_mif_r_gap_cycle_count_o =
        u_dut.u_npu.u_axi_mif_master.mif_telemetry_r_gap_cycle_count_q;
    assign npu_mif_r_backpressure_cycle_count_o =
        u_dut.u_npu.u_axi_mif_master.mif_telemetry_r_backpressure_cycle_count_q;
    assign npu_mif_active_cycle_count_o =
        u_dut.u_npu.u_axi_mif_master.mif_telemetry_active_cycle_count_q;
    assign npu_mif_inter_request_idle_cycle_count_o =
        u_dut.u_npu.u_axi_mif_master.mif_telemetry_inter_request_idle_cycle_count_q;
    assign npu_mif_dma_request_count_o =
        u_dut.u_npu.u_mif_arbiter.mif_telemetry_client0_request_count_q;
    assign npu_mif_program_request_count_o =
        u_dut.u_npu.u_mif_arbiter.mif_telemetry_client1_request_count_q;
    assign npu_mif_dma_owner_active_cycle_count_o =
        u_dut.u_npu.u_mif_arbiter.mif_telemetry_owner0_active_cycle_count_q;
    assign npu_mif_program_owner_active_cycle_count_o =
        u_dut.u_npu.u_mif_arbiter.mif_telemetry_owner1_active_cycle_count_q;
    assign npu_mif_dma_wait_cycle_count_o =
        u_dut.u_npu.u_mif_arbiter.mif_telemetry_client0_wait_cycle_count_q;
    assign npu_mif_program_wait_cycle_count_o =
        u_dut.u_npu.u_mif_arbiter.mif_telemetry_client1_wait_cycle_count_q;
    assign npu_mif_outstanding_o = u_dut.u_npu.u_mif_arbiter.active_q;
    assign npu_mif_owner_program_o = u_dut.u_npu.u_mif_arbiter.active_q &&
                                      u_dut.u_npu.u_mif_arbiter.owner_q;
`else
    assign npu_mif_ar_accept_count_o = 64'd0;
    assign npu_mif_r_beat_count_o = 64'd0;
    assign npu_mif_ar_stall_cycle_count_o = 64'd0;
    assign npu_mif_first_r_wait_cycle_count_o = 64'd0;
    assign npu_mif_r_gap_cycle_count_o = 64'd0;
    assign npu_mif_r_backpressure_cycle_count_o = 64'd0;
    assign npu_mif_active_cycle_count_o = 64'd0;
    assign npu_mif_inter_request_idle_cycle_count_o = 64'd0;
    assign npu_mif_dma_request_count_o = 64'd0;
    assign npu_mif_program_request_count_o = 64'd0;
    assign npu_mif_dma_owner_active_cycle_count_o = 64'd0;
    assign npu_mif_program_owner_active_cycle_count_o = 64'd0;
    assign npu_mif_dma_wait_cycle_count_o = 64'd0;
    assign npu_mif_program_wait_cycle_count_o = 64'd0;
    assign npu_mif_outstanding_o = 1'b0;
    assign npu_mif_owner_program_o = 1'b0;
`endif

    always_ff @(posedge clk_i or negedge reset_n_i) begin
        if (!reset_n_i) begin
            npu_command_accept_count_o <= 64'd0;
            npu_dma_done_count_o <= 64'd0;
        end else begin
            if (u_dut.u_npu.cmd_accepted)
                npu_command_accept_count_o <=
                    npu_command_accept_count_o + 64'd1;
            if (u_dut.u_npu.dma_done_valid &&
                u_dut.u_npu.dma_done_ready)
                npu_dma_done_count_o <= npu_dma_done_count_o + 64'd1;
        end
    end
endmodule
