`timescale 1ns/1ps

/*
 * Bounded integration harness for a compiler-generated LFM2 static decode.
 *
 * The corresponding C++ driver stops as soon as the NPU has completed the
 * one-time ShortConv state-init program and accepted the first command of the
 * compiler-generated token program.  It intentionally does not call this a
 * full LFM token simulation: completing every command is a separate,
 * long-running validation target.
 */
module tb_npu_rv64_soc_lfm2_static #(
    parameter int NPU_AXI_DATA_WIDTH=256,SYSTEM_AXI_DATA_WIDTH=256,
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
    output logic [63:0] npu_dma_task_start_count_o,
    output logic [63:0] npu_matrix_task_start_count_o,
    output logic [63:0] npu_vector_task_start_count_o,
    output logic [63:0] npu_complex_task_start_count_o,
    output logic [63:0] npu_dma_task_done_count_o,
    output logic [63:0] npu_matrix_task_done_count_o,
    output logic [63:0] npu_vector_task_done_count_o,
    output logic [63:0] npu_complex_task_done_count_o,
    output logic [63:0] npu_dma_active_cycle_count_o,
    output logic [63:0] npu_matrix_active_cycle_count_o,
    output logic [63:0] npu_vector_active_cycle_count_o,
    output logic [63:0] npu_complex_active_cycle_count_o,
    output logic [63:0] npu_any_engine_active_cycle_count_o,
    output logic [63:0] npu_matrix_two_inflight_cycle_count_o,
    output logic [63:0] npu_core_active_cycle_count_o,
    output logic [63:0] npu_axi_read_beat_count_o,
    output logic [63:0] npu_axi_write_beat_count_o,
    output logic npu_program_busy_o,
    output logic npu_program_done_o,
    output logic npu_program_error_o,
    output logic [7:0] npu_program_error_status_o,
    output logic [31:0] npu_program_submitted_count_o,
    output logic [31:0] npu_program_completed_count_o,
    output logic [63:0] cpu_if_pc_o,
    output logic [63:0] cpu_mcause_o,
    output logic [63:0] cpu_minstret_o
);
    npu_rv64_soc_top #(
        .NPU_AXI_DATA_WIDTH(NPU_AXI_DATA_WIDTH),.SYSTEM_AXI_DATA_WIDTH(SYSTEM_AXI_DATA_WIDTH),
        .ENABLE_NPU_AXI(1'b1),
        .ENABLE_DDR_SIM(1'b1),
        .DDR_SIM_ENABLE_TIMING(1'b1),
        .DDR_SIM_T_CCD(1),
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

    initial begin
        $display("SOC_DDR_MODEL enabled=1 timing=1 banks=8 row_bytes=8192 t_rcd=6 t_cl=6 t_rp=6 t_ccd=1");
    end

    assign cpu_if_pc_o = u_dut.u_soc.u_core.u_ifu.u_ifu_ifetch.pc_o;
    assign cpu_mcause_o = u_dut.u_soc.u_core.u_csr.mcause;
    assign cpu_minstret_o = u_dut.u_soc.u_core.u_csr.minstret;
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

    wire dma_task_accept = u_dut.u_npu.dma_task_valid &&
                           u_dut.u_npu.dma_task_ready;
    wire matrix_task_accept = u_dut.u_npu.matrix_task_valid &&
                              u_dut.u_npu.matrix_task_ready;
    wire vector_task_accept = u_dut.u_npu.vector_task_valid &&
                              u_dut.u_npu.vector_task_ready;
    wire complex_task_accept = u_dut.u_npu.complex_task_valid &&
                               u_dut.u_npu.complex_task_ready;
    wire dma_task_done = u_dut.u_npu.dma_done_valid &&
                         u_dut.u_npu.dma_done_ready;
    wire matrix_task_done = u_dut.u_npu.matrix_done_valid &&
                            u_dut.u_npu.matrix_done_ready;
    wire vector_task_done = u_dut.u_npu.vector_done_valid &&
                            u_dut.u_npu.vector_done_ready;
    wire complex_task_done = u_dut.u_npu.complex_done_valid &&
                             u_dut.u_npu.complex_done_ready;
    wire npu_axi_read_beat = u_dut.dma_rvalid && u_dut.dma_rready;
    wire npu_axi_write_beat = u_dut.dma_wvalid && u_dut.dma_wready;
    logic [1:0] dma_task_outstanding_q;
    logic [1:0] matrix_task_outstanding_q;
    logic [1:0] vector_task_outstanding_q;
    logic [1:0] complex_task_outstanding_q;

`ifdef NPU_MIF_TELEMETRY
    assign npu_mif_ar_accept_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.mif_telemetry_ar_accept_count_q;
    assign npu_mif_r_beat_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.mif_telemetry_r_beat_count_q;
    assign npu_mif_ar_stall_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.mif_telemetry_ar_stall_cycle_count_q;
    assign npu_mif_first_r_wait_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.mif_telemetry_first_r_wait_cycle_count_q;
    assign npu_mif_r_gap_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.mif_telemetry_r_gap_cycle_count_q;
    assign npu_mif_r_backpressure_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.mif_telemetry_r_backpressure_cycle_count_q;
    assign npu_mif_active_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.mif_telemetry_active_cycle_count_q;
    assign npu_mif_inter_request_idle_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.mif_telemetry_inter_request_idle_cycle_count_q;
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
            npu_dma_task_start_count_o <= 64'd0;
            npu_matrix_task_start_count_o <= 64'd0;
            npu_vector_task_start_count_o <= 64'd0;
            npu_complex_task_start_count_o <= 64'd0;
            npu_dma_task_done_count_o <= 64'd0;
            npu_matrix_task_done_count_o <= 64'd0;
            npu_vector_task_done_count_o <= 64'd0;
            npu_complex_task_done_count_o <= 64'd0;
            npu_dma_active_cycle_count_o <= 64'd0;
            npu_matrix_active_cycle_count_o <= 64'd0;
            npu_vector_active_cycle_count_o <= 64'd0;
            npu_complex_active_cycle_count_o <= 64'd0;
            npu_any_engine_active_cycle_count_o <= 64'd0;
            npu_matrix_two_inflight_cycle_count_o <= 64'd0;
            npu_core_active_cycle_count_o <= 64'd0;
            npu_axi_read_beat_count_o <= 64'd0;
            npu_axi_write_beat_count_o <= 64'd0;
            dma_task_outstanding_q <= 2'd0;
            matrix_task_outstanding_q <= 2'd0;
            vector_task_outstanding_q <= 2'd0;
            complex_task_outstanding_q <= 2'd0;
        end else begin
            if (u_dut.u_npu.cmd_accepted)
                npu_command_accept_count_o <=
                    npu_command_accept_count_o + 64'd1;
            if (u_dut.u_npu.dma_done_valid &&
                u_dut.u_npu.dma_done_ready)
                npu_dma_done_count_o <= npu_dma_done_count_o + 64'd1;
            if (dma_task_accept)
                npu_dma_task_start_count_o <=
                    npu_dma_task_start_count_o + 64'd1;
            if (matrix_task_accept)
                npu_matrix_task_start_count_o <=
                    npu_matrix_task_start_count_o + 64'd1;
            if (vector_task_accept)
                npu_vector_task_start_count_o <=
                    npu_vector_task_start_count_o + 64'd1;
            if (complex_task_accept)
                npu_complex_task_start_count_o <=
                    npu_complex_task_start_count_o + 64'd1;
            if (dma_task_done)
                npu_dma_task_done_count_o <=
                    npu_dma_task_done_count_o + 64'd1;
            if (matrix_task_done)
                npu_matrix_task_done_count_o <=
                    npu_matrix_task_done_count_o + 64'd1;
            if (vector_task_done)
                npu_vector_task_done_count_o <=
                    npu_vector_task_done_count_o + 64'd1;
            if (complex_task_done)
                npu_complex_task_done_count_o <=
                    npu_complex_task_done_count_o + 64'd1;
            case ({dma_task_accept, dma_task_done})
                2'b10: if (dma_task_outstanding_q != 2'd3)
                    dma_task_outstanding_q <= dma_task_outstanding_q + 2'd1;
                2'b01: if (dma_task_outstanding_q != 2'd0)
                    dma_task_outstanding_q <= dma_task_outstanding_q - 2'd1;
                default: begin end
            endcase
            case ({matrix_task_accept, matrix_task_done})
                2'b10: if (matrix_task_outstanding_q != 2'd2)
                    matrix_task_outstanding_q <=
                        matrix_task_outstanding_q + 2'd1;
                2'b01: if (matrix_task_outstanding_q != 2'd0)
                    matrix_task_outstanding_q <=
                        matrix_task_outstanding_q - 2'd1;
                default: begin end
            endcase
            case ({vector_task_accept, vector_task_done})
                2'b10: if (vector_task_outstanding_q != 2'd3)
                    vector_task_outstanding_q <=
                        vector_task_outstanding_q + 2'd1;
                2'b01: if (vector_task_outstanding_q != 2'd0)
                    vector_task_outstanding_q <=
                        vector_task_outstanding_q - 2'd1;
                default: begin end
            endcase
            case ({complex_task_accept, complex_task_done})
                2'b10: if (complex_task_outstanding_q != 2'd3)
                    complex_task_outstanding_q <=
                        complex_task_outstanding_q + 2'd1;
                2'b01: if (complex_task_outstanding_q != 2'd0)
                    complex_task_outstanding_q <=
                        complex_task_outstanding_q - 2'd1;
                default: begin end
            endcase
            if (dma_task_outstanding_q != 2'd0 || dma_task_accept)
                npu_dma_active_cycle_count_o <=
                    npu_dma_active_cycle_count_o + 64'd1;
            if (matrix_task_outstanding_q != 2'd0 || matrix_task_accept)
                npu_matrix_active_cycle_count_o <=
                    npu_matrix_active_cycle_count_o + 64'd1;
            if (vector_task_outstanding_q != 2'd0 || vector_task_accept)
                npu_vector_active_cycle_count_o <=
                    npu_vector_active_cycle_count_o + 64'd1;
            if (complex_task_outstanding_q != 2'd0 || complex_task_accept)
                npu_complex_active_cycle_count_o <=
                    npu_complex_active_cycle_count_o + 64'd1;
            if (matrix_task_outstanding_q == 2'd2)
                npu_matrix_two_inflight_cycle_count_o <=
                    npu_matrix_two_inflight_cycle_count_o + 64'd1;
            if (!u_dut.npu_core_idle_o)
                npu_core_active_cycle_count_o <=
                    npu_core_active_cycle_count_o + 64'd1;
            if (npu_axi_read_beat)
                npu_axi_read_beat_count_o <=
                    npu_axi_read_beat_count_o + 64'd1;
            if (npu_axi_write_beat)
                npu_axi_write_beat_count_o <=
                    npu_axi_write_beat_count_o + 64'd1;
            if (dma_task_outstanding_q != 2'd0 ||
                matrix_task_outstanding_q != 2'd0 ||
                vector_task_outstanding_q != 2'd0 ||
                complex_task_outstanding_q != 2'd0 ||
                dma_task_accept || matrix_task_accept ||
                vector_task_accept || complex_task_accept)
                npu_any_engine_active_cycle_count_o <=
                    npu_any_engine_active_cycle_count_o + 64'd1;
        end
    end
endmodule
