`timescale 1ns/1ps

module tb_npu_rv64_soc_llm #(parameter int NPU_AXI_DATA_WIDTH=256,SYSTEM_AXI_DATA_WIDTH=256) (
    input  logic clk_i,
    input  logic reset_n_i,
    output logic uart0_txd_o,
    output logic [7:0] npu_command_accept_count_o,
    output logic [7:0] npu_dma_done_count_o,
    output logic [7:0] npu_matrix_done_count_o,
    output logic [63:0] cpu_if_pc_o,
    output logic [63:0] cpu_mcause_o
);
    npu_rv64_soc_top #(
        .NPU_AXI_DATA_WIDTH(NPU_AXI_DATA_WIDTH),.SYSTEM_AXI_DATA_WIDTH(SYSTEM_AXI_DATA_WIDTH),
        .ENABLE_NPU_AXI(1'b1),
        .ENABLE_DDR_SIM(1'b1),
        .DDR_SIM_ENABLE_TIMING(1'b1),
        .DDR_SIM_T_CCD(1),
        .INIT_ITCM(1'b1),
        .ITCM_INIT_FILE(
            "soc/sw/apps/qwen3_checkpoint/build/qwen3_checkpoint_itcm.mem"),
        .INIT_DTCM(1'b1),
        .DTCM_INIT_FILE(
            "soc/sw/apps/qwen3_checkpoint/build/qwen3_checkpoint_dtcm.mem")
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

    always_ff @(posedge clk_i or negedge reset_n_i) begin
        if (!reset_n_i) begin
            npu_command_accept_count_o <= 8'd0;
            npu_dma_done_count_o <= 8'd0;
            npu_matrix_done_count_o <= 8'd0;
        end else begin
            if (u_dut.u_npu.cmd_accepted)
                npu_command_accept_count_o <=
                    npu_command_accept_count_o + 1'b1;
            if (u_dut.u_npu.dma_done_valid &&
                u_dut.u_npu.dma_done_ready)
                npu_dma_done_count_o <= npu_dma_done_count_o + 1'b1;
            if (u_dut.u_npu.matrix_done_valid &&
                u_dut.u_npu.matrix_done_ready)
                npu_matrix_done_count_o <= npu_matrix_done_count_o + 1'b1;
        end
    end
endmodule
