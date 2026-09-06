`timescale 1ns/1ps

module tb_npu_rv64_soc_llm (
    input  logic clk_i,
    input  logic reset_n_i,
    output logic uart0_txd_o,
    output logic [63:0] cpu_if_pc_o,
    output logic [63:0] cpu_mcause_o
);
    npu_rv64_soc_top #(
        .ENABLE_DDR_SIM(1'b1),
        .DDR_SIM_ENABLE_TIMING(1'b0),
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
        .npu_irq_done_o(),
        .npu_irq_exception_o(),
        .npu_irq_error_o()
    );

    assign cpu_if_pc_o = u_dut.u_soc.u_core.u_ifu.u_ifu_ifetch.pc_o;
    assign cpu_mcause_o = u_dut.u_soc.u_core.u_csr.mcause;
endmodule
