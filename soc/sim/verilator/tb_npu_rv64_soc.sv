`timescale 1ns/1ps

module tb_npu_rv64_soc #(parameter bit ENABLE_DDR_MODEL=1'b0, parameter int NPU_AXI_DATA_WIDTH=256, SYSTEM_AXI_DATA_WIDTH=256) (
    input  logic clk_i,
    input  logic reset_n_i,
    output logic uart0_txd_o,
    output logic ddr_model_enabled_o,
    output logic [31:0] npu_ddr_read_count_o,
    output logic [7:0] npu_native_dma_task_count_o,
    output logic [31:0] npu_ddr_write_count_o,
    output logic npu_accept_new_cmd_o,
    output logic npu_core_idle_o,
    output logic npu_wdt_reset_req_o,
    output logic npu_irq_o,
    output logic [7:0] npu_command_accept_count_o,
    output logic [7:0] npu_dma_done_count_o,
    output logic [7:0] npu_matrix_done_count_o,
    output logic [63:0] cpu_if_pc_o,
    output logic [63:0] cpu_dispatch_pc_o,
    output logic [31:0] cpu_if_inst_o,
    output logic cpu_if_inst_valid_o,
    output logic [63:0] cpu_x10_o,
    output logic [63:0] cpu_x14_o,
    output logic [63:0] cpu_x15_o,
    output logic [63:0] cpu_x16_o,
    output logic [63:0] cpu_mtvec_o,
    output logic [63:0] cpu_mepc_o,
    output logic [63:0] cpu_mcause_o,
    output logic [63:0] cpu_x1_o,
    output logic [63:0] cpu_x2_o,
    output logic [3:0] cpu_ctrl_stall_o,
    output logic cpu_dispatch_stall_o,
    output logic cpu_irs_stall_o,
    output logic [3:0] cpu_axi_state_o
);
    npu_rv64_soc_top #(
        .ENABLE_NPU_AXI(1'b1),
        .NPU_AXI_DATA_WIDTH(NPU_AXI_DATA_WIDTH),.SYSTEM_AXI_DATA_WIDTH(SYSTEM_AXI_DATA_WIDTH),
        .ENABLE_DDR_SIM(ENABLE_DDR_MODEL),
        .INIT_ITCM(1'b1),
        .ITCM_INIT_FILE(
            "soc/sw/apps/tiny_aot/build/npu_soc_smoke_itcm.mem"),
        .INIT_DTCM(1'b1),
        .DTCM_INIT_FILE(
            "soc/sw/apps/tiny_aot/build/npu_soc_smoke_dtcm.mem")
    ) u_dut (
        .clk_i(clk_i),
        .reset_n_i(reset_n_i),
        .low_speed_clk_i(clk_i),
        .uart0_rxd_i(1'b1),
        .uart0_txd_o(uart0_txd_o),
        .npu_accept_new_cmd_o(npu_accept_new_cmd_o),
        .npu_core_idle_o(npu_core_idle_o),
        .npu_wdt_reset_req_o(npu_wdt_reset_req_o),
        .npu_irq_o(npu_irq_o)
    );

    assign ddr_model_enabled_o = ENABLE_DDR_MODEL;

    assign cpu_if_pc_o = u_dut.u_soc.u_core.u_ifu.u_ifu_ifetch.pc_o;
    assign cpu_dispatch_pc_o = u_dut.u_soc.u_core.u_dispatch.pipe_inst_addr_o;
    assign cpu_if_inst_o = u_dut.u_soc.u_core.u_ifu.inst_o;
    assign cpu_if_inst_valid_o = u_dut.u_soc.u_core.u_ifu.inst_valid_o;
    assign cpu_x10_o = u_dut.u_soc.u_core.u_gpr.regs_rp1[10];
    assign cpu_x1_o = u_dut.u_soc.u_core.u_gpr.regs_rp1[1];
    assign cpu_x2_o = u_dut.u_soc.u_core.u_gpr.regs_rp1[2];
    assign cpu_x14_o = u_dut.u_soc.u_core.u_gpr.regs_rp1[14];
    assign cpu_x15_o = u_dut.u_soc.u_core.u_gpr.regs_rp1[15];
    assign cpu_x16_o = u_dut.u_soc.u_core.u_gpr.regs_rp1[16];
    assign cpu_mtvec_o = u_dut.u_soc.u_core.u_csr.mtvec;
    assign cpu_mepc_o = u_dut.u_soc.u_core.u_csr.mepc;
    assign cpu_mcause_o = u_dut.u_soc.u_core.u_csr.mcause;
    assign cpu_ctrl_stall_o = u_dut.u_soc.u_core.ctrl_stall_flag_o;
    assign cpu_dispatch_stall_o = u_dut.u_soc.u_core.dispatch_stall_flag_o;
    assign cpu_irs_stall_o = u_dut.u_soc.u_core.idu_irs_stall_flag_o;
    assign cpu_axi_state_o = {
        u_dut.u_soc.u_core.M0_AXI_ARVALID,
        u_dut.u_soc.u_core.M0_AXI_ARREADY,
        u_dut.u_soc.u_core.M1_AXI_ARVALID,
        u_dut.u_soc.u_core.M1_AXI_ARREADY
    };

    always_ff @(posedge clk_i or negedge reset_n_i) begin
        if (!reset_n_i) begin
            npu_ddr_read_count_o <= 0;
            npu_native_dma_task_count_o<=0;
            npu_ddr_write_count_o <= 0;
            npu_command_accept_count_o <= 8'd0;
            npu_dma_done_count_o <= 8'd0;
            npu_matrix_done_count_o <= 8'd0;
        end else begin
            if(u_dut.u_npu.u_engine_cluster.u_dma_engine.task_fire &&
               u_dut.u_npu.u_engine_cluster.u_dma_engine.eligible)
                npu_native_dma_task_count_o<=npu_native_dma_task_count_o+1'b1;
            if (u_dut.u_npu.m_axi_arvalid_o && u_dut.u_npu.m_axi_arready_i &&
                u_dut.u_npu.m_axi_araddr_o >= 64'h10_00000000)
                npu_ddr_read_count_o <= npu_ddr_read_count_o + 1'b1;
            if (u_dut.u_npu.m_axi_awvalid_o && u_dut.u_npu.m_axi_awready_i &&
                u_dut.u_npu.m_axi_awaddr_o >= 64'h10_00000000)
                npu_ddr_write_count_o <= npu_ddr_write_count_o + 1'b1;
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
    // 失败时保留首个 NPU 完成状态，便于区分数值错误、地址错误与驱动等待。
    always @(posedge clk_i) if(reset_n_i)begin
      if(u_dut.u_npu.completion_valid && u_dut.u_npu.completion_ready &&
         u_dut.u_npu.completion_status!=0)
        $display("SOC_NPU_ERROR id=%0d engine=%0d opcode=%h status=%0d fault=%h",
          u_dut.u_npu.completion_command_id,u_dut.u_npu.completion_engine,
          u_dut.u_npu.completion_opcode,u_dut.u_npu.completion_status,
          u_dut.u_npu.completion_fault_addr);
    end
endmodule
