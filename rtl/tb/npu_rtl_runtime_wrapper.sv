`timescale 1ns/1ps

module npu_rtl_runtime_wrapper #(
    parameter int unsigned AXI_S_ID_W = 8,
    parameter int unsigned AXI_S_ADDR_W = 24,
    parameter int unsigned AXI_M_ID_W = 8,
    parameter int unsigned AXI_M_ADDR_W = 40,
    parameter longint unsigned SYSTEM_MEMORY_BYTES = 32 * 1024 * 1024
) (
    input  logic                       core_clk_i,
    input  logic                       reset_n,

    input  logic [AXI_S_ID_W-1:0]      s_axi_awid_i,
    input  logic [AXI_S_ADDR_W-1:0]    s_axi_awaddr_i,
    input  logic [7:0]                 s_axi_awlen_i,
    input  logic [2:0]                 s_axi_awsize_i,
    input  logic [1:0]                 s_axi_awburst_i,
    input  logic                       s_axi_awlock_i,
    input  logic [3:0]                 s_axi_awcache_i,
    input  logic [2:0]                 s_axi_awprot_i,
    input  logic [3:0]                 s_axi_awqos_i,
    input  logic                       s_axi_awvalid_i,
    output logic                       s_axi_awready_o,
    input  logic [63:0]                s_axi_wdata_i,
    input  logic [7:0]                 s_axi_wstrb_i,
    input  logic                       s_axi_wlast_i,
    input  logic                       s_axi_wvalid_i,
    output logic                       s_axi_wready_o,
    output logic [AXI_S_ID_W-1:0]      s_axi_bid_o,
    output logic [1:0]                 s_axi_bresp_o,
    output logic                       s_axi_bvalid_o,
    input  logic                       s_axi_bready_i,

    input  logic [AXI_S_ID_W-1:0]      s_axi_arid_i,
    input  logic [AXI_S_ADDR_W-1:0]    s_axi_araddr_i,
    input  logic [7:0]                 s_axi_arlen_i,
    input  logic [2:0]                 s_axi_arsize_i,
    input  logic [1:0]                 s_axi_arburst_i,
    input  logic                       s_axi_arlock_i,
    input  logic [3:0]                 s_axi_arcache_i,
    input  logic [2:0]                 s_axi_arprot_i,
    input  logic [3:0]                 s_axi_arqos_i,
    input  logic                       s_axi_arvalid_i,
    output logic                       s_axi_arready_o,
    output logic [AXI_S_ID_W-1:0]      s_axi_rid_o,
    output logic [63:0]                s_axi_rdata_o,
    output logic [1:0]                 s_axi_rresp_o,
    output logic                       s_axi_rlast_o,
    output logic                       s_axi_rvalid_o,
    input  logic                       s_axi_rready_i,

    output logic                       accept_new_cmd_o,
    output logic                       core_idle_o,
    output logic                       soft_reset_done_o,
    output logic                       protocol_error_o,
    output logic [15:0]                task_occupancy_o,
    output logic [7:0]                 command_accept_count_o,
    output logic [7:0]                 scheduler_admit_count_o,
    output logic [7:0]                 completion_count_o,
    output logic                       scheduler_command_valid_o,
    output logic                       scheduler_command_ready_o,
    output logic [63:0]                cycle_count_o,
    output logic [63:0]                memory_read_count_o,
    output logic [63:0]                memory_write_count_o
);

    logic noc_clk_i;
    logic dvfs_prepare_req_i;
    logic dvfs_prepare_ack_o;
    logic soft_reset_req_i;
    logic power_down_req_i;
    logic power_down_ack_o;
    logic [7:0] module_clk_active_o;
    logic wdt_reset_req_o;
    logic irq_done_o;
    logic irq_exception_o;
    logic irq_error_o;

    logic [AXI_M_ID_W-1:0] m_axi_awid_o;
    logic [AXI_M_ADDR_W-1:0] m_axi_awaddr_o;
    logic [7:0] m_axi_awlen_o;
    logic [2:0] m_axi_awsize_o;
    logic [1:0] m_axi_awburst_o;
    logic m_axi_awlock_o;
    logic [3:0] m_axi_awcache_o;
    logic [2:0] m_axi_awprot_o;
    logic [3:0] m_axi_awqos_o;
    logic m_axi_awvalid_o;
    logic m_axi_awready_i;
    logic [63:0] m_axi_wdata_o;
    logic [7:0] m_axi_wstrb_o;
    logic m_axi_wlast_o;
    logic m_axi_wvalid_o;
    logic m_axi_wready_i;
    logic [AXI_M_ID_W-1:0] m_axi_bid_i;
    logic [1:0] m_axi_bresp_i;
    logic m_axi_bvalid_i;
    logic m_axi_bready_o;
    logic [AXI_M_ID_W-1:0] m_axi_arid_o;
    logic [AXI_M_ADDR_W-1:0] m_axi_araddr_o;
    logic [7:0] m_axi_arlen_o;
    logic [2:0] m_axi_arsize_o;
    logic [1:0] m_axi_arburst_o;
    logic m_axi_arlock_o;
    logic [3:0] m_axi_arcache_o;
    logic [2:0] m_axi_arprot_o;
    logic [3:0] m_axi_arqos_o;
    logic m_axi_arvalid_o;
    logic m_axi_arready_i;
    logic [AXI_M_ID_W-1:0] m_axi_rid_i;
    logic [63:0] m_axi_rdata_i;
    logic [1:0] m_axi_rresp_i;
    logic m_axi_rlast_i;
    logic m_axi_rvalid_i;
    logic m_axi_rready_o;

    assign noc_clk_i = core_clk_i;
    assign dvfs_prepare_req_i = 1'b0;
    assign soft_reset_req_i = 1'b0;
    assign power_down_req_i = 1'b0;
    assign task_occupancy_o = dut.task_occupancy;
    assign scheduler_command_valid_o = dut.cfe_ts_cmd_valid;
    assign scheduler_command_ready_o = dut.cfe_ts_cmd_ready;

    always_ff @(posedge core_clk_i or negedge reset_n) begin
        if (!reset_n) begin
            cycle_count_o <= 64'd0;
            command_accept_count_o <= 8'd0;
            scheduler_admit_count_o <= 8'd0;
            completion_count_o <= 8'd0;
        end else begin
            cycle_count_o <= cycle_count_o + 1'b1;
            if (dut.cmd_accepted)
                command_accept_count_o <= command_accept_count_o + 1'b1;
            if (dut.cfe_ts_cmd_valid && dut.cfe_ts_cmd_ready)
                scheduler_admit_count_o <= scheduler_admit_count_o + 1'b1;
            if (dut.completion_valid && dut.completion_ready)
                completion_count_o <= completion_count_o + 1'b1;
        end
    end

    npu_single_core_top #(
        .AXI_S_ID_W(AXI_S_ID_W),
        .AXI_S_ADDR_W(AXI_S_ADDR_W),
        .AXI_M_ID_W(AXI_M_ID_W),
        .AXI_M_ADDR_W(AXI_M_ADDR_W),
        .L1_BYTES(1 << 20),
        .L1_BANKS(16),
        .TASK_SLOTS(8),
        .EVENT_COUNT(255)
    ) dut (.*);

    npu_rtl_dpi_axi_memory #(
        .AXI_ID_W(AXI_M_ID_W),
        .AXI_ADDR_W(AXI_M_ADDR_W),
        .MEM_BYTES(SYSTEM_MEMORY_BYTES)
    ) u_system_memory (
        .clk_i(core_clk_i),
        .reset_n(reset_n),
        .backpressure_enable_i(1'b1),
        .s_axi_awid_i(m_axi_awid_o),
        .s_axi_awaddr_i(m_axi_awaddr_o),
        .s_axi_awlen_i(m_axi_awlen_o),
        .s_axi_awsize_i(m_axi_awsize_o),
        .s_axi_awburst_i(m_axi_awburst_o),
        .s_axi_awlock_i(m_axi_awlock_o),
        .s_axi_awcache_i(m_axi_awcache_o),
        .s_axi_awprot_i(m_axi_awprot_o),
        .s_axi_awqos_i(m_axi_awqos_o),
        .s_axi_awvalid_i(m_axi_awvalid_o),
        .s_axi_awready_o(m_axi_awready_i),
        .s_axi_wdata_i(m_axi_wdata_o),
        .s_axi_wstrb_i(m_axi_wstrb_o),
        .s_axi_wlast_i(m_axi_wlast_o),
        .s_axi_wvalid_i(m_axi_wvalid_o),
        .s_axi_wready_o(m_axi_wready_i),
        .s_axi_bid_o(m_axi_bid_i),
        .s_axi_bresp_o(m_axi_bresp_i),
        .s_axi_bvalid_o(m_axi_bvalid_i),
        .s_axi_bready_i(m_axi_bready_o),
        .s_axi_arid_i(m_axi_arid_o),
        .s_axi_araddr_i(m_axi_araddr_o),
        .s_axi_arlen_i(m_axi_arlen_o),
        .s_axi_arsize_i(m_axi_arsize_o),
        .s_axi_arburst_i(m_axi_arburst_o),
        .s_axi_arlock_i(m_axi_arlock_o),
        .s_axi_arcache_i(m_axi_arcache_o),
        .s_axi_arprot_i(m_axi_arprot_o),
        .s_axi_arqos_i(m_axi_arqos_o),
        .s_axi_arvalid_i(m_axi_arvalid_o),
        .s_axi_arready_o(m_axi_arready_i),
        .s_axi_rid_o(m_axi_rid_i),
        .s_axi_rdata_o(m_axi_rdata_i),
        .s_axi_rresp_o(m_axi_rresp_i),
        .s_axi_rlast_o(m_axi_rlast_i),
        .s_axi_rvalid_o(m_axi_rvalid_i),
        .s_axi_rready_i(m_axi_rready_o),
        .read_handshake_count_o(memory_read_count_o),
        .write_handshake_count_o(memory_write_count_o),
        .protocol_error_o(protocol_error_o)
    );

    logic unused_status;
    assign unused_status = ^{
        dvfs_prepare_ack_o,
        soft_reset_done_o,
        power_down_ack_o,
        module_clk_active_o,
        wdt_reset_req_o,
        irq_done_o,
        irq_exception_o,
        irq_error_o
    };

endmodule
