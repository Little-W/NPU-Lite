`timescale 1ns/1ps

module tb_npu_single_core;

    import npu_rtl_pkg::*;

`ifdef NPU_TVM_MODEL_E2E
    import "DPI-C" function int tvm_dpi_i8_mac(
        input int accumulator,
        input int lhs,
        input int rhs
    );
    import "DPI-C" function int tvm_dpi_i32_add(
        input int lhs,
        input int rhs
    );
    import "DPI-C" function int tvm_dpi_model_reset();
    import "DPI-C" function int tvm_dpi_model_load(
        input string reference_file
    );
    import "DPI-C" function int tvm_dpi_model_set_npu_output(
        input int index,
        input int value
    );
    import "DPI-C" function int tvm_dpi_model_run();
    import "DPI-C" function int tvm_dpi_model_output_count();
    import "DPI-C" function int tvm_dpi_model_get_output(input int index);
`elsif NPU_TVM_LARGE_MATRIX_E2E
    import "DPI-C" function int tvm_dpi_i8_mac(
        input int accumulator,
        input int lhs,
        input int rhs
    );
`endif

    localparam int unsigned AXI_S_ID_W = 8;
    localparam int unsigned AXI_S_ADDR_W = 24;
    localparam int unsigned AXI_M_ID_W = 8;
    localparam int unsigned AXI_M_ADDR_W = 40;
`ifdef NPU_TVM_MODEL_E2E
    localparam int unsigned TB_L1_BYTES = 1 << 20;
    localparam int unsigned TB_SYSTEM_MEMORY_BYTES = 1 << 21;
    localparam int unsigned TB_CTL_POLL_LIMIT = 20000000;
    localparam longint unsigned TB_BATCH_FENCE_TIMEOUT = 500000000;
`elsif NPU_TVM_LARGE_MATRIX_E2E
    localparam int unsigned TB_L1_BYTES = 1 << 20;
    localparam int unsigned TB_SYSTEM_MEMORY_BYTES = 1 << 21;
    localparam int unsigned TB_CTL_POLL_LIMIT = 20000000;
    localparam longint unsigned TB_BATCH_FENCE_TIMEOUT = 500000000;
    localparam int unsigned TB_TVM_MATRIX_ROWS = 64;
    localparam int unsigned TB_TVM_MATRIX_INNER = 1024;
    localparam int unsigned TB_TVM_MATRIX_COLUMNS = 64;
    localparam int unsigned TB_TVM_MATRIX_M_TILE = 16;
    localparam int unsigned TB_TVM_MATRIX_N_TILE = 16;
`elsif NPU_LARGE_MATRIX_TRANSFORMER_E2E
    localparam int unsigned TB_L1_BYTES = 1 << 20;
    localparam int unsigned TB_SYSTEM_MEMORY_BYTES = 1 << 21;
    localparam int unsigned TB_CTL_POLL_LIMIT = 20000000;
    localparam longint unsigned TB_BATCH_FENCE_TIMEOUT = 500000000;
`elsif NPU_FINITE_L1_TRANSFORMER_E2E
    localparam int unsigned TB_L1_BYTES = 1 << 15;
    localparam int unsigned TB_SYSTEM_MEMORY_BYTES = 1 << 20;
    localparam int unsigned TB_CTL_POLL_LIMIT = 2000000;
    localparam longint unsigned TB_BATCH_FENCE_TIMEOUT = 30000000;
`elsif NPU_MILLION_TRANSFORMER_E2E
    localparam int unsigned TB_L1_BYTES = 1 << 20;
    localparam int unsigned TB_SYSTEM_MEMORY_BYTES = 1 << 21;
    localparam int unsigned TB_CTL_POLL_LIMIT = 6000000;
    localparam longint unsigned TB_BATCH_FENCE_TIMEOUT = 80000000;
`elsif NPU_LARGE_TRANSFORMER_E2E
    localparam int unsigned TB_L1_BYTES = 1 << 20;
    localparam int unsigned TB_SYSTEM_MEMORY_BYTES = 1 << 21;
    localparam int unsigned TB_CTL_POLL_LIMIT = 1000000;
    localparam longint unsigned TB_BATCH_FENCE_TIMEOUT = 20000000;
`elsif NPU_TRANSFORMER_E2E
    localparam int unsigned TB_L1_BYTES = 1 << 15;
    localparam int unsigned TB_SYSTEM_MEMORY_BYTES = 1 << 18;
    localparam int unsigned TB_CTL_POLL_LIMIT = 20000;
    localparam longint unsigned TB_BATCH_FENCE_TIMEOUT = 500000;
`else
    localparam int unsigned TB_L1_BYTES = 1 << 12;
    localparam int unsigned TB_SYSTEM_MEMORY_BYTES = 1 << 14;
    localparam int unsigned TB_CTL_POLL_LIMIT = 20000;
`endif

    localparam logic [23:0] CSR_CORE_CONTROL = 24'h000040;
`ifdef NPU_TRANSFORMER_E2E
    localparam logic [23:0] CSR_INPUT_BASE = 24'h000058;
    localparam logic [23:0] CSR_WEIGHT_BASE = 24'h000060;
    localparam logic [23:0] CSR_WORK_BASE = 24'h000068;
    localparam logic [23:0] CSR_OUTPUT_BASE = 24'h000070;
    localparam logic [23:0] CSR_KV_BASE = 24'h000078;
    localparam logic [23:0] CSR_M_AXI_ADDR_BASE = 24'h000080;
    localparam logic [23:0] CSR_M_AXI_ADDR_LIMIT = 24'h000088;
`endif
    localparam logic [23:0] CSR_L1_HOST_ACCESS_CONTROL = 24'h0000f0;
    localparam logic [23:0] CSR_PROGRAM_ADDR = 24'h000300;
    localparam logic [23:0] CSR_PROGRAM_COMMAND_COUNT = 24'h000308;
    localparam logic [23:0] CSR_PROGRAM_CONTROL = 24'h000310;
    localparam logic [23:0] CSR_PROGRAM_STATUS = 24'h000318;
    localparam logic [23:0] CSR_PROGRAM_SUBMITTED = 24'h000320;
    localparam logic [23:0] CSR_PROGRAM_COMPLETED = 24'h000328;
    localparam logic [23:0] CMD_FIFO_DATA = 24'h020000;
    localparam logic [23:0] CMD_RSP_FIFO = 24'h020008;
    localparam logic [23:0] CTL_ARG0 = 24'h020020;
    localparam logic [23:0] CTL_ARG1 = 24'h020028;
    localparam logic [23:0] CTL_START = 24'h020030;
    localparam logic [23:0] CTL_STATUS = 24'h020038;
    localparam logic [23:0] CTL_RESULT = 24'h020040;
    localparam logic [23:0] CTL_CANCEL = 24'h020048;
    localparam logic [23:0] L1_AXI_BASE = 24'h100000;

    logic core_clk_i;
    logic noc_clk_i;
    logic reset_n;
    logic [63:0] s_axis_eth_rx_tdata_i;
    logic [7:0] s_axis_eth_rx_tkeep_i;
    logic s_axis_eth_rx_tlast_i;
    logic s_axis_eth_rx_tvalid_i;
    logic s_axis_eth_rx_tready_o;
    logic external_axis_dma_start_i;
    logic [47:0] external_axis_dma_dst_addr_i;
    logic [20:0] external_axis_dma_byte_count_i;
    logic external_axis_dma_ready_o;
    logic external_axis_dma_active_o;
    logic external_axis_dma_done_o;
    logic external_axis_dma_protocol_error_o;
    logic external_axis_dma_bus_error_o;
    logic [2:0] external_axis_dma_bus_error_status_o;
    logic [47:0] external_axis_dma_fault_addr_o;
    logic dvfs_prepare_req_i;
    logic dvfs_prepare_ack_o;
    logic soft_reset_req_i;
    logic soft_reset_done_o;
    logic power_down_req_i;
    logic power_down_ack_o;
    logic accept_new_cmd_o;
    logic core_idle_o;
    logic [7:0] module_clk_active_o;
    logic wdt_reset_req_o;
    logic irq_done_o;
    logic irq_exception_o;
    logic irq_error_o;
    logic [63:0] matrix_compute_window_cycles_o;
    logic [63:0] matrix_active_step_cycles_o;
    logic [63:0] matrix_active_pe_slots_o;
    logic [63:0] matrix_available_pe_slots_o;

    logic [AXI_S_ID_W-1:0] s_axi_awid_i;
    logic [AXI_S_ADDR_W-1:0] s_axi_awaddr_i;
    logic [7:0] s_axi_awlen_i;
    logic [2:0] s_axi_awsize_i;
    logic [1:0] s_axi_awburst_i;
    logic s_axi_awlock_i;
    logic [3:0] s_axi_awcache_i;
    logic [2:0] s_axi_awprot_i;
    logic [3:0] s_axi_awqos_i;
    logic s_axi_awvalid_i;
    logic s_axi_awready_o;
    logic [63:0] s_axi_wdata_i;
    logic [7:0] s_axi_wstrb_i;
    logic s_axi_wlast_i;
    logic s_axi_wvalid_i;
    logic s_axi_wready_o;
    logic [AXI_S_ID_W-1:0] s_axi_bid_o;
    logic [1:0] s_axi_bresp_o;
    logic s_axi_bvalid_o;
    logic s_axi_bready_i;

    logic [AXI_S_ID_W-1:0] s_axi_arid_i;
    logic [AXI_S_ADDR_W-1:0] s_axi_araddr_i;
    logic [7:0] s_axi_arlen_i;
    logic [2:0] s_axi_arsize_i;
    logic [1:0] s_axi_arburst_i;
    logic s_axi_arlock_i;
    logic [3:0] s_axi_arcache_i;
    logic [2:0] s_axi_arprot_i;
    logic [3:0] s_axi_arqos_i;
    logic s_axi_arvalid_i;
    logic s_axi_arready_o;
    logic [AXI_S_ID_W-1:0] s_axi_rid_o;
    logic [63:0] s_axi_rdata_o;
    logic [1:0] s_axi_rresp_o;
    logic s_axi_rlast_o;
    logic s_axi_rvalid_o;
    logic s_axi_rready_i;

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

    logic system_bus_backpressure;
    logic [31:0] system_bus_read_handshakes;
    logic [31:0] system_bus_write_handshakes;
    logic system_bus_protocol_error;

    logic [127:0] command_words [0:31];
`ifdef NPU_TRANSFORMER_E2E
`ifdef NPU_TVM_MODEL_E2E
    localparam int unsigned TB_TRANSFORMER_COMMANDS = 4096;
    localparam int unsigned TB_TRANSFORMER_BATCHES = 512;
    localparam int unsigned TB_TRANSFORMER_WEIGHTS = 65536;
    localparam int unsigned TB_TRANSFORMER_INPUT_BYTES = 65536;
    localparam int unsigned TB_TRANSFORMER_OUTPUT_BYTES = 65536;
    localparam int unsigned TB_TRANSFORMER_LOGITS_BYTES = 65536;
`elsif NPU_TVM_LARGE_MATRIX_E2E
    localparam int unsigned TB_TRANSFORMER_COMMANDS = 4096;
    localparam int unsigned TB_TRANSFORMER_BATCHES = 512;
    localparam int unsigned TB_TRANSFORMER_WEIGHTS = 65600;
    localparam int unsigned TB_TRANSFORMER_INPUT_BYTES = 131072;
    localparam int unsigned TB_TRANSFORMER_OUTPUT_BYTES = 16384;
    localparam int unsigned TB_TRANSFORMER_LOGITS_BYTES = 512;
`elsif NPU_LARGE_MATRIX_TRANSFORMER_E2E
    localparam int unsigned TB_TRANSFORMER_COMMANDS = 16384;
    localparam int unsigned TB_TRANSFORMER_BATCHES = 2048;
    localparam int unsigned TB_TRANSFORMER_WEIGHTS = 1001024;
    localparam int unsigned TB_TRANSFORMER_INPUT_BYTES = 2048;
    localparam int unsigned TB_TRANSFORMER_OUTPUT_BYTES = 2048;
    localparam int unsigned TB_TRANSFORMER_LOGITS_BYTES = 512;
`elsif NPU_MILLION_TRANSFORMER_E2E
    localparam int unsigned TB_TRANSFORMER_COMMANDS = 4096;
    localparam int unsigned TB_TRANSFORMER_BATCHES = 512;
    localparam int unsigned TB_TRANSFORMER_WEIGHTS = 1001024;
    localparam int unsigned TB_TRANSFORMER_INPUT_BYTES = 64;
    localparam int unsigned TB_TRANSFORMER_OUTPUT_BYTES = 64;
    localparam int unsigned TB_TRANSFORMER_LOGITS_BYTES = 16;
`elsif NPU_LARGE_TRANSFORMER_E2E
    localparam int unsigned TB_TRANSFORMER_COMMANDS = 1024;
    localparam int unsigned TB_TRANSFORMER_BATCHES = 128;
    localparam int unsigned TB_TRANSFORMER_WEIGHTS = 230976;
    localparam int unsigned TB_TRANSFORMER_INPUT_BYTES = 256;
    localparam int unsigned TB_TRANSFORMER_OUTPUT_BYTES = 256;
    localparam int unsigned TB_TRANSFORMER_LOGITS_BYTES = 64;
`else
    localparam int unsigned TB_TRANSFORMER_COMMANDS = 64;
    localparam int unsigned TB_TRANSFORMER_BATCHES = 16;
    localparam int unsigned TB_TRANSFORMER_WEIGHTS = 4096;
    localparam int unsigned TB_TRANSFORMER_INPUT_BYTES = 64;
    localparam int unsigned TB_TRANSFORMER_OUTPUT_BYTES = 64;
    localparam int unsigned TB_TRANSFORMER_LOGITS_BYTES = 64;
`endif
    logic [127:0] transformer_commands [0:TB_TRANSFORMER_COMMANDS-1];
    logic [7:0] transformer_batch_sizes [0:TB_TRANSFORMER_BATCHES-1];
    logic [7:0] transformer_weights [0:TB_TRANSFORMER_WEIGHTS-1];
`ifdef NPU_TVM_MODEL_E2E
    logic [7:0] tvm_reference_weights [0:TB_TRANSFORMER_WEIGHTS-1];
    logic [7:0] tvm_reference_bias [0:TB_TRANSFORMER_OUTPUT_BYTES-1];
    logic [7:0] tvm_expected_add [0:TB_TRANSFORMER_OUTPUT_BYTES-1];
    logic [7:0] tvm_expected_final [0:TB_TRANSFORMER_OUTPUT_BYTES-1];
`endif
    logic [7:0] transformer_input [0:TB_TRANSFORMER_INPUT_BYTES-1];
    logic [7:0] transformer_expected [0:TB_TRANSFORMER_OUTPUT_BYTES-1];
`ifdef NPU_LARGE_TRANSFORMER_E2E
    logic [7:0] transformer_expected_logits
        [0:TB_TRANSFORMER_LOGITS_BYTES-1];
    logic [39:0] transformer_logits_ddr_q;
    logic [31:0] transformer_logits_bytes_q;
    logic [39:0] transformer_write_base_q;
    logic [39:0] transformer_write_limit_q;
`else
    logic [7:0] transformer_expected_score [0:63];
    logic [7:0] transformer_expected_probability [0:63];
    logic [7:0] transformer_expected_context [0:63];
`endif
    logic [39:0] transformer_output_ddr_q;
    logic [31:0] transformer_output_bytes_q;
    logic [39:0] transformer_m_axi_addr_base_q;
    logic [39:0] transformer_m_axi_addr_limit_q;
`endif
    logic [63:0] read_data;
    logic [63:0] ctl_data;
    logic [31:0] matrix_l1_handshakes_q;
    logic [31:0] vector_l1_handshakes_q;
    logic [31:0] matrix_int16_valid_l1_handshakes_q;
    logic [31:0] matrix_int16_invalid_l1_handshakes_q;
    logic matrix_dependency_done_q;
    logic dependency_check_enable_q;
    logic protocol_checks_enable;
    logic cfe_expect_high_q;
    logic [31:0] cfe_low_word_count_q;
    logic [31:0] cfe_high_word_count_q;
    logic system_dma_write_check_q;
    logic [31:0] system_aw_handshakes_q;
    logic [31:0] system_w_handshakes_q;
    logic [31:0] system_b_handshakes_q;
    logic unused_control_status;
`ifdef NPU_LARGE_TRANSFORMER_E2E
    logic [63:0] transformer_cycle_count_q;
    logic perf_profile_enable_q;
    logic [63:0] perf_cycles_q;
    logic [63:0] perf_dma_active_cycles_q;
    logic [63:0] perf_matrix_active_cycles_q;
    logic [63:0] perf_vector_active_cycles_q;
    logic [63:0] perf_complex_active_cycles_q;
    logic [63:0] perf_any_engine_cycles_q;
    logic [63:0] perf_engine_overlap_cycles_q;
    logic [63:0] perf_pending_without_engine_cycles_q;
    logic [63:0] perf_no_pending_task_cycles_q;
    logic [63:0] perf_dma_dispatches_q;
    logic [63:0] perf_matrix_dispatches_q;
    logic [63:0] perf_vector_dispatches_q;
    logic [63:0] perf_complex_dispatches_q;
    logic [63:0] perf_dma_l1_request_cycles_q;
    logic [63:0] perf_dma_l1_wait_cycles_q;
    logic [63:0] perf_matrix_l1_request_cycles_q;
    logic [63:0] perf_matrix_l1_wait_cycles_q;
    logic [63:0] perf_vector_l1_request_cycles_q;
    logic [63:0] perf_vector_l1_wait_cycles_q;
    logic [63:0] perf_complex_l1_request_cycles_q;
    logic [63:0] perf_complex_l1_wait_cycles_q;
    logic [63:0] perf_matrix_scalar_cycles_q;
    logic [63:0] perf_matrix_outer_cycles_q;
    logic [63:0] perf_direct_array_task_cycles_q;
    logic [63:0] perf_direct_array_compute_cycles_q;
    logic [63:0] perf_direct_array_active_pe_slots_q;
    logic [63:0] perf_direct_array_available_pe_slots_q;
    logic [63:0] perf_direct_array_dispatches_q;
    logic [63:0] perf_dma_state_cycles_q [0:31];
    logic [63:0] perf_complex_state_cycles_q [0:31];
    logic [63:0] perf_outer_mac_cycles_q;
    logic [63:0] perf_scalar_state_cycles_q [0:31];
    logic [63:0] perf_outer_state_cycles_q [0:31];
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
    logic [39:0] finite_m_axi_addr_base_q;
    logic [39:0] finite_m_axi_addr_limit_q;
    logic [31:0] finite_dma_read_bursts_q;
    logic [19:0] finite_l1_max_addr_q;
    logic [39:0] finite_system_min_addr_q;
    logic [39:0] finite_system_max_addr_q;
`endif
`endif

    npu_single_core_top #(
        .AXI_S_ID_W(AXI_S_ID_W),
        .AXI_S_ADDR_W(AXI_S_ADDR_W),
        .AXI_M_ID_W(AXI_M_ID_W),
        .AXI_M_ADDR_W(AXI_M_ADDR_W),
        .L1_BYTES(TB_L1_BYTES),
        .L1_BANKS(16),
        .TASK_SLOTS(8),
        .EVENT_COUNT(255)
    ) dut (.*);

    tb_axi_memory_model #(
        .AXI_ID_W(AXI_M_ID_W),
        .AXI_ADDR_W(AXI_M_ADDR_W),
        .MEM_BYTES(TB_SYSTEM_MEMORY_BYTES)
    ) u_system_memory (
        .clk_i(core_clk_i),
        .reset_n(reset_n),
        .backpressure_enable_i(system_bus_backpressure),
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
        .read_handshake_count_o(system_bus_read_handshakes),
        .write_handshake_count_o(system_bus_write_handshakes),
        .protocol_error_o(system_bus_protocol_error)
    );

    always #5 core_clk_i = ~core_clk_i;
    assign noc_clk_i = core_clk_i;
    assign unused_control_status = ^{
        dvfs_prepare_ack_o,
        soft_reset_done_o,
        power_down_ack_o,
        core_idle_o,
        module_clk_active_o,
        matrix_compute_window_cycles_o,
        matrix_active_step_cycles_o,
        matrix_active_pe_slots_o,
        matrix_available_pe_slots_o
    };
`ifdef NPU_LARGE_TRANSFORMER_E2E
    always_ff @(posedge core_clk_i or negedge reset_n) begin
        if (!reset_n) begin
            transformer_cycle_count_q <= 64'd0;
            perf_cycles_q <= 64'd0;
            perf_dma_active_cycles_q <= 64'd0;
            perf_matrix_active_cycles_q <= 64'd0;
            perf_vector_active_cycles_q <= 64'd0;
            perf_complex_active_cycles_q <= 64'd0;
            perf_any_engine_cycles_q <= 64'd0;
            perf_engine_overlap_cycles_q <= 64'd0;
            perf_pending_without_engine_cycles_q <= 64'd0;
            perf_no_pending_task_cycles_q <= 64'd0;
            perf_dma_dispatches_q <= 64'd0;
            perf_matrix_dispatches_q <= 64'd0;
            perf_vector_dispatches_q <= 64'd0;
            perf_complex_dispatches_q <= 64'd0;
            perf_dma_l1_request_cycles_q <= 64'd0;
            perf_dma_l1_wait_cycles_q <= 64'd0;
            perf_matrix_l1_request_cycles_q <= 64'd0;
            perf_matrix_l1_wait_cycles_q <= 64'd0;
            perf_vector_l1_request_cycles_q <= 64'd0;
            perf_vector_l1_wait_cycles_q <= 64'd0;
            perf_complex_l1_request_cycles_q <= 64'd0;
            perf_complex_l1_wait_cycles_q <= 64'd0;
            perf_matrix_scalar_cycles_q <= 64'd0;
            perf_matrix_outer_cycles_q <= 64'd0;
            perf_direct_array_task_cycles_q <= 64'd0;
            perf_direct_array_compute_cycles_q <= 64'd0;
            perf_direct_array_active_pe_slots_q <= 64'd0;
            perf_direct_array_available_pe_slots_q <= 64'd0;
            perf_direct_array_dispatches_q <= 64'd0;
            perf_outer_mac_cycles_q <= 64'd0;
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
            finite_l1_max_addr_q <= 20'd0;
`endif
            for (int unsigned state_index = 0;
                 state_index < 32; state_index++) begin
                perf_dma_state_cycles_q[state_index] <= 64'd0;
                perf_complex_state_cycles_q[state_index] <= 64'd0;
                perf_scalar_state_cycles_q[state_index] <= 64'd0;
            end
            for (int unsigned state_index = 0;
                 state_index < 32; state_index++) begin
                perf_outer_state_cycles_q[state_index] <= 64'd0;
            end
        end else begin
            transformer_cycle_count_q <= transformer_cycle_count_q + 1'b1;
            if (perf_profile_enable_q) begin
                perf_cycles_q <= perf_cycles_q + 1'b1;
                if (dut.u_task_scheduler.dma_active_q)
                    perf_dma_active_cycles_q <=
                        perf_dma_active_cycles_q + 1'b1;
                if (dut.u_task_scheduler.matrix_active_q)
                    perf_matrix_active_cycles_q <=
                        perf_matrix_active_cycles_q + 1'b1;
                if (dut.u_task_scheduler.vector_active_q)
                    perf_vector_active_cycles_q <=
                        perf_vector_active_cycles_q + 1'b1;
                if (dut.u_task_scheduler.complex_active_q)
                    perf_complex_active_cycles_q <=
                        perf_complex_active_cycles_q + 1'b1;
                if (dut.u_task_scheduler.dma_active_q ||
                    dut.u_task_scheduler.matrix_active_q ||
                    dut.u_task_scheduler.vector_active_q ||
                    dut.u_task_scheduler.complex_active_q)
                    perf_any_engine_cycles_q <=
                        perf_any_engine_cycles_q + 1'b1;
                if ((dut.u_task_scheduler.dma_active_q &&
                     dut.u_task_scheduler.matrix_active_q) ||
                    (dut.u_task_scheduler.dma_active_q &&
                     dut.u_task_scheduler.vector_active_q) ||
                    (dut.u_task_scheduler.dma_active_q &&
                     dut.u_task_scheduler.complex_active_q) ||
                    (dut.u_task_scheduler.matrix_active_q &&
                     dut.u_task_scheduler.vector_active_q) ||
                    (dut.u_task_scheduler.matrix_active_q &&
                     dut.u_task_scheduler.complex_active_q) ||
                    (dut.u_task_scheduler.vector_active_q &&
                     dut.u_task_scheduler.complex_active_q))
                    perf_engine_overlap_cycles_q <=
                        perf_engine_overlap_cycles_q + 1'b1;
                if ((dut.task_occupancy != 0) &&
                    !dut.u_task_scheduler.dma_active_q &&
                    !dut.u_task_scheduler.matrix_active_q &&
                    !dut.u_task_scheduler.vector_active_q &&
                    !dut.u_task_scheduler.complex_active_q)
                    perf_pending_without_engine_cycles_q <=
                        perf_pending_without_engine_cycles_q + 1'b1;
                if (dut.task_occupancy == 0)
                    perf_no_pending_task_cycles_q <=
                        perf_no_pending_task_cycles_q + 1'b1;

                if (dut.dma_task_valid && dut.dma_task_ready)
                    perf_dma_dispatches_q <= perf_dma_dispatches_q + 1'b1;
                if (dut.matrix_task_valid && dut.matrix_task_ready)
                    perf_matrix_dispatches_q <=
                        perf_matrix_dispatches_q + 1'b1;
                if (dut.vector_task_valid && dut.vector_task_ready)
                    perf_vector_dispatches_q <=
                        perf_vector_dispatches_q + 1'b1;
                if (dut.complex_task_valid && dut.complex_task_ready)
                    perf_complex_dispatches_q <=
                        perf_complex_dispatches_q + 1'b1;

                if (dut.dma_l1_req_valid)
                    perf_dma_l1_request_cycles_q <=
                        perf_dma_l1_request_cycles_q + 1'b1;
                if (dut.dma_l1_req_valid && !dut.dma_l1_req_ready)
                    perf_dma_l1_wait_cycles_q <=
                        perf_dma_l1_wait_cycles_q + 1'b1;
                if (
                    dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_valid
                )
                    perf_matrix_l1_request_cycles_q <=
                        perf_matrix_l1_request_cycles_q + 1'b1;
                if (
                    dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_valid &&
                    !dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_ready
                )
                    perf_matrix_l1_wait_cycles_q <=
                        perf_matrix_l1_wait_cycles_q + 1'b1;
                if (
                    dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_valid
                )
                    perf_vector_l1_request_cycles_q <=
                        perf_vector_l1_request_cycles_q + 1'b1;
                if (
                    dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_valid &&
                    !dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_ready
                )
                    perf_vector_l1_wait_cycles_q <=
                        perf_vector_l1_wait_cycles_q + 1'b1;
                if (dut.complex_l1_req_valid)
                    perf_complex_l1_request_cycles_q <=
                        perf_complex_l1_request_cycles_q + 1'b1;
                if (dut.complex_l1_req_valid && !dut.complex_l1_req_ready)
                    perf_complex_l1_wait_cycles_q <=
                        perf_complex_l1_wait_cycles_q + 1'b1;

                if (dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                    .active_path_q == 3'd2)
                    perf_matrix_scalar_cycles_q <=
                        perf_matrix_scalar_cycles_q + 1'b1;
                if (dut.u_task_scheduler.dma_active_q)
                    perf_dma_state_cycles_q[
                        dut.u_engine_cluster.u_dma_engine.u_legacy.u_controller.state_q
                    ] <=
                        perf_dma_state_cycles_q[
                            dut.u_engine_cluster.u_dma_engine.u_legacy.u_controller.state_q
                        ] + 1'b1;
                if (dut.u_task_scheduler.complex_active_q)
                    perf_complex_state_cycles_q[
                        dut.u_engine_cluster.u_complex_engine.u_controller.state_q
                    ] <= perf_complex_state_cycles_q[
                        dut.u_engine_cluster.u_complex_engine.u_controller.state_q
                    ] + 1'b1;
                if (dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                    .active_path_q == 3'd2) begin
                    perf_matrix_outer_cycles_q <=
                        perf_matrix_outer_cycles_q + 1'b1;
                    perf_outer_state_cycles_q[
                        5'(dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                            .g_outer_engine
                            .u_multi_dtype_outer_engine
                            .u_controller.state_q)
                    ] <= perf_outer_state_cycles_q[
                        5'(dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                            .g_outer_engine
                            .u_multi_dtype_outer_engine
                            .u_controller.state_q)
                    ] + 1'b1;
                    if (dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                        .g_outer_engine
                        .u_multi_dtype_outer_engine.compute_step &&
                        dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                        .g_outer_engine
                        .u_multi_dtype_outer_engine.compute_step_ready)
                        perf_outer_mac_cycles_q <=
                            perf_outer_mac_cycles_q + 1'b1;
                    perf_direct_array_task_cycles_q <=
                        perf_direct_array_task_cycles_q + 1'b1;
                end
                if (dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                    .g_outer_engine.u_multi_dtype_outer_engine
                    .compute_step) begin
                    perf_direct_array_available_pe_slots_q <=
                        perf_direct_array_available_pe_slots_q + 64'd16;
                    if (dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                        .g_outer_engine.u_multi_dtype_outer_engine
                        .compute_step_ready) begin
                        perf_direct_array_compute_cycles_q <=
                            perf_direct_array_compute_cycles_q + 1'b1;
                        perf_direct_array_active_pe_slots_q <=
                            perf_direct_array_active_pe_slots_q + 64'd16;
                    end
                end
                if (dut.matrix_task_valid && dut.matrix_task_ready &&
                    dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                    .multi_dtype_outer_direct_array_candidate)
                    perf_direct_array_dispatches_q <=
                        perf_direct_array_dispatches_q + 1'b1;
                if (dut.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine
                    .active_path_q == 3'd1)
                    perf_scalar_state_cycles_q[
                        5'(dut.u_engine_cluster.u_matrix_vector_engine
                            .u_matrix_engine.g_scalar_engine
                            .u_scalar_engine.state_q)
                    ] <= perf_scalar_state_cycles_q[
                        5'(dut.u_engine_cluster.u_matrix_vector_engine
                            .u_matrix_engine.g_scalar_engine
                            .u_scalar_engine.state_q)
                    ] + 1'b1;
            end
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
            if (protocol_checks_enable) begin : track_finite_l1_requests
                logic [19:0] request_max;

                request_max = finite_l1_max_addr_q;
                if (dut.fe_l1_req_valid) begin
                    if ({1'b0, dut.fe_l1_req_addr} + 21'd7 >=
                        21'(TB_L1_BYTES))
                        $fatal(1, "frontend L1 request exceeds 32 KiB");
                    if (dut.fe_l1_req_addr > request_max)
                        request_max = dut.fe_l1_req_addr;
                end
                if (dut.dma_l1_req_valid) begin
                    if ({1'b0, dut.dma_l1_req_addr} + 21'd7 >=
                        21'(TB_L1_BYTES))
                        $fatal(1, "DMA L1 request exceeds 32 KiB");
                    if (dut.dma_l1_req_addr > request_max)
                        request_max = dut.dma_l1_req_addr;
                end
                if (
                    dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_valid
                ) begin
                    if (
                        {1'b0,
                         dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_addr} +
                        21'd7 >=
                        21'(TB_L1_BYTES))
                        $fatal(1, "Matrix L1 request exceeds 32 KiB");
                    if (
                        dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_addr >
                        request_max
                    )
                        request_max =
                            dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_addr;
                end
                if (
                    dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_valid
                ) begin
                    if (
                        {1'b0,
                         dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_addr} +
                        21'd7 >=
                        21'(TB_L1_BYTES))
                        $fatal(1, "Vector L1 request exceeds 32 KiB");
                    if (
                        dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_addr >
                        request_max
                    )
                        request_max =
                            dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_addr;
                end
                if (dut.complex_l1_req_valid) begin
                    if ({1'b0, dut.complex_l1_req_addr} + 21'd7 >=
                        21'(TB_L1_BYTES))
                        $fatal(1, "Complex L1 request exceeds 32 KiB");
                    if (dut.complex_l1_req_addr > request_max)
                        request_max = dut.complex_l1_req_addr;
                end
                finite_l1_max_addr_q <= request_max;
            end
`endif
        end
    end
`endif

    property p_master_ar_stable;
        @(posedge core_clk_i) disable iff (!protocol_checks_enable)
        m_axi_arvalid_o && !m_axi_arready_i |=>
        m_axi_arvalid_o &&
        $stable({
            m_axi_arid_o, m_axi_araddr_o, m_axi_arlen_o,
            m_axi_arsize_o, m_axi_arburst_o, m_axi_arlock_o
        });
    endproperty
    assert property (p_master_ar_stable);

    property p_master_aw_stable;
        @(posedge core_clk_i) disable iff (!protocol_checks_enable)
        m_axi_awvalid_o && !m_axi_awready_i |=>
        m_axi_awvalid_o &&
        $stable({
            m_axi_awid_o, m_axi_awaddr_o, m_axi_awlen_o,
            m_axi_awsize_o, m_axi_awburst_o, m_axi_awlock_o
        });
    endproperty
    assert property (p_master_aw_stable);

    property p_master_w_stable;
        @(posedge core_clk_i) disable iff (!protocol_checks_enable)
        m_axi_wvalid_o && !m_axi_wready_i |=>
        m_axi_wvalid_o &&
        $stable({m_axi_wdata_o, m_axi_wstrb_o, m_axi_wlast_o});
    endproperty
    assert property (p_master_w_stable);

    property p_slave_b_stable;
        @(posedge core_clk_i) disable iff (!protocol_checks_enable)
        s_axi_bvalid_o && !s_axi_bready_i |=>
        s_axi_bvalid_o && $stable({s_axi_bid_o, s_axi_bresp_o});
    endproperty
    assert property (p_slave_b_stable);

    property p_slave_r_stable;
        @(posedge core_clk_i) disable iff (!protocol_checks_enable)
        s_axi_rvalid_o && !s_axi_rready_i |=>
        s_axi_rvalid_o &&
        $stable({
            s_axi_rid_o, s_axi_rdata_o, s_axi_rresp_o, s_axi_rlast_o
        });
    endproperty
    assert property (p_slave_r_stable);

    always_ff @(posedge core_clk_i or negedge reset_n) begin
        if (!reset_n) begin
            matrix_l1_handshakes_q <= 32'd0;
            vector_l1_handshakes_q <= 32'd0;
            matrix_int16_valid_l1_handshakes_q <= 32'd0;
            matrix_int16_invalid_l1_handshakes_q <= 32'd0;
            matrix_dependency_done_q <= 1'b0;
            cfe_expect_high_q <= 1'b0;
            cfe_low_word_count_q <= 32'd0;
            cfe_high_word_count_q <= 32'd0;
            system_aw_handshakes_q <= 32'd0;
            system_w_handshakes_q <= 32'd0;
            system_b_handshakes_q <= 32'd0;
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
            finite_dma_read_bursts_q <= 32'd0;
            finite_system_min_addr_q <= {40{1'b1}};
            finite_system_max_addr_q <= 40'd0;
`endif
        end else begin
            if (
                dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_valid &&
                dut.u_engine_cluster.u_matrix_vector_engine.matrix_l1_req_ready
            ) begin
                matrix_l1_handshakes_q <= matrix_l1_handshakes_q + 1'b1;
                if (
                    dut.u_engine_cluster.u_matrix_vector_engine
                        .matrix_active_command_id_q == 12'h106
                )
                    matrix_int16_valid_l1_handshakes_q <=
                        matrix_int16_valid_l1_handshakes_q + 1'b1;
                if (
                    dut.u_engine_cluster.u_matrix_vector_engine
                        .matrix_active_command_id_q == 12'h107
                )
                    matrix_int16_invalid_l1_handshakes_q <=
                        matrix_int16_invalid_l1_handshakes_q + 1'b1;
            end
            if (
                dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_valid &&
                dut.u_engine_cluster.u_matrix_vector_engine.vector_l1_req_ready
            ) begin
                vector_l1_handshakes_q <= vector_l1_handshakes_q + 1'b1;
            end
            if (dut.matrix_done_valid && dut.matrix_done_ready &&
                (dut.matrix_done_command_id == 12'h101)) begin
                matrix_dependency_done_q <= 1'b1;
            end
            if (dependency_check_enable_q &&
                dut.vector_task_valid && dut.vector_task_ready &&
                !matrix_dependency_done_q) begin
                $fatal(1, "dependent Vector task started before Matrix event");
            end

            if (dut.frontend_cmd_valid && dut.frontend_cmd_ready) begin
                if (!cfe_expect_high_q) begin
                    if (!dut.frontend_cmd_first || dut.frontend_cmd_last) begin
                        $fatal(1, "CFE low word markers are incorrect");
                    end
                    cfe_low_word_count_q <= cfe_low_word_count_q + 1'b1;
                    cfe_expect_high_q <= 1'b1;
                end else begin
                    if (dut.frontend_cmd_first || !dut.frontend_cmd_last) begin
                        $fatal(1, "CFE high word markers are incorrect");
                    end
                    if (!npu_cmd_opcode_valid(
                        dut.frontend_cmd_data[63:58]
                    )) begin
                        $fatal(1, "CFE opcode is invalid");
                    end
                    cfe_high_word_count_q <= cfe_high_word_count_q + 1'b1;
                    cfe_expect_high_q <= 1'b0;
                end
            end

            if (m_axi_arvalid_o && m_axi_arready_i) begin
                if ((m_axi_arlen_o > 8'd15) ||
                    (m_axi_arsize_o != 3'd3) ||
                    (m_axi_arburst_o != 2'b01) ||
                    (m_axi_araddr_o[2:0] != 3'd0) ||
                    ({1'b0, m_axi_araddr_o[11:0]} +
                     ({5'd0, m_axi_arlen_o} << 3) + 13'd7 >
                     13'd4095)) begin
                    $fatal(1, "NPU AXI Master emitted an invalid read");
                end
`ifdef NPU_TRANSFORMER_E2E
                if ((m_axi_araddr_o <
                     transformer_m_axi_addr_base_q) ||
                    ({1'b0, m_axi_araddr_o} +
                     ({33'd0, m_axi_arlen_o} << 3) >
                     {1'b0, transformer_m_axi_addr_limit_q})) begin
                    $fatal(
                        1,
                        "Transformer AXI read exceeds configured memory"
                    );
                end
`endif
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
                if ((m_axi_araddr_o < finite_m_axi_addr_base_q) ||
                    ({1'b0, m_axi_araddr_o} +
                     ({33'd0, m_axi_arlen_o} << 3) >
                     {1'b0, finite_m_axi_addr_limit_q}) ||
                    ({1'b0, m_axi_araddr_o} +
                     ({33'd0, m_axi_arlen_o} << 3) + 41'd7 >=
                     41'(TB_SYSTEM_MEMORY_BYTES))) begin
                    $fatal(1, "finite-L1 DMA read exceeds system RAM");
                end
                if (m_axi_arlen_o != 8'd0)
                    finite_dma_read_bursts_q <=
                        finite_dma_read_bursts_q + 1'b1;
                if (m_axi_araddr_o < finite_system_min_addr_q)
                    finite_system_min_addr_q <= m_axi_araddr_o;
                if (m_axi_araddr_o +
                    ({32'd0, m_axi_arlen_o} << 3) >
                    finite_system_max_addr_q)
                    finite_system_max_addr_q <=
                        m_axi_araddr_o +
                        ({32'd0, m_axi_arlen_o} << 3);
`endif
            end

            if (m_axi_awvalid_o && m_axi_awready_i) begin
                system_aw_handshakes_q <= system_aw_handshakes_q + 1'b1;
                if (!system_dma_write_check_q) begin
                    $fatal(1, "unexpected NPU AXI write-address handshake");
                end
`ifdef NPU_TRANSFORMER_E2E
                if ((m_axi_awaddr_o <
                     transformer_m_axi_addr_base_q) ||
                    ({1'b0, m_axi_awaddr_o} >
                     {1'b0, transformer_m_axi_addr_limit_q})) begin
                    $fatal(
                        1,
                        "Transformer AXI write exceeds configured memory"
                    );
                end
                if ((m_axi_awid_o != 8'd0) ||
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
                    (m_axi_awaddr_o < finite_m_axi_addr_base_q) ||
                    ({1'b0, m_axi_awaddr_o} >
                     {1'b0, finite_m_axi_addr_limit_q}) ||
                    ({1'b0, m_axi_awaddr_o} + 41'd7 >=
                     41'(TB_SYSTEM_MEMORY_BYTES)) ||
`else
`ifdef NPU_LARGE_TRANSFORMER_E2E
                    (m_axi_awaddr_o < transformer_write_base_q) ||
                    (m_axi_awaddr_o > transformer_write_limit_q) ||
`else
                    (m_axi_awaddr_o <
                     {transformer_output_ddr_q[39:3], 3'b000}) ||
                    (m_axi_awaddr_o >=
                     transformer_output_ddr_q +
                     40'(transformer_output_bytes_q)) ||
`endif
`endif
                    (m_axi_awlen_o != 8'd0) ||
                    (m_axi_awsize_o != 3'd3) ||
                    (m_axi_awburst_o != 2'b01) ||
                    m_axi_awlock_o ||
                    (m_axi_awcache_o != 4'b0011) ||
                    (m_axi_awprot_o != 3'b000) ||
                    (m_axi_awqos_o != 4'd0)) begin
                    $fatal(1, "Transformer output AW fields are incorrect");
                end
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
                if (m_axi_awaddr_o < finite_system_min_addr_q)
                    finite_system_min_addr_q <= m_axi_awaddr_o;
                if (m_axi_awaddr_o > finite_system_max_addr_q)
                    finite_system_max_addr_q <=
                        m_axi_awaddr_o;
`endif
`else
                if ((m_axi_awid_o != 8'd0) ||
                    (m_axi_awaddr_o != 40'h0000_003100) ||
                    (m_axi_awlen_o != 8'd0) ||
                    (m_axi_awsize_o != 3'd3) ||
                    (m_axi_awburst_o != 2'b01) ||
                    m_axi_awlock_o ||
                    (m_axi_awcache_o != 4'b0011) ||
                    (m_axi_awprot_o != 3'b000) ||
                    (m_axi_awqos_o != 4'd0)) begin
                    $fatal(1, "L1-to-system DMA AW fields are incorrect");
                end
`endif
            end

            if (m_axi_wvalid_o && m_axi_wready_i) begin
                system_w_handshakes_q <= system_w_handshakes_q + 1'b1;
                if (!system_dma_write_check_q || !m_axi_wlast_o) begin
                    $fatal(1, "L1-to-system DMA W handshake is incorrect");
                end
`ifdef NPU_TRANSFORMER_E2E
                if (!$onehot(m_axi_wstrb_o) &&
                    (m_axi_wstrb_o != 8'hff)) begin
                    $fatal(1, "Transformer output WSTRB is invalid");
                end
`else
                unique case (system_w_handshakes_q)
                    32'd0:
                        if ((m_axi_wdata_o != 64'h8877_6655_4433_2211) ||
                            (m_axi_wstrb_o != 8'hff))
                            $fatal(1, "DMA full-width W beat is incorrect");
                    default:
                        $fatal(1, "L1-to-system DMA emitted extra W beats");
                endcase
`endif
            end

            if (m_axi_bvalid_i && m_axi_bready_o) begin
                system_b_handshakes_q <= system_b_handshakes_q + 1'b1;
                if (!system_dma_write_check_q ||
                    (m_axi_bid_i != 8'd0) ||
                    (m_axi_bresp_i != 2'b00)) begin
                    $fatal(1, "L1-to-system DMA B response is incorrect");
                end
            end
        end
    end

    task automatic check(input logic condition, input string message);
        if (!condition) begin
            $fatal(1, "%s", message);
        end
    endtask

`ifdef NPU_TVM_LARGE_MATRIX_E2E
    function automatic int unsigned tvm_matrix_b_packed_index(
        input int unsigned inner,
        input int unsigned column
    );
        return
            (column / TB_TVM_MATRIX_N_TILE) *
                ((TB_TVM_MATRIX_INNER + 3) / 4) * 64 +
            (inner / 4) * 64 +
            (inner % 4) * TB_TVM_MATRIX_N_TILE +
            (column % TB_TVM_MATRIX_N_TILE);
    endfunction

    function automatic int unsigned tvm_matrix_a_packed_index(
        input int unsigned row,
        input int unsigned inner
    );
        return (
            (row / TB_TVM_MATRIX_M_TILE) *
            ((TB_TVM_MATRIX_INNER + 3) / 4) * 128
        ) + (
            (inner / 4) * 128
        ) + (
            (row % TB_TVM_MATRIX_M_TILE) * 8
        ) + (inner % 4);
    endfunction

    function automatic int unsigned tvm_matrix_c_packed_offset(
        input int unsigned row,
        input int unsigned column
    );
        return (
            (
                (row / TB_TVM_MATRIX_M_TILE) *
                (TB_TVM_MATRIX_COLUMNS / TB_TVM_MATRIX_N_TILE)
            ) + (column / TB_TVM_MATRIX_N_TILE)
        ) * 1024 +
        ((column % TB_TVM_MATRIX_N_TILE) / 2) * 128 +
        (row % TB_TVM_MATRIX_M_TILE) * 8 +
        (column % 2) * 4;
    endfunction

    task automatic check_tvm_large_matrix_dpi_element(
        input int unsigned row,
        input int unsigned column,
        input longint unsigned output_memory_base,
        input logic check_memory_output
    );
        int dpi_accumulator;
        int dpi_lhs;
        int dpi_rhs;
        int unsigned packed_input_index;
        int dpi_value;
        int unsigned packed_weight_index;
        int unsigned output_index;
        longint unsigned output_word_offset;
        logic [63:0] dpi_output_word64;
        logic [31:0] dpi_output_word;
        logic [31:0] dpi_expected_word;

        dpi_accumulator = 0;
        for (int unsigned inner = 0;
             inner < TB_TVM_MATRIX_INNER;
             inner++) begin
            packed_input_index = tvm_matrix_a_packed_index(row, inner);
            packed_weight_index = tvm_matrix_b_packed_index(
                inner, column
            );
            check(packed_weight_index <
                  (TB_TVM_MATRIX_INNER * TB_TVM_MATRIX_COLUMNS),
                  "TVM Matrix-B packed weight index is outside the constant tensor");
            dpi_lhs = $signed({
                {24{transformer_input[
                    packed_input_index
                ][7]}},
                transformer_input[packed_input_index]
            });
            dpi_rhs = $signed({
                {24{transformer_weights[packed_weight_index][7]}},
                transformer_weights[packed_weight_index]
            });
            dpi_accumulator = tvm_dpi_i8_mac(
                dpi_accumulator,
                dpi_lhs,
                dpi_rhs
            );
        end

        output_index = tvm_matrix_c_packed_offset(row, column) / 4;
        dpi_expected_word = {
            transformer_expected[output_index * 4 + 3],
            transformer_expected[output_index * 4 + 2],
            transformer_expected[output_index * 4 + 1],
            transformer_expected[output_index * 4]
        };
        if (dpi_accumulator != $signed(dpi_expected_word)) begin
            $fatal(
                1,
                "TVM DPI fixture mismatch row=%0d column=%0d expected=%0d actual=%0d",
                row,
                column,
                $signed(dpi_expected_word),
                dpi_accumulator
            );
        end

        if (check_memory_output) begin
            output_word_offset = tvm_matrix_c_packed_offset(row, column);
            output_word_offset = (output_word_offset >> 3) << 3;
            dpi_output_word64 = u_system_memory.read_u64(
                output_memory_base + output_word_offset
            );
            dpi_output_word = dpi_output_word64[
                (column[0] * 32) +: 32
            ];
            dpi_value = $signed(dpi_output_word);
            if (dpi_value != dpi_accumulator) begin
                $fatal(
                    1,
                    "TVM DPI output mismatch row=%0d column=%0d expected=%0d actual=%0d",
                    row,
                    column,
                    dpi_accumulator,
                    dpi_value
                );
            end
        end
    endtask
`endif

    function automatic logic [127:0] make_command(
        input logic [5:0] command_opcode,
        input logic [9:0] command_id,
        input logic [1:0] dtype,
        input logic [79:0] payload,
        input logic [7:0] wait0,
        input logic [7:0] wait1,
        input logic [7:0] signal_event
    );
        logic [127:0] command;
        command = 128'd0;
        command[127:122] = command_opcode;
        command[121:112] = command_id;
        command[111:104] = wait0;
        command[103:96] = wait1;
        command[95:88] = signal_event;
        command[81:80] = dtype;
        command[79:0] = payload;
        return command;
    endfunction

    task automatic axi_write_single(
        input logic [23:0] address,
        input logic [63:0] data,
        input logic [7:0] strobe
    );
        logic [1:0] observed_response;
        @(negedge core_clk_i);
        s_axi_awid_i = 8'h31;
        s_axi_awaddr_i = address;
        s_axi_awlen_i = 8'd0;
        s_axi_awsize_i = 3'd3;
        s_axi_awburst_i = 2'b01;
        s_axi_awlock_i = 1'b0;
        s_axi_awvalid_i = 1'b1;
        do @(posedge core_clk_i); while (!s_axi_awready_o);
        @(negedge core_clk_i);
        s_axi_awvalid_i = 1'b0;

        s_axi_wdata_i = data;
        s_axi_wstrb_i = strobe;
        s_axi_wlast_i = 1'b1;
        s_axi_wvalid_i = 1'b1;
        do @(posedge core_clk_i); while (!s_axi_wready_o);
        @(negedge core_clk_i);
        s_axi_wvalid_i = 1'b0;

        do @(posedge core_clk_i); while (!s_axi_bvalid_o);
        observed_response = s_axi_bresp_o;
        repeat (2) @(posedge core_clk_i);
        check(s_axi_bvalid_o, "AXI Slave dropped BVALID during host stall");
        check(s_axi_bresp_o == observed_response,
              "AXI Slave changed BRESP during host stall");
        @(negedge core_clk_i);
        s_axi_bready_i = 1'b1;
        @(posedge core_clk_i);
        check(s_axi_bvalid_o, "AXI Slave BVALID disappeared before handshake");
        check(s_axi_bid_o == 8'h31, "AXI Slave returned the wrong BID");
        check(s_axi_bresp_o == 2'b00, "AXI Slave single write failed");
        @(negedge core_clk_i);
        s_axi_bready_i = 1'b0;
    endtask

    task automatic axi_read_single(
        input logic [23:0] address,
        output logic [63:0] data
    );
        logic [63:0] observed_data;
        logic [1:0] observed_response;
        @(negedge core_clk_i);
        s_axi_arid_i = 8'h52;
        s_axi_araddr_i = address;
        s_axi_arlen_i = 8'd0;
        s_axi_arsize_i = 3'd3;
        s_axi_arburst_i = 2'b01;
        s_axi_arlock_i = 1'b0;
        s_axi_arvalid_i = 1'b1;
        do @(posedge core_clk_i); while (!s_axi_arready_o);
        @(negedge core_clk_i);
        s_axi_arvalid_i = 1'b0;

        do @(posedge core_clk_i); while (!s_axi_rvalid_o);
        observed_data = s_axi_rdata_o;
        observed_response = s_axi_rresp_o;
        repeat (2) @(posedge core_clk_i);
        check(s_axi_rvalid_o, "AXI Slave dropped RVALID during host stall");
        check((s_axi_rdata_o == observed_data) &&
              (s_axi_rresp_o == observed_response),
              "AXI Slave changed read response during host stall");
        @(negedge core_clk_i);
        s_axi_rready_i = 1'b1;
        @(posedge core_clk_i);
        check(s_axi_rvalid_o, "AXI Slave RVALID disappeared before handshake");
        check(s_axi_rid_o == 8'h52, "AXI Slave returned the wrong RID");
        check(s_axi_rresp_o == 2'b00, "AXI Slave single read failed");
        check(s_axi_rlast_o, "AXI Slave single read did not assert RLAST");
        data = s_axi_rdata_o;
        @(negedge core_clk_i);
        s_axi_rready_i = 1'b0;
    endtask

    task automatic axi_submit_commands(input int unsigned command_count);
        logic [1:0] observed_response;
        int unsigned beat_count;
        beat_count = command_count * 2;
        check((command_count >= 1) && (command_count <= 8),
              "invalid command burst count");

        @(negedge core_clk_i);
        s_axi_awid_i = 8'h63;
        s_axi_awaddr_i = CMD_FIFO_DATA;
        s_axi_awlen_i = 8'(beat_count - 1);
        s_axi_awsize_i = 3'd3;
        s_axi_awburst_i = 2'b00;
        s_axi_awlock_i = 1'b0;
        s_axi_awvalid_i = 1'b1;
        do @(posedge core_clk_i); while (!s_axi_awready_o);
        @(negedge core_clk_i);
        s_axi_awvalid_i = 1'b0;

        for (int unsigned command_index = 0;
             command_index < command_count; command_index++) begin
            for (int unsigned word_index = 0;
                 word_index < 2; word_index++) begin
                @(negedge core_clk_i);
                s_axi_wdata_i =
                    command_words[command_index][word_index*64 +: 64];
                s_axi_wstrb_i = 8'hff;
                s_axi_wlast_i =
                    ((command_index * 2 + word_index + 1) == beat_count);
                s_axi_wvalid_i = 1'b1;
                do @(posedge core_clk_i); while (!s_axi_wready_o);
                @(negedge core_clk_i);
                s_axi_wvalid_i = 1'b0;
            end
        end

        do @(posedge core_clk_i); while (!s_axi_bvalid_o);
        observed_response = s_axi_bresp_o;
        repeat (2) @(posedge core_clk_i);
        check(s_axi_bvalid_o && (s_axi_bresp_o == observed_response),
              "command burst response was not held");
        @(negedge core_clk_i);
        s_axi_bready_i = 1'b1;
        @(posedge core_clk_i);
        check((s_axi_bid_o == 8'h63) && (s_axi_bresp_o == 2'b00),
              "FIXED command burst failed");
        @(negedge core_clk_i);
        s_axi_bready_i = 1'b0;
    endtask

    task automatic read_command_response(
        input logic [11:0] expected_command_id,
        input logic [7:0] expected_status
    );
        logic [63:0] response;
        axi_read_single(CMD_RSP_FIFO, response);
        check(response[11:0] == expected_command_id,
              "CFE response returned the wrong command_id");
        check(response[19:12] == expected_status,
              "CFE response returned the wrong status");
        check(response[27:20] <= 8'd8,
              "CFE response fifo_free_entries exceeds the configured depth");
        check(response[63:28] == 36'd0,
              "CFE response reserved bits are nonzero");
    endtask

    task automatic ctl_request(
        input logic [1:0] operation,
        input logic [63:0] argument0,
        input logic [63:0] argument1,
        output logic [63:0] result
    );
        logic [63:0] status;
        int unsigned poll_count;
        axi_write_single(CTL_ARG0, argument0, 8'hff);
        axi_write_single(CTL_ARG1, argument1, 8'hff);
        axi_write_single(CTL_START, {62'd0, operation}, 8'hff);
        status = 64'd0;
        for (poll_count = 0; poll_count < TB_CTL_POLL_LIMIT;
             poll_count = poll_count + 1) begin
            axi_read_single(CTL_STATUS, status);
            if (status[1]) begin
                break;
            end
        end
        check(status[1], "control request polling timed out");
        check(!status[0], "control request stayed busy after completion");
        check(status[15:8] == 8'h00,
              "control window reported an internal failure");
        check((status[63:16] == 48'd0) && (status[7:2] == 6'd0),
              "control window status reserved bits are nonzero");
        axi_read_single(CTL_RESULT, result);
    endtask

    task automatic query_task(
        input logic [11:0] command_id,
        input logic [2:0] selector,
        output logic [63:0] result
    );
        ctl_request(NPU_CTL_QUERY, {52'd0, command_id},
                    {61'd0, selector}, result);
    endtask

    task automatic acknowledge_task(input logic [11:0] command_id);
        logic [63:0] result;
        int unsigned poll_count;
        result = 64'd1;
        for (poll_count = 0; poll_count < 1000;
             poll_count = poll_count + 1) begin
            query_task(command_id, 3'd4, result);
            if ((result == 64'd0) || (result != 64'd1)) begin
                break;
            end
        end
        if (result != 64'd0) begin
            $display(
                "TB_TASK_ACK_FAILURE command_id=%0d result=%0d polls=%0d",
                command_id, result, poll_count + 1
            );
        end
        check(result == 64'd0, "task ACK failed");
    endtask

    task automatic l1_write_word(
        input logic [19:0] address,
        input logic [63:0] data,
        input logic [7:0] strobe
    );
        axi_write_single(L1_AXI_BASE + 24'(address), data, strobe);
    endtask

    task automatic l1_read_word(
        input logic [19:0] address,
        output logic [63:0] data
    );
        axi_read_single(L1_AXI_BASE + 24'(address), data);
    endtask

`ifdef NPU_TRANSFORMER_E2E
    function automatic logic [11:0] transformer_command_id(
        input logic [127:0] command
    );
        return {2'd0, command[121:112]};
    endfunction

    task automatic run_transformer_batch(
        input int unsigned command_offset,
        input int unsigned command_count
    );
        logic [63:0] fence_result;
        logic [63:0] task_status;
        logic [11:0] command_id;
        int unsigned poll_count;

        check((command_count >= 1) && (command_count <= 8),
              "Transformer batch size is invalid");
        for (int unsigned index = 0; index < command_count; index++) begin
            command_words[index] =
                transformer_commands[command_offset + index];
        end
        axi_submit_commands(command_count);
        for (int unsigned index = 0; index < command_count; index++) begin
            command_id = transformer_command_id(
                transformer_commands[command_offset + index]
            );
            read_command_response(command_id, NPU_STATUS_SUCCESS);
        end

        ctl_request(
            NPU_CTL_FENCE,
            64'hf,
            64'(TB_BATCH_FENCE_TIMEOUT),
            fence_result
        );
        if (fence_result[7:0] != NPU_STATUS_SUCCESS) begin
            $display(
                "TB_TRANSFORMER_FENCE_FAILURE offset=%0d count=%0d status=%0h",
                command_offset, command_count, fence_result[7:0]
            );
            for (int unsigned index = 0; index < command_count; index++) begin
                command_id = transformer_command_id(
                    transformer_commands[command_offset + index]
                );
                query_task(command_id, 3'd0, task_status);
                $display(
                    "TB_TRANSFORMER_TASK_FAILURE command_id=%0d state=%0d status=%0h raw=%016h",
                    command_id, task_status[3:0], task_status[11:4], task_status
                );
            end
        end
        check(fence_result[7:0] == NPU_STATUS_SUCCESS,
              "Transformer batch FENCE returned a failure");
        for (int unsigned index = 0; index < command_count; index++) begin
            command_id = transformer_command_id(
                transformer_commands[command_offset + index]
            );
            task_status = 64'd0;
            for (poll_count = 0; poll_count < 1000;
                 poll_count = poll_count + 1) begin
                query_task(command_id, 3'd0, task_status);
                if (task_status[3:0] == 4'd3) begin
                    break;
                end
            end
            check(task_status[3:0] == 4'd3,
                  "Transformer task did not reach terminal state");
            check(task_status[11:4] == NPU_STATUS_SUCCESS,
                  "Transformer task returned a failure status");
            acknowledge_task(command_id);
        end
        for (int unsigned index = 0; index < 8; index++) begin
            command_words[index] = 128'd0;
        end
    endtask
`endif

`ifdef NPU_TRANSFORMER_E2E
    initial begin : run_transformer_model
        string command_hex;
        string batch_hex;
        string weight_hex;
        string input_hex;
        string expected_hex;
`ifdef NPU_LARGE_TRANSFORMER_E2E
        string logits_hex;
`else
        string score_hex;
        string probability_hex;
        string context_hex;
`endif
        int unsigned command_count;
        int unsigned batch_count;
        int unsigned weight_bytes;
        int unsigned input_bytes;
        int unsigned output_bytes;
        int unsigned expected_master_writes;
`ifdef NPU_LARGE_TRANSFORMER_E2E
        int unsigned logits_bytes;
        int unsigned dma_command_count;
        int unsigned l1_allocation_end;
`ifdef NPU_TVM_MODEL_E2E
        int unsigned tvm_matrix_rows;
        int unsigned tvm_matrix_inner;
        int unsigned tvm_matrix_cols;
        int unsigned tvm_reference_weight_bytes;
        int unsigned tvm_reference_bias_bytes;
        int unsigned tvm_add_expected_bytes;
        int unsigned tvm_final_expected_bytes;
        string tvm_reference_weight_hex;
        string tvm_reference_bias_hex;
        string tvm_add_expected_hex;
        string tvm_cpu_reference_bin;
        string tvm_final_expected_hex;
`endif
`else
        int unsigned score_bytes;
        int unsigned probability_bytes;
        int unsigned context_bytes;
`endif
        longint unsigned weight_ddr;
        longint unsigned input_ddr;
        longint unsigned output_ddr;
        longint unsigned input_base;
        longint unsigned weight_base;
        longint unsigned work_base;
        longint unsigned work_bytes;
        longint unsigned output_base;
        longint unsigned output_region_bytes;
        longint unsigned kv_base;
        longint unsigned kv_bytes;
        longint unsigned m_axi_addr_base;
        longint unsigned m_axi_addr_limit;
`ifdef NPU_LARGE_TRANSFORMER_E2E
        longint unsigned logits_ddr;
        longint unsigned expected_probe_hash;
        longint unsigned expected_logits_hash;
        longint unsigned actual_probe_hash;
        longint unsigned actual_logits_hash;
`else
        longint unsigned score_l1;
        longint unsigned probability_l1;
        longint unsigned context_l1;
`endif
        int unsigned command_offset;
        int unsigned output_index;
        logic [63:0] actual_output_word;
`ifdef NPU_LARGE_TRANSFORMER_E2E
        logic [63:0] actual_logits_word;
        logic [7:0] actual_output_byte;
`else
        logic [63:0] actual_score_word;
        logic [63:0] actual_probability_word;
        logic [63:0] actual_context_word;
`endif

        core_clk_i = 1'b0;
        reset_n = 1'b0;
        s_axis_eth_rx_tdata_i = 64'd0;
        s_axis_eth_rx_tkeep_i = 8'd0;
        s_axis_eth_rx_tlast_i = 1'b0;
        s_axis_eth_rx_tvalid_i = 1'b0;
        external_axis_dma_start_i = 1'b0;
        external_axis_dma_dst_addr_i = 48'd0;
        external_axis_dma_byte_count_i = 21'd0;
`ifdef NPU_LARGE_TRANSFORMER_E2E
        perf_profile_enable_q = 1'b0;
`endif
        dvfs_prepare_req_i = 1'b0;
        soft_reset_req_i = 1'b0;
        power_down_req_i = 1'b0;
        system_bus_backpressure = 1'b1;
        dependency_check_enable_q = 1'b0;
        protocol_checks_enable = 1'b0;
        system_dma_write_check_q = 1'b1;
        transformer_output_ddr_q = 40'd0;
        transformer_output_bytes_q = 32'd0;
        transformer_m_axi_addr_base_q = 40'd0;
        transformer_m_axi_addr_limit_q = 40'd0;
`ifdef NPU_LARGE_TRANSFORMER_E2E
        transformer_logits_ddr_q = 40'd0;
        transformer_logits_bytes_q = 32'd0;
        transformer_write_base_q = 40'd0;
        transformer_write_limit_q = 40'd0;
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
        finite_m_axi_addr_base_q = 40'd0;
        finite_m_axi_addr_limit_q = 40'd0;
`endif
`endif

        s_axi_awid_i = '0;
        s_axi_awaddr_i = '0;
        s_axi_awlen_i = '0;
        s_axi_awsize_i = 3'd3;
        s_axi_awburst_i = 2'b01;
        s_axi_awlock_i = 1'b0;
        s_axi_awcache_i = 4'd0;
        s_axi_awprot_i = 3'd0;
        s_axi_awqos_i = 4'd0;
        s_axi_awvalid_i = 1'b0;
        s_axi_wdata_i = 64'd0;
        s_axi_wstrb_i = 8'd0;
        s_axi_wlast_i = 1'b0;
        s_axi_wvalid_i = 1'b0;
        s_axi_bready_i = 1'b0;
        s_axi_arid_i = '0;
        s_axi_araddr_i = '0;
        s_axi_arlen_i = '0;
        s_axi_arsize_i = 3'd3;
        s_axi_arburst_i = 2'b01;
        s_axi_arlock_i = 1'b0;
        s_axi_arcache_i = 4'd0;
        s_axi_arprot_i = 3'd0;
        s_axi_arqos_i = 4'd0;
        s_axi_arvalid_i = 1'b0;
        s_axi_rready_i = 1'b0;
        for (int unsigned index = 0; index < 8; index++) begin
            command_words[index] = 128'd0;
        end

        check($value$plusargs("COMMAND_HEX=%s", command_hex),
              "COMMAND_HEX plusarg is missing");
        check($value$plusargs("COMMAND_COUNT=%d", command_count),
              "COMMAND_COUNT plusarg is missing");
        check($value$plusargs("BATCH_HEX=%s", batch_hex),
              "BATCH_HEX plusarg is missing");
        check($value$plusargs("BATCH_COUNT=%d", batch_count),
              "BATCH_COUNT plusarg is missing");
        check($value$plusargs("WEIGHT_HEX=%s", weight_hex),
              "WEIGHT_HEX plusarg is missing");
        check($value$plusargs("WEIGHT_BYTES=%d", weight_bytes),
              "WEIGHT_BYTES plusarg is missing");
        check($value$plusargs("WEIGHT_DDR=%d", weight_ddr),
              "WEIGHT_DDR plusarg is missing");
        check($value$plusargs("INPUT_BASE=%d", input_base),
              "INPUT_BASE plusarg is missing");
        check($value$plusargs("WEIGHT_BASE=%d", weight_base),
              "WEIGHT_BASE plusarg is missing");
        check($value$plusargs("WORK_BASE=%d", work_base),
              "WORK_BASE plusarg is missing");
        check($value$plusargs("WORK_BYTES=%d", work_bytes),
              "WORK_BYTES plusarg is missing");
        check($value$plusargs("OUTPUT_BASE=%d", output_base),
              "OUTPUT_BASE plusarg is missing");
        check($value$plusargs(
                  "OUTPUT_REGION_BYTES=%d", output_region_bytes
              ), "OUTPUT_REGION_BYTES plusarg is missing");
        check($value$plusargs("KV_BASE=%d", kv_base),
              "KV_BASE plusarg is missing");
        check($value$plusargs("KV_BYTES=%d", kv_bytes),
              "KV_BYTES plusarg is missing");
        check($value$plusargs("M_AXI_ADDR_BASE=%d", m_axi_addr_base),
              "M_AXI_ADDR_BASE plusarg is missing");
        check($value$plusargs("M_AXI_ADDR_LIMIT=%d", m_axi_addr_limit),
              "M_AXI_ADDR_LIMIT plusarg is missing");
        check($value$plusargs("INPUT_HEX=%s", input_hex),
              "INPUT_HEX plusarg is missing");
        check($value$plusargs("INPUT_BYTES=%d", input_bytes),
              "INPUT_BYTES plusarg is missing");
        check($value$plusargs("INPUT_DDR=%d", input_ddr),
              "INPUT_DDR plusarg is missing");
`ifdef NPU_LARGE_TRANSFORMER_E2E
        check($value$plusargs("PROBE_HEX=%s", expected_hex),
              "PROBE_HEX plusarg is missing");
        check($value$plusargs("PROBE_BYTES=%d", output_bytes),
              "PROBE_BYTES plusarg is missing");
        check($value$plusargs("PROBE_DDR=%d", output_ddr),
              "PROBE_DDR plusarg is missing");
        check($value$plusargs("PROBE_FNV=%h", expected_probe_hash),
              "PROBE_FNV plusarg is missing");
        check($value$plusargs("LOGITS_HEX=%s", logits_hex),
              "LOGITS_HEX plusarg is missing");
        check($value$plusargs("LOGITS_BYTES=%d", logits_bytes),
              "LOGITS_BYTES plusarg is missing");
        check($value$plusargs("LOGITS_DDR=%d", logits_ddr),
              "LOGITS_DDR plusarg is missing");
        check($value$plusargs("LOGITS_FNV=%h", expected_logits_hash),
              "LOGITS_FNV plusarg is missing");
        check($value$plusargs(
                  "DMA_COMMAND_COUNT=%d", dma_command_count
              ), "DMA_COMMAND_COUNT plusarg is missing");
        check($value$plusargs(
                  "L1_ALLOCATION_END=%d", l1_allocation_end
              ), "L1_ALLOCATION_END plusarg is missing");
`ifdef NPU_TVM_MODEL_E2E
        check($value$plusargs("MATRIX_ROWS=%d", tvm_matrix_rows),
              "MATRIX_ROWS plusarg is missing");
        check($value$plusargs("MATRIX_INNER=%d", tvm_matrix_inner),
              "MATRIX_INNER plusarg is missing");
        check($value$plusargs("MATRIX_COLS=%d", tvm_matrix_cols),
              "MATRIX_COLS plusarg is missing");
        check($value$plusargs(
                  "REFERENCE_WEIGHT_HEX=%s", tvm_reference_weight_hex
              ), "REFERENCE_WEIGHT_HEX plusarg is missing");
        check($value$plusargs(
                  "REFERENCE_WEIGHT_BYTES=%d",
                  tvm_reference_weight_bytes
              ), "REFERENCE_WEIGHT_BYTES plusarg is missing");
        check($value$plusargs(
                  "REFERENCE_BIAS_HEX=%s", tvm_reference_bias_hex
              ), "REFERENCE_BIAS_HEX plusarg is missing");
        check($value$plusargs(
                  "REFERENCE_BIAS_BYTES=%d", tvm_reference_bias_bytes
              ), "REFERENCE_BIAS_BYTES plusarg is missing");
        check($value$plusargs(
                  "ADD_EXPECTED_HEX=%s", tvm_add_expected_hex
              ), "ADD_EXPECTED_HEX plusarg is missing");
        check($value$plusargs(
                  "ADD_EXPECTED_BYTES=%d", tvm_add_expected_bytes
              ), "ADD_EXPECTED_BYTES plusarg is missing");
        check($value$plusargs(
                  "CPU_REFERENCE_BIN=%s", tvm_cpu_reference_bin
              ), "CPU_REFERENCE_BIN plusarg is missing");
        check($value$plusargs(
                  "FINAL_EXPECTED_HEX=%s", tvm_final_expected_hex
              ), "FINAL_EXPECTED_HEX plusarg is missing");
        check($value$plusargs(
                  "FINAL_EXPECTED_BYTES=%d", tvm_final_expected_bytes
              ), "FINAL_EXPECTED_BYTES plusarg is missing");
`endif
`else
        check($value$plusargs("EXPECTED_HEX=%s", expected_hex),
              "EXPECTED_HEX plusarg is missing");
        check($value$plusargs("OUTPUT_BYTES=%d", output_bytes),
              "OUTPUT_BYTES plusarg is missing");
        check($value$plusargs("OUTPUT_DDR=%d", output_ddr),
              "OUTPUT_DDR plusarg is missing");
        check($value$plusargs(
                  "EXPECTED_MASTER_WRITES=%d", expected_master_writes),
              "EXPECTED_MASTER_WRITES plusarg is missing");
        check($value$plusargs("SCORE_HEX=%s", score_hex),
              "SCORE_HEX plusarg is missing");
        check($value$plusargs("SCORE_BYTES=%d", score_bytes),
              "SCORE_BYTES plusarg is missing");
        check($value$plusargs("SCORE_L1=%d", score_l1),
              "SCORE_L1 plusarg is missing");
        check($value$plusargs("PROBABILITY_HEX=%s", probability_hex),
              "PROBABILITY_HEX plusarg is missing");
        check($value$plusargs(
                  "PROBABILITY_BYTES=%d", probability_bytes
              ), "PROBABILITY_BYTES plusarg is missing");
        check($value$plusargs("PROBABILITY_L1=%d", probability_l1),
              "PROBABILITY_L1 plusarg is missing");
        check($value$plusargs("CONTEXT_HEX=%s", context_hex),
              "CONTEXT_HEX plusarg is missing");
        check($value$plusargs("CONTEXT_BYTES=%d", context_bytes),
              "CONTEXT_BYTES plusarg is missing");
        check($value$plusargs("CONTEXT_L1=%d", context_l1),
              "CONTEXT_L1 plusarg is missing");
`endif
`ifdef NPU_LARGE_TRANSFORMER_E2E
`ifdef NPU_TVM_MODEL_E2E
        check((command_count >= 1) && (batch_count >= 1) &&
              (weight_bytes >= tvm_matrix_inner * tvm_matrix_cols) &&
              (tvm_reference_weight_bytes ==
               tvm_matrix_inner * tvm_matrix_cols) &&
              (tvm_reference_bias_bytes == tvm_matrix_cols * 4) &&
              (tvm_add_expected_bytes == output_bytes) &&
              (tvm_final_expected_bytes >= 4) &&
              ((tvm_final_expected_bytes % 4) == 0) &&
              (input_bytes == tvm_matrix_rows * tvm_matrix_inner) &&
              (output_bytes ==
               tvm_matrix_rows * tvm_matrix_cols * 4) &&
              (logits_bytes == output_bytes) &&
              (tvm_matrix_rows >= 1) && (tvm_matrix_inner >= 1) &&
              (tvm_matrix_cols >= 1),
              "TVM model fixture dimensions are incorrect");
`elsif NPU_TVM_LARGE_MATRIX_E2E
        check((command_count == 19) && (batch_count == 3) &&
              (dma_command_count == 3) &&
              (weight_bytes == 65600) && (input_bytes == 131072) &&
              (output_bytes == 16384) && (logits_bytes == 512),
              "TVM large-matrix fixture dimensions are incorrect");
`elsif NPU_LARGE_MATRIX_TRANSFORMER_E2E
        check((command_count >= 1025) && (batch_count >= 1) &&
              (weight_bytes == 1001024) && (input_bytes == 2048) &&
              (output_bytes == 2048) && (logits_bytes == 512),
              "large-matrix Transformer fixture dimensions are incorrect");
`elsif NPU_MILLION_TRANSFORMER_E2E
        check((command_count >= 1025) && (batch_count >= 1) &&
              (weight_bytes == 1001024) && (input_bytes == 64) &&
              (output_bytes == 64) && (logits_bytes == 16),
              "million-parameter Transformer fixture dimensions are incorrect");
`elsif NPU_FINITE_L1_TRANSFORMER_E2E
        check((command_count == 950) && (batch_count == 119) &&
              (dma_command_count == 840) &&
              (weight_bytes == 230976) && (input_bytes == 256) &&
              (output_bytes == 256) && (logits_bytes == 64) &&
              (l1_allocation_end <= TB_L1_BYTES),
              "finite-L1 Transformer fixture dimensions are incorrect");
`else
        check((command_count >= 900) && (batch_count >= 1) &&
              (weight_bytes == 230976) && (input_bytes == 256) &&
              (output_bytes == 256) && (logits_bytes == 64),
              "large Transformer fixture dimensions are incorrect");
`endif
        check((command_count <= TB_TRANSFORMER_COMMANDS) &&
              (batch_count <= TB_TRANSFORMER_BATCHES) &&
              (weight_bytes <= TB_TRANSFORMER_WEIGHTS) &&
              (input_bytes <= TB_TRANSFORMER_INPUT_BYTES) &&
              (output_bytes <= TB_TRANSFORMER_OUTPUT_BYTES) &&
              (logits_bytes <= TB_TRANSFORMER_LOGITS_BYTES),
              "large Transformer fixture exceeds testbench storage");
`ifdef NPU_TVM_MODEL_E2E
        check(tvm_reference_weight_bytes <= TB_TRANSFORMER_WEIGHTS,
              "TVM reference weight file exceeds testbench storage");
        check((tvm_reference_bias_bytes <= TB_TRANSFORMER_OUTPUT_BYTES) &&
              (tvm_add_expected_bytes <= TB_TRANSFORMER_OUTPUT_BYTES) &&
              (tvm_final_expected_bytes <= TB_TRANSFORMER_OUTPUT_BYTES),
              "TVM CPU reference file exceeds testbench storage");
`endif
        check((weight_ddr + 64'(weight_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (input_ddr + 64'(input_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (input_base + 64'(input_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (weight_base + 64'(weight_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (work_base + work_bytes <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (output_base + output_region_bytes <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (kv_base + kv_bytes <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (output_ddr + 64'(output_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (logits_ddr + 64'(logits_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)),
              "large Transformer fixture exceeds system memory");
        check((m_axi_addr_base <= input_base) &&
              (input_base + 64'(input_bytes) <=
               m_axi_addr_limit + 64'd8) &&
              (weight_base + 64'(weight_bytes) <=
               m_axi_addr_limit + 64'd8) &&
              (work_base + work_bytes <= m_axi_addr_limit + 64'd8) &&
              (output_base + output_region_bytes <=
               m_axi_addr_limit + 64'd8) &&
              (kv_base + kv_bytes <= m_axi_addr_limit + 64'd8) &&
              (m_axi_addr_limit + 64'd8 <=
               64'(TB_SYSTEM_MEMORY_BYTES)),
              "large Transformer region exceeds AXI Master interval");
`else
        check((command_count <= 64) && (batch_count <= 16) &&
              (weight_bytes <= 4096) && (input_bytes <= 64) &&
              (output_bytes <= 64) && (score_bytes <= 64) &&
              (probability_bytes <= 64) && (context_bytes <= 64),
              "Transformer fixture exceeds testbench storage");
        check((weight_ddr + 64'(weight_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (input_ddr + 64'(input_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)) &&
              (output_ddr + 64'(output_bytes) <=
               64'(TB_SYSTEM_MEMORY_BYTES)),
              "Transformer fixture exceeds system memory");
        check((score_l1 + 64'(score_bytes) <= 64'(TB_L1_BYTES)) &&
              (probability_l1 + 64'(probability_bytes) <=
               64'(TB_L1_BYTES)) &&
              (context_l1 + 64'(context_bytes) <=
               64'(TB_L1_BYTES)),
              "Transformer stage fixture exceeds L1");
        check(output_bytes == 8,
              "Transformer output check currently requires eight bytes");
`endif

        $readmemh(command_hex, transformer_commands, 0, command_count - 1);
        $readmemh(batch_hex, transformer_batch_sizes, 0, batch_count - 1);
        $readmemh(weight_hex, transformer_weights, 0, weight_bytes - 1);
`ifdef NPU_TVM_MODEL_E2E
        $readmemh(
            tvm_reference_weight_hex,
            tvm_reference_weights,
            0,
            tvm_reference_weight_bytes - 1
        );
        $readmemh(
            tvm_reference_bias_hex,
            tvm_reference_bias,
            0,
            tvm_reference_bias_bytes - 1
        );
        $readmemh(
            tvm_add_expected_hex,
            tvm_expected_add,
            0,
            tvm_add_expected_bytes - 1
        );
        $readmemh(
            tvm_final_expected_hex,
            tvm_expected_final,
            0,
            tvm_final_expected_bytes - 1
        );
`endif
        $readmemh(input_hex, transformer_input, 0, input_bytes - 1);
        $readmemh(expected_hex, transformer_expected, 0, output_bytes - 1);
`ifdef NPU_LARGE_TRANSFORMER_E2E
        $readmemh(
            logits_hex,
            transformer_expected_logits,
            0,
            logits_bytes - 1
        );
`else
        $readmemh(score_hex, transformer_expected_score, 0, score_bytes - 1);
        $readmemh(
            probability_hex,
            transformer_expected_probability,
            0,
            probability_bytes - 1
        );
        $readmemh(
            context_hex,
            transformer_expected_context,
            0,
            context_bytes - 1
        );
`endif
`ifdef NPU_TVM_LARGE_MATRIX_E2E
        if ($test$plusargs("TVM_DPI_REFERENCE_ONLY")) begin
            check_tvm_large_matrix_dpi_element(0, 0, output_ddr, 1'b0);
            check_tvm_large_matrix_dpi_element(1, 7, output_ddr, 1'b0);
            check_tvm_large_matrix_dpi_element(7, 8, output_ddr, 1'b0);
            check_tvm_large_matrix_dpi_element(8, 15, output_ddr, 1'b0);
            check_tvm_large_matrix_dpi_element(31, 16, output_ddr, 1'b0);
            check_tvm_large_matrix_dpi_element(32, 23, output_ddr, 1'b0);
            check_tvm_large_matrix_dpi_element(47, 48, output_ddr, 1'b0);
            check_tvm_large_matrix_dpi_element(63, 63, output_ddr, 1'b0);
            $display(
                "TB_TVM_DPI_REFERENCE_PREFLIGHT_PASS checked_outputs=8"
            );
            $finish;
        end
`endif
        transformer_output_ddr_q = 40'(output_ddr);
        transformer_output_bytes_q = output_bytes;
        transformer_m_axi_addr_base_q = 40'(m_axi_addr_base);
        transformer_m_axi_addr_limit_q = 40'(m_axi_addr_limit);
`ifdef NPU_LARGE_TRANSFORMER_E2E
        transformer_logits_ddr_q = 40'(logits_ddr);
        transformer_logits_bytes_q = logits_bytes;
        transformer_write_base_q = 40'(work_base);
        transformer_write_limit_q = 40'(m_axi_addr_limit);
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
        finite_m_axi_addr_base_q = 40'(m_axi_addr_base);
        finite_m_axi_addr_limit_q = 40'(m_axi_addr_limit);
`endif
`endif

        repeat (8) @(posedge core_clk_i);
        @(negedge core_clk_i);
        reset_n = 1'b1;
        repeat (6) @(posedge core_clk_i);
        protocol_checks_enable = 1'b1;
        check(!accept_new_cmd_o,
              "NPU accepted Transformer commands before START");
        axi_write_single(CSR_M_AXI_ADDR_BASE, 64'd0, 8'hff);
        axi_write_single(
            CSR_M_AXI_ADDR_LIMIT, m_axi_addr_limit, 8'hff
        );
        axi_write_single(CSR_INPUT_BASE, input_base, 8'hff);
        axi_write_single(CSR_WEIGHT_BASE, weight_base, 8'hff);
        axi_write_single(CSR_WORK_BASE, work_base, 8'hff);
        axi_write_single(CSR_OUTPUT_BASE, output_base, 8'hff);
        axi_write_single(CSR_KV_BASE, kv_base, 8'hff);
        axi_write_single(
            CSR_M_AXI_ADDR_BASE, m_axi_addr_base, 8'hff
        );
        axi_write_single(CSR_CORE_CONTROL, 64'h1, 8'hff);
        axi_write_single(CSR_L1_HOST_ACCESS_CONTROL, 64'h1, 8'hff);
        repeat (2) @(posedge core_clk_i);
        check(accept_new_cmd_o,
              "NPU did not enter running state for Transformer");
        for (int unsigned index = 0; index < weight_bytes; index++) begin
            u_system_memory.write_byte(
                weight_ddr + 64'(index), transformer_weights[index]
            );
        end
        for (int unsigned index = 0; index < input_bytes; index++) begin
            u_system_memory.write_byte(
                input_ddr + 64'(index), transformer_input[index]
            );
        end
`ifdef NPU_LARGE_TRANSFORMER_E2E
        @(negedge core_clk_i);
        perf_profile_enable_q = 1'b1;
`endif
        command_offset = 0;
        for (int unsigned batch = 0; batch < batch_count; batch++) begin
`ifdef NPU_LARGE_TRANSFORMER_E2E
            if ((batch == 0) ||
                ((batch % 16) == 0) ||
                (batch + 1 == batch_count)) begin
                $display(
                    "TB_LARGE_TRANSFORMER_PROGRESS batch=%0d/%0d command_offset=%0d cycles=%0d",
                    batch + 1, batch_count, command_offset,
                    transformer_cycle_count_q
                );
            end
`endif
            check((transformer_batch_sizes[batch] >= 1) &&
                  (transformer_batch_sizes[batch] <= 8),
                  "Transformer batch file contains an invalid size");
            check(command_offset +
                  32'(transformer_batch_sizes[batch]) <=
                  command_count,
                  "Transformer batches exceed command count");
            run_transformer_batch(
                command_offset, 32'(transformer_batch_sizes[batch])
            );
            command_offset =
                command_offset + 32'(transformer_batch_sizes[batch]);
        end
        check(command_offset == command_count,
              "Transformer batches do not cover every command");
`ifdef NPU_LARGE_TRANSFORMER_E2E
        @(negedge core_clk_i);
        perf_profile_enable_q = 1'b0;
`endif

`ifdef NPU_LARGE_TRANSFORMER_E2E
        actual_probe_hash = 64'hcbf29ce484222325;
        for (output_index = 0; output_index < output_bytes;
             output_index = output_index + 1) begin
            if ((output_index % 8) == 0) begin
                actual_output_word =
                    u_system_memory.read_u64(
                        output_ddr + 64'(output_index)
                    );
            end
            actual_output_byte =
                actual_output_word[(output_index % 8)*8 +: 8];
            if (actual_output_byte != transformer_expected[output_index]) begin
                $fatal(
                    1,
                    "large Transformer encoder output mismatch byte=%0d expected=%0h actual=%0h",
                    output_index,
                    transformer_expected[output_index],
                    actual_output_byte
                );
            end
            actual_probe_hash =
                (actual_probe_hash ^ 64'(actual_output_byte)) *
                64'h00000100000001b3;
        end
        actual_logits_hash = 64'hcbf29ce484222325;
        for (output_index = 0; output_index < logits_bytes;
             output_index = output_index + 1) begin
            if ((output_index % 8) == 0) begin
                actual_logits_word =
                    u_system_memory.read_u64(
                        logits_ddr + 64'(output_index)
                    );
            end
            actual_output_byte =
                actual_logits_word[(output_index % 8)*8 +: 8];
            check(
                actual_output_byte ==
                    transformer_expected_logits[output_index],
                "large Transformer logits byte is incorrect"
            );
            actual_logits_hash =
                (actual_logits_hash ^ 64'(actual_output_byte)) *
                64'h00000100000001b3;
        end
        check(actual_probe_hash == expected_probe_hash,
              "large Transformer encoder digest is incorrect");
        check(actual_logits_hash == expected_logits_hash,
              "large Transformer logits digest is incorrect");
`ifdef NPU_TVM_MODEL_E2E
        begin : tvm_model_dpi_reference_check
            int dpi_accumulator;
            int dpi_lhs;
            int dpi_rhs;
            int dpi_value;
            int dpi_add_value;
            int dpi_final_value;
            int dpi_checks;
            int dpi_add_checks;
            int dpi_final_checks;
            int unsigned dpi_output_index;
            int unsigned dpi_final_index;
            logic [63:0] dpi_output_word64;
            logic [31:0] dpi_output_word;
            logic [31:0] dpi_bias_word;
            logic [31:0] dpi_add_expected_word;
            logic [31:0] dpi_final_expected_word;

            dpi_checks = 0;
            dpi_add_checks = 0;
            dpi_final_checks = 0;
            check(tvm_dpi_model_reset() == 0,
                  "TVM CPU/DPI reference reset failed");
            check(tvm_dpi_model_load(tvm_cpu_reference_bin) == 0,
                  "TVM CPU/DPI reference load failed");
            for (int unsigned row = 0; row < tvm_matrix_rows; row++) begin
                for (int unsigned column = 0;
                     column < tvm_matrix_cols; column++) begin
                    dpi_accumulator = 0;
                    for (int unsigned inner = 0;
                         inner < tvm_matrix_inner; inner++) begin
                        dpi_lhs = $signed(
                            transformer_input[row * tvm_matrix_inner + inner]
                        );
                        dpi_rhs = $signed(
                            tvm_reference_weights[
                                inner * tvm_matrix_cols + column
                            ]
                        );
                        dpi_accumulator = tvm_dpi_i8_mac(
                            dpi_accumulator,
                            dpi_lhs,
                            dpi_rhs
                        );
                    end
                    dpi_output_index = row * tvm_matrix_cols + column;
                    dpi_output_word64 = u_system_memory.read_u64(
                        output_ddr + 64'((dpi_output_index >> 1) * 8)
                    );
                    dpi_output_word = dpi_output_word64[
                        (dpi_output_index[0] * 32) +: 32
                    ];
                    dpi_value = $signed(dpi_output_word);
                    check(dpi_value == dpi_accumulator,
                          "TVM model DPI reference result is incorrect");
                    dpi_checks++;
                    dpi_bias_word = {
                        tvm_reference_bias[column * 4 + 3],
                        tvm_reference_bias[column * 4 + 2],
                        tvm_reference_bias[column * 4 + 1],
                        tvm_reference_bias[column * 4]
                    };
                    dpi_add_expected_word = {
                        tvm_expected_add[dpi_output_index * 4 + 3],
                        tvm_expected_add[dpi_output_index * 4 + 2],
                        tvm_expected_add[dpi_output_index * 4 + 1],
                        tvm_expected_add[dpi_output_index * 4]
                    };
                    dpi_add_value = tvm_dpi_i32_add(
                        dpi_value,
                        $signed(dpi_bias_word)
                    );
                    check(dpi_add_value == $signed(dpi_add_expected_word),
                          "TVM CPU/DPI add result is incorrect");
                    check(tvm_dpi_model_set_npu_output(
                              dpi_output_index, dpi_value
                          ) == 0,
                          "TVM CPU/DPI reference input upload failed");
                    dpi_add_checks++;
                end
            end
            $display(
                "TB_TVM_MODEL_DPI_REFERENCE_PASS checked_outputs=%0d",
                dpi_checks
            );
            $display(
                "TB_TVM_MODEL_RELAX_ADD_DPI_REFERENCE_PASS checked_outputs=%0d",
                dpi_add_checks
            );
            check(tvm_dpi_model_run() == 0,
                  "TVM CPU/DPI full model calculation failed");
            check(tvm_dpi_model_output_count() ==
                  (tvm_final_expected_bytes / 4),
                  "TVM CPU/DPI final output count is incorrect");
            for (dpi_final_index = 0;
                 dpi_final_index < (tvm_final_expected_bytes / 4);
                 dpi_final_index++) begin
                dpi_final_expected_word = {
                    tvm_expected_final[dpi_final_index * 4 + 3],
                    tvm_expected_final[dpi_final_index * 4 + 2],
                    tvm_expected_final[dpi_final_index * 4 + 1],
                    tvm_expected_final[dpi_final_index * 4]
                };
                dpi_final_value = tvm_dpi_model_get_output(dpi_final_index);
                check(dpi_final_value == $signed(dpi_final_expected_word),
                      "TVM CPU/DPI final model output is incorrect");
                dpi_final_checks++;
            end
            $display(
                "TB_TVM_MODEL_CPU_DPI_REFERENCE_PASS checked_outputs=%0d",
                dpi_final_checks
            );
        end
`elsif NPU_TVM_LARGE_MATRIX_E2E
        begin : tvm_dpi_reference_check
            int dpi_checks;
            dpi_checks = 0;
            for (int unsigned row = 0;
                 row < TB_TVM_MATRIX_ROWS;
                 row++) begin
                check_tvm_large_matrix_dpi_element(
                    row,
                    row,
                    output_ddr,
                    1'b1
                );
                dpi_checks++;
            end
            $display(
                "TB_TVM_DPI_REFERENCE_PASS checked_outputs=%0d",
                dpi_checks
            );
        end
`endif
`else
        actual_output_word = u_system_memory.read_u64(output_ddr);
        for (output_index = 0; output_index < output_bytes;
             output_index = output_index + 1) begin
            check(actual_output_word[output_index*8 +: 8] ==
                  transformer_expected[output_index],
                  "Transformer final output byte is incorrect");
        end

        l1_read_word(20'(score_l1), actual_score_word);
        for (output_index = 0; output_index < score_bytes;
             output_index = output_index + 1) begin
            check(actual_score_word[output_index*8 +: 8] ==
                  transformer_expected_score[output_index],
                  "Transformer QK score is incorrect");
        end
        check((actual_score_word[7:0] != 0) &&
              (actual_score_word[15:8] != 0) &&
              (actual_score_word[23:16] != 0) &&
              (actual_score_word[31:24] != 0),
              "Transformer QK score fixture is zero");

        l1_read_word(20'(probability_l1), actual_probability_word);
        for (output_index = 0; output_index < probability_bytes;
             output_index = output_index + 1) begin
            check(actual_probability_word[output_index*8 +: 8] ==
                  transformer_expected_probability[output_index],
                  "Transformer Softmax output is incorrect");
        end

        l1_read_word(20'(context_l1), actual_context_word);
        for (output_index = 0; output_index < context_bytes;
             output_index = output_index + 1) begin
            check(actual_context_word[output_index*8 +: 8] ==
                  transformer_expected_context[output_index],
                  "Transformer attention context is incorrect");
        end
`endif

`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
        check(system_bus_read_handshakes >
              ((weight_bytes + 7) / 8) + ((input_bytes + 7) / 8),
              "finite-L1 schedule did not reload system-memory data");
        check(system_bus_write_handshakes >
              ((output_bytes + 7) / 8) + ((logits_bytes + 7) / 8),
              "finite-L1 schedule did not write intermediate data");
        check(system_aw_handshakes_q == system_bus_write_handshakes &&
              system_w_handshakes_q == system_bus_write_handshakes &&
              system_b_handshakes_q == system_bus_write_handshakes,
              "finite-L1 AXI write channel counts disagree");
        check(finite_dma_read_bursts_q != 0,
              "finite-L1 DMA did not issue a multi-beat read burst");
        check(perf_dma_dispatches_q == 64'(dma_command_count),
              "finite-L1 DMA dispatch count is incorrect");
        check(({1'b0, finite_l1_max_addr_q} + 21'd7 <
               21'(l1_allocation_end)) &&
              (l1_allocation_end <= TB_L1_BYTES),
              "finite-L1 request exceeded the compiled allocation");
        check((finite_system_min_addr_q >= finite_m_axi_addr_base_q) &&
              (finite_system_max_addr_q <= finite_m_axi_addr_limit_q) &&
              (finite_system_max_addr_q <
               40'(TB_SYSTEM_MEMORY_BYTES)),
              "finite-L1 DMA address range exceeds system RAM");
`else
        check(system_bus_read_handshakes >=
              ((weight_bytes + 7) / 8) + ((input_bytes + 7) / 8),
              "Transformer AXI Master read count is too small");
`ifdef NPU_LARGE_TRANSFORMER_E2E
`ifdef NPU_TVM_MODEL_E2E
        check(system_bus_write_handshakes >=
              ((output_bytes + 7) / 8),
`elsif NPU_TVM_LARGE_MATRIX_E2E
        check(system_bus_write_handshakes >=
              ((output_bytes + 7) / 8),
`else
        check(system_bus_write_handshakes >=
              ((output_bytes + 7) / 8) + ((logits_bytes + 7) / 8),
`endif
              "large Transformer AXI Master write count is too small");
        check(system_aw_handshakes_q ==
              system_bus_write_handshakes,
              "large Transformer output AW count is incorrect");
        check(system_w_handshakes_q ==
              system_bus_write_handshakes,
              "large Transformer output W count is incorrect");
        check(system_b_handshakes_q ==
              system_bus_write_handshakes,
              "large Transformer output B count is incorrect");
`else
        check(system_bus_write_handshakes == expected_master_writes,
              "Transformer AXI Master write count is incorrect");
        check(system_aw_handshakes_q == expected_master_writes,
              "Transformer output AW count is incorrect");
        check(system_w_handshakes_q == expected_master_writes,
              "Transformer output W count is incorrect");
        check(system_b_handshakes_q == expected_master_writes,
              "Transformer output B count is incorrect");
`endif
`endif
        check(cfe_low_word_count_q == command_count,
              "Transformer CFE low-word count is incorrect");
        check(cfe_high_word_count_q == command_count,
              "Transformer CFE high-word count is incorrect");
        check(!cfe_expect_high_q,
              "Transformer CFE ended with an unmatched word");
        check(!system_bus_protocol_error,
              "Transformer system-memory AXI model reported an error");
        check(!wdt_reset_req_o,
              "watchdog requested reset during Transformer inference");

`ifdef NPU_LARGE_TRANSFORMER_E2E
`ifdef NPU_FINITE_L1_TRANSFORMER_E2E
        $display(
            "TB_FINITE_L1_ADDRESS_CHECK l1_bytes=%0d allocation_end=%0d max_l1_word=%0d system_base=%0d system_limit=%0d observed_min=%0d observed_max=%0d dma_commands=%0d dma_read_bursts=%0d",
            TB_L1_BYTES, l1_allocation_end, finite_l1_max_addr_q,
            finite_m_axi_addr_base_q, finite_m_axi_addr_limit_q,
            finite_system_min_addr_q, finite_system_max_addr_q,
            dma_command_count, finite_dma_read_bursts_q
        );
`endif
        actual_output_word = u_system_memory.read_u64(output_ddr);
        actual_logits_word = u_system_memory.read_u64(logits_ddr);
        $display(
            "TB_LARGE_TRANSFORMER_ENCODER_PREFIX int8=[%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d]",
            $signed(actual_output_word[7:0]),
            $signed(actual_output_word[15:8]),
            $signed(actual_output_word[23:16]),
            $signed(actual_output_word[31:24]),
            $signed(actual_output_word[39:32]),
            $signed(actual_output_word[47:40]),
            $signed(actual_output_word[55:48]),
            $signed(actual_output_word[63:56])
        );
        $display(
            "TB_LARGE_TRANSFORMER_LOGITS_PREFIX int8=[%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d]",
            $signed(actual_logits_word[7:0]),
            $signed(actual_logits_word[15:8]),
            $signed(actual_logits_word[23:16]),
            $signed(actual_logits_word[31:24]),
            $signed(actual_logits_word[39:32]),
            $signed(actual_logits_word[47:40]),
            $signed(actual_logits_word[55:48]),
            $signed(actual_logits_word[63:56])
        );
        actual_output_word =
            u_system_memory.read_u64(
                output_ddr + 64'(output_bytes) - 64'd8
            );
        actual_logits_word =
            u_system_memory.read_u64(
                logits_ddr + 64'(logits_bytes) - 64'd8
            );
        $display(
            "TB_LARGE_TRANSFORMER_ENCODER_SUFFIX int8=[%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d]",
            $signed(actual_output_word[7:0]),
            $signed(actual_output_word[15:8]),
            $signed(actual_output_word[23:16]),
            $signed(actual_output_word[31:24]),
            $signed(actual_output_word[39:32]),
            $signed(actual_output_word[47:40]),
            $signed(actual_output_word[55:48]),
            $signed(actual_output_word[63:56])
        );
        $display(
            "TB_LARGE_TRANSFORMER_LOGITS_SUFFIX int8=[%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d]",
            $signed(actual_logits_word[7:0]),
            $signed(actual_logits_word[15:8]),
            $signed(actual_logits_word[23:16]),
            $signed(actual_logits_word[31:24]),
            $signed(actual_logits_word[39:32]),
            $signed(actual_logits_word[47:40]),
            $signed(actual_logits_word[55:48]),
            $signed(actual_logits_word[63:56])
        );
        $display(
            "TB_LARGE_TRANSFORMER_DIGEST encoder=%016h logits=%016h",
            actual_probe_hash, actual_logits_hash
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_WINDOW cycles=%0d any_engine=%0d engine_overlap=%0d pending_without_engine=%0d no_pending_task=%0d",
            perf_cycles_q, perf_any_engine_cycles_q,
            perf_engine_overlap_cycles_q,
            perf_pending_without_engine_cycles_q,
            perf_no_pending_task_cycles_q
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_ENGINES dma=%0d matrix=%0d vector=%0d complex=%0d dispatch_dma=%0d dispatch_matrix=%0d dispatch_vector=%0d dispatch_complex=%0d",
            perf_dma_active_cycles_q, perf_matrix_active_cycles_q,
            perf_vector_active_cycles_q, perf_complex_active_cycles_q,
            perf_dma_dispatches_q, perf_matrix_dispatches_q,
            perf_vector_dispatches_q, perf_complex_dispatches_q
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_L1 dma_req=%0d dma_wait=%0d matrix_req=%0d matrix_wait=%0d vector_req=%0d vector_wait=%0d complex_req=%0d complex_wait=%0d",
            perf_dma_l1_request_cycles_q, perf_dma_l1_wait_cycles_q,
            perf_matrix_l1_request_cycles_q,
            perf_matrix_l1_wait_cycles_q,
            perf_vector_l1_request_cycles_q,
            perf_vector_l1_wait_cycles_q,
            perf_complex_l1_request_cycles_q,
            perf_complex_l1_wait_cycles_q
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_DMA idle=%0d check=%0d shape_load=%0d shape_mul=%0d region_check=%0d cursor_init=%0d prep=%0d read_req=%0d read_rsp=%0d convert=%0d rmw_req=%0d rmw_rsp=%0d write_req=%0d write_rsp=%0d advance=%0d done=%0d",
            perf_dma_state_cycles_q[0],
            perf_dma_state_cycles_q[1],
            perf_dma_state_cycles_q[2],
            perf_dma_state_cycles_q[3],
            perf_dma_state_cycles_q[4],
            perf_dma_state_cycles_q[5],
            perf_dma_state_cycles_q[6],
            perf_dma_state_cycles_q[7],
            perf_dma_state_cycles_q[8],
            perf_dma_state_cycles_q[9],
            perf_dma_state_cycles_q[10],
            perf_dma_state_cycles_q[11],
            perf_dma_state_cycles_q[12],
            perf_dma_state_cycles_q[13],
            perf_dma_state_cycles_q[14],
            perf_dma_state_cycles_q[15]
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_COMPLEX idle=%0d check=%0d row_init=%0d vlen_check=%0d vlen_req=%0d vlen_rsp=%0d element_begin=%0d addr_prep=%0d mask_req=%0d mask_rsp=%0d src0_req=%0d src0_rsp=%0d src1_req=%0d src1_rsp=%0d src2_req=%0d src2_rsp=%0d compute=%0d stat_square=%0d stat_accum=%0d math_req=%0d math_rsp=%0d f2i_round=%0d f2i_mag=%0d f2i_sign=%0d f2i_offset=%0d f2i_finish=%0d advance=%0d rmw_req=%0d rmw_rsp=%0d write_req=%0d write_rsp=%0d done=%0d",
            perf_complex_state_cycles_q[0],
            perf_complex_state_cycles_q[1],
            perf_complex_state_cycles_q[2],
            perf_complex_state_cycles_q[3],
            perf_complex_state_cycles_q[4],
            perf_complex_state_cycles_q[5],
            perf_complex_state_cycles_q[6],
            perf_complex_state_cycles_q[7],
            perf_complex_state_cycles_q[8],
            perf_complex_state_cycles_q[9],
            perf_complex_state_cycles_q[10],
            perf_complex_state_cycles_q[11],
            perf_complex_state_cycles_q[12],
            perf_complex_state_cycles_q[13],
            perf_complex_state_cycles_q[14],
            perf_complex_state_cycles_q[15],
            perf_complex_state_cycles_q[16],
            perf_complex_state_cycles_q[17],
            perf_complex_state_cycles_q[18],
            perf_complex_state_cycles_q[19],
            perf_complex_state_cycles_q[20],
            perf_complex_state_cycles_q[21],
            perf_complex_state_cycles_q[22],
            perf_complex_state_cycles_q[23],
            perf_complex_state_cycles_q[24],
            perf_complex_state_cycles_q[25],
            perf_complex_state_cycles_q[26],
            perf_complex_state_cycles_q[27],
            perf_complex_state_cycles_q[28],
            perf_complex_state_cycles_q[29],
            perf_complex_state_cycles_q[30],
            perf_complex_state_cycles_q[31]
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_MATRIX scalar_path=%0d outer_path=%0d start_output=%0d addr_prep=%0d output_check=%0d a_req=%0d a_rsp=%0d b_req=%0d b_rsp=%0d mac_mul=%0d mac_acc=%0d",
            perf_matrix_scalar_cycles_q, perf_matrix_outer_cycles_q,
            perf_scalar_state_cycles_q[2],
            perf_scalar_state_cycles_q[30],
            perf_scalar_state_cycles_q[31],
            perf_scalar_state_cycles_q[3],
            perf_scalar_state_cycles_q[4],
            perf_scalar_state_cycles_q[5],
            perf_scalar_state_cycles_q[6],
            perf_scalar_state_cycles_q[7],
            perf_scalar_state_cycles_q[8]
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_PE_ARRAY e2e_cycles=%0d task_cycles=%0d compute_cycles=%0d active_pe_slots=%0d available_pe_slots=%0d dispatches=%0d",
            perf_cycles_q, perf_direct_array_task_cycles_q,
            perf_direct_array_compute_cycles_q,
            perf_direct_array_active_pe_slots_q,
            perf_direct_array_available_pe_slots_q,
            perf_direct_array_dispatches_q
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_OUTER idle=%0d start_tile=%0d load=%0d load_drain=%0d mac=%0d epilogue=%0d c_read_req=%0d c_read_rsp=%0d c_write_req=%0d c_write_rsp=%0d next_tile=%0d done=%0d",
            perf_outer_state_cycles_q[0],
            perf_outer_state_cycles_q[1],
            perf_outer_state_cycles_q[3] +
                perf_outer_state_cycles_q[4],
            perf_outer_state_cycles_q[6],
            perf_outer_mac_cycles_q,
            perf_outer_state_cycles_q[7],
            perf_outer_state_cycles_q[2],
            64'd0,
            perf_outer_state_cycles_q[8],
            perf_outer_state_cycles_q[9],
            64'd0,
            perf_outer_state_cycles_q[10]
        );
        $display(
            "TB_LARGE_TRANSFORMER_PERF_EPILOGUE src2_req=%0d src2_rsp=%0d bias_req=%0d bias_rsp=%0d requant_req=%0d requant_rsp=%0d epilogue=%0d ep_mul=%0d ep_shift=%0d ep_clip=%0d rmw_req=%0d rmw_rsp=%0d write_req=%0d write_rsp=%0d done=%0d",
            perf_scalar_state_cycles_q[9],
            perf_scalar_state_cycles_q[10],
            perf_scalar_state_cycles_q[11],
            perf_scalar_state_cycles_q[12],
            perf_scalar_state_cycles_q[13],
            perf_scalar_state_cycles_q[14],
            perf_scalar_state_cycles_q[15],
            perf_scalar_state_cycles_q[16],
            perf_scalar_state_cycles_q[17],
            perf_scalar_state_cycles_q[18],
            perf_scalar_state_cycles_q[19],
            perf_scalar_state_cycles_q[20],
            perf_scalar_state_cycles_q[21],
            perf_scalar_state_cycles_q[22],
            perf_scalar_state_cycles_q[23]
        );
        $display(
`ifdef NPU_TVM_MODEL_E2E
            "TB_TVM_MODEL_E2E_PASS commands=%0d batches=%0d weights=%0d encoder_bytes=%0d logits_bytes=%0d cycles=%0d master_reads=%0d master_writes=%0d",
`elsif NPU_TVM_LARGE_MATRIX_E2E
            "TB_TVM_LARGE_MATRIX_E2E_PASS commands=%0d batches=%0d weights=%0d encoder_bytes=%0d logits_bytes=%0d cycles=%0d master_reads=%0d master_writes=%0d",
`elsif NPU_LARGE_MATRIX_TRANSFORMER_E2E
            "TB_LARGE_MATRIX_TRANSFORMER_E2E_PASS commands=%0d batches=%0d weights=%0d encoder_bytes=%0d logits_bytes=%0d cycles=%0d master_reads=%0d master_writes=%0d",
`elsif NPU_MILLION_TRANSFORMER_E2E
            "TB_MILLION_TRANSFORMER_E2E_PASS commands=%0d batches=%0d weights=%0d encoder_bytes=%0d logits_bytes=%0d cycles=%0d master_reads=%0d master_writes=%0d",
`elsif NPU_FINITE_L1_TRANSFORMER_E2E
            "TB_LARGE_TRANSFORMER_FINITE_L1_E2E_PASS commands=%0d batches=%0d weights=%0d encoder_bytes=%0d logits_bytes=%0d cycles=%0d master_reads=%0d master_writes=%0d",
`else
            "TB_LARGE_TRANSFORMER_E2E_PASS commands=%0d batches=%0d weights=%0d encoder_bytes=%0d logits_bytes=%0d cycles=%0d master_reads=%0d master_writes=%0d",
`endif
            command_count, batch_count, weight_bytes, output_bytes,
            logits_bytes, transformer_cycle_count_q,
            system_bus_read_handshakes,
            system_bus_write_handshakes
        );
`else
        $display(
            "TB_TRANSFORMER_STAGES score=[%0d,%0d,%0d,%0d] probability=[%0d,%0d,%0d,%0d] context=[%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d]",
            $signed(actual_score_word[7:0]),
            $signed(actual_score_word[15:8]),
            $signed(actual_score_word[23:16]),
            $signed(actual_score_word[31:24]),
            $signed(actual_probability_word[7:0]),
            $signed(actual_probability_word[15:8]),
            $signed(actual_probability_word[23:16]),
            $signed(actual_probability_word[31:24]),
            $signed(actual_context_word[7:0]),
            $signed(actual_context_word[15:8]),
            $signed(actual_context_word[23:16]),
            $signed(actual_context_word[31:24]),
            $signed(actual_context_word[39:32]),
            $signed(actual_context_word[47:40]),
            $signed(actual_context_word[55:48]),
            $signed(actual_context_word[63:56])
        );
        $display(
            "TB_TRANSFORMER_OUTPUT int8=[%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d]",
            $signed(actual_output_word[7:0]),
            $signed(actual_output_word[15:8]),
            $signed(actual_output_word[23:16]),
            $signed(actual_output_word[31:24]),
            $signed(actual_output_word[39:32]),
            $signed(actual_output_word[47:40]),
            $signed(actual_output_word[55:48]),
            $signed(actual_output_word[63:56])
        );
        $display(
            "TB_TRANSFORMER_E2E_PASS commands=%0d batches=%0d master_reads=%0d master_writes=%0d",
            command_count, batch_count, system_bus_read_handshakes,
            system_bus_write_handshakes
        );
`endif
        $finish;
    end
`else
    initial begin
        logic [31:0] vector_l1_before_int16;
        logic [63:0] control_status;
        logic [79:0] command_payload;
        int unsigned reset_wait_cycles;

        core_clk_i = 1'b0;
        reset_n = 1'b0;
        s_axis_eth_rx_tdata_i = 64'd0;
        s_axis_eth_rx_tkeep_i = 8'd0;
        s_axis_eth_rx_tlast_i = 1'b0;
        s_axis_eth_rx_tvalid_i = 1'b0;
        external_axis_dma_start_i = 1'b0;
        external_axis_dma_dst_addr_i = 48'd0;
        external_axis_dma_byte_count_i = 21'd0;
        dvfs_prepare_req_i = 1'b0;
        soft_reset_req_i = 1'b0;
        power_down_req_i = 1'b0;
        system_bus_backpressure = 1'b1;
        dependency_check_enable_q = 1'b0;
        protocol_checks_enable = 1'b0;
        system_dma_write_check_q = 1'b0;

        s_axi_awid_i = '0;
        s_axi_awaddr_i = '0;
        s_axi_awlen_i = '0;
        s_axi_awsize_i = 3'd3;
        s_axi_awburst_i = 2'b01;
        s_axi_awlock_i = 1'b0;
        s_axi_awcache_i = 4'd0;
        s_axi_awprot_i = 3'd0;
        s_axi_awqos_i = 4'd0;
        s_axi_awvalid_i = 1'b0;
        s_axi_wdata_i = 64'd0;
        s_axi_wstrb_i = 8'd0;
        s_axi_wlast_i = 1'b0;
        s_axi_wvalid_i = 1'b0;
        s_axi_bready_i = 1'b0;
        s_axi_arid_i = '0;
        s_axi_araddr_i = '0;
        s_axi_arlen_i = '0;
        s_axi_arsize_i = 3'd3;
        s_axi_arburst_i = 2'b01;
        s_axi_arlock_i = 1'b0;
        s_axi_arcache_i = 4'd0;
        s_axi_arprot_i = 3'd0;
        s_axi_arqos_i = 4'd0;
        s_axi_arvalid_i = 1'b0;
        s_axi_rready_i = 1'b0;
        for (int unsigned index = 0; index < 8; index++) begin
            command_words[index] = 128'd0;
        end

        repeat (8) @(posedge core_clk_i);
        @(negedge core_clk_i);
        reset_n = 1'b1;
        repeat (6) @(posedge core_clk_i);
        protocol_checks_enable = 1'b1;
        check(!accept_new_cmd_o,
              "NPU accepted commands before CORE_CONTROL.START");

        axi_write_single(CSR_CORE_CONTROL, 64'h1, 8'hff);
        axi_write_single(CSR_L1_HOST_ACCESS_CONTROL, 64'h1, 8'hff);
        repeat (2) @(posedge core_clk_i);
        check(accept_new_cmd_o, "NPU did not enter the running state");

        // Matrix producer and Vector consumer use event 0:1.
        l1_write_word(20'h00100, 64'h0000_0204_ff03_0201, 8'h3f);
        l1_write_word(20'h00200, 64'h0000_0000_0000_ff02, 8'h03);
        l1_write_word(20'h00208, 64'h0000_0000_0000_0103, 8'h03);
        l1_write_word(20'h00210, 64'h0000_0000_0000_04fe, 8'h03);
        l1_write_word(20'h00300, 64'h0a07_0301_00ff_fcf8, 8'hff);
        l1_write_word(20'h00400, 64'h0101_0101_0101_0101, 8'hff);

        command_payload = {
            14'h004, 14'h008, 14'h018, 12'd0,
            6'd1, 6'd1, 6'd2,
            1'b0, NPU_DTYPE_INT32, 5'd0
        };
        command_words[0] = make_command(
            6'd12, 10'h101, NPU_DTYPE_INT8, command_payload,
            8'hff, 8'hff, 8'h01
        );
        command_payload = {
            16'h0030, 16'h0040, 16'h0000, 16'h0050,
            5'd0, 5'd7, 2'd0, 2'd0, 2'd0
        };
        command_words[1] = make_command(
            6'd16, 10'h102, NPU_DTYPE_INT8, command_payload,
            8'h01, 8'hff, 8'hff
        );
        dependency_check_enable_q = 1'b1;
        axi_submit_commands(2);
        read_command_response(12'h101, NPU_STATUS_SUCCESS);
        read_command_response(12'h102, NPU_STATUS_SUCCESS);

        ctl_request(NPU_CTL_WAIT, 64'h001, 64'd50000, ctl_data);
        check(ctl_data[2:0] == NPU_EVENT_SUCCESS,
              "WAIT did not return event success");
        check(ctl_data[19:8] == 12'h101,
              "WAIT returned the wrong producer command_id");

        ctl_request(NPU_CTL_FENCE, 64'hf, 64'd50000, ctl_data);
        check(ctl_data[7:0] == NPU_STATUS_SUCCESS,
              "FENCE returned a failure for valid tasks");
        dependency_check_enable_q = 1'b0;

        query_task(12'h101, 3'd0, ctl_data);
        check((ctl_data[3:0] == 4'd3) &&
              (ctl_data[11:4] == NPU_STATUS_SUCCESS) &&
              (ctl_data[23:12] == 12'h101),
              "Matrix terminal status is incorrect");
        query_task(12'h101, 3'd3, ctl_data);
        check(ctl_data == 64'd4, "Matrix progress is not four outputs");
        query_task(12'h102, 3'd0, ctl_data);
        check((ctl_data[3:0] == 4'd3) &&
              (ctl_data[11:4] == NPU_STATUS_SUCCESS),
              "Vector terminal status is incorrect");
        query_task(12'h102, 3'd3, ctl_data);
        check(ctl_data == 64'd8, "Vector progress is not eight outputs");

        l1_read_word(20'h00600, read_data);
        check(read_data == 64'h0000_000d_0000_0002,
              "Matrix result row zero is incorrect");
        l1_read_word(20'h00608, read_data);
        check(read_data == 64'h0000_000d_0000_0006,
              "Matrix result row one is incorrect");
        l1_read_word(20'h00500, read_data);
        check(read_data == 64'h0b08_0402_0100_fdf9,
              "Vector result is incorrect");
        acknowledge_task(12'h101);
        acknowledge_task(12'h102);
        query_task(12'h101, 3'd0, ctl_data);
        check((ctl_data[3:0] == 4'd0) &&
              (ctl_data[11:4] == NPU_STATUS_NOT_FOUND),
              "ACK did not release the Matrix task slot");
        // DMA moves eight bytes from a normal system-bus memory target into L1.
        u_system_memory.write_u64(64'h3000, 64'h0a07_0301_00ff_fcf8);
        command_payload = {
            28'h800_3000, 28'h000_0900, 20'd8,
            NPU_DTYPE_INT8, 1'b0, 1'b0
        };
        command_words[0] = make_command(
            6'd5, 10'h103, NPU_DTYPE_INT8, command_payload,
            8'hff, 8'hff, 8'hff
        );
        axi_submit_commands(1);
        read_command_response(12'h103, NPU_STATUS_SUCCESS);
        ctl_request(NPU_CTL_FENCE, 64'h1, 64'd50000, ctl_data);
        check(ctl_data[7:0] == NPU_STATUS_SUCCESS,
              "DMA FENCE returned a failure");
        query_task(12'h103, 3'd3, ctl_data);
        check(ctl_data == 64'd8, "DMA progress is not eight bytes");
        l1_read_word(20'h00900, read_data);
        check(read_data == 64'h0a07_0301_00ff_fcf8,
              "DMA system-memory-to-L1 result is incorrect");
        acknowledge_task(12'h103);

        // DMA moves eight aligned INT8 values with one full-width AXI write.
        l1_write_word(20'h00d00, 64'h8877_6655_4433_2211, 8'hff);
        check((system_bus_write_handshakes == 32'd0) &&
              (system_aw_handshakes_q == 32'd0) &&
              (system_w_handshakes_q == 32'd0) &&
              (system_b_handshakes_q == 32'd0),
              "system writes occurred before the L1-to-system DMA");
        system_dma_write_check_q = 1'b1;
        command_payload = {
            28'h000_0d00, 28'h800_3100, 20'd8,
            NPU_DTYPE_INT8, 1'b0, 1'b0
        };
        command_words[0] = make_command(
            6'd5, 10'h109, NPU_DTYPE_INT8, command_payload,
            8'hff, 8'hff, 8'h02
        );
        axi_submit_commands(1);
        read_command_response(12'h109, NPU_STATUS_SUCCESS);
        ctl_request(NPU_CTL_WAIT, 64'h002, 64'd50000, ctl_data);
        check(ctl_data[2:0] == NPU_EVENT_SUCCESS,
              "L1-to-system DMA event did not report success");
        check(ctl_data[19:8] == 12'h109,
              "L1-to-system DMA event returned the wrong producer");
        query_task(12'h109, 3'd0, ctl_data);
        check((ctl_data[3:0] == 4'd3) &&
              (ctl_data[11:4] == NPU_STATUS_SUCCESS) &&
              (ctl_data[23:12] == 12'h109),
              "L1-to-system DMA terminal status is incorrect");
        query_task(12'h109, 3'd3, ctl_data);
        check(ctl_data == 64'd8,
              "L1-to-system DMA progress is not eight bytes");
        check((system_aw_handshakes_q == 32'd1) &&
              (system_w_handshakes_q == 32'd1) &&
              (system_b_handshakes_q == 32'd1) &&
              (system_bus_write_handshakes == 32'd1),
              "L1-to-system DMA did not complete one AW/W/B transfer");
        check(u_system_memory.read_u64(64'h3100) ==
              64'h8877_6655_4433_2211,
              "L1-to-system DMA memory result is incorrect");
        acknowledge_task(12'h109);
        query_task(12'h109, 3'd0, ctl_data);
        check((ctl_data[3:0] == 4'd0) &&
              (ctl_data[11:4] == NPU_STATUS_NOT_FOUND),
              "L1-to-system DMA ACK did not release its task slot");
        system_dma_write_check_q = 1'b0;

        /*
         * Execute twenty commands directly from system memory.  Command zero
         * starts a DMA while the sequencer fetches the remaining NOPs, so
         * this also exercises transaction-level sharing of the NPU M2 port.
         */
        command_payload = {
            28'h800_3000, 28'h000_0f00, 20'd8,
            NPU_DTYPE_INT8, 1'b0, 1'b0
        };
        command_words[0] = make_command(
            6'd5, 10'h120, NPU_DTYPE_INT8, command_payload,
            8'hff, 8'hff, 8'hff
        );
        for (int unsigned index = 1; index < 20; index++) begin
            command_words[index] = make_command(
                6'd0, 10'(10'h120 + index), NPU_DTYPE_INT8, 80'd0,
                8'hff, 8'hff, 8'hff
            );
        end
        for (int unsigned index = 0; index < 20; index++) begin
            u_system_memory.write_u64(
                64'h3800 + 64'(index * 16), command_words[index][63:0]
            );
            u_system_memory.write_u64(
                64'h3808 + 64'(index * 16), command_words[index][127:64]
            );
        end
        axi_write_single(CSR_PROGRAM_ADDR, 64'h3800, 8'hff);
        axi_write_single(CSR_PROGRAM_COMMAND_COUNT, 64'd20, 8'hff);
        axi_write_single(CSR_PROGRAM_CONTROL, 64'd1, 8'hff);
        for (reset_wait_cycles = 0;
             reset_wait_cycles < 5000;
             reset_wait_cycles = reset_wait_cycles + 1) begin
            @(posedge core_clk_i);
            if (dut.program_done) begin
                break;
            end
        end
        $display(
            "TB_STATIC_PROGRAM state=%0d busy=%0b done=%0b error=%0b status=%0h submitted=%0d completed=%0d outstanding=%0d occupancy=%0d mif_state=%0d",
            dut.u_program_sequencer.state_q,
            dut.program_busy, dut.program_done, dut.program_error,
            dut.program_error_status, dut.program_submitted_count,
            dut.program_completed_count,
            dut.u_program_sequencer.outstanding_q,
            dut.task_occupancy, dut.u_memory_path.u_mif_system_path.u_axi_mif_master.state_q
        );
        check(dut.program_done && !dut.program_busy && !dut.program_error,
              "static program did not finish successfully");
        axi_read_single(CSR_PROGRAM_STATUS, control_status);
        check(control_status[2:0] == 3'b010,
              "static program status is incorrect");
        axi_read_single(CSR_PROGRAM_SUBMITTED, control_status);
        check(control_status[31:0] == 32'd20,
              "static program submitted count is incorrect");
        axi_read_single(CSR_PROGRAM_COMPLETED, control_status);
        check(control_status[31:0] == 32'd20,
              "static program completed count is incorrect");
        check(dut.task_occupancy == 16'd0,
              "static program did not automatically ACK its tasks");
        l1_read_word(20'h00f00, read_data);
        check(read_data == 64'h0a07_0301_00ff_fcf8,
              "static program DMA result is incorrect");
        axi_write_single(CSR_PROGRAM_CONTROL, 64'd2, 8'hff);

        // Complex ACT demonstrates INT to internal math to INT.
        l1_write_word(20'h00700, 64'h0000_0000_0400_fffc, 8'h0f);
        command_payload = {
            16'h0070, 16'h0000, 16'h0080,
            5'd0, 8'd3,
            2'd1, 4'd0, 4'd0, NPU_DTYPE_INT8, 2'd0, 5'd0
        };
        command_words[0] = make_command(
            6'd26, 10'h104, NPU_DTYPE_INT8, command_payload,
            8'hff, 8'hff, 8'hff
        );
        axi_submit_commands(1);
        read_command_response(12'h104, NPU_STATUS_SUCCESS);
        ctl_request(NPU_CTL_FENCE, 64'h8, 64'd50000, ctl_data);
        check(ctl_data[7:0] == NPU_STATUS_SUCCESS,
              "Complex FENCE returned a failure");
        query_task(12'h104, 3'd3, ctl_data);
        check(ctl_data == 64'd4, "Complex progress is not four outputs");
        l1_read_word(20'h00800, read_data);
        check((read_data & 64'hffff_ffff) == 64'h0100_ffff,
              "Complex ACT result is incorrect");
        acknowledge_task(12'h104);

        // INT16 Vector ADD verifies 16-bit loads, arithmetic and stores.
        l1_write_word(
            20'h00a00, 64'hfc70_012c_fffe_0001, 8'hff
        );
        l1_write_word(
            20'h00a10, 64'h0008_fff9_0006_0005, 8'hff
        );
        vector_l1_before_int16 = vector_l1_handshakes_q;
        command_payload = {
            16'h00a0, 16'h00a1, 16'h0000, 16'h00a2,
            5'd0, 5'd3, 2'd0, 2'd0, 2'd0
        };
        command_words[0] = make_command(
            6'd16, 10'h105, NPU_DTYPE_INT16, command_payload,
            8'hff, 8'hff, 8'hff
        );
        axi_submit_commands(1);
        read_command_response(12'h105, NPU_STATUS_SUCCESS);
        ctl_request(NPU_CTL_FENCE, 64'h4, 64'd50000, ctl_data);
        check(ctl_data[7:0] == NPU_STATUS_SUCCESS,
              "INT16 Vector FENCE returned a failure");
        query_task(12'h105, 3'd0, ctl_data);
        check((ctl_data[3:0] == 4'd3) &&
              (ctl_data[11:4] == NPU_STATUS_SUCCESS),
              "INT16 Vector task status is incorrect");
        query_task(12'h105, 3'd3, ctl_data);
        check(ctl_data == 64'd4,
              "INT16 Vector progress is not four outputs");
        l1_read_word(20'h00a20, read_data);
        check(read_data == 64'hfc78_0125_0004_0006,
              "INT16 Vector result is incorrect");
        check(vector_l1_handshakes_q == vector_l1_before_int16 + 32'd12,
              "INT16 Vector request count is incorrect");
        acknowledge_task(12'h105);

        // INT8 Vector ADD selects two's-complement wraparound explicitly.
        l1_write_word(
            20'h00e00, 64'h807f_7f80_0100_ff7f, 8'hff
        );
        l1_write_word(
            20'h00e10, 64'hff01_01ff_7fff_0201, 8'hff
        );
        command_payload = {
            16'h00e0, 16'h00e1, 16'h0000, 16'h00e2,
            5'd0, 5'd7, 2'd0, 2'd0, 2'd2
        };
        command_words[0] = make_command(
            6'd16, 10'h10a, NPU_DTYPE_INT8, command_payload,
            8'hff, 8'hff, 8'hff
        );
        axi_submit_commands(1);
        read_command_response(12'h10a, NPU_STATUS_SUCCESS);
        ctl_request(NPU_CTL_FENCE, 64'h4, 64'd50000, ctl_data);
        check(ctl_data[7:0] == NPU_STATUS_SUCCESS,
              "wraparound Vector FENCE returned a failure");
        query_task(12'h10a, 3'd3, ctl_data);
        check(ctl_data == 64'd8,
              "wraparound Vector progress is not eight outputs");
        l1_read_word(20'h00e20, read_data);
        check(read_data == 64'h7f80_807f_80ff_0180,
              "wraparound Vector ADD result is incorrect");
        acknowledge_task(12'h10a);

        // INT16 Matrix uses tiled B storage and INT16 output scaling.
        l1_write_word(
            20'h00b00, 64'hffff_0003_0002_0001, 8'hff
        );
        l1_write_word(
            20'h00b08, 64'h0000_0000_0002_0004, 8'h0f
        );
        l1_write_word(
            20'h00b40, 64'h0000_0000_ffff_0002, 8'h0f
        );
        l1_write_word(
            20'h00b50, 64'h0000_0000_0001_0003, 8'h0f
        );
        l1_write_word(
            20'h00b60, 64'h0000_0000_0004_fffe, 8'h0f
        );

        command_payload = {
            14'h02c, 14'h02d, 14'h031, 12'd0,
            6'd1, 6'd1, 6'd2,
            1'b0, NPU_DTYPE_INT16, 5'd1
        };
        command_words[0] = make_command(
            6'd12, 10'h106, NPU_DTYPE_INT16, command_payload,
            8'hff, 8'hff, 8'hff
        );

        // INT32 output does not accept a nonzero output shift.
        command_payload[6:5] = NPU_DTYPE_INT32;
        command_words[1] = make_command(
            6'd12, 10'h107, NPU_DTYPE_INT16, command_payload,
            8'hff, 8'hff, 8'hff
        );

        axi_submit_commands(2);
        read_command_response(12'h106, NPU_STATUS_SUCCESS);
        read_command_response(12'h107, NPU_STATUS_SUCCESS);

        // Cancel an active Matrix FENCE request.
        axi_write_single(CTL_ARG0, 64'h2, 8'hff);
        axi_write_single(CTL_ARG1, 64'd50000, 8'hff);
        axi_write_single(CTL_START, 64'd3, 8'hff);
        axi_write_single(CTL_CANCEL, 64'd1, 8'hff);
        axi_read_single(CTL_STATUS, control_status);
        check(control_status[1] && !control_status[0] &&
              (control_status[15:8] == NPU_STATUS_ABORTED) &&
              (control_status[63:16] == 48'd0) &&
              (control_status[7:2] == 6'd0),
              "CTL_CANCEL did not finish the FENCE as ABORTED");
        axi_read_single(CTL_RESULT, ctl_data);
        check(ctl_data[7:0] == NPU_STATUS_ABORTED,
              "CTL_CANCEL result is not ABORTED");

        ctl_request(NPU_CTL_FENCE, 64'h2, 64'd50000, ctl_data);
        check(ctl_data[7:0] == NPU_STATUS_BAD_DESC,
              "invalid Matrix payload did not produce BAD_DESC");
        for (int unsigned index = 0; index < 2; index++) begin
            query_task(12'(12'h106 + index), 3'd0, ctl_data);
            check((ctl_data[3:0] == 4'd3) &&
                  (ctl_data[11:4] ==
                   (index == 0 ? NPU_STATUS_SUCCESS :
                                 NPU_STATUS_BAD_DESC)),
                  "INT16 Matrix task status is incorrect");
            query_task(12'(12'h106 + index), 3'd3, ctl_data);
            check(ctl_data == (index == 0 ? 64'd4 : 64'd0),
                  "INT16 Matrix progress is incorrect");
            if (index == 0) begin
                acknowledge_task(12'h106);
            end
        end
        l1_read_word(20'h00c40, read_data);
        check(read_data == 64'h0006_0003_0006_0001,
              "INT16 Matrix output scaling result is incorrect");
        $display(
            "TB_INT16_MATRIX_L1 valid=%0d invalid=%0d",
            matrix_int16_valid_l1_handshakes_q,
            matrix_int16_invalid_l1_handshakes_q
        );
        // This scaled INT16 output uses the scalar path because the outer
        // path produces INT32 tiles.
        check(matrix_int16_valid_l1_handshakes_q == 32'd20,
              "INT16 Matrix issued an unexpected L1 request count");
        check(matrix_int16_invalid_l1_handshakes_q == 32'd0,
              "invalid Matrix payload issued an L1 request");

        repeat (5) @(posedge core_clk_i);
        $display(
            "TB_SYSTEM_COUNTS system_reads=%0d system_writes=%0d",
            system_bus_read_handshakes,
            system_bus_write_handshakes
        );
        check(system_bus_read_handshakes == 32'd42,
              "system-bus read count does not include program and DMA beats");
        check(system_bus_write_handshakes == 32'd1,
              "system-bus write count does not include the DMA write beat");
        check(!system_bus_protocol_error,
              "system-bus AXI model detected a protocol error");
        check(cfe_low_word_count_q == 32'd29,
              "CFE did not receive twenty-nine command low words");
        check(cfe_high_word_count_q == 32'd29,
              "CFE did not receive twenty-nine command high words");
        check(!cfe_expect_high_q, "CFE ended with an unmatched low word");
        check(!wdt_reset_req_o, "watchdog unexpectedly requested reset");
        check(!(irq_done_o || irq_exception_o || irq_error_o),
              "masked interrupt unexpectedly asserted");

        // Keep the terminal BAD_DESC task unacknowledged.  A soft reset must
        // complete even though the task table still contains this entry.
        check(dut.task_occupancy == 16'd1,
              "soft-reset fixture did not retain one terminal task");
        check(!dut.scheduler_idle,
              "Scheduler reported idle with a retained terminal task");
        @(negedge core_clk_i);
        soft_reset_req_i = 1'b1;
        for (reset_wait_cycles = 0;
             reset_wait_cycles < 200;
             reset_wait_cycles = reset_wait_cycles + 1) begin
            @(posedge core_clk_i);
            if (soft_reset_done_o) begin
                break;
            end
        end
        check(soft_reset_done_o,
              "soft reset timed out with a retained terminal task");
        check(dut.task_occupancy == 16'd0,
              "soft reset did not clear the retained terminal task");
        $display(
            "TB_SOFT_RESET_PASS retained_tasks=1 completion_cycles=%0d",
            reset_wait_cycles + 1
        );

        @(negedge core_clk_i);
        soft_reset_req_i = 1'b0;
        for (reset_wait_cycles = 0;
             reset_wait_cycles < 20;
             reset_wait_cycles = reset_wait_cycles + 1) begin
            @(posedge core_clk_i);
            if (!soft_reset_done_o) begin
                break;
            end
        end
        check(!soft_reset_done_o,
              "soft reset completion stayed asserted after request release");
        repeat (2) @(posedge core_clk_i);
        check(!accept_new_cmd_o,
              "NPU accepted commands after returning to the stopped state");
        check(core_idle_o,
              "NPU did not become idle after soft reset");

        $display(
            "TB_SYSTEM_PASS static_commands=20 system_reads=%0d system_writes=%0d matrix_l1=%0d vector_l1=%0d",
            system_bus_read_handshakes,
            system_bus_write_handshakes, matrix_l1_handshakes_q,
            vector_l1_handshakes_q
        );
        $finish;
    end
`endif

    initial begin
`ifdef NPU_LARGE_TRANSFORMER_E2E
        #2000000000;
        $fatal(1, "large Transformer system test timed out");
`else
        #20000000;
        $fatal(1, "single-core system test timed out");
`endif
    end

endmodule
