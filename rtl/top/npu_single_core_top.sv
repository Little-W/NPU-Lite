`timescale 1ns/1ps

module npu_single_core_top #(
  parameter int unsigned MATRIX_PHYSICAL_PE_COUNT = 16,
    parameter int unsigned AXI_S_ID_W   = 8,
    parameter int unsigned AXI_S_ADDR_W = 24,
    parameter int unsigned AXI_M_ID_W   = 8,
    parameter int unsigned AXI_M_ADDR_W = 40,
    parameter int unsigned AXI_M_DATA_W = 64,
    parameter int unsigned L1_BYTES     = 2 * 1024 * 1024,
    parameter int unsigned L1_BANKS     = 16,
    parameter int unsigned MATRIX_L1_DATA_W = 256,
    parameter int unsigned TASK_SLOTS   = 8,
    parameter int unsigned EVENT_COUNT  = 255,
    parameter int unsigned BASE_MUL_ROWS = 16,
    parameter int unsigned BASE_MUL_COLS = 16,
    parameter bit MATRIX_SCALAR_ENABLE = 1'b1,
    parameter bit MATRIX_W4A8_ONLY = 1'b0,
    parameter bit MATRIX_MQR1_REQUANT_ENABLE = 1'b1,
    parameter bit VECTOR_ENABLE = 1'b1,
    parameter int COMPLEX_ONLINE_LANES=4,
    parameter bit COMPLEX_GENERIC_SUM_STREAMS = 1'b1,
    parameter bit COMPLEX_GENERIC_SOFTMAX_STAT = 1'b1,
    parameter bit COMPLEX_FP16_MIXED_PIPELINE = 1'b1,
    parameter bit COMPLEX_MIXED_FMA_STREAM = 1'b1,
    parameter bit COMPLEX_LEGACY_SLOW_CONTROLLER = 1'b1,
    parameter bit COMPLEX_QWEN_NORM_ONLY_CONTROLLER = 1'b0,
    parameter int unsigned COMPLEX_RMS_A8_CACHE_DEPTH = 2048,
    // Static Qwen packages use fewer than 512 external descriptors.  Keep
    // the cache capacity configurable so SoC builds can trade BRAM for hits.
    parameter int unsigned DESC_CACHE_ENTRIES = 512,
    // Current external Matrix/Complex descriptor ABI defines at most 1728
    // payload bits. Generic integrations retain the full 2048-bit context.
    parameter int unsigned DESC_CONTEXT_W = 2048,
    // Keep the AXI read ring configurable so SoC builds can trade a small
    // amount of buffering for better DDR latency hiding.  The default keeps
    // the historical eight-burst contract; performance builds may override
    // this without changing the instruction ABI.
    parameter int unsigned MIF_READ_OUTSTANDING = 8,
    parameter int unsigned MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS = 4
) (
    input  logic                       core_clk_i,
    input  logic                       noc_clk_i,
    input  logic                       reset_n,

    // AXI-Stream Ethernet RX ingress and sideband DMA command.  The board
    // wrapper decodes the packet header; this endpoint writes the payload to
    // the configured external-memory address through the DMA MIF master.
    input  logic [63:0]                s_axis_eth_rx_tdata_i,
    input  logic [7:0]                 s_axis_eth_rx_tkeep_i,
    input  logic                       s_axis_eth_rx_tlast_i,
    input  logic                       s_axis_eth_rx_tvalid_i,
    output logic                       s_axis_eth_rx_tready_o,
    input  logic                       external_axis_dma_start_i,
    input  logic [47:0]                external_axis_dma_dst_addr_i,
    input  logic [20:0]                external_axis_dma_byte_count_i,
    output logic                       external_axis_dma_ready_o,
    output logic                       external_axis_dma_active_o,
    output logic                       external_axis_dma_done_o,
    output logic                       external_axis_dma_protocol_error_o,
    output logic                       external_axis_dma_bus_error_o,
    output logic [2:0]                 external_axis_dma_bus_error_status_o,
    output logic [47:0]                external_axis_dma_fault_addr_o,

    input  logic                       dvfs_prepare_req_i,
    output logic                       dvfs_prepare_ack_o,
    input  logic                       soft_reset_req_i,
    output logic                       soft_reset_done_o,
    input  logic                       power_down_req_i,
    output logic                       power_down_ack_o,
    output logic                       accept_new_cmd_o,
    output logic                       core_idle_o,
    output logic [7:0]                 module_clk_active_o,
    output logic                       wdt_reset_req_o,
    output logic                       irq_done_o,
    output logic                       irq_exception_o,
    output logic                       irq_error_o,
    output logic [63:0]                matrix_compute_window_cycles_o,
    output logic [63:0]                matrix_active_step_cycles_o,
    output logic [63:0]                matrix_active_pe_slots_o,
    output logic [63:0]                matrix_available_pe_slots_o,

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

    output logic [AXI_M_ID_W-1:0]      m_axi_awid_o,
    output logic [AXI_M_ADDR_W-1:0]    m_axi_awaddr_o,
    output logic [7:0]                 m_axi_awlen_o,
    output logic [2:0]                 m_axi_awsize_o,
    output logic [1:0]                 m_axi_awburst_o,
    output logic                       m_axi_awlock_o,
    output logic [3:0]                 m_axi_awcache_o,
    output logic [2:0]                 m_axi_awprot_o,
    output logic [3:0]                 m_axi_awqos_o,
    output logic                       m_axi_awvalid_o,
    input  logic                       m_axi_awready_i,
    output logic [AXI_M_DATA_W-1:0]                m_axi_wdata_o,
    output logic [AXI_M_DATA_W/8-1:0]                 m_axi_wstrb_o,
    output logic                       m_axi_wlast_o,
    output logic                       m_axi_wvalid_o,
    input  logic                       m_axi_wready_i,
    input  logic [AXI_M_ID_W-1:0]      m_axi_bid_i,
    input  logic [1:0]                 m_axi_bresp_i,
    input  logic                       m_axi_bvalid_i,
    output logic                       m_axi_bready_o,

    output logic [AXI_M_ID_W-1:0]      m_axi_arid_o,
    output logic [AXI_M_ADDR_W-1:0]    m_axi_araddr_o,
    output logic [7:0]                 m_axi_arlen_o,
    output logic [2:0]                 m_axi_arsize_o,
    output logic [1:0]                 m_axi_arburst_o,
    output logic                       m_axi_arlock_o,
    output logic [3:0]                 m_axi_arcache_o,
    output logic [2:0]                 m_axi_arprot_o,
    output logic [3:0]                 m_axi_arqos_o,
    output logic                       m_axi_arvalid_o,
    input  logic                       m_axi_arready_i,
    input  logic [AXI_M_ID_W-1:0]      m_axi_rid_i,
    input  logic [AXI_M_DATA_W-1:0]                m_axi_rdata_i,
    input  logic [1:0]                 m_axi_rresp_i,
    input  logic                       m_axi_rlast_i,
    input  logic                       m_axi_rvalid_i,
    output logic                       m_axi_rready_o
);

    import npu_rtl_pkg::*;

    logic crg_core_reset_n, internal_soft_reset_pulse, internal_soft_reset_done_q, functional_reset_n;
    logic [7:0] module_clk_enable;
    logic [7:0] module_idle;

    logic cmd_valid, cmd_ready;
    logic [63:0] cmd_data;
    logic cmd_first, cmd_last, cmd_rsp_valid, cmd_rsp_ready;
    logic [63:0] cmd_rsp_data;
    logic frontend_cmd_valid, frontend_cmd_ready;
    logic [63:0] frontend_cmd_data;
    logic frontend_cmd_first, frontend_cmd_last, frontend_cmd_rsp_valid, frontend_cmd_rsp_ready;
    logic [63:0] frontend_cmd_rsp_data;
    logic cmd_ingress_idle, s_axi_idle, protocol_error, interface_error_clear;

    logic reg_req_valid, reg_req_ready, reg_req_write, reg_req_space;
    logic [15:0] reg_req_addr;
    logic [63:0] reg_req_wdata;
    logic [7:0] reg_req_wstrb;
    logic reg_rsp_valid, reg_rsp_ready;
    logic [63:0] reg_rsp_rdata;
    logic [1:0] reg_rsp_status;

    logic fe_l1_req_valid, fe_l1_req_ready, fe_l1_req_write;
    logic [20:0] fe_l1_req_addr;
    logic [63:0] fe_l1_req_wdata;
    logic [7:0] fe_l1_req_wstrb;
    logic fe_l1_rsp_valid, fe_l1_rsp_ready;
    logic [63:0] fe_l1_rsp_rdata;
    logic [2:0] fe_l1_rsp_status;

    logic cfe_ts_cmd_valid, cfe_ts_cmd_ready;
    logic [127:0] cfe_ts_cmd;
    logic loaded_cmd_valid, loaded_cmd_ready;
    logic [127:0] loaded_cmd;
    logic loaded_desc_present, loaded_desc_valid;
    logic [2047:0] loaded_desc_flat;
    logic descriptor_loader_idle, lookup_valid, lookup_ready;
    logic [9:0] lookup_id;
    logic lookup_rsp_valid, lookup_busy, cfe_idle, cfe_error;
    logic cmd_accepted, cfe_quiesce, ts_quiesce;

    logic dma_task_valid, dma_task_ready;
    logic [7:0] dma_task_opcode;
    logic [11:0] dma_task_command_id;
    logic [2047:0] dma_task_desc;
    logic dma_done_valid, dma_done_ready;
    logic [7:0] dma_done_status;
    logic [47:0] dma_done_fault_addr;
    logic [63:0] dma_done_progress;
    logic [11:0] dma_active_id_q;

    logic matrix_task_valid, matrix_task_ready;
    logic [7:0] matrix_task_opcode;
    logic [11:0] matrix_task_command_id;
    logic [2047:0] matrix_task_desc;
    logic matrix_done_valid, matrix_done_ready;
    logic [11:0] matrix_done_command_id;
    logic [7:0] matrix_done_status;
    logic [47:0] matrix_done_fault_addr;
    logic [63:0] matrix_done_progress;

    logic vector_task_valid, vector_task_ready;
    logic [7:0] vector_task_opcode;
    logic [11:0] vector_task_command_id;
    logic [2047:0] vector_task_desc;
    logic vector_done_valid, vector_done_ready;
    logic [7:0] vector_done_status;
    logic [47:0] vector_done_fault_addr;
    logic [63:0] vector_done_progress;
    logic [11:0] vector_active_id_q;

    logic complex_task_valid, complex_task_ready;
    logic [7:0] complex_task_opcode;
    logic [11:0] complex_task_command_id;
    logic [2047:0] complex_task_desc;
    logic complex_done_valid, complex_done_ready;
    logic [7:0] complex_done_status;
    logic [47:0] complex_done_fault_addr;
    logic [63:0] complex_done_progress;
    logic [11:0] complex_active_id_q;

    logic [3:0] eng_abort;
    logic [3:0] engine_quiescent;

    logic l1_idle, l1_any_req_fire, mv_protocol_error;

    logic dma_mem_req_valid, dma_mem_req_ready, dma_mem_req_write;
    logic [47:0] dma_mem_req_addr;
    logic [63:0] dma_mem_req_wdata;
    logic [7:0] dma_mem_req_wstrb;
    logic [7:0] dma_mem_req_burst_len;
    logic dma_mem_rsp_valid, dma_mem_rsp_ready;
    logic [63:0] dma_mem_rsp_rdata;
    logic [2:0] dma_mem_rsp_status;

    logic program_start_pulse, program_clear_pulse;
    logic [47:0] program_addr;
    logic [31:0] program_command_count;
    logic [31:0] program_position;
    logic [31:0] program_valid_tokens;
    logic program_busy, program_done, program_error;
    logic [7:0] program_error_status;
    logic [31:0] program_submitted_count;
    logic [31:0] program_completed_count;
    logic program_cmd_valid, program_cmd_ready;
    logic [63:0] program_cmd_data;
    logic program_cmd_first, program_cmd_last, program_cmd_rsp_valid, program_cmd_rsp_ready;
    logic [63:0] program_cmd_rsp_data;
    logic program_completion_ready, program_task_ack_valid;
    logic [11:0] program_task_ack_command_id;
    logic program_mem_req_valid, program_mem_req_ready, program_mem_req_write;
    logic [47:0] program_mem_req_addr;
    logic [AXI_M_DATA_W-1:0] program_mem_req_wdata;
    logic [AXI_M_DATA_W/8-1:0] program_mem_req_wstrb;
    logic [7:0] program_mem_req_burst_len;
    logic program_mem_rsp_valid, program_mem_rsp_ready;
    logic [AXI_M_DATA_W-1:0] program_mem_rsp_rdata;
    logic [2:0] program_mem_rsp_status;

    logic descriptor_mem_req_valid, descriptor_mem_req_ready, descriptor_mem_req_write;
    logic [47:0] descriptor_mem_req_addr;
    logic [63:0] descriptor_mem_req_wdata;
    logic [7:0] descriptor_mem_req_wstrb;
    logic [7:0] descriptor_mem_req_burst_len;
    logic descriptor_mem_rsp_valid, descriptor_mem_rsp_ready;
    logic [63:0] descriptor_mem_rsp_rdata;
    logic [2:0] descriptor_mem_rsp_status;

    logic mif_idle;
    localparam int NATIVE_ID_W=AXI_M_ID_W-1;
    npu_memory_bus_pkg::npu_mif_source_t [2:0] memory_sources;
    npu_memory_bus_pkg::npu_mif_return_t [2:0] memory_returns;
    npu_memory_bus_pkg::npu_axi_request_t bulk_axi;
    npu_memory_bus_pkg::npu_axi_response_t bulk_axi_response;
    logic mif_fabric_activity, mif_error_valid;
    logic [47:0] mif_error_addr;
    logic [2:0] mif_error_status;

    logic scheduler_idle, scheduler_quiescent;
    logic [15:0] task_occupancy;
    logic completion_valid, completion_ready;
    logic [11:0] completion_command_id;
    logic [3:0] completion_engine;
    logic [7:0] completion_opcode;
    logic [7:0] completion_status;
    logic [47:0] completion_fault_addr;
    logic completion_irq_success, completion_irq_error, lsc_completion_ready;

    logic ctl_req_valid, ctl_req_ready;
    logic [1:0] ctl_req_op;
    logic [63:0] ctl_req_arg0;
    logic [63:0] ctl_req_arg1;
    logic ctl_cancel, ctl_rsp_valid, ctl_rsp_ready;
    logic [63:0] ctl_rsp_data;
    logic task_query_valid;
    logic [11:0] task_query_command_id;
    logic task_query_found;
    logic [3:0] task_query_state;
    logic [7:0] task_query_status;
    logic [47:0] task_query_fault_addr;
    logic [63:0] task_query_progress;
    logic [31:0] task_query_user_tag;
    logic [11:0] task_query_signal_event;
    logic [31:0] task_query_error_info;
    logic [15:0] task_query_done_flags;
    logic task_ack_valid;
    logic [11:0] task_ack_command_id;
    logic task_ack_ready;

    logic [47:0] input_base;
    logic [47:0] weight_base;
    logic [47:0] work_base;
    logic [47:0] output_base;
    logic [47:0] kv_base;
    logic [47:0] m_axi_addr_base;
    logic [47:0] m_axi_addr_limit;
    logic [20:0] param_l1_base;
    logic l1_host_access_enable, wdt_enable;
    logic [31:0] wdt_timeout_cycles;
    logic wdt_kick, wdt_timeout, core_progress, interface_error_valid;
    logic [7:0] interface_error_status;
    logic [47:0] interface_error_addr;
    logic scheduler_matrix_done_protocol_error;

    assign functional_reset_n = crg_core_reset_n &&
                                !internal_soft_reset_pulse;

    assign module_idle = {
        (mif_idle && !program_busy && descriptor_loader_idle),
        l1_idle,
        engine_quiescent,
        scheduler_idle,
        cfe_idle
    };

    assign core_progress =
        cmd_accepted ||
        (completion_valid && completion_ready) ||
        mif_fabric_activity ||
        panel_request_fire ||
        l1_any_req_fire;

    always_comb begin
        interface_error_valid = 1'b0;
        interface_error_status = NPU_STATUS_SUCCESS;
        interface_error_addr = 48'd0;
        if (protocol_error) begin
            interface_error_valid = 1'b1;
            interface_error_status = NPU_STATUS_BAD_DESC;
        end else if (scheduler_matrix_done_protocol_error) begin
            interface_error_valid = 1'b1;
            interface_error_status = NPU_STATUS_BAD_DESC;
        end else if (mv_protocol_error) begin
            interface_error_valid = 1'b1;
            interface_error_status = NPU_STATUS_BUS_SLVERR;
        end else if (mif_error_valid) begin
            interface_error_valid = 1'b1;
            interface_error_status = npu_mem_to_task_status(
                mif_error_status
            );
            interface_error_addr = mif_error_addr;
        end else if (cfe_error) begin
            interface_error_valid = 1'b1;
            interface_error_status = NPU_STATUS_BAD_DESC;
        end
    end

    always_ff @(posedge core_clk_i) begin
        if (!crg_core_reset_n) begin
            internal_soft_reset_done_q <= 1'b0;
            dma_active_id_q <= 12'd0;
            vector_active_id_q <= 12'd0;
            complex_active_id_q <= 12'd0;
        end else begin
            internal_soft_reset_done_q <= internal_soft_reset_pulse;
            if (dma_task_valid && dma_task_ready)
                dma_active_id_q <= dma_task_command_id;
            if (vector_task_valid && vector_task_ready)
                vector_active_id_q <= vector_task_command_id;
            if (complex_task_valid && complex_task_ready)
                complex_active_id_q <= complex_task_command_id;
        end
    end

    npu_crg u_crg (
        .core_clk_i(core_clk_i),
        .noc_clk_i(noc_clk_i),
        .reset_n(reset_n),
        .dvfs_prepare_req_i(dvfs_prepare_req_i),
        .dvfs_prepare_ack_o(dvfs_prepare_ack_o),
        .core_idle_i(core_idle_o),
        .axi_idle_i(s_axi_idle && mif_idle),
        .module_clk_en_i(module_clk_enable),
        .module_idle_i(module_idle),
        .module_clk_active_o(module_clk_active_o),
        .core_clk_gated_o(),
        .noc_clk_gated_o(),
        .core_reset_n_o(crg_core_reset_n),
        .noc_reset_n_o()
    );

    npu_axi_slave_frontend #(
        .L1_BYTES(L1_BYTES),
        .AXI_ID_W(AXI_S_ID_W),
        .AXI_ADDR_W(AXI_S_ADDR_W),
        .INGRESS_DEPTH(16),
        .RSP_DEPTH(8)
    ) u_axi_slave_frontend (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .s_axi_awid_i(s_axi_awid_i),
        .s_axi_awaddr_i(s_axi_awaddr_i),
        .s_axi_awlen_i(s_axi_awlen_i),
        .s_axi_awsize_i(s_axi_awsize_i),
        .s_axi_awburst_i(s_axi_awburst_i),
        .s_axi_awlock_i(s_axi_awlock_i),
        .s_axi_awcache_i(s_axi_awcache_i),
        .s_axi_awprot_i(s_axi_awprot_i),
        .s_axi_awqos_i(s_axi_awqos_i),
        .s_axi_awvalid_i(s_axi_awvalid_i),
        .s_axi_awready_o(s_axi_awready_o),
        .s_axi_wdata_i(s_axi_wdata_i),
        .s_axi_wstrb_i(s_axi_wstrb_i),
        .s_axi_wlast_i(s_axi_wlast_i),
        .s_axi_wvalid_i(s_axi_wvalid_i),
        .s_axi_wready_o(s_axi_wready_o),
        .s_axi_bid_o(s_axi_bid_o),
        .s_axi_bresp_o(s_axi_bresp_o),
        .s_axi_bvalid_o(s_axi_bvalid_o),
        .s_axi_bready_i(s_axi_bready_i),
        .s_axi_arid_i(s_axi_arid_i),
        .s_axi_araddr_i(s_axi_araddr_i),
        .s_axi_arlen_i(s_axi_arlen_i),
        .s_axi_arsize_i(s_axi_arsize_i),
        .s_axi_arburst_i(s_axi_arburst_i),
        .s_axi_arlock_i(s_axi_arlock_i),
        .s_axi_arcache_i(s_axi_arcache_i),
        .s_axi_arprot_i(s_axi_arprot_i),
        .s_axi_arqos_i(s_axi_arqos_i),
        .s_axi_arvalid_i(s_axi_arvalid_i),
        .s_axi_arready_o(s_axi_arready_o),
        .s_axi_rid_o(s_axi_rid_o),
        .s_axi_rdata_o(s_axi_rdata_o),
        .s_axi_rresp_o(s_axi_rresp_o),
        .s_axi_rlast_o(s_axi_rlast_o),
        .s_axi_rvalid_o(s_axi_rvalid_o),
        .s_axi_rready_i(s_axi_rready_i),
        .cmd_valid_o(cmd_valid),
        .cmd_ready_i(cmd_ready),
        .cmd_data_o(cmd_data),
        .cmd_first_o(cmd_first),
        .cmd_last_o(cmd_last),
        .cmd_rsp_valid_i(cmd_rsp_valid),
        .cmd_rsp_ready_o(cmd_rsp_ready),
        .cmd_rsp_data_i(cmd_rsp_data),
        .reg_req_valid_o(reg_req_valid),
        .reg_req_ready_i(reg_req_ready),
        .reg_req_write_o(reg_req_write),
        .reg_req_space_o(reg_req_space),
        .reg_req_addr_o(reg_req_addr),
        .reg_req_wdata_o(reg_req_wdata),
        .reg_req_wstrb_o(reg_req_wstrb),
        .reg_rsp_valid_i(reg_rsp_valid),
        .reg_rsp_ready_o(reg_rsp_ready),
        .reg_rsp_rdata_i(reg_rsp_rdata),
        .reg_rsp_status_i({1'b0, reg_rsp_status}),
        .l1_req_valid_o(fe_l1_req_valid),
        .l1_req_ready_i(fe_l1_req_ready),
        .l1_req_write_o(fe_l1_req_write),
        .l1_req_addr_o(fe_l1_req_addr),
        .l1_req_wdata_o(fe_l1_req_wdata),
        .l1_req_wstrb_o(fe_l1_req_wstrb),
        .l1_rsp_valid_i(fe_l1_rsp_valid),
        .l1_rsp_ready_o(fe_l1_rsp_ready),
        .l1_rsp_rdata_i(fe_l1_rsp_rdata),
        .l1_rsp_status_i(fe_l1_rsp_status),
        .l1_host_access_enable_i(l1_host_access_enable),
        .core_idle_i(core_idle_o),
        .debug_frozen_i(1'b0),
        .cmd_accept_enable_i(accept_new_cmd_o),
        .ctl_req_valid_o(ctl_req_valid),
        .ctl_req_ready_i(ctl_req_ready),
        .ctl_req_op_o(ctl_req_op),
        .ctl_req_arg0_o(ctl_req_arg0),
        .ctl_req_arg1_o(ctl_req_arg1),
        .ctl_cancel_o(ctl_cancel),
        .ctl_rsp_valid_i(ctl_rsp_valid),
        .ctl_rsp_ready_o(ctl_rsp_ready),
        .ctl_rsp_data_i(ctl_rsp_data),
        .protocol_error_clear_i(interface_error_clear),
        .protocol_error_o(protocol_error),
        .cmd_ingress_idle_o(cmd_ingress_idle),
        .s_axi_idle_o(s_axi_idle)
    );

    npu_cmd_frontend #(
        .FIFO_DEPTH(8),
        .WAIT_HIGH_TIMEOUT(32)
    ) u_cmd_frontend (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .quiesce_i(cfe_quiesce),
        .axi_cmd_valid_i(frontend_cmd_valid),
        .axi_cmd_ready_o(frontend_cmd_ready),
        .axi_cmd_data_i(frontend_cmd_data),
        .axi_cmd_first_i(frontend_cmd_first),
        .axi_cmd_last_i(frontend_cmd_last),
        .axi_cmd_rsp_valid_o(frontend_cmd_rsp_valid),
        .axi_cmd_rsp_ready_i(frontend_cmd_rsp_ready),
        .axi_cmd_rsp_data_o(frontend_cmd_rsp_data),
        .ts_cmd_valid_o(cfe_ts_cmd_valid),
        .ts_cmd_ready_i(cfe_ts_cmd_ready),
        .ts_cmd_o(cfe_ts_cmd),
        .cmd_id_lookup_valid_o(lookup_valid),
        .cmd_id_lookup_ready_i(lookup_ready),
        .cmd_id_lookup_id_o(lookup_id),
        .cmd_id_lookup_rsp_valid_i(lookup_rsp_valid),
        .cmd_id_busy_i(lookup_busy),
        .cfe_idle_o(cfe_idle),
        .cfe_error_o(cfe_error),
        .cmd_accepted_o(cmd_accepted)
    );

    npu_external_desc_loader #(
        .DESC_CACHE_ENTRIES(DESC_CACHE_ENTRIES),
        .DESC_CONTEXT_W(DESC_CONTEXT_W)
    ) u_external_desc_loader (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .abort_i(|eng_abort),
        .cmd_valid_i(cfe_ts_cmd_valid),
        .cmd_ready_o(cfe_ts_cmd_ready),
        .cmd_i(cfe_ts_cmd),
        .cmd_valid_o(loaded_cmd_valid),
        .cmd_ready_i(loaded_cmd_ready),
        .cmd_o(loaded_cmd),
        .desc_present_o(loaded_desc_present),
        .desc_valid_o(loaded_desc_valid),
        .desc_flat_o(loaded_desc_flat),
        .mif_req_valid_o(descriptor_mem_req_valid),
        .mif_req_ready_i(descriptor_mem_req_ready),
        .mif_req_write_o(descriptor_mem_req_write),
        .mif_req_addr_o(descriptor_mem_req_addr),
        .mif_req_wdata_o(descriptor_mem_req_wdata),
        .mif_req_wstrb_o(descriptor_mem_req_wstrb),
        .mif_req_burst_len_o(descriptor_mem_req_burst_len),
        .mif_rsp_valid_i(descriptor_mem_rsp_valid),
        .mif_rsp_ready_o(descriptor_mem_rsp_ready),
        .mif_rsp_rdata_i(descriptor_mem_rsp_rdata),
        .mif_rsp_status_i(descriptor_mem_rsp_status),
        .idle_o(descriptor_loader_idle)
    );

    npu_task_scheduler #(
        .TASK_SLOTS(TASK_SLOTS),
        .EVENT_COUNT(EVENT_COUNT)
    ) u_task_scheduler (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .enable_i(accept_new_cmd_o || !cfe_idle),
        .quiesce_i(ts_quiesce),
        .abort_i(|eng_abort),
        .event_clear_i(program_clear_pulse),
        .cfe_cmd_valid_i(loaded_cmd_valid),
        .cfe_cmd_ready_o(loaded_cmd_ready),
        .cfe_cmd_i(loaded_cmd),
        .cfe_desc_present_i(loaded_desc_present),
        .cfe_desc_valid_i(loaded_desc_valid),
        .cfe_desc_flat_i(loaded_desc_flat),
        .input_base_i(input_base),
        .weight_base_i(weight_base),
        .work_base_i(work_base),
        .output_base_i(output_base),
        .kv_base_i(kv_base),
        .param_l1_base_i(param_l1_base),
        .cmd_id_lookup_valid_i(lookup_valid),
        .cmd_id_lookup_ready_o(lookup_ready),
        .cmd_id_lookup_id_i(lookup_id),
        .cmd_id_lookup_rsp_valid_o(lookup_rsp_valid),
        .cmd_id_busy_o(lookup_busy),
        .dma_task_valid_o(dma_task_valid),
        .dma_task_ready_i(dma_task_ready),
        .dma_task_opcode_o(dma_task_opcode),
        .dma_task_command_id_o(dma_task_command_id),
        .dma_task_desc_flat_o(dma_task_desc),
        .dma_done_valid_i(dma_done_valid),
        .dma_done_ready_o(dma_done_ready),
        .dma_done_command_id_i(dma_active_id_q),
        .dma_done_status_i(dma_done_status),
        .dma_done_fault_addr_i(dma_done_fault_addr),
        .dma_done_progress_i(dma_done_progress),
        .matrix_task_valid_o(matrix_task_valid),
        .matrix_task_ready_i(matrix_task_ready),
        .matrix_task_opcode_o(matrix_task_opcode),
        .matrix_task_command_id_o(matrix_task_command_id),
        .matrix_task_desc_flat_o(matrix_task_desc),
        .matrix_done_valid_i(matrix_done_valid),
        .matrix_done_ready_o(matrix_done_ready),
        .matrix_done_command_id_i(matrix_done_command_id),
        .matrix_done_status_i(matrix_done_status),
        .matrix_done_fault_addr_i(matrix_done_fault_addr),
        .matrix_done_progress_i(matrix_done_progress),
        .vector_task_valid_o(vector_task_valid),
        .vector_task_ready_i(vector_task_ready),
        .vector_task_opcode_o(vector_task_opcode),
        .vector_task_command_id_o(vector_task_command_id),
        .vector_task_desc_flat_o(vector_task_desc),
        .vector_done_valid_i(vector_done_valid),
        .vector_done_ready_o(vector_done_ready),
        .vector_done_command_id_i(vector_active_id_q),
        .vector_done_status_i(vector_done_status),
        .vector_done_fault_addr_i(vector_done_fault_addr),
        .vector_done_progress_i(vector_done_progress),
        .complex_task_valid_o(complex_task_valid),
        .complex_task_ready_i(complex_task_ready),
        .complex_task_opcode_o(complex_task_opcode),
        .complex_task_command_id_o(complex_task_command_id),
        .complex_task_desc_flat_o(complex_task_desc),
        .complex_done_valid_i(complex_done_valid),
        .complex_done_ready_o(complex_done_ready),
        .complex_done_command_id_i(complex_active_id_q),
        .complex_done_status_i(complex_done_status),
        .complex_done_fault_addr_i(complex_done_fault_addr),
        .complex_done_progress_i(complex_done_progress),
        .completion_valid_o(completion_valid),
        .completion_ready_i(completion_ready),
        .completion_command_id_o(completion_command_id),
        .completion_engine_o(completion_engine),
        .completion_opcode_o(completion_opcode),
        .completion_status_o(completion_status),
        .completion_fault_addr_o(completion_fault_addr),
        .completion_progress_o(),
        .completion_irq_success_o(completion_irq_success),
        .completion_irq_error_o(completion_irq_error),
        .axi_ctl_valid_i(ctl_req_valid),
        .axi_ctl_ready_o(ctl_req_ready),
        .axi_ctl_op_i(ctl_req_op),
        .axi_ctl_arg0_i(ctl_req_arg0),
        .axi_ctl_arg1_i(ctl_req_arg1),
        .axi_ctl_cancel_i(ctl_cancel),
        .axi_ctl_rsp_valid_o(ctl_rsp_valid),
        .axi_ctl_rsp_ready_i(ctl_rsp_ready),
        .axi_ctl_rsp_data_o(ctl_rsp_data),
        .event_query_valid_i(1'b0),
        .event_query_ref_i(12'd0),
        .event_query_found_o(),
        .event_query_state_o(),
        .event_query_producer_command_id_o(),
        .task_query_valid_i(1'b0),
        .task_query_command_id_i(12'd0),
        .task_query_found_o(),
        .task_query_state_o(),
        .task_query_status_o(),
        .task_query_fault_addr_o(),
        .task_query_progress_o(),
        .task_query_user_tag_o(),
        .task_query_signal_event_o(),
        .task_query_error_info_o(),
        .task_query_done_flags_o(),
        .task_ack_valid_i(task_ack_valid),
        .task_ack_command_id_i(task_ack_command_id),
        .task_ack_ready_o(task_ack_ready),
        .matrix_done_protocol_error_o(
            scheduler_matrix_done_protocol_error
        ),
        .scheduler_idle_o(scheduler_idle),
        .scheduler_quiescent_o(scheduler_quiescent),
        .engine_quiescent_o(engine_quiescent),
        .task_occupancy_o(task_occupancy)
    );

    assign task_ack_valid = program_task_ack_valid;
    assign task_ack_command_id = program_task_ack_command_id;

    assign frontend_cmd_valid = program_busy ? program_cmd_valid : cmd_valid;
    assign frontend_cmd_data = program_busy ? program_cmd_data : cmd_data;
    assign frontend_cmd_first = program_busy ? program_cmd_first : cmd_first;
    assign frontend_cmd_last = program_busy ? program_cmd_last : cmd_last;
    assign cmd_ready = !program_busy && frontend_cmd_ready;
    assign program_cmd_ready = program_busy && frontend_cmd_ready;
    assign cmd_rsp_valid = !program_busy && frontend_cmd_rsp_valid;
    assign cmd_rsp_data = frontend_cmd_rsp_data;
    assign program_cmd_rsp_valid = program_busy && frontend_cmd_rsp_valid;
    assign program_cmd_rsp_data = frontend_cmd_rsp_data;
    assign frontend_cmd_rsp_ready = program_busy
                                  ? program_cmd_rsp_ready : cmd_rsp_ready;

    npu_program_sequencer #(
        .MIF_DATA_W(AXI_M_DATA_W),        .MAX_OUTSTANDING(TASK_SLOTS),
        .CMD_FIFO_DEPTH(8)
    ) u_program_sequencer (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .abort_i(|eng_abort),
        .start_i(program_start_pulse),
        .clear_i(program_clear_pulse),
        .program_addr_i(program_addr),
        .command_count_i(program_command_count),
        .runtime_position_i(program_position),
        .runtime_valid_tokens_i(program_valid_tokens),
        .busy_o(program_busy),
        .done_o(program_done),
        .error_o(program_error),
        .error_status_o(program_error_status),
        .submitted_count_o(program_submitted_count),
        .completed_count_o(program_completed_count),
        .mif_req_valid_o(program_mem_req_valid),
        .mif_req_ready_i(program_mem_req_ready),
        .mif_req_write_o(program_mem_req_write),
        .mif_req_addr_o(program_mem_req_addr),
        .mif_req_wdata_o(program_mem_req_wdata),
        .mif_req_wstrb_o(program_mem_req_wstrb),
        .mif_req_burst_len_o(program_mem_req_burst_len),
        .mif_rsp_valid_i(program_mem_rsp_valid),
        .mif_rsp_ready_o(program_mem_rsp_ready),
        .mif_rsp_rdata_i(program_mem_rsp_rdata),
        .mif_rsp_status_i(program_mem_rsp_status),
        .cmd_valid_o(program_cmd_valid),
        .cmd_ready_i(program_cmd_ready),
        .cmd_data_o(program_cmd_data),
        .cmd_first_o(program_cmd_first),
        .cmd_last_o(program_cmd_last),
        .cmd_rsp_valid_i(program_cmd_rsp_valid),
        .cmd_rsp_ready_o(program_cmd_rsp_ready),
        .cmd_rsp_data_i(program_cmd_rsp_data),
        .completion_valid_i(completion_valid),
        .completion_ready_o(program_completion_ready),
        .completion_command_id_i(completion_command_id),
        .completion_status_i(completion_status),
        .task_ack_valid_o(program_task_ack_valid),
        .task_ack_command_id_o(program_task_ack_command_id),
        .task_ack_ready_i(task_ack_ready)
    );

    npu_rtl_pkg::npu_numeric_event_t numeric_event, complex_numeric_event;
    npu_lsc #(
        .L1_BANKS(L1_BANKS),
        .L1_BYTES(L1_BYTES)
    ) u_lsc (
        .numeric_event_i(numeric_event),
        .numeric_secondary_event_i(complex_numeric_event),
        .clk_i(core_clk_i),
        .reset_n(crg_core_reset_n),
        .reg_req_valid_i(reg_req_valid),
        .reg_req_ready_o(reg_req_ready),
        .reg_req_write_i(reg_req_write),
        .reg_req_space_i(reg_req_space),
        .reg_req_addr_i(reg_req_addr),
        .reg_req_wdata_i(reg_req_wdata),
        .reg_req_wstrb_i(reg_req_wstrb),
        .reg_rsp_valid_o(reg_rsp_valid),
        .reg_rsp_ready_i(reg_rsp_ready),
        .reg_rsp_rdata_o(reg_rsp_rdata),
        .reg_rsp_status_o(reg_rsp_status),
        .cmd_ingress_idle_i(cmd_ingress_idle),
        .cfe_idle_i(cfe_idle),
        .ts_idle_i(scheduler_idle),
        .ts_quiescent_i(scheduler_quiescent),
        .eng_quiescent_i(engine_quiescent),
        .l1_idle_i(l1_idle),
        .l1_write_idle_i(l1_idle),
        .mif_idle_i(mif_idle),
        .s_axi_idle_i(s_axi_idle),
        .program_idle_i(!program_busy),
        .program_busy_i(program_busy),
        .program_done_i(program_done),
        .program_error_i(program_error),
        .program_error_status_i(program_error_status),
        .program_submitted_count_i(program_submitted_count),
        .program_completed_count_i(program_completed_count),
        .soft_reset_req_i(soft_reset_req_i),
        .internal_soft_reset_done_i(internal_soft_reset_done_q),
        .power_down_req_i(power_down_req_i),
        .soft_reset_done_o(soft_reset_done_o),
        .power_down_ack_o(power_down_ack_o),
        .accept_new_cmd_o(accept_new_cmd_o),
        .cfe_quiesce_o(cfe_quiesce),
        .ts_quiesce_o(ts_quiesce),
        .eng_abort_o(eng_abort),
        .single_step_pulse_o(),
        .internal_soft_reset_pulse_o(internal_soft_reset_pulse),
        .core_idle_o(core_idle_o),
        .program_start_pulse_o(program_start_pulse),
        .program_clear_pulse_o(program_clear_pulse),
        .program_addr_o(program_addr),
        .program_command_count_o(program_command_count),
        .program_position_o(program_position),
        .program_valid_tokens_o(program_valid_tokens),
        .task_terminal_valid_i(completion_valid),
        .task_terminal_ready_o(lsc_completion_ready),
        .task_command_id_i(completion_command_id),
        .task_engine_i(completion_engine),
        .task_opcode_i(completion_opcode),
        .task_status_i(completion_status),
        .task_fault_addr_i(completion_fault_addr),
        .task_irq_on_success_i(completion_irq_success),
        .task_irq_on_error_i(completion_irq_error),
        .interface_error_valid_i(interface_error_valid),
        .interface_error_status_i(interface_error_status),
        .interface_error_addr_i(interface_error_addr),
        .interface_error_clear_o(interface_error_clear),
        .wdt_timeout_i(wdt_timeout),
        .wdt_enable_o(wdt_enable),
        .wdt_timeout_cycles_o(wdt_timeout_cycles),
        .wdt_kick_o(wdt_kick),
        .irq_done_o(irq_done_o),
        .irq_exception_o(irq_exception_o),
        .irq_error_o(irq_error_o),
        .input_base_o(input_base),
        .weight_base_o(weight_base),
        .work_base_o(work_base),
        .output_base_o(output_base),
        .kv_base_o(kv_base),
        .m_axi_addr_base_o(m_axi_addr_base), .m_axi_addr_limit_o(m_axi_addr_limit),
        .param_l1_base_o(param_l1_base),
        .param_l1_limit_o(),
        .param_lock_o(),
        .l1_host_access_enable_o(l1_host_access_enable),
        .module_clk_enable_o(module_clk_enable)
    );

    assign completion_ready = lsc_completion_ready
                            && program_completion_ready;

    npu_wdt u_wdt (
        .clk_i(core_clk_i),
        .reset_n(crg_core_reset_n),
        .wdt_enable_i(wdt_enable),
        .wdt_timeout_cycles_i(wdt_timeout_cycles),
        .wdt_kick_i(wdt_kick),
        .wdt_core_progress_i(core_progress),
        .wdt_timeout_o(wdt_timeout),
        .wdt_reset_req_o(wdt_reset_req_o)
    );

    // DMA、Matrix/Vector、Complex 与多客户端 L1 互连组成一个计算集群。
    npu_engine_pkg::npu_engine_task_req_t [3:0] engine_task_req;
    npu_engine_pkg::npu_engine_task_done_t [3:0] engine_task_done;
    logic [3:0] engine_task_ready, engine_done_ready;
    logic panel_request_fire;

    assign engine_task_req[0] = {dma_task_valid, dma_task_opcode,
                                 dma_task_command_id, dma_task_desc};
    assign engine_task_req[1] = {matrix_task_valid, matrix_task_opcode,
                                 matrix_task_command_id, matrix_task_desc};
    assign engine_task_req[2] = {vector_task_valid, vector_task_opcode,
                                 vector_task_command_id, vector_task_desc};
    assign engine_task_req[3] = {complex_task_valid, complex_task_opcode,
                                 complex_task_command_id, complex_task_desc};
    assign {complex_task_ready, vector_task_ready, matrix_task_ready, dma_task_ready} =
           engine_task_ready;
    assign engine_done_ready = {complex_done_ready, vector_done_ready,
                                matrix_done_ready, dma_done_ready};

    assign dma_done_valid = engine_task_done[0].valid;
    assign dma_done_status = engine_task_done[0].status;
    assign dma_done_fault_addr = engine_task_done[0].fault_addr;
    assign dma_done_progress = engine_task_done[0].progress;
    assign matrix_done_valid = engine_task_done[1].valid;
    assign matrix_done_command_id = engine_task_done[1].command_id;
    assign matrix_done_status = engine_task_done[1].status;
    assign matrix_done_fault_addr = engine_task_done[1].fault_addr;
    assign matrix_done_progress = engine_task_done[1].progress;
    assign vector_done_valid = engine_task_done[2].valid;
    assign vector_done_status = engine_task_done[2].status;
    assign vector_done_fault_addr = engine_task_done[2].fault_addr;
    assign vector_done_progress = engine_task_done[2].progress;
    assign complex_done_valid = engine_task_done[3].valid;
    assign complex_done_status = engine_task_done[3].status;
    assign complex_done_fault_addr = engine_task_done[3].fault_addr;
    assign complex_done_progress = engine_task_done[3].progress;

    npu_single_core_engines #(
    .MATRIX_PHYSICAL_PE_COUNT(MATRIX_PHYSICAL_PE_COUNT),
        .DATA_W(AXI_M_DATA_W),.AXI_ADDR_W(AXI_M_ADDR_W),.AXI_ID_W(NATIVE_ID_W),
        .L1_BYTES(L1_BYTES), .L1_BANKS(L1_BANKS),.MATRIX_L1_DATA_W(MATRIX_L1_DATA_W),
        .BASE_MUL_ROWS(BASE_MUL_ROWS), .BASE_MUL_COLS(BASE_MUL_COLS),
        .MATRIX_SCALAR_ENABLE(MATRIX_SCALAR_ENABLE),
        .MATRIX_W4A8_ONLY(MATRIX_W4A8_ONLY),
        .MATRIX_MQR1_REQUANT_ENABLE(MATRIX_MQR1_REQUANT_ENABLE),
        .VECTOR_ENABLE(VECTOR_ENABLE),
        .COMPLEX_ONLINE_LANES(COMPLEX_ONLINE_LANES),
        .COMPLEX_GENERIC_SUM_STREAMS(COMPLEX_GENERIC_SUM_STREAMS),
        .COMPLEX_GENERIC_SOFTMAX_STAT(COMPLEX_GENERIC_SOFTMAX_STAT),
        .COMPLEX_FP16_MIXED_PIPELINE(COMPLEX_FP16_MIXED_PIPELINE),
        .COMPLEX_MIXED_FMA_STREAM(COMPLEX_MIXED_FMA_STREAM),
        .COMPLEX_LEGACY_SLOW_CONTROLLER(COMPLEX_LEGACY_SLOW_CONTROLLER),
        .COMPLEX_QWEN_NORM_ONLY_CONTROLLER(COMPLEX_QWEN_NORM_ONLY_CONTROLLER),
        .COMPLEX_RMS_A8_CACHE_DEPTH(COMPLEX_RMS_A8_CACHE_DEPTH)
    ) u_engine_cluster (
        .addr_base_i(m_axi_addr_base),.addr_limit_i(m_axi_addr_limit | 48'd7),
        .m_axi_awid_o(bulk_axi.awid[0+:(NATIVE_ID_W)]), .m_axi_awaddr_o(bulk_axi.awaddr[0+:(AXI_M_ADDR_W)]),
        .m_axi_awlen_o(bulk_axi.awlen[0+:(8)]), .m_axi_awsize_o(bulk_axi.awsize[0+:(3)]),
        .m_axi_awburst_o(bulk_axi.awburst[0+:(2)]), .m_axi_awlock_o(bulk_axi.awlock[0+:(1)]),
        .m_axi_awcache_o(bulk_axi.awcache[0+:(4)]), .m_axi_awprot_o(bulk_axi.awprot[0+:(3)]),
        .m_axi_awqos_o(bulk_axi.awqos[0+:(4)]), .m_axi_awvalid_o(bulk_axi.awvalid[0+:(1)]),
        .m_axi_awready_i(bulk_axi_response.awready[0+:(1)]), .m_axi_wdata_o(bulk_axi.wdata[0+:(AXI_M_DATA_W)]),
        .m_axi_wstrb_o(bulk_axi.wstrb[0+:(AXI_M_DATA_W/8)]), .m_axi_wlast_o(bulk_axi.wlast[0+:(1)]),
        .m_axi_wvalid_o(bulk_axi.wvalid[0+:(1)]), .m_axi_wready_i(bulk_axi_response.wready[0+:(1)]),
        .m_axi_bid_i(bulk_axi_response.bid[0+:(NATIVE_ID_W)]), .m_axi_bresp_i(bulk_axi_response.bresp[0+:(2)]),
        .m_axi_bvalid_i(bulk_axi_response.bvalid[0+:(1)]), .m_axi_bready_o(bulk_axi.bready[0+:(1)]),
        .m_axi_arid_o(bulk_axi.arid[0+:(NATIVE_ID_W)]), .m_axi_araddr_o(bulk_axi.araddr[0+:(AXI_M_ADDR_W)]),
        .m_axi_arlen_o(bulk_axi.arlen[0+:(8)]), .m_axi_arsize_o(bulk_axi.arsize[0+:(3)]),
        .m_axi_arburst_o(bulk_axi.arburst[0+:(2)]), .m_axi_arlock_o(bulk_axi.arlock[0+:(1)]),
        .m_axi_arcache_o(bulk_axi.arcache[0+:(4)]), .m_axi_arprot_o(bulk_axi.arprot[0+:(3)]),
        .m_axi_arqos_o(bulk_axi.arqos[0+:(4)]), .m_axi_arvalid_o(bulk_axi.arvalid[0+:(1)]),
        .m_axi_arready_i(bulk_axi_response.arready[0+:(1)]), .m_axi_rid_i(bulk_axi_response.rid[0+:(NATIVE_ID_W)]),
        .m_axi_rdata_i(bulk_axi_response.rdata[0+:(AXI_M_DATA_W)]), .m_axi_rresp_i(bulk_axi_response.rresp[0+:(2)]),
        .m_axi_rlast_i(bulk_axi_response.rlast[0+:(1)]), .m_axi_rvalid_i(bulk_axi_response.rvalid[0+:(1)]),
        .m_axi_rready_o(bulk_axi.rready[0+:(1)]),
        .clk_i(core_clk_i), .reset_n(functional_reset_n),
        .hazard_reset_n_i(crg_core_reset_n),
        .interface_error_clear_i(interface_error_clear),
        .engine_task_i(engine_task_req), .engine_task_ready_o(engine_task_ready),
        .engine_done_o(engine_task_done), .engine_done_ready_i(engine_done_ready),
        .numeric_event_o(numeric_event),
        .complex_numeric_event_o(complex_numeric_event),
        .fe_req_valid_i(fe_l1_req_valid), .fe_req_ready_o(fe_l1_req_ready),
        .fe_req_write_i(fe_l1_req_write), .fe_req_addr_i(fe_l1_req_addr),
        .fe_req_wdata_i(fe_l1_req_wdata), .fe_req_wstrb_i(fe_l1_req_wstrb),
        .fe_rsp_valid_o(fe_l1_rsp_valid), .fe_rsp_ready_i(fe_l1_rsp_ready),
        .fe_rsp_rdata_o(fe_l1_rsp_rdata), .fe_rsp_status_o(fe_l1_rsp_status),
        .dma_mem_req_valid_o(dma_mem_req_valid), .dma_mem_req_ready_i(dma_mem_req_ready),
        .dma_mem_req_write_o(dma_mem_req_write), .dma_mem_req_addr_o(dma_mem_req_addr),
        .dma_mem_req_wdata_o(dma_mem_req_wdata), .dma_mem_req_wstrb_o(dma_mem_req_wstrb),
        .dma_mem_req_burst_len_o(dma_mem_req_burst_len),
        .dma_mem_rsp_valid_i(dma_mem_rsp_valid), .dma_mem_rsp_ready_o(dma_mem_rsp_ready),
        .dma_mem_rsp_rdata_i(dma_mem_rsp_rdata), .dma_mem_rsp_status_i(dma_mem_rsp_status),
        .l1_idle_o(l1_idle), .l1_request_fire_o(l1_any_req_fire),
        .panel_request_fire_o(panel_request_fire),
        .matrix_vector_protocol_error_o(mv_protocol_error),
        .matrix_compute_window_cycles_o(matrix_compute_window_cycles_o),
        .matrix_active_step_cycles_o(matrix_active_step_cycles_o),
        .matrix_active_pe_slots_o(matrix_active_pe_slots_o),
        .matrix_available_pe_slots_o(matrix_available_pe_slots_o),
        .eth_rx_tdata_i(s_axis_eth_rx_tdata_i), .eth_rx_tkeep_i(s_axis_eth_rx_tkeep_i),
        .eth_rx_tlast_i(s_axis_eth_rx_tlast_i), .eth_rx_tvalid_i(s_axis_eth_rx_tvalid_i),
        .eth_rx_tready_o(s_axis_eth_rx_tready_o),
        .external_dma_start_i(external_axis_dma_start_i),
        .external_dma_dst_addr_i(external_axis_dma_dst_addr_i),
        .external_dma_byte_count_i(external_axis_dma_byte_count_i),
        .external_dma_ready_o(external_axis_dma_ready_o),
        .external_dma_active_o(external_axis_dma_active_o),
        .external_dma_done_o(external_axis_dma_done_o),
        .external_dma_protocol_error_o(external_axis_dma_protocol_error_o),
        .external_dma_bus_error_o(external_axis_dma_bus_error_o),
        .external_dma_bus_error_status_o(external_axis_dma_bus_error_status_o),
        .external_dma_fault_addr_o(external_axis_dma_fault_addr_o)
    );

    assign memory_sources[0]='{valid:dma_mem_req_valid,write:dma_mem_req_write,
      rsp_ready:dma_mem_rsp_ready,addr:dma_mem_req_addr,data:256'(dma_mem_req_wdata),
      strb:32'(dma_mem_req_wstrb),len:dma_mem_req_burst_len};
    assign {dma_mem_req_ready,dma_mem_rsp_valid,dma_mem_rsp_status,dma_mem_rsp_rdata}=
      {memory_returns[0].ready,memory_returns[0].valid,memory_returns[0].status,
        memory_returns[0].data[0+:(64)]};
    assign memory_sources[1]='{valid:program_mem_req_valid,write:program_mem_req_write,
      rsp_ready:program_mem_rsp_ready,addr:program_mem_req_addr,data:256'(program_mem_req_wdata),
      strb:32'(program_mem_req_wstrb),len:program_mem_req_burst_len};
    assign {program_mem_req_ready,program_mem_rsp_valid,program_mem_rsp_status,program_mem_rsp_rdata}=
      {memory_returns[1].ready,memory_returns[1].valid,memory_returns[1].status,
        memory_returns[1].data[0+:(AXI_M_DATA_W)]};
    assign memory_sources[2]='{valid:descriptor_mem_req_valid,write:descriptor_mem_req_write,
      rsp_ready:descriptor_mem_rsp_ready,addr:descriptor_mem_req_addr,data:256'(descriptor_mem_req_wdata),
      strb:32'(descriptor_mem_req_wstrb),len:descriptor_mem_req_burst_len};
    assign {descriptor_mem_req_ready,descriptor_mem_rsp_valid,descriptor_mem_rsp_status,descriptor_mem_rsp_rdata}=
      {memory_returns[2].ready,memory_returns[2].valid,memory_returns[2].status,
        memory_returns[2].data[0+:(64)]};
    npu_core_memory_path #(.AXI_M_DATA_W(AXI_M_DATA_W),.AXI_M_ADDR_W(AXI_M_ADDR_W),
      .AXI_M_ID_W(AXI_M_ID_W),.MIF_READ_OUTSTANDING(MIF_READ_OUTSTANDING),
      .MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS(MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS)) u_memory_path(
      .core_clk_i,.functional_reset_n,.interface_error_clear,.m_axi_addr_base,.m_axi_addr_limit,
      .sources_i(memory_sources),.sources_rsp_o(memory_returns),
      .bulk_axi_i(bulk_axi),.bulk_axi_o(bulk_axi_response),
      .mif_idle,.mif_fabric_activity,.mif_error_valid,.mif_error_addr,.mif_error_status,
      .m_axi_awid_o, .m_axi_awaddr_o,
      .m_axi_awlen_o, .m_axi_awsize_o,
      .m_axi_awburst_o, .m_axi_awlock_o,
      .m_axi_awcache_o, .m_axi_awprot_o,
      .m_axi_awqos_o, .m_axi_awvalid_o,
      .m_axi_awready_i, .m_axi_wdata_o,
      .m_axi_wstrb_o, .m_axi_wlast_o,
      .m_axi_wvalid_o, .m_axi_wready_i,
      .m_axi_bid_i, .m_axi_bresp_i,
      .m_axi_bvalid_i, .m_axi_bready_o,
      .m_axi_arid_o, .m_axi_araddr_o,
      .m_axi_arlen_o, .m_axi_arsize_o,
      .m_axi_arburst_o, .m_axi_arlock_o,
      .m_axi_arcache_o, .m_axi_arprot_o,
      .m_axi_arqos_o, .m_axi_arvalid_o,
      .m_axi_arready_i, .m_axi_rid_i,
      .m_axi_rdata_i, .m_axi_rresp_i,
      .m_axi_rlast_i, .m_axi_rvalid_i,
      .m_axi_rready_o
    );

endmodule
