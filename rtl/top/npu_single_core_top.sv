`timescale 1ns/1ps

module npu_single_core_top #(
    parameter int unsigned AXI_S_ID_W   = 8,
    parameter int unsigned AXI_S_ADDR_W = 24,
    parameter int unsigned AXI_M_ID_W   = 8,
    parameter int unsigned AXI_M_ADDR_W = 40,
    parameter int unsigned L1_BYTES     = 1024 * 1024,
    parameter int unsigned L1_BANKS     = 4,
    parameter int unsigned TASK_SLOTS   = 8,
    parameter int unsigned EVENT_COUNT  = 255,
    parameter int unsigned BASE_MUL_ROWS = 16,
    parameter int unsigned BASE_MUL_COLS = 16,
    parameter bit MATRIX_SCALAR_ENABLE = 1'b1,
    parameter bit MATRIX_W4A8_ONLY = 1'b0,
    parameter bit MATRIX_MQR1_REQUANT_ENABLE = 1'b1,
    parameter bit VECTOR_ENABLE = 1'b1,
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
    output logic [63:0]                m_axi_wdata_o,
    output logic [7:0]                 m_axi_wstrb_o,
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
    input  logic [63:0]                m_axi_rdata_i,
    input  logic [1:0]                 m_axi_rresp_i,
    input  logic                       m_axi_rlast_i,
    input  logic                       m_axi_rvalid_i,
    output logic                       m_axi_rready_o
);

    import npu_rtl_pkg::*;

    localparam int unsigned L1_CLIENTS = 7;

    logic crg_core_reset_n;
    logic crg_noc_reset_n;
    logic core_clk_gated;
    logic noc_clk_gated;
    logic internal_soft_reset_pulse;
    logic internal_soft_reset_done_q;
    logic functional_reset_n;
    logic [7:0] module_clk_enable;
    logic [7:0] module_idle;

    logic cmd_valid;
    logic cmd_ready;
    logic [63:0] cmd_data;
    logic cmd_first;
    logic cmd_last;
    logic cmd_rsp_valid;
    logic cmd_rsp_ready;
    logic [63:0] cmd_rsp_data;
    logic frontend_cmd_valid;
    logic frontend_cmd_ready;
    logic [63:0] frontend_cmd_data;
    logic frontend_cmd_first;
    logic frontend_cmd_last;
    logic frontend_cmd_rsp_valid;
    logic frontend_cmd_rsp_ready;
    logic [63:0] frontend_cmd_rsp_data;
    logic cmd_ingress_idle;
    logic s_axi_idle;
    logic protocol_error;
    logic interface_error_clear;

    logic reg_req_valid;
    logic reg_req_ready;
    logic reg_req_write;
    logic reg_req_space;
    logic [15:0] reg_req_addr;
    logic [63:0] reg_req_wdata;
    logic [7:0] reg_req_wstrb;
    logic reg_rsp_valid;
    logic reg_rsp_ready;
    logic [63:0] reg_rsp_rdata;
    logic [1:0] reg_rsp_status;

    logic fe_l1_req_valid;
    logic fe_l1_req_ready;
    logic fe_l1_req_write;
    logic [19:0] fe_l1_req_addr;
    logic [63:0] fe_l1_req_wdata;
    logic [7:0] fe_l1_req_wstrb;
    logic fe_l1_rsp_valid;
    logic fe_l1_rsp_ready;
    logic [63:0] fe_l1_rsp_rdata;
    logic [2:0] fe_l1_rsp_status;

    logic cfe_ts_cmd_valid;
    logic cfe_ts_cmd_ready;
    logic [127:0] cfe_ts_cmd;
    logic loaded_cmd_valid;
    logic loaded_cmd_ready;
    logic [127:0] loaded_cmd;
    logic loaded_desc_present;
    logic loaded_desc_valid;
    logic [2047:0] loaded_desc_flat;
    logic descriptor_loader_idle;
    logic lookup_valid;
    logic lookup_ready;
    logic [9:0] lookup_id;
    logic lookup_rsp_valid;
    logic lookup_busy;
    logic cfe_idle;
    logic cfe_error;
    logic cmd_accepted;
    logic cfe_quiesce;
    logic ts_quiesce;

    logic dma_task_valid;
    logic dma_task_ready;
    logic [7:0] dma_task_opcode;
    logic [11:0] dma_task_command_id;
    logic [2047:0] dma_task_desc;
    logic dma_done_valid;
    logic dma_done_ready;
    logic [7:0] dma_done_status;
    logic [47:0] dma_done_fault_addr;
    logic [63:0] dma_done_progress;
    logic [11:0] dma_active_id_q;

    logic matrix_task_valid;
    logic matrix_task_ready;
    logic [7:0] matrix_task_opcode;
    logic [11:0] matrix_task_command_id;
    logic [2047:0] matrix_task_desc;
    logic matrix_done_valid;
    logic matrix_done_ready;
    logic [11:0] matrix_done_command_id;
    logic [7:0] matrix_done_status;
    logic [47:0] matrix_done_fault_addr;
    logic [63:0] matrix_done_progress;

    logic vector_task_valid;
    logic vector_task_ready;
    logic [7:0] vector_task_opcode;
    logic [11:0] vector_task_command_id;
    logic [2047:0] vector_task_desc;
    logic vector_done_valid;
    logic vector_done_ready;
    logic [7:0] vector_done_status;
    logic [47:0] vector_done_fault_addr;
    logic [63:0] vector_done_progress;
    logic [11:0] vector_active_id_q;

    logic complex_task_valid;
    logic complex_task_ready;
    logic [7:0] complex_task_opcode;
    logic [11:0] complex_task_command_id;
    logic [2047:0] complex_task_desc;
    logic complex_done_valid;
    logic complex_done_ready;
    logic [7:0] complex_done_status;
    logic [47:0] complex_done_fault_addr;
    logic [63:0] complex_done_progress;
    logic [11:0] complex_active_id_q;

    logic [3:0] eng_abort;
    logic [3:0] engine_quiescent;

    logic dma_l1_req_valid;
    logic dma_l1_req_ready;
    logic dma_l1_req_write;
    logic [20:0] dma_l1_req_addr;
    logic [63:0] dma_l1_req_wdata;
    logic [7:0] dma_l1_req_wstrb;
    logic dma_l1_rsp_valid;
    logic dma_l1_rsp_ready;
    logic [63:0] dma_l1_rsp_rdata;
    logic [2:0] dma_l1_rsp_status;
    logic dma_copy_l1_req_valid;
    logic dma_copy_l1_req_ready;
    logic [20:0] dma_copy_l1_req_addr;
    logic [63:0] dma_copy_l1_req_wdata;
    logic [7:0] dma_copy_l1_req_wstrb;
    logic dma_copy_l1_rsp_valid;
    logic dma_copy_l1_rsp_ready;
    logic [2:0] dma_copy_l1_rsp_status;

    logic [1:0] mv_l1_req_valid;
    logic [1:0] mv_l1_req_ready;
    logic [1:0] mv_l1_req_write;
    logic [39:0] mv_l1_req_addr;
    logic [127:0] mv_l1_req_wdata;
    logic [15:0] mv_l1_req_wstrb;
    logic [1:0] mv_l1_rsp_valid;
    logic [1:0] mv_l1_rsp_ready;
    logic [127:0] mv_l1_rsp_rdata;
    logic [5:0] mv_l1_rsp_status;
    logic mv_panel_req_valid;
    logic mv_panel_req_ready;
    logic mv_panel_req_write;
    logic mv_panel_req_b_only;
    logic mv_panel_req_compact_a;
    logic [1:0] mv_panel_req_dtype;
    logic [19:0] mv_panel_req_a_base;
    logic [19:0] mv_panel_req_b_base;
    logic [19:0] mv_panel_req_c_base;
    logic [14:0] mv_panel_req_group;
    logic [2:0] mv_panel_req_pair;
    logic [16*64-1:0] mv_panel_req_wdata;
    logic mv_panel_rsp_valid;
    logic mv_panel_rsp_ready;
    logic [32*64-1:0] mv_panel_rsp_rdata;
    logic [2:0] mv_panel_rsp_status;
    logic [31:0] mv_bypass_hit_count;
    logic [31:0] mv_vector_l1_count;
    logic [2:0] mv_l1_outstanding;
    logic [1:0] mv_bypass_occupancy;
    logic mv_protocol_error;
    logic mv_external_write_valid_q;
    logic [19:0] mv_external_write_addr_q;
    logic [7:0] mv_external_write_wstrb_q;
    logic mv_external_write_hazard_valid;
    logic [19:0] mv_external_write_hazard_addr;
    logic mv_external_write_hazard_all;
    logic [31:0] mv_matrix_pe_grant_count;
    logic [31:0] mv_vector_pe_grant_count;
    logic [31:0] mv_matrix_pe_wait_cycle_count;
    logic [31:0] mv_vector_pe_wait_cycle_count;
    logic [31:0] mv_pe_conflict_cycle_count;
    logic [31:0] mv_pe_idle_cycle_count;

    logic complex_l1_req_valid;
    logic complex_l1_req_ready;
    logic complex_l1_req_write;
    logic [19:0] complex_l1_req_addr;
    logic [63:0] complex_l1_req_wdata;
    logic [7:0] complex_l1_req_wstrb;
    logic complex_l1_rsp_valid;
    logic complex_l1_rsp_ready;
    logic [63:0] complex_l1_rsp_rdata;
    logic [2:0] complex_l1_rsp_status;
    logic complex_l1_write_req_valid;
    logic complex_l1_write_req_ready;
    logic [19:0] complex_l1_write_req_addr;
    logic [63:0] complex_l1_write_req_wdata;
    logic [7:0] complex_l1_write_req_wstrb;
    logic complex_l1_write_rsp_valid;
    logic complex_l1_write_rsp_ready;
    logic [2:0] complex_l1_write_rsp_status;

    logic [L1_CLIENTS-1:0] unused_l1_write_pending;
    logic panel_write_pending;
    logic complex_write_intent;
    logic [19:0] complex_write_intent_addr;
    logic [L1_CLIENTS-1:0] l1_req_valid;
    logic [L1_CLIENTS-1:0] l1_req_ready;
    logic [L1_CLIENTS-1:0] l1_req_write;
    logic [L1_CLIENTS*21-1:0] l1_req_addr;
    logic [L1_CLIENTS*64-1:0] l1_req_wdata;
    logic [L1_CLIENTS*8-1:0] l1_req_wstrb;
    logic [L1_CLIENTS-1:0] l1_rsp_valid;
    logic [L1_CLIENTS-1:0] l1_rsp_ready;
    logic [L1_CLIENTS*64-1:0] l1_rsp_rdata;
    logic [L1_CLIENTS*3-1:0] l1_rsp_status;
    logic l1_idle;

    logic dma_mem_req_valid;
    logic dma_mem_req_ready;
    logic dma_mem_req_write;
    logic [47:0] dma_mem_req_addr;
    logic [63:0] dma_mem_req_wdata;
    logic [7:0] dma_mem_req_wstrb;
    logic [7:0] dma_mem_req_burst_len;
    logic dma_mem_rsp_valid;
    logic dma_mem_rsp_ready;
    logic [63:0] dma_mem_rsp_rdata;
    logic [2:0] dma_mem_rsp_status;

    logic program_start_pulse;
    logic program_clear_pulse;
    logic [47:0] program_addr;
    logic [31:0] program_command_count;
    logic [31:0] program_position;
    logic [31:0] program_valid_tokens;
    logic program_busy;
    logic program_done;
    logic program_error;
    logic [7:0] program_error_status;
    logic [31:0] program_submitted_count;
    logic [31:0] program_completed_count;
    logic program_cmd_valid;
    logic program_cmd_ready;
    logic [63:0] program_cmd_data;
    logic program_cmd_first;
    logic program_cmd_last;
    logic program_cmd_rsp_valid;
    logic program_cmd_rsp_ready;
    logic [63:0] program_cmd_rsp_data;
    logic program_completion_ready;
    logic program_task_ack_valid;
    logic [11:0] program_task_ack_command_id;
    logic program_mem_req_valid;
    logic program_mem_req_ready;
    logic program_mem_req_write;
    logic [47:0] program_mem_req_addr;
    logic [63:0] program_mem_req_wdata;
    logic [7:0] program_mem_req_wstrb;
    logic [7:0] program_mem_req_burst_len;
    logic program_mem_rsp_valid;
    logic program_mem_rsp_ready;
    logic [63:0] program_mem_rsp_rdata;
    logic [2:0] program_mem_rsp_status;

    logic descriptor_mem_req_valid;
    logic descriptor_mem_req_ready;
    logic descriptor_mem_req_write;
    logic [47:0] descriptor_mem_req_addr;
    logic [63:0] descriptor_mem_req_wdata;
    logic [7:0] descriptor_mem_req_wstrb;
    logic [7:0] descriptor_mem_req_burst_len;
    logic descriptor_mem_rsp_valid;
    logic descriptor_mem_rsp_ready;
    logic [63:0] descriptor_mem_rsp_rdata;
    logic [2:0] descriptor_mem_rsp_status;

    logic control_mif_req_valid;
    logic control_mif_req_ready;
    logic control_mif_req_write;
    logic [47:0] control_mif_req_addr;
    logic [63:0] control_mif_req_wdata;
    logic [7:0] control_mif_req_wstrb;
    logic [7:0] control_mif_req_burst_len;
    logic control_mif_rsp_valid;
    logic control_mif_rsp_ready;
    logic [63:0] control_mif_rsp_rdata;
    logic [2:0] control_mif_rsp_status;

    logic mif_req_valid;
    logic mif_req_ready;
    logic mif_req_write;
    logic [47:0] mif_req_addr;
    logic [63:0] mif_req_wdata;
    logic [7:0] mif_req_wstrb;
    logic [7:0] mif_req_burst_len;
    logic mif_master_req_valid;
    logic mif_master_req_ready;
    logic mif_master_req_write;
    logic [47:0] mif_master_req_addr;
    logic [63:0] mif_master_req_wdata;
    logic [7:0] mif_master_req_wstrb;
    logic [7:0] mif_master_req_burst_len;
    logic [128:0] mif_req_payload;
    logic [128:0] mif_master_req_payload;
    logic unused_mif_req_empty;
    logic mif_rsp_valid;
    logic mif_rsp_ready;
    logic [63:0] mif_rsp_rdata;
    logic [2:0] mif_rsp_status;

    logic mif_idle;
    logic mif_error_valid;
    logic [47:0] mif_error_addr;
    logic [2:0] mif_error_status;

    logic scheduler_idle;
    logic scheduler_quiescent;
    logic [15:0] task_occupancy;
    logic completion_valid;
    logic completion_ready;
    logic [11:0] completion_command_id;
    logic [3:0] completion_engine;
    logic [7:0] completion_opcode;
    logic [7:0] completion_status;
    logic [47:0] completion_fault_addr;
    logic [63:0] completion_progress;
    logic completion_irq_success;
    logic completion_irq_error;
    logic lsc_completion_ready;

    logic ctl_req_valid;
    logic ctl_req_ready;
    logic [1:0] ctl_req_op;
    logic [63:0] ctl_req_arg0;
    logic [63:0] ctl_req_arg1;
    logic ctl_cancel;
    logic ctl_rsp_valid;
    logic ctl_rsp_ready;
    logic [63:0] ctl_rsp_data;
    logic event_query_found;
    logic [2:0] event_query_state;
    logic [11:0] event_query_producer;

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
    logic [19:0] param_l1_base;
    logic [19:0] param_l1_limit;
    logic param_lock;
    logic l1_host_access_enable;
    logic single_step_pulse;
    logic wdt_enable;
    logic [31:0] wdt_timeout_cycles;
    logic wdt_kick;
    logic wdt_timeout;
    logic core_progress;
    logic interface_error_valid;
    logic [7:0] interface_error_status;
    logic [47:0] interface_error_addr;
    logic scheduler_matrix_done_protocol_error;
    logic unused_config;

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
        (mif_req_valid && mif_req_ready) ||
        (mif_rsp_valid && mif_rsp_ready) ||
        (mv_panel_req_valid && mv_panel_req_ready) ||
        (|(l1_req_valid & l1_req_ready));

    always_comb begin
        logic [3:0] write_candidates;
        write_candidates = {
            complex_write_intent,
            dma_copy_l1_req_valid && !dma_copy_l1_req_addr[20],
            dma_l1_req_valid && dma_l1_req_write && !dma_l1_req_addr[20],
            fe_l1_req_valid && fe_l1_req_write
        };
        mv_external_write_hazard_valid = 1'b0;
        mv_external_write_hazard_addr = 20'd0;
        mv_external_write_hazard_all =
            (write_candidates[0] && write_candidates[1]) ||
            (write_candidates[0] && write_candidates[2]) ||
            (write_candidates[0] && write_candidates[3]) ||
            (write_candidates[1] && write_candidates[2]) ||
            (write_candidates[1] && write_candidates[3]) ||
            (write_candidates[2] && write_candidates[3]);
        if (write_candidates[3]) begin
            mv_external_write_hazard_valid = 1'b1;
            mv_external_write_hazard_addr = complex_write_intent_addr;
        end else if (write_candidates[2]) begin
            mv_external_write_hazard_valid = 1'b1;
            mv_external_write_hazard_addr = dma_copy_l1_req_addr[19:0];
        end else if (write_candidates[1]) begin
            mv_external_write_hazard_valid = 1'b1;
            mv_external_write_hazard_addr = dma_l1_req_addr[19:0];
        end else if (write_candidates[0]) begin
            mv_external_write_hazard_valid = 1'b1;
            mv_external_write_hazard_addr = fe_l1_req_addr;
        end
    end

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

    assign unused_config = ^{
        core_clk_gated,
        noc_clk_gated,
        crg_noc_reset_n,
        input_base,
        weight_base,
        work_base,
        output_base,
        kv_base,
        param_l1_base,
        param_l1_limit,
        param_lock,
        single_step_pulse,
        task_occupancy,
        task_query_valid,
        task_query_command_id,
        task_query_found,
        task_query_state,
        task_query_status,
        task_query_fault_addr,
        task_query_progress,
        task_query_user_tag,
        task_query_signal_event,
        task_query_error_info,
        task_query_done_flags,
        event_query_found,
        event_query_state,
        event_query_producer,
        task_ack_valid,
        task_ack_command_id,
        task_ack_ready,
        completion_progress,
        mv_bypass_hit_count,
        mv_vector_l1_count,
        mv_l1_outstanding,
        mv_bypass_occupancy,
        mv_matrix_pe_grant_count,
        mv_vector_pe_grant_count,
        mv_matrix_pe_wait_cycle_count,
        mv_vector_pe_wait_cycle_count,
        mv_pe_conflict_cycle_count,
        mv_pe_idle_cycle_count
    };

    always_ff @(posedge core_clk_i) begin
        if (!crg_core_reset_n) begin
            internal_soft_reset_done_q <= 1'b0;
            dma_active_id_q <= 12'd0;
            vector_active_id_q <= 12'd0;
            complex_active_id_q <= 12'd0;
            mv_external_write_valid_q <= 1'b0;
            mv_external_write_addr_q <= 20'd0;
            mv_external_write_wstrb_q <= 8'd0;
        end else begin
            internal_soft_reset_done_q <= internal_soft_reset_pulse;
            mv_external_write_valid_q <= 1'b0;
            if (dma_task_valid && dma_task_ready) begin
                dma_active_id_q <= dma_task_command_id;
            end
            if (vector_task_valid && vector_task_ready) begin
                vector_active_id_q <= vector_task_command_id;
            end
            if (complex_task_valid && complex_task_ready) begin
                complex_active_id_q <= complex_task_command_id;
            end
            if (
                fe_l1_req_valid &&
                fe_l1_req_ready &&
                fe_l1_req_write
            ) begin
                mv_external_write_valid_q <= 1'b1;
                mv_external_write_addr_q <= fe_l1_req_addr;
                mv_external_write_wstrb_q <= fe_l1_req_wstrb;
            end else if (
                dma_copy_l1_req_valid &&
                dma_copy_l1_req_ready
            ) begin
                mv_external_write_valid_q <= 1'b1;
                mv_external_write_addr_q <= dma_copy_l1_req_addr[19:0];
                mv_external_write_wstrb_q <= dma_copy_l1_req_wstrb;
            end else if (
                dma_l1_req_valid &&
                dma_l1_req_ready &&
                dma_l1_req_write && !dma_l1_req_addr[20]
            ) begin
                mv_external_write_valid_q <= 1'b1;
                mv_external_write_addr_q <= dma_l1_req_addr[19:0];
                mv_external_write_wstrb_q <= dma_l1_req_wstrb;
            end else if (
                complex_l1_write_req_valid &&
                complex_l1_write_req_ready
            ) begin
                mv_external_write_valid_q <= 1'b1;
                mv_external_write_addr_q <= complex_l1_write_req_addr;
                mv_external_write_wstrb_q <= complex_l1_write_req_wstrb;
            end else if (
                complex_l1_req_valid &&
                complex_l1_req_ready &&
                complex_l1_req_write
            ) begin
                mv_external_write_valid_q <= 1'b1;
                mv_external_write_addr_q <= complex_l1_req_addr;
                mv_external_write_wstrb_q <= complex_l1_req_wstrb;
            end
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
        .core_clk_gated_o(core_clk_gated),
        .noc_clk_gated_o(noc_clk_gated),
        .core_reset_n_o(crg_core_reset_n),
        .noc_reset_n_o(crg_noc_reset_n)
    );

    npu_axi_slave_frontend #(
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
        .completion_progress_o(completion_progress),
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
        .event_query_found_o(event_query_found),
        .event_query_state_o(event_query_state),
        .event_query_producer_command_id_o(event_query_producer),
        .task_query_valid_i(task_query_valid),
        .task_query_command_id_i(task_query_command_id),
        .task_query_found_o(task_query_found),
        .task_query_state_o(task_query_state),
        .task_query_status_o(task_query_status),
        .task_query_fault_addr_o(task_query_fault_addr),
        .task_query_progress_o(task_query_progress),
        .task_query_user_tag_o(task_query_user_tag),
        .task_query_signal_event_o(task_query_signal_event),
        .task_query_error_info_o(task_query_error_info),
        .task_query_done_flags_o(task_query_done_flags),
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

    assign task_query_valid = 1'b0;
    assign task_query_command_id = 12'd0;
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
        .MAX_OUTSTANDING(TASK_SLOTS),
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

    npu_lsc #(
        .L1_BYTES(L1_BYTES)
    ) u_lsc (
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
        .single_step_pulse_o(single_step_pulse),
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
        .m_axi_addr_base_o(m_axi_addr_base),
        .m_axi_addr_limit_o(m_axi_addr_limit),
        .param_l1_base_o(param_l1_base),
        .param_l1_limit_o(param_l1_limit),
        .param_lock_o(param_lock),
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

    npu_dma_engine u_dma_engine (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .task_valid_i(dma_task_valid),
        .task_ready_o(dma_task_ready),
        .opcode_i(dma_task_opcode),
        .command_id_i(dma_task_command_id),
        .desc_i(dma_task_desc),
        .done_valid_o(dma_done_valid),
        .done_ready_i(dma_done_ready),
        .done_status_o(dma_done_status),
        .done_fault_addr_o(dma_done_fault_addr),
        .done_progress_o(dma_done_progress),
        .l1_req_valid_o(dma_l1_req_valid),
        .l1_req_ready_i(dma_l1_req_ready),
        .l1_req_write_o(dma_l1_req_write),
        .l1_req_addr_o(dma_l1_req_addr),
        .l1_req_wdata_o(dma_l1_req_wdata),
        .l1_req_wstrb_o(dma_l1_req_wstrb),
        .l1_rsp_valid_i(dma_l1_rsp_valid),
        .l1_rsp_ready_o(dma_l1_rsp_ready),
        .l1_rsp_rdata_i(dma_l1_rsp_rdata),
        .l1_rsp_status_i(dma_l1_rsp_status),
        .l1_copy_write_req_valid_o(dma_copy_l1_req_valid),
        .l1_copy_write_req_ready_i(dma_copy_l1_req_ready),
        .l1_copy_write_req_addr_o(dma_copy_l1_req_addr),
        .l1_copy_write_req_data_o(dma_copy_l1_req_wdata),
        .l1_copy_write_req_strb_o(dma_copy_l1_req_wstrb),
        .l1_copy_write_rsp_valid_i(dma_copy_l1_rsp_valid),
        .l1_copy_write_rsp_ready_o(dma_copy_l1_rsp_ready),
        .l1_copy_write_rsp_status_i(dma_copy_l1_rsp_status),
        .mif_req_valid_o(dma_mem_req_valid),
        .mif_req_ready_i(dma_mem_req_ready),
        .mif_req_write_o(dma_mem_req_write),
        .mif_req_addr_o(dma_mem_req_addr),
        .mif_req_wdata_o(dma_mem_req_wdata),
        .mif_req_wstrb_o(dma_mem_req_wstrb),
        .mif_req_burst_len_o(dma_mem_req_burst_len),
        .mif_rsp_valid_i(dma_mem_rsp_valid),
        .mif_rsp_ready_o(dma_mem_rsp_ready),
        .mif_rsp_rdata_i(dma_mem_rsp_rdata),
        .mif_rsp_status_i(dma_mem_rsp_status),
        .s_axis_eth_rx_tdata_i(s_axis_eth_rx_tdata_i),
        .s_axis_eth_rx_tkeep_i(s_axis_eth_rx_tkeep_i),
        .s_axis_eth_rx_tlast_i(s_axis_eth_rx_tlast_i),
        .s_axis_eth_rx_tvalid_i(s_axis_eth_rx_tvalid_i),
        .s_axis_eth_rx_tready_o(s_axis_eth_rx_tready_o),
        .external_axis_start_i(external_axis_dma_start_i),
        .external_axis_dst_addr_i(external_axis_dma_dst_addr_i),
        .external_axis_byte_count_i(external_axis_dma_byte_count_i),
        .external_axis_ready_o(external_axis_dma_ready_o),
        .external_axis_active_o(external_axis_dma_active_o),
        .external_axis_done_o(external_axis_dma_done_o),
        .external_axis_protocol_error_o(external_axis_dma_protocol_error_o),
        .external_axis_bus_error_o(external_axis_dma_bus_error_o),
        .external_axis_bus_error_status_o(external_axis_dma_bus_error_status_o),
        .external_axis_fault_addr_o(external_axis_dma_fault_addr_o)
    );

    npu_matrix_vector_engine #(
        .RESPONSE_TAG_DEPTH(2),
        .BYPASS_ENTRIES(2),
        .SCALAR_ENABLE(MATRIX_SCALAR_ENABLE),
        .MATRIX_W4A8_ONLY(MATRIX_W4A8_ONLY),
        .MATRIX_MQR1_REQUANT_ENABLE(MATRIX_MQR1_REQUANT_ENABLE),
        .VECTOR_ENABLE(VECTOR_ENABLE),
        .BASE_MUL_ROWS(BASE_MUL_ROWS),
        .BASE_MUL_COLS(BASE_MUL_COLS)
    ) u_matrix_vector_engine (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .matrix_task_valid_i(matrix_task_valid),
        .matrix_task_ready_o(matrix_task_ready),
        .matrix_opcode_i(matrix_task_opcode),
        .matrix_command_id_i(matrix_task_command_id),
        .matrix_desc_i(matrix_task_desc),
        .matrix_done_valid_o(matrix_done_valid),
        .matrix_done_ready_i(matrix_done_ready),
        .matrix_done_command_id_o(matrix_done_command_id),
        .matrix_done_status_o(matrix_done_status),
        .matrix_done_fault_addr_o(matrix_done_fault_addr),
        .matrix_done_progress_o(matrix_done_progress),
        .vector_task_valid_i(vector_task_valid),
        .vector_task_ready_o(vector_task_ready),
        .vector_opcode_i(vector_task_opcode),
        .vector_command_id_i(vector_task_command_id),
        .vector_desc_i(vector_task_desc),
        .vector_done_valid_o(vector_done_valid),
        .vector_done_ready_i(vector_done_ready),
        .vector_done_status_o(vector_done_status),
        .vector_done_fault_addr_o(vector_done_fault_addr),
        .vector_done_progress_o(vector_done_progress),
        .l1_req_valid_o(mv_l1_req_valid),
        .l1_req_ready_i(mv_l1_req_ready),
        .l1_req_write_o(mv_l1_req_write),
        .l1_req_addr_o(mv_l1_req_addr),
        .l1_req_wdata_o(mv_l1_req_wdata),
        .l1_req_wstrb_o(mv_l1_req_wstrb),
        .l1_rsp_valid_i(mv_l1_rsp_valid),
        .l1_rsp_ready_o(mv_l1_rsp_ready),
        .l1_rsp_rdata_i(mv_l1_rsp_rdata),
        .l1_rsp_status_i(mv_l1_rsp_status),
        .panel_req_valid_o(mv_panel_req_valid),
        .panel_req_ready_i(mv_panel_req_ready),
        .panel_req_write_o(mv_panel_req_write),
        .panel_req_b_only_o(mv_panel_req_b_only),
        .panel_req_compact_a_o(mv_panel_req_compact_a),
        .panel_req_dtype_o(mv_panel_req_dtype),
        .panel_req_a_base_o(mv_panel_req_a_base),
        .panel_req_b_base_o(mv_panel_req_b_base),
        .panel_req_c_base_o(mv_panel_req_c_base),
        .panel_req_group_o(mv_panel_req_group),
        .panel_req_pair_o(mv_panel_req_pair),
        .panel_req_wdata_o(mv_panel_req_wdata),
        .panel_rsp_valid_i(mv_panel_rsp_valid),
        .panel_rsp_ready_o(mv_panel_rsp_ready),
        .panel_rsp_rdata_i(mv_panel_rsp_rdata),
        .panel_rsp_status_i(mv_panel_rsp_status),
        .protocol_error_clear_i(interface_error_clear),
        .bypass_clear_i(1'b0),
        .external_write_valid_i(mv_external_write_valid_q),
        .external_write_addr_i(mv_external_write_addr_q),
        .external_write_byte_mask_i(mv_external_write_wstrb_q),
        .external_write_hazard_valid_i(
            mv_external_write_hazard_valid
        ),
        .external_write_hazard_addr_i(
            mv_external_write_hazard_addr
        ),
        .external_write_hazard_all_i(
            mv_external_write_hazard_all
        ),
        .bypass_hit_count_o(mv_bypass_hit_count),
        .vector_l1_count_o(mv_vector_l1_count),
        .l1_outstanding_o(mv_l1_outstanding),
        .bypass_occupancy_o(mv_bypass_occupancy),
        .protocol_error_o(mv_protocol_error),
        .matrix_pe_grant_count_o(mv_matrix_pe_grant_count),
        .matrix_compute_window_cycles_o(matrix_compute_window_cycles_o),
        .matrix_active_step_cycles_o(matrix_active_step_cycles_o),
        .matrix_active_pe_slots_o(matrix_active_pe_slots_o),
        .matrix_available_pe_slots_o(matrix_available_pe_slots_o),
        .vector_pe_grant_count_o(mv_vector_pe_grant_count),
        .matrix_pe_wait_cycle_count_o(
            mv_matrix_pe_wait_cycle_count
        ),
        .vector_pe_wait_cycle_count_o(
            mv_vector_pe_wait_cycle_count
        ),
        .pe_conflict_cycle_count_o(
            mv_pe_conflict_cycle_count
        ),
        .pe_idle_cycle_count_o(mv_pe_idle_cycle_count)
    );

    npu_complex_engine #(
        .ENABLE_GENERIC_SUM_STREAMS(COMPLEX_GENERIC_SUM_STREAMS),
        .ENABLE_GENERIC_SOFTMAX_STAT(COMPLEX_GENERIC_SOFTMAX_STAT),
        .ENABLE_FP16_MIXED_PIPELINE(COMPLEX_FP16_MIXED_PIPELINE),
        .ENABLE_MIXED_FMA_STREAM(COMPLEX_MIXED_FMA_STREAM),
        .ENABLE_LEGACY_SLOW_CONTROLLER(COMPLEX_LEGACY_SLOW_CONTROLLER),
        .ENABLE_QWEN_NORM_ONLY_CONTROLLER(
            COMPLEX_QWEN_NORM_ONLY_CONTROLLER),
        .RMS_A8_CACHE_DEPTH(COMPLEX_RMS_A8_CACHE_DEPTH)
    ) u_complex_engine (
        .write_intent_o(complex_write_intent),
        .write_intent_addr_o(complex_write_intent_addr),
        .external_write_hazard_i((|unused_l1_write_pending[3:0]) || unused_l1_write_pending[5] || panel_write_pending
            || (fe_l1_req_valid && fe_l1_req_write)
            || dma_copy_l1_req_valid
            || (dma_l1_req_valid && dma_l1_req_write)
            || (|(mv_l1_req_valid & mv_l1_req_write))),
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .task_valid_i(complex_task_valid),
        .task_ready_o(complex_task_ready),
        .opcode_i(complex_task_opcode),
        .command_id_i(complex_task_command_id),
        .desc_i(complex_task_desc),
        .done_valid_o(complex_done_valid),
        .done_ready_i(complex_done_ready),
        .done_status_o(complex_done_status),
        .done_fault_addr_o(complex_done_fault_addr),
        .done_progress_o(complex_done_progress),
        .l1_req_valid_o(complex_l1_req_valid),
        .l1_req_ready_i(complex_l1_req_ready),
        .l1_req_write_o(complex_l1_req_write),
        .l1_req_addr_o(complex_l1_req_addr),
        .l1_req_wdata_o(complex_l1_req_wdata),
        .l1_req_wstrb_o(complex_l1_req_wstrb),
        .l1_rsp_valid_i(complex_l1_rsp_valid),
        .l1_rsp_ready_o(complex_l1_rsp_ready),
        .l1_rsp_rdata_i(complex_l1_rsp_rdata),
        .l1_rsp_status_i(complex_l1_rsp_status),
        .l1_write_req_valid_o(complex_l1_write_req_valid),
        .l1_write_req_ready_i(complex_l1_write_req_ready),
        .l1_write_req_addr_o(complex_l1_write_req_addr),
        .l1_write_req_wdata_o(complex_l1_write_req_wdata),
        .l1_write_req_wstrb_o(complex_l1_write_req_wstrb),
        .l1_write_rsp_valid_i(complex_l1_write_rsp_valid),
        .l1_write_rsp_ready_o(complex_l1_write_rsp_ready),
        .l1_write_rsp_status_i(complex_l1_write_rsp_status)
    );

    assign l1_req_valid = {
        complex_l1_write_req_valid,
        dma_copy_l1_req_valid,
        complex_l1_req_valid,
        mv_l1_req_valid,
        dma_l1_req_valid,
        fe_l1_req_valid
    };
    assign l1_req_write = {
        1'b1,
        1'b1,
        complex_l1_req_write,
        mv_l1_req_write,
        dma_l1_req_write,
        fe_l1_req_write
    };
    assign l1_req_addr = {
        1'b0, complex_l1_write_req_addr,
        dma_copy_l1_req_addr,
        1'b0, complex_l1_req_addr,
        1'b0, mv_l1_req_addr[39:20],
        1'b0, mv_l1_req_addr[19:0],
        dma_l1_req_addr,
        1'b0, fe_l1_req_addr
    };
    assign l1_req_wdata = {
        complex_l1_write_req_wdata,
        dma_copy_l1_req_wdata,
        complex_l1_req_wdata,
        mv_l1_req_wdata,
        dma_l1_req_wdata,
        fe_l1_req_wdata
    };
    assign l1_req_wstrb = {
        complex_l1_write_req_wstrb,
        dma_copy_l1_req_wstrb,
        complex_l1_req_wstrb,
        mv_l1_req_wstrb,
        dma_l1_req_wstrb,
        fe_l1_req_wstrb
    };
    assign l1_rsp_ready = {
        complex_l1_write_rsp_ready,
        dma_copy_l1_rsp_ready,
        complex_l1_rsp_ready,
        mv_l1_rsp_ready,
        dma_l1_rsp_ready,
        fe_l1_rsp_ready
    };

    assign fe_l1_req_ready = l1_req_ready[0];
    assign dma_l1_req_ready = l1_req_ready[1];
    assign mv_l1_req_ready = l1_req_ready[2 +: 2];
    assign complex_l1_req_ready = l1_req_ready[4];
    assign dma_copy_l1_req_ready = l1_req_ready[5];
    assign complex_l1_write_req_ready = l1_req_ready[6];

    assign fe_l1_rsp_valid = l1_rsp_valid[0];
    assign dma_l1_rsp_valid = l1_rsp_valid[1];
    assign mv_l1_rsp_valid = l1_rsp_valid[2 +: 2];
    assign complex_l1_rsp_valid = l1_rsp_valid[4];
    assign dma_copy_l1_rsp_valid = l1_rsp_valid[5];
    assign complex_l1_write_rsp_valid = l1_rsp_valid[6];

    assign fe_l1_rsp_rdata = l1_rsp_rdata[0*64 +: 64];
    assign dma_l1_rsp_rdata = l1_rsp_rdata[1*64 +: 64];
    assign mv_l1_rsp_rdata = l1_rsp_rdata[2*64 +: 128];
    assign complex_l1_rsp_rdata = l1_rsp_rdata[4*64 +: 64];

    assign fe_l1_rsp_status = l1_rsp_status[0*3 +: 3];
    assign dma_l1_rsp_status = l1_rsp_status[1*3 +: 3];
    assign mv_l1_rsp_status = l1_rsp_status[2*3 +: 6];
    assign complex_l1_rsp_status = l1_rsp_status[4*3 +: 3];
    assign dma_copy_l1_rsp_status = l1_rsp_status[5*3 +: 3];
    assign complex_l1_write_rsp_status = l1_rsp_status[6*3 +: 3];

    npu_l1buf #(
        .CLIENTS(L1_CLIENTS),
        .L1_BYTES(L1_BYTES),
        .BANKS(L1_BANKS),
        .PANEL_BC_64B_ALIGNED(MATRIX_W4A8_ONLY)
    ) u_l1buf (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .req_valid_i(l1_req_valid),
        .req_ready_o(l1_req_ready),
        .req_write_i(l1_req_write),
        .req_addr_i(l1_req_addr),
        .req_wdata_i(l1_req_wdata),
        .req_wstrb_i(l1_req_wstrb),
        .rsp_valid_o(l1_rsp_valid),
        .rsp_ready_i(l1_rsp_ready),
        .rsp_rdata_o(l1_rsp_rdata),
        .rsp_status_o(l1_rsp_status),
        .panel_req_valid_i(mv_panel_req_valid),
        .panel_req_ready_o(mv_panel_req_ready),
        .panel_req_write_i(mv_panel_req_write),
        .panel_req_b_only_i(mv_panel_req_b_only),
        .panel_req_compact_a_i(mv_panel_req_compact_a),
        .panel_req_dtype_i(mv_panel_req_dtype),
        .panel_req_a_base_i(mv_panel_req_a_base),
        .panel_req_b_base_i(mv_panel_req_b_base),
        .panel_req_c_base_i(mv_panel_req_c_base),
        .panel_req_group_i(mv_panel_req_group),
        .panel_req_pair_i(mv_panel_req_pair),
        .panel_req_wdata_i(mv_panel_req_wdata),
        .panel_rsp_valid_o(mv_panel_rsp_valid),
        .panel_rsp_ready_i(mv_panel_rsp_ready),
        .panel_rsp_rdata_o(mv_panel_rsp_rdata),
        .panel_rsp_status_o(mv_panel_rsp_status),
        .write_pending_o(unused_l1_write_pending),
        .panel_write_pending_o(panel_write_pending),
        .l1_idle_o(l1_idle)
    );

    npu_mif_arbiter #(
        .READ_OUTSTANDING(MIF_READ_OUTSTANDING),
        // Keep the command/program fetch responsive, while allowing the
        // data-DMA stream to fill four read bursts before yielding the MIF.
        // This matches the AXI master's eight-entry read ring and removes a
        // scheduler-imposed gap without changing ownership or response order.
        .DMA_WINDOW_WHILE_CLIENT1_WAITS(
            MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS)
    ) u_control_mif_arbiter (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .client0_req_valid_i(dma_mem_req_valid),
        .client0_req_ready_o(dma_mem_req_ready),
        .client0_req_write_i(dma_mem_req_write),
        .client0_req_addr_i(dma_mem_req_addr),
        .client0_req_wdata_i(dma_mem_req_wdata),
        .client0_req_wstrb_i(dma_mem_req_wstrb),
        .client0_req_burst_len_i(dma_mem_req_burst_len),
        .client0_rsp_valid_o(dma_mem_rsp_valid),
        .client0_rsp_ready_i(dma_mem_rsp_ready),
        .client0_rsp_rdata_o(dma_mem_rsp_rdata),
        .client0_rsp_status_o(dma_mem_rsp_status),
        .client1_req_valid_i(program_mem_req_valid),
        .client1_req_ready_o(program_mem_req_ready),
        .client1_req_write_i(program_mem_req_write),
        .client1_req_addr_i(program_mem_req_addr),
        .client1_req_wdata_i(program_mem_req_wdata),
        .client1_req_wstrb_i(program_mem_req_wstrb),
        .client1_req_burst_len_i(program_mem_req_burst_len),
        .client1_rsp_valid_o(program_mem_rsp_valid),
        .client1_rsp_ready_i(program_mem_rsp_ready),
        .client1_rsp_rdata_o(program_mem_rsp_rdata),
        .client1_rsp_status_o(program_mem_rsp_status),
        .mif_req_valid_o(control_mif_req_valid),
        .mif_req_ready_i(control_mif_req_ready),
        .mif_req_write_o(control_mif_req_write),
        .mif_req_addr_o(control_mif_req_addr),
        .mif_req_wdata_o(control_mif_req_wdata),
        .mif_req_wstrb_o(control_mif_req_wstrb),
        .mif_req_burst_len_o(control_mif_req_burst_len),
        .mif_rsp_valid_i(control_mif_rsp_valid),
        .mif_rsp_ready_o(control_mif_rsp_ready),
        .mif_rsp_rdata_i(control_mif_rsp_rdata),
        .mif_rsp_status_i(control_mif_rsp_status)
    );

    /* Descriptor reads are independent of data DMA and static-program
     * prefetch.  A second two-client arbiter adds the loader without
     * changing ownership rules inside either existing requester. */
    npu_mif_arbiter u_descriptor_mif_arbiter (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .client0_req_valid_i(control_mif_req_valid),
        .client0_req_ready_o(control_mif_req_ready),
        .client0_req_write_i(control_mif_req_write),
        .client0_req_addr_i(control_mif_req_addr),
        .client0_req_wdata_i(control_mif_req_wdata),
        .client0_req_wstrb_i(control_mif_req_wstrb),
        .client0_req_burst_len_i(control_mif_req_burst_len),
        .client0_rsp_valid_o(control_mif_rsp_valid),
        .client0_rsp_ready_i(control_mif_rsp_ready),
        .client0_rsp_rdata_o(control_mif_rsp_rdata),
        .client0_rsp_status_o(control_mif_rsp_status),
        .client1_req_valid_i(descriptor_mem_req_valid),
        .client1_req_ready_o(descriptor_mem_req_ready),
        .client1_req_write_i(descriptor_mem_req_write),
        .client1_req_addr_i(descriptor_mem_req_addr),
        .client1_req_wdata_i(descriptor_mem_req_wdata),
        .client1_req_wstrb_i(descriptor_mem_req_wstrb),
        .client1_req_burst_len_i(descriptor_mem_req_burst_len),
        .client1_rsp_valid_o(descriptor_mem_rsp_valid),
        .client1_rsp_ready_i(descriptor_mem_rsp_ready),
        .client1_rsp_rdata_o(descriptor_mem_rsp_rdata),
        .client1_rsp_status_o(descriptor_mem_rsp_status),
        .mif_req_valid_o(mif_req_valid),
        .mif_req_ready_i(mif_req_ready),
        .mif_req_write_o(mif_req_write),
        .mif_req_addr_o(mif_req_addr),
        .mif_req_wdata_o(mif_req_wdata),
        .mif_req_wstrb_o(mif_req_wstrb),
        .mif_req_burst_len_o(mif_req_burst_len),
        .mif_rsp_valid_i(mif_rsp_valid),
        .mif_rsp_ready_o(mif_rsp_ready),
        .mif_rsp_rdata_i(mif_rsp_rdata),
        .mif_rsp_status_i(mif_rsp_status)
    );

    // The MIF arbiter tree selects data, program, and descriptor requests.
    // Register the selected request before address validation
    // and AXI issue, rather than extending that mux and its ready path into
    // the MIF master's address registers.  Two slots allow replacement when
    // an issue and an acceptance coincide; CUT_READY keeps the master-ready
    // cone out of the program and DMA request generators.
    assign mif_req_payload = {
        mif_req_write, mif_req_addr, mif_req_wdata, mif_req_wstrb,
        mif_req_burst_len
    };

    npu_sync_fifo #(
        .WIDTH(129),
        .DEPTH(2),
        .CUT_READY(1'b1)
    ) u_mif_request_fifo (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .clear_i(1'b0),
        .s_valid_i(mif_req_valid),
        .s_ready_o(mif_req_ready),
        .s_data_i(mif_req_payload),
        .m_valid_o(mif_master_req_valid),
        .m_ready_i(mif_master_req_ready),
        .m_data_o(mif_master_req_payload),
        .empty_after_o(unused_mif_req_empty)
    );

    assign {
        mif_master_req_write, mif_master_req_addr, mif_master_req_wdata,
        mif_master_req_wstrb, mif_master_req_burst_len
    } = mif_master_req_payload;

    npu_axi_mif_master #(
        .AXI_ADDR_W(AXI_M_ADDR_W),
        .AXI_ID_W(AXI_M_ID_W),
        .READ_OUTSTANDING(MIF_READ_OUTSTANDING)
    ) u_axi_mif_master (
        .clk_i(core_clk_i),
        .reset_n(functional_reset_n),
        .req_valid_i(mif_master_req_valid),
        .req_ready_o(mif_master_req_ready),
        .req_write_i(mif_master_req_write),
        .req_addr_i(mif_master_req_addr),
        .req_wdata_i(mif_master_req_wdata),
        .req_wstrb_i(mif_master_req_wstrb),
        .req_burst_len_i(mif_master_req_burst_len),
        .rsp_valid_o(mif_rsp_valid),
        .rsp_ready_i(mif_rsp_ready),
        .rsp_rdata_o(mif_rsp_rdata),
        .rsp_status_o(mif_rsp_status),
        .addr_base_i(m_axi_addr_base),
        .addr_limit_i(m_axi_addr_limit),
        .m_axi_awid_o(m_axi_awid_o),
        .m_axi_awaddr_o(m_axi_awaddr_o),
        .m_axi_awlen_o(m_axi_awlen_o),
        .m_axi_awsize_o(m_axi_awsize_o),
        .m_axi_awburst_o(m_axi_awburst_o),
        .m_axi_awlock_o(m_axi_awlock_o),
        .m_axi_awcache_o(m_axi_awcache_o),
        .m_axi_awprot_o(m_axi_awprot_o),
        .m_axi_awqos_o(m_axi_awqos_o),
        .m_axi_awvalid_o(m_axi_awvalid_o),
        .m_axi_awready_i(m_axi_awready_i),
        .m_axi_wdata_o(m_axi_wdata_o),
        .m_axi_wstrb_o(m_axi_wstrb_o),
        .m_axi_wlast_o(m_axi_wlast_o),
        .m_axi_wvalid_o(m_axi_wvalid_o),
        .m_axi_wready_i(m_axi_wready_i),
        .m_axi_bid_i(m_axi_bid_i),
        .m_axi_bresp_i(m_axi_bresp_i),
        .m_axi_bvalid_i(m_axi_bvalid_i),
        .m_axi_bready_o(m_axi_bready_o),
        .m_axi_arid_o(m_axi_arid_o),
        .m_axi_araddr_o(m_axi_araddr_o),
        .m_axi_arlen_o(m_axi_arlen_o),
        .m_axi_arsize_o(m_axi_arsize_o),
        .m_axi_arburst_o(m_axi_arburst_o),
        .m_axi_arlock_o(m_axi_arlock_o),
        .m_axi_arcache_o(m_axi_arcache_o),
        .m_axi_arprot_o(m_axi_arprot_o),
        .m_axi_arqos_o(m_axi_arqos_o),
        .m_axi_arvalid_o(m_axi_arvalid_o),
        .m_axi_arready_i(m_axi_arready_i),
        .m_axi_rid_i(m_axi_rid_i),
        .m_axi_rdata_i(m_axi_rdata_i),
        .m_axi_rresp_i(m_axi_rresp_i),
        .m_axi_rlast_i(m_axi_rlast_i),
        .m_axi_rvalid_i(m_axi_rvalid_i),
        .m_axi_rready_o(m_axi_rready_o),
        .error_clear_i(interface_error_clear),
        .error_valid_o(mif_error_valid),
        .error_addr_o(mif_error_addr),
        .error_status_o(mif_error_status),
        .mif_idle_o(mif_idle)
    );

endmodule
