`ifdef NPU_MATRIX_PE_TELEMETRY
`include "soc/sim/verilator/npu_matrix_pe_activity_monitor.sv"
`endif
`ifdef NPU_TASK_COST_TELEMETRY
`include "soc/sim/verilator/npu_task_cost_monitor.sv"
`include "rtl/engines/tb/npu_online_pv_activity_monitor.sv"
// 仅绑定仿真观测，不为生产核增加端口；与单元测试采用同一发射/退休口径。
bind npu_complex_online_softmax_pv npu_online_pv_activity_monitor #(.LANES(LANES)) u_pv_activity (
  .clk_i,.reset_n,.task_valid_i,.task_ready_i(task_ready_o),
  .done_valid_i(done_valid_o),.done_ready_i,.mode_i(stats_mode_i),
  .length_i,.valid_length_i,.int16_i(int16_mode_i),.status_i(done_status_o),
  .issue_i(vec_issue_fire),.retire_i(vec_retire_fire),
  .raw_wait_i(vec_operands_eligible && !numerator_operand_ready),
  .input_stall_i(vec_fma_issue && !vec_fma_all_ready),
  .issue_slot_i(vector_base_q[5:$clog2(LANES)]),
  .retire_slot_i(vec_fma_m_tag[0][5:$clog2(LANES)]));
`endif
`timescale 1ns/1ps

module tb_npu_rv64_soc_chat #(
    parameter int NPU_AXI_DATA_WIDTH=256,SYSTEM_AXI_DATA_WIDTH=256,
    parameter int NPU_MATRIX_PHYSICAL_PE_COUNT=128,
    parameter int NPU_COMPLEX_ONLINE_LANES=8,
    // 小规模全 SoC 回归也隔离固件路径，避免后台任务被重新构建覆盖。
    parameter string MATRIX_ITCM_FILE="soc/sw/apps/qwen25_mqr4_smoke/build/qwen25_mqr4_smoke_itcm.mem",
    parameter string MATRIX_DTCM_FILE="soc/sw/apps/qwen25_mqr4_smoke/build/qwen25_mqr4_smoke_dtcm.mem",
    // 独立仿真使用自己的启动镜像，构建新固件时不覆盖正在运行的任务。
    parameter string INTERACTIVE_ITCM_FILE="soc/sw/apps/qwen25_static_full/build_interactive/qwen25_static_full_interactive_itcm.mem",
    parameter string INTERACTIVE_DTCM_FILE="soc/sw/apps/qwen25_static_full/build_interactive/qwen25_static_full_interactive_dtcm.mem",
    parameter int unsigned NPU_MIF_READ_OUTSTANDING = 8,
    parameter int unsigned NPU_MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS = 4
) (
    input  logic clk_i,
    input  logic reset_n_i,
    input  logic uart0_rxd_i,
    output logic uart0_txd_o,
    output logic [63:0] npu_command_accept_count_o,
    output logic [63:0] npu_dma_done_count_o,
    output logic [63:0] npu_matrix_done_count_o,
    output logic [63:0] npu_complex_done_count_o,
    output logic [63:0] npu_dma_active_cycle_count_o,
    output logic [63:0] npu_matrix_active_cycle_count_o,
    output logic [63:0] npu_complex_active_cycle_count_o,
    output logic [63:0] npu_complex_requant_cycle_count_o,
    output logic [63:0] npu_complex_fp32_requant_cycle_count_o,
    output logic [63:0] npu_complex_norm_cycle_count_o,
    output logic [63:0] npu_complex_dynamic_a8_cycle_count_o,
    output logic [63:0] npu_complex_fp32_scale_cycle_count_o,
    output logic [63:0] npu_complex_other_cycle_count_o,
    output logic [63:0] npu_any_active_cycle_count_o,
    output logic [63:0] npu_session_active_cycle_count_o,
    output logic [63:0] npu_axi_read_request_count_o,
    output logic [63:0] npu_axi_read_beat_count_o,
    output logic [63:0] npu_axi_write_request_count_o,
    output logic [63:0] npu_axi_write_beat_count_o,
    output logic [63:0] npu_axi_read_write_overlap_cycle_count_o,
    output logic [63:0] soc_ddr_read_beat_count_o,
    output logic [63:0] soc_ddr_write_beat_count_o,
    output logic [63:0] soc_ddr_read_write_overlap_cycle_count_o,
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
    output logic [63:0] npu_mif_dma_valid_idle_cycle_count_o,
    output logic [63:0] npu_mif_program_valid_idle_cycle_count_o,
    output logic [63:0] npu_mif_no_request_idle_cycle_count_o,
    output logic        npu_program_rsp_ready_o,
    output logic        npu_program_rsp_valid_o,
    output logic        npu_control_rsp_ready_o,
    output logic        npu_control_rsp_valid_o,
    output logic        npu_descriptor_rsp_ready_o,
    output logic        npu_descriptor_rsp_valid_o,
    output logic [3:0]  npu_program_fetch_state_o,
    output logic [7:0]  npu_program_error_status_o,
    output logic [47:0] npu_program_error_addr_o,
    output logic [47:0] npu_program_cursor_o,
    output logic [31:0] npu_program_fetched_o,
    output logic [31:0] npu_program_processed_o,
    output logic [5:0]  npu_program_fetch_beats_remaining_o,
    output logic [11:0] npu_program_mif_responses_remaining_o,
    output logic [11:0] npu_control_mif_responses_remaining_o,
    output logic [11:0] npu_descriptor_mif_responses_remaining_o,
    output logic [3:0]  npu_control_mif_state_o,
    output logic [3:0]  npu_descriptor_mif_state_o,
    output logic [1:0]  npu_mif_response_count_o,
    output logic [8:0]  npu_axi_read_beats_remaining_o,
    output logic [3:0]  npu_axi_read_count_o,
    output logic [3:0]  npu_axi_read_issued_o,
    output logic        npu_axi_ar_handshake_o,
    output logic [63:0] npu_axi_araddr_o,
    output logic [7:0]  npu_axi_arlen_o,
    output logic [2:0] npu_axi_arsize_o,npu_axi_awsize_o,
    output logic [5:0] npu_axi_data_bytes_o,soc_ddr_data_bytes_o,
    output logic        npu_axi_aw_handshake_o,
    output logic [63:0] npu_axi_awaddr_o,
    output logic [7:0]  npu_axi_awlen_o,
    output logic [63:0] npu_matrix_pe_issue_count_o,
    output logic [63:0] npu_matrix_compute_window_cycle_count_o,
    output logic [63:0] npu_matrix_active_step_cycle_count_o,
    output logic [63:0] npu_matrix_active_pe_slot_count_o,
    output logic [63:0] npu_matrix_available_pe_slot_count_o,
    output logic [63:0] npu_dma_matrix_overlap_cycle_count_o,
    output logic [63:0] npu_matrix_panel_stall_cycle_count_o,
    output logic [63:0] npu_matrix_l1_stall_count_o,
    output logic [63:0] npu_complex_l1_stall_count_o,
    output logic [63:0] npu_dma_l1_stall_count_o,
    output logic [63:0] cpu_instret_o,
    output logic [63:0] cpu_if_pc_o,
    output logic [63:0] cpu_mcause_o,
    output logic        cpu_clint_trap_assert_o,
    output logic        npu_irq_signal_o,
    output logic        plic_irq_valid_o,
    output logic [2:0]  npu_irq_mask_o,
    output logic [2:0]  npu_irq_status_o,
    output logic [31:0] npu_program_submitted_o,
    output logic [31:0] npu_program_completed_o,
    output logic [7:0]  npu_program_state_o,
    output logic [15:0] npu_program_buffer_count_o,
    output logic [15:0] npu_program_skip_remaining_o,
    output logic [31:0] npu_program_fast_skip_target_o,
    output logic [31:0] npu_program_position_o,
    output logic [31:0] npu_program_valid_tokens_o,
    output logic        npu_program_loaded_guard_o,
    output logic        npu_program_loaded_guard_take_o,
    output logic [15:0] npu_program_loaded_guard_skip_o,
    output logic [31:0] npu_program_loaded_guard_compare_o,
    output logic        npu_program_patch_pending_o,
    output logic [1:0]  npu_program_patch_target_o,
    output logic        npu_program_patch_length_invalid_o,
    output logic [7:0]  npu_program_outstanding_o,
    output logic [7:0]  npu_task_occupancy_o,
    output logic        npu_completion_valid_o,
    output logic        npu_completion_ready_o,
    output logic        npu_task_ack_valid_o,
    output logic        npu_task_ack_ready_o,
    output logic [11:0] npu_task_ack_id_o,
    output logic [11:0] npu_completion_id_o,
    output logic [6:0]  npu_group_requant_state_o,
    output logic [1:0]  npu_group_requant_phase_o,
    output logic        npu_dma_active_o,
    output logic [4:0]  npu_dma_ctrl_state_o,
    output logic [7:0]  npu_dma_ctrl_opcode_o,
    output logic [7:0]  npu_dma_src_space_o,
    output logic [7:0]  npu_dma_dst_space_o,
    output logic        npu_matrix_active_o,
    output logic        npu_complex_active_o,
    output logic [63:0] npu_matrix_complex_overlap_cycle_count_o,
    output logic [7:0]  npu_complex_opcode_o
);
`ifdef NPU_MATRIX_PE_TELEMETRY
    if(NPU_MATRIX_PHYSICAL_PE_COUNT==128)begin:g_matrix_pe_monitor
      npu_matrix_pe_activity_monitor u_monitor (
        .clk_i,.reset_n(reset_n_i),
        .window_i(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.g_outer_engine.u_multi_dtype_outer_engine.u_datapath.compute_window_active),
        .physical_step_i(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.g_outer_engine.u_multi_dtype_outer_engine.u_datapath.array_physical_step_active),
        .active_pe_i(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.g_outer_engine.u_multi_dtype_outer_engine.u_datapath.array_physical_active_pe_count),
        .parallel_mode_i(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.g_outer_engine.u_multi_dtype_outer_engine.u_datapath.use_parallel),
        .tile_mode_i(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.g_outer_engine.u_multi_dtype_outer_engine.g_parallel_group.u_execution.tile_active_o),
        .dtype_i(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.g_outer_engine.u_multi_dtype_outer_engine.u_datapath.array_config_dtype),
        .w4_i(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.g_outer_engine.u_multi_dtype_outer_engine.u_datapath.array_config_w4a8),
        .w6_i(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.g_outer_engine.u_multi_dtype_outer_engine.u_datapath.array_config_w6a8)
      );
    end
`endif
`ifdef NPU_TASK_COST_TELEMETRY
    for(genvar monitor_index=0;monitor_index<4;monitor_index++)begin:g_task_cost
      localparam integer ENGINE_ID=monitor_index+1;
      npu_task_cost_monitor #(.ENGINE(ENGINE_ID)) u_monitor(
        .clk_i,.reset_n(reset_n_i),.task_i(u_dut.u_npu.engine_task_req[monitor_index]),
        .task_ready_i(u_dut.u_npu.engine_task_ready[monitor_index]),
        .done_i(u_dut.u_npu.engine_task_done[monitor_index]),
        .done_ready_i(u_dut.u_npu.engine_done_ready[monitor_index]));
    end
`endif
    logic dma_active_q;
    logic matrix_active_q;
    logic complex_active_q;
    logic first_task_error_seen_q;
    logic npu_core_idle;
`ifdef NPU_SOC_QWEN25_MQR4_SMOKE
    logic [7:0] group_requant_previous_status_q;
`endif

    npu_rv64_soc_top #(
        .NPU_COMPLEX_ONLINE_LANES(NPU_COMPLEX_ONLINE_LANES),
    .NPU_MATRIX_PHYSICAL_PE_COUNT(NPU_MATRIX_PHYSICAL_PE_COUNT),
        .NPU_AXI_DATA_WIDTH(NPU_AXI_DATA_WIDTH),.SYSTEM_AXI_DATA_WIDTH(SYSTEM_AXI_DATA_WIDTH),
        .ENABLE_NPU_AXI(1'b1),
        .ENABLE_DDR_SIM(1'b1),
        .DDR_SIM_ENABLE_TIMING(1'b1),
        // A pipelined DDR/MIG read burst can return one 64-bit AXI beat per
        // core cycle after its first-word latency.
        .DDR_SIM_T_CCD(1),
        .NPU_MIF_READ_OUTSTANDING(NPU_MIF_READ_OUTSTANDING),
        .NPU_MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS(
            NPU_MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS),
        .INIT_ITCM(1'b1),
        .ITCM_INIT_FILE(
`ifdef NPU_SOC_QWEN25_MQR4_SMOKE
            MATRIX_ITCM_FILE),
`elsif NPU_SOC_QWEN25_STAGED
            "soc/sw/apps/qwen25_staged_token/build/qwen25_staged_token_itcm.mem"),
`elsif NPU_SOC_QWEN25_INTERACTIVE
            INTERACTIVE_ITCM_FILE),
`elsif NPU_SOC_QWEN25_FULL
            "soc/sw/apps/qwen25_static_full/build/qwen25_static_full_chat_itcm.mem"),
`elsif NPU_SOC_QWEN_PROFILE
            "soc/sw/apps/qwen3_chat/build_profile/qwen3_chat_itcm.mem"),
`else
            "soc/sw/apps/qwen3_chat/build/qwen3_chat_itcm.mem"),
`endif
        .INIT_DTCM(1'b1),
        .DTCM_INIT_FILE(
`ifdef NPU_SOC_QWEN25_MQR4_SMOKE
            MATRIX_DTCM_FILE)
`elsif NPU_SOC_QWEN25_STAGED
            "soc/sw/apps/qwen25_staged_token/build/qwen25_staged_token_dtcm.mem")
`elsif NPU_SOC_QWEN25_INTERACTIVE
            INTERACTIVE_DTCM_FILE)
`elsif NPU_SOC_QWEN25_FULL
            "soc/sw/apps/qwen25_static_full/build/qwen25_static_full_chat_dtcm.mem")
`elsif NPU_SOC_QWEN_PROFILE
            "soc/sw/apps/qwen3_chat/build_profile/qwen3_chat_dtcm.mem")
`else
            "soc/sw/apps/qwen3_chat/build/qwen3_chat_dtcm.mem")
`endif
    ) u_dut (
        .clk_i(clk_i),
        .reset_n_i(reset_n_i),
        .low_speed_clk_i(clk_i),
        .uart0_rxd_i(uart0_rxd_i),
        .uart0_txd_o(uart0_txd_o),
        .npu_accept_new_cmd_o(),
        .npu_core_idle_o(npu_core_idle),
        .npu_wdt_reset_req_o(),
        .npu_irq_o()
    );

    initial begin
        $display("SOC_DDR_MODEL enabled=1 timing=1 banks=8 row_bytes=8192 t_rcd=6 t_cl=6 t_rp=6 t_ccd=1");
    end
`ifdef NPU_SOC_COMPLEX_TRACE
    `include "npu_complex_l1_trace.svh"
`endif

    assign cpu_if_pc_o = u_dut.u_soc.u_core.u_ifu.u_ifu_ifetch.pc_o;
    assign npu_axi_ar_handshake_o = u_dut.dma_arvalid && u_dut.dma_arready;
    assign npu_axi_araddr_o = u_dut.dma_araddr;
    assign npu_axi_data_bytes_o=6'(NPU_AXI_DATA_WIDTH/8);
    assign soc_ddr_data_bytes_o=6'(SYSTEM_AXI_DATA_WIDTH/8);
    assign npu_axi_arsize_o=u_dut.dma_arsize;
    assign npu_axi_awsize_o=u_dut.dma_awsize;
    assign npu_axi_arlen_o = u_dut.dma_arlen;
    assign npu_axi_aw_handshake_o = u_dut.dma_awvalid && u_dut.dma_awready;
    assign npu_axi_awaddr_o = u_dut.dma_awaddr;
    assign npu_axi_awlen_o = u_dut.dma_awlen;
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
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_client0_request_count_q;
    assign npu_mif_program_request_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_client1_request_count_q;
    assign npu_mif_dma_owner_active_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_owner0_active_cycle_count_q;
    assign npu_mif_program_owner_active_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_owner1_active_cycle_count_q;
    assign npu_mif_dma_wait_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_client0_wait_cycle_count_q;
    assign npu_mif_program_wait_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_client1_wait_cycle_count_q;
    assign npu_mif_dma_valid_idle_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_dma_valid_idle_cycle_count_q;
    assign npu_mif_program_valid_idle_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_program_valid_idle_cycle_count_q;
    assign npu_mif_no_request_idle_cycle_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.mif_telemetry_no_request_idle_cycle_count_q;
    assign npu_program_rsp_ready_o =
        u_dut.u_npu.program_mem_rsp_ready;
    assign npu_program_rsp_valid_o =
        u_dut.u_npu.program_mem_rsp_valid;
    assign npu_control_rsp_ready_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.control_rsp_ready;
    assign npu_control_rsp_valid_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.control_rsp_valid;
    assign npu_descriptor_rsp_ready_o =
        u_dut.u_npu.descriptor_mem_rsp_ready;
    assign npu_descriptor_rsp_valid_o =
        u_dut.u_npu.descriptor_mem_rsp_valid;
    assign npu_program_fetch_state_o =
        {2'd0, u_dut.u_npu.u_program_sequencer.fetch_state_q};
    assign npu_program_error_status_o = u_dut.u_npu.program_error_status;
    assign npu_program_error_addr_o =
        u_dut.u_npu.mif_error_addr;
    assign npu_program_cursor_o = u_dut.u_npu.u_program_sequencer.cursor_q;
    assign npu_program_fetched_o =
        u_dut.u_npu.u_program_sequencer.fetched_count_q;
    assign npu_program_processed_o =
        u_dut.u_npu.u_program_sequencer.processed_count_q;
    assign npu_program_fetch_beats_remaining_o =
        {1'd0, u_dut.u_npu.u_program_sequencer.fetch_beats_remaining_q};
    assign npu_program_mif_responses_remaining_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.responses_remaining_q;
    assign npu_control_mif_responses_remaining_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_descriptor_mif_arbiter.responses_remaining_q;
    assign npu_descriptor_mif_responses_remaining_o = 12'd0;
    assign npu_control_mif_state_o =
        {2'd0, u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.owner_q,
         u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_control_mif_arbiter.active_q};
    assign npu_descriptor_mif_state_o =
        {2'd0, u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_descriptor_mif_arbiter.owner_q,
         u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.u_descriptor_mif_arbiter.active_q};
    assign npu_mif_response_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.read_rsp_count_q;
    assign npu_axi_read_beats_remaining_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.read_beats_remaining_q;
    assign npu_axi_read_count_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.read_count_q;
    assign npu_axi_read_issued_o =
        u_dut.u_npu.u_memory_path.u_mif_system_path.u_axi_mif_master.read_issued_q;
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
    assign npu_mif_dma_valid_idle_cycle_count_o = 64'd0;
    assign npu_mif_program_valid_idle_cycle_count_o = 64'd0;
    assign npu_mif_no_request_idle_cycle_count_o = 64'd0;
    assign npu_program_rsp_ready_o = 1'b0;
    assign npu_program_rsp_valid_o = 1'b0;
    assign npu_control_rsp_ready_o = 1'b0;
    assign npu_control_rsp_valid_o = 1'b0;
    assign npu_descriptor_rsp_ready_o = 1'b0;
    assign npu_descriptor_rsp_valid_o = 1'b0;
    assign npu_program_fetch_state_o = 4'd0;
    assign npu_program_error_status_o = 8'd0;
    assign npu_program_error_addr_o = 48'd0;
    assign npu_program_cursor_o = 48'd0;
    assign npu_program_fetched_o = 32'd0;
    assign npu_program_processed_o = 32'd0;
    assign npu_program_fetch_beats_remaining_o = 6'd0;
    assign npu_program_mif_responses_remaining_o = 12'd0;
    assign npu_control_mif_responses_remaining_o = 12'd0;
    assign npu_descriptor_mif_responses_remaining_o = 12'd0;
    assign npu_control_mif_state_o = 4'd0;
    assign npu_descriptor_mif_state_o = 4'd0;
    assign npu_mif_response_count_o = 2'd0;
    assign npu_axi_read_beats_remaining_o = 9'd0;
    assign npu_axi_read_count_o = 4'd0;
    assign npu_axi_read_issued_o = 4'd0;
`endif
    assign cpu_mcause_o = u_dut.u_soc.u_core.u_csr.mcause;
    assign cpu_clint_trap_assert_o = u_dut.u_soc.u_clint.int_assert_o;
    assign npu_irq_signal_o = u_dut.npu_irq_o;
    assign plic_irq_valid_o = u_dut.u_soc.clint_ext_int_req;
    assign npu_irq_mask_o = u_dut.u_npu.u_lsc.irq_mask_q;
    assign npu_irq_status_o = u_dut.u_npu.u_lsc.irq_status_q;
    assign cpu_instret_o = u_dut.u_soc.u_core.u_csr.minstret;
    assign npu_program_submitted_o = u_dut.u_npu.program_submitted_count;
    assign npu_program_completed_o = u_dut.u_npu.program_completed_count;
    assign npu_program_state_o = {4'd0, u_dut.u_npu.u_program_sequencer.state_q};
    assign npu_program_buffer_count_o =
        u_dut.u_npu.u_program_sequencer.buffer_count_q;
    assign npu_program_skip_remaining_o =
        u_dut.u_npu.u_program_sequencer.skip_remaining_q;
    assign npu_program_fast_skip_target_o =
        u_dut.u_npu.u_program_sequencer.fast_skip_target_q;
    assign npu_program_position_o = u_dut.u_npu.program_position;
    assign npu_program_valid_tokens_o = u_dut.u_npu.program_valid_tokens;
    assign npu_program_loaded_guard_o =
        u_dut.u_npu.u_program_sequencer.loaded_command_is_guard;
    assign npu_program_loaded_guard_take_o =
        u_dut.u_npu.u_program_sequencer.loaded_guard_take;
    assign npu_program_loaded_guard_skip_o =
        u_dut.u_npu.u_program_sequencer.loaded_guard_skip_count;
    assign npu_program_loaded_guard_compare_o =
        u_dut.u_npu.u_program_sequencer.command_read_q[31:0];
    assign npu_program_patch_pending_o =
        u_dut.u_npu.u_program_sequencer.patch_pending_q;
    assign npu_program_patch_target_o =
        u_dut.u_npu.u_program_sequencer.patch_target_q;
    assign npu_program_patch_length_invalid_o =
        u_dut.u_npu.u_program_sequencer.patch_valid_length_invalid;
    assign npu_program_outstanding_o =
        8'(u_dut.u_npu.u_program_sequencer.outstanding_q);
    assign npu_task_occupancy_o = 8'(u_dut.u_npu.task_occupancy);
    assign npu_completion_valid_o = u_dut.u_npu.completion_valid;
    assign npu_completion_ready_o = u_dut.u_npu.program_completion_ready;
    assign npu_task_ack_valid_o = u_dut.u_npu.program_task_ack_valid;
    assign npu_task_ack_ready_o = u_dut.u_npu.task_ack_ready;
    assign npu_task_ack_id_o = u_dut.u_npu.program_task_ack_command_id;
    assign npu_completion_id_o = u_dut.u_npu.completion_command_id;
    assign npu_group_requant_state_o =
        u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.u_group_requant_controller.control_q.state_q;
    assign npu_group_requant_phase_o =
        u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.u_group_requant_controller.desc_phase;
    assign npu_complex_active_o = complex_active_q ||
        (u_dut.u_npu.complex_task_valid && u_dut.u_npu.complex_task_ready);
    assign npu_dma_active_o = dma_active_q ||
        (u_dut.u_npu.dma_task_valid && u_dut.u_npu.dma_task_ready);
    assign npu_dma_ctrl_state_o = u_dut.u_npu.u_engine_cluster.u_dma_engine.native_active ?
        (5'd31) : u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_state;
    assign npu_dma_ctrl_opcode_o = u_dut.u_npu.u_engine_cluster.u_dma_engine.native_active ?
        (u_dut.u_npu.u_engine_cluster.u_dma_engine.opcode_q) : u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_opcode;
    assign npu_dma_src_space_o = u_dut.u_npu.u_engine_cluster.u_dma_engine.native_active ?
        (u_dut.u_npu.u_engine_cluster.u_dma_engine.src_l1_q ? 8'd0 : 8'd1) : u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_src_space;
    assign npu_dma_dst_space_o = u_dut.u_npu.u_engine_cluster.u_dma_engine.native_active ?
        (u_dut.u_npu.u_engine_cluster.u_dma_engine.dst_l1_q ? 8'd0 : 8'd1) : u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_dst_space;
    assign npu_matrix_active_o = matrix_active_q ||
        (u_dut.u_npu.matrix_task_valid && u_dut.u_npu.matrix_task_ready);
    assign npu_complex_opcode_o =
        u_dut.u_npu.u_engine_cluster.u_complex_engine.task_router_rsp.opcode_route_q;
    always_ff @(posedge clk_i or negedge reset_n_i) begin
        if (!reset_n_i) begin
            first_task_error_seen_q <= 1'b0;
`ifdef NPU_SOC_QWEN25_MQR4_SMOKE
            group_requant_previous_status_q <= npu_rtl_pkg::NPU_STATUS_SUCCESS;
`endif
            npu_command_accept_count_o <= 64'd0;
            npu_dma_done_count_o <= 64'd0;
            npu_matrix_done_count_o <= 64'd0;
            npu_complex_done_count_o <= 64'd0;
            npu_dma_active_cycle_count_o <= 64'd0;
            npu_matrix_active_cycle_count_o <= 64'd0;
            npu_complex_active_cycle_count_o <= 64'd0;
            npu_matrix_complex_overlap_cycle_count_o <= 64'd0;
            npu_complex_requant_cycle_count_o <= 64'd0;
            npu_complex_fp32_requant_cycle_count_o <= 64'd0;
            npu_complex_norm_cycle_count_o <= 64'd0;
            npu_complex_dynamic_a8_cycle_count_o <= 64'd0;
            npu_complex_fp32_scale_cycle_count_o <= 64'd0;
            npu_complex_other_cycle_count_o <= 64'd0;
            npu_any_active_cycle_count_o <= 64'd0;
            npu_session_active_cycle_count_o <= 64'd0;
            npu_axi_read_request_count_o <= 64'd0;
            npu_axi_read_beat_count_o <= 64'd0;
            npu_axi_write_request_count_o <= 64'd0;
            npu_axi_write_beat_count_o <= 64'd0;
            npu_axi_read_write_overlap_cycle_count_o <= 64'd0;
            soc_ddr_read_beat_count_o <= 64'd0;
            soc_ddr_write_beat_count_o <= 64'd0;
            soc_ddr_read_write_overlap_cycle_count_o <= 64'd0;
            npu_matrix_pe_issue_count_o <= 64'd0;
            npu_matrix_compute_window_cycle_count_o <= 64'd0;
            npu_matrix_active_step_cycle_count_o <= 64'd0;
            npu_matrix_active_pe_slot_count_o <= 64'd0;
            npu_matrix_available_pe_slot_count_o <= 64'd0;
            npu_dma_matrix_overlap_cycle_count_o <= 64'd0;
            npu_matrix_panel_stall_cycle_count_o <= 64'd0;
            npu_matrix_l1_stall_count_o <= 64'd0;
            npu_complex_l1_stall_count_o <= 64'd0;
            npu_dma_l1_stall_count_o <= 64'd0;
            dma_active_q <= 1'b0;
            matrix_active_q <= 1'b0;
            complex_active_q <= 1'b0;
        end else begin
            if (u_dut.u_npu.mif_error_valid) begin
                $display("SOC_NPU_MIF_FAULT status=%0d addr=%012x req_valid=%0d req_addr=%012x base=%012x limit=%012x program=%0d/%012x control=%0d/%012x descriptor=%0d/%012x dma=%0d/%012x dma_state=%0d dma_opcode=%0d src_space=%0d dst_space=%0d",
                         u_dut.u_npu.mif_error_status,
                         u_dut.u_npu.mif_error_addr,
                         u_dut.u_npu.u_memory_path.u_mif_system_path.master_req_valid,
                         u_dut.u_npu.u_memory_path.u_mif_system_path.master_req_addr,
                         u_dut.u_npu.m_axi_addr_base,
                         u_dut.u_npu.m_axi_addr_limit,
                         u_dut.u_npu.program_mem_req_valid,
                         u_dut.u_npu.program_mem_req_addr,
                         u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.control_req_valid,
                         u_dut.u_npu.u_memory_path.u_mif_system_path.u_request_arbiter.control_req_addr,
                         u_dut.u_npu.descriptor_mem_req_valid,
                         u_dut.u_npu.descriptor_mem_req_addr,
                         u_dut.u_npu.dma_mem_req_valid,
                         u_dut.u_npu.dma_mem_req_addr,
                         u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_state,
                         u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_opcode,
                         u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_src_space,
                         u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_dst_space);
                if (u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_opcode == 8'd40) begin
                    $display("SOC_NPU_GATHER_DIAG src_base=%012x index_base=%012x index_addr=%06x index_data=%016x block_index=%0d block_bytes=%0d gather_multiplicand=%012x gather_multiplier=%04x gather_accum=%012x current_src=%012x dst_base=%06x",
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.u_datapath.src_base,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.u_datapath.index_base,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_gather_index_addr,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_gather_index_data,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.u_datapath.gather_block_index_q,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.u_datapath.segment_bytes,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.u_datapath.gather_mul_multiplicand_q,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.u_datapath.gather_mul_multiplier_q,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.u_datapath.gather_mul_accum_q,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.dp_current_src_addr,
                             u_dut.u_npu.u_engine_cluster.u_dma_engine.u_legacy.u_datapath.dst_base[20:0]);
                end
            end
`ifdef NPU_SOC_QWEN25_MQR4_SMOKE
            if (u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                    u_group_requant_controller.control_q.state_q == 0)
                group_requant_previous_status_q <= npu_rtl_pkg::NPU_STATUS_SUCCESS;
            else begin
                if (group_requant_previous_status_q ==
                        npu_rtl_pkg::NPU_STATUS_SUCCESS &&
                    u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                        u_group_requant_controller.control_q.status_q !=
                            npu_rtl_pkg::NPU_STATUS_SUCCESS)
                    $display("SOC_QWEN25_GROUP_REQUANT_ENGINE_ERROR state=%0d phase=%0d",
                             u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                                 u_group_requant_controller.control_q.state_q,
                             u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                                 u_group_requant_controller.desc_phase);
                group_requant_previous_status_q <=
                    u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                        u_group_requant_controller.control_q.status_q;
            end
`endif
            if (u_dut.u_npu.cmd_accepted)
                npu_command_accept_count_o <=
                    npu_command_accept_count_o + 1'b1;
            if (u_dut.u_npu.dma_done_valid &&
                u_dut.u_npu.dma_done_ready)
                npu_dma_done_count_o <= npu_dma_done_count_o + 1'b1;
            if (u_dut.u_npu.matrix_done_valid && u_dut.u_npu.matrix_done_ready)
                npu_matrix_done_count_o <= npu_matrix_done_count_o + 1'b1;
            // 逐拍统计真实 PE 事件；外层任务包含多个 Direct 子任务，完成时读取
            // 子任务局部计数会漏记或重复计数。contract=3 包含首末包之间的FIFO空泡。
            if (u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                    g_outer_engine.u_multi_dtype_outer_engine.u_datapath.compute_window_active) begin
                npu_matrix_compute_window_cycle_count_o <= npu_matrix_compute_window_cycle_count_o + 1'b1;
                npu_matrix_available_pe_slot_count_o <= npu_matrix_available_pe_slot_count_o +
                    64'(NPU_MATRIX_PHYSICAL_PE_COUNT);
            end
            if (u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                    g_outer_engine.u_multi_dtype_outer_engine.u_datapath.direct_step_accept ||
                (u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                    g_outer_engine.u_multi_dtype_outer_engine.u_datapath.use_parallel &&
                 u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                    g_outer_engine.u_multi_dtype_outer_engine.u_datapath.parallel_i.valid &&
                 u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                    g_outer_engine.u_multi_dtype_outer_engine.u_datapath.parallel_ready_o))
                npu_matrix_active_step_cycle_count_o <= npu_matrix_active_step_cycle_count_o + 1'b1;
            if (u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                    g_outer_engine.u_multi_dtype_outer_engine.u_datapath.array_physical_step_active)
                npu_matrix_active_pe_slot_count_o <= npu_matrix_active_pe_slot_count_o +
                    64'(u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.u_matrix_engine.
                    g_outer_engine.u_multi_dtype_outer_engine.u_datapath.array_physical_active_pe_count);
            if (u_dut.u_npu.complex_done_valid &&
                u_dut.u_npu.complex_done_ready)
                npu_complex_done_count_o <= npu_complex_done_count_o + 1'b1;
            if (u_dut.u_npu.completion_valid &&
                u_dut.u_npu.program_completion_ready &&
                !first_task_error_seen_q &&
                u_dut.u_npu.completion_status !=
                    npu_rtl_pkg::NPU_STATUS_SUCCESS) begin
                first_task_error_seen_q <= 1'b1;
                $display("SOC_NPU_FIRST_TASK_ERROR id=%0d engine=%0d opcode=%0d status=%0d fault=%012x progress=%0d",
                         u_dut.u_npu.completion_command_id,
                         u_dut.u_npu.completion_engine,
                         u_dut.u_npu.completion_opcode,
                         u_dut.u_npu.completion_status,
                         u_dut.u_npu.completion_fault_addr,
                         u_dut.u_npu.u_task_scheduler.completion_progress_o);
            end

            if (dma_active_q ||
                (u_dut.u_npu.dma_task_valid && u_dut.u_npu.dma_task_ready))
                npu_dma_active_cycle_count_o <=
                    npu_dma_active_cycle_count_o + 1'b1;
            if (matrix_active_q ||
                (u_dut.u_npu.matrix_task_valid && u_dut.u_npu.matrix_task_ready))
                npu_matrix_active_cycle_count_o <=
                    npu_matrix_active_cycle_count_o + 1'b1;
            if ((dma_active_q ||
                 (u_dut.u_npu.dma_task_valid && u_dut.u_npu.dma_task_ready)) &&
                (matrix_active_q ||
                 (u_dut.u_npu.matrix_task_valid && u_dut.u_npu.matrix_task_ready)))
                npu_dma_matrix_overlap_cycle_count_o <=
                    npu_dma_matrix_overlap_cycle_count_o + 1'b1;
            /* A short Complex operation may accept and complete in one
             * cycle.  Count its execution cycle at acceptance as well as
             * the cycles held in complex_active_q; otherwise telemetry
             * reports zero work for one-cycle REQUANT/ROPE helpers. */
            if (complex_active_q ||
                (u_dut.u_npu.complex_task_valid &&
                 u_dut.u_npu.complex_task_ready)) begin
                npu_complex_active_cycle_count_o <=
                    npu_complex_active_cycle_count_o + 1'b1;
                case (u_dut.u_npu.u_engine_cluster.u_complex_engine.task_router_rsp.opcode_route_q)
                    npu_rtl_pkg::NPU_OPCODE_REQUANTIZE_I:
                        npu_complex_requant_cycle_count_o <=
                            npu_complex_requant_cycle_count_o + 1'b1;
                    npu_rtl_pkg::NPU_OPCODE_FP32_REQUANT_I:
                        npu_complex_fp32_requant_cycle_count_o <=
                            npu_complex_fp32_requant_cycle_count_o + 1'b1;
                    npu_rtl_pkg::NPU_OPCODE_VNORM_I:
                        npu_complex_norm_cycle_count_o <=
                            npu_complex_norm_cycle_count_o + 1'b1;
                    npu_rtl_pkg::NPU_OPCODE_DYNAMIC_A8_I:
                        npu_complex_dynamic_a8_cycle_count_o <=
                            npu_complex_dynamic_a8_cycle_count_o + 1'b1;
                    npu_rtl_pkg::NPU_OPCODE_FP32_MAC_I,
                    npu_rtl_pkg::NPU_OPCODE_FP32_MUL_SCALE_I:
                        npu_complex_fp32_scale_cycle_count_o <=
                            npu_complex_fp32_scale_cycle_count_o + 1'b1;
                    default:
                        npu_complex_other_cycle_count_o <=
                            npu_complex_other_cycle_count_o + 1'b1;
                endcase
            end
            if (npu_matrix_active_o && npu_complex_active_o)
                npu_matrix_complex_overlap_cycle_count_o <=
                    npu_matrix_complex_overlap_cycle_count_o + 1'b1;
            if (dma_active_q || matrix_active_q || complex_active_q ||
                (u_dut.u_npu.dma_task_valid && u_dut.u_npu.dma_task_ready) ||
                (u_dut.u_npu.matrix_task_valid && u_dut.u_npu.matrix_task_ready) ||
                (u_dut.u_npu.complex_task_valid && u_dut.u_npu.complex_task_ready))
                npu_any_active_cycle_count_o <=
                    npu_any_active_cycle_count_o + 1'b1;
            if (!npu_core_idle)
                npu_session_active_cycle_count_o <=
                    npu_session_active_cycle_count_o + 1'b1;

            case ({u_dut.u_npu.dma_task_valid && u_dut.u_npu.dma_task_ready,
                   u_dut.u_npu.dma_done_valid && u_dut.u_npu.dma_done_ready})
                2'b10: dma_active_q <= 1'b1;
                2'b01: dma_active_q <= 1'b0;
                default: dma_active_q <= dma_active_q;
            endcase
            case ({u_dut.u_npu.matrix_task_valid &&
                   u_dut.u_npu.matrix_task_ready,
                   u_dut.u_npu.matrix_done_valid &&
                   u_dut.u_npu.matrix_done_ready})
                2'b10: matrix_active_q <= 1'b1;
                2'b01: matrix_active_q <= 1'b0;
                default: matrix_active_q <= matrix_active_q;
            endcase
            case ({u_dut.u_npu.complex_task_valid &&
                   u_dut.u_npu.complex_task_ready,
                   u_dut.u_npu.complex_done_valid &&
                   u_dut.u_npu.complex_done_ready})
                2'b10: complex_active_q <= 1'b1;
                2'b01: complex_active_q <= 1'b0;
                default: complex_active_q <= complex_active_q;
            endcase

            if (u_dut.dma_arvalid && u_dut.dma_arready)
                npu_axi_read_request_count_o <=
                    npu_axi_read_request_count_o + 1'b1;
            if (u_dut.dma_rvalid && u_dut.dma_rready)
                npu_axi_read_beat_count_o <= npu_axi_read_beat_count_o + 1'b1;
            if (u_dut.dma_awvalid && u_dut.dma_awready)
                npu_axi_write_request_count_o <=
                    npu_axi_write_request_count_o + 1'b1;
            if (u_dut.dma_wvalid && u_dut.dma_wready)
                npu_axi_write_beat_count_o <=
                    npu_axi_write_beat_count_o + 1'b1;
            if (u_dut.dma_rvalid && u_dut.dma_rready &&
                u_dut.dma_wvalid && u_dut.dma_wready)
                npu_axi_read_write_overlap_cycle_count_o <=
                    npu_axi_read_write_overlap_cycle_count_o + 1'b1;
            if (u_dut.u_memory_fabric.gen_ddr_sim_target.
                    u_ddr_sim_axi_controller.S_AXI_RVALID &&
                u_dut.u_memory_fabric.gen_ddr_sim_target.
                    u_ddr_sim_axi_controller.S_AXI_RREADY)
                soc_ddr_read_beat_count_o <=
                    soc_ddr_read_beat_count_o + 1'b1;
            if (u_dut.u_memory_fabric.gen_ddr_sim_target.
                    u_ddr_sim_axi_controller.S_AXI_WVALID &&
                u_dut.u_memory_fabric.gen_ddr_sim_target.
                    u_ddr_sim_axi_controller.S_AXI_WREADY)
                soc_ddr_write_beat_count_o <=
                    soc_ddr_write_beat_count_o + 1'b1;
            if (u_dut.u_memory_fabric.gen_ddr_sim_target.
                    u_ddr_sim_axi_controller.S_AXI_RVALID &&
                u_dut.u_memory_fabric.gen_ddr_sim_target.
                    u_ddr_sim_axi_controller.S_AXI_RREADY &&
                u_dut.u_memory_fabric.gen_ddr_sim_target.
                    u_ddr_sim_axi_controller.S_AXI_WVALID &&
                u_dut.u_memory_fabric.gen_ddr_sim_target.
                    u_ddr_sim_axi_controller.S_AXI_WREADY)
                soc_ddr_read_write_overlap_cycle_count_o <=
                    soc_ddr_read_write_overlap_cycle_count_o + 1'b1;
            if (u_dut.u_npu.u_engine_cluster.u_matrix_vector_engine.matrix_pe_issue)
                npu_matrix_pe_issue_count_o <=
                    npu_matrix_pe_issue_count_o + 1'b1;
            if (u_dut.u_npu.u_engine_cluster.mv_panel_req_valid &&
                !u_dut.u_npu.u_engine_cluster.mv_panel_req_ready)
                npu_matrix_panel_stall_cycle_count_o <=
                    npu_matrix_panel_stall_cycle_count_o + 1'b1;
            case (u_dut.u_npu.u_engine_cluster.mv_l1_req_valid &
                  ~u_dut.u_npu.u_engine_cluster.mv_l1_req_ready)
                2'b01, 2'b10:
                    npu_matrix_l1_stall_count_o <=
                        npu_matrix_l1_stall_count_o + 64'd1;
                2'b11:
                    npu_matrix_l1_stall_count_o <=
                        npu_matrix_l1_stall_count_o + 64'd2;
                default:
                    npu_matrix_l1_stall_count_o <=
                        npu_matrix_l1_stall_count_o;
            endcase
            if (u_dut.u_npu.u_engine_cluster.complex_l1_req_valid &&
                !u_dut.u_npu.u_engine_cluster.complex_l1_req_ready)
                npu_complex_l1_stall_count_o <=
                    npu_complex_l1_stall_count_o + 1'b1;
            if (u_dut.u_npu.u_engine_cluster.dma_l1_req_valid &&
                !u_dut.u_npu.u_engine_cluster.dma_l1_req_ready)
                npu_dma_l1_stall_count_o <=
                    npu_dma_l1_stall_count_o + 1'b1;
        end
    end
endmodule
