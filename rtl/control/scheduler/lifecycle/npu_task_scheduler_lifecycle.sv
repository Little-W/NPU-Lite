// 任务槽生命周期、引擎接收完成、通知保留与 abort 优先级。握手及事务优先级保持原设计。
module npu_task_scheduler_lifecycle #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned EVENT_COUNT = 255,
  localparam int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  localparam int unsigned TASK_COUNT_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS + 1),
  localparam int unsigned EVENT_ADDR_W =
    (EVENT_COUNT <= 1) ? 1 : $clog2(EVENT_COUNT)
) (
  input logic clk_i, input logic reset_n,
  input npu_task_scheduler_partition_pkg::scheduler_lifecycle_req_t req_i,
  output npu_task_scheduler_partition_pkg::scheduler_lifecycle_rsp_t rsp_o,
  input logic [TASK_IDX_W-1:0] ack_select ,
  input logic [TASK_SLOTS-1:0] cmd_admit_predecessor_mask_q ,
  input logic [TASK_IDX_W-1:0] cmd_admit_slot_q ,
  input logic [TASK_IDX_W-1:0] completion_select ,
  input logic [TASK_IDX_W-1:0] control_exec_slot_q ,
  input logic [TASK_IDX_W-1:0] control_rearm_eval_slot_q ,
  input logic [TASK_IDX_W-1:0] control_rearm_range_eval_slot_q ,
  input logic [TASK_IDX_W-1:0] ctl_ack_slot_q ,
  input logic [TASK_SLOTS-1:0] decode_eligible_mask ,
  input logic [TASK_IDX_W-1:0] decode_scan_winner_slot ,
  input logic [TASK_IDX_W-1:0] event_publish_select ,
  input logic  order_blocked [TASK_SLOTS],
  input logic [TASK_SLOTS-1:0] released_slots_d ,
  input logic [TASK_IDX_W-1:0] task_age_rank_q [TASK_SLOTS],
  output logic [TASK_IDX_W-1:0] completion_hold_slot_q ,
  output logic [TASK_IDX_W-1:0] complex_active_slot_q ,
  output logic [TASK_IDX_W-1:0] decode_pending_slot_q ,
  output logic [TASK_IDX_W-1:0] decode_scan_best_slot_q ,
  output logic [TASK_SLOTS-1:0] decode_scan_mask_q ,
  output logic [TASK_IDX_W-1:0] decode_scan_slot_q ,
  output logic [TASK_IDX_W-1:0] dma_active_slot_q ,
  output logic [TASK_IDX_W-1:0] event_publish_pending_slot_q ,
  output logic [TASK_IDX_W-1:0] matrix_active_slot_q [MATRIX_ACTIVE_ENTRIES],
  output logic [MATRIX_ACTIVE_ENTRIES-1:0] matrix_active_valid_q ,
  output logic [11:0] task_command_id_q [TASK_SLOTS],
  output logic  task_completion_reserved_q [TASK_SLOTS],
  output logic [7:0] task_control_window_q [TASK_SLOTS],
  output logic [3:0] task_engine_q [TASK_SLOTS],
  output logic [2:0] task_error_stage_q [TASK_SLOTS],
  output logic  task_event_published_q [TASK_SLOTS],
  output logic [4:0] task_header_flags_q [TASK_SLOTS],
  output logic  task_notify_q [TASK_SLOTS],
  output logic [7:0] task_opcode_q [TASK_SLOTS],
  output logic [TASK_SLOTS-1:0] task_predecessor_mask_q [TASK_SLOTS],
  output logic [11:0] task_signal_q [TASK_SLOTS],
  output logic [3:0] task_state_q [TASK_SLOTS],
  output logic [11:0] task_wait0_q [TASK_SLOTS],
  output logic [11:0] task_wait1_q [TASK_SLOTS],
  output logic [TASK_IDX_W-1:0] vector_active_slot_q ,
  output logic [TASK_IDX_W-1:0] wait_scan_slot_q
);
  import npu_rtl_pkg::*;
  import npu_task_scheduler_pkg::*;
  import npu_task_scheduler_partition_pkg::*;
  localparam int unsigned MATRIX_ACTIVE_ENTRIES = 2;
  localparam int unsigned TASK_RESULT_W = 116;
  localparam int unsigned TASK_RESULT_STATUS_LSB = 112;
  localparam int unsigned TASK_RESULT_FAULT_MSB = 111;
  localparam int unsigned DMA_DISPATCH_DESC_W = 1512;
  localparam int unsigned MATRIX_DISPATCH_DESC_W = 2048;
  localparam int unsigned VECTOR_DISPATCH_DESC_W = 1128;
  localparam int unsigned COMPLEX_DISPATCH_DESC_W = 2048;
  logic  abort_i ;
  logic  axi_ctl_rsp_ready_i ;
  logic  cmd_accept ;
  logic  cmd_accept_static_valid ;
  logic [127:0] cmd_admit_cmd_q ;
  logic [11:0] cmd_admit_command_id_q ;
  logic [3:0] cmd_admit_engine_q ;
  logic  cmd_admit_external_desc_q ;
  logic [4:0] cmd_admit_header_flags_q ;
  logic  cmd_admit_is_inline_rearm_q ;
  logic [7:0] cmd_admit_opcode_q ;
  logic [11:0] cmd_admit_signal_resolved ;
  logic [11:0] cmd_admit_wait0_resolved ;
  logic [11:0] cmd_admit_wait1_resolved ;
  logic  cmd_capture ;
  logic  cmd_id_lookup_ready_o ;
  logic  cmd_id_lookup_rsp_valid_o ;
  logic  cmd_id_lookup_valid_i ;
  logic  completion_found ;
  logic  completion_hold_valid_q ;
  logic  completion_ready_i ;
  logic  complex_active_q ;
  logic [11:0] complex_dispatch_command_id_q ;
  logic [7:0] complex_dispatch_opcode_q ;
  logic [TASK_IDX_W-1:0] complex_dispatch_slot_q ;
  logic  complex_dispatch_valid_q ;
  logic  complex_done_fire ;
  logic [3:0] complex_result_status ;
  logic  complex_task_fire ;
  logic  control_exec_task_valid ;
  logic [11:0] control_rearm_eval_command_id_q ;
  logic  control_rearm_eval_success ;
  logic  control_rearm_eval_valid_q ;
  logic [11:0] control_rearm_range_eval_command_id_q ;
  logic [7:0] control_rearm_range_eval_id_q ;
  logic [7:0] control_rearm_range_last_q ;
  logic  control_rearm_range_rsp ;
  logic  control_rearm_range_success ;
  logic  ctl_ack_release_q ;
  logic  ctl_rsp_valid_q ;
  logic  decode_build_phase_q ;
  logic  decode_desc_capture_phase_q ;
  logic [127:0] decode_pending_cmd_q ;
  logic [11:0] decode_pending_command_id_q ;
  logic [3:0] decode_pending_engine_q ;
  logic [7:0] decode_pending_opcode_q ;
  logic decode_candidate_capture;
  logic  decode_pending_task_valid ;
  logic  decode_pending_valid_q ;
  logic  decode_scan_active_q ;
  logic  decode_scan_best_eligible ;
  logic  decode_scan_best_valid_q ;
  logic  decode_scan_current_eligible ;
  logic [3:0] decode_scan_winner_engine ;
  logic  decode_scan_winner_live_valid ;
  logic [127:0] dispatch_decode_cmd_q ;
  logic  dispatch_decode_external_q ;
  logic  dma_active_q ;
  logic [11:0] dma_dispatch_command_id_q ;
  logic [7:0] dma_dispatch_opcode_q ;
  logic [TASK_IDX_W-1:0] dma_dispatch_slot_q ;
  logic  dma_dispatch_valid_q ;
  logic  dma_done_fire ;
  logic [3:0] dma_result_status ;
  logic  dma_task_fire ;
  logic  event_publish_found ;
  logic  event_publish_pending_valid_q ;
  logic  event_read0_valid ;
  logic  event_write_publish_grant ;
  logic  event_write_rearm_grant ;
  logic  lookup_busy_comb ;
  logic  lookup_busy_q ;
  logic  matrix_active_alloc_index ;
  logic [11:0] matrix_dispatch_command_id_q ;
  logic [7:0] matrix_dispatch_opcode_q ;
  logic [TASK_IDX_W-1:0] matrix_dispatch_slot_q ;
  logic  matrix_dispatch_valid_q ;
  logic  matrix_done_fire ;
  logic  matrix_done_match_index ;
  logic  matrix_done_unique_match ;
  logic [3:0] matrix_result_status ;
  logic  matrix_task_fire ;
  logic [TASK_SLOTS-1:0] released_slots_q ;
  logic  task_ack_ready_o ;
  logic  task_ack_valid_i ;
  logic  task_external_desc_q [TASK_SLOTS];
// 历史 testbench 的状态镜像；硬件状态由 error stage/result RAM 推导。
`ifndef SYNTHESIS
  logic [7:0] task_status_q [TASK_SLOTS];
`endif
  logic  vector_active_q ;
  logic [11:0] vector_dispatch_command_id_q ;
  logic [7:0] vector_dispatch_opcode_q ;
  logic [TASK_IDX_W-1:0] vector_dispatch_slot_q ;
  logic  vector_dispatch_valid_q ;
  logic  vector_done_fire ;
  logic [3:0] vector_result_status ;
  logic  vector_task_fire ;
  logic [11:0] wait_eval_command_id_q ;
  logic  wait_eval_dependency_failed_q ;
  logic  wait_eval_dependency_success_q ;
  logic  wait_eval_join_any_q ;
  logic [TASK_IDX_W-1:0] wait_eval_slot_q ;
  logic  wait_eval_valid_q ;
  logic [11:0] wait_eval_wait0_ref_q ;
  logic [11:0] wait_eval_wait1_ref_q ;
  assign abort_i=req_i.abort_i;
  assign axi_ctl_rsp_ready_i=req_i.axi_ctl_rsp_ready_i;
  assign cmd_accept=req_i.cmd_accept;
  assign cmd_accept_static_valid=req_i.cmd_accept_static_valid;
  assign cmd_admit_cmd_q=req_i.cmd_admit_cmd_q;
  assign cmd_admit_command_id_q=req_i.cmd_admit_command_id_q;
  assign cmd_admit_engine_q=req_i.cmd_admit_engine_q;
  assign cmd_admit_external_desc_q=req_i.cmd_admit_external_desc_q;
  assign cmd_admit_header_flags_q=req_i.cmd_admit_header_flags_q;
  assign cmd_admit_is_inline_rearm_q=req_i.cmd_admit_is_inline_rearm_q;
  assign cmd_admit_opcode_q=req_i.cmd_admit_opcode_q;
  assign cmd_admit_signal_resolved=req_i.cmd_admit_signal_resolved;
  assign cmd_admit_wait0_resolved=req_i.cmd_admit_wait0_resolved;
  assign cmd_admit_wait1_resolved=req_i.cmd_admit_wait1_resolved;
  assign cmd_capture=req_i.cmd_capture;
  assign cmd_id_lookup_ready_o=req_i.cmd_id_lookup_ready_o;
  assign cmd_id_lookup_valid_i=req_i.cmd_id_lookup_valid_i;
  assign completion_found=req_i.completion_found;
  assign completion_ready_i=req_i.completion_ready_i;
  assign complex_done_fire=req_i.complex_done_fire;
  assign complex_result_status=req_i.complex_result_status;
  assign complex_task_fire=req_i.complex_task_fire;
  assign control_exec_task_valid=req_i.control_exec_task_valid;
  assign control_rearm_eval_command_id_q=req_i.control_rearm_eval_command_id_q;
  assign control_rearm_eval_success=req_i.control_rearm_eval_success;
  assign control_rearm_eval_valid_q=req_i.control_rearm_eval_valid_q;
  assign control_rearm_range_eval_command_id_q=req_i.control_rearm_range_eval_command_id_q;
  assign control_rearm_range_eval_id_q=req_i.control_rearm_range_eval_id_q;
  assign control_rearm_range_last_q=req_i.control_rearm_range_last_q;
  assign control_rearm_range_rsp=req_i.control_rearm_range_rsp;
  assign control_rearm_range_success=req_i.control_rearm_range_success;
  assign ctl_ack_release_q=req_i.ctl_ack_release_q;
  assign ctl_rsp_valid_q=req_i.ctl_rsp_valid_q;
  assign decode_pending_cmd_q=req_i.decode_pending_cmd_q;
  assign decode_pending_task_valid=req_i.decode_pending_task_valid;
  assign decode_scan_best_eligible=req_i.decode_scan_best_eligible;
  assign decode_scan_current_eligible=req_i.decode_scan_current_eligible;
  assign decode_scan_winner_engine=req_i.decode_scan_winner_engine;
  assign decode_scan_winner_live_valid=req_i.decode_scan_winner_live_valid;
  assign dma_done_fire=req_i.dma_done_fire;
  assign dma_result_status=req_i.dma_result_status;
  assign dma_task_fire=req_i.dma_task_fire;
  assign event_publish_found=req_i.event_publish_found;
  assign event_read0_valid=req_i.event_read0_valid;
  assign event_write_publish_grant=req_i.event_write_publish_grant;
  assign event_write_rearm_grant=req_i.event_write_rearm_grant;
  assign lookup_busy_comb=req_i.lookup_busy_comb;
  assign matrix_active_alloc_index=req_i.matrix_active_alloc_index;
  assign matrix_done_fire=req_i.matrix_done_fire;
  assign matrix_done_match_index=req_i.matrix_done_match_index;
  assign matrix_done_unique_match=req_i.matrix_done_unique_match;
  assign matrix_result_status=req_i.matrix_result_status;
  assign matrix_task_fire=req_i.matrix_task_fire;
  assign task_ack_ready_o=req_i.task_ack_ready_o;
  assign task_ack_valid_i=req_i.task_ack_valid_i;
  assign vector_done_fire=req_i.vector_done_fire;
  assign vector_result_status=req_i.vector_result_status;
  assign vector_task_fire=req_i.vector_task_fire;
  assign wait_eval_dependency_failed_q=req_i.wait_eval_dependency_failed_q;
  assign wait_eval_dependency_success_q=req_i.wait_eval_dependency_success_q;
  // 候选 payload 只在扫描完成且任务仍可派发时写入，valid 负责复位/abort 失效。
  // 将无复位的数据寄存器与异步复位控制分离，避免综合生成混合 set/reset 优先级。
  // reset_n 门控保留原过程在复位期间不更新 payload 的行为，不增加流水延迟。
  assign decode_candidate_capture = !decode_pending_valid_q && !abort_i &&
    decode_scan_winner_live_valid &&
    ((!decode_scan_active_q && (TASK_SLOTS == 1)) ||
     (decode_scan_active_q &&
      (decode_scan_slot_q == TASK_IDX_W'(TASK_SLOTS - 1))));
  always_ff @(posedge clk_i) begin
    if (reset_n && decode_candidate_capture) begin
      decode_pending_engine_q <= decode_scan_winner_engine;
      decode_pending_slot_q <= decode_scan_winner_slot;
      decode_pending_opcode_q <= task_opcode_q[decode_scan_winner_slot];
      decode_pending_command_id_q <= task_command_id_q[decode_scan_winner_slot];
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      dma_active_q               <= 1'b0;
      matrix_active_valid_q      <= '0;
      vector_active_q            <= 1'b0;
      complex_active_q           <= 1'b0;
      dma_active_slot_q          <= '0;
      vector_active_slot_q       <= '0;
      complex_active_slot_q      <= '0;
      for (int unsigned entry = 0;
           entry < MATRIX_ACTIVE_ENTRIES; entry++) begin
        matrix_active_slot_q[entry] <= '0;
      end
      dma_dispatch_valid_q       <= 1'b0;
      matrix_dispatch_valid_q    <= 1'b0;
      vector_dispatch_valid_q    <= 1'b0;
      complex_dispatch_valid_q   <= 1'b0;
      dma_dispatch_slot_q        <= '0;
      matrix_dispatch_slot_q     <= '0;
      vector_dispatch_slot_q     <= '0;
      complex_dispatch_slot_q    <= '0;
      dma_dispatch_opcode_q      <= 8'd0;
      matrix_dispatch_opcode_q   <= 8'd0;
      vector_dispatch_opcode_q   <= 8'd0;
      complex_dispatch_opcode_q  <= 8'd0;
      dma_dispatch_command_id_q     <= 12'd0;
      matrix_dispatch_command_id_q  <= 12'd0;
      vector_dispatch_command_id_q  <= 12'd0;
      complex_dispatch_command_id_q <= 12'd0;
      decode_pending_valid_q     <= 1'b0;
      decode_build_phase_q       <= 1'b0;
      decode_desc_capture_phase_q <= 1'b0;
      dispatch_decode_cmd_q      <= 128'd0;
      dispatch_decode_external_q <= 1'b0;
      decode_scan_active_q       <= 1'b0;
      decode_scan_slot_q         <= '0;
      decode_scan_mask_q         <= '0;
      decode_scan_best_valid_q   <= 1'b0;
      decode_scan_best_slot_q    <= '0;
      wait_scan_slot_q           <= '0;
      wait_eval_valid_q          <= 1'b0;
      wait_eval_slot_q           <= '0;
      wait_eval_command_id_q     <= 12'd0;
      wait_eval_wait0_ref_q      <= NPU_EVENT_NONE;
      wait_eval_wait1_ref_q      <= NPU_EVENT_NONE;
      wait_eval_join_any_q       <= 1'b0;
      completion_hold_valid_q    <= 1'b0;
      completion_hold_slot_q     <= '0;
      event_publish_pending_valid_q <= 1'b0;
      event_publish_pending_slot_q  <= '0;
      cmd_id_lookup_rsp_valid_o  <= 1'b0;
      lookup_busy_q              <= 1'b0;
      released_slots_q           <= '0;
      for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
        task_state_q[slot]        <= NPU_TASK_FREE;
        task_command_id_q[slot]   <= 12'd0;
        task_engine_q[slot]       <= 4'd0;
        task_opcode_q[slot]       <= 8'd0;
        task_control_window_q[slot] <= 8'd0;
        task_header_flags_q[slot] <= 5'd0;
        task_wait0_q[slot]        <= NPU_EVENT_NONE;
        task_wait1_q[slot]        <= NPU_EVENT_NONE;
        task_signal_q[slot]       <= NPU_EVENT_NONE;
        task_external_desc_q[slot] <= 1'b0;
        task_predecessor_mask_q[slot] <= '0;
`ifndef SYNTHESIS
        task_status_q[slot]       <= NPU_STATUS_SUCCESS;
`endif
        task_error_stage_q[slot]  <= 3'd0;
        task_notify_q[slot]       <= 1'b0;
        task_event_published_q[slot] <= 1'b0;
        task_completion_reserved_q[slot] <= 1'b0;
      end
    end else begin
      if (TASK_SLOTS == 1) begin
        wait_scan_slot_q <= '0;
      end else if (wait_scan_slot_q ==
                   TASK_IDX_W'(TASK_SLOTS - 1)) begin
        wait_scan_slot_q <= '0;
      end else begin
        wait_scan_slot_q <= wait_scan_slot_q + 1'b1;
      end
      wait_eval_valid_q <= event_read0_valid && !cmd_capture &&
                           (task_state_q[wait_scan_slot_q] ==
                            NPU_TASK_WAIT_EVENT);
      if (event_read0_valid && !cmd_capture) begin
        wait_eval_slot_q <= wait_scan_slot_q;
        wait_eval_command_id_q <=
          task_command_id_q[wait_scan_slot_q];
        wait_eval_wait0_ref_q <= task_wait0_q[wait_scan_slot_q];
        wait_eval_wait1_ref_q <= task_wait1_q[wait_scan_slot_q];
        wait_eval_join_any_q <=
          (task_engine_q[wait_scan_slot_q] == NPU_ENGINE_CONTROL) &&
          (task_opcode_q[wait_scan_slot_q] == NPU_OPCODE_EVENT_JOIN) &&
          task_header_flags_q[wait_scan_slot_q][3];
      end

      cmd_id_lookup_rsp_valid_o <= cmd_id_lookup_valid_i
                                && cmd_id_lookup_ready_o;
      if (cmd_id_lookup_valid_i && cmd_id_lookup_ready_o) begin
        lookup_busy_q <= lookup_busy_comb;
      end
      released_slots_q <= released_slots_d;
      for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
        task_predecessor_mask_q[slot] <=
          task_predecessor_mask_q[slot]
          & ~(released_slots_q | released_slots_d);
      end

      if (ctl_rsp_valid_q && axi_ctl_rsp_ready_i) begin
        if (ctl_ack_release_q) begin
          task_state_q[ctl_ack_slot_q]      <= NPU_TASK_FREE;
          task_notify_q[ctl_ack_slot_q]     <= 1'b0;
          task_error_stage_q[ctl_ack_slot_q] <= 3'd0;
          task_event_published_q[ctl_ack_slot_q] <= 1'b0;
          task_completion_reserved_q[ctl_ack_slot_q] <= 1'b0;
          task_predecessor_mask_q[ctl_ack_slot_q] <= '0;
        end
      end

      if (cmd_accept) begin
        task_state_q[cmd_admit_slot_q] <= cmd_accept_static_valid
                                        ? NPU_TASK_WAIT_EVENT
                                        : NPU_TASK_ERROR;
        task_command_id_q[cmd_admit_slot_q] <=
          cmd_admit_command_id_q;
        task_engine_q[cmd_admit_slot_q] <= cmd_admit_engine_q;
        task_opcode_q[cmd_admit_slot_q] <= cmd_admit_opcode_q;
        task_control_window_q[cmd_admit_slot_q] <=
          (cmd_admit_opcode_q == NPU_OPCODE_SET_KV_WINDOW)
            ? cmd_admit_cmd_q[79:72] : {4'd0, cmd_admit_cmd_q[79:76]};
        task_header_flags_q[cmd_admit_slot_q] <=
          cmd_admit_header_flags_q |
          {1'b0, cmd_admit_cmd_q[75], 3'd0};
        task_wait0_q[cmd_admit_slot_q] <= cmd_admit_wait0_resolved;
        task_wait1_q[cmd_admit_slot_q] <= cmd_admit_wait1_resolved;
        task_signal_q[cmd_admit_slot_q] <= cmd_admit_signal_resolved;
        task_external_desc_q[cmd_admit_slot_q] <=
          cmd_admit_external_desc_q;
        task_predecessor_mask_q[cmd_admit_slot_q] <=
          cmd_admit_predecessor_mask_q
          & ~(released_slots_q | released_slots_d);
`ifndef SYNTHESIS
        task_status_q[cmd_admit_slot_q] <= cmd_accept_static_valid
                                        ? NPU_STATUS_SUCCESS
                                        : NPU_STATUS_BAD_DESC;
`endif
        task_error_stage_q[cmd_admit_slot_q] <=
          cmd_accept_static_valid ? 3'd0 : 3'd6;
        task_notify_q[cmd_admit_slot_q] <= !cmd_accept_static_valid;
        task_completion_reserved_q[cmd_admit_slot_q] <= 1'b0;
        task_event_published_q[cmd_admit_slot_q] <=
          !cmd_accept_static_valid ||
          (cmd_admit_signal_resolved == NPU_EVENT_NONE) ||
          cmd_admit_is_inline_rearm_q;
      end

      if (wait_eval_valid_q &&
          (task_state_q[wait_eval_slot_q] == NPU_TASK_WAIT_EVENT) &&
          (task_command_id_q[wait_eval_slot_q] ==
           wait_eval_command_id_q)) begin
        if (wait_eval_dependency_failed_q) begin
          task_state_q[wait_eval_slot_q] <= NPU_TASK_ERROR;
`ifndef SYNTHESIS
          task_status_q[wait_eval_slot_q] <=
            NPU_STATUS_DEPENDENCY_FAILED;
`endif
          task_error_stage_q[wait_eval_slot_q] <=
            TASK_ERROR_STAGE_DEPENDENCY;
          task_notify_q[wait_eval_slot_q] <= 1'b1;
        end else if (wait_eval_dependency_success_q &&
                     !order_blocked[wait_eval_slot_q]) begin
          task_state_q[wait_eval_slot_q] <= NPU_TASK_READY;
        end
      end

      if (control_exec_task_valid && !abort_i) begin
        if ((task_opcode_q[control_exec_slot_q] ==
             NPU_OPCODE_EVENT_REARM) ||
            (task_opcode_q[control_exec_slot_q] ==
             NPU_OPCODE_EVENT_REARM_RANGE)) begin
          task_state_q[control_exec_slot_q] <= NPU_TASK_RUNNING;
          task_notify_q[control_exec_slot_q] <= 1'b0;
        end else begin
`ifndef SYNTHESIS
          task_status_q[control_exec_slot_q] <= NPU_STATUS_SUCCESS;
`endif
          task_error_stage_q[control_exec_slot_q] <= 3'd0;
          task_state_q[control_exec_slot_q] <= NPU_TASK_SUCCESS;
          task_notify_q[control_exec_slot_q] <= 1'b1;
        end
      end

      if (control_rearm_eval_valid_q &&
          (task_state_q[control_rearm_eval_slot_q] == NPU_TASK_RUNNING) &&
          (task_command_id_q[control_rearm_eval_slot_q] ==
           control_rearm_eval_command_id_q)) begin
        if (!control_rearm_eval_success) begin
`ifndef SYNTHESIS
          task_status_q[control_rearm_eval_slot_q] <= NPU_STATUS_BAD_DESC;
`endif
          task_error_stage_q[control_rearm_eval_slot_q] <= 3'd4;
          task_state_q[control_rearm_eval_slot_q] <= NPU_TASK_ERROR;
          task_notify_q[control_rearm_eval_slot_q] <= 1'b1;
        end else if (event_write_rearm_grant) begin
`ifndef SYNTHESIS
          task_status_q[control_rearm_eval_slot_q] <= NPU_STATUS_SUCCESS;
`endif
          task_error_stage_q[control_rearm_eval_slot_q] <= 3'd0;
          task_state_q[control_rearm_eval_slot_q] <= NPU_TASK_SUCCESS;
          task_notify_q[control_rearm_eval_slot_q] <= 1'b1;
        end
      end

      if (control_rearm_range_rsp &&
          (task_state_q[control_rearm_range_eval_slot_q] ==
           NPU_TASK_RUNNING) &&
          (task_command_id_q[control_rearm_range_eval_slot_q] ==
           control_rearm_range_eval_command_id_q)) begin
        if (!control_rearm_range_success) begin
`ifndef SYNTHESIS
          task_status_q[control_rearm_range_eval_slot_q] <=
            NPU_STATUS_BAD_DESC;
`endif
          task_error_stage_q[control_rearm_range_eval_slot_q] <= 3'd4;
          task_state_q[control_rearm_range_eval_slot_q] <= NPU_TASK_ERROR;
          task_notify_q[control_rearm_range_eval_slot_q] <= 1'b1;
        end else if (event_write_rearm_grant &&
                     (control_rearm_range_eval_id_q ==
                      control_rearm_range_last_q)) begin
`ifndef SYNTHESIS
          task_status_q[control_rearm_range_eval_slot_q] <=
            NPU_STATUS_SUCCESS;
`endif
          task_error_stage_q[control_rearm_range_eval_slot_q] <= 3'd0;
          task_state_q[control_rearm_range_eval_slot_q] <= NPU_TASK_SUCCESS;
          task_notify_q[control_rearm_range_eval_slot_q] <= 1'b1;
        end
      end

      if (decode_pending_valid_q && !abort_i) begin
        decode_scan_active_q     <= 1'b0;
        decode_scan_slot_q       <= '0;
        decode_scan_best_valid_q <= 1'b0;
        if (!decode_pending_task_valid) begin
          decode_pending_valid_q <= 1'b0;
          decode_build_phase_q   <= 1'b0;
          decode_desc_capture_phase_q <= 1'b0;
        end else if (!decode_build_phase_q) begin
          dispatch_decode_cmd_q <= decode_pending_cmd_q;
          dispatch_decode_external_q <=
            task_external_desc_q[decode_pending_slot_q];
          decode_build_phase_q  <= 1'b1;
          decode_desc_capture_phase_q <= 1'b0;
        end else if (!decode_desc_capture_phase_q) begin
          decode_desc_capture_phase_q <= 1'b1;
        end else begin
          unique case (decode_pending_engine_q)
            NPU_ENGINE_DMA: begin
              if (!dma_dispatch_valid_q) begin
                dma_dispatch_valid_q      <= 1'b1;
                dma_dispatch_slot_q       <= decode_pending_slot_q;
                dma_dispatch_opcode_q     <= decode_pending_opcode_q;
                dma_dispatch_command_id_q <=
                  decode_pending_command_id_q;
                decode_pending_valid_q    <= 1'b0;
                decode_build_phase_q      <= 1'b0;
                decode_desc_capture_phase_q <= 1'b0;
              end
            end
            NPU_ENGINE_MATRIX: begin
              if (!matrix_dispatch_valid_q) begin
                matrix_dispatch_valid_q      <= 1'b1;
                matrix_dispatch_slot_q       <= decode_pending_slot_q;
                matrix_dispatch_opcode_q     <= decode_pending_opcode_q;
                matrix_dispatch_command_id_q <=
                  decode_pending_command_id_q;
                decode_pending_valid_q       <= 1'b0;
                decode_build_phase_q         <= 1'b0;
                decode_desc_capture_phase_q  <= 1'b0;
              end
            end
            NPU_ENGINE_VECTOR: begin
              if (!vector_dispatch_valid_q) begin
                vector_dispatch_valid_q      <= 1'b1;
                vector_dispatch_slot_q       <= decode_pending_slot_q;
                vector_dispatch_opcode_q     <= decode_pending_opcode_q;
                vector_dispatch_command_id_q <=
                  decode_pending_command_id_q;
                decode_pending_valid_q       <= 1'b0;
                decode_build_phase_q         <= 1'b0;
                decode_desc_capture_phase_q  <= 1'b0;
              end
            end
            NPU_ENGINE_COMPLEX: begin
              if (!complex_dispatch_valid_q) begin
                complex_dispatch_valid_q      <= 1'b1;
                complex_dispatch_slot_q       <= decode_pending_slot_q;
                complex_dispatch_opcode_q     <= decode_pending_opcode_q;
                complex_dispatch_command_id_q <=
                  decode_pending_command_id_q;
                decode_pending_valid_q        <= 1'b0;
                decode_build_phase_q          <= 1'b0;
                decode_desc_capture_phase_q   <= 1'b0;
              end
            end
            default: begin
              decode_pending_valid_q <= 1'b0;
              decode_build_phase_q   <= 1'b0;
              decode_desc_capture_phase_q <= 1'b0;
            end
          endcase
        end
      end else if (!abort_i) begin
        decode_build_phase_q <= 1'b0;
        decode_desc_capture_phase_q <= 1'b0;
        if (!decode_scan_active_q) begin
          if (TASK_SLOTS == 1) begin
            if (decode_scan_winner_live_valid) begin
              decode_pending_valid_q      <= 1'b1;
            end
            decode_scan_mask_q       <= decode_eligible_mask;
            decode_scan_slot_q       <= '0;
            decode_scan_best_valid_q <= 1'b0;
          end else begin
            decode_scan_active_q     <= 1'b1;
            decode_scan_slot_q       <= TASK_IDX_W'(1);
            decode_scan_mask_q       <= decode_eligible_mask;
            decode_scan_best_valid_q <= decode_eligible_mask[0];
            if (decode_eligible_mask[0]) begin
              decode_scan_best_slot_q <= '0;
            end
          end
        end else if (decode_scan_slot_q ==
                     TASK_IDX_W'(TASK_SLOTS - 1)) begin
          if (decode_scan_winner_live_valid) begin
            decode_pending_valid_q      <= 1'b1;
          end
          decode_scan_active_q     <= 1'b0;
          decode_scan_slot_q       <= '0;
          decode_scan_best_valid_q <= 1'b0;
        end else begin
          decode_scan_slot_q <= decode_scan_slot_q + 1'b1;
          if (!decode_scan_best_eligible) begin
            decode_scan_best_valid_q <= decode_scan_current_eligible;
            if (decode_scan_current_eligible) begin
              decode_scan_best_slot_q <= decode_scan_slot_q;
            end
          end else if (decode_scan_current_eligible &&
                       (task_age_rank_q[decode_scan_slot_q] <
                        task_age_rank_q[
                          decode_scan_best_slot_q
                        ])) begin
            decode_scan_best_valid_q <= 1'b1;
            decode_scan_best_slot_q  <= decode_scan_slot_q;
          end
        end
      end

      if (dma_task_fire) begin
        dma_dispatch_valid_q      <= 1'b0;
        dma_active_q              <= 1'b1;
        dma_active_slot_q         <= dma_dispatch_slot_q;
        task_state_q[dma_dispatch_slot_q] <= NPU_TASK_RUNNING;
      end
      if (vector_task_fire) begin
        vector_dispatch_valid_q      <= 1'b0;
        vector_active_q             <= 1'b1;
        vector_active_slot_q        <= vector_dispatch_slot_q;
        task_state_q[vector_dispatch_slot_q] <= NPU_TASK_RUNNING;
      end
      if (complex_task_fire) begin
        complex_dispatch_valid_q      <= 1'b0;
        complex_active_q             <= 1'b1;
        complex_active_slot_q        <= complex_dispatch_slot_q;
        task_state_q[complex_dispatch_slot_q] <= NPU_TASK_RUNNING;
      end

      if (dma_done_fire) begin
        /*
         * A future engine may retire one task and accept the staged task on
         * the same edge.  In that case the task handshake above installs the
         * new active slot, while this block completes the old active slot.
         */
        if (!dma_task_fire)
          dma_active_q <= 1'b0;
        if (!terminal_state(task_state_q[dma_active_slot_q])) begin
`ifndef SYNTHESIS
        task_status_q[dma_active_slot_q] <= {4'd0, dma_result_status};
`endif
        task_error_stage_q[dma_active_slot_q] <= 3'd4;
        task_state_q[dma_active_slot_q] <=
          (dma_result_status == NPU_STATUS_SUCCESS[3:0])
          ? NPU_TASK_SUCCESS : NPU_TASK_ERROR;
        task_notify_q[dma_active_slot_q] <= 1'b1;
        end
      end
      if (matrix_done_fire && matrix_done_unique_match) begin
        matrix_active_valid_q[matrix_done_match_index] <= 1'b0;
        if (!terminal_state(
              task_state_q[
                matrix_active_slot_q[matrix_done_match_index]
              ])) begin
`ifndef SYNTHESIS
          task_status_q[
            matrix_active_slot_q[matrix_done_match_index]
          ] <= {4'd0, matrix_result_status};
`endif
          task_error_stage_q[
            matrix_active_slot_q[matrix_done_match_index]
          ] <= 3'd4;
          task_state_q[
            matrix_active_slot_q[matrix_done_match_index]
          ] <=
            (matrix_result_status == NPU_STATUS_SUCCESS[3:0])
            ? NPU_TASK_SUCCESS : NPU_TASK_ERROR;
          task_notify_q[
            matrix_active_slot_q[matrix_done_match_index]
          ] <= 1'b1;
        end
      end
      /*
       * Acceptance is applied after completion so a full table may replace
       * the just-completed entry in the same clock cycle.
       */
      if (matrix_task_fire) begin
        matrix_dispatch_valid_q <= 1'b0;
        matrix_active_valid_q[matrix_active_alloc_index] <= 1'b1;
        matrix_active_slot_q[matrix_active_alloc_index] <=
          matrix_dispatch_slot_q;
        task_state_q[matrix_dispatch_slot_q] <= NPU_TASK_RUNNING;
      end
      if (vector_done_fire) begin
        if (!vector_task_fire)
          vector_active_q <= 1'b0;
        if (!terminal_state(task_state_q[vector_active_slot_q])) begin
`ifndef SYNTHESIS
        task_status_q[vector_active_slot_q] <=
          {4'd0, vector_result_status};
`endif
        task_error_stage_q[vector_active_slot_q] <= 3'd4;
        task_state_q[vector_active_slot_q] <=
          (vector_result_status == NPU_STATUS_SUCCESS[3:0])
          ? NPU_TASK_SUCCESS : NPU_TASK_ERROR;
        task_notify_q[vector_active_slot_q] <= 1'b1;
        end
      end
      if (complex_done_fire) begin
        if (!complex_task_fire)
          complex_active_q <= 1'b0;
        if (!terminal_state(task_state_q[complex_active_slot_q])) begin
`ifndef SYNTHESIS
        task_status_q[complex_active_slot_q] <=
          {4'd0, complex_result_status};
`endif
        task_error_stage_q[complex_active_slot_q] <= 3'd4;
        task_state_q[complex_active_slot_q] <=
          (complex_result_status == NPU_STATUS_SUCCESS[3:0])
          ? NPU_TASK_SUCCESS : NPU_TASK_ERROR;
        task_notify_q[complex_active_slot_q] <= 1'b1;
        end
      end

      if (completion_hold_valid_q) begin
        if (completion_ready_i) begin
          task_notify_q[completion_hold_slot_q] <= 1'b0;
          completion_hold_valid_q <= 1'b0;
        end
      end else if (completion_found &&
                   task_event_published_q[completion_select]) begin
        completion_hold_valid_q <= 1'b1;
        completion_hold_slot_q  <= completion_select;
        task_completion_reserved_q[completion_select] <= 1'b1;
      end

      if (task_ack_valid_i && task_ack_ready_o) begin
        task_state_q[ack_select]      <= NPU_TASK_FREE;
        task_notify_q[ack_select]     <= 1'b0;
        task_error_stage_q[ack_select] <= 3'd0;
        task_event_published_q[ack_select] <= 1'b0;
        task_completion_reserved_q[ack_select] <= 1'b0;
        task_predecessor_mask_q[ack_select] <= '0;
      end

      if (event_publish_pending_valid_q &&
          event_write_publish_grant) begin
        task_event_published_q[event_publish_pending_slot_q] <= 1'b1;
        if (event_publish_found) begin
          event_publish_pending_valid_q <= 1'b1;
          event_publish_pending_slot_q  <= event_publish_select;
        end else begin
          event_publish_pending_valid_q <= 1'b0;
        end
      end else if (event_publish_found) begin
        event_publish_pending_valid_q <= 1'b1;
        event_publish_pending_slot_q  <= event_publish_select;
      end

      if (abort_i) begin
        released_slots_q          <= '0;
        wait_scan_slot_q          <= '0;
        wait_eval_valid_q         <= 1'b0;
        matrix_active_valid_q     <= '0;
        dma_dispatch_valid_q     <= 1'b0;
        matrix_dispatch_valid_q  <= 1'b0;
        vector_dispatch_valid_q  <= 1'b0;
        complex_dispatch_valid_q <= 1'b0;
        decode_pending_valid_q   <= 1'b0;
        decode_build_phase_q     <= 1'b0;
        decode_desc_capture_phase_q <= 1'b0;
        decode_scan_active_q     <= 1'b0;
        decode_scan_slot_q       <= '0;
        decode_scan_best_valid_q <= 1'b0;
        completion_hold_valid_q  <= 1'b0;
        event_publish_pending_valid_q <= 1'b0;
        for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
          task_predecessor_mask_q[slot] <= '0;
          task_completion_reserved_q[slot] <= 1'b0;
          if ((task_state_q[slot] != NPU_TASK_FREE) &&
              !terminal_state(task_state_q[slot])) begin
            task_state_q[slot]      <= NPU_TASK_ERROR;
`ifndef SYNTHESIS
            task_status_q[slot]     <= NPU_STATUS_ABORTED;
`endif
            task_error_stage_q[slot] <= 3'd5;
            task_notify_q[slot]     <= 1'b1;
          end
        end
      end
    end
  end

  assign rsp_o.cmd_id_lookup_rsp_valid_o=cmd_id_lookup_rsp_valid_o;
  assign rsp_o.completion_hold_valid_q=completion_hold_valid_q;
  assign rsp_o.complex_active_q=complex_active_q;
  assign rsp_o.complex_dispatch_command_id_q=complex_dispatch_command_id_q;
  assign rsp_o.complex_dispatch_opcode_q=complex_dispatch_opcode_q;
  assign rsp_o.complex_dispatch_valid_q=complex_dispatch_valid_q;
  assign rsp_o.decode_build_phase_q=decode_build_phase_q;
  assign rsp_o.decode_desc_capture_phase_q=decode_desc_capture_phase_q;
  assign rsp_o.decode_pending_command_id_q=decode_pending_command_id_q;
  assign rsp_o.decode_pending_engine_q=decode_pending_engine_q;
  assign rsp_o.decode_pending_valid_q=decode_pending_valid_q;
  assign rsp_o.decode_scan_active_q=decode_scan_active_q;
  assign rsp_o.decode_scan_best_valid_q=decode_scan_best_valid_q;
  assign rsp_o.dispatch_decode_cmd_q=dispatch_decode_cmd_q;
  assign rsp_o.dispatch_decode_external_q=dispatch_decode_external_q;
  assign rsp_o.dma_active_q=dma_active_q;
  assign rsp_o.dma_dispatch_command_id_q=dma_dispatch_command_id_q;
  assign rsp_o.dma_dispatch_opcode_q=dma_dispatch_opcode_q;
  assign rsp_o.dma_dispatch_valid_q=dma_dispatch_valid_q;
  assign rsp_o.event_publish_pending_valid_q=event_publish_pending_valid_q;
  assign rsp_o.lookup_busy_q=lookup_busy_q;
  assign rsp_o.matrix_dispatch_command_id_q=matrix_dispatch_command_id_q;
  assign rsp_o.matrix_dispatch_opcode_q=matrix_dispatch_opcode_q;
  assign rsp_o.matrix_dispatch_valid_q=matrix_dispatch_valid_q;
  assign rsp_o.vector_active_q=vector_active_q;
  assign rsp_o.vector_dispatch_command_id_q=vector_dispatch_command_id_q;
  assign rsp_o.vector_dispatch_opcode_q=vector_dispatch_opcode_q;
  assign rsp_o.vector_dispatch_valid_q=vector_dispatch_valid_q;
  assign rsp_o.wait_eval_join_any_q=wait_eval_join_any_q;
  assign rsp_o.wait_eval_wait0_ref_q=wait_eval_wait0_ref_q;
  assign rsp_o.wait_eval_wait1_ref_q=wait_eval_wait1_ref_q;
endmodule
