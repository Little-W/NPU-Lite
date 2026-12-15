// 事件依赖检查、命令准入、事件读写仲裁及查询前递。握手及事务优先级保持原设计。
module npu_task_scheduler_event_admission #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned EVENT_COUNT = 255,
  localparam int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  localparam int unsigned TASK_COUNT_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS + 1),
  localparam int unsigned EVENT_ADDR_W =
    (EVENT_COUNT <= 1) ? 1 : $clog2(EVENT_COUNT)
) (
  input logic clk_i, input logic reset_n,
  input npu_task_scheduler_partition_pkg::scheduler_event_admission_req_t req_i,
  output npu_task_scheduler_partition_pkg::scheduler_event_admission_rsp_t rsp_o,
  input logic [TASK_IDX_W-1:0] control_exec_slot_q ,
  input logic [TASK_IDX_W-1:0] control_rearm_eval_slot_q ,
  input logic [TASK_COUNT_W-1:0] ctl_fence_failure_rank_q ,
  input logic [TASK_IDX_W-1:0] ctl_fence_scan_slot_q ,
  input logic [TASK_SLOTS-1:0] ctl_fence_snapshot_engine_result_q ,
  input logic [7:0] ctl_fence_snapshot_status_q [TASK_SLOTS],
  input logic [TASK_SLOTS-1:0] ctl_fence_snapshot_terminal_q ,
  input logic [TASK_SLOTS-1:0] ctl_fence_target_q ,
  input logic [TASK_IDX_W-1:0] ctl_fence_target_rank_q [TASK_SLOTS],
  input logic [TASK_IDX_W-1:0] event_publish_pending_slot_q ,
  input logic [11:0] task_command_id_q [TASK_SLOTS],
  input logic [3:0] task_engine_q [TASK_SLOTS],
  input logic [2:0] task_error_stage_q [TASK_SLOTS],
  input logic [7:0] task_opcode_q [TASK_SLOTS],
  input logic [TASK_SLOTS-1:0] task_predecessor_mask_q [TASK_SLOTS],
  input logic [11:0] task_signal_q [TASK_SLOTS],
  input logic [3:0] task_state_q [TASK_SLOTS],
  input logic [11:0] task_wait0_q [TASK_SLOTS],
  input logic [11:0] task_wait1_q [TASK_SLOTS],
  input logic [TASK_IDX_W-1:0] wait_scan_slot_q ,
  output logic [TASK_IDX_W-1:0] control_rearm_range_eval_slot_q ,
  output logic [TASK_SLOTS-1:0] ctl_fence_accept_target ,
  output logic [TASK_COUNT_W-1:0] ctl_fence_scan_next_failure_rank ,
  output logic [TASK_SLOTS-1:0] ctl_fence_scan_next_target ,
  output logic [EVENT_ADDR_W-1:0] event_read0_addr ,
  output logic [EVENT_ADDR_W-1:0] event_read1_addr ,
  output logic [EVENT_ADDR_W-1:0] event_read2_addr ,
  output logic [EVENT_ADDR_W-1:0] event_read3_addr ,
  output logic [TASK_IDX_W-1:0] event_read3_rearm_slot_q ,
  output logic [EVENT_ADDR_W-1:0] event_read4_addr ,
  output logic [EVENT_ADDR_W-1:0] event_write_addr ,
  output logic [TASK_IDX_W-1:0] free_slot ,
  output logic  order_blocked [TASK_SLOTS],
  input  wire logic        axi_ctl_ready_i,
  input  wire logic        cmd_accept_i,
  input  wire logic        cmd_capture_i,
  input  wire logic        control_exec_task_valid_i,
  input  wire logic [18:0] event_read3_data_i,
  input  wire logic        event_read3_rsp_valid_i,
  output wire logic        event_write_valid_o,
  output wire logic [18:0] event_write_data_o,
  output wire logic        cmd_static_valid_o,
  output wire logic        cmd_uses_external_desc_o,
  output wire logic        control_rearm_busy_o,
  output wire logic        free_found_o,
  output logic [TASK_SLOTS-1:0] task_live_mask
);
  import npu_rtl_pkg::*;
  import npu_task_scheduler_pkg::*;
  import npu_task_scheduler_partition_pkg::*;
  logic  abort_i ;
  logic [63:0] axi_ctl_arg0_i ;
  logic [31:0] axi_ctl_arg1_hi_i ;
  logic  axi_ctl_cancel_i ;
  logic [1:0] axi_ctl_op_i ;
  logic  axi_ctl_ready_o ;
  logic  axi_ctl_valid_i ;
  logic [5:0] cfe_cmd_high_flags_i ;
  logic [31:0] cfe_desc_word0_i ;
  logic  cfe_desc_present_i ;
  logic  cfe_desc_valid_i ;
  logic  cmd_accept ;
  logic  cmd_accept_static_valid ;
  logic [11:0] cmd_admit_command_id_q ;
  logic  cmd_admit_event_resources_valid ;
  logic  cmd_admit_is_inline_rearm_q ;
  logic [11:0] cmd_admit_signal_q ;
  logic [11:0] cmd_admit_signal_resolved ;
  logic  cmd_admit_static_valid_q ;
  logic  cmd_admit_valid_q ;
  logic [11:0] cmd_admit_wait0_q ;
  logic [11:0] cmd_admit_wait0_resolved ;
  logic [11:0] cmd_admit_wait1_q ;
  logic [11:0] cmd_admit_wait1_resolved ;
  logic  cmd_capture ;
  logic [3:0] cmd_engine ;
  logic [9:0] cmd_id_lookup_id_i ;
  logic [11:0] cmd_signal ;
  logic  cmd_static_valid ;
  logic  cmd_uses_external_desc ;
  logic [11:0] cmd_wait0 ;
  logic [11:0] cmd_wait1 ;
  logic  control_exec_task_valid ;
  logic  control_rearm_busy ;
  logic [11:0] control_rearm_current_ref ;
  logic [11:0] control_rearm_eval_command_id_q ;
  logic [6:0] control_rearm_eval_entry_q ;
  logic  control_rearm_eval_entry_valid ;
  logic [11:0] control_rearm_eval_ref_q ;
  logic  control_rearm_eval_success ;
  logic  control_rearm_eval_valid_q ;
  logic  control_rearm_range_active_q ;
  logic [11:0] control_rearm_range_command_id_q ;
  logic [11:0] control_rearm_range_eval_command_id_q ;
  logic [6:0] control_rearm_range_eval_entry_q ;
  logic [7:0] control_rearm_range_eval_id_q ;
  logic  control_rearm_range_eval_valid_q ;
  logic [7:0] control_rearm_range_last_q ;
  logic [7:0] control_rearm_range_next_q ;
  logic  control_rearm_range_rsp ;
  logic [TASK_IDX_W-1:0] control_rearm_range_slot_q ;
  logic  control_rearm_range_success ;
  logic  ctl_active_q ;
  logic [11:0] ctl_arg0_q ;
  logic [18:0] ctl_event_eval_data_q ;
  event_read3_kind_e  ctl_event_eval_kind_q ;
  logic [11:0] ctl_event_eval_ref_q ;
  logic  ctl_event_eval_valid_q ;
  logic  ctl_fence_pending ;
  logic  ctl_fence_scan_last ;
  logic [7:0] ctl_fence_scan_next_status ;
  logic [7:0] ctl_fence_status_q ;
  logic [1:0] ctl_op_q ;
  logic  ctl_wait_resolved_q ;
  logic  event_publish_pending_valid_q ;
  logic  event_query_cmd_capture_match_q ;
  logic  event_query_found_o ;
  logic [11:0] event_query_producer_command_id_o ;
  logic [11:0] event_query_ref_i ;
  logic [11:0] event_query_ref_q ;
  logic [18:0] event_query_reference_data ;
  logic  event_query_reference_found ;
  logic [11:0] event_query_reference_producer ;
  logic [2:0] event_query_reference_state ;
  logic [2:0] event_query_state_o ;
  logic  event_query_valid_i ;
  logic [6:0] event_read0_data ;
  logic  event_read0_rsp_valid ;
  logic  event_read0_valid ;
  logic [6:0] event_read1_data ;
  logic  event_read1_rsp_valid ;
  logic  event_read1_valid ;
  logic [6:0] event_read2_data ;
  logic  event_read2_rsp_valid ;
  logic  event_read2_valid ;
  logic [18:0] event_read3_data ;
  event_read3_kind_e  event_read3_kind_d ;
  event_read3_kind_e  event_read3_kind_q ;
  logic [11:0] event_read3_rearm_command_id_q ;
  logic [11:0] event_read3_ref_d ;
  logic [11:0] event_read3_ref_q ;
  logic  event_read3_rsp_valid ;
  logic  event_read3_valid ;
  logic [18:0] event_read4_data ;
  logic  event_read4_rsp_valid ;
  logic  event_read4_valid ;
  npu_task_scheduler_pkg::npu_task_event_write_req_t  event_write_candidate [4];
  logic [18:0] event_write_data ;
  logic  event_write_publish_grant ;
  logic  event_write_rearm_grant ;
  logic [7:0] event_write_selected_addr ;
  logic  event_write_valid ;
  logic [3:0] fence_engine_status ;
  logic  free_found ;
  logic  inline_desc_valid ;
  logic  lookup_busy_comb ;
  logic [TASK_SLOTS-1:0] task_waiter_active ;
  logic  wait_eval_dependency_failed_q ;
  logic  wait_eval_dependency_success_q ;
  logic  wait_eval_join_any_q ;
  logic [11:0] wait_eval_wait0_ref_q ;
  logic [11:0] wait_eval_wait1_ref_q ;
  logic [3:0] wait_scan_wait0_generation ;
  logic [11:0] wait_scan_wait0_ref ;
  logic [1:0] wait_scan_wait0_result ;
  logic [2:0] wait_scan_wait0_state ;
  logic [3:0] wait_scan_wait1_generation ;
  logic [11:0] wait_scan_wait1_ref ;
  logic [1:0] wait_scan_wait1_result ;
  logic [2:0] wait_scan_wait1_state ;
  logic  wait_task_found ;
  assign abort_i=req_i.abort_i;
  assign axi_ctl_arg0_i=req_i.axi_ctl_arg0_i;
  assign axi_ctl_arg1_hi_i=req_i.axi_ctl_arg1_hi_i;
  assign axi_ctl_cancel_i=req_i.axi_ctl_cancel_i;
  assign axi_ctl_op_i=req_i.axi_ctl_op_i;
  assign axi_ctl_ready_o=axi_ctl_ready_i;
  assign axi_ctl_valid_i=req_i.axi_ctl_valid_i;
  assign cfe_cmd_high_flags_i=req_i.cfe_cmd_high_flags_i;
  assign cfe_desc_word0_i=req_i.cfe_desc_word0_i;
  assign cfe_desc_present_i=req_i.cfe_desc_present_i;
  assign cfe_desc_valid_i=req_i.cfe_desc_valid_i;
  assign cmd_accept=cmd_accept_i;
  assign cmd_admit_command_id_q=req_i.cmd_admit_command_id_q;
  assign cmd_admit_is_inline_rearm_q=req_i.cmd_admit_is_inline_rearm_q;
  assign cmd_admit_signal_q=req_i.cmd_admit_signal_q;
  assign cmd_admit_static_valid_q=req_i.cmd_admit_static_valid_q;
  assign cmd_admit_valid_q=req_i.cmd_admit_valid_q;
  assign cmd_admit_wait0_q=req_i.cmd_admit_wait0_q;
  assign cmd_admit_wait1_q=req_i.cmd_admit_wait1_q;
  assign cmd_capture=cmd_capture_i;
  assign cmd_engine=req_i.cmd_engine;
  assign cmd_id_lookup_id_i=req_i.cmd_id_lookup_id_i;
  assign cmd_signal=req_i.cmd_signal;
  assign cmd_wait0=req_i.cmd_wait0;
  assign cmd_wait1=req_i.cmd_wait1;
  assign control_exec_task_valid=control_exec_task_valid_i;
  assign control_rearm_eval_command_id_q=req_i.control_rearm_eval_command_id_q;
  assign control_rearm_eval_entry_q=req_i.control_rearm_eval_entry_q;
  assign control_rearm_eval_ref_q=req_i.control_rearm_eval_ref_q;
  assign control_rearm_eval_valid_q=req_i.control_rearm_eval_valid_q;
  assign ctl_active_q=req_i.ctl_active_q;
  assign ctl_arg0_q=req_i.ctl_arg0_q;
  assign ctl_fence_status_q=req_i.ctl_fence_status_q;
  assign ctl_op_q=req_i.ctl_op_q;
  assign ctl_wait_resolved_q=req_i.ctl_wait_resolved_q;
  assign event_publish_pending_valid_q=req_i.event_publish_pending_valid_q;
  assign event_query_ref_i=req_i.event_query_ref_i;
  assign event_query_valid_i=req_i.event_query_valid_i;
  assign event_read0_data=req_i.event_read0_data;
  assign event_read0_rsp_valid=req_i.event_read0_rsp_valid;
  assign event_read1_data=req_i.event_read1_data;
  assign event_read1_rsp_valid=req_i.event_read1_rsp_valid;
  assign event_read2_data=req_i.event_read2_data;
  assign event_read2_rsp_valid=req_i.event_read2_rsp_valid;
  assign event_read3_data=event_read3_data_i;
  assign event_read3_rsp_valid=event_read3_rsp_valid_i;
  assign event_read4_data=req_i.event_read4_data;
  assign event_read4_rsp_valid=req_i.event_read4_rsp_valid;
  assign fence_engine_status=req_i.fence_engine_status;
  assign inline_desc_valid=req_i.inline_desc_valid;
  assign wait_eval_join_any_q=req_i.wait_eval_join_any_q;
  assign wait_eval_wait0_ref_q=req_i.wait_eval_wait0_ref_q;
  assign wait_eval_wait1_ref_q=req_i.wait_eval_wait1_ref_q;
  /* Share the per-slot live-task decode across event-reference searches. */
  always_comb begin
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      task_waiter_active[slot] =
        (task_state_q[slot] != NPU_TASK_FREE) &&
        !terminal_state(task_state_q[slot]);
    end
  end

  function automatic logic event_has_live_waiter(
    input logic [11:0] event_ref
  );
    logic found;
    begin
      found = 1'b0;
      if (event_ref != NPU_EVENT_NONE) begin
        for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
          if (task_waiter_active[slot] &&
              ((task_wait0_q[slot] == event_ref) ||
               ((task_wait1_q[slot] == event_ref) &&
                (task_wait1_q[slot] != task_wait0_q[slot])))) begin
            found = 1'b1;
          end
        end
      end
      return found;
    end
  endfunction

  always_comb begin
    free_found = 1'b0;
    free_slot  = '0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      if (!free_found &&
          (task_state_q[slot] == NPU_TASK_FREE) &&
          !ctl_fence_target_q[slot]) begin
        free_found = 1'b1;
        free_slot  = TASK_IDX_W'(slot);
      end
    end
  end

  always_comb begin
    event_query_found_o = 1'b0;
    event_query_state_o = NPU_EVENT_FREE;
    event_query_producer_command_id_o = 12'd0;
    if (event_read4_rsp_valid
        && (event_read4_data[6:3] == event_query_ref_q[11:8])
        && (event_read4_data[2:0] != NPU_EVENT_FREE)) begin
      event_query_found_o = 1'b1;
      event_query_state_o = event_read4_data[2:0];
      event_query_producer_command_id_o = event_read4_data[18:7];
    end

    /*
     * Port 4 keeps request-cycle forwarding inside the Event RAM.  Handle a
     * write that is selected during the following response cycle here, at
     * the decoded query fields.  This avoids routing the command-admission
     * validity cone through the common write-address mux, a second address
     * compare, a 19-bit forwarding mux, and then the query decoder.
     *
     * The three grants are mutually exclusive and retain the Event write
     * priority.  A matching rearm deliberately leaves the default FREE
     * result.  A generation mismatch likewise reports not-found, exactly as
     * decoding the forwarded 19-bit entry would.
     */
    if (event_read4_rsp_valid && event_write_rearm_grant &&
        (event_query_ref_q[7:0] == control_rearm_eval_ref_q[7:0])) begin
      event_query_found_o = 1'b0;
      event_query_state_o = NPU_EVENT_FREE;
      event_query_producer_command_id_o = 12'd0;
    end else if (event_read4_rsp_valid && event_write_publish_grant &&
                 (event_query_ref_q[7:0] ==
                  task_signal_q[event_publish_pending_slot_q][7:0])) begin
      if (event_query_ref_q[11:8] ==
          task_signal_q[event_publish_pending_slot_q][11:8]) begin
        event_query_found_o = 1'b1;
        event_query_state_o =
          (task_state_q[event_publish_pending_slot_q] == NPU_TASK_SUCCESS)
            ? NPU_EVENT_SUCCESS : NPU_EVENT_ERROR;
        event_query_producer_command_id_o =
          task_command_id_q[event_publish_pending_slot_q];
      end else begin
        event_query_found_o = 1'b0;
        event_query_state_o = NPU_EVENT_FREE;
        event_query_producer_command_id_o = 12'd0;
      end
    end else if (event_read4_rsp_valid && event_write_valid &&
                 !event_write_rearm_grant && !event_write_publish_grant &&
                 event_query_cmd_capture_match_q) begin
      if (event_query_ref_q[11:8] ==
          cmd_admit_signal_resolved[11:8]) begin
        event_query_found_o = 1'b1;
        event_query_state_o = NPU_EVENT_PENDING;
        event_query_producer_command_id_o = cmd_admit_command_id_q;
      end else begin
        event_query_found_o = 1'b0;
        event_query_state_o = NPU_EVENT_FREE;
        event_query_producer_command_id_o = 12'd0;
      end
    end
  end

  // Fence 的选择、逐槽扫描和最老错误归约独立组合计算，不改变每槽一拍的扫描节奏。
  npu_task_fence_scan #(
    .TASK_SLOTS(TASK_SLOTS), .TASK_IDX_W(TASK_IDX_W),
    .TASK_COUNT_W(TASK_COUNT_W)
  ) u_task_fence_scan (
    .task_state_i(task_state_q), .task_engine_i(task_engine_q),
    .task_error_stage_i(task_error_stage_q), .task_rank_i(ctl_fence_target_rank_q),
    .target_i(ctl_fence_target_q),
    .snapshot_terminal_i(ctl_fence_snapshot_terminal_q),
    .snapshot_engine_result_i(ctl_fence_snapshot_engine_result_q),
    .snapshot_status_i(ctl_fence_snapshot_status_q),
    .scan_slot_i(ctl_fence_scan_slot_q),
    .failure_rank_i(ctl_fence_failure_rank_q), .status_i(ctl_fence_status_q),
    .requested_engines_i(axi_ctl_arg0_i[3:0]),
    .engine_result_status_i({4'd0, fence_engine_status}),
    .accept_target_o(ctl_fence_accept_target), .pending_o(ctl_fence_pending),
    .next_target_o(ctl_fence_scan_next_target),
    .next_status_o(ctl_fence_scan_next_status),
    .next_failure_rank_o(ctl_fence_scan_next_failure_rank),
    .scan_last_o(ctl_fence_scan_last)
  );

  /* ONLINE_SOFTMAX_PV (field 49) is a compact inline command and is
   * expanded by npu_inline_desc_decode.  Keep the external-descriptor path
   * limited to commands that actually carry a DDR descriptor. */
  assign cmd_uses_external_desc = cfe_cmd_high_flags_i == 6'd48 ||
                                  cfe_cmd_high_flags_i == 6'd50 ||
                                  cfe_cmd_high_flags_i ==
                                    NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE ||
                                  cfe_cmd_high_flags_i ==
                                    NPU_CMD_FIELD_GROUP_REQUANT_INLINE ||
                                  cfe_cmd_high_flags_i ==
                                    NPU_CMD_FIELD_DYNAMIC_A8_INLINE;
  assign cmd_static_valid = cmd_uses_external_desc
    ? (cfe_desc_present_i && cfe_desc_valid_i &&
       (cfe_desc_word0_i[15:8] == {4'd0, cmd_engine}) &&
       (cfe_desc_word0_i[31:16] == 16'd256) &&
        ((((cfe_cmd_high_flags_i == 6'd48) ||
          (cfe_cmd_high_flags_i == NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE) ||
          (cfe_cmd_high_flags_i == NPU_CMD_FIELD_GROUP_REQUANT_INLINE)) &&
         (cfe_desc_word0_i[7:0] == 8'd2 ||
          cfe_desc_word0_i[7:0] == 8'd3 ||
          // v4 批量行只通过完整外部描述符准入；inline/continue 尚无逐行跨度合同。
          (cfe_cmd_high_flags_i == 6'd48 && cfe_desc_word0_i[7:0] == 8'd4))) ||
        ((cfe_cmd_high_flags_i != 6'd48) &&
         (cfe_cmd_high_flags_i != NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE) &&
         (cfe_cmd_high_flags_i != NPU_CMD_FIELD_GROUP_REQUANT_INLINE) &&
         (cfe_desc_word0_i[7:0] == 8'd1))))
    : inline_desc_valid;

  always_comb begin
    lookup_busy_comb =
      cmd_admit_valid_q &&
      (cmd_admit_command_id_q == {2'd0, cmd_id_lookup_id_i});
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      if ((task_state_q[slot] != NPU_TASK_FREE) &&
          (task_command_id_q[slot] == {2'd0, cmd_id_lookup_id_i})) begin
        lookup_busy_comb = 1'b1;
      end
    end
  end

  // Admission 阶段独立验证 Event 资源并生成含代际号的引用，保留原提交语义。
  npu_task_event_admission_check #(.EVENT_COUNT(EVENT_COUNT))
  u_event_admission_check (
    .wait0_ref_i(cmd_admit_wait0_q),
    .wait1_ref_i(cmd_admit_wait1_q),
    .signal_ref_i(cmd_admit_signal_q),
    .wait0_entry_i(event_read0_data[6:0]),
    .wait1_entry_i(event_read1_data[6:0]),
    .signal_entry_i(event_read2_data[6:0]),
    .wait0_rsp_valid_i(event_read0_rsp_valid),
    .wait1_rsp_valid_i(event_read1_rsp_valid),
    .signal_rsp_valid_i(event_read2_rsp_valid),
    .inline_rearm_i(cmd_admit_is_inline_rearm_q),
    .signal_has_waiter_i(event_has_live_waiter(
      {event_read2_data[6:3], cmd_admit_signal_q[7:0]})),
    .wait0_resolved_o(cmd_admit_wait0_resolved),
    .wait1_resolved_o(cmd_admit_wait1_resolved),
    .signal_resolved_o(cmd_admit_signal_resolved),
    .resources_valid_o(cmd_admit_event_resources_valid)
  );

  assign cmd_accept_static_valid =
    cmd_admit_static_valid_q && cmd_admit_event_resources_valid;

  assign control_rearm_current_ref = task_signal_q[control_exec_slot_q];
  /*
   * Command admission temporarily owns read ports 0, 1, and 2.  In all
   * other cycles ports 0 and 1 inspect one WAIT_EVENT task.  The read
   * addresses are always kept inside the configured Event count, including
   * NONE and malformed references.
   */
  always_comb begin
    event_read0_valid = cmd_capture ||
      (!cmd_capture &&
       (task_state_q[wait_scan_slot_q] == NPU_TASK_WAIT_EVENT));
    event_read1_valid = event_read0_valid;
    event_read2_valid = cmd_capture;

    event_read0_addr = '0;
    event_read1_addr = '0;
    event_read2_addr = '0;
    if (cmd_capture) begin
      if (cmd_wait0[7:0] < 8'(EVENT_COUNT))
        event_read0_addr = EVENT_ADDR_W'(cmd_wait0[7:0]);
      if (cmd_wait1[7:0] < 8'(EVENT_COUNT))
        event_read1_addr = EVENT_ADDR_W'(cmd_wait1[7:0]);
      if (cmd_signal[7:0] < 8'(EVENT_COUNT))
        event_read2_addr = EVENT_ADDR_W'(cmd_signal[7:0]);
    end else begin
      if (task_wait0_q[wait_scan_slot_q][7:0] < 8'(EVENT_COUNT))
        event_read0_addr =
          EVENT_ADDR_W'(task_wait0_q[wait_scan_slot_q][7:0]);
      if (task_wait1_q[wait_scan_slot_q][7:0] < 8'(EVENT_COUNT))
        event_read1_addr =
          EVENT_ADDR_W'(task_wait1_q[wait_scan_slot_q][7:0]);
    end

    event_read3_kind_d = EVENT_READ3_NONE;
    event_read3_ref_d = NPU_EVENT_NONE;
    if (!abort_i && control_exec_task_valid &&
        (task_opcode_q[control_exec_slot_q] ==
         NPU_OPCODE_EVENT_REARM)) begin
      event_read3_kind_d = EVENT_READ3_REARM;
      event_read3_ref_d = control_rearm_current_ref;
    end else if (!abort_i && control_exec_task_valid &&
                 (task_opcode_q[control_exec_slot_q] ==
                  NPU_OPCODE_EVENT_REARM_RANGE)) begin
      event_read3_kind_d = EVENT_READ3_REARM_RANGE;
      event_read3_ref_d = 12'd0;
    end else if (!abort_i && control_rearm_range_active_q &&
                 (control_rearm_range_next_q <=
                  control_rearm_range_last_q)) begin
      event_read3_kind_d = EVENT_READ3_REARM_RANGE;
      event_read3_ref_d = {4'd0, control_rearm_range_next_q};
    end else if (!abort_i && axi_ctl_valid_i && axi_ctl_ready_o &&
                 (axi_ctl_op_i == NPU_CTL_WAIT) &&
                 !(|axi_ctl_arg0_i[63:8]) &&
                 !(|axi_ctl_arg1_hi_i) &&
                 (axi_ctl_arg0_i[7:0] != 8'hff) &&
                 (axi_ctl_arg0_i[7:0] < 8'(EVENT_COUNT))) begin
      event_read3_kind_d = EVENT_READ3_CTL_INITIAL;
      event_read3_ref_d = {4'd0, axi_ctl_arg0_i[7:0]};
    end else if (!abort_i && ctl_active_q && (ctl_op_q == NPU_CTL_WAIT) &&
                 ctl_wait_resolved_q) begin
      event_read3_kind_d = EVENT_READ3_CTL_POLL;
      event_read3_ref_d = ctl_arg0_q;
    end
    event_read3_valid = event_read3_kind_d != EVENT_READ3_NONE;
    event_read3_addr = '0;
    if (event_read3_ref_d[7:0] < 8'(EVENT_COUNT))
      event_read3_addr = EVENT_ADDR_W'(event_read3_ref_d[7:0]);

    event_read4_valid =
      !abort_i && event_query_valid_i &&
      (event_query_ref_i != NPU_EVENT_NONE) &&
      (event_query_ref_i[7:0] < 8'(EVENT_COUNT));
    event_read4_addr = '0;
    if (event_query_ref_i[7:0] < 8'(EVENT_COUNT))
      event_read4_addr = EVENT_ADDR_W'(event_query_ref_i[7:0]);
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      event_read3_kind_q <= EVENT_READ3_NONE;
      event_read3_ref_q <= NPU_EVENT_NONE;
      event_read3_rearm_slot_q <= '0;
      event_read3_rearm_command_id_q <= 12'd0;
      control_rearm_range_eval_valid_q <= 1'b0;
      control_rearm_range_eval_slot_q <= '0;
      control_rearm_range_eval_command_id_q <= 12'd0;
      control_rearm_range_eval_id_q <= 8'hff;
      control_rearm_range_eval_entry_q <= 7'd0;
      ctl_event_eval_valid_q <= 1'b0;
      ctl_event_eval_kind_q <= EVENT_READ3_NONE;
      ctl_event_eval_ref_q <= NPU_EVENT_NONE;
      ctl_event_eval_data_q <= EVENT_RESET_ENTRY;
      event_query_ref_q <= NPU_EVENT_NONE;
      event_query_cmd_capture_match_q <= 1'b0;
    end else if (abort_i) begin
      event_read3_kind_q <= EVENT_READ3_NONE;
      event_read3_ref_q <= NPU_EVENT_NONE;
      control_rearm_range_eval_valid_q <= 1'b0;
      control_rearm_range_eval_slot_q <= '0;
      control_rearm_range_eval_command_id_q <= 12'd0;
      control_rearm_range_eval_id_q <= 8'hff;
      control_rearm_range_eval_entry_q <= 7'd0;
      ctl_event_eval_valid_q <= 1'b0;
      ctl_event_eval_kind_q <= EVENT_READ3_NONE;
      ctl_event_eval_ref_q <= NPU_EVENT_NONE;
      ctl_event_eval_data_q <= EVENT_RESET_ENTRY;
      event_query_ref_q <= NPU_EVENT_NONE;
      event_query_cmd_capture_match_q <= 1'b0;
    end else begin
      event_read3_kind_q <= event_read3_valid
                          ? event_read3_kind_d : EVENT_READ3_NONE;
      control_rearm_range_eval_valid_q <= 1'b0;
      ctl_event_eval_valid_q <= 1'b0;
      if (event_read3_valid)
        event_read3_ref_q <= event_read3_ref_d;
      if (event_read3_rsp_valid && ctl_active_q &&
          ((event_read3_kind_q == EVENT_READ3_CTL_INITIAL) ||
           (event_read3_kind_q == EVENT_READ3_CTL_POLL))) begin
        ctl_event_eval_valid_q <= 1'b1;
        ctl_event_eval_kind_q <= event_read3_kind_q;
        ctl_event_eval_ref_q <= event_read3_ref_q;
        ctl_event_eval_data_q <= event_read3_data;
      end
      if (event_read3_rsp_valid &&
          (event_read3_kind_q == EVENT_READ3_REARM_RANGE)) begin
        control_rearm_range_eval_valid_q <= 1'b1;
        control_rearm_range_eval_slot_q <= event_read3_rearm_slot_q;
        control_rearm_range_eval_command_id_q <=
          event_read3_rearm_command_id_q;
        control_rearm_range_eval_id_q <= event_read3_ref_q[7:0];
        control_rearm_range_eval_entry_q <= event_read3_data[6:0];
      end
      if (axi_ctl_cancel_i && ctl_active_q)
        ctl_event_eval_valid_q <= 1'b0;
      if (event_read3_kind_d == EVENT_READ3_REARM) begin
        event_read3_rearm_slot_q <= control_exec_slot_q;
        event_read3_rearm_command_id_q <=
          task_command_id_q[control_exec_slot_q];
      end else if (event_read3_kind_d == EVENT_READ3_REARM_RANGE) begin
        if (control_exec_task_valid &&
            (task_opcode_q[control_exec_slot_q] ==
             NPU_OPCODE_EVENT_REARM_RANGE)) begin
          event_read3_rearm_slot_q <= control_exec_slot_q;
          event_read3_rearm_command_id_q <=
            task_command_id_q[control_exec_slot_q];
        end else begin
          event_read3_rearm_slot_q <= control_rearm_range_slot_q;
          event_read3_rearm_command_id_q <=
            control_rearm_range_command_id_q;
        end
      end
      event_query_cmd_capture_match_q <= 1'b0;
      if (event_read4_valid) begin
        event_query_ref_q <= event_query_ref_i;
        event_query_cmd_capture_match_q <= cmd_capture &&
          (event_query_ref_i[7:0] == cmd_signal[7:0]);
      end
    end
  end
  always_comb begin
    task_live_mask = '0;
    wait_task_found = 1'b0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      task_live_mask[slot] =
        (task_state_q[slot] != NPU_TASK_FREE) &&
        !terminal_state(task_state_q[slot]);
      if (task_state_q[slot] == NPU_TASK_WAIT_EVENT) begin
        wait_task_found = 1'b1;
      end
    end
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      order_blocked[slot] =
        |(task_predecessor_mask_q[slot] & task_live_mask);
    end
  end

  /* Classify the synchronous Event responses for one WAIT_EVENT task. */
  always_comb begin
    wait_scan_wait0_ref = wait_eval_wait0_ref_q;
    wait_scan_wait1_ref = wait_eval_wait1_ref_q;
    wait_scan_wait0_state = event_read0_data[2:0];
    wait_scan_wait1_state = event_read1_data[2:0];
    wait_scan_wait0_generation = event_read0_data[6:3];
    wait_scan_wait1_generation = event_read1_data[6:3];

    wait_scan_wait0_result = classify_wait_event(
      wait_scan_wait0_ref,
      wait_scan_wait0_generation,
      wait_scan_wait0_state,
      8'(EVENT_COUNT)
    );
    wait_scan_wait1_result = classify_wait_event(
      wait_scan_wait1_ref,
      wait_scan_wait1_generation,
      wait_scan_wait1_state,
      8'(EVENT_COUNT)
    );

    if (wait_eval_join_any_q) begin
      wait_eval_dependency_success_q =
        wait_scan_wait0_result[0] || wait_scan_wait1_result[0];
      wait_eval_dependency_failed_q =
        wait_scan_wait0_result[1] && wait_scan_wait1_result[1];
    end else begin
      wait_eval_dependency_success_q =
        wait_scan_wait0_result[0] && wait_scan_wait1_result[0];
      wait_eval_dependency_failed_q =
        wait_scan_wait0_result[1] || wait_scan_wait1_result[1];
    end
  end

  assign control_rearm_busy =
    control_rearm_eval_valid_q ||
    control_rearm_range_active_q ||
    control_rearm_range_rsp ||
    ((event_read3_kind_q == EVENT_READ3_REARM) &&
     event_read3_rsp_valid);

  assign control_rearm_range_rsp =
    control_rearm_range_eval_valid_q;
  assign control_rearm_range_success =
    control_rearm_range_rsp &&
    ((control_rearm_range_eval_entry_q[2:0] == NPU_EVENT_SUCCESS) ||
     (control_rearm_range_eval_entry_q[2:0] == NPU_EVENT_ERROR)) &&
    (task_state_q[control_rearm_range_eval_slot_q] == NPU_TASK_RUNNING) &&
    (task_command_id_q[control_rearm_range_eval_slot_q] ==
     control_rearm_range_eval_command_id_q) &&
    !event_has_live_waiter({control_rearm_range_eval_entry_q[6:3],
                            control_rearm_range_eval_id_q});

  always_comb begin
    control_rearm_eval_entry_valid =
      (control_rearm_eval_ref_q != NPU_EVENT_NONE) &&
      (control_rearm_eval_ref_q[7:0] < 8'(EVENT_COUNT)) &&
      (control_rearm_eval_entry_q[6:3] ==
       control_rearm_eval_ref_q[11:8]) &&
      ((control_rearm_eval_entry_q[2:0] == NPU_EVENT_SUCCESS) ||
       (control_rearm_eval_entry_q[2:0] == NPU_EVENT_ERROR));
    control_rearm_eval_success =
      control_rearm_eval_entry_valid &&
      (task_state_q[control_rearm_eval_slot_q] == NPU_TASK_RUNNING) &&
      (task_command_id_q[control_rearm_eval_slot_q] ==
       control_rearm_eval_command_id_q) &&
      !event_has_live_waiter(control_rearm_eval_ref_q) &&
      !(cmd_accept && cmd_accept_static_valid &&
        ((cmd_admit_wait0_resolved == control_rearm_eval_ref_q) ||
         (cmd_admit_wait1_resolved == control_rearm_eval_ref_q)));
  end

  always_comb begin
    event_write_candidate[0] = '0;
    event_write_candidate[1] = '0;
    event_write_candidate[2] = '0;
    event_write_candidate[3] = '0;
    event_write_candidate[0].valid = cmd_accept &&
        cmd_accept_static_valid &&
        (cmd_admit_signal_resolved != NPU_EVENT_NONE) &&
        !cmd_admit_is_inline_rearm_q;
    event_write_candidate[0].address = cmd_admit_signal_resolved[7:0];
    event_write_candidate[0].entry = {cmd_admit_command_id_q,
        cmd_admit_signal_resolved[11:8], NPU_EVENT_PENDING};
    event_write_candidate[1].valid = control_rearm_eval_valid_q &&
        control_rearm_eval_success;
    event_write_candidate[1].address = control_rearm_eval_ref_q[7:0];
    event_write_candidate[1].entry = {12'd0,
        control_rearm_eval_ref_q[11:8] + 1'b1, NPU_EVENT_FREE};
    event_write_candidate[2].valid = control_rearm_range_success;
    event_write_candidate[2].address = control_rearm_range_eval_id_q;
    event_write_candidate[2].entry = {12'd0,
        control_rearm_range_eval_entry_q[6:3] + 1'b1, NPU_EVENT_FREE};
    event_write_candidate[3].valid = event_publish_pending_valid_q;
    event_write_candidate[3].address =
        task_signal_q[event_publish_pending_slot_q][7:0];
    event_write_candidate[3].entry = {
        task_command_id_q[event_publish_pending_slot_q],
        task_signal_q[event_publish_pending_slot_q][11:8],
        (task_state_q[event_publish_pending_slot_q] == NPU_TASK_SUCCESS)
            ? NPU_EVENT_SUCCESS : NPU_EVENT_ERROR
    };
  end

  // Event 表只有一个写端口；保留 reservation、rearm、发布的固定优先级。
  npu_task_event_write_arbiter u_event_write_arbiter (
    .request_i(event_write_candidate), .valid_o(event_write_valid),
    .address_o(event_write_selected_addr), .entry_o(event_write_data),
    .rearm_grant_o(event_write_rearm_grant),
    .publish_grant_o(event_write_publish_grant)
  );
  assign event_write_addr = EVENT_ADDR_W'(event_write_selected_addr);

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      control_rearm_range_active_q <= 1'b0;
      control_rearm_range_next_q <= 8'd0;
      control_rearm_range_last_q <= 8'd0;
      control_rearm_range_slot_q <= '0;
      control_rearm_range_command_id_q <= 12'd0;
    end else if (abort_i) begin
      control_rearm_range_active_q <= 1'b0;
      control_rearm_range_next_q <= 8'd0;
      control_rearm_range_last_q <= 8'd0;
      control_rearm_range_slot_q <= '0;
      control_rearm_range_command_id_q <= 12'd0;
    end else begin
      if (control_exec_task_valid &&
          (task_opcode_q[control_exec_slot_q] ==
           NPU_OPCODE_EVENT_REARM_RANGE)) begin
        control_rearm_range_active_q <= 1'b1;
        control_rearm_range_next_q <= 8'd1;
        control_rearm_range_last_q <=
          task_signal_q[control_exec_slot_q][7:0];
        control_rearm_range_slot_q <= control_exec_slot_q;
        control_rearm_range_command_id_q <=
          task_command_id_q[control_exec_slot_q];
      end else if (control_rearm_range_active_q &&
                   (event_read3_kind_d == EVENT_READ3_REARM_RANGE) &&
                   (control_rearm_range_next_q <=
                    control_rearm_range_last_q)) begin
        control_rearm_range_next_q <= control_rearm_range_next_q + 1'b1;
      end

      if (control_rearm_range_rsp &&
          (!control_rearm_range_success ||
           (event_write_rearm_grant &&
            (control_rearm_range_eval_id_q ==
             control_rearm_range_last_q)))) begin
        control_rearm_range_active_q <= 1'b0;
      end
    end
  end

`ifndef SYNTHESIS
  /*
   * Keep an executable reference for the original generic response-cycle
   * forwarding rule.  The assertion proves that the shortened query path
   * remains field-for-field equivalent for every simulated arbitration
   * combination, including writes to a different Event index.
   */
  always_comb begin
    event_query_reference_data = event_read4_data;
    if (event_read4_rsp_valid && event_write_valid &&
        (event_query_ref_q[7:0] == event_write_addr)) begin
      event_query_reference_data = event_write_data;
    end

    event_query_reference_found = 1'b0;
    event_query_reference_state = NPU_EVENT_FREE;
    event_query_reference_producer = 12'd0;
    if (event_read4_rsp_valid &&
        (event_query_reference_data[6:3] ==
         event_query_ref_q[11:8]) &&
        (event_query_reference_data[2:0] != NPU_EVENT_FREE)) begin
      event_query_reference_found = 1'b1;
      event_query_reference_state = event_query_reference_data[2:0];
      event_query_reference_producer = event_query_reference_data[18:7];
    end
  end

  /* verilator lint_off SYNCASYNCNET */
  always_ff @(negedge clk_i) begin
    if (reset_n && !abort_i) begin
      assert ({event_query_found_o, event_query_state_o,
               event_query_producer_command_id_o} ===
              {event_query_reference_found, event_query_reference_state,
               event_query_reference_producer})
        else $fatal(1, "Event query forwarding shortcut diverged");
    end
  end
  /* verilator lint_on SYNCASYNCNET */
`endif

  assign rsp_o.cmd_accept_static_valid=cmd_accept_static_valid;
  assign rsp_o.cmd_admit_signal_resolved=cmd_admit_signal_resolved;
  assign rsp_o.cmd_admit_wait0_resolved=cmd_admit_wait0_resolved;
  assign rsp_o.cmd_admit_wait1_resolved=cmd_admit_wait1_resolved;
  assign cmd_static_valid_o=cmd_static_valid;
  assign cmd_uses_external_desc_o=cmd_uses_external_desc;
  assign control_rearm_busy_o=control_rearm_busy;
  assign rsp_o.control_rearm_eval_success=control_rearm_eval_success;
  assign rsp_o.control_rearm_range_eval_command_id_q=control_rearm_range_eval_command_id_q;
  assign rsp_o.control_rearm_range_eval_id_q=control_rearm_range_eval_id_q;
  assign rsp_o.control_rearm_range_last_q=control_rearm_range_last_q;
  assign rsp_o.control_rearm_range_rsp=control_rearm_range_rsp;
  assign rsp_o.control_rearm_range_success=control_rearm_range_success;
  assign rsp_o.ctl_event_eval_data_q=ctl_event_eval_data_q;
  assign rsp_o.ctl_event_eval_kind_q=ctl_event_eval_kind_q;
  assign rsp_o.ctl_event_eval_ref_q=ctl_event_eval_ref_q;
  assign rsp_o.ctl_event_eval_valid_q=ctl_event_eval_valid_q;
  assign rsp_o.ctl_fence_pending=ctl_fence_pending;
  assign rsp_o.ctl_fence_scan_last=ctl_fence_scan_last;
  assign rsp_o.ctl_fence_scan_next_status=ctl_fence_scan_next_status;
  assign rsp_o.event_query_found_o=event_query_found_o;
  assign rsp_o.event_query_producer_command_id_o=event_query_producer_command_id_o;
  assign rsp_o.event_query_state_o=event_query_state_o;
  assign rsp_o.event_read0_valid=event_read0_valid;
  assign rsp_o.event_read1_valid=event_read1_valid;
  assign rsp_o.event_read2_valid=event_read2_valid;
  assign rsp_o.event_read3_kind_q=event_read3_kind_q;
  assign rsp_o.event_read3_rearm_command_id_q=event_read3_rearm_command_id_q;
  assign rsp_o.event_read3_ref_q=event_read3_ref_q;
  assign rsp_o.event_read3_valid=event_read3_valid;
  assign rsp_o.event_read4_valid=event_read4_valid;
  assign event_write_data_o=event_write_data;
  assign rsp_o.event_write_publish_grant=event_write_publish_grant;
  assign rsp_o.event_write_rearm_grant=event_write_rearm_grant;
  assign event_write_valid_o=event_write_valid;
  assign free_found_o=free_found;
  assign rsp_o.lookup_busy_comb=lookup_busy_comb;
  assign rsp_o.wait_eval_dependency_failed_q=wait_eval_dependency_failed_q;
  assign rsp_o.wait_eval_dependency_success_q=wait_eval_dependency_success_q;
  assign rsp_o.wait_task_found=wait_task_found;
endmodule
