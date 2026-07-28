module npu_task_scheduler #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned EVENT_COUNT = 255,
  localparam int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS)
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          enable_i,
  input  logic          quiesce_i,
  input  logic          abort_i,

  input  logic          cfe_cmd_valid_i,
  output logic          cfe_cmd_ready_o,
  input  logic [127:0]  cfe_cmd_i,

  input  logic [47:0]   input_base_i,
  input  logic [47:0]   weight_base_i,
  input  logic [47:0]   work_base_i,
  input  logic [47:0]   output_base_i,
  input  logic [47:0]   kv_base_i,
  input  logic [19:0]   param_l1_base_i,

  input  logic          cmd_id_lookup_valid_i,
  output logic          cmd_id_lookup_ready_o,
  input  logic [9:0]    cmd_id_lookup_id_i,
  output logic          cmd_id_lookup_rsp_valid_o,
  output logic          cmd_id_busy_o,

  output logic          dma_task_valid_o,
  input  logic          dma_task_ready_i,
  output logic [7:0]    dma_task_opcode_o,
  output logic [11:0]   dma_task_command_id_o,
  output logic [2047:0] dma_task_desc_flat_o,
  input  logic          dma_done_valid_i,
  output logic          dma_done_ready_o,
  input  logic [11:0]   dma_done_command_id_i,
  input  logic [7:0]    dma_done_status_i,
  input  logic [47:0]   dma_done_fault_addr_i,
  input  logic [63:0]   dma_done_progress_i,

  output logic          matrix_task_valid_o,
  input  logic          matrix_task_ready_i,
  output logic [7:0]    matrix_task_opcode_o,
  output logic [11:0]   matrix_task_command_id_o,
  output logic [2047:0] matrix_task_desc_flat_o,
  input  logic          matrix_done_valid_i,
  output logic          matrix_done_ready_o,
  input  logic [11:0]   matrix_done_command_id_i,
  input  logic [7:0]    matrix_done_status_i,
  input  logic [47:0]   matrix_done_fault_addr_i,
  input  logic [63:0]   matrix_done_progress_i,

  output logic          vector_task_valid_o,
  input  logic          vector_task_ready_i,
  output logic [7:0]    vector_task_opcode_o,
  output logic [11:0]   vector_task_command_id_o,
  output logic [2047:0] vector_task_desc_flat_o,
  input  logic          vector_done_valid_i,
  output logic          vector_done_ready_o,
  input  logic [11:0]   vector_done_command_id_i,
  input  logic [7:0]    vector_done_status_i,
  input  logic [47:0]   vector_done_fault_addr_i,
  input  logic [63:0]   vector_done_progress_i,

  output logic          complex_task_valid_o,
  input  logic          complex_task_ready_i,
  output logic [7:0]    complex_task_opcode_o,
  output logic [11:0]   complex_task_command_id_o,
  output logic [2047:0] complex_task_desc_flat_o,
  input  logic          complex_done_valid_i,
  output logic          complex_done_ready_o,
  input  logic [11:0]   complex_done_command_id_i,
  input  logic [7:0]    complex_done_status_i,
  input  logic [47:0]   complex_done_fault_addr_i,
  input  logic [63:0]   complex_done_progress_i,

  output logic          completion_valid_o,
  input  logic          completion_ready_i,
  output logic [11:0]   completion_command_id_o,
  output logic [3:0]    completion_engine_o,
  output logic [7:0]    completion_opcode_o,
  output logic [7:0]    completion_status_o,
  output logic [47:0]   completion_fault_addr_o,
  output logic [63:0]   completion_progress_o,
  output logic          completion_irq_success_o,
  output logic          completion_irq_error_o,

  input  logic          axi_ctl_valid_i,
  output logic          axi_ctl_ready_o,
  input  logic [1:0]    axi_ctl_op_i,
  input  logic [63:0]   axi_ctl_arg0_i,
  input  logic [63:0]   axi_ctl_arg1_i,
  input  logic          axi_ctl_cancel_i,
  output logic          axi_ctl_rsp_valid_o,
  input  logic          axi_ctl_rsp_ready_i,
  output logic [63:0]   axi_ctl_rsp_data_o,

  input  logic          event_query_valid_i,
  input  logic [11:0]   event_query_ref_i,
  output logic          event_query_found_o,
  output logic [2:0]    event_query_state_o,
  output logic [11:0]   event_query_producer_command_id_o,

  input  logic          task_query_valid_i,
  input  logic [11:0]   task_query_command_id_i,
  output logic          task_query_found_o,
  output logic [3:0]    task_query_state_o,
  output logic [7:0]    task_query_status_o,
  output logic [47:0]   task_query_fault_addr_o,
  output logic [63:0]   task_query_progress_o,
  output logic [31:0]   task_query_user_tag_o,
  output logic [11:0]   task_query_signal_event_o,
  output logic [31:0]   task_query_error_info_o,
  output logic [15:0]   task_query_done_flags_o,

  input  logic          task_ack_valid_i,
  input  logic [11:0]   task_ack_command_id_i,
  output logic          task_ack_ready_o,

  output logic          scheduler_idle_o,
  output logic          scheduler_quiescent_o,
  output logic [15:0]   task_occupancy_o
);
  import npu_rtl_pkg::*;

  logic [3:0]    task_state_q        [TASK_SLOTS];
  logic [11:0]   task_command_id_q   [TASK_SLOTS];
  logic [3:0]    task_engine_q       [TASK_SLOTS];
  logic [7:0]    task_opcode_q       [TASK_SLOTS];
  logic [11:0]   task_header_flags_q [TASK_SLOTS];
  logic [11:0]   task_wait0_q        [TASK_SLOTS];
  logic [11:0]   task_wait1_q        [TASK_SLOTS];
  logic [11:0]   task_signal_q       [TASK_SLOTS];
  logic [63:0]   task_submit_seq_q   [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] task_predecessor_mask_q [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] released_slots_q;
  logic [TASK_SLOTS-1:0] released_slots_d;
  /*
   * Keep the submitted instruction and its address-base snapshot instead of
   * a 2048-bit expanded descriptor per slot.  The snapshot preserves the
   * values seen at submission even if software changes the CSRs later.
   */
  logic [127:0]  task_cmd_q           [TASK_SLOTS];
  logic [47:0]   task_input_base_q    [TASK_SLOTS];
  logic [47:0]   task_weight_base_q   [TASK_SLOTS];
  logic [47:0]   task_work_base_q     [TASK_SLOTS];
  logic [47:0]   task_output_base_q   [TASK_SLOTS];
  logic [47:0]   task_kv_base_q       [TASK_SLOTS];
  logic [19:0]   task_param_l1_base_q [TASK_SLOTS];
  logic [7:0]    task_status_q       [TASK_SLOTS];
  logic [47:0]   task_fault_addr_q   [TASK_SLOTS];
  logic [63:0]   task_progress_q     [TASK_SLOTS];
  logic [31:0]   task_error_info_q   [TASK_SLOTS];
  logic [15:0]   task_done_flags_q   [TASK_SLOTS];
  logic          task_notify_q       [TASK_SLOTS];
  logic          task_event_published_q [TASK_SLOTS];

  logic [2:0] event_state_q      [EVENT_COUNT];
  logic [3:0] event_generation_q [EVENT_COUNT];
  logic [11:0] event_producer_q  [EVENT_COUNT];

  logic [63:0] submit_seq_q;
  logic        dma_active_q;
  logic        matrix_active_q;
  logic        vector_active_q;
  logic        complex_active_q;
  logic [TASK_IDX_W-1:0] dma_active_slot_q;
  logic [TASK_IDX_W-1:0] matrix_active_slot_q;
  logic [TASK_IDX_W-1:0] vector_active_slot_q;
  logic [TASK_IDX_W-1:0] complex_active_slot_q;
  logic dma_dispatch_valid_q;
  logic matrix_dispatch_valid_q;
  logic vector_dispatch_valid_q;
  logic complex_dispatch_valid_q;
  logic [TASK_IDX_W-1:0] dma_dispatch_slot_q;
  logic [TASK_IDX_W-1:0] matrix_dispatch_slot_q;
  logic [TASK_IDX_W-1:0] vector_dispatch_slot_q;
  logic [TASK_IDX_W-1:0] complex_dispatch_slot_q;
  logic [7:0] dma_dispatch_opcode_q;
  logic [7:0] matrix_dispatch_opcode_q;
  logic [7:0] vector_dispatch_opcode_q;
  logic [7:0] complex_dispatch_opcode_q;
  logic [11:0] dma_dispatch_command_id_q;
  logic [11:0] matrix_dispatch_command_id_q;
  logic [11:0] vector_dispatch_command_id_q;
  logic [11:0] complex_dispatch_command_id_q;
  logic [2047:0] dma_dispatch_desc_q;
  logic [2047:0] matrix_dispatch_desc_q;
  logic [2047:0] vector_dispatch_desc_q;
  logic [2047:0] complex_dispatch_desc_q;
  logic ctl_active_q;
  logic [1:0] ctl_op_q;
  logic [11:0] ctl_arg0_q;
  logic [31:0] ctl_arg1_q;
  logic [31:0] ctl_wait_count_q;
  logic ctl_rsp_valid_q;
  logic [63:0] ctl_rsp_data_q;
  logic ctl_ack_release_q;
  logic [TASK_IDX_W-1:0] ctl_ack_slot_q;
  logic [TASK_SLOTS-1:0] ctl_fence_target_q;
  logic [63:0] ctl_fence_target_seq_q [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] ctl_fence_snapshot_terminal_q;
  logic [7:0] ctl_fence_snapshot_status_q [TASK_SLOTS];
  logic [TASK_IDX_W-1:0] ctl_fence_scan_slot_q;
  logic [7:0] ctl_fence_status_q;
  logic [63:0] ctl_fence_failure_seq_q;

  logic free_found;
  logic [TASK_IDX_W-1:0] free_slot;
  logic lookup_busy_comb;
  logic lookup_busy_q;

  logic completion_found;
  logic [TASK_IDX_W-1:0] completion_select;
  logic completion_hold_valid_q;
  logic [TASK_IDX_W-1:0] completion_hold_slot_q;
  logic event_publish_found;
  logic [TASK_IDX_W-1:0] event_publish_select;
  logic event_publish_pending_valid_q;
  logic [TASK_IDX_W-1:0] event_publish_pending_slot_q;
  logic query_found;
  logic [TASK_IDX_W-1:0] query_select;
  logic ctl_query_found;
  logic [TASK_IDX_W-1:0] ctl_query_select;
  logic ack_found;
  logic [TASK_IDX_W-1:0] ack_select;

  logic control_select_found;
  logic [TASK_SLOTS-1:0] completion_eligible_mask;
  logic [TASK_SLOTS-1:0] event_publish_eligible_mask;
  logic [TASK_SLOTS-1:0] control_eligible_mask;
  logic [TASK_IDX_W-1:0] select_scan_slot_q;
  logic [TASK_SLOTS-1:0] completion_scan_mask_q;
  logic [TASK_SLOTS-1:0] event_publish_scan_mask_q;
  logic [TASK_SLOTS-1:0] control_scan_mask_q;
  logic completion_scan_dirty_q;
  logic event_publish_scan_dirty_q;
  logic control_scan_dirty_q;
  logic completion_scan_best_valid_q;
  logic event_publish_scan_best_valid_q;
  logic control_scan_best_valid_q;
  logic [TASK_IDX_W-1:0] completion_scan_best_slot_q;
  logic [TASK_IDX_W-1:0] event_publish_scan_best_slot_q;
  logic [TASK_IDX_W-1:0] control_scan_best_slot_q;
  logic [63:0] completion_scan_best_seq_q;
  logic [63:0] event_publish_scan_best_seq_q;
  logic [63:0] control_scan_best_seq_q;
  logic completion_scan_current_valid;
  logic event_publish_scan_current_valid;
  logic control_scan_current_valid;
  logic completion_scan_winner_valid;
  logic event_publish_scan_winner_valid;
  logic control_scan_winner_valid;
  logic [TASK_IDX_W-1:0] completion_scan_winner_slot;
  logic [TASK_IDX_W-1:0] event_publish_scan_winner_slot;
  logic [TASK_IDX_W-1:0] control_scan_winner_slot;
  logic [63:0] completion_scan_winner_seq;
  logic [63:0] event_publish_scan_winner_seq;
  logic [63:0] control_scan_winner_seq;
  logic completion_scan_round_dirty;
  logic event_publish_scan_round_dirty;
  logic control_scan_round_dirty;
  logic control_exec_valid_q;
  logic [TASK_IDX_W-1:0] control_exec_slot_q;
  logic [63:0] control_exec_seq_q;
  logic control_exec_task_valid;

  logic order_blocked      [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] task_live_mask;
  logic wait_task_found;
  logic [TASK_IDX_W-1:0] wait_scan_slot_q;
  logic [11:0] wait_scan_wait0_ref;
  logic [11:0] wait_scan_wait1_ref;
  logic [2:0] wait_scan_wait0_state;
  logic [2:0] wait_scan_wait1_state;
  logic [3:0] wait_scan_wait0_generation;
  logic [3:0] wait_scan_wait1_generation;
  logic [1:0] wait_scan_wait0_result;
  logic [1:0] wait_scan_wait1_result;
  logic wait_scan_forward_valid;
  logic [11:0] wait_scan_forward_ref;
  logic [2:0] wait_scan_forward_state;
  logic wait_scan_dependency_success;
  logic wait_scan_dependency_failed;
  logic wait_eval_valid_q;
  logic [TASK_IDX_W-1:0] wait_eval_slot_q;
  logic [63:0] wait_eval_seq_q;
  logic wait_eval_dependency_success_q;
  logic wait_eval_dependency_failed_q;
  logic [TASK_SLOTS-1:0] cmd_predecessor_mask;
  logic event_resources_valid;
  logic cmd_static_valid;
  logic cmd_capture;
  logic cmd_accept;
  logic event_query_ref_valid;
  logic ctl_wait_event_found;
  logic ctl_wait_event_terminal;
  logic [2:0] ctl_wait_event_state;
  logic [11:0] ctl_wait_event_producer;
  logic ctl_fence_pending;
  logic [TASK_SLOTS-1:0] ctl_fence_accept_target;
  logic [TASK_SLOTS-1:0] ctl_fence_scan_next_target;
  logic [7:0] ctl_fence_scan_next_status;
  logic [63:0] ctl_fence_scan_next_failure_seq;
  logic ctl_fence_scan_current_done;
  logic [7:0] ctl_fence_scan_current_status;
  logic [63:0] ctl_fence_scan_current_seq;
  logic ctl_fence_scan_last;
  logic [11:0] cmd_command_id;
  logic [3:0] cmd_engine;
  logic [7:0] cmd_opcode;
  logic [11:0] cmd_header_flags;
  logic [11:0] cmd_wait0;
  logic [11:0] cmd_wait1;
  logic [11:0] cmd_signal;
  logic [11:0] cmd_wait0_resolved;
  logic [11:0] cmd_wait1_resolved;
  logic [11:0] cmd_signal_resolved;
  logic cmd_is_inline_rearm;
  logic cmd_admit_valid_q;
  logic [TASK_IDX_W-1:0] cmd_admit_slot_q;
  logic [11:0] cmd_admit_command_id_q;
  logic [3:0] cmd_admit_engine_q;
  logic [7:0] cmd_admit_opcode_q;
  logic [11:0] cmd_admit_header_flags_q;
  logic [11:0] cmd_admit_wait0_q;
  logic [11:0] cmd_admit_wait1_q;
  logic [11:0] cmd_admit_signal_q;
  logic cmd_admit_static_valid_q;
  logic cmd_admit_is_inline_rearm_q;
  logic [TASK_SLOTS-1:0] cmd_admit_predecessor_mask_q;
  logic [127:0] cmd_admit_cmd_q;
  logic [47:0] cmd_admit_input_base_q;
  logic [47:0] cmd_admit_weight_base_q;
  logic [47:0] cmd_admit_work_base_q;
  logic [47:0] cmd_admit_output_base_q;
  logic [47:0] cmd_admit_kv_base_q;
  logic [19:0] cmd_admit_param_l1_base_q;
  logic inline_desc_valid;
  logic [3:0] inline_engine;
  logic [7:0] inline_opcode;
  logic decode_pending_valid_q;
  logic [3:0] decode_pending_engine_q;
  logic [TASK_IDX_W-1:0] decode_pending_slot_q;
  logic [7:0] decode_pending_opcode_q;
  logic [11:0] decode_pending_command_id_q;
  logic [127:0] decode_pending_cmd_q;
  logic [47:0] decode_pending_input_base_q;
  logic [47:0] decode_pending_weight_base_q;
  logic [47:0] decode_pending_work_base_q;
  logic [47:0] decode_pending_output_base_q;
  logic [47:0] decode_pending_kv_base_q;
  logic [19:0] decode_pending_param_l1_base_q;
  logic [2047:0] decode_pending_desc_flat;
  logic decode_scan_active_q;
  logic [TASK_IDX_W-1:0] decode_scan_slot_q;
  logic decode_scan_best_valid_q;
  logic [TASK_IDX_W-1:0] decode_scan_best_slot_q;
  logic [63:0] decode_scan_best_seq_q;
  logic [3:0] decode_scan_current_engine;
  logic decode_scan_current_eligible;
  logic decode_scan_best_eligible;
  logic decode_scan_winner_valid;
  logic [TASK_IDX_W-1:0] decode_scan_winner_slot;
  logic [3:0] decode_scan_winner_engine;
  logic decode_pending_task_valid;
  logic [11:0] control_rearm_current_ref;
  logic [3:0] control_rearm_next_generation;

  assign cmd_command_id   = npu_cmd_command_id(cfe_cmd_i);
  assign cmd_engine       = inline_engine;
  assign cmd_opcode       = inline_opcode;
  assign cmd_header_flags = npu_cmd_header_flags(cfe_cmd_i);
  assign cmd_wait0        = npu_cmd_wait0(cfe_cmd_i);
  assign cmd_wait1        = npu_cmd_wait1(cfe_cmd_i);
  assign cmd_signal       = npu_cmd_signal(cfe_cmd_i);
  assign cmd_is_inline_rearm =
    (cmd_engine == NPU_ENGINE_CONTROL) &&
    (cmd_opcode == NPU_OPCODE_EVENT_REARM);

  /* verilator lint_off PINCONNECTEMPTY */
  npu_inline_desc_decode u_inline_desc_decode (
    .cmd_i(cfe_cmd_i),
    .input_base_i(input_base_i),
    .weight_base_i(weight_base_i),
    .work_base_i(work_base_i),
    .output_base_i(output_base_i),
    .kv_base_i(kv_base_i),
    .param_l1_base_i(param_l1_base_i),
    .valid_o(inline_desc_valid),
    .engine_o(inline_engine),
    .opcode_o(inline_opcode),
    .desc_flat_o()
  );

  /*
   * Task selection writes a narrow snapshot first.  One shared decoder then
   * expands that snapshot and writes the selected engine's dispatch register.
   * Engine work lasts many cycles, so serializing this expansion removes four
   * wide decoder cones without constraining concurrent engine execution.
   */
  npu_inline_desc_decode u_task_desc_decode (
    .cmd_i(decode_pending_cmd_q),
    .input_base_i(decode_pending_input_base_q),
    .weight_base_i(decode_pending_weight_base_q),
    .work_base_i(decode_pending_work_base_q),
    .output_base_i(decode_pending_output_base_q),
    .kv_base_i(decode_pending_kv_base_q),
    .param_l1_base_i(decode_pending_param_l1_base_q),
    .valid_o(),
    .engine_o(),
    .opcode_o(),
    .desc_flat_o(decode_pending_desc_flat)
  );
  /* verilator lint_on PINCONNECTEMPTY */

  function automatic logic terminal_state(input logic [3:0] state);
    return (state == NPU_TASK_SUCCESS) || (state == NPU_TASK_ERROR);
  endfunction

  function automatic logic event_has_live_waiter(
    input logic [11:0] event_ref
  );
    logic found;
    begin
      found = 1'b0;
      if (event_ref != NPU_EVENT_NONE) begin
        for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
          if ((task_state_q[slot] != NPU_TASK_FREE) &&
              !terminal_state(task_state_q[slot]) &&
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

  function automatic logic [3:0] software_task_state(input logic [3:0] state);
    if (state == NPU_TASK_FREE) begin
      return 4'd0;
    end
    if (state == NPU_TASK_RUNNING) begin
      return 4'd2;
    end
    if (terminal_state(state)) begin
      return 4'd3;
    end
    return 4'd1;
  endfunction

  function automatic logic task_status_valid(input logic [7:0] status);
    return status <= NPU_STATUS_ADDR_OVERLAP;
  endfunction

  function automatic logic [31:0] make_error_info(
    input logic [3:0] stage,
    input logic [7:0] status,
    input logic [7:0] opcode
  );
    return {stage, 4'd0, status, 8'hff, opcode};
  endfunction

  function automatic logic engine_mask_selected(
    input logic [3:0] engine,
    input logic [3:0] engine_mask
  );
    unique case (engine)
      NPU_ENGINE_DMA:     return engine_mask[0];
      NPU_ENGINE_MATRIX:  return engine_mask[1];
      NPU_ENGINE_VECTOR:  return engine_mask[2];
      NPU_ENGINE_COMPLEX: return engine_mask[3];
      default:            return 1'b0;
    endcase
  endfunction

  function automatic logic dispatch_engine_available(
    input logic [3:0] engine
  );
    unique case (engine)
      NPU_ENGINE_DMA:
        return !dma_active_q && !dma_dispatch_valid_q;
      NPU_ENGINE_MATRIX:
        return !matrix_active_q && !matrix_dispatch_valid_q;
      NPU_ENGINE_VECTOR:
        return !vector_active_q && !vector_dispatch_valid_q;
      NPU_ENGINE_COMPLEX:
        return !complex_active_q && !complex_dispatch_valid_q;
      default:
        return 1'b0;
    endcase
  endfunction

  /*
   * Return {failed, successful} for one Event reference.  The table lookup
   * is performed outside this function so the dependency scanner performs
   * two indexed reads regardless of the number of task slots.
   */
  function automatic logic [1:0] classify_wait_event(
    input logic [11:0] event_ref,
    input logic [3:0] event_generation,
    input logic [2:0] event_state
  );
    if (event_ref == NPU_EVENT_NONE) begin
      return 2'b01;
    end
    if (event_ref[7:0] >= 8'(EVENT_COUNT)) begin
      return 2'b10;
    end
    if (event_generation != event_ref[11:8]) begin
      return 2'b10;
    end
    if (event_state == NPU_EVENT_SUCCESS) begin
      return 2'b01;
    end
    if ((event_state == NPU_EVENT_FREE) ||
        (event_state == NPU_EVENT_ERROR)) begin
      return 2'b10;
    end
    return 2'b00;
  endfunction

  always_comb begin
    free_found = 1'b0;
    free_slot  = '0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      if (!free_found && (task_state_q[slot] == NPU_TASK_FREE)) begin
        free_found = 1'b1;
        free_slot  = TASK_IDX_W'(slot);
      end
    end
  end

  always_comb begin
    event_query_ref_valid = 1'b0;
    event_query_found_o = 1'b0;
    event_query_state_o = NPU_EVENT_FREE;
    event_query_producer_command_id_o = 12'd0;
    if ((event_query_ref_i != NPU_EVENT_NONE)
        && (event_query_ref_i[7:0] < 8'(EVENT_COUNT))) begin
      event_query_ref_valid =
        event_generation_q[event_query_ref_i[7:0]] ==
        event_query_ref_i[11:8];
      if (event_query_valid_i && event_query_ref_valid
          && (event_state_q[event_query_ref_i[7:0]] != NPU_EVENT_FREE)) begin
        event_query_found_o = 1'b1;
        event_query_state_o = event_state_q[event_query_ref_i[7:0]];
        event_query_producer_command_id_o =
          event_producer_q[event_query_ref_i[7:0]];
      end
    end
  end

  always_comb begin
    ctl_wait_event_found    = 1'b0;
    ctl_wait_event_terminal = 1'b0;
    ctl_wait_event_state    = NPU_EVENT_FREE;
    ctl_wait_event_producer = 12'd0;
    if ((ctl_arg0_q != NPU_EVENT_NONE)
        && (ctl_arg0_q[7:0] < 8'(EVENT_COUNT))
        && (event_generation_q[ctl_arg0_q[7:0]] == ctl_arg0_q[11:8])
        && (event_state_q[ctl_arg0_q[7:0]] != NPU_EVENT_FREE)) begin
      ctl_wait_event_found = 1'b1;
      ctl_wait_event_state = event_state_q[ctl_arg0_q[7:0]];
      ctl_wait_event_terminal =
        (event_state_q[ctl_arg0_q[7:0]] == NPU_EVENT_SUCCESS)
        || (event_state_q[ctl_arg0_q[7:0]] == NPU_EVENT_ERROR);
      ctl_wait_event_producer = event_producer_q[ctl_arg0_q[7:0]];
    end
  end

  always_comb begin
    ctl_fence_accept_target = '0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      ctl_fence_accept_target[slot] =
        (task_state_q[slot] != NPU_TASK_FREE)
        && engine_mask_selected(task_engine_q[slot],
                                axi_ctl_arg0_i[3:0]);
    end
  end

  always_comb begin
    ctl_fence_pending = 1'b0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      if (ctl_fence_target_q[slot]
          && !ctl_fence_snapshot_terminal_q[slot]
          && (task_state_q[slot] != NPU_TASK_FREE)
          && (task_submit_seq_q[slot] ==
              ctl_fence_target_seq_q[slot])
          && !terminal_state(task_state_q[slot])) begin
        ctl_fence_pending = 1'b1;
      end
    end
  end

  /*
   * AXI FENCE examines one captured task slot per cycle.  The terminal
   * snapshot retains a task result if software acknowledges that task on
   * the same edge that accepts the FENCE request.  A later slot reuse is
   * rejected by the captured submission sequence.
   */
  always_comb begin
    ctl_fence_scan_next_target = ctl_fence_target_q;
    ctl_fence_scan_next_status = ctl_fence_status_q;
    ctl_fence_scan_next_failure_seq = ctl_fence_failure_seq_q;
    ctl_fence_scan_current_done = 1'b0;
    ctl_fence_scan_current_status = NPU_STATUS_SUCCESS;
    ctl_fence_scan_current_seq =
      ctl_fence_target_seq_q[ctl_fence_scan_slot_q];
    ctl_fence_scan_last =
      ctl_fence_scan_slot_q == TASK_IDX_W'(TASK_SLOTS - 1);

    if (ctl_fence_target_q[ctl_fence_scan_slot_q]) begin
      if (ctl_fence_snapshot_terminal_q[ctl_fence_scan_slot_q]) begin
        ctl_fence_scan_current_done = 1'b1;
        ctl_fence_scan_current_status =
          ctl_fence_snapshot_status_q[ctl_fence_scan_slot_q];
      end else if ((task_state_q[ctl_fence_scan_slot_q] == NPU_TASK_FREE)
                   || (task_submit_seq_q[ctl_fence_scan_slot_q] !=
                       ctl_fence_target_seq_q[ctl_fence_scan_slot_q])) begin
        ctl_fence_scan_current_done = 1'b1;
      end else if (terminal_state(
                     task_state_q[ctl_fence_scan_slot_q])) begin
        ctl_fence_scan_current_done = 1'b1;
        ctl_fence_scan_current_status =
          task_status_q[ctl_fence_scan_slot_q];
      end

      if (ctl_fence_scan_current_done) begin
        ctl_fence_scan_next_target[ctl_fence_scan_slot_q] = 1'b0;
        if ((ctl_fence_scan_current_status != NPU_STATUS_SUCCESS)
            && (ctl_fence_scan_current_seq <
                ctl_fence_scan_next_failure_seq)) begin
          ctl_fence_scan_next_status = ctl_fence_scan_current_status;
          ctl_fence_scan_next_failure_seq = ctl_fence_scan_current_seq;
        end
      end
    end
  end

  assign cmd_static_valid =
    event_resources_valid && inline_desc_valid;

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

  always_comb begin
    cmd_wait0_resolved = cmd_wait0;
    cmd_wait1_resolved = cmd_wait1;
    cmd_signal_resolved = cmd_signal;
    if ((cmd_wait0 != NPU_EVENT_NONE) &&
        (cmd_wait0[7:0] < 8'(EVENT_COUNT))) begin
      cmd_wait0_resolved =
        {event_generation_q[cmd_wait0[7:0]], cmd_wait0[7:0]};
    end
    if ((cmd_wait1 != NPU_EVENT_NONE) &&
        (cmd_wait1[7:0] < 8'(EVENT_COUNT))) begin
      cmd_wait1_resolved =
        {event_generation_q[cmd_wait1[7:0]], cmd_wait1[7:0]};
    end
    if ((cmd_signal != NPU_EVENT_NONE) &&
        (cmd_signal[7:0] < 8'(EVENT_COUNT))) begin
      cmd_signal_resolved =
        {event_generation_q[cmd_signal[7:0]], cmd_signal[7:0]};
    end

    event_resources_valid = 1'b1;
    if (cmd_wait0 != NPU_EVENT_NONE) begin
      if ((cmd_wait0[7:0] >= 8'(EVENT_COUNT)) ||
          (event_state_q[cmd_wait0[7:0]] == NPU_EVENT_FREE)) begin
        event_resources_valid = 1'b0;
      end
    end
    if (cmd_wait1 != NPU_EVENT_NONE) begin
      if ((cmd_wait1[7:0] >= 8'(EVENT_COUNT)) ||
          (event_state_q[cmd_wait1[7:0]] == NPU_EVENT_FREE)) begin
        event_resources_valid = 1'b0;
      end
    end

    if (cmd_is_inline_rearm) begin
      if ((cmd_wait0 != NPU_EVENT_NONE) ||
          (cmd_wait1 != NPU_EVENT_NONE) ||
          (cmd_signal == NPU_EVENT_NONE) ||
          (cmd_signal[7:0] >= 8'(EVENT_COUNT)) ||
          !((event_state_q[cmd_signal[7:0]] == NPU_EVENT_SUCCESS) ||
            (event_state_q[cmd_signal[7:0]] == NPU_EVENT_ERROR)) ||
          event_has_live_waiter(cmd_signal_resolved)) begin
        event_resources_valid = 1'b0;
      end
    end else if (cmd_signal != NPU_EVENT_NONE) begin
      if ((cmd_signal[7:0] >= 8'(EVENT_COUNT)) ||
          (event_state_q[cmd_signal[7:0]] != NPU_EVENT_FREE) ||
          event_has_live_waiter(cmd_signal_resolved) ||
          (cmd_signal_resolved == cmd_wait0_resolved) ||
          (cmd_signal_resolved == cmd_wait1_resolved)) begin
        event_resources_valid = 1'b0;
      end
    end
  end

  assign control_rearm_current_ref = task_signal_q[control_exec_slot_q];
  assign control_rearm_next_generation =
    task_signal_q[control_exec_slot_q][11:8] + 1'b1;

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

  /*
   * Inspect one WAIT_EVENT slot per cycle.  Event publication is forwarded
   * into the current table reads, avoiding another full scan when an Event
   * becomes terminal on this edge.  A registered decision separates the
   * Event-table reads from the task-state write controls.
   */
  always_comb begin
    wait_scan_wait0_ref = task_wait0_q[wait_scan_slot_q];
    wait_scan_wait1_ref = task_wait1_q[wait_scan_slot_q];
    wait_scan_wait0_state = NPU_EVENT_FREE;
    wait_scan_wait1_state = NPU_EVENT_FREE;
    wait_scan_wait0_generation = 4'd0;
    wait_scan_wait1_generation = 4'd0;

    if ((wait_scan_wait0_ref != NPU_EVENT_NONE) &&
        (wait_scan_wait0_ref[7:0] < 8'(EVENT_COUNT))) begin
      wait_scan_wait0_state =
        event_state_q[wait_scan_wait0_ref[7:0]];
      wait_scan_wait0_generation =
        event_generation_q[wait_scan_wait0_ref[7:0]];
    end
    if ((wait_scan_wait1_ref != NPU_EVENT_NONE) &&
        (wait_scan_wait1_ref[7:0] < 8'(EVENT_COUNT))) begin
      wait_scan_wait1_state =
        event_state_q[wait_scan_wait1_ref[7:0]];
      wait_scan_wait1_generation =
        event_generation_q[wait_scan_wait1_ref[7:0]];
    end

    wait_scan_forward_valid = event_publish_pending_valid_q;
    wait_scan_forward_ref = NPU_EVENT_NONE;
    wait_scan_forward_state = NPU_EVENT_FREE;
    if (event_publish_pending_valid_q) begin
      wait_scan_forward_ref =
        task_signal_q[event_publish_pending_slot_q];
      wait_scan_forward_state =
        (task_status_q[event_publish_pending_slot_q] ==
         NPU_STATUS_SUCCESS)
        ? NPU_EVENT_SUCCESS : NPU_EVENT_ERROR;
    end
    if (wait_scan_forward_valid &&
        (wait_scan_forward_ref == wait_scan_wait0_ref)) begin
      wait_scan_wait0_state = wait_scan_forward_state;
    end
    if (wait_scan_forward_valid &&
        (wait_scan_forward_ref == wait_scan_wait1_ref)) begin
      wait_scan_wait1_state = wait_scan_forward_state;
    end

    wait_scan_wait0_result = classify_wait_event(
      wait_scan_wait0_ref,
      wait_scan_wait0_generation,
      wait_scan_wait0_state
    );
    wait_scan_wait1_result = classify_wait_event(
      wait_scan_wait1_ref,
      wait_scan_wait1_generation,
      wait_scan_wait1_state
    );

    if ((task_engine_q[wait_scan_slot_q] == NPU_ENGINE_CONTROL) &&
        (task_opcode_q[wait_scan_slot_q] == NPU_OPCODE_EVENT_JOIN) &&
        task_cmd_q[wait_scan_slot_q][75]) begin
      wait_scan_dependency_success =
        wait_scan_wait0_result[0] || wait_scan_wait1_result[0];
      wait_scan_dependency_failed =
        wait_scan_wait0_result[1] && wait_scan_wait1_result[1];
    end else begin
      wait_scan_dependency_success =
        wait_scan_wait0_result[0] && wait_scan_wait1_result[0];
      wait_scan_dependency_failed =
        wait_scan_wait0_result[1] || wait_scan_wait1_result[1];
    end
  end

  always_comb begin
    cmd_predecessor_mask = '0;
    for (int unsigned prior = 0; prior < TASK_SLOTS; prior++) begin
      if (task_live_mask[prior] &&
          (cmd_header_flags[4] ||
           task_header_flags_q[prior][4] ||
           ((cmd_engine == NPU_ENGINE_CONTROL) &&
            (cmd_opcode == NPU_OPCODE_GLOBAL_FENCE) &&
            engine_mask_selected(
              task_engine_q[prior], cfe_cmd_i[79:76]
            )))) begin
        cmd_predecessor_mask[prior] = 1'b1;
      end
    end
  end

  /*
   * Non-control tasks use a registered slot scan.  One slot is inspected per
   * cycle, and only the smallest submit sequence seen during the scan is
   * retained.  The final cycle compares the last slot with the saved
   * candidate and snapshots the winning task for the shared decoder.
   */
  always_comb begin
    decode_scan_current_engine =
      task_engine_q[decode_scan_slot_q];
    decode_scan_current_eligible =
      (task_state_q[decode_scan_slot_q] == NPU_TASK_READY) &&
      !order_blocked[decode_scan_slot_q] &&
      dispatch_engine_available(decode_scan_current_engine);

    decode_scan_best_eligible =
      decode_scan_best_valid_q &&
      (task_state_q[decode_scan_best_slot_q] == NPU_TASK_READY) &&
      !order_blocked[decode_scan_best_slot_q] &&
      dispatch_engine_available(task_engine_q[decode_scan_best_slot_q]);

    decode_scan_winner_valid  = decode_scan_best_eligible;
    decode_scan_winner_slot   = decode_scan_best_slot_q;
    decode_scan_winner_engine =
      task_engine_q[decode_scan_best_slot_q];
    if (decode_scan_current_eligible &&
        (!decode_scan_winner_valid ||
         (task_submit_seq_q[decode_scan_slot_q] <
          decode_scan_best_seq_q))) begin
      decode_scan_winner_valid  = 1'b1;
      decode_scan_winner_slot   = decode_scan_slot_q;
      decode_scan_winner_engine = decode_scan_current_engine;
    end

    decode_pending_task_valid =
      (task_state_q[decode_pending_slot_q] == NPU_TASK_READY) &&
      (task_engine_q[decode_pending_slot_q] ==
       decode_pending_engine_q) &&
      !order_blocked[decode_pending_slot_q];
  end

  always_comb begin
    completion_eligible_mask    = '0;
    event_publish_eligible_mask = '0;
    control_eligible_mask       = '0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      completion_eligible_mask[slot] = task_notify_q[slot];
      event_publish_eligible_mask[slot] =
        task_notify_q[slot] &&
        !task_event_published_q[slot] &&
        !(event_publish_pending_valid_q &&
          (event_publish_pending_slot_q == TASK_IDX_W'(slot))) &&
        (task_signal_q[slot] != NPU_EVENT_NONE) &&
        !((task_engine_q[slot] == NPU_ENGINE_CONTROL) &&
          (task_opcode_q[slot] == NPU_OPCODE_EVENT_REARM));
      control_eligible_mask[slot] =
        (task_state_q[slot] == NPU_TASK_READY) &&
        !order_blocked[slot] &&
        (task_engine_q[slot] == NPU_ENGINE_CONTROL) &&
        !(control_exec_valid_q &&
          (control_exec_slot_q == TASK_IDX_W'(slot)));
    end
  end

  /*
   * Completion, Event publication, and Control execution share one slot
   * counter.  Each client keeps its own oldest candidate, so one cycle has
   * at most three parallel 64-bit comparisons instead of three 16-slot
   * serial comparison cones.
   */
  always_comb begin
    completion_scan_current_valid =
      completion_scan_mask_q[select_scan_slot_q];
    event_publish_scan_current_valid =
      event_publish_scan_mask_q[select_scan_slot_q];
    control_scan_current_valid =
      control_scan_mask_q[select_scan_slot_q];

    completion_scan_winner_valid = completion_scan_best_valid_q;
    completion_scan_winner_slot  = completion_scan_best_slot_q;
    completion_scan_winner_seq   = completion_scan_best_seq_q;
    event_publish_scan_winner_valid = event_publish_scan_best_valid_q;
    event_publish_scan_winner_slot  = event_publish_scan_best_slot_q;
    event_publish_scan_winner_seq   = event_publish_scan_best_seq_q;
    control_scan_winner_valid = control_scan_best_valid_q;
    control_scan_winner_slot  = control_scan_best_slot_q;
    control_scan_winner_seq   = control_scan_best_seq_q;

    if (TASK_SLOTS == 1) begin
      completion_scan_current_valid = completion_eligible_mask[0];
      event_publish_scan_current_valid = event_publish_eligible_mask[0];
      control_scan_current_valid = control_eligible_mask[0];
      completion_scan_winner_valid = completion_scan_current_valid;
      completion_scan_winner_slot  = '0;
      completion_scan_winner_seq   = task_submit_seq_q[0];
      event_publish_scan_winner_valid = event_publish_scan_current_valid;
      event_publish_scan_winner_slot  = '0;
      event_publish_scan_winner_seq   = task_submit_seq_q[0];
      control_scan_winner_valid = control_scan_current_valid;
      control_scan_winner_slot  = '0;
      control_scan_winner_seq   = task_submit_seq_q[0];
    end else begin
      if (completion_scan_current_valid &&
          (!completion_scan_winner_valid ||
           (task_submit_seq_q[select_scan_slot_q] <
            completion_scan_winner_seq))) begin
        completion_scan_winner_valid = 1'b1;
        completion_scan_winner_slot  = select_scan_slot_q;
        completion_scan_winner_seq =
          task_submit_seq_q[select_scan_slot_q];
      end
      if (event_publish_scan_current_valid &&
          (!event_publish_scan_winner_valid ||
           (task_submit_seq_q[select_scan_slot_q] <
            event_publish_scan_winner_seq))) begin
        event_publish_scan_winner_valid = 1'b1;
        event_publish_scan_winner_slot  = select_scan_slot_q;
        event_publish_scan_winner_seq =
          task_submit_seq_q[select_scan_slot_q];
      end
      if (control_scan_current_valid &&
          (!control_scan_winner_valid ||
           (task_submit_seq_q[select_scan_slot_q] <
            control_scan_winner_seq))) begin
        control_scan_winner_valid = 1'b1;
        control_scan_winner_slot  = select_scan_slot_q;
        control_scan_winner_seq =
          task_submit_seq_q[select_scan_slot_q];
      end
    end

    completion_scan_round_dirty =
      completion_scan_dirty_q ||
      (completion_eligible_mask != completion_scan_mask_q);
    event_publish_scan_round_dirty =
      event_publish_scan_dirty_q ||
      (event_publish_eligible_mask != event_publish_scan_mask_q);
    control_scan_round_dirty =
      control_scan_dirty_q ||
      (control_eligible_mask != control_scan_mask_q);

    completion_found = 1'b0;
    completion_select = completion_scan_winner_slot;
    event_publish_found = 1'b0;
    event_publish_select = event_publish_scan_winner_slot;
    control_select_found = 1'b0;
    if ((select_scan_slot_q == TASK_IDX_W'(TASK_SLOTS - 1)) &&
        !abort_i) begin
      completion_found =
        completion_scan_winner_valid &&
        !completion_scan_round_dirty &&
        completion_eligible_mask[completion_scan_winner_slot] &&
        (task_submit_seq_q[completion_scan_winner_slot] ==
         completion_scan_winner_seq);
      event_publish_found =
        event_publish_scan_winner_valid &&
        !event_publish_scan_round_dirty &&
        event_publish_eligible_mask[event_publish_scan_winner_slot] &&
        (task_submit_seq_q[event_publish_scan_winner_slot] ==
         event_publish_scan_winner_seq);
      control_select_found =
        control_scan_winner_valid &&
        !control_scan_round_dirty &&
        control_eligible_mask[control_scan_winner_slot] &&
        (task_submit_seq_q[control_scan_winner_slot] ==
         control_scan_winner_seq);
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n || abort_i) begin
      select_scan_slot_q <= '0;
      completion_scan_mask_q <= '0;
      event_publish_scan_mask_q <= '0;
      control_scan_mask_q <= '0;
      completion_scan_dirty_q <= 1'b0;
      event_publish_scan_dirty_q <= 1'b0;
      control_scan_dirty_q <= 1'b0;
      completion_scan_best_valid_q <= 1'b0;
      event_publish_scan_best_valid_q <= 1'b0;
      control_scan_best_valid_q <= 1'b0;
      completion_scan_best_slot_q <= '0;
      event_publish_scan_best_slot_q <= '0;
      control_scan_best_slot_q <= '0;
      completion_scan_best_seq_q <= 64'd0;
      event_publish_scan_best_seq_q <= 64'd0;
      control_scan_best_seq_q <= 64'd0;
    end else if (select_scan_slot_q == '0) begin
      completion_scan_mask_q <= completion_eligible_mask;
      event_publish_scan_mask_q <= event_publish_eligible_mask;
      control_scan_mask_q <= control_eligible_mask;
      completion_scan_dirty_q <= 1'b0;
      event_publish_scan_dirty_q <= 1'b0;
      control_scan_dirty_q <= 1'b0;
      if (TASK_SLOTS == 1) begin
        select_scan_slot_q <= '0;
        completion_scan_best_valid_q <= 1'b0;
        event_publish_scan_best_valid_q <= 1'b0;
        control_scan_best_valid_q <= 1'b0;
      end else begin
        select_scan_slot_q <= TASK_IDX_W'(1);
        completion_scan_best_valid_q <= completion_eligible_mask[0];
        event_publish_scan_best_valid_q <=
          event_publish_eligible_mask[0];
        control_scan_best_valid_q <= control_eligible_mask[0];
        if (completion_eligible_mask[0]) begin
          completion_scan_best_slot_q <= '0;
          completion_scan_best_seq_q <= task_submit_seq_q[0];
        end
        if (event_publish_eligible_mask[0]) begin
          event_publish_scan_best_slot_q <= '0;
          event_publish_scan_best_seq_q <= task_submit_seq_q[0];
        end
        if (control_eligible_mask[0]) begin
          control_scan_best_slot_q <= '0;
          control_scan_best_seq_q <= task_submit_seq_q[0];
        end
      end
    end else if (select_scan_slot_q ==
                 TASK_IDX_W'(TASK_SLOTS - 1)) begin
      select_scan_slot_q <= '0;
      completion_scan_dirty_q <= 1'b0;
      event_publish_scan_dirty_q <= 1'b0;
      control_scan_dirty_q <= 1'b0;
      completion_scan_best_valid_q <= 1'b0;
      event_publish_scan_best_valid_q <= 1'b0;
      control_scan_best_valid_q <= 1'b0;
    end else begin
      select_scan_slot_q <= select_scan_slot_q + 1'b1;
      completion_scan_dirty_q <= completion_scan_round_dirty;
      event_publish_scan_dirty_q <= event_publish_scan_round_dirty;
      control_scan_dirty_q <= control_scan_round_dirty;
      completion_scan_best_valid_q <= completion_scan_winner_valid;
      completion_scan_best_slot_q <= completion_scan_winner_slot;
      completion_scan_best_seq_q <= completion_scan_winner_seq;
      event_publish_scan_best_valid_q <= event_publish_scan_winner_valid;
      event_publish_scan_best_slot_q <= event_publish_scan_winner_slot;
      event_publish_scan_best_seq_q <= event_publish_scan_winner_seq;
      control_scan_best_valid_q <= control_scan_winner_valid;
      control_scan_best_slot_q <= control_scan_winner_slot;
      control_scan_best_seq_q <= control_scan_winner_seq;
    end
  end

  /*
   * The shared scan writes a narrow Control-task snapshot.  Execution uses
   * that snapshot on the following cycle, so the 64-bit oldest-task compare
   * does not continue through Event updates and task-state write controls.
   */
  always_comb begin
    control_exec_task_valid =
      control_exec_valid_q &&
      (task_state_q[control_exec_slot_q] == NPU_TASK_READY) &&
      (task_engine_q[control_exec_slot_q] == NPU_ENGINE_CONTROL) &&
      (task_submit_seq_q[control_exec_slot_q] == control_exec_seq_q) &&
      !order_blocked[control_exec_slot_q];
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n || abort_i) begin
      control_exec_valid_q <= 1'b0;
      control_exec_slot_q  <= '0;
      control_exec_seq_q   <= 64'd0;
    end else begin
      if (control_exec_valid_q) begin
        control_exec_valid_q <= 1'b0;
      end
      /*
       * Capture the scan result on every final scan cycle.  The valid bit
       * alone decides whether the snapshot may execute; keeping the wide
       * payload write independent of the final validity checks prevents that
       * late control result from driving every payload-register enable.
       */
      if (select_scan_slot_q == TASK_IDX_W'(TASK_SLOTS - 1)) begin
        control_exec_slot_q <= control_scan_winner_slot;
        control_exec_seq_q <= control_scan_winner_seq;
      end
      if (control_select_found) begin
        control_exec_valid_q <= 1'b1;
      end
    end
  end

  always_comb begin
    query_found  = 1'b0;
    query_select = '0;
    ctl_query_found  = 1'b0;
    ctl_query_select = '0;
    ack_found    = 1'b0;
    ack_select   = '0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      if ((task_state_q[slot] != NPU_TASK_FREE) &&
          (task_command_id_q[slot] == task_query_command_id_i)) begin
        query_found  = 1'b1;
        query_select = TASK_IDX_W'(slot);
      end
      if ((task_state_q[slot] != NPU_TASK_FREE) &&
          (task_command_id_q[slot] == axi_ctl_arg0_i[11:0])) begin
        ctl_query_found  = 1'b1;
        ctl_query_select = TASK_IDX_W'(slot);
      end
      if (terminal_state(task_state_q[slot]) && !task_notify_q[slot] &&
          !ctl_fence_target_q[slot] &&
          (task_command_id_q[slot] == task_ack_command_id_i)) begin
        ack_found  = 1'b1;
        ack_select = TASK_IDX_W'(slot);
      end
    end
  end

  assign cfe_cmd_ready_o = enable_i && !quiesce_i && !abort_i && free_found
                         && !cmd_admit_valid_q
                         && !control_exec_valid_q;
  assign cmd_capture     = cfe_cmd_valid_i && cfe_cmd_ready_o;
  assign cmd_accept      = cmd_admit_valid_q && !abort_i;

  /*
   * Command admission is a one-entry registered stage.  Validation and Event
   * references are sampled with the CFE handshake, while the task-table write
   * uses only registered values on the following cycle.
   */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n || abort_i) begin
      cmd_admit_valid_q <= 1'b0;
      cmd_admit_slot_q  <= '0;
    end else begin
      if (cmd_admit_valid_q) begin
        cmd_admit_valid_q <= 1'b0;
      end
      if (cmd_capture) begin
        cmd_admit_valid_q <= 1'b1;
        cmd_admit_slot_q <= free_slot;
        cmd_admit_command_id_q <= cmd_command_id;
        cmd_admit_engine_q <= cmd_engine;
        cmd_admit_opcode_q <= cmd_opcode;
        cmd_admit_header_flags_q <= cmd_header_flags;
        cmd_admit_wait0_q <= cmd_wait0_resolved;
        cmd_admit_wait1_q <= cmd_wait1_resolved;
        /*
         * Keep the resolved reference independent of the validation result.
         * Invalid commands are recorded as terminal tasks and never publish
         * their Event, so forcing this field to NONE would only add the full
         * validation network to every signal-register input.
         */
        cmd_admit_signal_q <= cmd_signal_resolved;
        cmd_admit_static_valid_q <= cmd_static_valid;
        cmd_admit_is_inline_rearm_q <= cmd_is_inline_rearm;
        cmd_admit_predecessor_mask_q <= cmd_predecessor_mask;
        cmd_admit_cmd_q <= cfe_cmd_i;
        cmd_admit_input_base_q <= input_base_i;
        cmd_admit_weight_base_q <= weight_base_i;
        cmd_admit_work_base_q <= work_base_i;
        cmd_admit_output_base_q <= output_base_i;
        cmd_admit_kv_base_q <= kv_base_i;
        cmd_admit_param_l1_base_q <= param_l1_base_i;
      end
    end
  end

  assign cmd_id_lookup_ready_o = 1'b1;
  assign cmd_id_busy_o          = lookup_busy_q;

  assign dma_task_valid_o       = dma_dispatch_valid_q && !abort_i;
  assign dma_task_opcode_o      = dma_dispatch_opcode_q;
  assign dma_task_command_id_o  = dma_dispatch_command_id_q;
  assign dma_task_desc_flat_o   = dma_dispatch_desc_q;
  assign dma_done_ready_o       = dma_active_q;

  assign matrix_task_valid_o      = matrix_dispatch_valid_q && !abort_i;
  assign matrix_task_opcode_o     = matrix_dispatch_opcode_q;
  assign matrix_task_command_id_o = matrix_dispatch_command_id_q;
  assign matrix_task_desc_flat_o  = matrix_dispatch_desc_q;
  assign matrix_done_ready_o      = matrix_active_q;

  assign vector_task_valid_o      = vector_dispatch_valid_q && !abort_i;
  assign vector_task_opcode_o     = vector_dispatch_opcode_q;
  assign vector_task_command_id_o = vector_dispatch_command_id_q;
  assign vector_task_desc_flat_o  = vector_dispatch_desc_q;
  assign vector_done_ready_o      = vector_active_q;

  assign complex_task_valid_o      = complex_dispatch_valid_q && !abort_i;
  assign complex_task_opcode_o     = complex_dispatch_opcode_q;
  assign complex_task_command_id_o = complex_dispatch_command_id_q;
  assign complex_task_desc_flat_o  = complex_dispatch_desc_q;
  assign complex_done_ready_o      = complex_active_q;

  assign completion_valid_o       = completion_hold_valid_q;
  assign completion_command_id_o  =
    task_command_id_q[completion_hold_slot_q];
  assign completion_engine_o      = task_engine_q[completion_hold_slot_q];
  assign completion_opcode_o      = task_opcode_q[completion_hold_slot_q];
  assign completion_status_o      = task_status_q[completion_hold_slot_q];
  assign completion_fault_addr_o  =
    task_fault_addr_q[completion_hold_slot_q];
  assign completion_progress_o    =
    task_progress_q[completion_hold_slot_q];
  assign completion_irq_success_o =
    task_header_flags_q[completion_hold_slot_q][0] &&
    (task_status_q[completion_hold_slot_q] == NPU_STATUS_SUCCESS);
  assign completion_irq_error_o =
    task_header_flags_q[completion_hold_slot_q][1] &&
    (task_status_q[completion_hold_slot_q] != NPU_STATUS_SUCCESS);

  assign axi_ctl_ready_o    = !ctl_active_q && !ctl_rsp_valid_q
                            && !cmd_admit_valid_q;
  assign axi_ctl_rsp_valid_o = ctl_rsp_valid_q;
  assign axi_ctl_rsp_data_o  = ctl_rsp_data_q;

  assign task_query_found_o      = task_query_valid_i && query_found;
  assign task_query_state_o      = software_task_state(task_state_q[query_select]);
  assign task_query_status_o     = task_status_q[query_select];
  assign task_query_fault_addr_o = task_fault_addr_q[query_select];
  assign task_query_progress_o   = task_progress_q[query_select];
  assign task_query_user_tag_o   = {
    22'd0, task_cmd_q[query_select][121:112]
  };
  assign task_query_signal_event_o = task_signal_q[query_select];
  assign task_query_error_info_o = task_error_info_q[query_select];
  assign task_query_done_flags_o = task_done_flags_q[query_select];
  assign task_ack_ready_o        = ack_found;

  always_comb begin
    released_slots_d = '0;
    if (task_ack_valid_i && task_ack_ready_o) begin
      released_slots_d[ack_select] = 1'b1;
    end
    if (ctl_rsp_valid_q && axi_ctl_rsp_ready_i && ctl_ack_release_q) begin
      released_slots_d[ctl_ack_slot_q] = 1'b1;
    end
  end

  always_comb begin
    task_occupancy_o = cmd_admit_valid_q ? 16'd1 : 16'd0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      if (task_state_q[slot] != NPU_TASK_FREE) begin
        task_occupancy_o = task_occupancy_o + 1'b1;
      end
    end
  end
  assign scheduler_idle_o = (task_occupancy_o == 0)
                          && !dma_active_q
                          && !matrix_active_q
                          && !vector_active_q
                          && !complex_active_q;
  assign scheduler_quiescent_o =
      !cmd_admit_valid_q
      && !wait_task_found
      && !decode_pending_valid_q
      && !decode_scan_active_q
      && !dma_dispatch_valid_q
      && !matrix_dispatch_valid_q
      && !vector_dispatch_valid_q
      && !complex_dispatch_valid_q
      && !dma_active_q
      && !matrix_active_q
      && !vector_active_q
      && !complex_active_q
      && !control_exec_valid_q
      && !completion_hold_valid_q
      && !event_publish_pending_valid_q
      && !ctl_active_q
      && !ctl_rsp_valid_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      submit_seq_q               <= 64'd0;
      dma_active_q               <= 1'b0;
      matrix_active_q            <= 1'b0;
      vector_active_q            <= 1'b0;
      complex_active_q           <= 1'b0;
      dma_active_slot_q          <= '0;
      matrix_active_slot_q       <= '0;
      vector_active_slot_q       <= '0;
      complex_active_slot_q      <= '0;
      dma_dispatch_valid_q       <= 1'b0;
      matrix_dispatch_valid_q    <= 1'b0;
      vector_dispatch_valid_q    <= 1'b0;
      complex_dispatch_valid_q   <= 1'b0;
      decode_pending_valid_q     <= 1'b0;
      decode_scan_active_q       <= 1'b0;
      decode_scan_slot_q         <= '0;
      decode_scan_best_valid_q   <= 1'b0;
      decode_scan_best_slot_q    <= '0;
      decode_scan_best_seq_q     <= 64'd0;
      wait_scan_slot_q           <= '0;
      wait_eval_valid_q          <= 1'b0;
      wait_eval_slot_q           <= '0;
      wait_eval_seq_q            <= 64'd0;
      wait_eval_dependency_success_q <= 1'b0;
      wait_eval_dependency_failed_q  <= 1'b0;
      completion_hold_valid_q    <= 1'b0;
      completion_hold_slot_q     <= '0;
      event_publish_pending_valid_q <= 1'b0;
      event_publish_pending_slot_q  <= '0;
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
      cmd_id_lookup_rsp_valid_o  <= 1'b0;
      lookup_busy_q              <= 1'b0;
      ctl_active_q               <= 1'b0;
      ctl_op_q                   <= 2'd0;
      ctl_arg0_q                 <= 12'd0;
      ctl_arg1_q                 <= 32'd0;
      ctl_wait_count_q           <= 32'd0;
      ctl_rsp_valid_q            <= 1'b0;
      ctl_rsp_data_q             <= 64'd0;
      ctl_ack_release_q          <= 1'b0;
      ctl_ack_slot_q             <= '0;
      released_slots_q           <= '0;
      ctl_fence_target_q         <= '0;
      ctl_fence_snapshot_terminal_q <= '0;
      ctl_fence_scan_slot_q      <= '0;
      ctl_fence_status_q         <= NPU_STATUS_SUCCESS;
      ctl_fence_failure_seq_q    <= 64'hffff_ffff_ffff_ffff;
      for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
        task_state_q[slot]        <= NPU_TASK_FREE;
        task_command_id_q[slot]   <= 12'd0;
        task_engine_q[slot]       <= 4'd0;
        task_opcode_q[slot]       <= 8'd0;
        task_header_flags_q[slot] <= 12'd0;
        task_wait0_q[slot]        <= NPU_EVENT_NONE;
        task_wait1_q[slot]        <= NPU_EVENT_NONE;
        task_signal_q[slot]       <= NPU_EVENT_NONE;
        task_submit_seq_q[slot]   <= 64'd0;
        task_predecessor_mask_q[slot] <= '0;
        task_status_q[slot]       <= NPU_STATUS_SUCCESS;
        task_fault_addr_q[slot]   <= 48'd0;
        task_progress_q[slot]     <= 64'd0;
        task_error_info_q[slot]   <= 32'd0;
        task_done_flags_q[slot]   <= 16'd0;
        task_notify_q[slot]       <= 1'b0;
        task_event_published_q[slot] <= 1'b0;
        ctl_fence_target_seq_q[slot] <= 64'd0;
        ctl_fence_snapshot_status_q[slot] <= NPU_STATUS_SUCCESS;
      end
      for (int unsigned event_idx = 0;
           event_idx < EVENT_COUNT; event_idx++) begin
        event_state_q[event_idx]      <= NPU_EVENT_FREE;
        event_generation_q[event_idx] <= 4'd0;
        event_producer_q[event_idx]   <= 12'd0;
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
      wait_eval_valid_q <=
        task_state_q[wait_scan_slot_q] == NPU_TASK_WAIT_EVENT;
      wait_eval_slot_q <= wait_scan_slot_q;
      wait_eval_seq_q <= task_submit_seq_q[wait_scan_slot_q];
      wait_eval_dependency_success_q <= wait_scan_dependency_success;
      wait_eval_dependency_failed_q <= wait_scan_dependency_failed;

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
        ctl_rsp_valid_q <= 1'b0;
        if (ctl_ack_release_q) begin
          task_state_q[ctl_ack_slot_q]      <= NPU_TASK_FREE;
          task_notify_q[ctl_ack_slot_q]     <= 1'b0;
          task_progress_q[ctl_ack_slot_q]   <= 64'd0;
          task_error_info_q[ctl_ack_slot_q] <= 32'd0;
          task_done_flags_q[ctl_ack_slot_q] <= 16'd0;
          task_event_published_q[ctl_ack_slot_q] <= 1'b0;
          task_predecessor_mask_q[ctl_ack_slot_q] <= '0;
          ctl_ack_release_q                 <= 1'b0;
        end
      end

      if (axi_ctl_valid_i && axi_ctl_ready_o) begin
        ctl_op_q                <= axi_ctl_op_i;
        ctl_arg0_q              <= axi_ctl_arg0_i[11:0];
        ctl_arg1_q              <= axi_ctl_arg1_i[31:0];
        ctl_wait_count_q        <= 32'd0;
        ctl_ack_release_q       <= 1'b0;
        ctl_fence_target_q      <= '0;
        ctl_fence_snapshot_terminal_q <= '0;
        ctl_fence_scan_slot_q   <= '0;
        ctl_fence_status_q      <= NPU_STATUS_SUCCESS;
        ctl_fence_failure_seq_q <= 64'hffff_ffff_ffff_ffff;

        unique case (axi_ctl_op_i)
          NPU_CTL_QUERY: begin
            ctl_rsp_valid_q <= 1'b1;
            if ((|axi_ctl_arg0_i[63:10])
                || (|axi_ctl_arg1_i[63:3])
                || (axi_ctl_arg1_i[2:0] == 3'd7)) begin
              ctl_rsp_data_q <= {56'd0, NPU_STATUS_BAD_DESC};
            end else begin
              unique case (axi_ctl_arg1_i[2:0])
                3'd0: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {40'd0,
                       task_command_id_q[ctl_query_select],
                       task_status_q[ctl_query_select],
                       software_task_state(task_state_q[ctl_query_select])}
                    : {40'd0, axi_ctl_arg0_i[11:0],
                       NPU_STATUS_NOT_FOUND, 4'd0};
                end
                3'd1: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {20'd0, task_signal_q[ctl_query_select],
                       22'd0,
                       task_cmd_q[ctl_query_select][121:112]}
                    : 64'd0;
                end
                3'd2: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {16'd0, task_fault_addr_q[ctl_query_select]}
                    : 64'd0;
                end
                3'd3: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? task_progress_q[ctl_query_select] : 64'd0;
                end
                3'd4: begin
                  if (!ctl_query_found) begin
                    ctl_rsp_data_q <= 64'd2;
                  end else if (!terminal_state(
                               task_state_q[ctl_query_select])
                               || task_notify_q[ctl_query_select]) begin
                    ctl_rsp_data_q <= 64'd1;
                  end else begin
                    ctl_rsp_data_q    <= 64'd0;
                    ctl_ack_release_q <= 1'b1;
                    ctl_ack_slot_q    <= ctl_query_select;
                  end
                end
                3'd5: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {32'd0, task_error_info_q[ctl_query_select]}
                    : 64'd0;
                end
                3'd6: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {48'd0, task_done_flags_q[ctl_query_select]}
                    : 64'd0;
                end
                default: ctl_rsp_data_q <= {56'd0, NPU_STATUS_BAD_DESC};
              endcase
            end
          end

          NPU_CTL_WAIT: begin
            if ((|axi_ctl_arg0_i[63:8])
                || (|axi_ctl_arg1_i[63:32])
                || (axi_ctl_arg0_i[7:0] == 8'hff)
                || (axi_ctl_arg0_i[7:0] >= 8'(EVENT_COUNT))) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_BAD_DESC};
              ctl_rsp_valid_q <= 1'b1;
            end else if (event_state_q[axi_ctl_arg0_i[7:0]] ==
                         NPU_EVENT_FREE) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_NOT_FOUND};
              ctl_rsp_valid_q <= 1'b1;
            end else if ((event_state_q[axi_ctl_arg0_i[7:0]] ==
                          NPU_EVENT_SUCCESS)
                         || (event_state_q[axi_ctl_arg0_i[7:0]] ==
                             NPU_EVENT_ERROR)) begin
              ctl_rsp_data_q <= {
                44'd0,
                event_producer_q[axi_ctl_arg0_i[7:0]],
                5'd0,
                event_state_q[axi_ctl_arg0_i[7:0]]
              };
              ctl_rsp_valid_q <= 1'b1;
            end else if (axi_ctl_arg1_i[31:0] == 32'd0) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_TIMEOUT};
              ctl_rsp_valid_q <= 1'b1;
            end else begin
              ctl_arg0_q <= {
                event_generation_q[axi_ctl_arg0_i[7:0]],
                axi_ctl_arg0_i[7:0]
              };
              ctl_active_q <= 1'b1;
            end
          end

          NPU_CTL_FENCE: begin
            if ((|axi_ctl_arg0_i[63:4])
                || (|axi_ctl_arg1_i[63:32])) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_BAD_DESC};
              ctl_rsp_valid_q <= 1'b1;
            end else begin
              ctl_fence_target_q      <= ctl_fence_accept_target;
              for (int unsigned slot = 0;
                   slot < TASK_SLOTS; slot++) begin
                ctl_fence_target_seq_q[slot] <= task_submit_seq_q[slot];
                ctl_fence_snapshot_terminal_q[slot] <=
                  ctl_fence_accept_target[slot]
                  && terminal_state(task_state_q[slot]);
                ctl_fence_snapshot_status_q[slot] <= task_status_q[slot];
              end
              ctl_active_q <= 1'b1;
            end
          end

          default: begin
            ctl_rsp_data_q  <= {56'd0, NPU_STATUS_BAD_DESC};
            ctl_rsp_valid_q <= 1'b1;
          end
        endcase
      end

      if (ctl_active_q) begin
        if (axi_ctl_cancel_i
            && ((ctl_op_q == NPU_CTL_WAIT)
                || (ctl_op_q == NPU_CTL_FENCE))) begin
          ctl_active_q          <= 1'b0;
          ctl_fence_target_q    <= '0;
          ctl_fence_snapshot_terminal_q <= '0;
          ctl_fence_scan_slot_q <= '0;
          ctl_wait_count_q      <= 32'd0;
        end else if (ctl_op_q == NPU_CTL_WAIT) begin
          if (!ctl_wait_event_found) begin
            ctl_rsp_data_q  <= {56'd0, NPU_STATUS_NOT_FOUND};
            ctl_rsp_valid_q <= 1'b1;
            ctl_active_q    <= 1'b0;
          end else if (ctl_wait_event_terminal) begin
            ctl_rsp_data_q <= {
              44'd0,
              ctl_wait_event_producer,
              5'd0,
              ctl_wait_event_state
            };
            ctl_rsp_valid_q <= 1'b1;
            ctl_active_q    <= 1'b0;
          end else if (ctl_wait_count_q >= ctl_arg1_q) begin
            ctl_rsp_data_q  <= {56'd0, NPU_STATUS_TIMEOUT};
            ctl_rsp_valid_q <= 1'b1;
            ctl_active_q    <= 1'b0;
          end else begin
            ctl_wait_count_q <= ctl_wait_count_q + 1'b1;
          end
        end else if (ctl_op_q == NPU_CTL_FENCE) begin
          if (ctl_fence_target_q == '0) begin
            ctl_rsp_data_q  <= {56'd0, ctl_fence_status_q};
            ctl_rsp_valid_q <= 1'b1;
            ctl_active_q    <= 1'b0;
            ctl_fence_snapshot_terminal_q <= '0;
            ctl_fence_scan_slot_q <= '0;
          end else begin
            ctl_fence_target_q <= ctl_fence_scan_next_target;
            ctl_fence_status_q <= ctl_fence_scan_next_status;
            ctl_fence_failure_seq_q <=
              ctl_fence_scan_next_failure_seq;
            if (ctl_fence_scan_next_target == '0) begin
              ctl_rsp_data_q <= {
                56'd0, ctl_fence_scan_next_status
              };
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q <= 1'b0;
              ctl_fence_snapshot_terminal_q <= '0;
              ctl_fence_scan_slot_q <= '0;
            end else if (ctl_fence_pending
                         && (ctl_wait_count_q >= ctl_arg1_q)) begin
              ctl_rsp_data_q <= {56'd0, NPU_STATUS_TIMEOUT};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q <= 1'b0;
              ctl_fence_target_q <= '0;
              ctl_fence_snapshot_terminal_q <= '0;
              ctl_fence_scan_slot_q <= '0;
            end else begin
              ctl_wait_count_q <= ctl_wait_count_q + 1'b1;
              if (ctl_fence_scan_last) begin
                ctl_fence_scan_slot_q <= '0;
              end else begin
                ctl_fence_scan_slot_q <=
                  ctl_fence_scan_slot_q + 1'b1;
              end
            end
          end
        end else begin
          ctl_rsp_data_q  <= {56'd0, NPU_STATUS_BAD_DESC};
          ctl_rsp_valid_q <= 1'b1;
          ctl_active_q    <= 1'b0;
        end
      end

      if (cmd_accept) begin
        task_state_q[cmd_admit_slot_q] <= cmd_admit_static_valid_q
                                        ? NPU_TASK_WAIT_EVENT
                                        : NPU_TASK_ERROR;
        task_command_id_q[cmd_admit_slot_q] <=
          cmd_admit_command_id_q;
        task_engine_q[cmd_admit_slot_q] <= cmd_admit_engine_q;
        task_opcode_q[cmd_admit_slot_q] <= cmd_admit_opcode_q;
        task_header_flags_q[cmd_admit_slot_q] <=
          cmd_admit_header_flags_q;
        task_wait0_q[cmd_admit_slot_q] <= cmd_admit_wait0_q;
        task_wait1_q[cmd_admit_slot_q] <= cmd_admit_wait1_q;
        task_signal_q[cmd_admit_slot_q] <= cmd_admit_signal_q;
        task_submit_seq_q[cmd_admit_slot_q] <= submit_seq_q;
        task_predecessor_mask_q[cmd_admit_slot_q] <=
          cmd_admit_predecessor_mask_q
          & ~(released_slots_q | released_slots_d);
        task_cmd_q[cmd_admit_slot_q] <= cmd_admit_cmd_q;
        task_input_base_q[cmd_admit_slot_q] <=
          cmd_admit_input_base_q;
        task_weight_base_q[cmd_admit_slot_q] <=
          cmd_admit_weight_base_q;
        task_work_base_q[cmd_admit_slot_q] <= cmd_admit_work_base_q;
        task_output_base_q[cmd_admit_slot_q] <=
          cmd_admit_output_base_q;
        task_kv_base_q[cmd_admit_slot_q] <= cmd_admit_kv_base_q;
        task_param_l1_base_q[cmd_admit_slot_q] <=
          cmd_admit_param_l1_base_q;
        task_status_q[cmd_admit_slot_q] <= cmd_admit_static_valid_q
                                        ? NPU_STATUS_SUCCESS
                                        : NPU_STATUS_BAD_DESC;
        task_fault_addr_q[cmd_admit_slot_q] <= 48'd0;
        task_progress_q[cmd_admit_slot_q] <= 64'd0;
        task_error_info_q[cmd_admit_slot_q] <=
          cmd_admit_static_valid_q
          ? 32'd0
          : make_error_info(
              4'd6,
              NPU_STATUS_BAD_DESC,
              cmd_admit_opcode_q
            );
        task_done_flags_q[cmd_admit_slot_q] <= 16'd0;
        task_notify_q[cmd_admit_slot_q] <= !cmd_admit_static_valid_q;
        task_event_published_q[cmd_admit_slot_q] <=
          !cmd_admit_static_valid_q ||
          (cmd_admit_signal_q == NPU_EVENT_NONE) ||
          cmd_admit_is_inline_rearm_q;
        submit_seq_q                   <= submit_seq_q + 1'b1;
        if (cmd_admit_static_valid_q &&
            (cmd_admit_signal_q != NPU_EVENT_NONE) &&
            !cmd_admit_is_inline_rearm_q) begin
          event_state_q[cmd_admit_signal_q[7:0]] <= NPU_EVENT_PENDING;
          event_producer_q[cmd_admit_signal_q[7:0]] <=
            cmd_admit_command_id_q;
        end
      end

      if (wait_eval_valid_q &&
          (task_state_q[wait_eval_slot_q] == NPU_TASK_WAIT_EVENT) &&
          (task_submit_seq_q[wait_eval_slot_q] == wait_eval_seq_q)) begin
        if (wait_eval_dependency_failed_q) begin
          task_state_q[wait_eval_slot_q] <= NPU_TASK_ERROR;
          task_status_q[wait_eval_slot_q] <=
            NPU_STATUS_DEPENDENCY_FAILED;
          task_fault_addr_q[wait_eval_slot_q] <= 48'd0;
          task_progress_q[wait_eval_slot_q] <= 64'd0;
          task_error_info_q[wait_eval_slot_q] <= make_error_info(
            4'd6,
            NPU_STATUS_DEPENDENCY_FAILED,
            task_opcode_q[wait_eval_slot_q]
          );
          task_done_flags_q[wait_eval_slot_q] <= 16'd0;
          task_notify_q[wait_eval_slot_q] <= 1'b1;
        end else if (wait_eval_dependency_success_q &&
                     !order_blocked[wait_eval_slot_q]) begin
          task_state_q[wait_eval_slot_q] <= NPU_TASK_READY;
        end
      end

      if (control_exec_task_valid && !abort_i) begin
        task_fault_addr_q[control_exec_slot_q] <= 48'd0;
        task_progress_q[control_exec_slot_q]   <= 64'd0;
        task_done_flags_q[control_exec_slot_q] <= 16'd0;
        task_notify_q[control_exec_slot_q]     <= 1'b1;
        if (task_opcode_q[control_exec_slot_q] ==
            NPU_OPCODE_EVENT_REARM) begin
          if ((control_rearm_current_ref[7:0] < 8'(EVENT_COUNT)) &&
              ((event_state_q[control_rearm_current_ref[7:0]] ==
                NPU_EVENT_SUCCESS) ||
               (event_state_q[control_rearm_current_ref[7:0]] ==
                NPU_EVENT_ERROR)) &&
              (event_generation_q[control_rearm_current_ref[7:0]] ==
               control_rearm_current_ref[11:8]) &&
              !event_has_live_waiter(control_rearm_current_ref) &&
              !(cmd_accept && cmd_admit_static_valid_q &&
                ((cmd_admit_wait0_q == control_rearm_current_ref) ||
                 (cmd_admit_wait1_q == control_rearm_current_ref)))) begin
            task_status_q[control_exec_slot_q] <= NPU_STATUS_SUCCESS;
            task_error_info_q[control_exec_slot_q] <= 32'd0;
            task_state_q[control_exec_slot_q] <= NPU_TASK_SUCCESS;
            event_state_q[control_rearm_current_ref[7:0]]
              <= NPU_EVENT_FREE;
            event_generation_q[control_rearm_current_ref[7:0]]
              <= control_rearm_next_generation;
            event_producer_q[control_rearm_current_ref[7:0]]
              <= 12'd0;
          end else begin
            task_status_q[control_exec_slot_q] <= NPU_STATUS_BAD_DESC;
            task_error_info_q[control_exec_slot_q] <= make_error_info(
              4'd4, NPU_STATUS_BAD_DESC,
              task_opcode_q[control_exec_slot_q]
            );
            task_state_q[control_exec_slot_q] <= NPU_TASK_ERROR;
          end
        end else begin
          task_status_q[control_exec_slot_q] <= NPU_STATUS_SUCCESS;
          task_error_info_q[control_exec_slot_q] <= 32'd0;
          task_state_q[control_exec_slot_q] <= NPU_TASK_SUCCESS;
        end
      end

      if (decode_pending_valid_q && !abort_i) begin
        decode_scan_active_q     <= 1'b0;
        decode_scan_slot_q       <= '0;
        decode_scan_best_valid_q <= 1'b0;
        if (!decode_pending_task_valid) begin
          decode_pending_valid_q <= 1'b0;
        end else begin
          unique case (decode_pending_engine_q)
            NPU_ENGINE_DMA: begin
              if (!dma_active_q && !dma_dispatch_valid_q) begin
                dma_dispatch_valid_q      <= 1'b1;
                dma_dispatch_slot_q       <= decode_pending_slot_q;
                dma_dispatch_opcode_q     <= decode_pending_opcode_q;
                dma_dispatch_command_id_q <= decode_pending_command_id_q;
                dma_dispatch_desc_q       <= decode_pending_desc_flat;
                decode_pending_valid_q    <= 1'b0;
              end
            end
            NPU_ENGINE_MATRIX: begin
              if (!matrix_active_q && !matrix_dispatch_valid_q) begin
                matrix_dispatch_valid_q      <= 1'b1;
                matrix_dispatch_slot_q       <= decode_pending_slot_q;
                matrix_dispatch_opcode_q     <= decode_pending_opcode_q;
                matrix_dispatch_command_id_q <= decode_pending_command_id_q;
                matrix_dispatch_desc_q       <= decode_pending_desc_flat;
                decode_pending_valid_q       <= 1'b0;
              end
            end
            NPU_ENGINE_VECTOR: begin
              if (!vector_active_q && !vector_dispatch_valid_q) begin
                vector_dispatch_valid_q      <= 1'b1;
                vector_dispatch_slot_q       <= decode_pending_slot_q;
                vector_dispatch_opcode_q     <= decode_pending_opcode_q;
                vector_dispatch_command_id_q <= decode_pending_command_id_q;
                vector_dispatch_desc_q       <= decode_pending_desc_flat;
                decode_pending_valid_q       <= 1'b0;
              end
            end
            NPU_ENGINE_COMPLEX: begin
              if (!complex_active_q && !complex_dispatch_valid_q) begin
                complex_dispatch_valid_q      <= 1'b1;
                complex_dispatch_slot_q       <= decode_pending_slot_q;
                complex_dispatch_opcode_q     <= decode_pending_opcode_q;
                complex_dispatch_command_id_q <= decode_pending_command_id_q;
                complex_dispatch_desc_q       <= decode_pending_desc_flat;
                decode_pending_valid_q        <= 1'b0;
              end
            end
            default: decode_pending_valid_q <= 1'b0;
          endcase
        end
      end else if (!abort_i) begin
        if (!decode_scan_active_q) begin
          if (TASK_SLOTS == 1) begin
            if (decode_scan_winner_valid) begin
              decode_pending_valid_q      <= 1'b1;
              decode_pending_engine_q     <= decode_scan_winner_engine;
              decode_pending_slot_q       <= decode_scan_winner_slot;
              decode_pending_opcode_q     <=
                task_opcode_q[decode_scan_winner_slot];
              decode_pending_command_id_q <=
                task_command_id_q[decode_scan_winner_slot];
              decode_pending_cmd_q        <=
                task_cmd_q[decode_scan_winner_slot];
              decode_pending_input_base_q <=
                task_input_base_q[decode_scan_winner_slot];
              decode_pending_weight_base_q <=
                task_weight_base_q[decode_scan_winner_slot];
              decode_pending_work_base_q <=
                task_work_base_q[decode_scan_winner_slot];
              decode_pending_output_base_q <=
                task_output_base_q[decode_scan_winner_slot];
              decode_pending_kv_base_q <=
                task_kv_base_q[decode_scan_winner_slot];
              decode_pending_param_l1_base_q <=
                task_param_l1_base_q[decode_scan_winner_slot];
            end
            decode_scan_slot_q       <= '0;
            decode_scan_best_valid_q <= 1'b0;
          end else begin
            decode_scan_active_q     <= 1'b1;
            decode_scan_slot_q       <= TASK_IDX_W'(1);
            decode_scan_best_valid_q <= decode_scan_current_eligible;
            if (decode_scan_current_eligible) begin
              decode_scan_best_slot_q <= decode_scan_slot_q;
              decode_scan_best_seq_q  <=
                task_submit_seq_q[decode_scan_slot_q];
            end
          end
        end else if (decode_scan_slot_q ==
                     TASK_IDX_W'(TASK_SLOTS - 1)) begin
          if (decode_scan_winner_valid) begin
            decode_pending_valid_q      <= 1'b1;
            decode_pending_engine_q     <= decode_scan_winner_engine;
            decode_pending_slot_q       <= decode_scan_winner_slot;
            decode_pending_opcode_q     <=
              task_opcode_q[decode_scan_winner_slot];
            decode_pending_command_id_q <=
              task_command_id_q[decode_scan_winner_slot];
            decode_pending_cmd_q        <=
              task_cmd_q[decode_scan_winner_slot];
            decode_pending_input_base_q <=
              task_input_base_q[decode_scan_winner_slot];
            decode_pending_weight_base_q <=
              task_weight_base_q[decode_scan_winner_slot];
            decode_pending_work_base_q <=
              task_work_base_q[decode_scan_winner_slot];
            decode_pending_output_base_q <=
              task_output_base_q[decode_scan_winner_slot];
            decode_pending_kv_base_q <=
              task_kv_base_q[decode_scan_winner_slot];
            decode_pending_param_l1_base_q <=
              task_param_l1_base_q[decode_scan_winner_slot];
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
              decode_scan_best_seq_q  <=
                task_submit_seq_q[decode_scan_slot_q];
            end
          end else if (decode_scan_current_eligible &&
                       (task_submit_seq_q[decode_scan_slot_q] <
                        decode_scan_best_seq_q)) begin
            decode_scan_best_valid_q <= 1'b1;
            decode_scan_best_slot_q  <= decode_scan_slot_q;
            decode_scan_best_seq_q   <=
              task_submit_seq_q[decode_scan_slot_q];
          end
        end
      end

      if (dma_task_valid_o && dma_task_ready_i) begin
        dma_dispatch_valid_q       <= 1'b0;
        dma_active_q              <= 1'b1;
        dma_active_slot_q         <= dma_dispatch_slot_q;
        task_state_q[dma_dispatch_slot_q] <= NPU_TASK_RUNNING;
      end
      if (matrix_task_valid_o && matrix_task_ready_i) begin
        matrix_dispatch_valid_q      <= 1'b0;
        matrix_active_q             <= 1'b1;
        matrix_active_slot_q        <= matrix_dispatch_slot_q;
        task_state_q[matrix_dispatch_slot_q] <= NPU_TASK_RUNNING;
      end
      if (vector_task_valid_o && vector_task_ready_i) begin
        vector_dispatch_valid_q      <= 1'b0;
        vector_active_q             <= 1'b1;
        vector_active_slot_q        <= vector_dispatch_slot_q;
        task_state_q[vector_dispatch_slot_q] <= NPU_TASK_RUNNING;
      end
      if (complex_task_valid_o && complex_task_ready_i) begin
        complex_dispatch_valid_q      <= 1'b0;
        complex_active_q             <= 1'b1;
        complex_active_slot_q        <= complex_dispatch_slot_q;
        task_state_q[complex_dispatch_slot_q] <= NPU_TASK_RUNNING;
      end

      if (dma_done_valid_i && dma_done_ready_o) begin
        dma_active_q <= 1'b0;
        if (!terminal_state(task_state_q[dma_active_slot_q])) begin
        task_status_q[dma_active_slot_q] <=
          ((dma_done_command_id_i == task_command_id_q[dma_active_slot_q])
           && task_status_valid(dma_done_status_i))
          ? dma_done_status_i : NPU_STATUS_BAD_DESC;
        task_fault_addr_q[dma_active_slot_q] <= dma_done_fault_addr_i;
        task_progress_q[dma_active_slot_q] <= dma_done_progress_i;
        task_error_info_q[dma_active_slot_q] <=
          ((dma_done_command_id_i == task_command_id_q[dma_active_slot_q])
           && task_status_valid(dma_done_status_i)
           && (dma_done_status_i == NPU_STATUS_SUCCESS))
          ? 32'd0
          : make_error_info(
              4'd4,
              ((dma_done_command_id_i ==
                task_command_id_q[dma_active_slot_q])
               && task_status_valid(dma_done_status_i))
              ? dma_done_status_i : NPU_STATUS_BAD_DESC,
              task_opcode_q[dma_active_slot_q]);
        task_done_flags_q[dma_active_slot_q] <= 16'd0;
        task_state_q[dma_active_slot_q] <=
          ((dma_done_command_id_i == task_command_id_q[dma_active_slot_q])
           && task_status_valid(dma_done_status_i)
           && (dma_done_status_i == NPU_STATUS_SUCCESS))
          ? NPU_TASK_SUCCESS : NPU_TASK_ERROR;
        task_notify_q[dma_active_slot_q] <= 1'b1;
        end
      end
      if (matrix_done_valid_i && matrix_done_ready_o) begin
        matrix_active_q <= 1'b0;
        if (!terminal_state(task_state_q[matrix_active_slot_q])) begin
        task_status_q[matrix_active_slot_q] <=
          ((matrix_done_command_id_i ==
            task_command_id_q[matrix_active_slot_q])
           && task_status_valid(matrix_done_status_i))
          ? matrix_done_status_i : NPU_STATUS_BAD_DESC;
        task_fault_addr_q[matrix_active_slot_q] <= matrix_done_fault_addr_i;
        task_progress_q[matrix_active_slot_q] <= matrix_done_progress_i;
        task_error_info_q[matrix_active_slot_q] <=
          ((matrix_done_command_id_i ==
            task_command_id_q[matrix_active_slot_q])
           && task_status_valid(matrix_done_status_i)
           && (matrix_done_status_i == NPU_STATUS_SUCCESS))
          ? 32'd0
          : make_error_info(
              4'd4,
              ((matrix_done_command_id_i ==
                task_command_id_q[matrix_active_slot_q])
               && task_status_valid(matrix_done_status_i))
              ? matrix_done_status_i : NPU_STATUS_BAD_DESC,
              task_opcode_q[matrix_active_slot_q]);
        task_done_flags_q[matrix_active_slot_q] <= 16'd0;
        task_state_q[matrix_active_slot_q] <=
          ((matrix_done_command_id_i == task_command_id_q[matrix_active_slot_q])
           && task_status_valid(matrix_done_status_i)
           && (matrix_done_status_i == NPU_STATUS_SUCCESS))
          ? NPU_TASK_SUCCESS : NPU_TASK_ERROR;
        task_notify_q[matrix_active_slot_q] <= 1'b1;
        end
      end
      if (vector_done_valid_i && vector_done_ready_o) begin
        vector_active_q <= 1'b0;
        if (!terminal_state(task_state_q[vector_active_slot_q])) begin
        task_status_q[vector_active_slot_q] <=
          ((vector_done_command_id_i ==
            task_command_id_q[vector_active_slot_q])
           && task_status_valid(vector_done_status_i))
          ? vector_done_status_i : NPU_STATUS_BAD_DESC;
        task_fault_addr_q[vector_active_slot_q] <= vector_done_fault_addr_i;
        task_progress_q[vector_active_slot_q] <= vector_done_progress_i;
        task_error_info_q[vector_active_slot_q] <=
          ((vector_done_command_id_i ==
            task_command_id_q[vector_active_slot_q])
           && task_status_valid(vector_done_status_i)
           && (vector_done_status_i == NPU_STATUS_SUCCESS))
          ? 32'd0
          : make_error_info(
              4'd4,
              ((vector_done_command_id_i ==
                task_command_id_q[vector_active_slot_q])
               && task_status_valid(vector_done_status_i))
              ? vector_done_status_i : NPU_STATUS_BAD_DESC,
              task_opcode_q[vector_active_slot_q]);
        task_done_flags_q[vector_active_slot_q] <= 16'd0;
        task_state_q[vector_active_slot_q] <=
          ((vector_done_command_id_i == task_command_id_q[vector_active_slot_q])
           && task_status_valid(vector_done_status_i)
           && (vector_done_status_i == NPU_STATUS_SUCCESS))
          ? NPU_TASK_SUCCESS : NPU_TASK_ERROR;
        task_notify_q[vector_active_slot_q] <= 1'b1;
        end
      end
      if (complex_done_valid_i && complex_done_ready_o) begin
        complex_active_q <= 1'b0;
        if (!terminal_state(task_state_q[complex_active_slot_q])) begin
        task_status_q[complex_active_slot_q] <=
          ((complex_done_command_id_i ==
            task_command_id_q[complex_active_slot_q])
           && task_status_valid(complex_done_status_i))
          ? complex_done_status_i : NPU_STATUS_BAD_DESC;
        task_fault_addr_q[complex_active_slot_q] <= complex_done_fault_addr_i;
        task_progress_q[complex_active_slot_q] <= complex_done_progress_i;
        task_error_info_q[complex_active_slot_q] <=
          ((complex_done_command_id_i ==
            task_command_id_q[complex_active_slot_q])
           && task_status_valid(complex_done_status_i)
           && (complex_done_status_i == NPU_STATUS_SUCCESS))
          ? 32'd0
          : make_error_info(
              4'd4,
              ((complex_done_command_id_i ==
                task_command_id_q[complex_active_slot_q])
               && task_status_valid(complex_done_status_i))
              ? complex_done_status_i : NPU_STATUS_BAD_DESC,
              task_opcode_q[complex_active_slot_q]);
        task_done_flags_q[complex_active_slot_q] <= 16'd0;
        task_state_q[complex_active_slot_q] <=
          ((complex_done_command_id_i == task_command_id_q[complex_active_slot_q])
           && task_status_valid(complex_done_status_i)
           && (complex_done_status_i == NPU_STATUS_SUCCESS))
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
      end

      if (task_ack_valid_i && task_ack_ready_o) begin
        task_state_q[ack_select]      <= NPU_TASK_FREE;
        task_notify_q[ack_select]     <= 1'b0;
        task_progress_q[ack_select]   <= 64'd0;
        task_error_info_q[ack_select] <= 32'd0;
        task_done_flags_q[ack_select] <= 16'd0;
        task_event_published_q[ack_select] <= 1'b0;
        task_predecessor_mask_q[ack_select] <= '0;
      end

      if (event_publish_pending_valid_q) begin
        if (task_status_q[event_publish_pending_slot_q] ==
            NPU_STATUS_SUCCESS)
          event_state_q[
            task_signal_q[event_publish_pending_slot_q][7:0]
          ] <= NPU_EVENT_SUCCESS;
        else
          event_state_q[
            task_signal_q[event_publish_pending_slot_q][7:0]
          ] <= NPU_EVENT_ERROR;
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
        dma_dispatch_valid_q     <= 1'b0;
        matrix_dispatch_valid_q  <= 1'b0;
        vector_dispatch_valid_q  <= 1'b0;
        complex_dispatch_valid_q <= 1'b0;
        decode_pending_valid_q   <= 1'b0;
        decode_scan_active_q     <= 1'b0;
        decode_scan_slot_q       <= '0;
        decode_scan_best_valid_q <= 1'b0;
        completion_hold_valid_q  <= 1'b0;
        event_publish_pending_valid_q <= 1'b0;
        ctl_active_q             <= 1'b0;
        ctl_rsp_valid_q          <= 1'b0;
        ctl_ack_release_q        <= 1'b0;
        for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
          task_predecessor_mask_q[slot] <= '0;
          if ((task_state_q[slot] != NPU_TASK_FREE) &&
              !terminal_state(task_state_q[slot])) begin
            task_state_q[slot]      <= NPU_TASK_ERROR;
            task_status_q[slot]     <= NPU_STATUS_ABORTED;
            task_fault_addr_q[slot] <= 48'd0;
            task_progress_q[slot]   <= 64'd0;
            task_error_info_q[slot] <= make_error_info(
              4'd5, NPU_STATUS_ABORTED, task_opcode_q[slot]);
            task_done_flags_q[slot] <= 16'h0004;
            task_notify_q[slot]     <= 1'b1;
          end
        end
      end
    end
  end

endmodule
