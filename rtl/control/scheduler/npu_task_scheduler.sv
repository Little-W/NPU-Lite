module npu_task_scheduler #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned EVENT_COUNT = 255,
  localparam int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  localparam int unsigned TASK_COUNT_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS + 1),
  localparam int unsigned EVENT_ADDR_W =
    (EVENT_COUNT <= 1) ? 1 : $clog2(EVENT_COUNT)
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          enable_i,
  input  logic          quiesce_i,
  input  logic          abort_i,
  input  logic          event_clear_i,

  input  logic          cfe_cmd_valid_i,
  output logic          cfe_cmd_ready_o,
  input  logic [127:0]  cfe_cmd_i,
  input  logic          cfe_desc_present_i,
  input  logic          cfe_desc_valid_i,
  input  logic [2047:0] cfe_desc_flat_i,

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

  output logic          matrix_done_protocol_error_o,
  output logic          scheduler_idle_o,
  output logic          scheduler_quiescent_o,
  output logic [3:0]    engine_quiescent_o,
  output logic [15:0]   task_occupancy_o
);
  import npu_rtl_pkg::*;

  localparam int unsigned MATRIX_ACTIVE_ENTRIES = 2;

  logic [3:0]    task_state_q        [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] task_waiter_active;
  logic [11:0]   task_command_id_q   [TASK_SLOTS];
  logic [3:0]    task_engine_q       [TASK_SLOTS];
  logic [7:0]    task_opcode_q       [TASK_SLOTS];
  logic [7:0]    task_control_window_q [TASK_SLOTS];
  logic [4:0]    task_header_flags_q [TASK_SLOTS];
  logic [11:0]   task_wait0_q        [TASK_SLOTS];
  logic [11:0]   task_wait1_q        [TASK_SLOTS];
  logic [11:0]   task_signal_q       [TASK_SLOTS];
  logic          task_external_desc_q[TASK_SLOTS];
  logic [TASK_IDX_W-1:0] task_age_rank_q [TASK_SLOTS];
  logic [TASK_COUNT_W-1:0] task_table_count_q;
  logic [TASK_SLOTS-1:0] task_predecessor_mask_q [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] released_slots_q;
  logic [TASK_SLOTS-1:0] released_slots_d;
  logic task_ack_release_fire;
  logic ctl_ack_release_fire;
  logic [1:0] task_release_count;
  /*
   * Keep the submitted instruction instead of a 2048-bit expanded
   * descriptor per slot.  LSC accepts address-base and parameter-window
   * writes only while the command ingress, CFE, scheduler, engines, L1, and
   * external AXI memory interface are idle, so these configuration values
   * remain stable for every queued or active task and do not need per-task
   * copies.
   */
`ifndef SYNTHESIS
  /* Historical verification hierarchy; production status is derived. */
  /* verilator lint_off UNUSEDSIGNAL */
  logic [7:0]    task_status_q       [TASK_SLOTS];
  /* verilator lint_on UNUSEDSIGNAL */
`endif
  logic [2:0]    task_error_stage_q  [TASK_SLOTS];
  logic          task_notify_q       [TASK_SLOTS];
  logic          task_event_published_q [TASK_SLOTS];
  /*
   * A completion scan spans TASK_SLOTS cycles.  Remember a slot as soon as
   * it is selected for the completion holding register, and keep it reserved
   * until ACK releases the task.  Without this bit, a scan snapshot taken
   * before completion_ready clears task_notify_q can nominate the same task
   * again after its first ACK.  The duplicate then leaves a sequencer ACK
   * aimed at an already-free command ID and deadlocks long static programs.
   */
  logic          task_completion_reserved_q [TASK_SLOTS];

  /*
   * Fault address and progress are written only by terminal engine
   * completions. Keep them in engine-local result memories instead of a
   * four-writer task-register array. State and error stage qualify each read,
   * so stale payload in a reused slot is never externally visible.
   */
  localparam int unsigned TASK_RESULT_W = 116;
  localparam int unsigned TASK_RESULT_STATUS_LSB = 112;
  localparam int unsigned TASK_RESULT_FAULT_MSB = 111;
  localparam logic [2:0] TASK_ERROR_STAGE_DEPENDENCY = 3'd7;
  logic [TASK_RESULT_W-1:0] completion_result_raw;
  logic [TASK_RESULT_W-1:0] task_query_result_raw;
  logic [TASK_RESULT_W-1:0] ctl_query_result_raw;
  logic [3:0] fence_engine_status;
  logic [TASK_RESULT_FAULT_MSB:0] completion_result;
  logic [TASK_RESULT_FAULT_MSB:0] task_query_result;
  logic [TASK_RESULT_FAULT_MSB:0] ctl_query_result;
  logic dma_result_write_valid;
  logic matrix_result_write_valid;
  logic vector_result_write_valid;
  logic complex_result_write_valid;
  logic [3:0] dma_result_status;
  logic [3:0] matrix_result_status;
  logic [3:0] vector_result_status;
  logic [3:0] complex_result_status;
  logic [7:0] completion_status_value;
  logic [7:0] task_query_status_value;
  logic [7:0] ctl_query_status_value;
  logic completion_uses_engine_result;
  logic task_query_uses_engine_result;
  logic ctl_query_uses_engine_result;
  logic [TASK_IDX_W-1:0] result_read2_addr;
  logic [3:0] result_read2_engine;

  localparam logic [18:0] EVENT_RESET_ENTRY = {
    12'd0, 4'd0, NPU_EVENT_FREE
  };

  logic                    event_write_valid;
  logic [EVENT_ADDR_W-1:0] event_write_addr;
  logic [18:0]             event_write_data;
  logic                    event_table_init_done;
  logic                    event_write_rearm_grant;
  logic                    event_write_publish_grant;

  logic                    event_read0_valid;
  logic [EVENT_ADDR_W-1:0] event_read0_addr;
  logic                    event_read0_rsp_valid;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [18:0]             event_read0_data;
  /* verilator lint_on UNUSEDSIGNAL */
  logic                    event_read1_valid;
  logic [EVENT_ADDR_W-1:0] event_read1_addr;
  logic                    event_read1_rsp_valid;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [18:0]             event_read1_data;
  /* verilator lint_on UNUSEDSIGNAL */
  logic                    event_read2_valid;
  logic [EVENT_ADDR_W-1:0] event_read2_addr;
  logic                    event_read2_rsp_valid;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [18:0]             event_read2_data;
  /* verilator lint_on UNUSEDSIGNAL */
  logic                    event_read3_valid;
  logic [EVENT_ADDR_W-1:0] event_read3_addr;
  logic                    event_read3_rsp_valid;
  logic [18:0]             event_read3_data;
  logic                    event_read4_valid;
  logic [EVENT_ADDR_W-1:0] event_read4_addr;
  logic                    event_read4_rsp_valid;
  logic [18:0]             event_read4_data;

`ifndef SYNTHESIS
  /*
   * Verification code historically inspects these names hierarchically.
   * They mirror committed writes but are excluded from synthesis, so they
   * cannot prevent block-RAM inference.
   */
  /* verilator lint_off UNUSEDSIGNAL */
  logic [2:0] event_state_q      [EVENT_COUNT];
  logic [3:0] event_generation_q [EVENT_COUNT];
  logic [11:0] event_producer_q  [EVENT_COUNT];
  /* verilator lint_on UNUSEDSIGNAL */
`endif

  logic        dma_active_q;
  logic [MATRIX_ACTIVE_ENTRIES-1:0] matrix_active_valid_q;
  logic        matrix_active_q;
  logic        vector_active_q;
  logic        complex_active_q;
  logic [TASK_IDX_W-1:0] dma_active_slot_q;
  logic [TASK_IDX_W-1:0] matrix_active_slot_q [MATRIX_ACTIVE_ENTRIES];
  logic [TASK_IDX_W-1:0] vector_active_slot_q;
  logic [TASK_IDX_W-1:0] complex_active_slot_q;
  logic [MATRIX_ACTIVE_ENTRIES-1:0] matrix_done_match;
  logic matrix_done_unique_match;
  logic matrix_done_match_index;
  logic matrix_active_has_free;
  logic matrix_active_alloc_index;
  logic matrix_active_accept_capacity;
  logic matrix_done_fire;
  logic matrix_task_fire;
  logic dma_done_fire;
  logic dma_task_fire;
  logic vector_done_fire;
  logic vector_task_fire;
  logic complex_done_fire;
  logic complex_task_fire;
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
  /*
   * Each staged task keeps only descriptor ranges consumed by its engine.
   * Constant-zero gaps are created at the engine interface.  This shortens
   * the staging registers without adding a dispatch cycle.
   */
  localparam int unsigned DMA_DISPATCH_DESC_W = 1512;
  /*
   * External descriptors are a software-visible 256-byte ABI.  Preserve all
   * bytes through engine acceptance, including reserved extension bytes, so
   * a later descriptor revision cannot be silently truncated by scheduler
   * staging.  DMA/Vector remain compact because they are inline-only.
   */
  localparam int unsigned MATRIX_DISPATCH_DESC_W = 2048;
  localparam int unsigned VECTOR_DISPATCH_DESC_W = 1128;
  localparam int unsigned COMPLEX_DISPATCH_DESC_W = 2048;
  logic [DMA_DISPATCH_DESC_W-1:0] dma_dispatch_desc_q;
  logic [MATRIX_DISPATCH_DESC_W-1:0] matrix_dispatch_desc_q;
  logic [VECTOR_DISPATCH_DESC_W-1:0] vector_dispatch_desc_q;
  logic [COMPLEX_DISPATCH_DESC_W-1:0] complex_dispatch_desc_q;
  logic [127:0] dispatch_decode_cmd;
  logic [3:0] weight_window_q;
  logic [7:0] kv_window_q;
  logic [47:0] effective_weight_base;
  logic [47:0] effective_kv_base;
  /*
   * Dispatch uses two registered stages.  The first captures a task command
   * from the task-command RAM; the second captures the decoded descriptor.
   * Engine queues consume the second register on the following cycle.
   */
  logic [127:0] dispatch_decode_cmd_q;
  // Descriptor RAM replies are held until the next decode selection.
  // The compact engine descriptor is captured before decode_pending clears;
  // another full-width dispatch payload register is unnecessary.
  wire [2047:0] dispatch_external_desc_q = decode_pending_desc_flat_q;
  logic dispatch_decode_external_q;
  logic decode_build_phase_q;
  logic decode_desc_capture_phase_q;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [2047:0] inline_decode_desc_flat;
  logic [2047:0] dispatch_decode_desc_flat;
  /* verilator lint_on UNUSEDSIGNAL */
  logic shared_decode_valid;
  logic [3:0] shared_decode_engine;
  logic [7:0] shared_decode_opcode;
  logic ctl_active_q;
  logic [1:0] ctl_op_q;
  logic [11:0] ctl_arg0_q;
  logic [31:0] ctl_arg1_q;
  logic [31:0] ctl_wait_count_q;
  logic ctl_wait_resolved_q;
  logic ctl_rsp_valid_q;
  logic [63:0] ctl_rsp_data_q;
  logic ctl_ack_release_q;
  logic [TASK_IDX_W-1:0] ctl_ack_slot_q;
  logic [TASK_SLOTS-1:0] ctl_fence_target_q;
  logic [TASK_IDX_W-1:0] ctl_fence_target_rank_q [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] ctl_fence_snapshot_terminal_q;
  logic [TASK_SLOTS-1:0] ctl_fence_snapshot_engine_result_q;
  logic [7:0] ctl_fence_snapshot_status_q [TASK_SLOTS];
  logic [TASK_IDX_W-1:0] ctl_fence_scan_slot_q;
  logic [7:0] ctl_fence_status_q;
  logic [TASK_COUNT_W-1:0] ctl_fence_failure_rank_q;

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
  logic [TASK_SLOTS-1:0] query_match;
  logic [TASK_SLOTS-1:0] ctl_query_match;
  logic [TASK_SLOTS-1:0] ack_match;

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
  logic completion_scan_current_valid;
  logic event_publish_scan_current_valid;
  logic control_scan_current_valid;
  logic completion_scan_winner_valid;
  logic event_publish_scan_winner_valid;
  logic control_scan_winner_valid;
  logic [TASK_IDX_W-1:0] completion_scan_winner_slot;
  logic [TASK_IDX_W-1:0] event_publish_scan_winner_slot;
  logic [TASK_IDX_W-1:0] control_scan_winner_slot;
  logic completion_scan_round_dirty;
  logic event_publish_scan_round_dirty;
  logic control_scan_round_dirty;
  logic control_exec_valid_q;
  logic [TASK_IDX_W-1:0] control_exec_slot_q;
  logic control_exec_task_valid;

  logic order_blocked      [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] task_live_mask;
  logic wait_task_found;
  logic [TASK_IDX_W-1:0] wait_scan_slot_q;
  logic [11:0] wait_eval_wait0_ref_q;
  logic [11:0] wait_eval_wait1_ref_q;
  logic wait_eval_join_any_q;
  logic [11:0] wait_scan_wait0_ref;
  logic [11:0] wait_scan_wait1_ref;
  logic [2:0] wait_scan_wait0_state;
  logic [2:0] wait_scan_wait1_state;
  logic [3:0] wait_scan_wait0_generation;
  logic [3:0] wait_scan_wait1_generation;
  logic [1:0] wait_scan_wait0_result;
  logic [1:0] wait_scan_wait1_result;
  logic wait_eval_valid_q;
  logic [TASK_IDX_W-1:0] wait_eval_slot_q;
  logic [11:0] wait_eval_command_id_q;
  logic wait_eval_dependency_success_q;
  logic wait_eval_dependency_failed_q;
  logic [TASK_SLOTS-1:0] cmd_predecessor_mask;
  logic cmd_static_valid;
  logic cmd_capture;
  logic cmd_accept;
  logic ctl_conflicts_with_cmd_capture;
  logic cmd_accept_static_valid;
  logic cmd_admit_event_resources_valid;
  logic [11:0] cmd_admit_wait0_resolved;
  logic [11:0] cmd_admit_wait1_resolved;
  logic [11:0] cmd_admit_signal_resolved;
  logic [2:0] cmd_admit_wait0_state;
  logic [2:0] cmd_admit_wait1_state;
  logic [2:0] cmd_admit_signal_state;
  logic [3:0] cmd_admit_wait0_generation;
  logic [3:0] cmd_admit_wait1_generation;
  logic [3:0] cmd_admit_signal_generation;
  logic ctl_fence_pending;
  logic [TASK_SLOTS-1:0] ctl_fence_accept_target;
  logic [TASK_SLOTS-1:0] ctl_fence_scan_next_target;
  logic [7:0] ctl_fence_scan_next_status;
  logic [TASK_COUNT_W-1:0] ctl_fence_scan_next_failure_rank;
  logic ctl_fence_scan_current_done;
  logic [7:0] ctl_fence_scan_current_status;
  logic [TASK_COUNT_W-1:0] ctl_fence_scan_current_rank;
  logic ctl_fence_scan_last;
  logic [11:0] cmd_command_id;
  logic [3:0] cmd_engine;
  logic [7:0] cmd_opcode;
  logic [4:0] cmd_header_flags;
  logic [11:0] cmd_wait0;
  logic [11:0] cmd_wait1;
  logic [11:0] cmd_signal;
  logic cmd_is_inline_rearm;
  logic cmd_admit_valid_q;
  logic [TASK_IDX_W-1:0] cmd_admit_slot_q;
  logic [11:0] cmd_admit_command_id_q;
  logic [3:0] cmd_admit_engine_q;
  logic [7:0] cmd_admit_opcode_q;
  logic [4:0] cmd_admit_header_flags_q;
  logic [11:0] cmd_admit_wait0_q;
  logic [11:0] cmd_admit_wait1_q;
  logic [11:0] cmd_admit_signal_q;
  logic cmd_admit_static_valid_q;
  logic cmd_admit_is_inline_rearm_q;
  logic cmd_admit_external_desc_q;
  logic [TASK_SLOTS-1:0] cmd_admit_predecessor_mask_q;
  logic [127:0] cmd_admit_cmd_q;
  logic [2047:0] cmd_admit_desc_flat_q;
  logic inline_desc_valid;
  logic [3:0] inline_engine;
  logic [7:0] inline_opcode;
  logic decode_pending_valid_q;
  logic [3:0] decode_pending_engine_q;
  logic [TASK_IDX_W-1:0] decode_pending_slot_q;
  logic [7:0] decode_pending_opcode_q;
  logic [11:0] decode_pending_command_id_q;
  logic [127:0] decode_pending_cmd_q;
  logic [2047:0] decode_pending_desc_flat_q;
  logic decode_scan_active_q;
  logic [TASK_IDX_W-1:0] decode_scan_slot_q;
  logic [TASK_SLOTS-1:0] decode_scan_mask_q;
  logic decode_scan_best_valid_q;
  logic [TASK_IDX_W-1:0] decode_scan_best_slot_q;
  logic [TASK_SLOTS-1:0] decode_eligible_mask;
  logic [3:0] decode_scan_current_engine;
  logic decode_scan_current_eligible;
  logic decode_scan_best_eligible;
  logic decode_scan_winner_valid;
  logic decode_scan_winner_live_valid;
  logic [TASK_IDX_W-1:0] decode_scan_winner_slot;
  logic [3:0] decode_scan_winner_engine;
  logic decode_pending_task_valid;
  logic task_cmd_read_valid;
  logic [TASK_IDX_W-1:0] task_cmd_read_addr;
  logic cmd_uses_external_desc;
  logic [11:0] control_rearm_current_ref;
  logic control_rearm_eval_valid_q;
  logic [TASK_IDX_W-1:0] control_rearm_eval_slot_q;
  logic [11:0] control_rearm_eval_command_id_q;
  logic [11:0] control_rearm_eval_ref_q;
  logic [6:0] control_rearm_eval_entry_q;
  logic control_rearm_eval_entry_valid;
  logic control_rearm_eval_success;
  logic control_rearm_busy;
  logic control_rearm_range_active_q;
  logic [7:0] control_rearm_range_next_q;
  logic [7:0] control_rearm_range_last_q;
  logic [TASK_IDX_W-1:0] control_rearm_range_slot_q;
  logic [11:0] control_rearm_range_command_id_q;
  logic control_rearm_range_eval_valid_q;
  logic [TASK_IDX_W-1:0] control_rearm_range_eval_slot_q;
  logic [11:0] control_rearm_range_eval_command_id_q;
  logic [7:0] control_rearm_range_eval_id_q;
  logic [6:0] control_rearm_range_eval_entry_q;
  logic control_rearm_range_rsp;
  logic control_rearm_range_success;

  typedef enum logic [2:0] {
    EVENT_READ3_NONE,
    EVENT_READ3_REARM,
    EVENT_READ3_REARM_RANGE,
    EVENT_READ3_CTL_INITIAL,
    EVENT_READ3_CTL_POLL
  } event_read3_kind_e;
  event_read3_kind_e event_read3_kind_d;
  event_read3_kind_e event_read3_kind_q;
  logic ctl_event_eval_valid_q;
  event_read3_kind_e ctl_event_eval_kind_q;
  logic [11:0] ctl_event_eval_ref_q;
  logic [18:0] ctl_event_eval_data_q;
  logic [11:0] event_read3_ref_d;
  logic [11:0] event_read3_ref_q;
  logic [TASK_IDX_W-1:0] event_read3_rearm_slot_q;
  logic [11:0] event_read3_rearm_command_id_q;
  logic [11:0] event_query_ref_q;
  logic event_query_cmd_capture_match_q;
`ifndef SYNTHESIS
  logic [18:0] event_query_reference_data;
  logic event_query_reference_found;
  logic [2:0] event_query_reference_state;
  logic [11:0] event_query_reference_producer;
`endif

  assign cmd_command_id   = npu_cmd_command_id(cfe_cmd_i);
  assign cmd_engine       = inline_engine;
  assign cmd_opcode       = inline_opcode;
  assign cmd_header_flags = {
    cfe_cmd_i[84] ||
      ((inline_engine == NPU_ENGINE_CONTROL) &&
       ((inline_opcode == NPU_OPCODE_SET_WEIGHT_WINDOW) ||
        (inline_opcode == NPU_OPCODE_SET_KV_WINDOW))),
    1'b0, cfe_cmd_i[85], cfe_cmd_i[86], cfe_cmd_i[87]
  };
  assign cmd_wait0        = npu_cmd_wait0(cfe_cmd_i);
  assign cmd_wait1        = npu_cmd_wait1(cfe_cmd_i);
  assign cmd_signal       = npu_cmd_signal(cfe_cmd_i);
  assign cmd_is_inline_rearm =
    (cmd_engine == NPU_ENGINE_CONTROL) &&
    ((cmd_opcode == NPU_OPCODE_EVENT_REARM) ||
     (cmd_opcode == NPU_OPCODE_EVENT_REARM_RANGE));

  /*
   * Command admission and dispatch preparation share one descriptor builder.
   * A prepared descriptor is saved with its engine queue, which lets all four
   * valid outputs remain independent while an engine applies backpressure.
   */
  assign dispatch_decode_cmd =
    decode_build_phase_q ? dispatch_decode_cmd_q : cfe_cmd_i;
  assign dispatch_decode_desc_flat = dispatch_decode_external_q
    ? dispatch_external_desc_q : inline_decode_desc_flat;
  assign effective_weight_base =
    weight_base_i + {20'd0, weight_window_q, 24'd0};
  assign effective_kv_base =
    kv_base_i + {16'd0, kv_window_q, 24'd0};

  npu_inline_desc_decode u_shared_decode (
    .cmd_i(dispatch_decode_cmd),
    .input_base_i(input_base_i),
    .weight_base_i(effective_weight_base),
    .work_base_i(work_base_i),
    .output_base_i(output_base_i),
    .kv_base_i(effective_kv_base),
    .param_l1_base_i(param_l1_base_i),
    .valid_o(shared_decode_valid),
    .engine_o(shared_decode_engine),
    .opcode_o(shared_decode_opcode),
    .desc_flat_o(inline_decode_desc_flat)
  );

  assign inline_desc_valid = shared_decode_valid;
  assign inline_engine = shared_decode_engine;
  assign inline_opcode = shared_decode_opcode;

  npu_event_table_sync #(
    .EVENT_COUNT(EVENT_COUNT),
    .READ0_RESPONSE_FORWARD(1'b0),
    .READ1_RESPONSE_FORWARD(1'b0),
    .READ2_RESPONSE_FORWARD(1'b0),
    .READ3_RESPONSE_FORWARD(1'b1),
    .READ4_RESPONSE_FORWARD(1'b0)
  ) u_event_table (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(event_clear_i),
    .init_done_o(event_table_init_done),
    .write_valid_i(event_write_valid),
    .write_addr_i(event_write_addr),
    .write_data_i(event_write_data),
    .read0_valid_i(event_read0_valid),
    .read0_addr_i(event_read0_addr),
    .read0_valid_o(event_read0_rsp_valid),
    .read0_data_o(event_read0_data),
    .read1_valid_i(event_read1_valid),
    .read1_addr_i(event_read1_addr),
    .read1_valid_o(event_read1_rsp_valid),
    .read1_data_o(event_read1_data),
    .read2_valid_i(event_read2_valid),
    .read2_addr_i(event_read2_addr),
    .read2_valid_o(event_read2_rsp_valid),
    .read2_data_o(event_read2_data),
    .read3_valid_i(event_read3_valid),
    .read3_addr_i(event_read3_addr),
    .read3_valid_o(event_read3_rsp_valid),
    .read3_data_o(event_read3_data),
    .read4_valid_i(event_read4_valid),
    .read4_addr_i(event_read4_addr),
    .read4_valid_o(event_read4_rsp_valid),
    .read4_data_o(event_read4_data)
  );

  npu_task_cmd_sync_mem #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_task_cmd_mem (
    .clk_i(clk_i),
    .write_valid_i(cmd_accept),
    .write_addr_i(cmd_admit_slot_q),
    .write_data_i(cmd_admit_cmd_q),
    .read_valid_i(task_cmd_read_valid),
    .read_addr_i(task_cmd_read_addr),
    .read_data_o(decode_pending_cmd_q)
  );

  npu_task_desc_sync_mem #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_task_desc_mem (
    .clk_i(clk_i),
    .write_valid_i(cmd_accept && cmd_admit_external_desc_q),
    .write_addr_i(cmd_admit_slot_q),
    .write_data_i(cmd_admit_desc_flat_q),
    .read_valid_i(task_cmd_read_valid),
    .read_addr_i(task_cmd_read_addr),
    .read_data_o(decode_pending_desc_flat_q)
  );

  function automatic logic terminal_state(input logic [3:0] state);
    return (state == NPU_TASK_SUCCESS) || (state == NPU_TASK_ERROR);
  endfunction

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

  function automatic logic engine_has_result(input logic [3:0] engine);
    return (engine == NPU_ENGINE_DMA) ||
           (engine == NPU_ENGINE_MATRIX) ||
           (engine == NPU_ENGINE_VECTOR) ||
           (engine == NPU_ENGINE_COMPLEX);
  endfunction

  function automatic logic [31:0] make_error_info(
    input logic [2:0] stage,
    input logic [7:0] status,
    input logic [7:0] opcode
  );
    logic [2:0] software_stage;
    begin
      software_stage = (stage == TASK_ERROR_STAGE_DEPENDENCY)
        ? 3'd6 : stage;
      return {1'b0, software_stage, 4'd0, status, 8'hff, opcode};
    end
  endfunction

  function automatic logic [7:0] task_metadata_status(
    input logic [2:0] error_stage
  );
    unique case (error_stage)
      3'd4: return NPU_STATUS_BAD_DESC;
      3'd5: return NPU_STATUS_ABORTED;
      3'd6: return NPU_STATUS_BAD_DESC;
      TASK_ERROR_STAGE_DEPENDENCY:
        return NPU_STATUS_DEPENDENCY_FAILED;
      default: return NPU_STATUS_SUCCESS;
    endcase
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
        return !dma_dispatch_valid_q;
      NPU_ENGINE_MATRIX:
        /*
         * Continue scanning while either active entry is free.  A valid
         * completion may release and replace an entry in the same cycle.
         */
        return !matrix_dispatch_valid_q &&
               matrix_active_accept_capacity;
      NPU_ENGINE_VECTOR:
        return !vector_dispatch_valid_q;
      NPU_ENGINE_COMPLEX:
        return !complex_dispatch_valid_q;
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
          && !terminal_state(task_state_q[slot])) begin
        ctl_fence_pending = 1'b1;
      end
    end
  end

  /*
   * AXI FENCE examines one captured task slot per cycle.  The terminal
   * snapshot retains a task result if software acknowledges that task on
   * the same edge that accepts the FENCE request.  A captured slot remains
   * unavailable for admission until the scan clears its target bit, so its
   * compact captured age remains attached to the same task.
   */
  always_comb begin
    ctl_fence_scan_next_target = ctl_fence_target_q;
    ctl_fence_scan_next_status = ctl_fence_status_q;
    ctl_fence_scan_next_failure_rank = ctl_fence_failure_rank_q;
    ctl_fence_scan_current_done = 1'b0;
    ctl_fence_scan_current_status = NPU_STATUS_SUCCESS;
    ctl_fence_scan_current_rank = TASK_COUNT_W'(
      ctl_fence_target_rank_q[ctl_fence_scan_slot_q]
    );
    ctl_fence_scan_last =
      ctl_fence_scan_slot_q == TASK_IDX_W'(TASK_SLOTS - 1);

    if (ctl_fence_target_q[ctl_fence_scan_slot_q]) begin
      if (ctl_fence_snapshot_terminal_q[ctl_fence_scan_slot_q]) begin
        ctl_fence_scan_current_done = 1'b1;
        ctl_fence_scan_current_status =
          ctl_fence_snapshot_engine_result_q[ctl_fence_scan_slot_q]
            ? {4'd0,
               fence_engine_status}
            : ctl_fence_snapshot_status_q[ctl_fence_scan_slot_q];
      end else if (task_state_q[ctl_fence_scan_slot_q] ==
                   NPU_TASK_FREE) begin
        ctl_fence_scan_current_done = 1'b1;
      end else if (terminal_state(
                     task_state_q[ctl_fence_scan_slot_q])) begin
        ctl_fence_scan_current_done = 1'b1;
        ctl_fence_scan_current_status =
          ((task_error_stage_q[ctl_fence_scan_slot_q] == 3'd4) &&
           engine_has_result(task_engine_q[ctl_fence_scan_slot_q]))
            ? {4'd0,
               fence_engine_status}
            : task_metadata_status(
                task_error_stage_q[ctl_fence_scan_slot_q]
              );
      end

      if (ctl_fence_scan_current_done) begin
        ctl_fence_scan_next_target[ctl_fence_scan_slot_q] = 1'b0;
        if ((ctl_fence_scan_current_status != NPU_STATUS_SUCCESS)
            && (ctl_fence_scan_current_rank <
                ctl_fence_scan_next_failure_rank)) begin
          ctl_fence_scan_next_status = ctl_fence_scan_current_status;
          ctl_fence_scan_next_failure_rank =
            ctl_fence_scan_current_rank;
        end
      end
    end
  end

  /* ONLINE_SOFTMAX_PV (field 49) is a compact inline command and is
   * expanded by npu_inline_desc_decode.  Keep the external-descriptor path
   * limited to commands that actually carry a DDR descriptor. */
  assign cmd_uses_external_desc = cfe_cmd_i[127:122] == 6'd48 ||
                                  cfe_cmd_i[127:122] == 6'd50 ||
                                  cfe_cmd_i[127:122] ==
                                    NPU_CMD_FIELD_MQR4_CONTINUE ||
                                  cfe_cmd_i[127:122] ==
                                    NPU_CMD_FIELD_MQR4_INLINE ||
                                  cfe_cmd_i[127:122] ==
                                    NPU_CMD_FIELD_DYNAMIC_A8_INLINE;
  assign cmd_static_valid = cmd_uses_external_desc
    ? (cfe_desc_present_i && cfe_desc_valid_i &&
       (cfe_desc_flat_i[15:8] == {4'd0, cmd_engine}) &&
       (cfe_desc_flat_i[31:16] == 16'd256) &&
        ((((cfe_cmd_i[127:122] == 6'd48) ||
          (cfe_cmd_i[127:122] == NPU_CMD_FIELD_MQR4_CONTINUE) ||
          (cfe_cmd_i[127:122] == NPU_CMD_FIELD_MQR4_INLINE)) &&
         (cfe_desc_flat_i[7:0] == 8'd2 ||
          cfe_desc_flat_i[7:0] == 8'd3)) ||
        ((cfe_cmd_i[127:122] != 6'd48) &&
         (cfe_cmd_i[127:122] != NPU_CMD_FIELD_MQR4_CONTINUE) &&
         (cfe_cmd_i[127:122] != NPU_CMD_FIELD_MQR4_INLINE) &&
         (cfe_desc_flat_i[7:0] == 8'd1))))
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

  always_comb begin
    cmd_admit_wait0_state = event_read0_data[2:0];
    cmd_admit_wait1_state = event_read1_data[2:0];
    cmd_admit_signal_state = event_read2_data[2:0];
    cmd_admit_wait0_generation = event_read0_data[6:3];
    cmd_admit_wait1_generation = event_read1_data[6:3];
    cmd_admit_signal_generation = event_read2_data[6:3];

    cmd_admit_wait0_resolved = cmd_admit_wait0_q;
    cmd_admit_wait1_resolved = cmd_admit_wait1_q;
    cmd_admit_signal_resolved = cmd_admit_signal_q;
    if ((cmd_admit_wait0_q != NPU_EVENT_NONE) &&
        (cmd_admit_wait0_q[7:0] < 8'(EVENT_COUNT))) begin
      cmd_admit_wait0_resolved = {
        cmd_admit_wait0_generation, cmd_admit_wait0_q[7:0]
      };
    end
    if ((cmd_admit_wait1_q != NPU_EVENT_NONE) &&
        (cmd_admit_wait1_q[7:0] < 8'(EVENT_COUNT))) begin
      cmd_admit_wait1_resolved = {
        cmd_admit_wait1_generation, cmd_admit_wait1_q[7:0]
      };
    end
    if ((cmd_admit_signal_q != NPU_EVENT_NONE) &&
        (cmd_admit_signal_q[7:0] < 8'(EVENT_COUNT))) begin
      cmd_admit_signal_resolved = {
        cmd_admit_signal_generation, cmd_admit_signal_q[7:0]
      };
    end

    cmd_admit_event_resources_valid =
      event_read0_rsp_valid && event_read1_rsp_valid
      && event_read2_rsp_valid;
    if (cmd_admit_wait0_q != NPU_EVENT_NONE) begin
      if ((cmd_admit_wait0_q[7:0] >= 8'(EVENT_COUNT)) ||
          (cmd_admit_wait0_state == NPU_EVENT_FREE)) begin
        cmd_admit_event_resources_valid = 1'b0;
      end
    end
    if (cmd_admit_wait1_q != NPU_EVENT_NONE) begin
      if ((cmd_admit_wait1_q[7:0] >= 8'(EVENT_COUNT)) ||
          (cmd_admit_wait1_state == NPU_EVENT_FREE)) begin
        cmd_admit_event_resources_valid = 1'b0;
      end
    end

    if (cmd_admit_is_inline_rearm_q) begin
      if ((cmd_admit_wait0_q != NPU_EVENT_NONE) ||
          (cmd_admit_wait1_q != NPU_EVENT_NONE) ||
          (cmd_admit_signal_q == NPU_EVENT_NONE) ||
          (cmd_admit_signal_q[7:0] >= 8'(EVENT_COUNT)) ||
          (cmd_admit_signal_state == NPU_EVENT_FREE)) begin
        /* A rearm is an ordered control barrier.  Its producer may still
         * be PENDING, and consumers may still be parked on that event when
         * the command is admitted; the predecessor mask holds execution
         * until those tasks drain.  Rejecting either case here turns a
         * valid EVENT_REARM_RANGE into BAD_DESC before the barrier can run. */
        cmd_admit_event_resources_valid = 1'b0;
      end
    end else if (cmd_admit_signal_q != NPU_EVENT_NONE) begin
      if ((cmd_admit_signal_q[7:0] >= 8'(EVENT_COUNT)) ||
          (cmd_admit_signal_state != NPU_EVENT_FREE) ||
          event_has_live_waiter(cmd_admit_signal_resolved) ||
          (cmd_admit_signal_resolved == cmd_admit_wait0_resolved) ||
          (cmd_admit_signal_resolved == cmd_admit_wait1_resolved)) begin
        cmd_admit_event_resources_valid = 1'b0;
      end
    end
  end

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
                 !(|axi_ctl_arg1_i[63:32]) &&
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
      wait_scan_wait0_state
    );
    wait_scan_wait1_result = classify_wait_event(
      wait_scan_wait1_ref,
      wait_scan_wait1_generation,
      wait_scan_wait1_state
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

  /*
   * The replicated memories share one write.  Command reservation has
   * priority because the admission stage cannot expose a second command
   * until that reservation is committed.  Rearm and publication requests
   * retain their pending registers until granted.
   */
  always_comb begin
    event_write_valid = 1'b0;
    event_write_addr = '0;
    event_write_data = EVENT_RESET_ENTRY;
    event_write_rearm_grant = 1'b0;
    event_write_publish_grant = 1'b0;

    if (cmd_accept && cmd_accept_static_valid &&
        (cmd_admit_signal_resolved != NPU_EVENT_NONE) &&
        !cmd_admit_is_inline_rearm_q) begin
      event_write_valid = 1'b1;
      event_write_addr =
        EVENT_ADDR_W'(cmd_admit_signal_resolved[7:0]);
      event_write_data = {
        cmd_admit_command_id_q,
        cmd_admit_signal_resolved[11:8],
        NPU_EVENT_PENDING
      };
    end else if (control_rearm_eval_valid_q &&
                 control_rearm_eval_success) begin
      event_write_valid = 1'b1;
      event_write_addr =
        EVENT_ADDR_W'(control_rearm_eval_ref_q[7:0]);
      event_write_data = {
        12'd0,
        control_rearm_eval_ref_q[11:8] + 1'b1,
        NPU_EVENT_FREE
      };
      event_write_rearm_grant = 1'b1;
    end else if (control_rearm_range_success) begin
      event_write_valid = 1'b1;
      event_write_addr =
        EVENT_ADDR_W'(control_rearm_range_eval_id_q);
      event_write_data = {
        12'd0,
        control_rearm_range_eval_entry_q[6:3] + 1'b1,
        NPU_EVENT_FREE
      };
      event_write_rearm_grant = 1'b1;
    end else if (event_publish_pending_valid_q) begin
      event_write_valid = 1'b1;
      event_write_addr = EVENT_ADDR_W'(
        task_signal_q[event_publish_pending_slot_q][7:0]
      );
      event_write_data = {
        task_command_id_q[event_publish_pending_slot_q],
        task_signal_q[event_publish_pending_slot_q][11:8],
        (task_state_q[event_publish_pending_slot_q] ==
         NPU_TASK_SUCCESS)
          ? NPU_EVENT_SUCCESS : NPU_EVENT_ERROR
      };
      event_write_publish_grant = 1'b1;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n || abort_i) begin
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

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n || abort_i) begin
      control_rearm_eval_valid_q <= 1'b0;
      control_rearm_eval_slot_q <= '0;
      control_rearm_eval_command_id_q <= 12'd0;
      control_rearm_eval_ref_q <= NPU_EVENT_NONE;
      control_rearm_eval_entry_q <= EVENT_RESET_ENTRY[6:0];
    end else begin
      if (control_rearm_eval_valid_q &&
          (!control_rearm_eval_success ||
           event_write_rearm_grant))
        control_rearm_eval_valid_q <= 1'b0;

      if (event_read3_rsp_valid &&
          (event_read3_kind_q == EVENT_READ3_REARM)) begin
        control_rearm_eval_valid_q <= 1'b1;
        control_rearm_eval_slot_q <= event_read3_rearm_slot_q;
        control_rearm_eval_command_id_q <=
          event_read3_rearm_command_id_q;
        control_rearm_eval_ref_q <= event_read3_ref_q;
        control_rearm_eval_entry_q <= event_read3_data[6:0];
      end
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      for (int unsigned event_idx = 0;
           event_idx < EVENT_COUNT; event_idx++) begin
        event_state_q[event_idx] <= NPU_EVENT_FREE;
        event_generation_q[event_idx] <= 4'd0;
        event_producer_q[event_idx] <= 12'd0;
      end
    end else if (event_write_valid) begin
      event_state_q[event_write_addr] <= event_write_data[2:0];
      event_generation_q[event_write_addr] <= event_write_data[6:3];
      event_producer_q[event_write_addr] <= event_write_data[18:7];
    end
  end
`endif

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
   * cycle, and only the oldest eligible task seen during the scan is
   * retained.  Age ranks are compacted whenever slots are released and are
   * independent of the lifetime submission counter.  Eligibility is sampled
   * once at the start of a round.  This prevents an engine becoming idle in
   * the middle of a round from exposing only the later slots in that round.
   * The selected task is checked against the live state before it is passed
   * to the decoder.
   */
  always_comb begin
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      decode_eligible_mask[slot] =
        (task_state_q[slot] == NPU_TASK_READY) &&
        !order_blocked[slot] &&
        dispatch_engine_available(task_engine_q[slot]);
    end

    decode_scan_current_engine =
      task_engine_q[decode_scan_slot_q];
    decode_scan_current_eligible = decode_scan_active_q
                                 ? decode_scan_mask_q[decode_scan_slot_q]
                                 : decode_eligible_mask[decode_scan_slot_q];

    decode_scan_best_eligible = decode_scan_best_valid_q;

    decode_scan_winner_valid  = decode_scan_best_eligible;
    decode_scan_winner_slot   = decode_scan_best_slot_q;
    decode_scan_winner_engine =
      task_engine_q[decode_scan_best_slot_q];
    if (decode_scan_current_eligible &&
        (!decode_scan_winner_valid ||
         (task_age_rank_q[decode_scan_slot_q] <
          task_age_rank_q[decode_scan_best_slot_q]))) begin
      decode_scan_winner_valid  = 1'b1;
      decode_scan_winner_slot   = decode_scan_slot_q;
      decode_scan_winner_engine = decode_scan_current_engine;
    end

    decode_scan_winner_live_valid =
      decode_scan_winner_valid &&
      decode_eligible_mask[decode_scan_winner_slot];

    decode_pending_task_valid =
      (task_state_q[decode_pending_slot_q] == NPU_TASK_READY) &&
      (task_engine_q[decode_pending_slot_q] ==
       decode_pending_engine_q) &&
      (task_command_id_q[decode_pending_slot_q] ==
       decode_pending_command_id_q) &&
      !order_blocked[decode_pending_slot_q];

    task_cmd_read_valid =
      !abort_i && !decode_pending_valid_q &&
      decode_scan_winner_live_valid &&
      (((TASK_SLOTS == 1) && !decode_scan_active_q) ||
       (decode_scan_active_q &&
        (decode_scan_slot_q == TASK_IDX_W'(TASK_SLOTS - 1))));
    task_cmd_read_addr = decode_scan_winner_slot;
  end

  always_comb begin
    completion_eligible_mask    = '0;
    event_publish_eligible_mask = '0;
    control_eligible_mask       = '0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      completion_eligible_mask[slot] = task_notify_q[slot] &&
                                       !task_completion_reserved_q[slot];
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
   * counter.  Each client keeps its own oldest candidate.  Compact live-task
   * ranks reduce these comparisons to TASK_IDX_W bits and cannot wrap while
   * an old task remains resident.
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
    event_publish_scan_winner_valid = event_publish_scan_best_valid_q;
    event_publish_scan_winner_slot  = event_publish_scan_best_slot_q;
    control_scan_winner_valid = control_scan_best_valid_q;
    control_scan_winner_slot  = control_scan_best_slot_q;

    if (TASK_SLOTS == 1) begin
      completion_scan_current_valid = completion_eligible_mask[0];
      event_publish_scan_current_valid = event_publish_eligible_mask[0];
      control_scan_current_valid = control_eligible_mask[0];
      completion_scan_winner_valid = completion_scan_current_valid;
      completion_scan_winner_slot  = '0;
      event_publish_scan_winner_valid = event_publish_scan_current_valid;
      event_publish_scan_winner_slot  = '0;
      control_scan_winner_valid = control_scan_current_valid;
      control_scan_winner_slot  = '0;
    end else begin
      if (completion_scan_current_valid &&
          (!completion_scan_winner_valid ||
           (task_age_rank_q[select_scan_slot_q] <
            task_age_rank_q[completion_scan_winner_slot]))) begin
        completion_scan_winner_valid = 1'b1;
        completion_scan_winner_slot  = select_scan_slot_q;
      end
      if (event_publish_scan_current_valid &&
          (!event_publish_scan_winner_valid ||
           (task_age_rank_q[select_scan_slot_q] <
            task_age_rank_q[event_publish_scan_winner_slot]))) begin
        event_publish_scan_winner_valid = 1'b1;
        event_publish_scan_winner_slot  = select_scan_slot_q;
      end
      if (control_scan_current_valid &&
          (!control_scan_winner_valid ||
           (task_age_rank_q[select_scan_slot_q] <
            task_age_rank_q[control_scan_winner_slot]))) begin
        control_scan_winner_valid = 1'b1;
        control_scan_winner_slot  = select_scan_slot_q;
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
        completion_eligible_mask[completion_scan_winner_slot];
      event_publish_found =
        event_publish_scan_winner_valid &&
        !event_publish_scan_round_dirty &&
        event_publish_eligible_mask[event_publish_scan_winner_slot];
      control_select_found =
        control_scan_winner_valid &&
        !control_scan_round_dirty &&
        control_eligible_mask[control_scan_winner_slot];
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
        end
        if (event_publish_eligible_mask[0]) begin
          event_publish_scan_best_slot_q <= '0;
        end
        if (control_eligible_mask[0]) begin
          control_scan_best_slot_q <= '0;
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
      event_publish_scan_best_valid_q <= event_publish_scan_winner_valid;
      event_publish_scan_best_slot_q <= event_publish_scan_winner_slot;
      control_scan_best_valid_q <= control_scan_winner_valid;
      control_scan_best_slot_q <= control_scan_winner_slot;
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
      !order_blocked[control_exec_slot_q] &&
      !(((task_opcode_q[control_exec_slot_q] ==
          NPU_OPCODE_EVENT_REARM) ||
         (task_opcode_q[control_exec_slot_q] ==
          NPU_OPCODE_EVENT_REARM_RANGE)) && control_rearm_busy);
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n || abort_i) begin
      control_exec_valid_q <= 1'b0;
      control_exec_slot_q  <= '0;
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
      end
      if (control_select_found) begin
        control_exec_valid_q <= 1'b1;
      end
    end
  end

  always_comb begin
    query_match = '0;
    ctl_query_match = '0;
    ack_match = '0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      query_match[slot] =
        (task_state_q[slot] != NPU_TASK_FREE) &&
        (task_command_id_q[slot] == task_query_command_id_i);
      ctl_query_match[slot] =
        (task_state_q[slot] != NPU_TASK_FREE) &&
        (task_command_id_q[slot] == axi_ctl_arg0_i[11:0]);
      ack_match[slot] =
        terminal_state(task_state_q[slot]) && !task_notify_q[slot] &&
        !ctl_fence_target_q[slot] &&
        (task_command_id_q[slot] == task_ack_command_id_i);
    end

    query_found = |query_match;
    ctl_query_found = |ctl_query_match;
    ack_found = |ack_match;
    query_select = '0;
    ctl_query_select = '0;
    ack_select = '0;
    /*
     * Live command IDs are unique. Encode the one-hot match with balanced
     * OR cones instead of a source-order priority chain through all slots.
     * This keeps QUERY and ACK combinational latency unchanged while
     * shortening the command-ID-to-response path.
     */
    for (int unsigned bit_index = 0;
         bit_index < TASK_IDX_W; bit_index++) begin
      for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
        if (((slot >> bit_index) & 1) != 0) begin
          query_select[bit_index] |= query_match[slot];
          ctl_query_select[bit_index] |= ctl_query_match[slot];
          ack_select[bit_index] |= ack_match[slot];
        end
      end
    end
  end

  assign cfe_cmd_ready_o = event_table_init_done
                         && enable_i && !quiesce_i && !abort_i && free_found
                         && !cmd_admit_valid_q
                         && !decode_pending_valid_q
                         && !control_exec_valid_q
                         && !control_rearm_busy;
  assign cmd_capture     = cfe_cmd_valid_i && cfe_cmd_ready_o;
  assign cmd_accept      = cmd_admit_valid_q && !abort_i;

  /*
   * A command capture and a software control request can arrive together.
   * The captured command reaches the task table on the following cycle.
   * Delay a matching QUERY or a FENCE that selects that command's engine
   * until the task-table entry is visible.
   */
  always_comb begin
    ctl_conflicts_with_cmd_capture = 1'b0;
    if (cmd_capture) begin
      if (axi_ctl_op_i == NPU_CTL_FENCE) begin
        ctl_conflicts_with_cmd_capture =
          engine_mask_selected(cmd_engine, axi_ctl_arg0_i[3:0]);
      end else if (axi_ctl_op_i == NPU_CTL_QUERY) begin
        ctl_conflicts_with_cmd_capture =
          axi_ctl_arg0_i[11:0] == cmd_command_id;
      end
    end
  end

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
        cmd_admit_wait0_q <= cmd_wait0;
        cmd_admit_wait1_q <= cmd_wait1;
        cmd_admit_signal_q <= cmd_signal;
        cmd_admit_static_valid_q <= cmd_static_valid;
        cmd_admit_is_inline_rearm_q <= cmd_is_inline_rearm;
        cmd_admit_external_desc_q <= cmd_uses_external_desc;
        cmd_admit_predecessor_mask_q <= cmd_predecessor_mask;
        cmd_admit_cmd_q <= cfe_cmd_i;
        cmd_admit_desc_flat_q <= cfe_desc_flat_i;
      end
    end
  end

  // Capture only the destination engine's compact descriptor from the
  // shared decoder. The following phase publishes its valid bit, retaining
  // the original three-stage dispatch latency without a redundant 2048-bit
  // descriptor register.
  always_ff @(posedge clk_i) begin
    if (decode_pending_valid_q && !abort_i && decode_pending_task_valid
        && decode_build_phase_q && !decode_desc_capture_phase_q) begin
      case (decode_pending_engine_q)
        NPU_ENGINE_DMA: if (!dma_dispatch_valid_q) begin
          dma_dispatch_desc_q <= {
            128'd0,
            dispatch_decode_desc_flat[1407:1216],
            32'd0,
            dispatch_decode_desc_flat[1183:1152],
            160'd0,
            dispatch_decode_desc_flat[991:512],
            dispatch_decode_desc_flat[511:448],
            128'd0,
            dispatch_decode_desc_flat[319:256],
            64'd0,
            dispatch_decode_desc_flat[191:128],
            dispatch_decode_desc_flat[127:64],
            dispatch_decode_desc_flat[39:0]
          };
        end
        NPU_ENGINE_MATRIX: if (!matrix_dispatch_valid_q)
          matrix_dispatch_desc_q <= dispatch_decode_desc_flat;
        NPU_ENGINE_VECTOR: if (!vector_dispatch_valid_q) begin
          vector_dispatch_desc_q <= {
            dispatch_decode_desc_flat[1215:512],
            dispatch_decode_desc_flat[511:448],
            dispatch_decode_desc_flat[383:64],
            dispatch_decode_desc_flat[39:0]
          };
        end
        NPU_ENGINE_COMPLEX: if (!complex_dispatch_valid_q)
          complex_dispatch_desc_q <= dispatch_decode_desc_flat;
        default: begin end
      endcase
    end
  end

  assign cmd_id_lookup_ready_o = 1'b1;
  assign cmd_id_busy_o          = lookup_busy_q;

  /*
   * Matrix work may have two accepted instructions in flight.  Completion
   * routing is therefore based on the command ID returned by the engine,
   * rather than on dispatch order.  An unknown or duplicated completion ID
   * is consumed to avoid blocking the engine, but it does not release either
   * active entry or alter an unrelated task.
   */
  always_comb begin
    for (int unsigned entry = 0;
         entry < MATRIX_ACTIVE_ENTRIES; entry++) begin
      matrix_done_match[entry] =
        matrix_active_valid_q[entry] &&
        (task_command_id_q[matrix_active_slot_q[entry]] ==
         matrix_done_command_id_i);
    end

    matrix_done_unique_match =
      (matrix_done_match == 2'b01) ||
      (matrix_done_match == 2'b10);
    matrix_done_match_index = matrix_done_match[1];

    matrix_active_has_free = !matrix_active_valid_q[0] ||
                             !matrix_active_valid_q[1];
    matrix_active_alloc_index = matrix_active_valid_q[0];
    if (!matrix_active_has_free) begin
      matrix_active_alloc_index = matrix_done_match_index;
    end
  end

  assign matrix_active_q = |matrix_active_valid_q;
  assign matrix_done_fire = matrix_done_valid_i &&
                            matrix_done_ready_o;
  assign matrix_active_accept_capacity =
    matrix_active_has_free ||
    (matrix_done_fire && matrix_done_unique_match);
  assign matrix_task_fire = matrix_task_valid_o &&
                            matrix_task_ready_i;
  assign dma_task_fire = dma_task_valid_o &&
                         dma_task_ready_i;
  assign dma_done_fire = dma_done_valid_i &&
                         dma_done_ready_o;
  assign vector_task_fire = vector_task_valid_o &&
                            vector_task_ready_i;
  assign vector_done_fire = vector_done_valid_i &&
                            vector_done_ready_o;
  assign complex_task_fire = complex_task_valid_o &&
                             complex_task_ready_i;
  assign complex_done_fire = complex_done_valid_i &&
                             complex_done_ready_o;
  assign matrix_done_protocol_error_o =
    matrix_done_fire && !matrix_done_unique_match;

  assign dma_result_status =
    ((dma_done_command_id_i == task_command_id_q[dma_active_slot_q]) &&
     task_status_valid(dma_done_status_i))
      ? dma_done_status_i[3:0] : NPU_STATUS_BAD_DESC[3:0];
  assign matrix_result_status = task_status_valid(matrix_done_status_i)
      ? matrix_done_status_i[3:0] : NPU_STATUS_BAD_DESC[3:0];
  assign vector_result_status =
    ((vector_done_command_id_i ==
      task_command_id_q[vector_active_slot_q]) &&
     task_status_valid(vector_done_status_i))
      ? vector_done_status_i[3:0] : NPU_STATUS_BAD_DESC[3:0];
  assign complex_result_status =
    ((complex_done_command_id_i ==
      task_command_id_q[complex_active_slot_q]) &&
     task_status_valid(complex_done_status_i))
      ? complex_done_status_i[3:0] : NPU_STATUS_BAD_DESC[3:0];

  assign dma_result_write_valid =
    dma_done_fire && !terminal_state(task_state_q[dma_active_slot_q]);
  assign matrix_result_write_valid =
    matrix_done_fire && matrix_done_unique_match &&
    !terminal_state(
      task_state_q[matrix_active_slot_q[matrix_done_match_index]]
    );
  assign vector_result_write_valid =
    vector_done_fire &&
    !terminal_state(task_state_q[vector_active_slot_q]);
  assign complex_result_write_valid =
    complex_done_fire &&
    !terminal_state(task_state_q[complex_active_slot_q]);

  npu_scheduler_result_store #(
    .TASK_SLOTS(TASK_SLOTS),
    .DATA_W(TASK_RESULT_W)
  ) u_result_store (
    .clk_i(clk_i),
    .dma_write_valid_i(dma_result_write_valid),
    .dma_write_addr_i(dma_active_slot_q),
    .dma_write_data_i({
      dma_result_status, dma_done_fault_addr_i, dma_done_progress_i
    }),
    .matrix_write_valid_i(matrix_result_write_valid),
    .matrix_write_addr_i(
      matrix_active_slot_q[matrix_done_match_index]
    ),
    .matrix_write_data_i({matrix_result_status,
                          matrix_done_fault_addr_i,
                          matrix_done_progress_i}),
    .vector_write_valid_i(vector_result_write_valid),
    .vector_write_addr_i(vector_active_slot_q),
    .vector_write_data_i({vector_result_status,
                          vector_done_fault_addr_i,
                          vector_done_progress_i}),
    .complex_write_valid_i(complex_result_write_valid),
    .complex_write_addr_i(complex_active_slot_q),
    .complex_write_data_i({complex_result_status,
                           complex_done_fault_addr_i,
                           complex_done_progress_i}),
    .read0_addr_i(completion_hold_slot_q),
    .read0_engine_i(task_engine_q[completion_hold_slot_q]),
    .read0_data_o(completion_result_raw),
    .read1_addr_i(query_select),
    .read1_engine_i(task_engine_q[query_select]),
    .read1_data_o(task_query_result_raw),
    .read2_addr_i(result_read2_addr),
    .read2_engine_i(result_read2_engine),
    .read2_data_o(ctl_query_result_raw),
    .fence_status_addr_i(ctl_fence_scan_slot_q),
    .fence_status_engine_i(task_engine_q[ctl_fence_scan_slot_q]),
    .fence_status_o(fence_engine_status)
  );

  assign result_read2_addr = ctl_query_select;
  assign result_read2_engine = task_engine_q[result_read2_addr];

  assign completion_uses_engine_result =
    terminal_state(task_state_q[completion_hold_slot_q]) &&
    (task_error_stage_q[completion_hold_slot_q] == 3'd4) &&
    engine_has_result(task_engine_q[completion_hold_slot_q]);
  assign task_query_uses_engine_result =
    terminal_state(task_state_q[query_select]) &&
    (task_error_stage_q[query_select] == 3'd4) &&
    engine_has_result(task_engine_q[query_select]);
  assign ctl_query_uses_engine_result =
    terminal_state(task_state_q[ctl_query_select]) &&
    (task_error_stage_q[ctl_query_select] == 3'd4) &&
    engine_has_result(task_engine_q[ctl_query_select]);

  assign completion_result =
    completion_uses_engine_result
      ? completion_result_raw[TASK_RESULT_FAULT_MSB:0] : '0;
  assign task_query_result =
    task_query_uses_engine_result
      ? task_query_result_raw[TASK_RESULT_FAULT_MSB:0] : '0;
  assign ctl_query_result =
    ctl_query_uses_engine_result
      ? ctl_query_result_raw[TASK_RESULT_FAULT_MSB:0] : '0;

  assign completion_status_value = completion_uses_engine_result
    ? {4'd0,
       completion_result_raw[TASK_RESULT_W-1:TASK_RESULT_STATUS_LSB]}
    : task_metadata_status(
        task_error_stage_q[completion_hold_slot_q]
      );
  assign task_query_status_value = task_query_uses_engine_result
    ? {4'd0,
       task_query_result_raw[TASK_RESULT_W-1:TASK_RESULT_STATUS_LSB]}
    : task_metadata_status(
        task_error_stage_q[query_select]
      );
  assign ctl_query_status_value = ctl_query_uses_engine_result
    ? {4'd0,
       ctl_query_result_raw[TASK_RESULT_W-1:TASK_RESULT_STATUS_LSB]}
    : task_metadata_status(
        task_error_stage_q[ctl_query_select]
      );

  assign dma_task_valid_o       = dma_dispatch_valid_q && !abort_i;
  assign dma_task_opcode_o      = dma_dispatch_opcode_q;
  assign dma_task_command_id_o  = dma_dispatch_command_id_q;
  assign dma_task_desc_flat_o   = {
    416'd0,
    dma_dispatch_desc_q[1511:1416],
    96'd0,
    dma_dispatch_desc_q[1415:488],
    dma_dispatch_desc_q[487:424],
    dma_dispatch_desc_q[423:40],
    24'd0,
    dma_dispatch_desc_q[39:0]
  };
  assign dma_done_ready_o       = dma_active_q;

  assign matrix_task_valid_o      = matrix_dispatch_valid_q && !abort_i
                                  && matrix_active_accept_capacity;
  assign matrix_task_opcode_o     = matrix_dispatch_opcode_q;
  assign matrix_task_command_id_o = matrix_dispatch_command_id_q;
  assign matrix_task_desc_flat_o  = matrix_dispatch_desc_q;
  assign matrix_done_ready_o      = matrix_active_q;

  assign vector_task_valid_o      = vector_dispatch_valid_q && !abort_i;
  assign vector_task_opcode_o     = vector_dispatch_opcode_q;
  assign vector_task_command_id_o = vector_dispatch_command_id_q;
  assign vector_task_desc_flat_o  = {
    416'd0,
    96'd0,
    96'd0,
    224'd0,
    vector_dispatch_desc_q[1127:424],
    vector_dispatch_desc_q[423:360],
    64'd0,
    vector_dispatch_desc_q[359:40],
    24'd0,
    vector_dispatch_desc_q[39:0]
  };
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
  assign completion_status_o      = completion_status_value;
  assign completion_fault_addr_o  =
    completion_result[TASK_RESULT_FAULT_MSB:64];
  assign completion_progress_o    =
    completion_result[63:0];
  assign completion_irq_success_o =
    task_header_flags_q[completion_hold_slot_q][0] &&
    (completion_status_value == NPU_STATUS_SUCCESS);
  assign completion_irq_error_o =
    task_header_flags_q[completion_hold_slot_q][1] &&
    (completion_status_value != NPU_STATUS_SUCCESS);

  assign axi_ctl_ready_o    = event_table_init_done
                            && !ctl_active_q && !ctl_rsp_valid_q
                            && !cmd_admit_valid_q
                            && !ctl_conflicts_with_cmd_capture;
  assign axi_ctl_rsp_valid_o = ctl_rsp_valid_q;
  assign axi_ctl_rsp_data_o  = ctl_rsp_data_q;

  assign task_query_found_o      = task_query_valid_i && query_found;
  assign task_query_state_o      = software_task_state(task_state_q[query_select]);
  assign task_query_status_o     = task_query_status_value;
  assign task_query_fault_addr_o =
    task_query_result[TASK_RESULT_FAULT_MSB:64];
  assign task_query_progress_o   = task_query_result[63:0];
  assign task_query_user_tag_o   = {
    22'd0, task_query_command_id_i[9:0]
  };
  assign task_query_signal_event_o = task_signal_q[query_select];
  assign task_query_error_info_o =
    (task_query_status_value == NPU_STATUS_SUCCESS)
      ? 32'd0
      : make_error_info(
          task_error_stage_q[query_select],
          task_query_status_value,
          task_opcode_q[query_select]
        );
  assign task_query_done_flags_o =
    (task_error_stage_q[query_select] == 3'd5) &&
    (task_query_status_value == NPU_STATUS_ABORTED)
      ? 16'h0004 : 16'd0;
  assign task_ack_ready_o        = ack_found;

  assign task_ack_release_fire =
    task_ack_valid_i && task_ack_ready_o;
  assign ctl_ack_release_fire =
    ctl_rsp_valid_q && axi_ctl_rsp_ready_i && ctl_ack_release_q;

  always_comb begin
    released_slots_d = '0;
    if (task_ack_release_fire) begin
      released_slots_d[ack_select] = 1'b1;
    end
    if (ctl_ack_release_fire) begin
      released_slots_d[ctl_ack_slot_q] = 1'b1;
    end

    task_release_count = {1'b0, task_ack_release_fire};
    if (ctl_ack_release_fire &&
        !(task_ack_release_fire &&
          (ctl_ack_slot_q == ack_select))) begin
      task_release_count = task_release_count + 1'b1;
    end
  end

  /*
   * Rank zero is the oldest resident task.  Releasing a slot subtracts one
   * from every younger rank; a newly admitted task receives the remaining
   * resident count.  Ranks therefore stay unique and compact for arbitrary
   * run time, including when one WAIT_EVENT task survives repeated reuse of
   * every other slot.
   */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      task_table_count_q <= '0;
      for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
        task_age_rank_q[slot] <= '0;
      end
    end else begin
      task_table_count_q <=
        task_table_count_q +
        TASK_COUNT_W'(cmd_accept) -
        TASK_COUNT_W'(task_release_count);

      if (task_ack_release_fire || ctl_ack_release_fire) begin
        for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
          if (released_slots_d[slot]) begin
            task_age_rank_q[slot] <= '0;
          end else begin
            task_age_rank_q[slot] <=
              task_age_rank_q[slot] -
              TASK_IDX_W'(
                {1'b0,
                 (task_ack_release_fire &&
                  (task_age_rank_q[ack_select] <
                   task_age_rank_q[slot]))} +
                {1'b0,
                 (ctl_ack_release_fire &&
                  !(task_ack_release_fire &&
                    (ctl_ack_slot_q == ack_select)) &&
                  (task_age_rank_q[ctl_ack_slot_q] <
                   task_age_rank_q[slot]))}
              );
          end
        end
      end

      if (cmd_accept) begin
        task_age_rank_q[cmd_admit_slot_q] <= TASK_IDX_W'(
          task_table_count_q -
          TASK_COUNT_W'(task_release_count)
        );
      end
    end
  end

  always_comb begin
    task_occupancy_o = 16'(task_table_count_q);
    if (cmd_admit_valid_q)
      task_occupancy_o = task_occupancy_o + 1'b1;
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
      && !control_rearm_busy
      && !completion_hold_valid_q
      && !event_publish_pending_valid_q
      && !ctl_active_q
      && !ctl_rsp_valid_q;
  /*
   * This status is intentionally formed only from scheduler registers.
   * A staged dispatch keeps its engine awake before acceptance, and an
   * active entry keeps it awake through the completion handshake.
   * Bit order is {Complex, Vector, Matrix, DMA}.
   */
  assign engine_quiescent_o = {
      !(complex_active_q || complex_dispatch_valid_q),
      !(vector_active_q || vector_dispatch_valid_q),
      !(matrix_active_q || matrix_dispatch_valid_q),
      !(dma_active_q || dma_dispatch_valid_q)
  };

  /*
   * The compiler groups weight references into 16 MiB windows.  Window
   * changes are ordered control tasks, so every older user of the previous
   * window has completed before this register changes and every younger task
   * remains blocked until the change commits.
   */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n || abort_i) begin
      weight_window_q <= 4'd0;
    end else if (control_exec_task_valid &&
                 (task_opcode_q[control_exec_slot_q] ==
                  NPU_OPCODE_SET_WEIGHT_WINDOW)) begin
      weight_window_q <= task_control_window_q[control_exec_slot_q][3:0];
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n || abort_i) begin
      kv_window_q <= 8'd0;
    end else if (control_exec_task_valid &&
                 (task_opcode_q[control_exec_slot_q] ==
                  NPU_OPCODE_SET_KV_WINDOW)) begin
      kv_window_q <= task_control_window_q[control_exec_slot_q];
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
      ctl_active_q               <= 1'b0;
      ctl_op_q                   <= 2'd0;
      ctl_arg0_q                 <= 12'd0;
      ctl_arg1_q                 <= 32'd0;
      ctl_wait_count_q           <= 32'd0;
      ctl_wait_resolved_q        <= 1'b0;
      ctl_rsp_valid_q            <= 1'b0;
      ctl_rsp_data_q             <= 64'd0;
      ctl_ack_release_q          <= 1'b0;
      ctl_ack_slot_q             <= '0;
      released_slots_q           <= '0;
      ctl_fence_target_q         <= '0;
      ctl_fence_snapshot_terminal_q <= '0;
      ctl_fence_snapshot_engine_result_q <= '0;
      ctl_fence_scan_slot_q      <= '0;
      ctl_fence_status_q         <= NPU_STATUS_SUCCESS;
      ctl_fence_failure_rank_q   <= TASK_COUNT_W'(TASK_SLOTS);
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
        ctl_fence_target_rank_q[slot] <= '0;
        ctl_fence_snapshot_status_q[slot] <= NPU_STATUS_SUCCESS;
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
        ctl_rsp_valid_q <= 1'b0;
        if (ctl_ack_release_q) begin
          task_state_q[ctl_ack_slot_q]      <= NPU_TASK_FREE;
          task_notify_q[ctl_ack_slot_q]     <= 1'b0;
          task_error_stage_q[ctl_ack_slot_q] <= 3'd0;
          task_event_published_q[ctl_ack_slot_q] <= 1'b0;
          task_completion_reserved_q[ctl_ack_slot_q] <= 1'b0;
          task_predecessor_mask_q[ctl_ack_slot_q] <= '0;
          ctl_ack_release_q                 <= 1'b0;
        end
      end

      if (axi_ctl_valid_i && axi_ctl_ready_o) begin
        ctl_op_q                <= axi_ctl_op_i;
        ctl_arg0_q              <= axi_ctl_arg0_i[11:0];
        ctl_arg1_q              <= axi_ctl_arg1_i[31:0];
        ctl_wait_count_q        <= 32'd0;
        ctl_wait_resolved_q     <= 1'b0;
        ctl_ack_release_q       <= 1'b0;
        ctl_fence_target_q      <= '0;
        ctl_fence_snapshot_terminal_q <= '0;
        ctl_fence_snapshot_engine_result_q <= '0;
        ctl_fence_scan_slot_q   <= '0;
        ctl_fence_status_q      <= NPU_STATUS_SUCCESS;
        ctl_fence_failure_rank_q <= TASK_COUNT_W'(TASK_SLOTS);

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
                       axi_ctl_arg0_i[11:0],
                       ctl_query_status_value,
                       software_task_state(task_state_q[ctl_query_select])}
                    : {40'd0, axi_ctl_arg0_i[11:0],
                       NPU_STATUS_NOT_FOUND, 4'd0};
                end
                3'd1: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {20'd0, task_signal_q[ctl_query_select],
                       22'd0,
                       axi_ctl_arg0_i[9:0]}
                    : 64'd0;
                end
                3'd2: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {16'd0,
                       ctl_query_result[TASK_RESULT_FAULT_MSB:64]}
                    : 64'd0;
                end
                3'd3: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? ctl_query_result[63:0] : 64'd0;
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
                    ? {32'd0,
                       ((ctl_query_status_value ==
                         NPU_STATUS_SUCCESS)
                        ? 32'd0
                        : make_error_info(
                            task_error_stage_q[ctl_query_select],
                            ctl_query_status_value,
                            task_opcode_q[ctl_query_select]
                          ))}
                    : 64'd0;
                end
                3'd6: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {48'd0,
                       (((task_error_stage_q[ctl_query_select] == 3'd5) &&
                         (ctl_query_status_value ==
                          NPU_STATUS_ABORTED))
                        ? 16'h0004 : 16'd0)}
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
            end else begin
              ctl_active_q <= 1'b1;
              ctl_wait_resolved_q <= 1'b0;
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
                ctl_fence_target_rank_q[slot] <=
                  task_age_rank_q[slot];
                ctl_fence_snapshot_terminal_q[slot] <=
                  ctl_fence_accept_target[slot]
                  && terminal_state(task_state_q[slot]);
                ctl_fence_snapshot_engine_result_q[slot] <=
                  ctl_fence_accept_target[slot] &&
                  terminal_state(task_state_q[slot]) &&
                  (task_error_stage_q[slot] == 3'd4) &&
                  engine_has_result(task_engine_q[slot]);
                ctl_fence_snapshot_status_q[slot] <=
                  task_metadata_status(
                    task_error_stage_q[slot]
                  );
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
          ctl_fence_snapshot_engine_result_q <= '0;
          ctl_fence_scan_slot_q <= '0;
          ctl_wait_count_q      <= 32'd0;
          ctl_wait_resolved_q   <= 1'b0;
        end else if (ctl_op_q == NPU_CTL_WAIT) begin
          if (ctl_event_eval_valid_q) begin
            if ((ctl_event_eval_kind_q == EVENT_READ3_CTL_POLL) &&
                (ctl_event_eval_data_q[6:3] !=
                 ctl_event_eval_ref_q[11:8])) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_NOT_FOUND};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if (ctl_event_eval_data_q[2:0] ==
                         NPU_EVENT_FREE) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_NOT_FOUND};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if ((ctl_event_eval_data_q[2:0] ==
                          NPU_EVENT_SUCCESS) ||
                         (ctl_event_eval_data_q[2:0] ==
                          NPU_EVENT_ERROR)) begin
              ctl_rsp_data_q <= {
                44'd0,
                ctl_event_eval_data_q[18:7],
                5'd0,
                ctl_event_eval_data_q[2:0]
              };
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if ((ctl_event_eval_kind_q ==
                          EVENT_READ3_CTL_INITIAL) &&
                         (ctl_arg1_q == 32'd0)) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_TIMEOUT};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if ((ctl_event_eval_kind_q ==
                          EVENT_READ3_CTL_POLL) &&
                         (ctl_wait_count_q >= ctl_arg1_q)) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_TIMEOUT};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if (ctl_event_eval_kind_q ==
                         EVENT_READ3_CTL_INITIAL) begin
              ctl_arg0_q <= {
                ctl_event_eval_data_q[6:3],
                ctl_event_eval_ref_q[7:0]
              };
              ctl_wait_resolved_q <= 1'b1;
            end else begin
              ctl_wait_count_q <= ctl_wait_count_q + 1'b1;
            end
          end
        end else if (ctl_op_q == NPU_CTL_FENCE) begin
          if (ctl_fence_target_q == '0) begin
            ctl_rsp_data_q  <= {56'd0, ctl_fence_status_q};
            ctl_rsp_valid_q <= 1'b1;
            ctl_active_q    <= 1'b0;
            ctl_fence_snapshot_terminal_q <= '0;
            ctl_fence_snapshot_engine_result_q <= '0;
            ctl_fence_scan_slot_q <= '0;
          end else begin
            ctl_fence_target_q <= ctl_fence_scan_next_target;
            ctl_fence_status_q <= ctl_fence_scan_next_status;
            ctl_fence_failure_rank_q <=
              ctl_fence_scan_next_failure_rank;
            if (ctl_fence_scan_next_target == '0) begin
              ctl_rsp_data_q <= {
                56'd0, ctl_fence_scan_next_status
              };
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q <= 1'b0;
              ctl_fence_snapshot_terminal_q <= '0;
              ctl_fence_snapshot_engine_result_q <= '0;
              ctl_fence_scan_slot_q <= '0;
            end else if (ctl_fence_pending
                         && (ctl_wait_count_q >= ctl_arg1_q)) begin
              ctl_rsp_data_q <= {56'd0, NPU_STATUS_TIMEOUT};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q <= 1'b0;
              ctl_fence_target_q <= '0;
              ctl_fence_snapshot_terminal_q <= '0;
              ctl_fence_snapshot_engine_result_q <= '0;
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
              decode_pending_engine_q     <= decode_scan_winner_engine;
              decode_pending_slot_q       <= decode_scan_winner_slot;
              decode_pending_opcode_q     <=
                task_opcode_q[decode_scan_winner_slot];
              decode_pending_command_id_q <=
                task_command_id_q[decode_scan_winner_slot];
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
            decode_pending_engine_q     <= decode_scan_winner_engine;
            decode_pending_slot_q       <= decode_scan_winner_slot;
            decode_pending_opcode_q     <=
              task_opcode_q[decode_scan_winner_slot];
            decode_pending_command_id_q <=
              task_command_id_q[decode_scan_winner_slot];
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
        ctl_active_q             <= 1'b0;
        ctl_wait_resolved_q      <= 1'b0;
        ctl_rsp_valid_q          <= 1'b0;
        ctl_ack_release_q        <= 1'b0;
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

endmodule
