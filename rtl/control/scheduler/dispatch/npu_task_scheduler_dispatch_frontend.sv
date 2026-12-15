// 候选扫描、事件执行流水与紧凑描述符派发。握手及事务优先级保持原设计。
module npu_task_scheduler_dispatch_frontend #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned EVENT_COUNT = 255,
  localparam int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  localparam int unsigned TASK_COUNT_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS + 1),
  localparam int unsigned EVENT_ADDR_W =
    (EVENT_COUNT <= 1) ? 1 : $clog2(EVENT_COUNT)
) (
  input logic clk_i, input logic reset_n,
  input npu_task_scheduler_partition_pkg::scheduler_dispatch_frontend_req_t req_i,
  output npu_task_scheduler_partition_pkg::scheduler_dispatch_frontend_rsp_t rsp_o,
  input logic [TASK_SLOTS-1:0] ctl_fence_target_q ,
  input logic [TASK_IDX_W-1:0] decode_pending_slot_q ,
  input logic [TASK_IDX_W-1:0] decode_scan_best_slot_q ,
  input logic [TASK_SLOTS-1:0] decode_scan_mask_q ,
  input logic [TASK_IDX_W-1:0] decode_scan_slot_q ,
  input logic [TASK_IDX_W-1:0] event_publish_pending_slot_q ,
  input logic [TASK_IDX_W-1:0] free_slot ,
  input logic  order_blocked [TASK_SLOTS],
  input logic [TASK_IDX_W-1:0] task_age_rank_q [TASK_SLOTS],
  input logic [11:0] task_command_id_q [TASK_SLOTS],
  input logic  task_completion_reserved_q [TASK_SLOTS],
  input logic [3:0] task_engine_q [TASK_SLOTS],
  input logic  task_event_published_q [TASK_SLOTS],
  input logic [4:0] task_header_flags_q [TASK_SLOTS],
  input logic [TASK_SLOTS-1:0] task_live_mask ,
  input logic  task_notify_q [TASK_SLOTS],
  input logic [7:0] task_opcode_q [TASK_SLOTS],
  input logic [11:0] task_signal_q [TASK_SLOTS],
  input logic [3:0] task_state_q [TASK_SLOTS],
  output logic [TASK_IDX_W-1:0] ack_select ,
  output logic [TASK_SLOTS-1:0] cmd_admit_predecessor_mask_q ,
  output logic [TASK_IDX_W-1:0] cmd_admit_slot_q ,
  output logic [TASK_IDX_W-1:0] completion_select ,
  output logic [COMPLEX_DISPATCH_DESC_W-1:0] complex_dispatch_desc_q ,
  output logic [TASK_IDX_W-1:0] control_exec_slot_q ,
  output logic [TASK_IDX_W-1:0] ctl_query_select ,
  output logic [TASK_SLOTS-1:0] decode_eligible_mask ,
  output logic [TASK_IDX_W-1:0] decode_scan_winner_slot ,
  output logic [DMA_DISPATCH_DESC_W-1:0] dma_dispatch_desc_q ,
  output logic [TASK_IDX_W-1:0] event_publish_select ,
  output logic [MATRIX_DISPATCH_DESC_W-1:0] matrix_dispatch_desc_q ,
  output logic [TASK_IDX_W-1:0] query_select ,
  output logic [TASK_IDX_W-1:0] task_cmd_read_addr ,
  output wire npu_task_scheduler_partition_pkg::scheduler_cmd_admit_reg_t cmd_admit_reg_o,
  output logic [VECTOR_DISPATCH_DESC_W-1:0] vector_dispatch_desc_q
);
  import npu_rtl_pkg::*;
  import npu_task_scheduler_pkg::*;
  import npu_task_scheduler_partition_pkg::*;
  localparam int unsigned DMA_DISPATCH_DESC_W = 1512;
  localparam int unsigned MATRIX_DISPATCH_DESC_W = 2048;
  localparam int unsigned VECTOR_DISPATCH_DESC_W = 1128;
  localparam int unsigned COMPLEX_DISPATCH_DESC_W = 2048;
  logic  abort_i ;
  logic  ack_found ;
  logic [TASK_SLOTS-1:0] ack_match ;
  logic [11:0] axi_ctl_arg0_lo_i ;
  logic [1:0] axi_ctl_op_i ;
  logic [127:0] cfe_cmd_i ;
  logic  cfe_cmd_ready_o ;
  logic  cfe_cmd_valid_i ;
  logic [2047:0] cfe_desc_flat_i ;
  logic  cmd_accept ;
  logic [127:0] cmd_admit_cmd_q ;
  logic [11:0] cmd_admit_command_id_q ;
  logic [2047:0] cmd_admit_desc_flat_q ;
  logic [3:0] cmd_admit_engine_q ;
  logic  cmd_admit_external_desc_q ;
  logic [4:0] cmd_admit_header_flags_q ;
  logic  cmd_admit_is_inline_rearm_q ;
  logic [7:0] cmd_admit_opcode_q ;
  logic [11:0] cmd_admit_signal_q ;
  logic  cmd_admit_static_valid_q ;
  logic  cmd_admit_valid_q ;
  logic [11:0] cmd_admit_wait0_q ;
  logic [11:0] cmd_admit_wait1_q ;
  logic  cmd_capture ;
  logic [11:0] cmd_command_id ;
  logic [3:0] cmd_engine ;
  logic [4:0] cmd_header_flags ;
  logic  cmd_id_busy_o ;
  logic  cmd_id_lookup_ready_o ;
  logic  cmd_is_inline_rearm ;
  logic [7:0] cmd_opcode ;
  logic [TASK_SLOTS-1:0] cmd_predecessor_mask ;
  logic [11:0] cmd_signal ;
  logic  cmd_static_valid ;
  logic  cmd_uses_external_desc ;
  logic [11:0] cmd_wait0 ;
  logic [11:0] cmd_wait1 ;
  logic [TASK_SLOTS-1:0] completion_eligible_mask ;
  logic  completion_found ;
  logic [TASK_IDX_W-1:0] completion_scan_best_slot_q ;
  logic  completion_scan_best_valid_q ;
  logic  completion_scan_dirty_q ;
  logic [TASK_SLOTS-1:0] completion_scan_mask_q ;
  logic  completion_scan_round_dirty ;
  logic [TASK_IDX_W-1:0] completion_scan_winner_slot ;
  logic  completion_scan_winner_valid ;
  logic  complex_dispatch_valid_q ;
  logic [TASK_SLOTS-1:0] control_eligible_mask ;
  logic  control_exec_task_valid ;
  logic  control_exec_valid_q ;
  logic  control_rearm_busy ;
  logic [TASK_IDX_W-1:0] control_scan_best_slot_q ;
  logic  control_scan_best_valid_q ;
  logic  control_scan_dirty_q ;
  logic [TASK_SLOTS-1:0] control_scan_mask_q ;
  logic  control_scan_round_dirty ;
  logic [TASK_IDX_W-1:0] control_scan_winner_slot ;
  logic  control_scan_winner_valid ;
  logic  control_select_found ;
  logic  ctl_conflicts_with_cmd_capture ;
  logic  ctl_query_found ;
  logic [TASK_SLOTS-1:0] ctl_query_match ;
  logic  decode_build_phase_q ;
  logic  decode_desc_capture_phase_q ;
  logic [11:0] decode_pending_command_id_q ;
  logic [3:0] decode_pending_engine_q ;
  logic  decode_pending_task_valid ;
  logic  decode_pending_valid_q ;
  logic  decode_scan_active_q ;
  logic  decode_scan_best_eligible ;
  logic  decode_scan_best_valid_q ;
  logic  decode_scan_current_eligible ;
  logic [3:0] decode_scan_winner_engine ;
  logic  decode_scan_winner_live_valid ;
  logic [2047:0] dispatch_decode_desc_flat ;
  logic  dma_dispatch_valid_q ;
  logic  enable_i ;
  logic [TASK_SLOTS-1:0] event_publish_eligible_mask ;
  logic  event_publish_found ;
  logic  event_publish_pending_valid_q ;
  logic [TASK_IDX_W-1:0] event_publish_scan_best_slot_q ;
  logic  event_publish_scan_best_valid_q ;
  logic  event_publish_scan_dirty_q ;
  logic [TASK_SLOTS-1:0] event_publish_scan_mask_q ;
  logic  event_publish_scan_round_dirty ;
  logic [TASK_IDX_W-1:0] event_publish_scan_winner_slot ;
  logic  event_publish_scan_winner_valid ;
  logic  event_table_init_done ;
  logic  free_found ;
  logic  lookup_busy_q ;
  logic  matrix_active_accept_capacity ;
  logic  matrix_dispatch_valid_q ;
  logic  query_found ;
  logic [TASK_SLOTS-1:0] query_match ;
  logic  quiesce_i ;
  logic [TASK_IDX_W-1:0] select_scan_slot_q ;
  logic [11:0] task_ack_command_id_i ;
  logic  task_cmd_read_valid ;
  logic [11:0] task_query_command_id_i ;
  logic  vector_dispatch_valid_q ;
  assign abort_i=req_i.abort_i;
  assign axi_ctl_arg0_lo_i=req_i.axi_ctl_arg0_lo_i;
  assign axi_ctl_op_i=req_i.axi_ctl_op_i;
  assign cfe_cmd_i=req_i.cfe_cmd_i;
  assign cfe_cmd_valid_i=req_i.cfe_cmd_valid_i;
  assign cfe_desc_flat_i=req_i.cfe_desc_flat_i;
  assign cmd_command_id=req_i.cmd_command_id;
  assign cmd_engine=req_i.cmd_engine;
  assign cmd_header_flags=req_i.cmd_header_flags;
  assign cmd_is_inline_rearm=req_i.cmd_is_inline_rearm;
  assign cmd_opcode=req_i.cmd_opcode;
  assign cmd_signal=req_i.cmd_signal;
  assign cmd_static_valid=req_i.cmd_static_valid;
  assign cmd_uses_external_desc=req_i.cmd_uses_external_desc;
  assign cmd_wait0=req_i.cmd_wait0;
  assign cmd_wait1=req_i.cmd_wait1;
  assign complex_dispatch_valid_q=req_i.complex_dispatch_valid_q;
  assign control_rearm_busy=req_i.control_rearm_busy;
  assign decode_build_phase_q=req_i.decode_build_phase_q;
  assign decode_desc_capture_phase_q=req_i.decode_desc_capture_phase_q;
  assign decode_pending_command_id_q=req_i.decode_pending_command_id_q;
  assign decode_pending_engine_q=req_i.decode_pending_engine_q;
  assign decode_pending_valid_q=req_i.decode_pending_valid_q;
  assign decode_scan_active_q=req_i.decode_scan_active_q;
  assign decode_scan_best_valid_q=req_i.decode_scan_best_valid_q;
  assign dispatch_decode_desc_flat=req_i.dispatch_decode_desc_flat;
  assign dma_dispatch_valid_q=req_i.dma_dispatch_valid_q;
  assign enable_i=req_i.enable_i;
  assign event_publish_pending_valid_q=req_i.event_publish_pending_valid_q;
  assign event_table_init_done=req_i.event_table_init_done;
  assign free_found=req_i.free_found;
  assign lookup_busy_q=req_i.lookup_busy_q;
  assign matrix_active_accept_capacity=req_i.matrix_active_accept_capacity;
  assign matrix_dispatch_valid_q=req_i.matrix_dispatch_valid_q;
  assign quiesce_i=req_i.quiesce_i;
  assign task_ack_command_id_i=req_i.task_ack_command_id_i;
  assign task_query_command_id_i=req_i.task_query_command_id_i;
  assign vector_dispatch_valid_q=req_i.vector_dispatch_valid_q;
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

  always_comb begin
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      decode_eligible_mask[slot] =
        (task_state_q[slot] == NPU_TASK_READY) &&
        !order_blocked[slot] &&
        dispatch_engine_available(task_engine_q[slot]);
    end
  end

  // 派发扫描子模块封装候选比较、轮末复核和命令 RAM 读请求生成。
  npu_task_scheduler_dispatch_scan #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_dispatch_scan (
    .abort_i,
    .pending_valid_i(decode_pending_valid_q),
    .scan_active_i(decode_scan_active_q),
    .scan_slot_i(decode_scan_slot_q),
    .scan_mask_i(decode_scan_mask_q),
    .best_valid_i(decode_scan_best_valid_q),
    .best_slot_i(decode_scan_best_slot_q),
    .eligible_mask_i(decode_eligible_mask),
    .order_blocked_i(order_blocked),
    .task_state_i(task_state_q),
    .task_engine_i(task_engine_q),
    .task_command_id_i(task_command_id_q),
    .task_age_rank_i(task_age_rank_q),
    .pending_engine_i(decode_pending_engine_q),
    .pending_slot_i(decode_pending_slot_q),
    .pending_command_id_i(decode_pending_command_id_q),
    .current_eligible_o(decode_scan_current_eligible),
    .best_eligible_o(decode_scan_best_eligible),
    .winner_live_valid_o(decode_scan_winner_live_valid),
    .winner_slot_o(decode_scan_winner_slot),
    .winner_engine_o(decode_scan_winner_engine),
    .pending_task_valid_o(decode_pending_task_valid),
    .task_cmd_read_valid_o(task_cmd_read_valid),
    .task_cmd_read_addr_o(task_cmd_read_addr)
  );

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

  // 共享扫描器只负责选择最老候选；任务表与扫描寄存器仍由 scheduler 独占。
  npu_task_scheduler_oldest_scan #(.TASK_SLOTS(TASK_SLOTS))
  u_oldest_scan (
    .abort_i(abort_i),
    .scan_slot_i(select_scan_slot_q),
    .completion_eligible_i(completion_eligible_mask),
    .event_eligible_i(event_publish_eligible_mask),
    .control_eligible_i(control_eligible_mask),
    .completion_snapshot_i(completion_scan_mask_q),
    .event_snapshot_i(event_publish_scan_mask_q),
    .control_snapshot_i(control_scan_mask_q),
    .completion_dirty_i(completion_scan_dirty_q),
    .event_dirty_i(event_publish_scan_dirty_q),
    .control_dirty_i(control_scan_dirty_q),
    .completion_best_valid_i(completion_scan_best_valid_q),
    .event_best_valid_i(event_publish_scan_best_valid_q),
    .control_best_valid_i(control_scan_best_valid_q),
    .completion_best_slot_i(completion_scan_best_slot_q),
    .event_best_slot_i(event_publish_scan_best_slot_q),
    .control_best_slot_i(control_scan_best_slot_q),
    .task_age_i(task_age_rank_q),
    .completion_winner_valid_o(completion_scan_winner_valid),
    .event_winner_valid_o(event_publish_scan_winner_valid),
    .control_winner_valid_o(control_scan_winner_valid),
    .completion_winner_slot_o(completion_scan_winner_slot),
    .event_winner_slot_o(event_publish_scan_winner_slot),
    .control_winner_slot_o(control_scan_winner_slot),
    .completion_round_dirty_o(completion_scan_round_dirty),
    .event_round_dirty_o(event_publish_scan_round_dirty),
    .control_round_dirty_o(control_scan_round_dirty),
    .completion_found_o(completion_found),
    .event_found_o(event_publish_found),
    .control_found_o(control_select_found)
  );
  assign completion_select = completion_scan_winner_slot;
  assign event_publish_select = event_publish_scan_winner_slot;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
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
    end else if (abort_i) begin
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
    if (!reset_n) begin
      control_exec_valid_q <= 1'b0;
      control_exec_slot_q  <= '0;
    end else if (abort_i) begin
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
        (task_command_id_q[slot] == axi_ctl_arg0_lo_i);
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
          engine_mask_selected(cmd_engine, axi_ctl_arg0_lo_i[3:0]);
      end else if (axi_ctl_op_i == NPU_CTL_QUERY) begin
        ctl_conflicts_with_cmd_capture =
          axi_ctl_arg0_lo_i == cmd_command_id;
      end
    end
  end

  /*
   * Command admission is a one-entry registered stage.  Validation and Event
   * references are sampled with the CFE handshake, while the task-table write
   * uses only registered values on the following cycle.
   */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      cmd_admit_valid_q <= 1'b0;
      cmd_admit_slot_q  <= '0;
    end else if (abort_i) begin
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

  // 完成回配与结果 RAM 写使能集中在无状态路由子模块。
  assign rsp_o.ack_found=ack_found;
  assign rsp_o.cfe_cmd_ready_o=cfe_cmd_ready_o;
  assign rsp_o.cmd_accept=cmd_accept;
  assign rsp_o.cmd_admit_cmd_q=cmd_admit_cmd_q;
  assign rsp_o.cmd_admit_command_id_q=cmd_admit_command_id_q;
  assign rsp_o.cmd_admit_desc_flat_q=cmd_admit_desc_flat_q;
  assign rsp_o.cmd_admit_engine_q=cmd_admit_engine_q;
  assign rsp_o.cmd_admit_external_desc_q=cmd_admit_external_desc_q;
  assign rsp_o.cmd_admit_header_flags_q=cmd_admit_header_flags_q;
  assign rsp_o.cmd_admit_is_inline_rearm_q=cmd_admit_is_inline_rearm_q;
  assign rsp_o.cmd_admit_opcode_q=cmd_admit_opcode_q;
  assign rsp_o.cmd_admit_signal_q=cmd_admit_signal_q;
  assign rsp_o.cmd_admit_static_valid_q=cmd_admit_static_valid_q;
  assign rsp_o.cmd_admit_valid_q=cmd_admit_valid_q;
  assign rsp_o.cmd_admit_wait0_q=cmd_admit_wait0_q;
  assign rsp_o.cmd_admit_wait1_q=cmd_admit_wait1_q;
  assign rsp_o.cmd_capture=cmd_capture;
  assign rsp_o.cmd_id_busy_o=cmd_id_busy_o;
  assign rsp_o.cmd_id_lookup_ready_o=cmd_id_lookup_ready_o;
  assign rsp_o.completion_found=completion_found;
  assign rsp_o.control_exec_task_valid=control_exec_task_valid;
  assign rsp_o.control_exec_valid_q=control_exec_valid_q;
  assign rsp_o.ctl_conflicts_with_cmd_capture=ctl_conflicts_with_cmd_capture;
  assign rsp_o.ctl_query_found=ctl_query_found;
  assign rsp_o.decode_pending_task_valid=decode_pending_task_valid;
  assign rsp_o.decode_scan_best_eligible=decode_scan_best_eligible;
  assign rsp_o.decode_scan_current_eligible=decode_scan_current_eligible;
  assign rsp_o.decode_scan_winner_engine=decode_scan_winner_engine;
  assign rsp_o.decode_scan_winner_live_valid=decode_scan_winner_live_valid;
  assign rsp_o.event_publish_found=event_publish_found;
  assign rsp_o.query_found=query_found;
  assign rsp_o.task_cmd_read_valid=task_cmd_read_valid;
  assign cmd_admit_reg_o.cmd_admit_command_id_q      = cmd_admit_command_id_q;
  assign cmd_admit_reg_o.cmd_admit_is_inline_rearm_q = cmd_admit_is_inline_rearm_q;
  assign cmd_admit_reg_o.cmd_admit_signal_q          = cmd_admit_signal_q;
  assign cmd_admit_reg_o.cmd_admit_static_valid_q    = cmd_admit_static_valid_q;
  assign cmd_admit_reg_o.cmd_admit_valid_q           = cmd_admit_valid_q;
  assign cmd_admit_reg_o.cmd_admit_wait0_q           = cmd_admit_wait0_q;
  assign cmd_admit_reg_o.cmd_admit_wait1_q           = cmd_admit_wait1_q;
endmodule
