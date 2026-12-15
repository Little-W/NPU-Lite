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
  input  logic [20:0]   param_l1_base_i,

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
  import npu_task_scheduler_pkg::*;
  import npu_task_scheduler_partition_pkg::*;

  localparam int unsigned MATRIX_ACTIVE_ENTRIES = 2;

  // 槽生命周期：FREE→READY→RUNNING/WAIT_EVENT→SUCCESS/ERROR；软件 ACK 后才允许复用。
  logic [3:0]    task_state_q        [TASK_SLOTS];

  logic [11:0]   task_command_id_q   [TASK_SLOTS];
  logic [3:0]    task_engine_q       [TASK_SLOTS];
  logic [7:0]    task_opcode_q       [TASK_SLOTS];
  logic [7:0]    task_control_window_q [TASK_SLOTS];
  logic [4:0]    task_header_flags_q [TASK_SLOTS];
  logic [11:0]   task_wait0_q        [TASK_SLOTS];
  logic [11:0]   task_wait1_q        [TASK_SLOTS];
  logic [11:0]   task_signal_q       [TASK_SLOTS];

  logic [TASK_IDX_W-1:0] task_age_rank_q [TASK_SLOTS];
  logic [TASK_COUNT_W-1:0] task_table_count_q;
  // 每个槽锁存提交时仍未结束的先行任务；依赖位清零前该任务不能派发。
  logic [TASK_SLOTS-1:0] task_predecessor_mask_q [TASK_SLOTS];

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
  logic [TASK_IDX_W-1:0] result_read2_addr;
  logic [3:0] result_read2_engine;
  npu_task_scheduler_pkg::npu_task_engine_completion_t engine_completion;

  logic                    event_write_valid;
  logic                    ea_cmd_static_valid;
  logic                    ea_cmd_uses_external_desc;
  logic                    ea_control_rearm_busy;
  logic                    ea_free_found;
  logic [EVENT_ADDR_W-1:0] event_write_addr;
  logic [18:0]             event_write_data;

  logic                    event_table_init_done;

  logic [EVENT_ADDR_W-1:0] event_read0_addr;
  logic                    event_read0_rsp_valid;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [18:0]             event_read0_data;
  /* verilator lint_on UNUSEDSIGNAL */

  logic [EVENT_ADDR_W-1:0] event_read1_addr;
  logic                    event_read1_rsp_valid;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [18:0]             event_read1_data;
  /* verilator lint_on UNUSEDSIGNAL */

  logic [EVENT_ADDR_W-1:0] event_read2_addr;
  logic                    event_read2_rsp_valid;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [18:0]             event_read2_data;
  /* verilator lint_on UNUSEDSIGNAL */

  logic [EVENT_ADDR_W-1:0] event_read3_addr;
  logic                    event_read3_rsp_valid;
  logic [18:0]             event_read3_data;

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

  logic [MATRIX_ACTIVE_ENTRIES-1:0] matrix_active_valid_q;
  logic        matrix_active_q;

  logic [TASK_IDX_W-1:0] dma_active_slot_q;
  logic [TASK_IDX_W-1:0] matrix_active_slot_q [MATRIX_ACTIVE_ENTRIES];
  logic [TASK_IDX_W-1:0] vector_active_slot_q;
  logic [TASK_IDX_W-1:0] complex_active_slot_q;
  logic matrix_done_unique_match;
  logic matrix_done_match_index;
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

  // Descriptor RAM replies are held until the next decode selection.
  // The compact engine descriptor is captured before decode_pending clears;
  // another full-width dispatch payload register is unnecessary.
  // 同步 descriptor RAM 返回总线先声明，再供派发别名连接，避免工具推断隐式网络。
  logic [2047:0] decode_pending_desc_flat_q;
  wire [2047:0] dispatch_external_desc_q = decode_pending_desc_flat_q;

  /* verilator lint_off UNUSEDSIGNAL */
  logic [2047:0] inline_decode_desc_flat;
  logic [2047:0] dispatch_decode_desc_flat;
  /* verilator lint_on UNUSEDSIGNAL */
  logic shared_decode_valid;
  logic [3:0] shared_decode_engine;
  logic [7:0] shared_decode_opcode;
  // AXI 控制事务在接收时锁存操作数，直到响应握手完成，避免软件改写期间变更请求。

  logic [TASK_IDX_W-1:0] ctl_ack_slot_q;
  // Fence 只等待接收时快照中的任务集合；之后提交的新任务不加入当前 fence。
  logic [TASK_SLOTS-1:0] ctl_fence_target_q;
  logic [TASK_IDX_W-1:0] ctl_fence_target_rank_q [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] ctl_fence_snapshot_terminal_q;
  logic [TASK_SLOTS-1:0] ctl_fence_snapshot_engine_result_q;
  logic [7:0] ctl_fence_snapshot_status_q [TASK_SLOTS];
  logic [TASK_IDX_W-1:0] ctl_fence_scan_slot_q;

  logic [TASK_COUNT_W-1:0] ctl_fence_failure_rank_q;

  logic [TASK_IDX_W-1:0] free_slot;

  // 完成通知、事件发布和控制命令共用分时槽扫描器，各自保存扫描快照与最优候选。

  logic [TASK_IDX_W-1:0] completion_select;

  logic [TASK_IDX_W-1:0] completion_hold_slot_q;

  logic [TASK_IDX_W-1:0] event_publish_select;

  logic [TASK_IDX_W-1:0] event_publish_pending_slot_q;

  logic [TASK_IDX_W-1:0] query_select;

  logic [TASK_IDX_W-1:0] ctl_query_select;

  logic [TASK_IDX_W-1:0] ack_select;

  logic [TASK_IDX_W-1:0] control_exec_slot_q;

  logic order_blocked      [TASK_SLOTS];
  logic [TASK_SLOTS-1:0] task_live_mask;

  logic [TASK_IDX_W-1:0] wait_scan_slot_q;

  logic [TASK_SLOTS-1:0] ctl_fence_accept_target;
  logic [TASK_SLOTS-1:0] ctl_fence_scan_next_target;

  logic [TASK_COUNT_W-1:0] ctl_fence_scan_next_failure_rank;

  logic [11:0] cmd_command_id;
  logic [3:0] cmd_engine;
  logic [7:0] cmd_opcode;
  logic [4:0] cmd_header_flags;
  logic [11:0] cmd_wait0;
  logic [11:0] cmd_wait1;
  logic [11:0] cmd_signal;
  logic cmd_is_inline_rearm;

  logic [TASK_IDX_W-1:0] cmd_admit_slot_q;

  logic [TASK_SLOTS-1:0] cmd_admit_predecessor_mask_q;

  logic inline_desc_valid;
  logic [3:0] inline_engine;
  logic [7:0] inline_opcode;

  logic [TASK_IDX_W-1:0] decode_pending_slot_q;

  logic [127:0] decode_pending_cmd_q;

  logic [TASK_IDX_W-1:0] decode_scan_slot_q;
  logic [TASK_SLOTS-1:0] decode_scan_mask_q;

  logic [TASK_IDX_W-1:0] decode_scan_best_slot_q;
  logic [TASK_SLOTS-1:0] decode_eligible_mask;

  logic [TASK_IDX_W-1:0] decode_scan_winner_slot;

  logic [TASK_IDX_W-1:0] task_cmd_read_addr;

  logic control_rearm_eval_valid_q;
  logic [TASK_IDX_W-1:0] control_rearm_eval_slot_q;
  logic [11:0] control_rearm_eval_command_id_q;
  logic [11:0] control_rearm_eval_ref_q;
  logic [6:0] control_rearm_eval_entry_q;

  logic [TASK_IDX_W-1:0] control_rearm_range_eval_slot_q;

  // Event RAM 的第三读口由指令 rearm、范围 rearm 和 AXI WAIT 共用；kind 随请求延迟到响应。

  logic [TASK_IDX_W-1:0] event_read3_rearm_slot_q;

`ifndef SYNTHESIS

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
    lifecycle_rsp.decode_build_phase_q ? lifecycle_rsp.dispatch_decode_cmd_q : cfe_cmd_i;
  assign dispatch_decode_desc_flat = lifecycle_rsp.dispatch_decode_external_q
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
    .read0_valid_i(event_admission_rsp.event_read0_valid),
    .read0_addr_i(event_read0_addr),
    .read0_valid_o(event_read0_rsp_valid),
    .read0_data_o(event_read0_data),
    .read1_valid_i(event_admission_rsp.event_read1_valid),
    .read1_addr_i(event_read1_addr),
    .read1_valid_o(event_read1_rsp_valid),
    .read1_data_o(event_read1_data),
    .read2_valid_i(event_admission_rsp.event_read2_valid),
    .read2_addr_i(event_read2_addr),
    .read2_valid_o(event_read2_rsp_valid),
    .read2_data_o(event_read2_data),
    .read3_valid_i(event_admission_rsp.event_read3_valid),
    .read3_addr_i(event_read3_addr),
    .read3_valid_o(event_read3_rsp_valid),
    .read3_data_o(event_read3_data),
    .read4_valid_i(event_admission_rsp.event_read4_valid),
    .read4_addr_i(event_read4_addr),
    .read4_valid_o(event_read4_rsp_valid),
    .read4_data_o(event_read4_data)
  );

  npu_task_cmd_sync_mem #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_task_cmd_mem (
    .clk_i(clk_i),
    .write_valid_i(dispatch_frontend_rsp.cmd_accept),
    .write_addr_i(cmd_admit_slot_q),
    .write_data_i(dispatch_frontend_rsp.cmd_admit_cmd_q),
    .read_valid_i(dispatch_frontend_rsp.task_cmd_read_valid),
    .read_addr_i(task_cmd_read_addr),
    .read_data_o(decode_pending_cmd_q)
  );

  npu_task_desc_sync_mem #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_task_desc_mem (
    .clk_i(clk_i),
    .write_valid_i(dispatch_frontend_rsp.cmd_accept && dispatch_frontend_rsp.cmd_admit_external_desc_q),
    .write_addr_i(cmd_admit_slot_q),
    .write_data_i(dispatch_frontend_rsp.cmd_admit_desc_flat_q),
    .read_valid_i(dispatch_frontend_rsp.task_cmd_read_valid),
    .read_addr_i(task_cmd_read_addr),
    .read_data_o(decode_pending_desc_flat_q)
  );

  scheduler_event_admission_req_t event_admission_req;
  scheduler_event_admission_rsp_t event_admission_rsp;
  assign event_admission_req.abort_i = abort_i;
  assign event_admission_req.axi_ctl_arg0_i = axi_ctl_arg0_i;
  assign event_admission_req.axi_ctl_arg1_hi_i = axi_ctl_arg1_i[63:32];
  assign event_admission_req.axi_ctl_cancel_i = axi_ctl_cancel_i;
  assign event_admission_req.axi_ctl_op_i = axi_ctl_op_i;
  assign event_admission_req.axi_ctl_valid_i = axi_ctl_valid_i;
  assign event_admission_req.cfe_cmd_high_flags_i = cfe_cmd_i[127:122];
  assign event_admission_req.cfe_desc_word0_i = cfe_desc_flat_i[31:0];
  assign event_admission_req.cfe_desc_present_i = cfe_desc_present_i;
  assign event_admission_req.cfe_desc_valid_i = cfe_desc_valid_i;
  assign event_admission_req.cmd_admit_command_id_q = cmd_admit_reg.cmd_admit_command_id_q;
  assign event_admission_req.cmd_admit_is_inline_rearm_q = cmd_admit_reg.cmd_admit_is_inline_rearm_q;
  assign event_admission_req.cmd_admit_signal_q = cmd_admit_reg.cmd_admit_signal_q;
  assign event_admission_req.cmd_admit_static_valid_q = cmd_admit_reg.cmd_admit_static_valid_q;
  assign event_admission_req.cmd_admit_valid_q = cmd_admit_reg.cmd_admit_valid_q;
  assign event_admission_req.cmd_admit_wait0_q = cmd_admit_reg.cmd_admit_wait0_q;
  assign event_admission_req.cmd_admit_wait1_q = cmd_admit_reg.cmd_admit_wait1_q;
  assign event_admission_req.cmd_engine = cmd_engine;
  assign event_admission_req.cmd_id_lookup_id_i = cmd_id_lookup_id_i;
  assign event_admission_req.cmd_signal = cmd_signal;
  assign event_admission_req.cmd_wait0 = cmd_wait0;
  assign event_admission_req.cmd_wait1 = cmd_wait1;
  assign event_admission_req.control_rearm_eval_command_id_q = control_rearm_eval_command_id_q;
  assign event_admission_req.control_rearm_eval_entry_q = control_rearm_eval_entry_q;
  assign event_admission_req.control_rearm_eval_ref_q = control_rearm_eval_ref_q;
  assign event_admission_req.control_rearm_eval_valid_q = control_rearm_eval_valid_q;
  assign event_admission_req.ctl_active_q = control_transaction_rsp.ctl_active_q;
  assign event_admission_req.ctl_arg0_q = control_transaction_rsp.ctl_arg0_q;
  assign event_admission_req.ctl_fence_status_q = control_transaction_rsp.ctl_fence_status_q;
  assign event_admission_req.ctl_op_q = control_transaction_rsp.ctl_op_q;
  assign event_admission_req.ctl_wait_resolved_q = control_transaction_rsp.ctl_wait_resolved_q;
  assign event_admission_req.event_publish_pending_valid_q = lifecycle_rsp.event_publish_pending_valid_q;
  assign event_admission_req.event_query_ref_i = event_query_ref_i;
  assign event_admission_req.event_query_valid_i = event_query_valid_i;
  assign event_admission_req.event_read0_data = event_read0_data[6:0];
  assign event_admission_req.event_read0_rsp_valid = event_read0_rsp_valid;
  assign event_admission_req.event_read1_data = event_read1_data[6:0];
  assign event_admission_req.event_read1_rsp_valid = event_read1_rsp_valid;
  assign event_admission_req.event_read2_data = event_read2_data[6:0];
  assign event_admission_req.event_read2_rsp_valid = event_read2_rsp_valid;
  assign event_admission_req.event_read4_data = event_read4_data;
  assign event_admission_req.event_read4_rsp_valid = event_read4_rsp_valid;
  assign event_admission_req.fence_engine_status = fence_engine_status;
  assign event_admission_req.inline_desc_valid = inline_desc_valid;
  assign event_admission_req.wait_eval_join_any_q = lifecycle_rsp.wait_eval_join_any_q;
  assign event_admission_req.wait_eval_wait0_ref_q = lifecycle_rsp.wait_eval_wait0_ref_q;
  assign event_admission_req.wait_eval_wait1_ref_q = lifecycle_rsp.wait_eval_wait1_ref_q;
  assign event_query_found_o = event_admission_rsp.event_query_found_o;
  assign event_query_producer_command_id_o = event_admission_rsp.event_query_producer_command_id_o;
  assign event_query_state_o = event_admission_rsp.event_query_state_o;
  npu_task_scheduler_event_admission #(.TASK_SLOTS(TASK_SLOTS), .EVENT_COUNT(EVENT_COUNT)) u_event_admission (
    .clk_i, .reset_n, .req_i(event_admission_req), .rsp_o(event_admission_rsp), .control_exec_slot_q(control_exec_slot_q), .control_rearm_eval_slot_q(control_rearm_eval_slot_q), .ctl_fence_failure_rank_q(ctl_fence_failure_rank_q), .ctl_fence_scan_slot_q(ctl_fence_scan_slot_q), .ctl_fence_snapshot_engine_result_q(ctl_fence_snapshot_engine_result_q), .ctl_fence_snapshot_status_q(ctl_fence_snapshot_status_q), .ctl_fence_snapshot_terminal_q(ctl_fence_snapshot_terminal_q), .ctl_fence_target_q(ctl_fence_target_q), .ctl_fence_target_rank_q(ctl_fence_target_rank_q), .event_publish_pending_slot_q(event_publish_pending_slot_q), .task_command_id_q(task_command_id_q), .task_engine_q(task_engine_q), .task_error_stage_q(task_error_stage_q), .task_opcode_q(task_opcode_q), .task_predecessor_mask_q(task_predecessor_mask_q), .task_signal_q(task_signal_q), .task_state_q(task_state_q), .task_wait0_q(task_wait0_q), .task_wait1_q(task_wait1_q), .wait_scan_slot_q(wait_scan_slot_q), .control_rearm_range_eval_slot_q(control_rearm_range_eval_slot_q), .ctl_fence_accept_target(ctl_fence_accept_target), .ctl_fence_scan_next_failure_rank(ctl_fence_scan_next_failure_rank), .ctl_fence_scan_next_target(ctl_fence_scan_next_target), .event_read0_addr(event_read0_addr), .event_read1_addr(event_read1_addr), .event_read2_addr(event_read2_addr), .event_read3_addr(event_read3_addr), .event_read3_rearm_slot_q(event_read3_rearm_slot_q), .event_read4_addr(event_read4_addr), .event_write_addr(event_write_addr), .free_slot(free_slot), .order_blocked(order_blocked), .axi_ctl_ready_i(axi_ctl_ready_o), .cmd_accept_i(dispatch_frontend_rsp.cmd_accept), .cmd_capture_i(dispatch_frontend_rsp.cmd_capture), .control_exec_task_valid_i(dispatch_frontend_rsp.control_exec_task_valid), .event_read3_data_i(event_read3_data), .event_read3_rsp_valid_i(event_read3_rsp_valid), .event_write_valid_o(event_write_valid), .event_write_data_o(event_write_data), .cmd_static_valid_o(ea_cmd_static_valid), .cmd_uses_external_desc_o(ea_cmd_uses_external_desc), .control_rearm_busy_o(ea_control_rearm_busy), .free_found_o(ea_free_found), .task_live_mask(task_live_mask)
  );
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      control_rearm_eval_valid_q <= 1'b0;
      control_rearm_eval_slot_q <= '0;
      control_rearm_eval_command_id_q <= 12'd0;
      control_rearm_eval_ref_q <= NPU_EVENT_NONE;
      control_rearm_eval_entry_q <= EVENT_RESET_ENTRY[6:0];
    end else if (abort_i) begin
      control_rearm_eval_valid_q <= 1'b0;
      control_rearm_eval_slot_q <= '0;
      control_rearm_eval_command_id_q <= 12'd0;
      control_rearm_eval_ref_q <= NPU_EVENT_NONE;
      control_rearm_eval_entry_q <= EVENT_RESET_ENTRY[6:0];
    end else begin
      if (control_rearm_eval_valid_q &&
          (!event_admission_rsp.control_rearm_eval_success ||
           event_admission_rsp.event_write_rearm_grant))
        control_rearm_eval_valid_q <= 1'b0;

      if (event_read3_rsp_valid &&
          (event_admission_rsp.event_read3_kind_q == EVENT_READ3_REARM)) begin
        control_rearm_eval_valid_q <= 1'b1;
        control_rearm_eval_slot_q <= event_read3_rearm_slot_q;
        control_rearm_eval_command_id_q <=
          event_admission_rsp.event_read3_rearm_command_id_q;
        control_rearm_eval_ref_q <= event_admission_rsp.event_read3_ref_q;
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

  scheduler_dispatch_frontend_req_t dispatch_frontend_req;
  scheduler_dispatch_frontend_rsp_t dispatch_frontend_rsp;
  scheduler_cmd_admit_reg_t         cmd_admit_reg;
  assign dispatch_frontend_req.abort_i = abort_i;
  assign dispatch_frontend_req.axi_ctl_arg0_lo_i = axi_ctl_arg0_i[11:0];
  assign dispatch_frontend_req.axi_ctl_op_i = axi_ctl_op_i;
  assign dispatch_frontend_req.cfe_cmd_i = cfe_cmd_i;
  assign dispatch_frontend_req.cfe_cmd_valid_i = cfe_cmd_valid_i;
  assign dispatch_frontend_req.cfe_desc_flat_i = cfe_desc_flat_i;
  assign dispatch_frontend_req.cmd_command_id = cmd_command_id;
  assign dispatch_frontend_req.cmd_engine = cmd_engine;
  assign dispatch_frontend_req.cmd_header_flags = cmd_header_flags;
  assign dispatch_frontend_req.cmd_is_inline_rearm = cmd_is_inline_rearm;
  assign dispatch_frontend_req.cmd_opcode = cmd_opcode;
  assign dispatch_frontend_req.cmd_signal = cmd_signal;
  assign dispatch_frontend_req.cmd_static_valid = ea_cmd_static_valid;
  assign dispatch_frontend_req.cmd_uses_external_desc = ea_cmd_uses_external_desc;
  assign dispatch_frontend_req.cmd_wait0 = cmd_wait0;
  assign dispatch_frontend_req.cmd_wait1 = cmd_wait1;
  assign dispatch_frontend_req.complex_dispatch_valid_q = lifecycle_rsp.complex_dispatch_valid_q;
  assign dispatch_frontend_req.control_rearm_busy = ea_control_rearm_busy;
  assign dispatch_frontend_req.decode_build_phase_q = lifecycle_rsp.decode_build_phase_q;
  assign dispatch_frontend_req.decode_desc_capture_phase_q = lifecycle_rsp.decode_desc_capture_phase_q;
  assign dispatch_frontend_req.decode_pending_command_id_q = lifecycle_rsp.decode_pending_command_id_q;
  assign dispatch_frontend_req.decode_pending_engine_q = lifecycle_rsp.decode_pending_engine_q;
  assign dispatch_frontend_req.decode_pending_valid_q = lifecycle_rsp.decode_pending_valid_q;
  assign dispatch_frontend_req.decode_scan_active_q = lifecycle_rsp.decode_scan_active_q;
  assign dispatch_frontend_req.decode_scan_best_valid_q = lifecycle_rsp.decode_scan_best_valid_q;
  assign dispatch_frontend_req.dispatch_decode_desc_flat = dispatch_decode_desc_flat;
  assign dispatch_frontend_req.dma_dispatch_valid_q = lifecycle_rsp.dma_dispatch_valid_q;
  assign dispatch_frontend_req.enable_i = enable_i;
  assign dispatch_frontend_req.event_publish_pending_valid_q = lifecycle_rsp.event_publish_pending_valid_q;
  assign dispatch_frontend_req.event_table_init_done = event_table_init_done;
  assign dispatch_frontend_req.free_found = ea_free_found;
  assign dispatch_frontend_req.lookup_busy_q = lifecycle_rsp.lookup_busy_q;
  assign dispatch_frontend_req.matrix_active_accept_capacity = matrix_active_accept_capacity;
  assign dispatch_frontend_req.matrix_dispatch_valid_q = lifecycle_rsp.matrix_dispatch_valid_q;
  assign dispatch_frontend_req.quiesce_i = quiesce_i;
  assign dispatch_frontend_req.task_ack_command_id_i = task_ack_command_id_i;
  assign dispatch_frontend_req.task_query_command_id_i = task_query_command_id_i;
  assign dispatch_frontend_req.vector_dispatch_valid_q = lifecycle_rsp.vector_dispatch_valid_q;
  assign cfe_cmd_ready_o = dispatch_frontend_rsp.cfe_cmd_ready_o;
  assign cmd_id_busy_o = dispatch_frontend_rsp.cmd_id_busy_o;
  assign cmd_id_lookup_ready_o = dispatch_frontend_rsp.cmd_id_lookup_ready_o;
  npu_task_scheduler_dispatch_frontend #(.TASK_SLOTS(TASK_SLOTS), .EVENT_COUNT(EVENT_COUNT)) u_dispatch_frontend (
    .clk_i, .reset_n, .req_i(dispatch_frontend_req), .rsp_o(dispatch_frontend_rsp), .ctl_fence_target_q(ctl_fence_target_q), .decode_pending_slot_q(decode_pending_slot_q), .decode_scan_best_slot_q(decode_scan_best_slot_q), .decode_scan_mask_q(decode_scan_mask_q), .decode_scan_slot_q(decode_scan_slot_q), .event_publish_pending_slot_q(event_publish_pending_slot_q), .free_slot(free_slot), .order_blocked(order_blocked), .task_age_rank_q(task_age_rank_q), .task_command_id_q(task_command_id_q), .task_completion_reserved_q(task_completion_reserved_q), .task_engine_q(task_engine_q), .task_event_published_q(task_event_published_q), .task_header_flags_q(task_header_flags_q), .task_live_mask(task_live_mask), .task_notify_q(task_notify_q), .task_opcode_q(task_opcode_q), .task_signal_q(task_signal_q), .task_state_q(task_state_q), .ack_select(ack_select), .cmd_admit_predecessor_mask_q(cmd_admit_predecessor_mask_q), .cmd_admit_slot_q(cmd_admit_slot_q), .completion_select(completion_select), .complex_dispatch_desc_q(complex_dispatch_desc_q), .control_exec_slot_q(control_exec_slot_q), .ctl_query_select(ctl_query_select), .decode_eligible_mask(decode_eligible_mask), .decode_scan_winner_slot(decode_scan_winner_slot), .dma_dispatch_desc_q(dma_dispatch_desc_q), .event_publish_select(event_publish_select), .matrix_dispatch_desc_q(matrix_dispatch_desc_q), .query_select(query_select), .task_cmd_read_addr(task_cmd_read_addr), .cmd_admit_reg_o(cmd_admit_reg), .vector_dispatch_desc_q(vector_dispatch_desc_q)
  );
  npu_task_engine_completion #(
    .TASK_SLOTS(TASK_SLOTS), .TASK_IDX_W(TASK_IDX_W)
  ) u_engine_completion (
    .task_state_i(task_state_q),
    .task_command_id_i(task_command_id_q),
    .dma_active_i(lifecycle_rsp.dma_active_q),
    .vector_active_i(lifecycle_rsp.vector_active_q),
    .complex_active_i(lifecycle_rsp.complex_active_q),
    .dma_active_slot_i(dma_active_slot_q),
    .vector_active_slot_i(vector_active_slot_q),
    .complex_active_slot_i(complex_active_slot_q),
    .matrix_active_valid_i(matrix_active_valid_q),
    .matrix_active_slot_i(matrix_active_slot_q),
    .dma_done_command_id_i(dma_done_command_id_i),
    .matrix_done_command_id_i(matrix_done_command_id_i),
    .vector_done_command_id_i(vector_done_command_id_i),
    .complex_done_command_id_i(complex_done_command_id_i),
    .dma_done_status_i(dma_done_status_i),
    .matrix_done_status_i(matrix_done_status_i),
    .vector_done_status_i(vector_done_status_i),
    .complex_done_status_i(complex_done_status_i),
    .dma_done_valid_i(dma_done_valid_i),
    .matrix_done_valid_i(matrix_done_valid_i),
    .vector_done_valid_i(vector_done_valid_i),
    .complex_done_valid_i(complex_done_valid_i),
    .completion_o(engine_completion)
  );
  assign matrix_done_unique_match = engine_completion.matrix_unique_match;
  assign matrix_done_match_index = engine_completion.matrix_match_index;
  assign matrix_active_q = engine_completion.matrix_active;
  assign matrix_active_alloc_index = engine_completion.matrix_active_alloc_index;
  assign matrix_active_accept_capacity = engine_completion.matrix_accept_capacity;
  assign matrix_done_fire = engine_completion.matrix_done_fire;
  assign dma_done_fire = engine_completion.dma_done_fire;
  assign vector_done_fire = engine_completion.vector_done_fire;
  assign complex_done_fire = engine_completion.complex_done_fire;
  assign matrix_done_protocol_error_o = engine_completion.matrix_protocol_error;
  assign dma_result_status = engine_completion.dma_status;
  assign matrix_result_status = engine_completion.matrix_status;
  assign vector_result_status = engine_completion.vector_status;
  assign complex_result_status = engine_completion.complex_status;
  assign dma_result_write_valid = engine_completion.dma_write_valid;
  assign matrix_result_write_valid = engine_completion.matrix_write_valid;
  assign vector_result_write_valid = engine_completion.vector_write_valid;
  assign complex_result_write_valid = engine_completion.complex_write_valid;

  assign matrix_task_fire = matrix_task_valid_o &&
                            matrix_task_ready_i;
  assign dma_task_fire = dma_task_valid_o &&
                         dma_task_ready_i;
  assign vector_task_fire = vector_task_valid_o &&
                            vector_task_ready_i;
  assign complex_task_fire = complex_task_valid_o &&
                             complex_task_ready_i;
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

  // 终态结果读取选择与状态编码集中在只读组合子模块中。
  npu_task_result_readback #(
    .TASK_SLOTS(TASK_SLOTS),
    .TASK_IDX_W(TASK_IDX_W),
    .RESULT_W(TASK_RESULT_W),
    .RESULT_STATUS_LSB(TASK_RESULT_STATUS_LSB),
    .RESULT_FAULT_MSB(TASK_RESULT_FAULT_MSB)
  ) u_result_readback (
    .task_state_i(task_state_q),
    .task_engine_i(task_engine_q),
    .task_error_stage_i(task_error_stage_q),
    .completion_slot_i(completion_hold_slot_q),
    .task_query_slot_i(query_select),
    .ctl_query_slot_i(ctl_query_select),
    .completion_raw_i(completion_result_raw),
    .task_query_raw_i(task_query_result_raw),
    .ctl_query_raw_i(ctl_query_result_raw),
    .result_read2_addr_o(result_read2_addr),
    .result_read2_engine_o(result_read2_engine),
    .completion_result_o(completion_result),
    .task_query_result_o(task_query_result),
    .ctl_query_result_o(ctl_query_result),
    .completion_status_o(completion_status_value),
    .task_query_status_o(task_query_status_value),
    .ctl_query_status_o(ctl_query_status_value)
  );

  assign dma_task_valid_o       = lifecycle_rsp.dma_dispatch_valid_q && !abort_i;
  assign dma_task_opcode_o      = lifecycle_rsp.dma_dispatch_opcode_q;
  assign dma_task_command_id_o  = lifecycle_rsp.dma_dispatch_command_id_q;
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
  assign dma_done_ready_o       = lifecycle_rsp.dma_active_q;

  assign matrix_task_valid_o      = lifecycle_rsp.matrix_dispatch_valid_q && !abort_i
                                  && matrix_active_accept_capacity;
  assign matrix_task_opcode_o     = lifecycle_rsp.matrix_dispatch_opcode_q;
  assign matrix_task_command_id_o = lifecycle_rsp.matrix_dispatch_command_id_q;
  assign matrix_task_desc_flat_o  = matrix_dispatch_desc_q;
  assign matrix_done_ready_o      = matrix_active_q;

  assign vector_task_valid_o      = lifecycle_rsp.vector_dispatch_valid_q && !abort_i;
  assign vector_task_opcode_o     = lifecycle_rsp.vector_dispatch_opcode_q;
  assign vector_task_command_id_o = lifecycle_rsp.vector_dispatch_command_id_q;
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
  assign vector_done_ready_o      = lifecycle_rsp.vector_active_q;

  assign complex_task_valid_o      = lifecycle_rsp.complex_dispatch_valid_q && !abort_i;
  assign complex_task_opcode_o     = lifecycle_rsp.complex_dispatch_opcode_q;
  assign complex_task_command_id_o = lifecycle_rsp.complex_dispatch_command_id_q;
  assign complex_task_desc_flat_o  = complex_dispatch_desc_q;
  assign complex_done_ready_o      = lifecycle_rsp.complex_active_q;

  assign completion_valid_o       = lifecycle_rsp.completion_hold_valid_q;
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
                            && !control_transaction_rsp.ctl_active_q && !control_transaction_rsp.ctl_rsp_valid_q
                            && !dispatch_frontend_rsp.cmd_admit_valid_q
                            && !dispatch_frontend_rsp.ctl_conflicts_with_cmd_capture;
  assign axi_ctl_rsp_valid_o = control_transaction_rsp.ctl_rsp_valid_q;
  assign axi_ctl_rsp_data_o  = control_transaction_rsp.ctl_rsp_data_q;

  assign task_query_found_o      = task_query_valid_i && dispatch_frontend_rsp.query_found;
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
  assign task_ack_ready_o        = dispatch_frontend_rsp.ack_found;

  assign task_ack_release_fire =
    task_ack_valid_i && task_ack_ready_o;
  assign ctl_ack_release_fire =
    control_transaction_rsp.ctl_rsp_valid_q && axi_ctl_rsp_ready_i && control_transaction_rsp.ctl_ack_release_q;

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
        TASK_COUNT_W'(dispatch_frontend_rsp.cmd_accept) -
        TASK_COUNT_W'(task_release_count);

      if (task_ack_release_fire || ctl_ack_release_fire) begin
        for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
          if (released_slots_d[slot]) begin
            task_age_rank_q[slot] <= '0;
          end else begin
            task_age_rank_q[slot] <=
              task_age_rank_q[slot] -
              (TASK_IDX_W'(
                 (task_ack_release_fire &&
                  (task_age_rank_q[ack_select] <
                   task_age_rank_q[slot]))) +
               TASK_IDX_W'(
                 (ctl_ack_release_fire &&
                  !(task_ack_release_fire &&
                    (ctl_ack_slot_q == ack_select)) &&
                  (task_age_rank_q[ctl_ack_slot_q] <
                   task_age_rank_q[slot]))));
          end
        end
      end

      if (dispatch_frontend_rsp.cmd_accept) begin
        task_age_rank_q[cmd_admit_slot_q] <= TASK_IDX_W'(
          task_table_count_q -
          TASK_COUNT_W'(task_release_count)
        );
      end
    end
  end

  always_comb begin
    task_occupancy_o = 16'(task_table_count_q);
    if (dispatch_frontend_rsp.cmd_admit_valid_q)
      task_occupancy_o = task_occupancy_o + 1'b1;
  end
  assign scheduler_idle_o = (task_occupancy_o == 0)
                          && !lifecycle_rsp.dma_active_q
                          && !matrix_active_q
                          && !lifecycle_rsp.vector_active_q
                          && !lifecycle_rsp.complex_active_q;
  assign scheduler_quiescent_o =
      !dispatch_frontend_rsp.cmd_admit_valid_q
      && !event_admission_rsp.wait_task_found
      && !lifecycle_rsp.decode_pending_valid_q
      && !lifecycle_rsp.decode_scan_active_q
      && !lifecycle_rsp.dma_dispatch_valid_q
      && !lifecycle_rsp.matrix_dispatch_valid_q
      && !lifecycle_rsp.vector_dispatch_valid_q
      && !lifecycle_rsp.complex_dispatch_valid_q
      && !lifecycle_rsp.dma_active_q
      && !matrix_active_q
      && !lifecycle_rsp.vector_active_q
      && !lifecycle_rsp.complex_active_q
      && !dispatch_frontend_rsp.control_exec_valid_q
      && !ea_control_rearm_busy
      && !lifecycle_rsp.completion_hold_valid_q
      && !lifecycle_rsp.event_publish_pending_valid_q
      && !control_transaction_rsp.ctl_active_q
      && !control_transaction_rsp.ctl_rsp_valid_q;
  /*
   * This status is intentionally formed only from scheduler registers.
   * A staged dispatch keeps its engine awake before acceptance, and an
   * active entry keeps it awake through the completion handshake.
   * Bit order is {Complex, Vector, Matrix, DMA}.
   */
  assign engine_quiescent_o = {
      !(lifecycle_rsp.complex_active_q || lifecycle_rsp.complex_dispatch_valid_q),
      !(lifecycle_rsp.vector_active_q || lifecycle_rsp.vector_dispatch_valid_q),
      !(matrix_active_q || lifecycle_rsp.matrix_dispatch_valid_q),
      !(lifecycle_rsp.dma_active_q || lifecycle_rsp.dma_dispatch_valid_q)
  };

  /*
   * The compiler groups weight references into 16 MiB windows.  Window
   * changes are ordered control tasks, so every older user of the previous
   * window has completed before this register changes and every younger task
   * remains blocked until the change commits.
   */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      weight_window_q <= 4'd0;
    end else if (abort_i) begin
      weight_window_q <= 4'd0;
    end else if (dispatch_frontend_rsp.control_exec_task_valid &&
                 (task_opcode_q[control_exec_slot_q] ==
                  NPU_OPCODE_SET_WEIGHT_WINDOW)) begin
      weight_window_q <= task_control_window_q[control_exec_slot_q][3:0];
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      kv_window_q <= 8'd0;
    end else if (abort_i) begin
      kv_window_q <= 8'd0;
    end else if (dispatch_frontend_rsp.control_exec_task_valid &&
                 (task_opcode_q[control_exec_slot_q] ==
                  NPU_OPCODE_SET_KV_WINDOW)) begin
      kv_window_q <= task_control_window_q[control_exec_slot_q];
    end
  end

  scheduler_lifecycle_req_t lifecycle_req;
  scheduler_lifecycle_rsp_t lifecycle_rsp;
  assign lifecycle_req.abort_i = abort_i;
  assign lifecycle_req.axi_ctl_rsp_ready_i = axi_ctl_rsp_ready_i;
  assign lifecycle_req.cmd_accept = dispatch_frontend_rsp.cmd_accept;
  assign lifecycle_req.cmd_accept_static_valid = event_admission_rsp.cmd_accept_static_valid;
  assign lifecycle_req.cmd_admit_opcode_byte_q = dispatch_frontend_rsp.cmd_admit_cmd_q[79:72];
  assign lifecycle_req.cmd_admit_command_id_q = dispatch_frontend_rsp.cmd_admit_command_id_q;
  assign lifecycle_req.cmd_admit_engine_q = dispatch_frontend_rsp.cmd_admit_engine_q;
  assign lifecycle_req.cmd_admit_external_desc_q = dispatch_frontend_rsp.cmd_admit_external_desc_q;
  assign lifecycle_req.cmd_admit_header_flags_q = dispatch_frontend_rsp.cmd_admit_header_flags_q;
  assign lifecycle_req.cmd_admit_is_inline_rearm_q = dispatch_frontend_rsp.cmd_admit_is_inline_rearm_q;
  assign lifecycle_req.cmd_admit_opcode_q = dispatch_frontend_rsp.cmd_admit_opcode_q;
  assign lifecycle_req.cmd_admit_signal_resolved = event_admission_rsp.cmd_admit_signal_resolved;
  assign lifecycle_req.cmd_admit_wait0_resolved = event_admission_rsp.cmd_admit_wait0_resolved;
  assign lifecycle_req.cmd_admit_wait1_resolved = event_admission_rsp.cmd_admit_wait1_resolved;
  assign lifecycle_req.cmd_capture = dispatch_frontend_rsp.cmd_capture;
  assign lifecycle_req.cmd_id_lookup_ready_o = cmd_id_lookup_ready_o;
  assign lifecycle_req.cmd_id_lookup_valid_i = cmd_id_lookup_valid_i;
  assign lifecycle_req.completion_found = dispatch_frontend_rsp.completion_found;
  assign lifecycle_req.completion_ready_i = completion_ready_i;
  assign lifecycle_req.complex_done_fire = complex_done_fire;
  assign lifecycle_req.complex_result_status = complex_result_status;
  assign lifecycle_req.complex_task_fire = complex_task_fire;
  assign lifecycle_req.control_exec_task_valid = dispatch_frontend_rsp.control_exec_task_valid;
  assign lifecycle_req.control_rearm_eval_command_id_q = control_rearm_eval_command_id_q;
  assign lifecycle_req.control_rearm_eval_success = event_admission_rsp.control_rearm_eval_success;
  assign lifecycle_req.control_rearm_eval_valid_q = control_rearm_eval_valid_q;
  assign lifecycle_req.control_rearm_range_eval_command_id_q = event_admission_rsp.control_rearm_range_eval_command_id_q;
  assign lifecycle_req.control_rearm_range_eval_id_q = event_admission_rsp.control_rearm_range_eval_id_q;
  assign lifecycle_req.control_rearm_range_last_q = event_admission_rsp.control_rearm_range_last_q;
  assign lifecycle_req.control_rearm_range_rsp = event_admission_rsp.control_rearm_range_rsp;
  assign lifecycle_req.control_rearm_range_success = event_admission_rsp.control_rearm_range_success;
  assign lifecycle_req.ctl_ack_release_q = control_transaction_rsp.ctl_ack_release_q;
  assign lifecycle_req.ctl_rsp_valid_q = control_transaction_rsp.ctl_rsp_valid_q;
  assign lifecycle_req.decode_pending_cmd_q = decode_pending_cmd_q;
  assign lifecycle_req.decode_pending_task_valid = dispatch_frontend_rsp.decode_pending_task_valid;
  assign lifecycle_req.decode_scan_best_eligible = dispatch_frontend_rsp.decode_scan_best_eligible;
  assign lifecycle_req.decode_scan_current_eligible = dispatch_frontend_rsp.decode_scan_current_eligible;
  assign lifecycle_req.decode_scan_winner_engine = dispatch_frontend_rsp.decode_scan_winner_engine;
  assign lifecycle_req.decode_scan_winner_live_valid = dispatch_frontend_rsp.decode_scan_winner_live_valid;
  assign lifecycle_req.dma_done_fire = dma_done_fire;
  assign lifecycle_req.dma_result_status = dma_result_status;
  assign lifecycle_req.dma_task_fire = dma_task_fire;
  assign lifecycle_req.event_publish_found = dispatch_frontend_rsp.event_publish_found;
  assign lifecycle_req.event_read0_valid = event_admission_rsp.event_read0_valid;
  assign lifecycle_req.event_write_publish_grant = event_admission_rsp.event_write_publish_grant;
  assign lifecycle_req.event_write_rearm_grant = event_admission_rsp.event_write_rearm_grant;
  assign lifecycle_req.lookup_busy_comb = event_admission_rsp.lookup_busy_comb;
  assign lifecycle_req.matrix_active_alloc_index = matrix_active_alloc_index;
  assign lifecycle_req.matrix_done_fire = matrix_done_fire;
  assign lifecycle_req.matrix_done_match_index = matrix_done_match_index;
  assign lifecycle_req.matrix_done_unique_match = matrix_done_unique_match;
  assign lifecycle_req.matrix_result_status = matrix_result_status;
  assign lifecycle_req.matrix_task_fire = matrix_task_fire;
  assign lifecycle_req.task_ack_ready_o = task_ack_ready_o;
  assign lifecycle_req.task_ack_valid_i = task_ack_valid_i;
  assign lifecycle_req.vector_done_fire = vector_done_fire;
  assign lifecycle_req.vector_result_status = vector_result_status;
  assign lifecycle_req.vector_task_fire = vector_task_fire;
  assign lifecycle_req.wait_eval_dependency_failed_q = event_admission_rsp.wait_eval_dependency_failed_q;
  assign lifecycle_req.wait_eval_dependency_success_q = event_admission_rsp.wait_eval_dependency_success_q;
  assign cmd_id_lookup_rsp_valid_o = lifecycle_rsp.cmd_id_lookup_rsp_valid_o;
  npu_task_scheduler_lifecycle #(.TASK_SLOTS(TASK_SLOTS), .EVENT_COUNT(EVENT_COUNT)) u_lifecycle (
    .clk_i, .reset_n, .req_i(lifecycle_req), .rsp_o(lifecycle_rsp), .ack_select(ack_select), .cmd_admit_predecessor_mask_q(cmd_admit_predecessor_mask_q), .cmd_admit_slot_q(cmd_admit_slot_q), .completion_select(completion_select), .control_exec_slot_q(control_exec_slot_q), .control_rearm_eval_slot_q(control_rearm_eval_slot_q), .control_rearm_range_eval_slot_q(control_rearm_range_eval_slot_q), .ctl_ack_slot_q(ctl_ack_slot_q), .decode_eligible_mask(decode_eligible_mask), .decode_scan_winner_slot(decode_scan_winner_slot), .event_publish_select(event_publish_select), .order_blocked(order_blocked), .released_slots_d(released_slots_d), .task_age_rank_q(task_age_rank_q), .completion_hold_slot_q(completion_hold_slot_q), .complex_active_slot_q(complex_active_slot_q), .decode_pending_slot_q(decode_pending_slot_q), .decode_scan_best_slot_q(decode_scan_best_slot_q), .decode_scan_mask_q(decode_scan_mask_q), .decode_scan_slot_q(decode_scan_slot_q), .dma_active_slot_q(dma_active_slot_q), .event_publish_pending_slot_q(event_publish_pending_slot_q), .matrix_active_slot_q(matrix_active_slot_q), .matrix_active_valid_q(matrix_active_valid_q), .task_command_id_q(task_command_id_q), .task_completion_reserved_q(task_completion_reserved_q), .task_control_window_q(task_control_window_q), .task_engine_q(task_engine_q), .task_error_stage_q(task_error_stage_q), .task_event_published_q(task_event_published_q), .task_header_flags_q(task_header_flags_q), .task_notify_q(task_notify_q), .task_opcode_q(task_opcode_q), .task_predecessor_mask_q(task_predecessor_mask_q), .task_signal_q(task_signal_q), .task_state_q(task_state_q), .task_wait0_q(task_wait0_q), .task_wait1_q(task_wait1_q), .vector_active_slot_q(vector_active_slot_q), .wait_scan_slot_q(wait_scan_slot_q)
  );
  scheduler_control_transaction_req_t control_transaction_req;
  scheduler_control_transaction_rsp_t control_transaction_rsp;
  assign control_transaction_req.abort_i = abort_i;
  assign control_transaction_req.axi_ctl_arg0_i = axi_ctl_arg0_i;
  assign control_transaction_req.axi_ctl_arg1_i = axi_ctl_arg1_i;
  assign control_transaction_req.axi_ctl_cancel_i = axi_ctl_cancel_i;
  assign control_transaction_req.axi_ctl_op_i = axi_ctl_op_i;
  assign control_transaction_req.axi_ctl_ready_o = axi_ctl_ready_o;
  assign control_transaction_req.axi_ctl_rsp_ready_i = axi_ctl_rsp_ready_i;
  assign control_transaction_req.axi_ctl_valid_i = axi_ctl_valid_i;
  assign control_transaction_req.ctl_event_eval_data_q = event_admission_rsp.ctl_event_eval_data_q;
  assign control_transaction_req.ctl_event_eval_kind_q = event_admission_rsp.ctl_event_eval_kind_q;
  assign control_transaction_req.ctl_event_eval_ref_q = event_admission_rsp.ctl_event_eval_ref_q;
  assign control_transaction_req.ctl_event_eval_valid_q = event_admission_rsp.ctl_event_eval_valid_q;
  assign control_transaction_req.ctl_fence_pending = event_admission_rsp.ctl_fence_pending;
  assign control_transaction_req.ctl_fence_scan_last = event_admission_rsp.ctl_fence_scan_last;
  assign control_transaction_req.ctl_fence_scan_next_status = event_admission_rsp.ctl_fence_scan_next_status;
  assign control_transaction_req.ctl_query_found = dispatch_frontend_rsp.ctl_query_found;
  assign control_transaction_req.ctl_query_status_value = ctl_query_status_value;
  npu_task_scheduler_control_transaction #(.TASK_SLOTS(TASK_SLOTS), .EVENT_COUNT(EVENT_COUNT)) u_control_transaction (
    .clk_i, .reset_n, .req_i(control_transaction_req), .rsp_o(control_transaction_rsp), .ctl_fence_accept_target(ctl_fence_accept_target), .ctl_fence_scan_next_failure_rank(ctl_fence_scan_next_failure_rank), .ctl_fence_scan_next_target(ctl_fence_scan_next_target), .ctl_query_result(ctl_query_result), .ctl_query_select(ctl_query_select), .task_age_rank_q(task_age_rank_q), .task_engine_q(task_engine_q), .task_error_stage_q(task_error_stage_q), .task_notify_q(task_notify_q), .task_opcode_q(task_opcode_q), .task_signal_q(task_signal_q), .task_state_q(task_state_q), .ctl_ack_slot_q(ctl_ack_slot_q), .ctl_fence_failure_rank_q(ctl_fence_failure_rank_q), .ctl_fence_scan_slot_q(ctl_fence_scan_slot_q), .ctl_fence_snapshot_engine_result_q(ctl_fence_snapshot_engine_result_q), .ctl_fence_snapshot_status_q(ctl_fence_snapshot_status_q), .ctl_fence_snapshot_terminal_q(ctl_fence_snapshot_terminal_q), .ctl_fence_target_q(ctl_fence_target_q), .ctl_fence_target_rank_q(ctl_fence_target_rank_q)
  );

endmodule
