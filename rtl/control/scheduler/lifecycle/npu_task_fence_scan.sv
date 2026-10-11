module npu_task_fence_scan #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  parameter int unsigned TASK_COUNT_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS + 1)
) (
  input  logic [3:0] task_state_i [TASK_SLOTS],
  input  logic [3:0] task_engine_i [TASK_SLOTS],
  input  logic [2:0] task_error_stage_i [TASK_SLOTS],
  input  logic [TASK_IDX_W-1:0] task_rank_i [TASK_SLOTS],
  input  logic [TASK_SLOTS-1:0] target_i,
  input  logic [TASK_SLOTS-1:0] snapshot_terminal_i,
  input  logic [TASK_SLOTS-1:0] snapshot_engine_result_i,
  input  logic [7:0] snapshot_status_i [TASK_SLOTS],
  input  logic [TASK_IDX_W-1:0] scan_slot_i,
  input  logic [TASK_COUNT_W-1:0] failure_rank_i,
  input  logic [7:0] status_i,
  input  logic [3:0] requested_engines_i,
  input  logic [7:0] engine_result_status_i,

  output logic [TASK_SLOTS-1:0] accept_target_o,
  output logic pending_o,
  output logic [TASK_SLOTS-1:0] next_target_o,
  output logic [7:0] next_status_o,
  output logic [TASK_COUNT_W-1:0] next_failure_rank_o,
  output logic scan_last_o
);
  import npu_rtl_pkg::*;
  import npu_task_scheduler_pkg::*;

  logic current_done;
  logic [7:0] current_status;
  logic [TASK_COUNT_W-1:0] current_rank;

  // 选择 fence 覆盖的任务快照；活动任务继续等待，终态任务参与有序错误归约。
  always_comb begin
    accept_target_o = '0;
    pending_o = 1'b0;
    for (int unsigned slot = 0; slot < TASK_SLOTS; slot++) begin
      accept_target_o[slot] = (task_state_i[slot] != NPU_TASK_FREE) &&
        engine_mask_selected(task_engine_i[slot], requested_engines_i);
      if (target_i[slot] && !snapshot_terminal_i[slot] &&
          (task_state_i[slot] != NPU_TASK_FREE) &&
          !terminal_state(task_state_i[slot]))
        pending_o = 1'b1;
    end
  end

  // 每拍检查一个槽。只在槽完成时清除目标位，并保留最老失败任务的状态。
  always_comb begin
    next_target_o = target_i;
    next_status_o = status_i;
    next_failure_rank_o = failure_rank_i;
    current_done = 1'b0;
    current_status = NPU_STATUS_SUCCESS;
    current_rank = TASK_COUNT_W'(task_rank_i[scan_slot_i]);
    scan_last_o = scan_slot_i == TASK_IDX_W'(TASK_SLOTS - 1);

    if (target_i[scan_slot_i]) begin
      if (snapshot_terminal_i[scan_slot_i]) begin
        current_done = 1'b1;
        current_status = snapshot_engine_result_i[scan_slot_i]
          ? engine_result_status_i : snapshot_status_i[scan_slot_i];
      end else if (task_state_i[scan_slot_i] == NPU_TASK_FREE) begin
        current_done = 1'b1;
      end else if (terminal_state(task_state_i[scan_slot_i])) begin
        current_done = 1'b1;
        current_status =
          ((task_error_stage_i[scan_slot_i] == 3'd4) &&
           engine_has_result(task_engine_i[scan_slot_i]))
            ? engine_result_status_i
            : task_metadata_status(task_error_stage_i[scan_slot_i]);
      end

      if (current_done) begin
        next_target_o[scan_slot_i] = 1'b0;
        if ((current_status != NPU_STATUS_SUCCESS) &&
            (current_rank < next_failure_rank_o)) begin
          next_status_o = current_status;
          next_failure_rank_o = current_rank;
        end
      end
    end
  end
endmodule
