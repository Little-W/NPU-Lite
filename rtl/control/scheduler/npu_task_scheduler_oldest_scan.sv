// 后台工作仲裁器：完成通知、事件发布和控制查询共用同一逐槽扫描。
// 输入快照和候选年龄由调度器保存；本模块仅组合计算候选、变更检测及轮末提交条件。
module npu_task_scheduler_oldest_scan #(
  parameter int unsigned TASK_SLOTS = 16,
  localparam int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS)
) (
  input  logic                         abort_i,
  input  logic [TASK_IDX_W-1:0]         scan_slot_i,
  input  logic [TASK_SLOTS-1:0]         completion_eligible_i,
  input  logic [TASK_SLOTS-1:0]         event_eligible_i,
  input  logic [TASK_SLOTS-1:0]         control_eligible_i,
  input  logic [TASK_SLOTS-1:0]         completion_snapshot_i,
  input  logic [TASK_SLOTS-1:0]         event_snapshot_i,
  input  logic [TASK_SLOTS-1:0]         control_snapshot_i,
  input  logic                         completion_dirty_i,
  input  logic                         event_dirty_i,
  input  logic                         control_dirty_i,
  input  logic                         completion_best_valid_i,
  input  logic                         event_best_valid_i,
  input  logic                         control_best_valid_i,
  input  logic [TASK_IDX_W-1:0]         completion_best_slot_i,
  input  logic [TASK_IDX_W-1:0]         event_best_slot_i,
  input  logic [TASK_IDX_W-1:0]         control_best_slot_i,
  input  logic [TASK_IDX_W-1:0]         task_age_i [TASK_SLOTS],

  output logic                         completion_winner_valid_o,
  output logic                         event_winner_valid_o,
  output logic                         control_winner_valid_o,
  output logic [TASK_IDX_W-1:0]         completion_winner_slot_o,
  output logic [TASK_IDX_W-1:0]         event_winner_slot_o,
  output logic [TASK_IDX_W-1:0]         control_winner_slot_o,
  output logic                         completion_round_dirty_o,
  output logic                         event_round_dirty_o,
  output logic                         control_round_dirty_o,
  output logic                         completion_found_o,
  output logic                         event_found_o,
  output logic                         control_found_o
);
  logic completion_current_valid;
  logic event_current_valid;
  logic control_current_valid;

  // 三类后台工作共用一条轮询扫描；同一轮中按年龄排名选最老候选。
  always_comb begin
    completion_current_valid = completion_snapshot_i[scan_slot_i];
    event_current_valid = event_snapshot_i[scan_slot_i];
    control_current_valid = control_snapshot_i[scan_slot_i];

    completion_winner_valid_o = completion_best_valid_i;
    completion_winner_slot_o = completion_best_slot_i;
    event_winner_valid_o = event_best_valid_i;
    event_winner_slot_o = event_best_slot_i;
    control_winner_valid_o = control_best_valid_i;
    control_winner_slot_o = control_best_slot_i;

    if (TASK_SLOTS == 1) begin
      completion_current_valid = completion_eligible_i[0];
      event_current_valid = event_eligible_i[0];
      control_current_valid = control_eligible_i[0];
      completion_winner_valid_o = completion_current_valid;
      completion_winner_slot_o = '0;
      event_winner_valid_o = event_current_valid;
      event_winner_slot_o = '0;
      control_winner_valid_o = control_current_valid;
      control_winner_slot_o = '0;
    end else begin
      if (completion_current_valid &&
          (!completion_winner_valid_o ||
           task_age_i[scan_slot_i] < task_age_i[completion_winner_slot_o])) begin
        completion_winner_valid_o = 1'b1;
        completion_winner_slot_o = scan_slot_i;
      end
      if (event_current_valid &&
          (!event_winner_valid_o ||
           task_age_i[scan_slot_i] < task_age_i[event_winner_slot_o])) begin
        event_winner_valid_o = 1'b1;
        event_winner_slot_o = scan_slot_i;
      end
      if (control_current_valid &&
          (!control_winner_valid_o ||
           task_age_i[scan_slot_i] < task_age_i[control_winner_slot_o])) begin
        control_winner_valid_o = 1'b1;
        control_winner_slot_o = scan_slot_i;
      end
    end

    completion_round_dirty_o = completion_dirty_i ||
      completion_eligible_i != completion_snapshot_i;
    event_round_dirty_o = event_dirty_i || event_eligible_i != event_snapshot_i;
    control_round_dirty_o = control_dirty_i ||
      control_eligible_i != control_snapshot_i;

    completion_found_o = 1'b0;
    event_found_o = 1'b0;
    control_found_o = 1'b0;
    if ((scan_slot_i == TASK_IDX_W'(TASK_SLOTS - 1)) && !abort_i) begin
      completion_found_o = completion_winner_valid_o &&
        !completion_round_dirty_o &&
        completion_eligible_i[completion_winner_slot_o];
      event_found_o = event_winner_valid_o && !event_round_dirty_o &&
        event_eligible_i[event_winner_slot_o];
      control_found_o = control_winner_valid_o && !control_round_dirty_o &&
        control_eligible_i[control_winner_slot_o];
    end
  end
endmodule
