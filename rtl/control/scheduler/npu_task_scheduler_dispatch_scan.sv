// 调度候选比较器：复用已注册的槽扫描状态，选择可派发的最老任务。
// 本模块为组合逻辑，不拥有任务状态，也不改变原扫描轮次和命令 RAM 时序。
module npu_task_scheduler_dispatch_scan #(
  parameter int unsigned TASK_SLOTS = 16,
  localparam int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  localparam int unsigned AGE_W = TASK_IDX_W
) (
  input  logic                         abort_i,
  input  logic                         pending_valid_i,
  input  logic                         scan_active_i,
  input  logic [TASK_IDX_W-1:0]        scan_slot_i,
  input  logic [TASK_SLOTS-1:0]        scan_mask_i,
  input  logic                         best_valid_i,
  input  logic [TASK_IDX_W-1:0]        best_slot_i,
  input  logic [TASK_SLOTS-1:0]        eligible_mask_i,
  input  logic                         order_blocked_i [TASK_SLOTS],
  input  logic [3:0]                   task_state_i [TASK_SLOTS],
  input  logic [3:0]                   task_engine_i [TASK_SLOTS],
  input  logic [11:0]                  task_command_id_i [TASK_SLOTS],
  input  logic [AGE_W-1:0]             task_age_rank_i [TASK_SLOTS],
  input  logic [3:0]                   pending_engine_i,
  input  logic [TASK_IDX_W-1:0]        pending_slot_i,
  input  logic [11:0]                  pending_command_id_i,

  output logic                         current_eligible_o,
  output logic                         best_eligible_o,
  output logic                         winner_live_valid_o,
  output logic [TASK_IDX_W-1:0]        winner_slot_o,
  output logic [3:0]                   winner_engine_o,
  output logic                         pending_task_valid_o,
  output logic                         task_cmd_read_valid_o,
  output logic [TASK_IDX_W-1:0]        task_cmd_read_addr_o
);
  import npu_rtl_pkg::*;

  logic winner_valid;
  logic [TASK_IDX_W-1:0] current_slot;
  logic [3:0] current_engine;
  logic [3:0] pending_state;
  logic [3:0] pending_engine;
  logic [11:0] pending_command_id;
  logic [AGE_W-1:0] current_age;
  logic [AGE_W-1:0] best_age;

  // 当前轮次沿用起始快照，轮末再对仍可派发的获胜任务做实时复核。
  always_comb begin
    current_slot = scan_slot_i;
    current_engine = task_engine_i[scan_slot_i];
    current_eligible_o = scan_active_i
                       ? scan_mask_i[scan_slot_i]
                       : eligible_mask_i[scan_slot_i];
    current_age = task_age_rank_i[scan_slot_i];

    best_eligible_o = best_valid_i;
    winner_valid = best_valid_i;
    winner_slot_o = best_slot_i;
    winner_engine_o = task_engine_i[best_slot_i];
    best_age = task_age_rank_i[best_slot_i];
    if (current_eligible_o &&
        (!winner_valid || (current_age < best_age))) begin
      winner_valid = 1'b1;
      winner_slot_o = current_slot;
      winner_engine_o = current_engine;
    end
    winner_live_valid_o = winner_valid &&
                          eligible_mask_i[winner_slot_o];

    pending_state = task_state_i[pending_slot_i];
    pending_engine = task_engine_i[pending_slot_i];
    pending_command_id = task_command_id_i[pending_slot_i];
    pending_task_valid_o = (pending_state == NPU_TASK_READY) &&
                           (pending_engine == pending_engine_i) &&
                           (pending_command_id == pending_command_id_i) &&
                           !order_blocked_i[pending_slot_i];

    task_cmd_read_valid_o = !abort_i && !pending_valid_i &&
                            winner_live_valid_o &&
                            (((TASK_SLOTS == 1) && !scan_active_i) ||
                             (scan_active_i &&
                              (scan_slot_i == TASK_IDX_W'(TASK_SLOTS - 1))));
    task_cmd_read_addr_o = winner_slot_o;
  end
endmodule
