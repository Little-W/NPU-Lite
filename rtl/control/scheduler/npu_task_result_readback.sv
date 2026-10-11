// 任务状态与引擎结果 RAM 的组合读取选择，不保存任务状态。
module npu_task_result_readback #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  parameter int unsigned RESULT_W = 116,
  parameter int unsigned RESULT_STATUS_LSB = 112,
  parameter int unsigned RESULT_FAULT_MSB = 111
) (
  input  logic [3:0]              task_state_i [TASK_SLOTS],
  input  logic [3:0]              task_engine_i [TASK_SLOTS],
  input  logic [2:0]              task_error_stage_i [TASK_SLOTS],
  input  logic [TASK_IDX_W-1:0]   completion_slot_i,
  input  logic [TASK_IDX_W-1:0]   task_query_slot_i,
  input  logic [TASK_IDX_W-1:0]   ctl_query_slot_i,
  input  logic [RESULT_W-1:0]     completion_raw_i,
  input  logic [RESULT_W-1:0]     task_query_raw_i,
  input  logic [RESULT_W-1:0]     ctl_query_raw_i,
  output logic [TASK_IDX_W-1:0]   result_read2_addr_o,
  output logic [3:0]              result_read2_engine_o,
  output logic [RESULT_FAULT_MSB:0] completion_result_o,
  output logic [RESULT_FAULT_MSB:0] task_query_result_o,
  output logic [RESULT_FAULT_MSB:0] ctl_query_result_o,
  output logic [7:0]              completion_status_o,
  output logic [7:0]              task_query_status_o,
  output logic [7:0]              ctl_query_status_o
);
  import npu_rtl_pkg::*;
  import npu_task_scheduler_pkg::*;

  logic completion_uses_engine_result;
  logic task_query_uses_engine_result;
  logic ctl_query_uses_engine_result;

  // 只有由引擎终态完成的任务才读取结果 RAM；调度器产生的错误使用元数据状态。
  always_comb begin
    result_read2_addr_o = ctl_query_slot_i;
    result_read2_engine_o = task_engine_i[ctl_query_slot_i];

    completion_uses_engine_result =
      terminal_state(task_state_i[completion_slot_i]) &&
      (task_error_stage_i[completion_slot_i] == 3'd4) &&
      engine_has_result(task_engine_i[completion_slot_i]);
    task_query_uses_engine_result =
      terminal_state(task_state_i[task_query_slot_i]) &&
      (task_error_stage_i[task_query_slot_i] == 3'd4) &&
      engine_has_result(task_engine_i[task_query_slot_i]);
    ctl_query_uses_engine_result =
      terminal_state(task_state_i[ctl_query_slot_i]) &&
      (task_error_stage_i[ctl_query_slot_i] == 3'd4) &&
      engine_has_result(task_engine_i[ctl_query_slot_i]);

    completion_result_o = completion_uses_engine_result
      ? completion_raw_i[RESULT_FAULT_MSB:0] : '0;
    task_query_result_o = task_query_uses_engine_result
      ? task_query_raw_i[RESULT_FAULT_MSB:0] : '0;
    ctl_query_result_o = ctl_query_uses_engine_result
      ? ctl_query_raw_i[RESULT_FAULT_MSB:0] : '0;

    completion_status_o = completion_uses_engine_result
      ? {4'd0, completion_raw_i[RESULT_W-1:RESULT_STATUS_LSB]}
      : task_metadata_status(task_error_stage_i[completion_slot_i]);
    task_query_status_o = task_query_uses_engine_result
      ? {4'd0, task_query_raw_i[RESULT_W-1:RESULT_STATUS_LSB]}
      : task_metadata_status(task_error_stage_i[task_query_slot_i]);
    ctl_query_status_o = ctl_query_uses_engine_result
      ? {4'd0, ctl_query_raw_i[RESULT_W-1:RESULT_STATUS_LSB]}
      : task_metadata_status(task_error_stage_i[ctl_query_slot_i]);
  end
endmodule
