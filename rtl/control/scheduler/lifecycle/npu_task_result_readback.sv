// 任务状态与引擎结果 RAM 的组合读取选择，不保存任务状态。
// 将 read2 地址/引擎输出与读回数据选择分离，消除仿真器跨模块伪组合环告警。
module npu_task_result_readback #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  parameter int unsigned RESULT_W = 116,
  parameter int unsigned RESULT_STATUS_LSB = 112,
  parameter int unsigned RESULT_FAULT_MSB = 111
) (
  input  wire logic [3:0]                task_state_i [TASK_SLOTS],       // 各任务槽状态
  input  wire logic [3:0]                task_engine_i [TASK_SLOTS],      // 各任务槽目标引擎
  input  wire logic [2:0]                task_error_stage_i [TASK_SLOTS], // 各任务槽错误阶段编码
  input  wire logic [TASK_IDX_W-1:0]     completion_slot_i,               // 完成上报槽号
  input  wire logic [TASK_IDX_W-1:0]     task_query_slot_i,               // 任务查询槽号
  input  wire logic [TASK_IDX_W-1:0]     ctl_query_slot_i,                // 控制查询槽号
  input  wire logic [RESULT_W-1:0]       completion_raw_i,                // 完成端口原始结果
  input  wire logic [RESULT_W-1:0]       task_query_raw_i,                // 任务查询端口原始结果
  input  wire logic [RESULT_W-1:0]       ctl_query_raw_i,                 // 控制查询端口原始结果
  output wire logic [TASK_IDX_W-1:0]     result_read2_addr_o,             // 结果存储读端口 2 槽地址
  output wire logic [3:0]                result_read2_engine_o,           // 结果存储读端口 2 引擎选择
  output wire logic [RESULT_FAULT_MSB:0] completion_result_o,             // 完成端口规范化结果
  output wire logic [RESULT_FAULT_MSB:0] task_query_result_o,             // 任务查询规范化结果
  output wire logic [RESULT_FAULT_MSB:0] ctl_query_result_o,              // 控制查询规范化结果
  output wire logic [7:0]                completion_status_o,             // 完成端口状态码
  output wire logic [7:0]                task_query_status_o,             // 任务查询状态码
  output wire logic [7:0]                ctl_query_status_o               // 控制查询状态码
);
  import npu_rtl_pkg::*;
  import npu_task_scheduler_pkg::*;

  // 读端口 2 地址与引擎选择仅依赖控制查询槽号，独立连续赋值避免与 ctl_query_raw_i 形成伪环。
  assign result_read2_addr_o   = ctl_query_slot_i;
  assign result_read2_engine_o = task_engine_i[ctl_query_slot_i];

  logic completion_uses_engine_result;
  logic task_query_uses_engine_result;
  logic ctl_query_uses_engine_result;
  logic [RESULT_FAULT_MSB:0] completion_result_comb;
  logic [RESULT_FAULT_MSB:0] task_query_result_comb;
  logic [RESULT_FAULT_MSB:0] ctl_query_result_comb;
  logic [7:0] completion_status_comb;
  logic [7:0] task_query_status_comb;
  logic [7:0] ctl_query_status_comb;

  // 只有由引擎终态完成的任务才读取结果 RAM；调度器产生的错误使用元数据状态。
  always_comb begin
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

    completion_result_comb = completion_uses_engine_result
      ? completion_raw_i[RESULT_FAULT_MSB:0] : '0;
    task_query_result_comb = task_query_uses_engine_result
      ? task_query_raw_i[RESULT_FAULT_MSB:0] : '0;
    ctl_query_result_comb = ctl_query_uses_engine_result
      ? ctl_query_raw_i[RESULT_FAULT_MSB:0] : '0;

    completion_status_comb = completion_uses_engine_result
      ? {4'd0, completion_raw_i[RESULT_W-1:RESULT_STATUS_LSB]}
      : task_metadata_status(task_error_stage_i[completion_slot_i]);
    task_query_status_comb = task_query_uses_engine_result
      ? {4'd0, task_query_raw_i[RESULT_W-1:RESULT_STATUS_LSB]}
      : task_metadata_status(task_error_stage_i[task_query_slot_i]);
    ctl_query_status_comb = ctl_query_uses_engine_result
      ? {4'd0, ctl_query_raw_i[RESULT_W-1:RESULT_STATUS_LSB]}
      : task_metadata_status(task_error_stage_i[ctl_query_slot_i]);
  end

  assign completion_result_o = completion_result_comb;
  assign task_query_result_o = task_query_result_comb;
  assign ctl_query_result_o  = ctl_query_result_comb;
  assign completion_status_o = completion_status_comb;
  assign task_query_status_o = task_query_status_comb;
  assign ctl_query_status_o  = ctl_query_status_comb;
endmodule
