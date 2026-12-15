// 引擎完成回配：按 command ID 找回任务槽，并生成终态结果写 RAM 条件。
module npu_task_engine_completion #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS)
) (
  // 各任务槽的当前状态与静态 command ID，用于完成结果回配和终态保护。
  input  wire logic [3:0]                task_state_i [TASK_SLOTS],
  input  wire logic [11:0]               task_command_id_i [TASK_SLOTS],
  // 非 Matrix 引擎各自唯一的活动任务及其槽号。
  input  wire logic                      dma_active_i,
  input  wire logic                      vector_active_i,
  input  wire logic                      complex_active_i,
  input  wire logic [TASK_IDX_W-1:0]     dma_active_slot_i,
  input  wire logic [TASK_IDX_W-1:0]     vector_active_slot_i,
  input  wire logic [TASK_IDX_W-1:0]     complex_active_slot_i,
  // Matrix 有两个独立活动槽，valid 位分别表示对应 slot 索引有效。
  input  wire logic [1:0]                matrix_active_valid_i,
  input  wire logic [TASK_IDX_W-1:0]     matrix_active_slot_i [2],
  // 引擎完成返回的 command ID、状态码和 valid；状态码按硬件 ABI 校验。
  input  wire logic [11:0]               dma_done_command_id_i,
  input  wire logic [11:0]               matrix_done_command_id_i,
  input  wire logic [11:0]               vector_done_command_id_i,
  input  wire logic [11:0]               complex_done_command_id_i,
  input  wire logic [7:0]                dma_done_status_i,
  input  wire logic [7:0]                matrix_done_status_i,
  input  wire logic [7:0]                vector_done_status_i,
  input  wire logic [7:0]                complex_done_status_i,
  input  wire logic                      dma_done_valid_i,
  input  wire logic                      matrix_done_valid_i,
  input  wire logic                      vector_done_valid_i,
  input  wire logic                      complex_done_valid_i,
  // 汇总后的组合控制：活动槽回配、完成握手、状态归一化和结果写使能。
  output wire npu_task_scheduler_pkg::npu_task_engine_completion_t completion_o
);
  import npu_rtl_pkg::*;
  import npu_task_scheduler_pkg::*;

  localparam logic [3:0] STATUS_BAD_DESC_NIBBLE = 4'(NPU_STATUS_BAD_DESC);

  // Matrix 命中向量按活动槽编号；只有 one-hot 命中可接受完成。
  logic [1:0] matrix_match;
  logic matrix_unique_match;
  logic matrix_match_index;
  logic matrix_active_has_free;
  logic matrix_active_alloc_index;
  logic matrix_active;
  logic matrix_done_fire;
  logic dma_done_fire;
  logic vector_done_fire;
  logic complex_done_fire;
  logic [3:0] dma_status;
  logic [3:0] matrix_status;
  logic [3:0] vector_status;
  logic [3:0] complex_status;

  // Matrix 可并行挂起两个 command；完成顺序不要求与派发顺序一致。
  always_comb begin
    for (int unsigned entry = 0; entry < 2; entry++) begin
      matrix_match[entry] = matrix_active_valid_i[entry] &&
        (task_command_id_i[matrix_active_slot_i[entry]] ==
         matrix_done_command_id_i);
    end
    matrix_unique_match = (matrix_match == 2'b01) ||
                          (matrix_match == 2'b10);
    matrix_match_index = matrix_match[1];
    matrix_active_has_free = !matrix_active_valid_i[0] ||
                              !matrix_active_valid_i[1];
    matrix_active_alloc_index = matrix_active_valid_i[0];
    if (!matrix_active_has_free)
      matrix_active_alloc_index = matrix_match_index;
  end

  assign completion_o.matrix_match = matrix_match;
  assign completion_o.matrix_unique_match = matrix_unique_match;
  assign completion_o.matrix_match_index = matrix_match_index;
  assign matrix_active = |matrix_active_valid_i;
  assign completion_o.matrix_active = matrix_active;
  assign completion_o.matrix_active_has_free = matrix_active_has_free;
  assign completion_o.matrix_active_alloc_index = matrix_active_alloc_index;
  assign matrix_done_fire = matrix_done_valid_i && matrix_active;
  assign completion_o.matrix_done_fire = matrix_done_fire;
  assign completion_o.matrix_accept_capacity = matrix_active_has_free ||
    (matrix_done_fire && matrix_unique_match);
  assign dma_done_fire = dma_done_valid_i && dma_active_i;
  assign vector_done_fire = vector_done_valid_i && vector_active_i;
  assign complex_done_fire = complex_done_valid_i && complex_active_i;
  assign completion_o.dma_done_fire = dma_done_fire;
  assign completion_o.vector_done_fire = vector_done_fire;
  assign completion_o.complex_done_fire = complex_done_fire;
  assign completion_o.matrix_protocol_error = matrix_done_fire &&
    !matrix_unique_match;

  assign dma_status =
    ((dma_done_command_id_i == task_command_id_i[dma_active_slot_i]) &&
     task_status_valid(dma_done_status_i))
      ? dma_done_status_i[3:0] : STATUS_BAD_DESC_NIBBLE;
  assign matrix_status = task_status_valid(matrix_done_status_i)
      ? matrix_done_status_i[3:0] : STATUS_BAD_DESC_NIBBLE;
  assign vector_status =
    ((vector_done_command_id_i == task_command_id_i[vector_active_slot_i]) &&
     task_status_valid(vector_done_status_i))
      ? vector_done_status_i[3:0] : STATUS_BAD_DESC_NIBBLE;
  assign complex_status =
    ((complex_done_command_id_i == task_command_id_i[complex_active_slot_i]) &&
     task_status_valid(complex_done_status_i))
      ? complex_done_status_i[3:0] : STATUS_BAD_DESC_NIBBLE;
  assign completion_o.dma_status = dma_status;
  assign completion_o.matrix_status = matrix_status;
  assign completion_o.vector_status = vector_status;
  assign completion_o.complex_status = complex_status;

  assign completion_o.dma_write_valid = dma_done_fire &&
    !terminal_state(task_state_i[dma_active_slot_i]);
  assign completion_o.matrix_write_valid = matrix_done_fire &&
    matrix_unique_match &&
    !terminal_state(task_state_i[matrix_active_slot_i[matrix_match_index]]);
  assign completion_o.vector_write_valid = vector_done_fire &&
    !terminal_state(task_state_i[vector_active_slot_i]);
  assign completion_o.complex_write_valid = complex_done_fire &&
    !terminal_state(task_state_i[complex_active_slot_i]);
endmodule
