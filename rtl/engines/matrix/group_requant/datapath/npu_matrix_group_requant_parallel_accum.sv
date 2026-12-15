/* 可配置列交错缩放：列按 column%LANES 固定归属，分别进入独立 II=1 流水。
 * 仅扩展 ACCUM；第零路继续复用 REDUCE/FINAL 的乘法器，不复制最终舍入通路。
 * 所有路都发射完后才能覆盖 profile；所有已接收结果排空后才结束任务。
 */
module npu_matrix_group_requant_parallel_accum #(parameter int unsigned LANES=4) (
  input logic clk_i, reset_n, start_i,
  input logic [4:0] columns_i,
  input logic first_group_i,
  input logic signed [0:15][31:0] partial_i,
  input logic signed [31:0] activation_sum_i,
  input logic signed [7:0] weight_zero_i [0:15],
  input logic [30:0] weight_multiplier_i [0:15],
  input logic [7:0] weight_shift_i [0:15],
  input logic [0:15][7:0] common_shift_i,
  input logic signed [63:0] wide_i [0:15],
  output logic mul_start_o,
  input logic mul_ready_i, mul_valid_i, mul_overflow_i,
  output logic signed [63:0] mul_value_o,
  output logic [30:0] mul_multiplier_o,
  input logic signed [94:0] mul_result_i,
  output logic [LANES-1:0] commit_valid_o,
  output logic [0:LANES-1][3:0] commit_column_o,
  output logic signed [0:LANES-1][63:0] commit_value_o,
  output logic [0:LANES-1][7:0] commit_shift_o,
  output logic released_o, done_o, error_o
);
  initial assert(LANES==1 || LANES==2 || LANES==4 || LANES==8 || LANES==16)
    else $fatal(1,"group scale lanes must divide sixteen");
  logic running_q;
  logic [LANES-1:0] enabled_q, finished_q, lane_done, lane_error, lane_released;
  // 允许上一组 done_o 当拍无气泡连续启动下一组。
  wire start_fire = start_i && (!running_q || done_o);
  wire [LANES-1:0] finished = finished_q | lane_done | ~enabled_q;
  assign done_o = running_q && (&finished);
  assign released_o = running_q && (&(lane_released | finished));
  assign error_o = |(lane_error & enabled_q);

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      running_q <= 0; enabled_q <= 0; finished_q <= 0;
    end else if (start_fire) begin
      running_q <= 1;
      finished_q <= 0;
      for (integer lane=0;lane<LANES;lane++) enabled_q[lane] <= columns_i > 5'(lane);
    end else if (running_q) begin
      finished_q <= finished_q | lane_done;
      if (done_o) running_q <= 0;
    end
  end

  for (genvar lane=0;lane<LANES;lane++) begin : g_lane
    logic [3:0] select_local, commit_local;
    wire [3:0] column = 4'(select_local*LANES+lane);
    wire [4:0] lane_columns = columns_i > 5'(lane)
        ? (columns_i + 5'(LANES-1-lane)) >> $clog2(LANES) : 5'd0;
    logic start_mul, ready_mul, valid_mul, overflow_mul, commit_valid;
    logic signed [63:0] mul_value;
    logic [30:0] mul_multiplier;
    logic signed [94:0] mul_result;
    logic signed [79:0] shift_operand;
    logic [3:0] shift_amount;
    wire signed [79:0] shifted = shift_operand <<< shift_amount;
    assign commit_column_o[lane] = 4'(commit_local*LANES+lane);
    assign commit_valid_o[lane] = running_q && enabled_q[lane] && commit_valid;

    npu_matrix_group_requant_accum_pipeline u_pipeline (
      .clk_i, .reset_n, .start_i(start_fire && columns_i > 5'(lane)),
      .columns_i(lane_columns), .first_group_i,
      .select_column_o(select_local), .partial_i(partial_i[column]),
      .activation_sum_i, .weight_zero_i(weight_zero_i[column]),
      .weight_multiplier_i(weight_multiplier_i[column]),
      .weight_shift_i(weight_shift_i[column]), .common_shift_i(common_shift_i[column]),
      .wide_i(wide_i[column]), .mul_start_o(start_mul),
      .mul_ready_i(ready_mul), .mul_valid_i(valid_mul), .mul_overflow_i(overflow_mul),
      .mul_value_o(mul_value), .mul_multiplier_o(mul_multiplier), .mul_result_i(mul_result),
      .shift_operand_o(shift_operand), .shift_amount_o(shift_amount), .shift_result_i(shifted),
      .commit_valid_o(commit_valid), .commit_column_o(commit_local),
      .commit_value_o(commit_value_o[lane]), .commit_shift_o(commit_shift_o[lane]),
      .released_o(lane_released[lane]), .done_o(lane_done[lane]), .error_o(lane_error[lane])
    );
    if (lane==0) begin : g_shared_multiplier
      assign mul_start_o = start_mul;
      assign mul_value_o = mul_value;
      assign mul_multiplier_o = mul_multiplier;
      assign ready_mul = mul_ready_i;
      assign valid_mul = mul_valid_i;
      assign overflow_mul = mul_overflow_i;
      assign mul_result = mul_result_i;
    end else begin : g_accum_multiplier
      npu_matrix_group_requant_scale_mul #(.PIPELINED(1'b1)) u_multiplier (
        .clk_i, .reset_n, .start_i(start_mul), .narrow_i(1'b1), .value_i(mul_value),
        .multiplier_i(mul_multiplier), .ready_o(ready_mul), .result_valid_o(valid_mul),
        .result_o(mul_result), .overflow_o(overflow_mul)
      );
    end
  end
endmodule
