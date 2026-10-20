// 将 FINAL 退休和首次参数/范围错误编码成独立诊断事件。
// 命令身份由 Matrix 包装层补齐；此模块不产生反压，也不改变原始任务状态。
module npu_matrix_group_requant_numeric_events #(parameter int unsigned LANES=1) (
  input logic [7:0] status_i, next_status_i,
  input logic final_valid_i,
  input logic [LANES-1:0] active_i, saturated_i,
  input logic profile_invalid_i, dynamic_invalid_i,
  input logic reduce_check_i, final_check_i,
  input logic [7:0] activation_shift_i, row_shift_i, output_shift_i,
  input logic [31:0] output_scale_i,
  output npu_rtl_pkg::npu_numeric_event_t event_o
);
  import npu_rtl_pkg::*;
  logic scale_range_invalid, final_scale_invalid;
  // 两个 8-bit shift 的和最大为 510，显式保留进位，避免 32-bit 有符号减法串联。
  wire [8:0] shift_sum = {1'b0,activation_shift_i}+{1'b0,row_shift_i};
  // exp-127 == output_shift-row_shift-activation_shift
  // 等价为 exp+shift_sum == output_shift+127；两侧分别最多 765 和 382。
  wire [9:0] scale_exponent_sum = {2'd0,output_scale_i[30:23]}+{1'b0,shift_sum};
  wire [8:0] output_exponent_sum = {1'b0,output_shift_i}+9'd127;
  assign scale_range_invalid = shift_sum > 9'd126;
  assign final_scale_invalid = output_shift_i > 126 || scale_range_invalid ||
      output_scale_i[31] || output_scale_i[30:23] == 0 ||
      output_scale_i[30:23] == 8'hff || output_scale_i[22:0] != 0 ||
      scale_exponent_sum != {1'b0,output_exponent_sum};
  always_comb begin
    event_o = '0;
    // 末 tile 未使用的 lane 不计入饱和；只统计被 FINAL 消费的一拍。
    if (final_valid_i)
      for (integer lane=0; lane<LANES; lane=lane+1)
        if (active_i[lane] && saturated_i[lane])
          event_o.saturations = event_o.saturations+5'd1;
    // 错误状态在 DONE/排空期间保持，仅首次转换报告一次。
    event_o.overflow = next_status_i == NPU_STATUS_NUMERIC_EXCEPTION &&
                       status_i != NPU_STATUS_NUMERIC_EXCEPTION;
    event_o.invalid_scale = profile_invalid_i || dynamic_invalid_i ||
      (reduce_check_i && scale_range_invalid) || (final_check_i && final_scale_invalid);
  end
endmodule
