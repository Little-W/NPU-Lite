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
  assign scale_range_invalid = integer'(activation_shift_i)+integer'(row_shift_i) > 126;
  assign final_scale_invalid = output_shift_i > 126 || scale_range_invalid ||
      output_scale_i[31] || output_scale_i[30:23] == 0 ||
      output_scale_i[30:23] == 8'hff || output_scale_i[22:0] != 0 ||
      integer'(output_scale_i[30:23])-127 !=
        integer'(output_shift_i)-integer'(row_shift_i)-integer'(activation_shift_i);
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
