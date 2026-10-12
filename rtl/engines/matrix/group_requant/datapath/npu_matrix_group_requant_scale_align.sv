module npu_matrix_group_requant_scale_align #(parameter bit PREPARED_FINAL=1'b0) (
  input  npu_matrix_group_requant_scale_align_pkg::npu_matrix_group_requant_scale_align_req_t req_i,
  output npu_matrix_group_requant_scale_align_pkg::npu_matrix_group_requant_scale_align_rsp_t rsp_o
);
  import npu_matrix_group_requant_scale_align_pkg::*;

  logic signed [79:0] shift_operand;
  logic [3:0] shift_amount;
  logic signed [10:0] exponent;

  // 累加、tile 对齐和最终行对齐互斥，共用同一个 80-bit 左移器。
  always_comb begin
    shift_operand = '0;
    shift_amount = '0;
    if (req_i.acc_mode) begin
      shift_operand = req_i.acc_operand;
      shift_amount = req_i.acc_amount;
    end else if (req_i.tile_max_prep || req_i.red_alignment_pending) begin
      shift_operand = {16'd0, req_i.tile_operand};
      shift_amount = req_i.tile_amount;
    end else if (req_i.final_align) begin
      shift_operand = {{16{req_i.wide_data[63]}}, req_i.wide_data};
      if (PREPARED_FINAL) shift_amount = req_i.tile_range_error ? 4'd0 : req_i.tile_amount;
      else if (req_i.row_shift >= req_i.common_shift &&
          req_i.row_shift - req_i.common_shift <= 8'd15)
        shift_amount = 4'(req_i.row_shift - req_i.common_shift);
    end
    // 单个组合过程顺序产生完整返回记录，避免跨过程读取同一 packed 输出。
    rsp_o.shifted = shift_operand <<< shift_amount;
    rsp_o.input_magnitude = req_i.wide_data[63]
      ? (~req_i.wide_data + 1'b1) : req_i.wide_data;
    rsp_o.tile_magnitude = req_i.tile_max_prep
      ? rsp_o.shifted[63:0] : rsp_o.input_magnitude;
    rsp_o.tile_overflow = req_i.tile_range_error ||
      (req_i.tile_amount != 0 && rsp_o.shifted[79:64] != 0);

    if (PREPARED_FINAL)
      rsp_o.final_overflow = req_i.tile_range_error ||
          rsp_o.shifted[79:64] != {16{rsp_o.shifted[63]}};
    else begin
    rsp_o.final_overflow = req_i.common_shift > req_i.row_shift;
    if (!rsp_o.final_overflow) begin
      if (req_i.row_shift - req_i.common_shift > 8'd15)
        rsp_o.final_overflow = 1'b1;
      else if (rsp_o.shifted[79:64] != {16{rsp_o.shifted[63]}})
        rsp_o.final_overflow = 1'b1;
    end
    end
    rsp_o.final_value = rsp_o.shifted[63:0];

    exponent = $signed({3'd0, req_i.output_shift}) -
               $signed({3'd0, req_i.global_shift}) -
               $signed({3'd0, req_i.activation_shift});
    rsp_o.output_exponent = exponent;
    rsp_o.output_scale = '0;
    if (exponent >= -11'sd126 && exponent <= 11'sd127)
      rsp_o.output_scale[30:23] = exponent[7:0] + 8'd127;
  end
endmodule
