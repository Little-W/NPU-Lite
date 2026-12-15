// GROUP_REQUANT 共享 80-bit 左移对齐与指数缩放计算单元。
module npu_matrix_group_requant_scale_align #(
  parameter bit PREPARED_FINAL = 1'b0
) (
  input  wire npu_matrix_group_requant_scale_align_pkg::npu_matrix_group_requant_scale_align_req_t req_i, // 对齐请求
  output wire npu_matrix_group_requant_scale_align_pkg::npu_matrix_group_requant_scale_align_rsp_t rsp_o  // 对齐结果
);
  import npu_matrix_group_requant_scale_align_pkg::*;

  npu_matrix_group_requant_scale_align_rsp_t rsp_comb;
  logic signed [79:0] shift_operand;
  logic [3:0]         shift_amount;
  logic [8:0]         row_shift_diff;
  logic               row_shift_oob;
  logic signed [10:0] exponent;

  assign rsp_o = rsp_comb;

  // 共享单次 9-bit 减法，同时服务于 shift_amount 提取与 final_overflow 判定。
  assign row_shift_diff = {1'b0, req_i.row_shift} - {1'b0, req_i.common_shift};
  assign row_shift_oob  = row_shift_diff[8] || (|row_shift_diff[7:4]);

  // 累加、tile 对齐和最终行对齐互斥，共用同一个 80-bit 左移器。
  always_comb begin
    shift_operand = '0;
    shift_amount  = '0;
    if (req_i.acc_mode) begin
      shift_operand = req_i.acc_operand;
      shift_amount  = req_i.acc_amount;
    end else if (req_i.tile_max_prep || req_i.red_alignment_pending) begin
      shift_operand = {16'd0, req_i.tile_operand};
      shift_amount  = req_i.tile_amount;
    end else if (req_i.final_align) begin
      shift_operand = {{16{req_i.wide_data[63]}}, req_i.wide_data};
      if (PREPARED_FINAL)
        shift_amount = req_i.tile_range_error ? 4'd0 : req_i.tile_amount;
      else if (!row_shift_oob)
        shift_amount = row_shift_diff[3:0];
    end

    rsp_comb.shifted = shift_operand <<< shift_amount;
    rsp_comb.input_magnitude = req_i.wide_data[63]
      ? (~req_i.wide_data + 64'd1) : req_i.wide_data;
    rsp_comb.tile_magnitude = req_i.tile_max_prep
      ? rsp_comb.shifted[63:0] : rsp_comb.input_magnitude;
    rsp_comb.tile_overflow = req_i.tile_range_error ||
      (req_i.tile_amount != 4'd0 && rsp_comb.shifted[79:64] != 16'd0);

    if (PREPARED_FINAL)
      rsp_comb.final_overflow = req_i.tile_range_error ||
        (rsp_comb.shifted[79:64] != {16{rsp_comb.shifted[63]}});
    else
      rsp_comb.final_overflow = row_shift_oob ||
        (rsp_comb.shifted[79:64] != {16{rsp_comb.shifted[63]}});

    rsp_comb.final_value = rsp_comb.shifted[63:0];

    exponent = $signed({3'd0, req_i.output_shift}) -
               $signed({3'd0, req_i.global_shift}) -
               $signed({3'd0, req_i.activation_shift});
    rsp_comb.output_exponent = exponent;
    rsp_comb.output_scale    = 32'd0;
    if (exponent >= -11'sd126 && exponent <= 11'sd127)
      rsp_comb.output_scale[30:23] = exponent[7:0] + 8'd127;
  end
endmodule
