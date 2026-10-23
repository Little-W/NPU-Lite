// 保持原六拍 Q31 数值次序和 QMUL 17-bit 中心值范围，不增加算术lane。
module npu_complex_quant_pair_pipeline(
  input logic clk_i,reset_n,enable_i,valid_i,qmul_i,
  input npu_complex_quant_pair_pkg::quant_pair_req_t req_i[0:1],
  output logic valid_o,
  output npu_complex_quant_pair_pkg::quant_pair_rsp_t rsp_o[0:1]
);
  logic q31_input_valid_q, q31_mul_valid_q, q31_s0_valid_q;
  logic q31_s1_valid_q;
  logic q31_s2_valid_q, q31_rsp_valid_q;
  // 保留QMUL乘法前后FF，避免DSP内部短保持路径；Q31时序/舍入顺序不变。
  (* dont_touch="true" *) logic signed [31:0] q31_input_value_q [0:1];
  logic [4:0] q31_input_left_shift_q [0:1];
  // 路由和 qparams 校验限制 QMUL 为 INT8/INT16：INT8 中心值范围 [-256,255]，
  // INT16 的零点必须为零。17 位精确覆盖两者，低 32 位乘积合同保持不变。
  (* dont_touch="true" *) logic signed [16:0] q31_input_center1_q [0:1];
  logic signed [31:0] q31_input_multiplier_q [0:1];
  logic signed [5:0] q31_input_shift_q [0:1];
  logic [9:0] q31_input_tag_q [0:1];
  (* dont_touch="true" *) logic signed [31:0] q31_mul_value_q [0:1];
  logic signed [31:0] q31_mul_multiplier_q [0:1];
  logic signed [5:0] q31_mul_shift_q [0:1];
  logic [9:0] q31_mul_tag_q [0:1];
  logic q31_s1_saturate_q [0:1];
  logic signed [31:0] q31_s0_value_q [0:1];
  logic signed [31:0] q31_s0_multiplier_q [0:1];
  logic [4:0] q31_s0_exponent_q [0:1];
  logic [4:0] q31_s1_exponent_q [0:1];
  logic [4:0] q31_s2_exponent_q [0:1];
  logic [9:0] q31_s0_tag_q [0:1];
  logic [9:0] q31_s1_tag_q [0:1];
  logic [9:0] q31_s2_tag_q [0:1];
  logic [9:0] q31_rsp_tag_q [0:1];
  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [62:0] q31_product_q [0:1];
  /* verilator lint_on UNUSEDSIGNAL */
  logic signed [31:0] q31_high_q [0:1];
  logic signed [31:0] q31_rsp_result_q [0:1];

  function automatic logic signed [31:0] round_divide_by_pot(
    input logic signed [31:0] value,
    input logic [4:0] exponent
  );
    logic signed [31:0] quotient;
    logic [31:0] remainder_mask;
    logic [31:0] remainder;
    logic [31:0] threshold;
    logic increment;
    begin
      quotient = value >>> exponent;
      remainder_mask = (32'd1 << exponent) - 32'd1;
      remainder = $unsigned(value) & remainder_mask;
      threshold = (remainder_mask >> 1) + {31'd0, value[31]};
      increment = remainder > threshold;
      round_divide_by_pot = quotient + $signed({31'd0, increment});
    end
  endfunction

  logic signed [31:0] q31_high_next [0:1];
  logic signed [31:0] q31_input_product [0:1];
  logic signed [31:0] q31_mul_value_next [0:1];
  always_comb begin
    for (int lane = 0; lane < 2; lane++) begin
      q31_high_next[lane] = q31_s1_saturate_q[lane]
          ? 32'sh7fff_ffff
          : $signed(q31_product_q[lane][62:31]) +
            $signed({31'd0, q31_product_q[lane][30]});
      q31_input_product[lane] =
          $signed(q31_input_value_q[lane][16:0]) * q31_input_center1_q[lane];
      q31_mul_value_next[lane] = q31_mul_shift_q[lane] > 0
          ? q31_mul_value_q[lane] <<< q31_mul_shift_q[lane][4:0]
          : q31_mul_value_q[lane];
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      q31_input_valid_q <= 1'b0;
      q31_mul_valid_q <= 1'b0;
      q31_s0_valid_q <= 1'b0;
      q31_s1_valid_q <= 1'b0;
      q31_s2_valid_q <= 1'b0;
      q31_rsp_valid_q <= 1'b0;
      for (int lane = 0; lane < 2; lane++) begin
        q31_input_value_q[lane] <= 32'sd0;
        q31_input_left_shift_q[lane] <= 5'd0;
        q31_input_center1_q[lane] <= 17'sd0;
        q31_input_multiplier_q[lane] <= 32'sd0;
        q31_input_shift_q[lane] <= 6'sd0;
        q31_input_tag_q[lane] <= 10'd0;
        q31_mul_value_q[lane] <= 32'sd0;
        q31_mul_multiplier_q[lane] <= 32'sd0;
        q31_mul_shift_q[lane] <= 6'sd0;
        q31_mul_tag_q[lane] <= 10'd0;
        q31_s1_saturate_q[lane] <= 1'b0;
        q31_s0_value_q[lane] <= 32'sd0;
        q31_s0_multiplier_q[lane] <= 32'sd0;
        q31_s0_exponent_q[lane] <= 5'd0;
        q31_s1_exponent_q[lane] <= 5'd0;
        q31_s2_exponent_q[lane] <= 5'd0;
        q31_s0_tag_q[lane] <= 10'd0;
        q31_s1_tag_q[lane] <= 10'd0;
        q31_s2_tag_q[lane] <= 10'd0;
        q31_rsp_tag_q[lane] <= 10'd0;
        q31_product_q[lane] <= 63'sd0;
        q31_high_q[lane] <= 32'sd0;
        q31_rsp_result_q[lane] <= 32'sd0;
      end
    end else if (!enable_i) begin
      q31_input_valid_q <= 1'b0;
      q31_mul_valid_q <= 1'b0;
      q31_s0_valid_q <= 1'b0;
      q31_s1_valid_q <= 1'b0;
      q31_s2_valid_q <= 1'b0;
      q31_rsp_valid_q <= 1'b0;
    end else begin
      q31_input_valid_q <= valid_i;
      q31_mul_valid_q <= q31_input_valid_q;
      q31_s0_valid_q <= q31_mul_valid_q;
      q31_s1_valid_q <= q31_s0_valid_q;
      q31_s2_valid_q <= q31_s1_valid_q;
      q31_rsp_valid_q <= q31_s2_valid_q;
      for (int lane = 0; lane < 2; lane++) begin
        if (valid_i) begin
          q31_input_value_q[lane] <= req_i[lane].value;
          q31_input_left_shift_q[lane] <=
              req_i[lane].left_shift;
          q31_input_center1_q[lane] <=
              req_i[lane].center1;
          q31_input_multiplier_q[lane] <= req_i[lane].multiplier;
          q31_input_shift_q[lane] <= req_i[lane].shift;
          q31_input_tag_q[lane] <= req_i[lane].tag;
        end
        if (q31_input_valid_q) begin
          // QMUL 乘积与 QADD/REQUANT 输入在同一指令内互斥，共用一个载荷寄存级。
          q31_mul_value_q[lane] <= qmul_i ? q31_input_product[lane] :
              (q31_input_left_shift_q[lane] != 0
                ? q31_input_value_q[lane] <<< q31_input_left_shift_q[lane]
                : q31_input_value_q[lane]);
          q31_mul_multiplier_q[lane] <= q31_input_multiplier_q[lane];
          q31_mul_shift_q[lane] <= q31_input_shift_q[lane];
          q31_mul_tag_q[lane] <= q31_input_tag_q[lane];
        end
        if (q31_mul_valid_q) begin
          q31_s0_value_q[lane] <= q31_mul_value_next[lane];
          q31_s0_multiplier_q[lane] <= q31_mul_multiplier_q[lane];
          q31_s0_exponent_q[lane] <= q31_mul_shift_q[lane] > 0
              ? 5'd0 : 5'(-q31_mul_shift_q[lane]);
          q31_s0_tag_q[lane] <= q31_mul_tag_q[lane];
        end
        if (q31_s0_valid_q) begin
          q31_product_q[lane] <=
              63'($signed(q31_s0_value_q[lane]) *
                  $signed(q31_s0_multiplier_q[lane]));
          q31_s1_saturate_q[lane] <=
              q31_s0_value_q[lane] == 32'sh8000_0000 &&
              q31_s0_multiplier_q[lane] == 32'sh8000_0000;
          q31_s1_exponent_q[lane] <= q31_s0_exponent_q[lane];
          q31_s1_tag_q[lane] <= q31_s0_tag_q[lane];
        end
        if (q31_s1_valid_q) begin
          q31_high_q[lane] <= q31_high_next[lane];
          q31_s2_exponent_q[lane] <= q31_s1_exponent_q[lane];
          q31_s2_tag_q[lane] <= q31_s1_tag_q[lane];
        end
        if (q31_s2_valid_q) begin
          q31_rsp_result_q[lane] <= round_divide_by_pot(
              q31_high_q[lane], q31_s2_exponent_q[lane]);
          q31_rsp_tag_q[lane] <= q31_s2_tag_q[lane];
        end
      end
    end
  end

  assign valid_o=q31_rsp_valid_q;
  for(genvar lane=0;lane<2;lane++)begin:g_rsp
    assign rsp_o[lane].value=q31_rsp_result_q[lane];
    assign rsp_o[lane].tag=q31_rsp_tag_q[lane];
  end
endmodule
