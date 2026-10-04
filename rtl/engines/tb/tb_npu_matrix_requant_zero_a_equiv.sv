module tb_npu_matrix_requant_zero_a_equiv;
  localparam int LANES = 16;
  logic clk = 1'b0;
  logic reset_n = 1'b0;
  logic flush = 1'b0;
  logic valid_i = 1'b0;
  logic signed [LANES*32-1:0] accumulator = '0;
  logic signed [LANES*32-1:0] activation_sum = '0;
  logic signed [LANES*16-1:0] weight_sum = '0;
  logic signed [LANES*8-1:0] weight_zero_point = '0;
  logic signed [LANES*32-1:0] prior_result = '0;
  logic [LANES*32-1:0] multiplier = '0;
  logic [LANES*6-1:0] shift = '0;
  logic signed [31:0] input_zero_point = 0;
  logic [12:0] group_size = 13'd128;
  logic signed [31:0] output_zero_point = 0;
  logic signed [31:0] activation_min = -32'sd32768;
  logic signed [31:0] activation_max = 32'sd32767;
  logic generic_valid, specialized_valid, q31_valid;
  logic signed [LANES*32-1:0] generic_result, specialized_result, q31_result;
  integer accepted = 0;
  integer returned = 0;
  logic signed [20:0] random_activation_sum;

  npu_matrix_requant_pipeline #(
    .LANES(LANES), .ACTIVATION_SUM_BITS(21)
  ) u_generic (
    .clk_i(clk), .reset_n(reset_n), .flush_i(flush), .valid_i(valid_i),
    .accumulator_i(accumulator), .activation_sum_i(activation_sum),
    .weight_sum_i(weight_sum), .weight_zero_point_i(weight_zero_point),
    .prior_result_i(prior_result), .multiplier_i(multiplier), .shift_i(shift),
    .input_zero_point_i(input_zero_point), .group_size_i(group_size),
    .output_zero_point_i(output_zero_point), .activation_min_i(activation_min),
    .activation_max_i(activation_max), .valid_o(generic_valid),
    .result_o(generic_result)
  );

  npu_matrix_requant_pipeline #(
    .LANES(LANES), .ACTIVATION_SUM_BITS(21),
    .ASSUME_ZERO_INPUT_ZERO_POINT(1'b1), .ASSUME_Q31_LOW7_ZERO(1'b1)
  ) u_specialized (
    .clk_i(clk), .reset_n(reset_n), .flush_i(flush), .valid_i(valid_i),
    .accumulator_i(accumulator), .activation_sum_i(activation_sum),
    .weight_sum_i(weight_sum), .weight_zero_point_i(weight_zero_point),
    .prior_result_i(prior_result), .multiplier_i(multiplier), .shift_i(shift),
    .input_zero_point_i(input_zero_point), .group_size_i(group_size),
    .output_zero_point_i(output_zero_point), .activation_min_i(activation_min),
    .activation_max_i(activation_max), .valid_o(q31_valid),
    .result_o(q31_result)
  );

  npu_matrix_requant_pipeline #(
    .LANES(LANES), .ACTIVATION_SUM_BITS(21),
    .ASSUME_ZERO_INPUT_ZERO_POINT(1'b1)
  ) u_zero_a_generic_product (
    .clk_i(clk), .reset_n(reset_n), .flush_i(flush), .valid_i(valid_i),
    .accumulator_i(accumulator), .activation_sum_i(activation_sum),
    .weight_sum_i(weight_sum), .weight_zero_point_i(weight_zero_point),
    .prior_result_i(prior_result), .multiplier_i(multiplier), .shift_i(shift),
    .input_zero_point_i(input_zero_point), .group_size_i(group_size),
    .output_zero_point_i(output_zero_point), .activation_min_i(activation_min),
    .activation_max_i(activation_max), .valid_o(specialized_valid),
    .result_o(specialized_result)
  );

  always #5 clk = ~clk;

  always @(negedge clk) begin
    if (generic_valid !== specialized_valid)
      $fatal(1, "specialized MQR1 valid timing diverged");
    if (generic_valid !== q31_valid)
      $fatal(1, "Q31-specialized MQR1 valid timing diverged");
    if (generic_valid) begin
      if (generic_result !== specialized_result)
        $fatal(1, "symmetric-A8 result mismatch at response %0d lane0 generic=%0d specialized=%0d",
          returned, $signed(generic_result[31:0]), $signed(specialized_result[31:0]));
      if (generic_result !== q31_result)
        $fatal(1, "Q31-specialized MQR1 result mismatch at response %0d", returned);
      returned <= returned + 1;
    end
  end

  initial begin
    repeat (3) @(posedge clk);
    reset_n <= 1'b1;
    for (integer cycle = 0; cycle < 600; cycle++) begin
      @(negedge clk);
      valid_i = (cycle < 400);
      if (valid_i) begin
        for (integer lane = 0; lane < LANES; lane++) begin
          accumulator[lane*32 +: 32] = $random;
          random_activation_sum = $random;
          activation_sum[lane*32 +: 32] = {
            {11{random_activation_sum[20]}}, random_activation_sum
          };
          weight_sum[lane*16 +: 16] = $random;
          weight_zero_point[lane*8 +: 8] = $random;
          prior_result[lane*32 +: 32] = $random;
          multiplier[lane*32 +: 32] =
            32'h4000_0000 | (($random & 32'h007f_ffff) << 7);
          shift[lane*6 +: 6] = 6'((cycle % 63) + 1);
        end
        output_zero_point = $random;
        activation_min = -32'sd32768;
        activation_max = 32'sd32767;
        accepted = accepted + 1;
      end
    end
    @(negedge clk);
    valid_i = 1'b0;
    repeat (10) @(negedge clk);
    if (returned != accepted)
      $fatal(1, "response count mismatch accepted=%0d returned=%0d", accepted, returned);
    $display("PASS symmetric-A8 MQR1 equivalence cycles=%0d vectors=%0d", 400, returned);
    $finish;
  end
endmodule
