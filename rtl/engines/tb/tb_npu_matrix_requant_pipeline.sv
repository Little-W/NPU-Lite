module tb_npu_matrix_requant_pipeline;
  localparam int LANES = 32;
  logic clk;
  logic reset_n;
  logic flush;
  logic valid_i;
  logic signed [LANES*32-1:0] accumulator;
  logic signed [LANES*32-1:0] activation_sum;
  logic signed [LANES*16-1:0] weight_sum;
  logic signed [LANES*8-1:0] weight_zero_point;
  logic signed [LANES*32-1:0] prior_result;
  logic [LANES*32-1:0] multiplier;
  logic [LANES*6-1:0] shift;
  logic signed [31:0] input_zero_point;
  logic [12:0] group_size;
  logic signed [31:0] output_zero_point;
  logic signed [31:0] activation_min;
  logic signed [31:0] activation_max;
  logic valid_o;
  logic signed [LANES*32-1:0] result;
  logic zero_a_valid_o;
  logic signed [LANES*32-1:0] zero_a_result;
  integer responses;
  integer zero_a_responses;

  npu_matrix_requant_pipeline #(.LANES(LANES)) dut (
    .clk_i(clk), .reset_n(reset_n), .flush_i(flush), .valid_i(valid_i),
    .accumulator_i(accumulator), .activation_sum_i(activation_sum),
    .weight_sum_i(weight_sum), .weight_zero_point_i(weight_zero_point),
    .prior_result_i(prior_result),
    .multiplier_i(multiplier), .shift_i(shift),
    .input_zero_point_i(input_zero_point), .group_size_i(group_size),
    .output_zero_point_i(output_zero_point),
    .activation_min_i(activation_min), .activation_max_i(activation_max),
    .valid_o(valid_o), .result_o(result)
  );

  npu_matrix_requant_pipeline #(
    .LANES(LANES), .ASSUME_ZERO_INPUT_ZERO_POINT(1'b1)
  ) dut_zero_a (
    .clk_i(clk), .reset_n(reset_n), .flush_i(flush),
    .valid_i(valid_i && input_zero_point == 0),
    .accumulator_i(accumulator), .activation_sum_i(activation_sum),
    .weight_sum_i(weight_sum), .weight_zero_point_i(weight_zero_point),
    .prior_result_i(prior_result), .multiplier_i(multiplier), .shift_i(shift),
    .input_zero_point_i(input_zero_point), .group_size_i(group_size),
    .output_zero_point_i(output_zero_point),
    .activation_min_i(activation_min), .activation_max_i(activation_max),
    .valid_o(zero_a_valid_o), .result_o(zero_a_result)
  );

  always #5 clk = ~clk;

  task automatic drive(input integer bias, input integer input_zp);
    begin
      for (integer lane = 0; lane < LANES; lane++) begin
        accumulator[lane*32 +: 32] = 1000 + lane + bias;
        activation_sum[lane*32 +: 32] = 20;
        weight_sum[lane*16 +: 16] = 10;
        weight_zero_point[lane*8 +: 8] = -2;
        prior_result[lane*32 +: 32] = 0;
        multiplier[lane*32 +: 32] = 32'd67108864;
        shift[lane*6 +: 6] = 6'd30;
      end
      input_zero_point = input_zp;
      group_size = 13'd8;
      output_zero_point = 5;
      activation_min = -128;
      activation_max = 127;
      valid_i = 1'b1;
      @(posedge clk);
      #1;
      valid_i = 1'b0;
    end
  endtask

  initial begin
    clk = 0;
    reset_n = 0;
    flush = 0;
    valid_i = 0;
    accumulator = '0;
    activation_sum = '0;
    weight_sum = '0;
    weight_zero_point = '0;
    prior_result = '0;
    multiplier = '0;
    shift = '0;
    input_zero_point = 0;
    group_size = 0;
    output_zero_point = 0;
    activation_min = -128;
    activation_max = 127;
    responses = 0;
    zero_a_responses = 0;
    repeat (3) @(posedge clk);
    reset_n = 1;
    @(negedge clk);
    drive(0, -3);
    drive(40, -3);
    drive(80, 0);
    while (responses != 3 || zero_a_responses != 1) @(posedge clk);
    $display("PASS npu_matrix_requant_pipeline generic=%0d symmetric=%0d",
             responses, zero_a_responses);
    $finish;
  end

  always @(negedge clk) begin
    if (valid_o) begin
      /* Lane 0 corrected values are 1118 and 1158.  A 1/16 multiplier with
       * RNE gives 70/72, then the output zero point produces 75/77. */
      if (responses < 2 &&
          $signed(result[31:0]) != (responses == 0 ? 75 : 77))
        $fatal(1, "lane 0 mismatch: got=%0d response=%0d",
               $signed(result[31:0]), responses);
      if (responses < 2 &&
          $signed(result[31*32 +: 32]) != (responses == 0 ? 77 : 79))
        $fatal(1, "lane 31 rounding mismatch: %0d",
               $signed(result[31*32 +: 32]));
      responses <= responses + 1;
    end
    if (zero_a_valid_o) begin
      if (!valid_o || zero_a_result !== result)
        $fatal(1, "symmetric-A8 specialization differs from general path");
      zero_a_responses <= zero_a_responses + 1;
    end
  end
endmodule
