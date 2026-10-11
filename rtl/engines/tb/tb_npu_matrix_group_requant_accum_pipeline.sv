`timescale 1ns/1ps
module tb_npu_matrix_group_requant_accum_pipeline;
  logic clk = 0, reset_n = 0, start = 0, first_group;
  logic [4:0] columns;
  logic [3:0] select_column, commit_column;
  logic signed [31:0] partial [0:15], activation_sum;
  logic signed [7:0] zero [0:15];
  logic [30:0] multiplier [0:15];
  logic [7:0] weight_shift [0:15], common_shift [0:15];
  logic signed [63:0] wide [0:15], expected [0:15];
  logic [7:0] expected_shift [0:15];
  logic expected_error [0:15];
  logic mul_start, mul_ready, mul_valid, mul_error;
  logic signed [63:0] mul_value, commit_value;
  logic [30:0] mul_multiplier;
  logic signed [94:0] mul_result;
  logic signed [79:0] shift_operand, shift_result;
  logic [3:0] shift_amount;
  logic commit_valid, done, error;
  logic [7:0] commit_shift;
  integer cycle = 0, commits = 0, last_issue = -1, cases = 0;
  logic check_interval = 0, check_outputs = 1;
  always #5 clk = ~clk;
  assign shift_result = shift_operand <<< shift_amount;
  npu_matrix_group_requant_scale_mul #(.PIPELINED(1)) mul (
    .clk_i(clk), .reset_n(reset_n), .start_i(mul_start), .narrow_i(1'b1),
    .value_i(mul_value), .multiplier_i(mul_multiplier), .ready_o(mul_ready),
    .result_valid_o(mul_valid), .result_o(mul_result), .overflow_o(mul_error)
  );
  npu_matrix_group_requant_accum_pipeline dut (
    .clk_i(clk), .reset_n(reset_n), .start_i(start), .columns_i(columns),
    .first_group_i(first_group), .select_column_o(select_column),
    .partial_i(partial[select_column]), .activation_sum_i(activation_sum),
    .weight_zero_i(zero[select_column]), .weight_multiplier_i(multiplier[select_column]),
    .weight_shift_i(weight_shift[select_column]), .common_shift_i(common_shift[select_column]),
    .wide_i(wide[select_column]), .mul_start_o(mul_start), .mul_ready_i(mul_ready),
    .mul_valid_i(mul_valid), .mul_overflow_i(mul_error), .mul_value_o(mul_value),
    .mul_multiplier_o(mul_multiplier), .mul_result_i(mul_result),
    .shift_operand_o(shift_operand), .shift_amount_o(shift_amount), .shift_result_i(shift_result),
    .commit_valid_o(commit_valid), .commit_column_o(commit_column),
    .commit_value_o(commit_value), .commit_shift_o(commit_shift), .done_o(done), .error_o(error)
  );
  always @(posedge clk) if (reset_n) begin
    cycle++;
    if (mul_start) begin
      if (check_interval && last_issue >= 0 && cycle-last_issue != 3)
        $fatal(1,"issue interval=%0d expected=3",cycle-last_issue);
      last_issue = cycle;
    end
    if (commit_valid && check_outputs) begin
      if (commit_column != commits || expected_error[commit_column] ||
          commit_value !== expected[commit_column] || commit_shift !== expected_shift[commit_column])
        $fatal(1,"commit=%0d column=%0d value=%h expected=%h shift=%0d/%0d err=%b",
          commits,commit_column,commit_value,expected[commit_column],commit_shift,
          expected_shift[commit_column],expected_error[commit_column]);
      commits++;
    end
  end
  task automatic reference_column(input integer col);
    logic signed [32:0] corrected;
    logic signed [94:0] product;
    logic signed [79:0] old_aligned, product_aligned;
    logic signed [64:0] sum;
    integer old_amount, product_amount;
    begin
      corrected = $signed(partial[col]) - ($signed(zero[col])*$signed(activation_sum));
      product = corrected * $signed({1'b0,multiplier[col]});
      old_amount = !first_group && weight_shift[col] > common_shift[col]
          ? integer'(weight_shift[col])-integer'(common_shift[col]) : 0;
      product_amount = !first_group && common_shift[col] > weight_shift[col]
          ? integer'(common_shift[col])-integer'(weight_shift[col]) : 0;
      old_aligned = first_group ? 80'sd0 : {{16{wide[col][63]}},wide[col]};
      if (old_amount <= 15) old_aligned = old_aligned <<< old_amount;
      product_aligned = {{16{product[63]}},product[63:0]};
      if (product_amount <= 15) product_aligned = product_aligned <<< product_amount;
      sum = $signed({old_aligned[63],old_aligned[63:0]}) +
            $signed({product_aligned[63],product_aligned[63:0]});
      expected[col] = sum[63:0];
      expected_shift[col] = first_group || weight_shift[col] > common_shift[col]
          ? weight_shift[col] : common_shift[col];
      expected_error[col] = !multiplier[col][30] || multiplier[col][6:0] != 0 ||
          corrected[32] != corrected[31] || old_amount > 15 || product_amount > 15 ||
          product[94:64] != {31{product[63]}} ||
          old_aligned[79:64] != {16{old_aligned[63]}} ||
          product_aligned[79:64] != {16{product_aligned[63]}} || sum[64] != sum[63];
    end
  endtask
  task automatic run_case;
    integer timeout, start_cycle;
    logic any_error;
    begin
      any_error = 0;
      for (integer col=0; col<columns; col++) begin
        reference_column(col); any_error |= expected_error[col];
      end
      commits = 0; last_issue = -1; check_interval = !any_error; check_outputs = 1;
      start_cycle = cycle;
      @(negedge clk); start = 1;
      @(negedge clk); start = 0;
      timeout = 0;
      while (!done && timeout < 200) begin @(negedge clk); timeout++; end
      if (!done || error != any_error || (!any_error && commits != columns))
        $fatal(1,"done=%b error=%b expected_error=%b commits=%0d columns=%0d",
          done,error,any_error,commits,columns);
      if (!any_error && cycle-start_cycle > 3*integer'(columns)+14)
        $fatal(1,"batch cycle=%0d columns=%0d",cycle-start_cycle,columns);
      cases++;
      @(negedge clk);
    end
  endtask
  initial begin
    columns = 16; first_group = 1; activation_sum = 0;
    repeat (4) @(negedge clk); reset_n = 1;
    for (integer trial=0; trial<4096; trial++) begin
      columns = 5'(1+(trial%16)); first_group = (trial%3)==0;
      activation_sum = 32'($urandom_range(0,32000))-16000;
      for (integer col=0; col<16; col++) begin
        partial[col] = 32'($urandom_range(0,1000000))-500000;
        zero[col] = 8'($urandom_range(0,15));
        multiplier[col] = 31'h4000_0000|($urandom & 31'h3fff_ff80);
        weight_shift[col] = 8'($urandom_range(32,42));
        common_shift[col] = 8'($urandom_range(32,42));
        wide[col] = $signed({16'd0,16'($urandom),$urandom}) >>> 5;
        if (col%2) wide[col] = -wide[col];
      end
      if (trial < 6) begin
        columns = 16; first_group = 0; activation_sum = -16000;
        case (trial)
          0: multiplier[7] = 31'h4000_0001;
          1: multiplier[7] = 31'h3000_0000;
          2: begin weight_shift[7] = 80; common_shift[7] = 32; end
          3: begin wide[7] = 64'sh7fff_ffff_ffff_ffff; weight_shift[7] = 42; common_shift[7] = 32; end
          4: begin partial[7] = 32'sh7fff_ffff; zero[7] = 15; end
          5: begin partial[7] = 32'sh7fff_ffff; zero[7] = 0; multiplier[7] = 31'h7fff_ff80;
                   wide[7] = 64'sh7fff_ffff_ffff_ffff; weight_shift[7] = 32; common_shift[7] = 32; end
        endcase
      end
      run_case();
    end
    /* Reset both resources with accepted work still in flight, then prove a
     * fresh legal batch cannot inherit a stale product or FIFO tag. */
    check_outputs = 0; check_interval = 0;
    @(negedge clk); start = 1;
    @(negedge clk); start = 0;
    repeat (5) @(negedge clk);
    reset_n = 0;
    repeat (3) @(negedge clk); reset_n = 1;
    for (integer col=0; col<16; col++) begin
      partial[col] = col-8; zero[col] = 0; multiplier[col] = 31'h4000_0000;
      weight_shift[col] = 32; common_shift[col] = 32; wide[col] = 0;
    end
    first_group = 1; columns = 16;
    run_case();
    $display("GROUP_REQUANT_ACCUM_PIPELINE_PASS cases=%0d II=3",cases);
    $finish;
  end
endmodule
