`timescale 1ns/1ps
module tb_npu_group_requant_accum_pipeline;
  logic clk=0;
  always #2.5 clk=~clk;
  logic reset_n=0, start=0, first_group=0, stall=0, bad_shift=0;
  logic [4:0] columns=16;
  logic [3:0] column, commit_column;
  logic signed [31:0] partial_value, activation_sum;
  logic signed [7:0] zero_point;
  logic [30:0] multiplier;
  logic [7:0] weight_shift, common_shift;
  logic signed [63:0] wide_value, mul_value, commit_value;
  logic mul_start, mul_ready, real_ready, mul_valid, mul_overflow;
  logic [30:0] mul_multiplier;
  logic signed [94:0] mul_result;
  logic signed [79:0] shift_operand, shift_result;
  logic [3:0] shift_amount;
  logic [7:0] commit_shift;
  logic commit_valid, released, done, error_flag;
  integer cycle=0, issued=0, committed=0, previous_issue=-1, first_cycle=0;
  logic checking=0;
  logic poison_sources=0;
  integer captured=0,release_cycle=0,issue_cycle=0;
  longint signed expected_value;
  integer expected_shift, wshift, cshift;

  // released 后立即用非法/不同输入覆盖源端，验证后续计算仅消费已捕获寄存器。
  assign partial_value=poison_sources ? 32'sh7fffffff : 32'(integer'(column)*19-151);
  assign activation_sum=poison_sources ? -32'sd123456 : 32'(integer'(column)*3-17);
  assign zero_point=poison_sources ? 8'sd127 : 8'(integer'(column)%7-3);
  assign multiplier=poison_sources ? 31'h40000001 : 31'h40000000;
  assign weight_shift=(bad_shift || poison_sources) ? 8'd60 : 8'(40+integer'(column)%4);
  assign common_shift=poison_sources ? 8'd1 : 8'(40+integer'(column)%3);
  assign wide_value=poison_sources ? -64'sd98765 : 64'(integer'(column)*37-233);
  assign mul_ready=real_ready && (!stall || cycle%5 != 1);
  assign shift_result=shift_operand <<< shift_amount;

  npu_matrix_group_requant_accum_pipeline dut (
    .clk_i(clk), .reset_n(reset_n), .start_i(start), .columns_i(columns),
    .first_group_i(first_group), .select_column_o(column),
    .partial_i(partial_value), .activation_sum_i(activation_sum),
    .weight_zero_i(zero_point), .weight_multiplier_i(multiplier),
    .weight_shift_i(weight_shift), .common_shift_i(common_shift), .wide_i(wide_value),
    .mul_start_o(mul_start), .mul_ready_i(mul_ready), .mul_valid_i(mul_valid),
    .mul_overflow_i(mul_overflow), .mul_value_o(mul_value),
    .mul_multiplier_o(mul_multiplier), .mul_result_i(mul_result),
    .shift_operand_o(shift_operand), .shift_amount_o(shift_amount),
    .shift_result_i(shift_result), .commit_valid_o(commit_valid),
    .commit_column_o(commit_column), .commit_value_o(commit_value),
    .commit_shift_o(commit_shift), .released_o(released), .done_o(done), .error_o(error_flag)
  );
  npu_matrix_group_requant_scale_mul #(.PIPELINED(1'b1)) multiplier_dut (
    .clk_i(clk), .reset_n(reset_n), .start_i(mul_start), .narrow_i(1'b1),
    .value_i(mul_value), .multiplier_i(mul_multiplier), .ready_o(real_ready),
    .result_valid_o(mul_valid), .result_o(mul_result), .overflow_o(mul_overflow)
  );
  always @(posedge clk) begin
    cycle=cycle+1;
    if (checking) begin
      if (dut.capture_fire) captured=captured+1;
      if (mul_start) begin
        if (!stall && issued>0 && cycle != previous_issue+1)
          $fatal(1,"unexpected issue bubble: %0d after %0d",cycle,previous_issue);
        previous_issue=cycle;
        issued=issued+1;
        if(issued==integer'(columns))issue_cycle=cycle;
      end
      if (released && captured != integer'(columns))
        $fatal(1,"profile released before all inputs captured");
      if (released && release_cycle==0)release_cycle=cycle;
      if (commit_valid) begin
        if (integer'(commit_column) != committed) $fatal(1,"column tag mismatch");
        wshift=40+committed%4;
        cshift=40+committed%3;
        expected_shift=first_group || wshift>cshift ? wshift : cshift;
        expected_value=64'(committed*19-151)-64'(committed%7-3)*64'(committed*3-17);
        expected_value=expected_value*64'sh40000000;
        expected_value=expected_value <<< (expected_shift-wshift);
        if (!first_group) expected_value=expected_value+
            ((64'(committed*37-233)) <<< (expected_shift-cshift));
        if (commit_value !== expected_value || integer'(commit_shift) != expected_shift)
          $fatal(1,"column %0d actual %0d/%0d expected %0d/%0d",
            committed,commit_value,commit_shift,expected_value,expected_shift);
        committed=committed+1;
      end
    end
  end
  task automatic run_case(input bit first, input bit stalls, input integer count);
    @(negedge clk);
    first_group=first; stall=stalls; columns=5'(count);
    issued=0; committed=0; captured=0; poison_sources=0;
    release_cycle=0;issue_cycle=0;
    previous_issue=-1; checking=1; first_cycle=cycle;
    start=1;
    @(negedge clk); start=0;
    while (!done && cycle-first_cycle<150) begin
      if(released)poison_sources=1;
      @(negedge clk);
    end
    if (!done || error_flag || committed != count || issued != count)
      $fatal(1,"incomplete group done=%b error=%b issued=%0d committed=%0d",done,error_flag,issued,committed);
    if(release_cycle==0 || release_cycle>=issue_cycle)
      $fatal(1,"profile release must precede final multiply issue release=%0d issue=%0d",release_cycle,issue_cycle);
    $display("GROUP_SCALE_PIPELINE first=%0d stalls=%0d columns=%0d cycles=%0d",first,stalls,count,cycle-first_cycle);
    checking=0;poison_sources=0;
    repeat (3) @(negedge clk);
  endtask
  initial begin
    repeat (3) @(negedge clk); reset_n=1;
    run_case(1,0,16);
    run_case(0,0,16);
    run_case(0,1,16);
    run_case(1,1,1);
    run_case(0,0,7);
    @(negedge clk); bad_shift=1; first_group=0; columns=1; start=1;
    @(negedge clk); start=0; first_cycle=cycle;
    while (!done && cycle-first_cycle<100) begin
      if (commit_valid) $fatal(1,"overflowing alignment must not commit");
      @(negedge clk);
    end
    if (!done || !error_flag) $fatal(1,"alignment error did not drain");
    $display("PASS: II=1 group scale, tags, stalls, signed alignment and error drain");
    $finish;
  end
endmodule
