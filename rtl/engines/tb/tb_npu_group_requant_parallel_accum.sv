`timescale 1ns/1ps
module tb_npu_group_requant_parallel_accum #(parameter int unsigned LANES=4);
  logic clk=0;
  always #2.5 clk=~clk;
  logic reset_n=0,start=0,first_group=1,stall=0;
  logic [4:0] columns;
  logic signed [0:15][31:0] partials;
  logic signed [31:0] activation_sum;
  logic signed [7:0] zeros [0:15];
  logic [30:0] multipliers [0:15];
  logic [7:0] shifts [0:15];
  logic [0:15][7:0] common_shifts;
  logic signed [63:0] wide [0:15];
  logic mul_start,mul_ready,real_ready,mul_valid,mul_error;
  logic signed [63:0] mul_value;
  logic [30:0] mul_multiplier;
  logic signed [94:0] mul_result;
  logic [LANES-1:0] commit;
  logic [0:LANES-1][3:0] commit_column;
  logic signed [0:LANES-1][63:0] commit_value;
  logic [0:LANES-1][7:0] commit_shift;
  logic released,done,error_flag;
  integer cycle=0;
  always @(posedge clk) cycle<=cycle+1;
  assign mul_ready=real_ready && (!stall || cycle%5!=1);
  npu_matrix_group_requant_scale_mul #(.PIPELINED(1)) u_shared (
    .clk_i(clk),.reset_n,.start_i(mul_start),.narrow_i(1'b1),.value_i(mul_value),
    .multiplier_i(mul_multiplier),.ready_o(real_ready),.result_valid_o(mul_valid),
    .result_o(mul_result),.overflow_o(mul_error));
  npu_matrix_group_requant_parallel_accum #(.LANES(LANES)) dut (
    .clk_i(clk),.reset_n,.start_i(start),.columns_i(columns),.first_group_i(first_group),
    .partial_i(partials),.activation_sum_i(activation_sum),.weight_zero_i(zeros),
    .weight_multiplier_i(multipliers),.weight_shift_i(shifts),.common_shift_i(common_shifts),
    .wide_i(wide),.mul_start_o(mul_start),.mul_ready_i(mul_ready),.mul_valid_i(mul_valid),
    .mul_overflow_i(mul_error),.mul_value_o(mul_value),.mul_multiplier_o(mul_multiplier),
    .mul_result_i(mul_result),.commit_valid_o(commit),.commit_column_o(commit_column),
    .commit_value_o(commit_value),.commit_shift_o(commit_shift),.released_o(released),
    .done_o(done),.error_o(error_flag));

  // 同输入旧单路实现作周期对照；数值判据另外由 64 位整数公式独立生成。
  logic [3:0] ref_select,ref_column;
  logic ref_mul_start,ref_mul_ready,ref_real_ready,ref_mul_valid,ref_mul_error;
  logic signed [63:0] ref_mul_value,ref_value;
  logic [30:0] ref_multiplier;
  logic signed [94:0] ref_mul_result;
  logic signed [79:0] ref_operand,ref_shifted;
  logic [3:0] ref_amount;
  logic ref_commit,ref_released,ref_done,ref_error;
  logic [7:0] ref_shift;
  assign ref_shifted=ref_operand <<< ref_amount;
  assign ref_mul_ready=ref_real_ready && (!stall || cycle%5!=1);
  npu_matrix_group_requant_scale_mul #(.PIPELINED(1)) u_ref_mul (
    .clk_i(clk),.reset_n,.start_i(ref_mul_start),.narrow_i(1'b1),.value_i(ref_mul_value),
    .multiplier_i(ref_multiplier),.ready_o(ref_real_ready),.result_valid_o(ref_mul_valid),
    .result_o(ref_mul_result),.overflow_o(ref_mul_error));
  npu_matrix_group_requant_accum_pipeline reference_pipeline (
    .clk_i(clk),.reset_n,.start_i(start),.columns_i(columns),.first_group_i(first_group),
    .select_column_o(ref_select),.partial_i(partials[ref_select]),.activation_sum_i(activation_sum),
    .weight_zero_i(zeros[ref_select]),.weight_multiplier_i(multipliers[ref_select]),
    .weight_shift_i(shifts[ref_select]),.common_shift_i(common_shifts[ref_select]),.wide_i(wide[ref_select]),
    .mul_start_o(ref_mul_start),.mul_ready_i(ref_mul_ready),.mul_valid_i(ref_mul_valid),
    .mul_overflow_i(ref_mul_error),.mul_value_o(ref_mul_value),.mul_multiplier_o(ref_multiplier),
    .mul_result_i(ref_mul_result),.shift_operand_o(ref_operand),.shift_amount_o(ref_amount),
    .shift_result_i(ref_shifted),.commit_valid_o(ref_commit),.commit_column_o(ref_column),
    .commit_value_o(ref_value),.commit_shift_o(ref_shift),.released_o(ref_released),
    .done_o(ref_done),.error_o(ref_error));

  longint signed expected [0:15];
  integer expected_shift [0:15];
  integer total_new=0,total_old=0,group_cases=0;
  task automatic run_case(input integer count,input integer groups,input bit stalls);
    integer at,elapsed,new_cycles,old_cycles,c,shift;
    bit new_finished,old_finished;
    logic [15:0] seen,ref_seen;
    columns=5'(count);stall=stalls;
    for(c=0;c<16;c++) begin wide[c]=0; common_shifts[c]=0; end
    for(integer g=0;g<groups;g++) begin
      first_group=(g==0);activation_sum=32'(g*13-71);
      for(c=0;c<16;c++) begin
        partials[c]=32'((g*977+c*197)%17001-8500);
        zeros[c]=8'(c%13-6);
        multipliers[c]=31'h40000000+31'(c%7)*31'h00800000;
        shifts[c]=8'(36+(c+g)%9);
        expected_shift[c]=first_group || shifts[c]>common_shifts[c] ? int'(shifts[c]):int'(common_shifts[c]);
        shift=expected_shift[c]-int'(shifts[c]);
        expected[c]=((64'($signed(partials[c]))-64'($signed(zeros[c]))*64'($signed(activation_sum)))*
                    64'(multipliers[c])) <<< shift;
        if(!first_group) expected[c]=expected[c]+(wide[c] <<< (expected_shift[c]-int'(common_shifts[c])));
      end
      seen=0;ref_seen=0;new_finished=0;old_finished=0;elapsed=0;
      @(negedge clk);start=1;at=cycle;
      @(negedge clk);start=0;
      while(!(new_finished&&old_finished) && cycle-at<200) begin
        // 在上升沿前采样提交，匹配父控制器的写入时刻。
        for(integer lane=0;lane<LANES;lane++) if(commit[lane]) begin
          c=int'(commit_column[lane]);
          if(c>=count || seen[c]) $fatal(1,"duplicate/invalid column %0d",c);
          if(commit_value[lane]!==expected[c] || int'(commit_shift[lane])!=expected_shift[c])
            $fatal(1,"parallel mismatch group=%0d column=%0d actual=%0d expected=%0d",g,c,commit_value[lane],expected[c]);
          seen[c]=1;
        end
        if(ref_commit) begin
          c=int'(ref_column);
          if(ref_value!==expected[c] || int'(ref_shift)!=expected_shift[c]) $fatal(1,"reference mismatch");
          ref_seen[c]=1;
        end
        if(done && !new_finished) begin new_finished=1;new_cycles=cycle-at; end
        if(ref_done && !old_finished) begin old_finished=1;old_cycles=cycle-at; end
        @(negedge clk);
      end
      if(!new_finished || !old_finished || error_flag || ref_error ||
         seen !== (16'hffff >> (16-count)) || ref_seen!==seen)
        $fatal(1,"incomplete group columns=%0d group=%0d seen=%h ref=%h done=%b/%b error=%b/%b",count,g,seen,ref_seen,new_finished,old_finished,error_flag,ref_error);
      total_new+=new_cycles;total_old+=old_cycles;group_cases++;
      if(count==16 && g==0) $display("PARALLEL_ACCUM columns=16 stalls=%0d new_cycles=%0d old_cycles=%0d",stalls,new_cycles,old_cycles);
      for(c=0;c<count;c++) begin wide[c]=expected[c];common_shifts[c]=8'(expected_shift[c]); end
      repeat(3) @(negedge clk);
    end
  endtask
  task automatic run_error(input integer column,input bit bad_multiplier);
    integer at;
    bit parallel_finished,reference_finished;
    @(negedge clk);columns=16;first_group=0;stall=1;
    for(integer c=0;c<16;c++) begin
      partials[c]=17;zeros[c]=0;multipliers[c]=31'h40000000;
      shifts[c]=40;common_shifts[c]=40;wide[c]=0;
    end
    if(bad_multiplier) multipliers[column]=31'h40000001;
    else shifts[column]=60;
    start=1;at=cycle;parallel_finished=0;reference_finished=0;
    @(negedge clk);start=0;
    // 同一start也启动慢速reference；两边均排空后才能改写下一任务的输入。
    // 增加lane后并行端更早完成，不能把reference尚在运行误判为恢复失败。
    while(!(parallel_finished && reference_finished) && cycle-at<200) begin
      if(done)parallel_finished=1;
      if(ref_done)reference_finished=1;
      for(integer lane=0;lane<LANES;lane++)
        if(commit[lane] && int'(commit_column[lane])==column)
          $fatal(1,"invalid column committed");
      @(negedge clk);
    end
    if(!parallel_finished || !reference_finished || !error_flag)
      $fatal(1,"error drain timed out column=%0d",column);
    repeat(4) @(negedge clk);
  endtask
  initial begin
    repeat(3) @(negedge clk);reset_n=1;
    for(integer count=1;count<=16;count++) run_case(count,3,count%2==1);
    run_case(16,38,0);run_case(16,38,1);
    for(integer lane=0;lane<LANES;lane++) begin run_error(lane,0);run_error(lane,1); end
    run_case(7,2,1);
    $display("ACCUM_LANE_CONFIGURATION lanes=%0d",LANES);
    $display("PASS parallel ACCUM: %0d groups, tails 1..16, K=4864/38 groups, signed affine, stalls, all-lane errors; cycles=%0d scalar=%0d",group_cases,total_new,total_old);
    $finish;
  end
  initial begin #1000000; $fatal(1,"watchdog"); end
endmodule
