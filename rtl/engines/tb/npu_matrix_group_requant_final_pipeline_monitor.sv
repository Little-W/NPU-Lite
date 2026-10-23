// 在完整 Matrix 测试中独立计数共享乘法器的实际发射，不用 FSM 活跃代替利用率。
module npu_matrix_final_pipeline_monitor(
  input logic clk_i,reset_n,start_i,done_o,error_o,mul_start_o,commit_valid_o,
  input logic [4:0] columns_i
);
  integer cycles,issues,commits,first_issue,last_issue;
  logic active;
  always @(posedge clk_i)begin
    if(!reset_n || start_i)begin
      active=reset_n && start_i;cycles=0;issues=0;commits=0;first_issue=-1;last_issue=-1;
    end else if(active)begin
      cycles++;
      if(mul_start_o)begin
        if(first_issue<0)first_issue=cycles;
        last_issue=cycles;issues++;
      end
      if(commit_valid_o)commits++;
      if(done_o)begin
        if(issues!=columns_i || last_issue-first_issue+1!=issues)
          $fatal(1,"FINAL did not issue a continuous column stream issues=%0d columns=%0d span=%0d",issues,columns_i,last_issue-first_issue+1);
        if(!error_o && commits!=columns_i)$fatal(1,"FINAL lost a committed column");
        $display("GROUP_REQUANT_FINAL_PIPELINE columns=%0d issues=%0d issue_window=%0d commits=%0d total=%0d error=%0d",columns_i,issues,last_issue-first_issue+1,commits,cycles,error_o);
        active=0;
      end
    end
  end
endmodule
bind npu_matrix_group_requant_final_pipeline npu_matrix_final_pipeline_monitor monitor(.*);
