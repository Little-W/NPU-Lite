// 最终重量化逐列流水：共享对齐器、乘法器、RNE 均每拍处理不同列。
// 16 列宽值已经由父控制器完整预取；本模块只保存在途数据/标签，不复制 tile。
module npu_matrix_group_requant_final_pipeline (
  input logic clk_i,reset_n,start_i,
  input logic [4:0] columns_i,
  output logic [3:0] select_column_o,
  input logic signed [63:0] wide_i,
  input logic [7:0] common_shift_i,row_shift_i,
  output logic signed [63:0] align_value_o,
  output logic [3:0] align_amount_o,
  input logic signed [79:0] aligned_i,
  output logic mul_start_o,
  input logic mul_ready_i,mul_valid_i,mul_overflow_i,
  output logic signed [63:0] mul_value_o,
  output logic rne_start_o,
  input logic rne_ready_i,rne_valid_i,rne_overflow_i,
  output logic commit_valid_o,
  output logic [3:0] commit_column_o,
  output logic done_o,error_o
);
  logic running_q,captured_all_q,failed_q,last_retire_q;
  logic input_valid_q,prep_valid_q,input_error_q,prep_error_q;
  logic [3:0] capture_column_q,input_column_q,prep_column_q;
  logic signed [63:0] input_wide_q,prep_value_q;
  logic [3:0] input_amount_q;
  logic [4:0] retired_q;
  logic meta_ready,meta_valid;
  logic [4:0] meta;
  logic [3:0] rne_column_q[0:2];
  logic [2:0] rne_error_q;
  wire issue=running_q && prep_valid_q && meta_ready && mul_ready_i;
  wire prep_ready=!prep_valid_q || issue;
  wire input_ready=!input_valid_q || prep_ready;
  wire capture=running_q && !captured_all_q && input_ready;
  wire prepare=running_q && input_valid_q && prep_ready;
  wire response=running_q && mul_valid_i && meta_valid;
  wire commit_error=rne_error_q[2] || rne_overflow_i;
  // 启动当拍即选择列 0，使多列 tile 可直接捕获已就绪的 wide_q[0]。
  assign select_column_o=(start_i && !running_q) ? 4'd0 : capture_column_q;
  assign align_value_o=input_wide_q;
  assign align_amount_o=input_amount_q;
  assign mul_start_o=issue;
  assign mul_value_o=prep_value_q;
  assign rne_start_o=response;
  assign commit_valid_o=running_q && rne_valid_i && !failed_q && !commit_error;
  assign commit_column_o=rne_column_q[2];
  // 末列 RNE 有效当拍组合输出 done_o/error_o，消除 1 拍尾部等待气泡。
  assign done_o=running_q && rne_valid_i && last_retire_q;
  assign error_o=failed_q || (running_q && rne_valid_i && commit_error);
  // 乘法四级，八项标签覆盖在途响应；RNE 为固定三拍、无反压流水。
  npu_sync_fifo #(.WIDTH(5),.DEPTH(8),.REGISTER_STORAGE(1)) u_tags(
    .clk_i,.reset_n,.clear_i(start_i),.s_valid_i(issue),.s_ready_o(meta_ready),
    .s_data_i({prep_column_q,prep_error_q}),.m_valid_o(meta_valid),.m_ready_i(response),
    .m_data_o(meta),.empty_after_o());
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      running_q<=0;captured_all_q<=0;failed_q<=0;last_retire_q<=0;retired_q<=0;
      input_valid_q<=0;prep_valid_q<=0;
      capture_column_q<=0;input_column_q<=0;prep_column_q<=0;
      input_wide_q<=0;input_amount_q<=0;input_error_q<=0;prep_error_q<=0;prep_value_q<=0;
      rne_error_q<=0;
      for(integer k=0;k<3;k++)rne_column_q[k]<=0;
    end else begin
      if(start_i && !running_q)begin
        running_q<=1;failed_q<=0;retired_q<=0;
        last_retire_q<=(columns_i<=5'd1);
        prep_valid_q<=0;
        // 多列 tile 在 FIN_WIDE0 末拍时列 0 宽数据已驻留，启动当拍即捕获列 0 省去 1 拍启动气泡。
        if(columns_i>5'd1)begin
          input_valid_q<=1'b1;
          input_wide_q<=wide_i;
          input_column_q<=4'd0;
          input_amount_q<=4'(row_shift_i-common_shift_i);
          input_error_q<=row_shift_i<common_shift_i || row_shift_i-common_shift_i>8'd15;
          captured_all_q<=1'b0;
          capture_column_q<=4'd1;
        end else begin
          input_valid_q<=1'b0;
          captured_all_q<=1'b0;
          capture_column_q<=4'd0;
        end
      end else if(running_q)begin
        if(input_ready)input_valid_q<=capture;
        if(prep_ready)prep_valid_q<=prepare;
        if(capture)begin
          input_wide_q<=wide_i;
          input_column_q<=capture_column_q;
          input_amount_q<=4'(row_shift_i-common_shift_i);
          input_error_q<=row_shift_i<common_shift_i || row_shift_i-common_shift_i>8'd15;
          if({1'b0,capture_column_q}+5'd1>=columns_i)captured_all_q<=1;
          else capture_column_q<=capture_column_q+1'b1;
        end
        if(prepare)begin
          prep_column_q<=input_column_q;
          prep_value_q<=aligned_i[63:0];
          prep_error_q<=input_error_q || aligned_i[79:64]!={16{aligned_i[63]}};
        end
        // 错误后仍排空内部已发射列；不提交错误及其后的输出，不产生 L1 写事务。
        if(rne_valid_i)begin
          retired_q<=retired_q+1'b1;
          last_retire_q<=(retired_q+5'd2>=columns_i);
          if(commit_error)failed_q<=1;
          if(last_retire_q)begin
            running_q<=0;input_valid_q<=0;prep_valid_q<=0;
          end
        end
      end
      if(response)begin
        rne_column_q[0]<=meta[4:1];
        rne_error_q[0]<=meta[0] || mul_overflow_i;
      end
      rne_column_q[1]<=rne_column_q[0];rne_column_q[2]<=rne_column_q[1];
      rne_error_q[1]<=rne_error_q[0];rne_error_q[2]<=rne_error_q[1];
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && running_q)begin
    if(mul_valid_i)assert(meta_valid)else $fatal(1,"FINAL multiplier response lost tag");
    if(response)assert(rne_ready_i)else $fatal(1,"FINAL RNE lost a multiply result");
  end
`endif
endmodule
