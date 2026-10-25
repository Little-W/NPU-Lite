// 独立的发射/退休游标。响应按序时，退休游标就是当前错误响应的准确地址。
// row_beats=0表示连续流；分段流在段末跳过空洞，不在每个字节上重启控制器。
module npu_dma_l1_segment_cursor (
  input logic clk_i,reset_n,start_i,step_i,
  input logic [20:0] base_i,row_stride_i,
  input logic [17:0] row_beats_i,
  output logic [20:0] address_o
);
  logic [20:0] row_base_q,stride_q;
  logic [17:0] row_beats_q,remaining_q;
  wire end_row=row_beats_q!=0 && remaining_q==1;
  wire [20:0] next_row=row_base_q+stride_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin
      address_o<=0;row_base_q<=0;stride_q<=0;row_beats_q<=0;remaining_q<=0;
    end else if(start_i)begin
      address_o<=base_i;row_base_q<=base_i;stride_q<=row_stride_i;
      row_beats_q<=row_beats_i;remaining_q<=row_beats_i;
    end else if(step_i)begin
      if(end_row)begin
        address_o<=next_row;row_base_q<=next_row;remaining_q<=row_beats_q;
      end else begin
        address_o<=address_o+21'd8;
        if(row_beats_q!=0)remaining_q<=remaining_q-1'b1;
      end
    end
endmodule
