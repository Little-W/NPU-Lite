// 四个独立游标分别跟踪读/写发射和退休；错误响应无需除法即可定位原请求地址。
module npu_dma_l1_transpose_cursor # (parameter bit DESTINATION=1'b0) (
  input logic clk_i,reset_n,start_i,step_i,
  input logic [20:0] base_i,row_stride_i,
  input logic [10:0] tile_columns_i,
  output logic [20:0] address_o
);
  logic [20:0] row_block_q,tile_base_q,stride_q;
  logic [10:0] columns_q,remaining_q;
  logic [1:0] word_q;
  wire [20:0] column_step=DESTINATION ? {stride_q[18:0],2'b00} : 21'd8;
  wire [20:0] row_step=DESTINATION ? 21'd8 : {stride_q[18:0],2'b00};
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin
      address_o<=0;row_block_q<=0;tile_base_q<=0;stride_q<=0;columns_q<=0;remaining_q<=0;word_q<=0;
    end else if(start_i)begin
      address_o<=base_i;row_block_q<=base_i;tile_base_q<=base_i;stride_q<=row_stride_i;
      columns_q<=tile_columns_i;remaining_q<=tile_columns_i;word_q<=0;
    end else if(step_i)begin
      word_q<=word_q+2'd1;
      if(word_q!=3)address_o<=address_o+stride_q;
      else if(remaining_q!=1)begin
        address_o<=tile_base_q+column_step;tile_base_q<=tile_base_q+column_step;
        remaining_q<=remaining_q-1'b1;
      end else begin
        address_o<=row_block_q+row_step;row_block_q<=row_block_q+row_step;
        tile_base_q<=row_block_q+row_step;remaining_q<=columns_q;
      end
    end
endmodule
