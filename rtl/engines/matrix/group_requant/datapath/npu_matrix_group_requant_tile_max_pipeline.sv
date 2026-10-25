// 逐列 abs/公共指数对齐/max 采用 II=1 流水，替代每列三拍的握手状态循环。
// 最大值为无符号幅值，INT64_MIN 的 abs=2^63 合法；左移溢出单独报告。
module npu_matrix_group_requant_tile_max_pipeline (
  input logic clk_i, reset_n, start_i,
  input logic [4:0] columns_i,
  input logic [7:0] tile_shift_i,
  input logic [0:15][7:0] common_shift_i,
  input logic signed [63:0] wide_i [0:15],
  output logic done_o,error_o,
  output logic [63:0] maximum_o
);
  logic running_q,issued_all_q;
  logic [3:0] column_q;
  logic [1:0] valid_q,last_q;
  logic range_error_q,shift_error_q;
  logic [63:0] magnitude_q,aligned_q;
  logic [3:0] amount_q;
  wire signed [63:0] value = wide_i[column_q];
  wire [7:0] difference = tile_shift_i-common_shift_i[column_q];
  wire capture = running_q && !issued_all_q;
  wire start_fire = start_i && !running_q;
  wire [79:0] shifted = {16'd0,magnitude_q} << amount_q;
  always_ff @(posedge clk_i) begin
    if(capture) begin
      magnitude_q <= value[63] ? (~value+64'd1) : value;
      amount_q <= tile_shift_i>common_shift_i[column_q] && difference<=8'd15
          ? difference[3:0] : 4'd0;
      range_error_q <= tile_shift_i>common_shift_i[column_q] && difference>8'd15;
    end
    if(valid_q[0]) begin
      aligned_q <= shifted[63:0];
      shift_error_q <= range_error_q || (|shifted[79:64]);
    end
  end
  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) begin
      running_q<=0;issued_all_q<=0;column_q<=0;valid_q<=0;last_q<=0;
      maximum_o<=0;error_o<=0;done_o<=0;
    end else begin
      done_o<=0;
      valid_q <= {valid_q[0],capture};
      last_q <= {last_q[0],capture && {1'b0,column_q}+5'd1>=columns_i};
      if(start_fire) begin
        running_q<=1;issued_all_q<=0;column_q<=0;valid_q<=0;last_q<=0;
        maximum_o<=0;error_o<=0;
      end else if(capture) begin
        if({1'b0,column_q}+5'd1>=columns_i) issued_all_q<=1;
        else column_q<=column_q+1'b1;
      end
      if(valid_q[1]) begin
        if(aligned_q>maximum_o) maximum_o<=aligned_q;
        if(shift_error_q) error_o<=1;
        if(last_q[1]) begin running_q<=0;done_o<=1;end
      end
    end
  end
endmodule
