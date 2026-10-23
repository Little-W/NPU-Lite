// 64-bit 拍宽转换：同拍处理四个 FP16 或两个 FP32，输出位宽始终为 64 bit。
// 上半字的额外两 lane 仅支持 FP16，避免为不用的 FP32 lane 复制大移位器。
module npu_complex_float_to_fixed_word_pipeline #(
  parameter int TAG_W=5
)(
  input logic clk_i, reset_n, clear_i,
  input logic valid_i, fp16_i,
  input logic [4:0] fraction_bits_i,
  input logic [63:0] data_i,
  input logic [TAG_W-1:0] tag_i,
  output logic valid_o,
  output logic [63:0] data_o,
  output logic [TAG_W-1:0] tag_o
);
  logic [3:0] valid_q,half_q;
  logic [TAG_W-1:0] tags_q[4];
  wire [31:0] lane_data[4];
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n) valid_q<='0;
    else if(clear_i)valid_q<='0;
    else valid_q<={valid_q[2:0],valid_i};
  end
  always_ff @(posedge clk_i)begin
    if(valid_i)begin half_q[0]<=fp16_i; tags_q[0]<=tag_i; end
    for(integer stage=1;stage<4;stage++)if(valid_q[stage-1])begin
      half_q[stage]<=half_q[stage-1];tags_q[stage]<=tags_q[stage-1];
    end
  end
  for(genvar lane=0;lane<4;lane++)begin:g_lane
    wire [31:0] source=lane<2 ? 32'(data_i>>(lane*32)) : 32'd0;
    npu_complex_float_to_fixed_lane #(.HALF_ONLY(lane>=2)) u_convert(
      .clk_i,.reset_n,.clear_i,.valid_i,
      .fp16_i,.fraction_bits_i,.data_i(source),.half_data_i(data_i[lane*16+:16]),
      .data_o(lane_data[lane]));
  end
  assign valid_o=valid_q[3];
  assign tag_o=tags_q[3];
  assign data_o=half_q[3] ?
      {lane_data[3][15:0],lane_data[2][15:0],lane_data[1][15:0],lane_data[0][15:0]} :
      {lane_data[1],lane_data[0]};
endmodule
