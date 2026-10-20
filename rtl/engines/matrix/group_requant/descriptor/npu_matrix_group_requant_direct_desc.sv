// 根据当前 GROUP_REQUANT tile 生成 Direct GEMM 子任务 descriptor。
module npu_matrix_group_requant_direct_desc (
  input  logic [20:0] activation_addr_i,
  input  logic [20:0] weights_addr_i,
  input  logic [20:0] output_addr_i,
  input  logic [5:0]  group_i,
  input  logic [4:0]  tile_columns_i,
  input  logic        double_scratch_i,
  output logic [2047:0] descriptor_o
);
  // group_i 是当前 128-element W4A8 group；目标地址按对应元素数推进。
  always_comb begin
    descriptor_o = '0;
    descriptor_o[7:0] = 8'd1;
    descriptor_o[15:8] = 8'd2;
    descriptor_o[31:16] = 16'd256;
    descriptor_o[16'h08*8 +: 64] =
      {44'd0, activation_addr_i + ({14'd0,group_i} << 7)};
    descriptor_o[16'h10*8 +: 64] =
      {44'd0, weights_addr_i + ({14'd0,group_i} << 10)};
    descriptor_o[16'h20*8 +: 64] =
      {44'd0, output_addr_i +
       (double_scratch_i ? ({19'd0,group_i[0]} << 6) : 20'd0)};
    descriptor_o[16'h38*8 +: 32] = 32'h0000_00a1;
    descriptor_o[16'h40*8 +: 32] = 32'd1;
    descriptor_o[16'h44*8 +: 32] = tile_columns_i;
    descriptor_o[16'h48*8 +: 32] = 32'd128;
    descriptor_o[16'h4c*8 +: 32] = 32'd1;
    descriptor_o[16'h50*8 +: 32] = 32'd1;
    descriptor_o[16'h54*8 +: 32] = tile_columns_i;
    descriptor_o[16'h58*8 +: 32] = 32'd128;
    descriptor_o[16'h5c*8 +: 32] = 32'h0000_0380;
    descriptor_o[16'h60*8 +: 32] = 32'd128;
    descriptor_o[16'h64*8 +: 32] = 32'd1024;
    descriptor_o[16'h68*8 +: 32] = 32'd64;
  end
endmodule
