// 根据当前 GROUP_REQUANT tile 生成 Direct GEMM 子任务 descriptor。
module npu_matrix_group_requant_direct_desc (
  input  wire [20:0]   activation_addr_i, // 激活基地址
  input  wire [20:0]   weights_addr_i,    // 权重基地址
  input  wire [20:0]   output_addr_i,     // 暂存输出基地址
  input  wire [5:0]    group_i,           // 当前 128-element W4A8 分组号
  input  wire [4:0]    tile_columns_i,    // 当前 tile 有效列数
  input  wire          double_scratch_i,  // 双缓冲暂存标志
  output wire [2047:0] descriptor_o       // 256B Direct 描述符输出
);
  logic [2047:0] descriptor_comb;
  assign descriptor_o = descriptor_comb;

  // group_i 是当前 128-element W4A8 group；目标地址按对应元素数推进。
  always_comb begin
    descriptor_comb                 = '0;
    descriptor_comb[7:0]            = 8'd1;
    descriptor_comb[15:8]           = 8'd2;
    descriptor_comb[31:16]          = 16'd256;
    descriptor_comb[16'h08*8 +: 64] = {43'd0, activation_addr_i + {8'd0, group_i, 7'd0}};
    descriptor_comb[16'h10*8 +: 64] = {43'd0, weights_addr_i    + {5'd0, group_i, 10'd0}};
    descriptor_comb[16'h20*8 +: 64] = {43'd0, output_addr_i     +
      (double_scratch_i ? {14'd0, group_i[0], 6'd0} : 21'd0)};
    descriptor_comb[16'h38*8 +: 32] = 32'h0000_00a1;
    descriptor_comb[16'h40*8 +: 32] = 32'd1;
    descriptor_comb[16'h44*8 +: 32] = {27'd0, tile_columns_i};
    descriptor_comb[16'h48*8 +: 32] = 32'd128;
    descriptor_comb[16'h4c*8 +: 32] = 32'd1;
    descriptor_comb[16'h50*8 +: 32] = 32'd1;
    descriptor_comb[16'h54*8 +: 32] = {27'd0, tile_columns_i};
    descriptor_comb[16'h58*8 +: 32] = 32'd128;
    descriptor_comb[16'h5c*8 +: 32] = 32'h0000_0380;
    descriptor_comb[16'h60*8 +: 32] = 32'd128;
    descriptor_comb[16'h64*8 +: 32] = 32'd1024;
    descriptor_comb[16'h68*8 +: 32] = 32'd64;
  end
endmodule
