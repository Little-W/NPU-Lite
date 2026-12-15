// MATRIX_GROUP_REQUANT_GEMM 描述符译码与合法性校验模块。
// 仅接受 Matrix 可见 L1 21-bit 地址空间，确保非法扩展字段与越界区域在入口安全拒绝。
module npu_matrix_group_requant_desc_decode (
  input  wire [2047:0] desc_i,               // 256B 原始描述符
  output wire          valid_o,              // 描述符校验通过
  output wire          v2_o,                 // v2 版本标志
  output wire          compact_wide_o,       // 紧凑 wide 布局标志（v3/v4）
  output wire [1:0]    phase_o,              // 执行阶段（1=ACCUM, 2=REDUCE, 3=FINAL）
  output wire          first_o,              // 首块标志
  output wire          last_o,               // 末块标志
  output wire [31:0]   rows_o,               // 行数 M
  output wire [31:0]   n_o,                  // 输出列数 N
  output wire [31:0]   k_o,                  // 规约维 K
  output wire [31:0]   tile_base_o,          // 当前 tile 起始列
  output wire [31:0]   tile_cols_o,          // 当前 tile 有效列数
  output wire [31:0]   total_tiles_o,        // 总 tile 数
  output wire [20:0]   source_addr_o,        // 源地址
  output wire [20:0]   weights_addr_o,       // 权重地址
  output wire [20:0]   profile_addr_o,       // 量化配置表地址
  output wire [20:0]   output_addr_o,        // 输出地址
  output wire [20:0]   activation_addr_o,    // 激活地址
  output wire [20:0]   wide_addr_o,          // 宽部分和地址
  output wire [20:0]   common_shift_addr_o,  // 公共移位地址
  output wire [20:0]   bias_addr_o,          // 偏置地址
  output wire [20:0]   output_scale_addr_o,  // 输出缩放地址
  output wire [20:0]   state_addr_o,         // 状态地址
  output wire [20:0]   summary_addr_o,       // 汇总地址
  output wire [63:0]   source_bytes_o,       // 源字节数
  output wire [63:0]   weights_bytes_o,      // 权重字节数
  output wire [63:0]   profile_bytes_o,      // 配置表字节数
  output wire [63:0]   output_bytes_o,       // 输出字节数
  output wire [63:0]   activation_bytes_o,   // 激活字节数
  output wire [63:0]   wide_bytes_o,         // 宽部分和字节数
  output wire [31:0]   state_bytes_o,        // 状态字节数
  output wire [31:0]   summary_bytes_o,      // 汇总字节数
  output wire [31:0]   summary_stride_o      // 汇总步长
);
  localparam logic [7:0]  NPU_ENGINE_MATRIX               = 8'd2;
  localparam logic [31:0] NPU_GROUP_REQUANT_STATE_BYTES   = 32'd64;
  localparam logic [31:0] NPU_GROUP_REQUANT_SUMMARY_BYTES = 32'd32;

  function automatic logic [22:0] rows_multiply(
    input logic [20:0] value,
    input logic [2:0]  rows
  );
    begin
      case (rows)
        3'd1:    rows_multiply = {2'b0, value};
        3'd2:    rows_multiply = {1'b0, value, 1'b0};
        3'd3:    rows_multiply = {1'b0, value, 1'b0} + {2'b0, value};
        3'd4:    rows_multiply = {value, 2'b0};
        default: rows_multiply = 23'd0;
      endcase
    end
  endfunction

  function automatic logic l1_range_valid(
    input logic [63:0] address,
    input logic [63:0] bytes
  );
    logic [21:0] end_address;
    begin
      // Matrix 可见 L1 空间为 2^21 字节；高位清零后以 22-bit 加法判定上界。
      end_address = {1'b0, address[20:0]} + {1'b0, bytes[20:0]};
      l1_range_valid = (address[63:21] == 43'd0) &&
                       (bytes[63:21]   == 43'd0) &&
                       (bytes[20:0]    != 21'd0) &&
                       (!end_address[21] || (end_address[20:0] == 21'd0));
    end
  endfunction

  wire [7:0]  version            = desc_i[7:0];
  wire [7:0]  engine             = desc_i[15:8];
  wire [15:0] descriptor_bytes   = desc_i[31:16];
  wire [31:0] op_flags           = desc_i[63:32];
  wire [31:0] phase_flags        = desc_i[32'h5c*8 +: 32];
  wire [31:0] numeric_cfg        = desc_i[32'h38*8 +: 32];
  wire [31:0] common_shift_bytes = desc_i[32'ha8*8 +: 32];
  wire [31:0] bias_bytes         = desc_i[32'hac*8 +: 32];
  wire [31:0] output_scale_bytes = desc_i[32'hb0*8 +: 32];
  wire [31:0] extra_spaces       = desc_i[32'hb4*8 +: 32];

  assign rows_o              = desc_i[32'h40*8 +: 32];
  assign n_o                 = desc_i[32'h44*8 +: 32];
  assign k_o                 = desc_i[32'h48*8 +: 32];
  assign tile_base_o         = desc_i[32'h50*8 +: 32];
  assign tile_cols_o         = desc_i[32'h54*8 +: 32];
  assign phase_o             = desc_i[32'h58*8 +: 2];
  assign first_o             = phase_flags[0];
  assign last_o              = phase_flags[1];
  assign source_addr_o       = desc_i[32'h08*8 +: 21];
  assign weights_addr_o      = desc_i[32'h10*8 +: 21];
  assign profile_addr_o      = desc_i[32'h18*8 +: 21];
  assign output_addr_o       = desc_i[32'h20*8 +: 21];
  assign activation_addr_o   = desc_i[32'h28*8 +: 21];
  assign wide_addr_o         = desc_i[32'h30*8 +: 21];
  assign common_shift_addr_o = desc_i[32'h90*8 +: 21];
  assign bias_addr_o         = desc_i[32'h98*8 +: 21];
  assign output_scale_addr_o = desc_i[32'ha0*8 +: 21];
  assign state_addr_o        = desc_i[32'hb8*8 +: 21];
  assign summary_addr_o      = desc_i[32'hc8*8 +: 21];
  assign source_bytes_o      = desc_i[32'h60*8 +: 64];
  assign weights_bytes_o     = desc_i[32'h68*8 +: 64];
  assign profile_bytes_o     = desc_i[32'h70*8 +: 64];
  assign output_bytes_o      = desc_i[32'h78*8 +: 64];
  assign activation_bytes_o  = desc_i[32'h80*8 +: 64];
  assign wide_bytes_o        = desc_i[32'h88*8 +: 64];
  assign state_bytes_o       = desc_i[32'hc0*8 +: 32];
  assign total_tiles_o       = desc_i[32'hc4*8 +: 32];
  assign summary_bytes_o     = desc_i[32'hd0*8 +: 32];
  assign summary_stride_o    = desc_i[32'hd4*8 +: 32];

  wire [5:0]  group_count       = k_o[12:7];
  wire [15:0] weights_min_bytes = {group_count, 10'd0};
  // group_count 为 6-bit，(tile_cols+1)>>1 在合法 tile_cols<=16 时至多 4-bit，使用精确 6x4 乘法。
  wire [4:0]  tile_cols_plus1   = tile_cols_o[4:0] + 5'd1;
  wire [9:0]  profile_entries   = {4'd0, group_count} * {6'd0, tile_cols_plus1[4:1]};
  wire [15:0] profile_min_bytes = 16'd64 + {3'd0, profile_entries, 3'd0};
  wire [9:0]  wide_min_bytes    = compact_wide_o
    ? {tile_cols_o[6:0], 3'd0}
    : {tile_cols_o[5:0], 4'd0};
  wire [5:0]  output_min_bytes  = {tile_cols_o[4:0], 1'b0};
  wire [31:0] expected_tiles    = (n_o + 32'd15) >> 4;

  assign v2_o           = (version == 8'd2);
  assign compact_wide_o = (version == 8'd3) || (version == 8'd4);
  wire batch_version    = (version == 8'd4);
  wire tiled_version    = v2_o || compact_wide_o;

  wire [2:0]  rows_m1 = rows_o[2:0] - 3'd1;
  wire [22:0] source_batch_min_bytes = rows_multiply(
    {6'd0, (({2'd0, k_o[12:0]} << 2) + 15'd7) & 15'h7ff8}, rows_o[2:0]);
  wire [22:0] activation_batch_min_bytes = rows_multiply(
    {8'd0, (k_o[12:0] + 13'd7) & 13'h1ff8}, rows_o[2:0]);
  wire [22:0] shift_batch_min_bytes = rows_multiply(
    {2'd0, (n_o[18:0] + 19'd7) & 19'h7fff8}, rows_m1) + {18'd0, tile_cols_o[4:0]};
  wire [22:0] wide_batch_min_bytes = rows_multiply(
    {1'b0, n_o[16:0], 3'b000}, rows_m1) + {15'd0, tile_cols_o[4:0], 3'b000};
  wire [22:0] state_batch_min_bytes = {14'd0, rows_o[2:0], 6'd0};
  wire [22:0] summary_batch_min_bytes = rows_multiply(
    {total_tiles_o[15:0], 5'd0}, rows_o[2:0]);
  wire [22:0] output_batch_min_bytes = rows_multiply(
    {2'd0, ({n_o[17:0], 1'b0} + 19'd7) & 19'h7fff8}, rows_m1) + {17'd0, tile_cols_o[4:0], 1'b0};

  // l1_ranges_valid 已保证所有区域字节数的高位 [63:21] / [31:21] 为 0，此处仅比较低 21 位。
  wire batch_regions_valid =
    (!batch_version && (rows_o == 32'd1)) ||
    (batch_version && (rows_o >= 32'd2) && (rows_o <= 32'd4) &&
     (n_o[31:17] == 15'd0) &&
     ({2'd0, source_bytes_o[20:0]}      >= source_batch_min_bytes) &&
     ({2'd0, activation_bytes_o[20:0]}  >= activation_batch_min_bytes) &&
     ({2'd0, common_shift_bytes[20:0]}  >= shift_batch_min_bytes) &&
     ({2'd0, wide_bytes_o[20:0]}        >= wide_batch_min_bytes) &&
     ({2'd0, state_bytes_o[20:0]}       >= state_batch_min_bytes) &&
     (total_tiles_o[31:16]              == 16'd0) &&
     ({2'd0, summary_bytes_o[20:0]}     >= summary_batch_min_bytes) &&
     ({2'd0, output_scale_bytes[20:0]}  >= {18'd0, rows_o[2:0], 2'b00}) &&
     ((phase_o != 2'd3) || ({2'd0, output_bytes_o[20:0]} >= output_batch_min_bytes)));

  wire reserved_zero = (desc_i[2047:1728] == 320'd0) && (desc_i[32'h4c*8 +: 32] == 32'd0);
  wire operands_in_l1 = (op_flags == 32'd0) && (extra_spaces == 32'd0);

  wire l1_ranges_valid =
    l1_range_valid(desc_i[32'h08*8 +: 64], source_bytes_o) &&
    l1_range_valid(desc_i[32'h10*8 +: 64], weights_bytes_o) &&
    l1_range_valid(desc_i[32'h18*8 +: 64], profile_bytes_o) &&
    l1_range_valid(desc_i[32'h20*8 +: 64], output_bytes_o) &&
    l1_range_valid(desc_i[32'h28*8 +: 64], activation_bytes_o) &&
    l1_range_valid(desc_i[32'h30*8 +: 64], wide_bytes_o) &&
    l1_range_valid(desc_i[32'h90*8 +: 64], {32'd0, common_shift_bytes}) &&
    l1_range_valid(desc_i[32'ha0*8 +: 64], {32'd0, output_scale_bytes}) &&
    l1_range_valid(desc_i[32'hb8*8 +: 64], {32'd0, state_bytes_o}) &&
    l1_range_valid(desc_i[32'hc8*8 +: 64], {32'd0, summary_bytes_o});

  wire phase_regions_valid =
    ((phase_o == 2'd1) &&
     (activation_bytes_o[20:0] >= {8'd0, k_o[12:0]}) &&
     (weights_bytes_o[20:0]    >= {5'd0, weights_min_bytes}) &&
     (profile_bytes_o[20:0]    >= {5'd0, profile_min_bytes}) &&
     (wide_bytes_o[20:0]       >= {11'd0, wide_min_bytes}) &&
     (common_shift_bytes[20:0] >= {16'd0, tile_cols_o[4:0]})) ||
    ((phase_o == 2'd2) && (output_scale_bytes[20:0] >= 21'd4)) ||
    ((phase_o == 2'd3) &&
     (output_bytes_o[20:0]     >= {15'd0, output_min_bytes}) &&
     (wide_bytes_o[20:0]       >= {11'd0, wide_min_bytes}) &&
     (common_shift_bytes[20:0] >= {16'd0, tile_cols_o[4:0]}));

  wire [31:0] cols_remaining = n_o - tile_base_o;

  assign valid_o =
    (engine == NPU_ENGINE_MATRIX) && (descriptor_bytes == 16'd256) &&
    tiled_version && operands_in_l1 && l1_ranges_valid &&
    phase_regions_valid &&
    (numeric_cfg == 32'h0000_10c2) &&
    batch_regions_valid &&
    (n_o != 32'd0) && (k_o >= 32'd256) && (k_o <= 32'd4864) && (k_o[6:0] == 7'd0) &&
    (phase_o >= 2'd1) && (phase_flags[31:2] == 30'd0) &&
    (total_tiles_o == expected_tiles) &&
    (tile_cols_o != 32'd0) && (tile_cols_o <= 32'd16) && (tile_base_o[3:0] == 4'd0) &&
    (tile_base_o < n_o) && (tile_cols_o <= cols_remaining) &&
    (common_shift_addr_o[2:0] == 3'd0) &&
    (desc_i[32'h98*8 +: 64] == 64'd0) && (bias_bytes == 32'd0) &&
    (state_bytes_o[20:0] >= NPU_GROUP_REQUANT_STATE_BYTES[20:0]) &&
    (summary_stride_o == NPU_GROUP_REQUANT_SUMMARY_BYTES) &&
    (total_tiles_o[31:16] == 16'd0) &&
    (summary_bytes_o[20:0] >= {total_tiles_o[15:0], 5'd0}) &&
    reserved_zero;
endmodule
