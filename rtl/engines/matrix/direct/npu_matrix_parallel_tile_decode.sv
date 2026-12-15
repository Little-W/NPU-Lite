// 通用宽阵列入口的安全边界；只改变执行方式，不放宽公开 Direct 描述符或地址语义。
// 带独立量化/分组输出的命令仍交回统一 PE 的原控制端，逐项接入而不误解释字段。
module npu_matrix_parallel_tile_decode (
  input  wire [7:0]    opcode_i,       // 命令操作码
  input  wire [2047:0] desc_i,         // 256B Direct 描述符
  input  wire          result_only_i,  // 仅结果写回模式标志
  input  wire          w4_only_i,      // 仅允许 W4A8 模式标志
  output wire          eligible_o,     // 是否允许进入并行宽阵列路径
  output wire [4:0]    rows_o,         // 矩阵行数 M
  output wire [4:0]    columns_o,      // 矩阵列数 N
  output wire [12:0]   k_o,            // 规约维 K
  output wire [1:0]    dtype_o,        // 数据类型
  output wire          w4_o,           // W4A8 标志
  output wire          compact_c_o,    // 紧凑 C 布局标志
  output wire          compact_a_o,    // 紧凑 A 布局标志
  output wire          accumulate_o,   // 累加模式标志
  output wire [8:0]    a_stride_o,     // A 行步长（字节）
  output wire [2:0]    a_beats_o,      // A 单步读取拍数
  output wire [12:0]   groups_o        // K 分组数
);
  import npu_engine_pkg::*;

  wire [31:0] m = desc_i[512 +: 32];
  wire [31:0] n = desc_i[544 +: 32];
  wire [31:0] k = desc_i[576 +: 32];
  wire [1:0]  a = desc_i[448 +: 2];
  wire [1:0]  b = desc_i[450 +: 2];
  wire        w4 = (a == NPU_DTYPE_INT8) && (b == NPU_DTYPE_INT4);
  wire        compact_a = desc_i[736 + 8];
  wire        compact_c = desc_i[736 + 9];
  wire [1:0]  row_shift = compact_a ? (w4 ? 2'd3 : (a == NPU_DTYPE_INT8 ? 2'd2 : 2'd1)) : 2'd3;

  // 合法形状已限制 M<=16、K<=4864；先在自然位宽计算，原始 32 位形状仍参与末端边界校验。
  wire [13:0] k_round4 = {1'b0, k[12:0]} + 14'd7;
  wire [13:0] k_round8 = {1'b0, k[12:0]} + 14'd3;
  wire [12:0] groups   = w4 ? {2'd0, k_round4[13:3]} :
                         (a == NPU_DTYPE_INT8 ? {1'b0, k_round8[13:2]} : k[12:0]);
  wire [8:0]  row_bytes      = {4'd0, m[4:0]} << row_shift;
  wire [8:0]  compact_stride = (row_bytes + 9'd7) & 9'h1f8;
  wire [8:0]  stride         = compact_a ? compact_stride : 9'd128;
  wire [8:0]  a_beats        = (row_bytes + 9'd31) >> 5;

  // stride 恒为 8 字节倍数，在 8-byte 字单位（19-bit）计算跨度并并行折叠尾拍差值，
  // 消除串行 22-bit 减法器并缩短组合路径。
  wire [5:0]  stride_words = stride[8:3];
  wire [18:0] span0_w = (stride_words[0] ? {6'd0, groups}        : 19'd0) +
                        (stride_words[1] ? {5'd0, groups, 1'd0}  : 19'd0);
  wire [18:0] span1_w = (stride_words[2] ? {4'd0, groups, 2'd0}  : 19'd0) +
                        (stride_words[3] ? {3'd0, groups, 3'd0}  : 19'd0);
  wire [18:0] span2_w = (stride_words[4] ? {2'd0, groups, 4'd0}  : 19'd0) +
                        (stride_words[5] ? {1'd0, groups, 5'd0}  : 19'd0);
  wire [18:0] compact_tile_words = (span0_w + span1_w) + span2_w;
  wire signed [6:0] a_tail_delta_w =
    $signed({2'b00, a_beats[2:0], 2'b00}) - $signed({1'b0, stride_words});
  wire [18:0] a_span_w = compact_tile_words + {{12{a_tail_delta_w[6]}}, a_tail_delta_w};

  wire [18:0] a_end_w = {1'b0, desc_i[67  +: 18]} + a_span_w;
  wire [18:0] b_span_w = (a == NPU_DTYPE_INT16) ? {4'd0, groups, 2'd0} : {3'd0, groups, 3'd0};
  wire [18:0] b_end_w = {1'b0, desc_i[131 +: 18]} + b_span_w;
  wire [18:0] c_span_w = compact_c ? 19'd8 : 19'd128;
  wire [18:0] c_end_w = {1'b0, desc_i[259 +: 18]} + c_span_w;

  // 直接校验描述符中所有受约束字段，语义与原 2048-bit expected 等价。
  wire header_ok =
    (desc_i[7:0]   == 8'd1) &&
    (desc_i[15:8]  == 8'd2) &&
    (desc_i[31:16] == 16'd256) &&
    (desc_i[63:32] == 32'd0);

  wire addr_high_ok =
    (desc_i[127:85]  == 43'd0) &&
    (desc_i[191:149] == 43'd0) &&
    (desc_i[255:192] == 64'd0) &&
    (desc_i[319:277] == 43'd0) &&
    (desc_i[447:320] == 128'd0);

  wire numeric_ok =
    (desc_i[455:452] == {NPU_DTYPE_INT32, NPU_DTYPE_INT32}) &&
    (desc_i[459:456] == 4'd0) &&
    (desc_i[479:461] == 19'd0) &&
    (desc_i[511:480] == 32'd0) &&
    (desc_i[639:608] == 32'd1);

  wire flags_ok =
    (desc_i[741:736] == 6'd0) &&
    (desc_i[743]     == 1'b1) &&
    (desc_i[767:746] == 22'd0);

  wire [31:0] a_stride_desc = desc_i[768 +: 32];
  wire a_stride_ok = compact_a
    ? ((a_stride_desc == {23'd0, stride}) || (a_stride_desc == {10'd0, compact_tile_words, 3'd0}))
    : (a_stride_desc == {12'd0, groups, 7'd0});
  wire b_stride_ok = desc_i[800 +: 32] == {10'd0, b_span_w, 3'd0};
  wire c_stride_ok = desc_i[832 +: 32] == {10'd0, c_span_w, 3'd0};

  assign eligible_o =
    !result_only_i && (opcode_i == NPU_MATRIX_DIRECT_GEMM) &&
    header_ok && addr_high_ok && numeric_ok && flags_ok &&
    a_stride_ok && b_stride_ok && c_stride_ok &&
    (w4 || (!w4_only_i && (a == b) && ((a == NPU_DTYPE_INT8) || (a == NPU_DTYPE_INT16)))) &&
    (m >= 32'd1) && (m <= 32'd16) &&
    (n >= 32'd1) && (n <= 32'd16) &&
    (k >= 32'd1) && (k <= 32'd4864) &&
    (!compact_c || (m == 32'd1)) &&
    (desc_i[64 +: 3] == 3'd0) && (desc_i[128 +: 3] == 3'd0) && (desc_i[256 +: 3] == 3'd0) &&
    (a_end_w <= 19'h40000) && (b_end_w <= 19'h40000) && (c_end_w <= 19'h40000);

  assign rows_o       = m[4:0];
  assign columns_o    = n[4:0];
  assign k_o          = k[12:0];
  assign dtype_o      = a;
  assign accumulate_o = desc_i[742];
  assign w4_o         = w4;
  assign compact_a_o  = compact_a;
  assign compact_c_o  = compact_c;
  assign a_stride_o   = stride[8:0];
  assign a_beats_o    = a_beats[2:0];
  assign groups_o     = groups[12:0];
endmodule
