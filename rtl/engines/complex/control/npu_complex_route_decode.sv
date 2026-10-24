// Complex descriptor 格式/地址校验与路由候选生成。
module npu_complex_route_decode (
  // capture 对应父模块已有 route_pending 脉冲；descriptor/opcode 在该拍锁存。
  input logic clk_i, input logic reset_n, input logic snapshot_capture_i,
  input logic [7:0] opcode_i, input logic [1631:0] desc_i,
  input logic qact_lut_cache_valid_i, input logic [20:0] qact_lut_cache_params_addr_i,
  // 输出同时包含当前 descriptor 字段与上一拍捕获的范围/格式校验结果。
  output npu_complex_route_decode_pkg::npu_complex_route_decode_result_t result_o
);
  import npu_engine_pkg::*;
  import npu_complex_route_decode_pkg::*;

  // 以下 *_q 校验快照在 route_pending 拍捕获，供下一拍 validate/launch 使用。
  logic route_common_desc_q;
  logic stream_format_q;
  logic stream_address_q;
  logic quant_stream_format_q;
  logic quant_stream_address_q;
  logic qact_stream_format_q;
  logic qact_stream_address_q;
  logic argmax_stream_format_q;
  logic argmax_stream_address_q;
  logic fp32_format_q;
  logic fp32_address_q;
  logic sum_format_q;
  logic sum_address_q;
  logic mac_format_q;
  logic mac_address_q;
  logic mixed_format_q;
  logic mixed_address_q;
  logic route_reserved_common_q;
  logic route_reserved_full_tail_q;
  logic route_reserved_qact_q;
  logic route_reserved_sum_mac_tail_q;
  logic route_reserved_mixed_tail_q;
  logic route_src2_stride_zero_q;
  logic qfp32_format_q,qfp32_address_q;
  logic dynamic_format_q;
  logic dynamic_address_q;
  logic online_format_q;
  logic online_address_q;
  // 端地址使用 25 位，以覆盖 20 位 L1 地址加张量长度后的进位。
  logic [24:0]          route_src0_end_q;
  logic [24:0]          route_src1_end_q;
  logic [24:0]          route_dst_end_q;
  logic [24:0]          route_mac_dst_end_q;
  logic [24:0]          route_src2_end_q;
  logic [24:0]          route_sum_dst_end_q;
  logic [24:0]          route_argmax_src_end_q;
  logic [24:0]          route_argmax_dst_end_q;
  logic [24:0]          route_online_src0_end_q;
  logic [24:0]          route_online_src1_end_q;
  logic [24:0]          route_online_dst_end_q;

  wire [63:0] route_src0_base = desc_i[64 +: 64];
  wire [63:0] route_src1_base = desc_i[128 +: 64];
  wire [63:0] route_src2_base = desc_i[192 +: 64];
  wire [63:0] route_dst_base = desc_i[256 +: 64];
  wire [63:0] route_aux0_base = desc_i[320 +: 64];
  wire [63:0] route_qparams_base = desc_i[16'ha0 * 8 +: 64];
  wire [31:0] route_numeric_cfg = desc_i[448 +: 32];
  wire [1:0] route_src0_dtype = route_numeric_cfg[1:0];
  wire [1:0] route_src1_dtype = route_numeric_cfg[3:2];
  wire [1:0] route_dst_dtype = route_numeric_cfg[7:6];
  wire [31:0] route_rows = desc_i[16'h40 * 8 +: 32];
  wire [31:0] route_length = desc_i[16'h44 * 8 +: 32];
  wire [31:0] route_valid_length = desc_i[16'h48 * 8 +: 32];
  wire [31:0] route_function = desc_i[16'h4c * 8 +: 32];
  wire [31:0] route_src0_stride = desc_i[16'h50 * 8 +: 32];
  wire [31:0] route_src1_stride = desc_i[16'h54 * 8 +: 32];
  wire [31:0] route_src2_stride = desc_i[16'h58 * 8 +: 32];
  wire [31:0] route_dst_stride = desc_i[16'h5c * 8 +: 32];
  wire [24:0] route_tensor_bytes =
      25'(route_rows[5:0]) * 25'(route_src0_stride[19:0]);
  wire [24:0] route_src0_end = {5'd0, route_src0_base[20:0]} +
                               route_tensor_bytes;
  wire [24:0] route_src1_end = {5'd0, route_src1_base[20:0]} +
                               route_tensor_bytes;
  wire [24:0] route_dst_end = {5'd0, route_dst_base[20:0]} +
                              route_tensor_bytes;
  wire [8:0] route_fp32_beats =
      {1'b0, route_length[8:1]} + {8'd0, route_length[0]};
  wire [20:0] route_fp32_stride = {8'd0, route_fp32_beats, 3'b000};
  wire route_mixed_fp16 = route_numeric_cfg[1:0] == NPU_DTYPE_INT16;
  wire [8:0] route_fp16_blocks =
      (route_length[8:0] + 9'd7) >> 3;
  wire [20:0] route_mixed_stride = route_mixed_fp16
      ? {7'd0, route_fp16_blocks, 4'b0000} : route_fp32_stride;
  wire reduce_mac_opcode = opcode_i == NPU_COMPLEX_FP32_REDUCE_MAC;
  wire mul_scale_opcode = opcode_i == NPU_COMPLEX_FP32_MUL_SCALE;
  wire mac_opcode = opcode_i == NPU_COMPLEX_FP32_MAC ||
      reduce_mac_opcode || mul_scale_opcode;
  wire mac_fp16_mode = mac_opcode && route_mixed_fp16;
  wire [20:0] route_mac_stride =
      mac_fp16_mode ? route_mixed_stride :
      reduce_mac_opcode && route_fp32_stride < 20'd64
          ? 20'd64 : route_fp32_stride;
  wire [24:0] route_mac_dst_end = {5'd0, route_dst_base[20:0]} +
      (reduce_mac_opcode ? {5'd0, route_mac_stride} : route_tensor_bytes);
  wire route_dst_src0_safe = route_dst_base == route_src0_base ||
      route_dst_end_q <= {5'd0, route_src0_base[20:0]} ||
      route_src0_end_q <= {5'd0, route_dst_base[20:0]};
  wire route_dst_src1_safe =
      route_dst_end_q <= {5'd0, route_src1_base[20:0]} ||
      route_src1_end_q <= {5'd0, route_dst_base[20:0]};
  wire route_mac_dst_src0_safe =
      route_mac_dst_end_q <= {5'd0, route_src0_base[20:0]} ||
      route_src0_end_q <= {5'd0, route_dst_base[20:0]};
  wire route_mac_dst_src1_safe =
      route_mac_dst_end_q <= {5'd0, route_src1_base[20:0]} ||
      route_src1_end_q <= {5'd0, route_dst_base[20:0]};
  wire [2:0] route_slice_role = desc_i[16'hac * 8 +: 3];
  wire [18:0] route_complex_meta = desc_i[16'hac * 8 +: 19];
  wire route_fp32_mac_i32 = desc_i[16'hac * 8];
  wire route_fp32_mac_row_scale = desc_i[16'hac * 8 + 1];
  wire route_fp32_mac_src1_feature = desc_i[16'hac * 8 + 2];
  wire [24:0] route_row_scale_bytes =
      {15'd0, route_rows[5:0], 4'b0000};
  wire [24:0] route_src2_end = {5'd0, route_src2_base[20:0]} +
                               route_row_scale_bytes;
  wire [24:0] route_sum_dst_bytes = {16'd0, route_rows[5:0], 3'b000};
  wire [24:0] route_sum_dst_end =
      {5'd0, route_dst_base[20:0]} + route_sum_dst_bytes;
  wire [4:0] route_argmax_tiles =
      route_length[8:4] + {4'd0, |route_length[3:0]};
  wire [24:0] route_argmax_src_end =
      {5'd0, route_src0_base[20:0]} +
      {14'd0, route_argmax_tiles, 6'b000000};
  wire [24:0] route_argmax_dst_end =
      {5'd0, route_dst_base[20:0]} + 25'd4;
  wire [2:0] route_quant_src0_bytes = dtype_bytes(route_src0_dtype);
  wire [2:0] route_quant_src1_bytes = dtype_bytes(route_src1_dtype);
  wire [2:0] route_quant_dst_bytes = dtype_bytes(route_dst_dtype);
  wire [24:0] route_quant_src0_size =
      25'(route_length[8:0]) * 25'(route_quant_src0_bytes);
  wire [24:0] route_quant_src1_size =
      25'(route_length[8:0]) * 25'(route_quant_src1_bytes);
  wire [24:0] route_quant_dst_size =
      25'(route_length[8:0]) * 25'(route_quant_dst_bytes);
  wire [24:0] route_quant_src0_end =
      {5'd0, route_src0_base[20:0]} + route_quant_src0_size;
  wire [24:0] route_quant_src1_end =
      {5'd0, route_src1_base[20:0]} + route_quant_src1_size;
  wire [24:0] route_quant_dst_end =
      {5'd0, route_dst_base[20:0]} + route_quant_dst_size;
  wire [24:0] route_quant_qparams_end =
      {5'd0, route_qparams_base[20:0]} + 25'd64;
  wire dynamic_opcode = opcode_i == NPU_COMPLEX_DYNAMIC_A8;
  wire route_dynamic_source_int8 = route_numeric_cfg[1:0] == NPU_DTYPE_INT8;
  wire [12:0] route_dynamic_length = route_length[12:0];
  wire [12:0] route_dynamic_src_beats =
      route_dynamic_source_int8
          ? ({3'd0, route_dynamic_length[12:3]} +
             {12'd0, |route_dynamic_length[2:0]})
          : ({1'b0, route_dynamic_length[12:1]} +
             {12'd0, route_dynamic_length[0]});
  wire [9:0] route_dynamic_dst_beats =
      route_dynamic_length[12:3] +
      {9'd0, |route_dynamic_length[2:0]};
  wire [24:0] route_dynamic_src_end = {5'd0, route_src0_base[20:0]} +
      {9'd0, route_dynamic_src_beats, 3'b000};
  wire [24:0] route_dynamic_dst_end = {5'd0, route_dst_base[20:0]} +
      {12'd0, route_dynamic_dst_beats, 3'b000};
  wire rms_a8_function = route_function == 32'd25;
  wire [12:0] route_rms_src_beats =
      {2'd0, route_dynamic_length[12:2]} +
      {12'd0, |route_dynamic_length[1:0]};
  wire [24:0] route_rms_src0_end = {5'd0, route_src0_base[20:0]} +
      {9'd0, route_rms_src_beats, 3'b000};
  wire [24:0] route_rms_src1_end = {5'd0, route_src1_base[20:0]} +
      {9'd0, route_rms_src_beats, 3'b000};
  wire [24:0] route_rms_src0_data_end =
      {5'd0, route_src0_base[20:0]} + {11'd0, route_dynamic_length, 1'b0};
  wire [24:0] route_rms_src1_data_end =
      {5'd0, route_src1_base[20:0]} + {11'd0, route_dynamic_length, 1'b0};
  wire [24:0] route_rms_state_end = {5'd0, route_src2_base[20:0]} + 25'd64;
  wire [24:0] route_rms_qparams_end =
      {5'd0, route_aux0_base[20:0]} + 25'd64;
  wire [24:0] route_rms_dst_end = {5'd0, route_dst_base[20:0]} +
      {12'd0, route_dynamic_dst_beats, 3'b000};
  wire [24:0] route_rms_dst_data_end =
      {5'd0, route_dst_base[20:0]} + {12'd0, route_dynamic_length};

  // The online attention reduction uses a distinct state record: scores are
  // packed FP32 values, V is a row-major 64-lane FP32 matrix, and dst points
  // at the 320-byte running (max,sum,numerator[64]) record.  Keep this route
  // separate from the generic FP32 streams so the state span is checked
  // rather than inferred from the score row stride.
  wire online_opcode = opcode_i == NPU_COMPLEX_ONLINE_SOFTMAX_PV;
  wire online_int16 = route_src0_dtype == NPU_DTYPE_INT16 &&
      route_src1_dtype == NPU_DTYPE_INT16 &&
      route_dst_dtype == NPU_DTYPE_INT32;
  wire online_raw = route_src0_dtype == NPU_DTYPE_INT32 &&
      route_src1_dtype == NPU_DTYPE_INT32 &&
      route_dst_dtype == NPU_DTYPE_INT32 &&
      route_complex_meta[16:7] == 10'd0;
  // INT16 metadata [6:0] is valid_length-1.  For raw FP32, zero preserves
  // the legacy full-chunk encoding; a nonzero value is the tail's actual
  // valid element count.  This permits one reusable 128-entry command body
  // to serve a short final FP32 history chunk without a fallback operator.
  wire [7:0] route_online_valid_length = online_int16
      ? ({1'b0, route_complex_meta[6:0]} + 8'd1)
      : (route_complex_meta[6:0] == 7'd0
          ? route_length[7:0] : {1'b0, route_complex_meta[6:0]});
  wire [1:0] route_online_stats_mode = desc_i[16'h9f * 8 +: 2];
  wire [24:0] route_online_src0_span =
      online_int16
          ? ((({16'd0, route_length[8:0]} + 25'd7) >> 3) << 4)
          : ((({16'd0, route_length[8:0]} + 25'd1) >> 1) << 3);
  wire [24:0] route_online_src0_end =
      {5'd0, route_src0_base[20:0]} + route_online_src0_span;
  wire [24:0] route_online_src1_span =
      online_int16
          ? {9'd0, route_length[8:0], 7'd0}
          : {8'd0, route_length[8:0], 8'd0};
  wire [24:0] route_online_src1_end =
      {5'd0, route_src1_base[20:0]} + route_online_src1_span;
  wire [24:0] route_online_dst_end =
      {5'd0, route_dst_base[20:0]} + 25'd320;
  wire route_online_reserved_zero =
      desc_i[340 +: 44] == 0 &&
      desc_i[16'h60 * 8 +: 63*8] == 0 &&
      // 0x9f carries the online stats mode and 0xac..0xae carries the
      // compact INT16 format/valid-length/exponent metadata.  Check only
      // the truly reserved bytes around those live fields; the previous
      // 0xa0..0xcb span accidentally included 0xac and rejected every
      // compact ONLINE_SOFTMAX_PV descriptor at runtime.
      desc_i[16'ha0 * 8 +: 12*8] == 0 &&
      desc_i[16'haf * 8 +: 29*8] == 0;
  wire online_format = online_opcode &&
      (online_raw ||
       (online_int16 && route_numeric_cfg == 32'h0000_108f &&
        route_online_valid_length <= route_length[7:0])) &&
      route_function == 32'd23 &&
      route_rows == 32'd1 && route_length >= 32'd1 &&
      route_length <= 32'd128 && route_valid_length == route_length &&
      route_online_valid_length >= 8'd1 &&
      route_online_valid_length <= route_length[7:0] &&
      route_src0_stride == (online_int16
          ? (((route_length + 32'd7) >> 3) << 4)
          : (((route_length + 32'd1) >> 1) << 3)) &&
      route_src1_stride == (online_int16 ? 32'd128 : 32'd256) &&
      route_src2_stride == 0 &&
      route_dst_stride == 32'd4 && route_online_stats_mode <= 2'd2 &&
      route_online_reserved_zero;
  wire online_address =
      route_src0_base[63:21] == 0 && route_src1_base[63:21] == 0 &&
      route_dst_base[63:21] == 0 && route_src2_base == 0 &&
      route_aux0_base == 0 && route_src0_base[2:0] == 0 &&
      route_src1_base[7:0] == 0 && route_dst_base[5:0] == 0;

  // 通用FP32重量化的连续整行；其他形状/格式继续由兼容控制器校验与执行。
  wire qfp32_compact=route_numeric_cfg[17];
  wire [24:0] qfp32_dst_bytes=qfp32_compact ? (25'(route_length[8:0])<<1) : route_quant_dst_size;
  wire [24:0] qfp32_dst_end={4'd0,route_dst_base[20:0]}+qfp32_dst_bytes;
  wire qfp32_format=opcode_i==NPU_COMPLEX_FP32_REQUANTIZE &&
    (route_numeric_cfg & 32'hfffd_ff3f)==32'h0001_9002 &&
    (route_dst_dtype==NPU_DTYPE_INT8 || route_dst_dtype==NPU_DTYPE_INT16) &&
    (!qfp32_compact || route_dst_dtype==NPU_DTYPE_INT8) && route_function==19 &&
    route_rows==1 && route_length>=16 && route_length<=256 &&
    ((qfp32_compact || route_dst_dtype==NPU_DTYPE_INT16) ? route_length[1:0]==0 : route_length[2:0]==0) &&
    route_src0_stride==(route_length<<2) && route_src1_stride==0 && route_src2_stride==0 &&
    route_dst_stride=={7'd0,qfp32_dst_bytes};
  wire qfp32_address=route_src0_base[63:21]==0 && route_dst_base[63:21]==0 &&
    route_qparams_base[63:21]==0 && route_src1_base==0 && route_src2_base==0 && route_aux0_base==0 &&
    route_src0_base[2:0]==0 && route_dst_base[2:0]==0 && route_qparams_base[5:0]==0 &&
    route_quant_src0_end<=25'h20_0000 && qfp32_dst_end<=25'h20_0000 &&
    route_quant_qparams_end<=25'h20_0000 &&
    (qfp32_dst_end<={4'd0,route_src0_base[20:0]} || route_quant_src0_end<={4'd0,route_dst_base[20:0]}) &&
    (qfp32_dst_end<={4'd0,route_qparams_base[20:0]} || route_quant_qparams_end<={4'd0,route_dst_base[20:0]});
  wire routed_fp32_requant_desc_valid=route_common_desc_q && route_reserved_qact_q && qfp32_format_q && qfp32_address_q;
  wire fp32_opcode = opcode_i == NPU_COMPLEX_FP32_ADD;
  wire sum_opcode = opcode_i == NPU_COMPLEX_FP32_SUM;
  wire mixed_fma_opcode = opcode_i == NPU_COMPLEX_MIXED_FMA;
  wire i2f_opcode = opcode_i == NPU_COMPLEX_I2F;
  wire conversion_f2i = i2f_opcode && route_complex_meta[5];
  wire mixed_opcode = mixed_fma_opcode || i2f_opcode || fp32_opcode ||
      mac_fp16_mode;
  wire mixed_input_fixed = (mixed_fma_opcode && route_complex_meta[0]) ||
      (i2f_opcode && !conversion_f2i);
  wire mixed_output_fixed = (mixed_fma_opcode && route_complex_meta[1]) ||
      conversion_f2i;

  // Every accelerated floating-point descriptor reserves the same header
  // gaps and bytes 0x60..0xab.  Form that wide zero reduction once, then add
  // only the opcode-specific control bytes below.  Keeping the shared term
  // explicit prevents separate wide trees at each registered validator.
  wire route_reserved_common_zero =
      desc_i[340 +: 44] == 0 && desc_i[404 +: 44] == 0 &&
      desc_i[16'h60 * 8 +: 76*8] == 0;
  wire route_reserved_full_tail_zero =
      desc_i[16'hac * 8 +: 32*8] == 0;
  // Quantized ACT owns 0xa0..0xa7 for qparams_base.  Keep the surrounding
  // descriptor bytes reserved without folding that live field into the
  // generic floating-point tail check.
  wire route_reserved_qact_zero =
      desc_i[340 +: 44] == 0 && desc_i[404 +: 44] == 0 &&
      desc_i[16'h60 * 8 +: 64*8] == 0 &&
      desc_i[16'ha8 * 8 +: 36*8] == 0;
  wire route_reserved_sum_mac_tail_zero =
      desc_i[16'hac * 8 + 3 +: 5] == 0 &&
      desc_i[16'had * 8 +: 31*8] == 0;
  wire route_reserved_mixed_tail_zero =
      (i2f_opcode ? route_complex_meta[18:6] == 0 :
       route_complex_meta[18:12] == 0) &&
      desc_i[16'haf * 8 +: 29*8] == 0;

  wire route_common_desc =
      desc_i[7:0] == 8'h01 && desc_i[15:8] == 8'h04 &&
      desc_i[31:16] == 16'd256 && desc_i[63:32] == 0 &&
      route_rows >= 1 && route_rows <= 32 &&
      route_length >= 1 && route_length <= 256 &&
      route_valid_length == route_length;

  /*
   * Compiler-generated Qwen RoPE rows are 64-bit aligned and contain an
   * integral number of four-pair blocks.  Those commands use the beat stream;
   * short, unaligned, or otherwise unusual legal commands keep the compatible
   * element controller below.
   */
  wire stream_format = opcode_i == NPU_COMPLEX_ROPE &&
      route_numeric_cfg == 32'h0000_10cf && route_function == 32'd15 &&
      route_length >= 8 && route_length[2:0] == 0 &&
      route_src0_stride == {22'd0, route_length[8:0], 1'b0} &&
      route_src1_stride == {22'd0, route_length[8:0], 1'b0} &&
      route_dst_stride == {22'd0, route_length[8:0], 1'b0};
  wire stream_address =
      route_src0_base[63:21] == 0 && route_src1_base[63:21] == 0 &&
      route_dst_base[63:21] == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0;
  // Function 26 tells the engine that an earlier function-3 tile using the
  // same QLT1 record has established the cached SiLU table.  Cache hits use
  // an eight-element beat pipeline; a miss falls back to the compatible
  // controller, which executes exactly the ordinary SiLU sequence.
  wire qact_stream_format = opcode_i == NPU_COMPLEX_ACT &&
      route_numeric_cfg == 32'h0001_9055 && route_function == 32'd26 &&
      route_rows == 32'd1 && route_length >= 8 &&
      route_length[2:0] == 0 &&
      route_src0_stride == {23'd0, route_length[8:0]} &&
      route_dst_stride == {23'd0, route_length[8:0]} &&
      route_src1_stride == 0 && route_src2_stride == 0;
  wire qact_stream_address =
      route_src0_base[63:21] == 0 && route_dst_base[63:21] == 0 &&
      route_qparams_base[63:21] == 0 && route_src1_base == 0 &&
      route_src2_base == 0 && route_src0_base[2:0] == 0 &&
      route_dst_base[2:0] == 0 && route_qparams_base[5:0] == 0;
  // The LM-head epilogue exposes sixteen packed INT8 columns in the first
  // sixteen bytes of each 64-byte Matrix C tile.  Eight-way compare reduction
  // consumes two L1 beats per tile and retains the first maximum across the
  // compiler's PARTIAL/FINAL vocabulary slices.
  wire argmax_stream_format = opcode_i == NPU_COMPLEX_ARGMAX &&
      route_numeric_cfg == 32'h0002_1095 && route_function == 32'd20 &&
      route_rows == 32'd1 && route_length >= 1 && route_length <= 256 &&
      route_valid_length == route_length &&
      route_src1_stride == 0 && route_src2_stride == 0 &&
      route_dst_stride == 32'd4 && route_slice_role <= 3'd2;
  wire argmax_stream_address =
      route_src0_base[63:21] == 0 && route_dst_base[63:21] == 0 &&
      route_src1_base == 0 && route_src2_base == 0 &&
      route_aux0_base == 0 && route_src0_base[5:0] == 0 &&
      route_dst_base[1:0] == 0;
  wire quant_stream_opcode =
      opcode_i == NPU_COMPLEX_ADD_RESCALE ||
      opcode_i == NPU_COMPLEX_MUL_RESCALE ||
      opcode_i == NPU_COMPLEX_REQUANTIZE;
  wire quant_stream_binary =
      opcode_i == NPU_COMPLEX_ADD_RESCALE ||
      opcode_i == NPU_COMPLEX_MUL_RESCALE;
  wire quant_stream_same_dtype =
      route_src0_dtype == route_src1_dtype &&
      route_src0_dtype == route_dst_dtype &&
      (route_dst_dtype == NPU_DTYPE_INT8 ||
       route_dst_dtype == NPU_DTYPE_INT16);
  wire quant_stream_requant_dtype =
      (route_src0_dtype == NPU_DTYPE_INT8 ||
       route_src0_dtype == NPU_DTYPE_INT16 ||
       route_src0_dtype == NPU_DTYPE_INT32) &&
      (route_dst_dtype == NPU_DTYPE_INT8 ||
       route_dst_dtype == NPU_DTYPE_INT16);
  wire quant_stream_format = quant_stream_opcode &&
      route_numeric_cfg[31:16] == 0 &&
      route_numeric_cfg[15:8] == 8'h90 &&
      route_function == (opcode_i == NPU_COMPLEX_ADD_RESCALE ? 32'd12 :
                         opcode_i == NPU_COMPLEX_MUL_RESCALE ? 32'd13 :
                                                                    32'd14) &&
      route_rows == 32'd1 && route_length >= 32'd16 &&
      (route_dst_dtype == NPU_DTYPE_INT8 ? route_length[2:0] == 0 :
                                           route_length[1:0] == 0) &&
      (quant_stream_binary ? quant_stream_same_dtype :
                             quant_stream_requant_dtype) &&
      route_src0_stride[31:25] == 0 &&
      route_src0_stride[24:0] == route_quant_src0_size &&
      route_src1_stride[31:25] == 0 &&
      route_src1_stride[24:0] ==
          (quant_stream_binary ? route_quant_src1_size : 25'd0) &&
      route_src2_stride == 0 &&
      route_dst_stride[31:25] == 0 &&
      route_dst_stride[24:0] == route_quant_dst_size;
  wire quant_stream_address =
      route_src0_base[63:21] == 0 && route_dst_base[63:21] == 0 &&
      route_qparams_base[63:21] == 0 &&
      (!quant_stream_binary || route_src1_base[63:21] == 0) &&
      (quant_stream_binary || route_src1_base == 0) &&
      route_src2_base == 0 && route_aux0_base == 0 &&
      route_src0_base[2:0] == 0 && route_dst_base[2:0] == 0 &&
      (!quant_stream_binary || route_src1_base[2:0] == 0) &&
      route_qparams_base[5:0] == 0;
  wire fp32_format =
      (route_numeric_cfg == 32'h0000_108a ||
       route_numeric_cfg == 32'h0000_10cf) && route_function == 32'd16 &&
      route_src0_stride == {12'd0, route_mixed_stride} &&
      route_src1_stride == {12'd0, route_mixed_stride} &&
      route_dst_stride == {12'd0, route_mixed_stride};
  wire fp32_address =
      route_src0_base[63:21] == 0 && route_src1_base[63:21] == 0 &&
      route_dst_base[63:21] == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0;
  wire sum_format =
      (route_numeric_cfg == 32'h0000_1082 ||
       route_numeric_cfg == 32'h0000_10c3 ||
       route_numeric_cfg == 32'h0000_1083) && route_function == 32'd17 &&
      route_src0_stride == {12'd0, route_mixed_stride} &&
      route_src1_stride == 0 && route_dst_stride == 32'd8 &&
      route_slice_role <= 3'd2 &&
      (route_slice_role == 0 || route_rows == 1);
  wire sum_address =
      route_src0_base[63:21] == 0 && route_dst_base[63:21] == 0 &&
      route_src1_base == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_dst_base[2:0] == 0;
  wire mac_format =
      route_numeric_cfg == (mac_fp16_mode ? 32'h0000_10cf :
          (route_fp32_mac_row_scale ? 32'h0000_10aa : 32'h0000_108a)) &&
      route_function == 32'd18 &&
      (!mac_fp16_mode || (!reduce_mac_opcode && !route_fp32_mac_i32 &&
        !route_fp32_mac_row_scale && !route_fp32_mac_src1_feature)) &&
      (!reduce_mac_opcode ||
       (route_fp32_mac_i32 && !route_fp32_mac_row_scale &&
        !route_fp32_mac_src1_feature)) &&
      (!mul_scale_opcode ||
       (route_fp32_mac_i32 && route_fp32_mac_row_scale &&
        route_fp32_mac_src1_feature && !mac_fp16_mode)) &&
      route_src0_stride == {12'd0, route_mac_stride} &&
      route_src1_stride == (route_fp32_mac_src1_feature
          ? 32'd0 : {12'd0, route_mac_stride}) &&
      route_dst_stride == {12'd0, route_mac_stride} &&
      route_src2_stride == (route_fp32_mac_row_scale ? 32'd16 : 32'd0);
  wire mac_address =
      route_src0_base[63:21] == 0 && route_src1_base[63:21] == 0 &&
      route_dst_base[63:21] == 0 &&
      (route_fp32_mac_row_scale
          ? route_src2_base[63:21] == 0 : route_src2_base == 0) &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0 &&
      (!route_fp32_mac_row_scale || route_src2_base[3:0] == 0) &&
      route_dst_base != route_src0_base &&
      route_dst_base != route_src1_base;
  wire mixed_format =
      ((mixed_fma_opcode && (route_numeric_cfg == 32'h0000_108a ||
                             route_numeric_cfg == 32'h0000_10cf)) ||
       (i2f_opcode && (route_numeric_cfg == 32'h0000_1082 ||
                       route_numeric_cfg == 32'h0000_10c3))) &&
      ((mixed_fma_opcode && route_function == 32'd21) ||
       (i2f_opcode && route_function == 32'd22)) &&
      route_src0_stride == {12'd0, route_mixed_stride} &&
      route_src1_stride == (i2f_opcode ? 32'd0 : {12'd0, route_mixed_stride}) &&
      route_dst_stride == {12'd0, route_mixed_stride};
  wire mixed_address = route_src2_base == 0 &&
      route_src0_base[63:21] == 0 &&
      (i2f_opcode ? route_src1_base == 0 : route_src1_base[63:21] == 0) &&
      route_dst_base[63:21] == 0 &&
      route_src0_base[2:0] == 0 &&
      (i2f_opcode || route_src1_base[2:0] == 0) &&
      route_dst_base[2:0] == 0 &&
      (i2f_opcode || (route_dst_base != route_src0_base &&
       route_dst_base != route_src1_base));
  wire plain_dynamic_format = dynamic_opcode && !rms_a8_function &&
      desc_i[7:0] == 8'h01 && desc_i[15:8] == 8'h04 &&
      desc_i[31:16] == 16'd256 && desc_i[63:32] == 0 &&
      (route_numeric_cfg == 32'h0001_1046 ||
       route_numeric_cfg == 32'h0001_1045) && route_function == 32'd24 &&
      route_rows == 32'd1 && route_length >= 1 && route_length <= 4864 &&
      route_valid_length == route_length &&
      route_src0_stride == {16'd0, route_dynamic_src_beats, 3'b000} &&
      route_src1_stride == 32'd64 && route_src2_stride == 0 &&
      route_dst_stride == {19'd0, route_dynamic_dst_beats, 3'b000};
  wire plain_dynamic_address = route_src0_base[63:21] == 0 &&
      route_src1_base[63:21] == 0 && route_src2_base == 0 &&
      route_dst_base[63:21] == 0 && route_src0_base[2:0] == 0 &&
      route_src1_base[5:0] == 0 && route_dst_base[2:0] == 0 &&
      route_dynamic_src_end <= 25'h20_0000 &&
      ({5'd0, route_src1_base[20:0]} + 25'd64) <= 25'h20_0000 &&
      route_dynamic_dst_end <= 25'h20_0000 &&
      (route_dynamic_dst_end <= {5'd0, route_src0_base[20:0]} ||
       route_dynamic_src_end <= {5'd0, route_dst_base[20:0]}) &&
      (route_dynamic_dst_end <= {5'd0, route_src1_base[20:0]} ||
       ({5'd0, route_src1_base[20:0]} + 25'd64) <=
        {5'd0, route_dst_base[20:0]});
  wire rms_a8_format = dynamic_opcode && rms_a8_function &&
      desc_i[7:0] == 8'h01 && desc_i[15:8] == 8'h04 &&
      desc_i[31:16] == 16'd256 && desc_i[63:32] == 0 &&
      route_numeric_cfg == 32'h0001_105f &&
      route_rows == 32'd1 && route_length >= 1 && route_length <= 4864 &&
      route_valid_length == route_length &&
      route_src0_stride == {16'd0, route_rms_src_beats, 3'b000} &&
      route_src1_stride == {16'd0, route_rms_src_beats, 3'b000} &&
      route_src2_stride == 32'd64 &&
      route_dst_stride == {19'd0, route_dynamic_dst_beats, 3'b000};
  wire rms_a8_address =
      route_src0_base[63:21] == 0 && route_src1_base[63:21] == 0 &&
      route_src2_base[63:21] == 0 && route_aux0_base[63:21] == 0 &&
      route_dst_base[63:21] == 0 &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_src2_base[5:0] == 0 && route_aux0_base[5:0] == 0 &&
      route_dst_base[2:0] == 0 &&
      route_rms_src0_end <= 25'h20_0000 &&
      route_rms_src1_end <= 25'h20_0000 &&
      route_rms_state_end <= 25'h20_0000 &&
      route_rms_qparams_end <= 25'h20_0000 &&
      route_rms_dst_end <= 25'h20_0000 &&
      (route_rms_src0_data_end <= {5'd0, route_src1_base[20:0]} ||
       route_rms_src1_data_end <= {5'd0, route_src0_base[20:0]}) &&
      (route_rms_src0_data_end <= {5'd0, route_src2_base[20:0]} ||
       route_rms_state_end <= {5'd0, route_src0_base[20:0]}) &&
      (route_rms_src0_data_end <= {5'd0, route_aux0_base[20:0]} ||
       route_rms_qparams_end <= {5'd0, route_src0_base[20:0]}) &&
      (route_rms_src1_data_end <= {5'd0, route_src2_base[20:0]} ||
       route_rms_state_end <= {5'd0, route_src1_base[20:0]}) &&
      (route_rms_src1_data_end <= {5'd0, route_aux0_base[20:0]} ||
       route_rms_qparams_end <= {5'd0, route_src1_base[20:0]}) &&
      (route_rms_state_end <= {5'd0, route_aux0_base[20:0]} ||
       route_rms_qparams_end <= {5'd0, route_src2_base[20:0]}) &&
      (route_rms_dst_data_end <= {5'd0, route_src0_base[20:0]} ||
       route_rms_src0_data_end <= {5'd0, route_dst_base[20:0]}) &&
      (route_rms_dst_data_end <= {5'd0, route_src1_base[20:0]} ||
       route_rms_src1_data_end <= {5'd0, route_dst_base[20:0]}) &&
      (route_rms_dst_data_end <= {5'd0, route_src2_base[20:0]} ||
       route_rms_state_end <= {5'd0, route_dst_base[20:0]}) &&
      (route_rms_dst_data_end <= {5'd0, route_aux0_base[20:0]} ||
       route_rms_qparams_end <= {5'd0, route_dst_base[20:0]});
  wire dynamic_format = rms_a8_function ? rms_a8_format : plain_dynamic_format;
  wire dynamic_address = rms_a8_function ? rms_a8_address : plain_dynamic_address;
  wire routed_rope_stream_eligible = route_common_desc_q && stream_format_q &&
      stream_address_q && route_src2_stride_zero_q &&
      route_reserved_common_q && route_reserved_full_tail_q &&
      route_src0_end_q <= 25'h20_0000 &&
      route_src1_end_q <= 25'h20_0000 && route_dst_end_q <= 25'h20_0000 &&
      route_dst_src0_safe && route_dst_src1_safe;
  wire routed_qact_stream_eligible = route_common_desc_q &&
      qact_stream_format_q && qact_stream_address_q &&
      route_reserved_qact_q &&
      route_src0_end_q <= 25'h20_0000 && route_dst_end_q <= 25'h20_0000 &&
      route_dst_src0_safe && qact_lut_cache_valid_i &&
      qact_lut_cache_params_addr_i == route_qparams_base[20:0];
  wire routed_argmax_stream_eligible = route_common_desc_q &&
      argmax_stream_format_q && argmax_stream_address_q &&
      route_reserved_common_q && route_reserved_sum_mac_tail_q &&
      route_argmax_src_end_q <= 25'h20_0000 &&
      route_argmax_dst_end_q <= 25'h20_0000 &&
      (route_argmax_dst_end_q <= {5'd0, route_src0_base[20:0]} ||
       route_argmax_src_end_q <= {5'd0, route_dst_base[20:0]});
  wire routed_quant_stream_eligible = route_common_desc_q &&
      quant_stream_format_q && quant_stream_address_q &&
      route_reserved_qact_q &&
      route_quant_src0_end <= 25'h20_0000 &&
      (!quant_stream_binary || route_quant_src1_end <= 25'h20_0000) &&
      route_quant_dst_end <= 25'h20_0000 &&
      route_quant_qparams_end <= 25'h20_0000 &&
      (route_quant_dst_end <= {5'd0, route_src0_base[20:0]} ||
       route_quant_src0_end <= {5'd0, route_dst_base[20:0]} ||
       (!quant_stream_binary && route_dst_base == route_src0_base &&
        route_quant_dst_size == route_quant_src0_size)) &&
      (!quant_stream_binary ||
       route_quant_dst_end <= {5'd0, route_src1_base[20:0]} ||
       route_quant_src1_end <= {5'd0, route_dst_base[20:0]});
  wire routed_stream_eligible = routed_rope_stream_eligible ||
                                routed_qact_stream_eligible ||
                                routed_argmax_stream_eligible ||
                                routed_quant_stream_eligible;
  wire routed_fp32_desc_valid = route_common_desc_q && fp32_format_q &&
      fp32_address_q && route_src2_stride_zero_q &&
      route_reserved_common_q && route_reserved_full_tail_q &&
      route_src0_end_q <= 25'h20_0000 &&
      route_src1_end_q <= 25'h20_0000 && route_dst_end_q <= 25'h20_0000 &&
      route_dst_src0_safe &&
      (route_dst_src1_safe || route_dst_base == route_src1_base);
  wire routed_sum_desc_valid = route_common_desc_q && sum_format_q &&
      sum_address_q && route_src2_stride_zero_q &&
      route_reserved_common_q && route_reserved_sum_mac_tail_q &&
      route_src0_end_q <= 25'h20_0000 &&
      route_sum_dst_end_q <= 25'h20_0000 &&
      (route_sum_dst_end_q <= {5'd0, route_src0_base[20:0]} ||
       route_src0_end_q <= {5'd0, route_dst_base[20:0]});
  wire routed_mac_desc_valid = route_common_desc_q && mac_format_q &&
      mac_address_q && route_reserved_common_q &&
      route_reserved_sum_mac_tail_q &&
      route_src0_end_q <= 25'h20_0000 &&
      route_src1_end_q <= 25'h20_0000 &&
      route_mac_dst_end_q <= 25'h20_0000 &&
      (!route_fp32_mac_row_scale || route_src2_end_q <= 25'h20_0000) &&
      route_mac_dst_src0_safe && route_mac_dst_src1_safe;
  wire routed_mixed_desc_valid = route_common_desc_q && mixed_format_q &&
      mixed_address_q && route_src2_stride_zero_q &&
      route_reserved_common_q && route_reserved_mixed_tail_q &&
      route_src0_end_q <= 25'h20_0000 &&
      (i2f_opcode || route_src1_end_q <= 25'h20_0000) &&
      route_dst_end_q <= 25'h20_0000 &&
      (i2f_opcode || (route_dst_src0_safe && route_dst_src1_safe));
  wire routed_dynamic_desc_valid = dynamic_format_q && dynamic_address_q &&
      route_reserved_common_q && route_reserved_full_tail_q;
  wire routed_online_desc_valid = online_format_q && online_address_q &&
      route_online_src0_end_q <= 25'h20_0000 &&
      route_online_src1_end_q <= 25'h20_0000 &&
      route_online_dst_end_q <= 25'h20_0000 &&
      (route_online_src0_end_q <= {5'd0, route_src1_base[20:0]} ||
       route_online_src1_end_q <= {5'd0, route_src0_base[20:0]}) &&
      (route_online_src0_end_q <= {5'd0, route_dst_base[20:0]} ||
       route_online_dst_end_q <= {5'd0, route_src0_base[20:0]}) &&
      (route_online_src1_end_q <= {5'd0, route_dst_base[20:0]} ||
       route_online_dst_end_q <= {5'd0, route_src1_base[20:0]});


  // Snapshot the first validation stage; the next cycle consumes it without changing route latency.
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      route_src0_end_q <= 25'd0;
      route_src1_end_q <= 25'd0;
      route_dst_end_q <= 25'd0;
      route_mac_dst_end_q <= 25'd0;
      route_src2_end_q <= 25'd0;
      route_sum_dst_end_q <= 25'd0;
      route_argmax_src_end_q <= 25'd0;
      route_argmax_dst_end_q <= 25'd0;
      route_online_src0_end_q <= 25'd0;
      route_online_src1_end_q <= 25'd0;
      route_online_dst_end_q <= 25'd0;
    end else if (snapshot_capture_i) begin
      route_common_desc_q <= route_common_desc;
      stream_format_q <= stream_format;
      stream_address_q <= stream_address;
      quant_stream_format_q <= quant_stream_format;
      quant_stream_address_q <= quant_stream_address;
      qact_stream_format_q <= qact_stream_format;
      qact_stream_address_q <= qact_stream_address;
      argmax_stream_format_q <= argmax_stream_format;
      argmax_stream_address_q <= argmax_stream_address;
      fp32_format_q <= fp32_format;
      fp32_address_q <= fp32_address;
      sum_format_q <= sum_format;
      sum_address_q <= sum_address;
      mac_format_q <= mac_format;
      mac_address_q <= mac_address;
      mixed_format_q <= mixed_format;
      mixed_address_q <= mixed_address;
      route_reserved_common_q <= route_reserved_common_zero;
      route_reserved_full_tail_q <= route_reserved_full_tail_zero;
      route_reserved_qact_q <= route_reserved_qact_zero;
      route_reserved_sum_mac_tail_q <= route_reserved_sum_mac_tail_zero;
      route_reserved_mixed_tail_q <= route_reserved_mixed_tail_zero;
      route_src2_stride_zero_q <= route_src2_stride == 0;
      qfp32_format_q<=qfp32_format; qfp32_address_q<=qfp32_address;
      dynamic_format_q <= dynamic_format;
      dynamic_address_q <= dynamic_address;
      online_format_q <= online_format;
      online_address_q <= online_address;
      route_src0_end_q <= route_src0_end;
      route_src1_end_q <= route_src1_end;
      route_dst_end_q <= route_dst_end;
      route_mac_dst_end_q <= route_mac_dst_end;
      route_src2_end_q <= route_src2_end;
      route_sum_dst_end_q <= route_sum_dst_end;
      route_argmax_src_end_q <= route_argmax_src_end;
      route_argmax_dst_end_q <= route_argmax_dst_end;
      route_online_src0_end_q <= route_online_src0_end;
      route_online_src1_end_q <= route_online_src1_end;
      route_online_dst_end_q <= route_online_dst_end;
    end
  end

  always_comb begin
    result_o = '0;
    result_o.route_src0_base = route_src0_base;
    result_o.route_src1_base = route_src1_base;
    result_o.route_src2_base = route_src2_base;
    result_o.route_dst_base = route_dst_base;
    result_o.route_aux0_base = route_aux0_base;
    result_o.route_qparams_base = route_qparams_base;
    result_o.route_src0_dtype = route_src0_dtype;
    result_o.route_src1_dtype = route_src1_dtype;
    result_o.route_dst_dtype = route_dst_dtype;
    result_o.route_rows = route_rows;
    result_o.route_length = route_length;
    result_o.route_src0_stride = route_src0_stride;
    result_o.route_src1_stride = route_src1_stride;
    result_o.route_src2_stride = route_src2_stride;
    result_o.route_src0_end = route_src0_end;
    result_o.route_src1_end = route_src1_end;
    result_o.route_dst_end = route_dst_end;
    result_o.route_fp32_stride = route_fp32_stride;
    result_o.route_mixed_fp16 = route_mixed_fp16;
    result_o.route_mixed_stride = route_mixed_stride;
    result_o.reduce_mac_opcode = reduce_mac_opcode;
    result_o.mul_scale_opcode = mul_scale_opcode;
    result_o.mac_opcode = mac_opcode;
    result_o.mac_fp16_mode = mac_fp16_mode;
    result_o.route_mac_stride = route_mac_stride;
    result_o.route_mac_dst_end = route_mac_dst_end;
    result_o.route_slice_role = route_slice_role;
    result_o.route_complex_meta = route_complex_meta;
    result_o.route_fp32_mac_i32 = route_fp32_mac_i32;
    result_o.route_fp32_mac_row_scale = route_fp32_mac_row_scale;
    result_o.route_src2_end = route_src2_end;
    result_o.route_sum_dst_end = route_sum_dst_end;
    result_o.route_argmax_src_end = route_argmax_src_end;
    result_o.route_argmax_dst_end = route_argmax_dst_end;
    result_o.dynamic_opcode = dynamic_opcode;
    result_o.routed_fp32_requant_desc_valid=routed_fp32_requant_desc_valid;
    result_o.route_dynamic_source_int8 = route_dynamic_source_int8;
    result_o.route_dynamic_length = route_dynamic_length;
    result_o.rms_a8_function = rms_a8_function;
    result_o.online_int16 = online_int16;
    result_o.route_online_valid_length = route_online_valid_length;
    result_o.route_online_stats_mode = route_online_stats_mode;
    result_o.route_online_src0_end = route_online_src0_end;
    result_o.route_online_src1_end = route_online_src1_end;
    result_o.route_online_dst_end = route_online_dst_end;
    result_o.online_format = online_format;
    result_o.online_address = online_address;
    result_o.fp32_opcode = fp32_opcode;
    result_o.sum_opcode = sum_opcode;
    result_o.mixed_fma_opcode = mixed_fma_opcode;
    result_o.i2f_opcode = i2f_opcode;
    result_o.conversion_f2i = conversion_f2i;
    result_o.mixed_opcode = mixed_opcode;
    result_o.mixed_input_fixed = mixed_input_fixed;
    result_o.mixed_output_fixed = mixed_output_fixed;
    result_o.route_reserved_common_zero = route_reserved_common_zero;
    result_o.route_reserved_full_tail_zero = route_reserved_full_tail_zero;
    result_o.route_reserved_qact_zero = route_reserved_qact_zero;
    result_o.route_reserved_sum_mac_tail_zero = route_reserved_sum_mac_tail_zero;
    result_o.route_reserved_mixed_tail_zero = route_reserved_mixed_tail_zero;
    result_o.route_common_desc = route_common_desc;
    result_o.stream_format = stream_format;
    result_o.stream_address = stream_address;
    result_o.qact_stream_format = qact_stream_format;
    result_o.qact_stream_address = qact_stream_address;
    result_o.argmax_stream_format = argmax_stream_format;
    result_o.argmax_stream_address = argmax_stream_address;
    result_o.quant_stream_format = quant_stream_format;
    result_o.quant_stream_address = quant_stream_address;
    result_o.fp32_format = fp32_format;
    result_o.fp32_address = fp32_address;
    result_o.sum_format = sum_format;
    result_o.sum_address = sum_address;
    result_o.mac_format = mac_format;
    result_o.mac_address = mac_address;
    result_o.mixed_format = mixed_format;
    result_o.mixed_address = mixed_address;
    result_o.dynamic_format = dynamic_format;
    result_o.dynamic_address = dynamic_address;
    result_o.routed_qact_stream_eligible = routed_qact_stream_eligible;
    result_o.routed_argmax_stream_eligible = routed_argmax_stream_eligible;
    result_o.routed_quant_stream_eligible = routed_quant_stream_eligible;
    result_o.routed_stream_eligible = routed_stream_eligible;
    result_o.routed_fp32_desc_valid = routed_fp32_desc_valid;
    result_o.routed_sum_desc_valid = routed_sum_desc_valid;
    result_o.routed_mac_desc_valid = routed_mac_desc_valid;
    result_o.routed_mixed_desc_valid = routed_mixed_desc_valid;
    result_o.routed_dynamic_desc_valid = routed_dynamic_desc_valid;
    result_o.routed_online_desc_valid = routed_online_desc_valid;
  end
endmodule
