module npu_complex_desc_decode (
  input logic [1631:0] desc_i,
  output npu_complex_desc_decode_pkg::npu_complex_desc_fields_t fields_o
);
  import npu_complex_desc_decode_pkg::*;

  // 只做静态 descriptor 位域切片，不锁存数据、不参与任务握手。
  always_comb begin
    fields_o = '0;
    fields_o.desc_version = desc_i[7:0];
    fields_o.desc_type = desc_i[15:8];
    fields_o.desc_bytes = desc_i[31:16];
    fields_o.src0_base = desc_i[64 +: 64];
    fields_o.src1_base = desc_i[128 +: 64];
    fields_o.src2_base = desc_i[192 +: 64];
    fields_o.dst_base = desc_i[256 +: 64];
    fields_o.aux0_addr_high = desc_i[341 +: 43];
    fields_o.aux1_addr_high = desc_i[405 +: 43];
    fields_o.numeric_cfg = desc_i[448 +: 32];
    fields_o.function_mode = desc_i[16'h4c * 8 +: 32];
    fields_o.src0_scale_bits = desc_i[16'h70 * 8 +: 32];
    fields_o.src1_scale_bits = desc_i[16'h74 * 8 +: 32];
    fields_o.src2_scale_bits = desc_i[16'h78 * 8 +: 32];
    fields_o.dst_scale_bits = desc_i[16'h7c * 8 +: 32];
    fields_o.rows = desc_i[16'h40 * 8 +: 32];
    fields_o.length = desc_i[16'h44 * 8 +: 32];
    fields_o.valid_length = desc_i[16'h48 * 8 +: 32];
    fields_o.src0_row_stride = desc_i[16'h50 * 8 +: 21];
    fields_o.src1_row_stride = desc_i[16'h54 * 8 +: 21];
    fields_o.src2_row_stride = desc_i[16'h58 * 8 +: 21];
    fields_o.dst_row_stride = desc_i[16'h5c * 8 +: 21];
    fields_o.src0_row_stride_high = |desc_i[16'h50 * 8 + 21 +: 11];
    fields_o.src1_row_stride_high = |desc_i[16'h54 * 8 + 21 +: 11];
    fields_o.src2_row_stride_high = |desc_i[16'h58 * 8 + 21 +: 11];
    fields_o.dst_row_stride_high = |desc_i[16'h5c * 8 + 21 +: 11];
    fields_o.mask_base = desc_i[16'h60 * 8 +: 64];
    fields_o.mask_row_stride = desc_i[16'h68 * 8 +: 32];
    fields_o.mask_mode = desc_i[16'h6c * 8 +: 32];
    fields_o.src0_zero_point = $signed(desc_i[16'h80 * 8 +: 32]);
    fields_o.src1_zero_point = $signed(desc_i[16'h84 * 8 +: 32]);
    fields_o.src2_zero_point = $signed(desc_i[16'h88 * 8 +: 32]);
    fields_o.dst_zero_point = $signed(desc_i[16'h8c * 8 +: 32]);
    fields_o.epsilon_bits = desc_i[16'h90 * 8 +: 32];
    fields_o.input_clip_min_bits = desc_i[16'h94 * 8 +: 32];
    fields_o.input_clip_max_bits = desc_i[16'h98 * 8 +: 32];
    fields_o.approx_mode = desc_i[16'h9c * 8 +: 8];
    fields_o.overflow_mode = desc_i[16'h9d * 8 +: 8];
    fields_o.all_mask_mode = desc_i[16'h9e * 8 +: 8];
    fields_o.stats_mode = desc_i[16'h9f * 8 +: 8];
    fields_o.query_position_base = desc_i[16'hb4 * 8 +: 32];
    fields_o.key_position_base = desc_i[16'hb8 * 8 +: 32];
    fields_o.query_position_step = desc_i[16'hbc * 8 +: 32];
    fields_o.scratch_request_elems = desc_i[16'hb0 * 8 +: 32];
    fields_o.qparams_base = desc_i[16'ha0 * 8 +: 64];
    fields_o.src1_broadcast = desc_i[16'had * 8 +: 8];
    fields_o.valid_length_base = desc_i[16'hc0 * 8 +: 64];
    fields_o.valid_length_stride = desc_i[16'hc8 * 8 +: 32];
    fields_o.slice_role = desc_i[16'hac * 8 +: 3];
  end
endmodule
