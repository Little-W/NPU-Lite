module npu_matrix_scalar_engine (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          local_psum_valid_o,

  output logic          pe_req_valid_o,
  input  logic          pe_req_ready_i,
  output logic [10:0]   pe_req_local_tag_o,
  output logic          pe_req_elementwise_o,
  output logic [1:0]    pe_req_dtype_a_o,
  output logic [1:0]    pe_req_dtype_b_o,
  output logic [3:0]    pe_req_group_enable_o,
  output logic [255:0]  pe_req_operand_a_o,
  output logic [255:0]  pe_req_operand_b_o,
  input  logic          pe_rsp_valid_i,
  input  logic [10:0]   pe_rsp_local_tag_i,
  input  logic          pe_rsp_elementwise_i,
  input  logic [1:0]    pe_rsp_dtype_a_i,
  input  logic [1:0]    pe_rsp_dtype_b_i,
  input  logic [3:0]    pe_rsp_group_enable_i,
  input  logic          pe_rsp_pair_valid_i,
  input  logic          pe_rsp_error_i,
  input  logic [255:0]  pe_rsp_dot_contributions_i,
  input  logic [4:0]    pe_rsp_element_count_i,
  input  logic [511:0]  pe_rsp_elements_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [19:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i
);

  import npu_engine_pkg::*;

  localparam logic [31:0] MATRIX_MT = 32'd8;
  localparam logic [31:0] MATRIX_KT = 32'd16;
  localparam logic [31:0] MATRIX_NT = 32'd8;
  localparam logic [10:0] SCALAR_PE_TAG = 11'h001;

  typedef enum logic [5:0] {
    ST_IDLE,
    ST_CHECK,
    ST_START_OUTPUT,
    ST_A_REQ,
    ST_A_RSP,
    ST_B_REQ,
    ST_B_RSP,
    ST_MAC_MUL,
    ST_MAC_ACC,
    ST_SRC2_REQ,
    ST_SRC2_RSP,
    ST_BIAS_REQ,
    ST_BIAS_RSP,
    ST_REQUANT_REQ,
    ST_REQUANT_RSP,
    ST_EPILOGUE,
    ST_EP_MUL,
    ST_EP_SHIFT,
    ST_EP_CLIP,
    ST_WRITE_REQ,
    ST_WRITE_RSP,
    ST_DONE,
    ST_EP_ABS,
    ST_EP_ROUND,
    ST_EP_INCREMENT,
    ST_EP_SIGN,
    ST_EP_NARROW,
    ST_EP_ZERO_POINT,
    ST_OUTPUT_CHECK,
    ST_ADVANCE_OUTPUT,
    ST_LOCAL_PSUM_READ,
    ST_LOCAL_PSUM_USE,
    ST_LOCAL_PSUM_WRITE,
    ST_MAC_COMMIT,
    ST_MAC_COMMIT_HOLD
  } state_t;

  state_t state_q;
  logic [2047:0] desc_q;
  logic [7:0] opcode_q;
  logic [31:0] batch_q;
  logic [31:0] row_q;
  logic [31:0] col_q;
  logic [31:0] k_q;
  logic [31:0] b_n_tiles_q;
  logic [63:0] a_batch_base_cursor_q;
  logic [63:0] b_batch_base_cursor_q;
  logic [63:0] c_batch_base_cursor_q;
  logic [63:0] src2_batch_base_cursor_q;
  logic [63:0] a_row_start_q;
  logic [63:0] b_col_start_q;
  logic [63:0] c_row_start_q;
  logic [63:0] src2_row_start_q;
  logic [63:0] a_addr_q;
  logic [63:0] b_addr_q;
  logic [63:0] c_addr_q;
  logic [63:0] src2_addr_q;
  logic [63:0] bias_addr_q;
  logic [47:0] requant_addr_q;
  /* A/B reads are byte/halfword addressed but the L1 interface returns a
   * complete 64-bit beat.  Keep the last beat on each side so adjacent K
   * elements do not reissue the same aligned read.  This is deliberately a
   * one-entry cache: it adds no queueing state and is invalidated at each
   * task boundary, while covering the common contiguous GEMM access. */
  logic a_beat_cache_valid_q;
  logic [63:0] a_beat_cache_addr_q;
  logic [63:0] a_beat_cache_data_q;
  logic b_beat_cache_valid_q;
  logic [63:0] b_beat_cache_addr_q;
  logic [63:0] b_beat_cache_data_q;
  logic mac_last_q;
  logic mac_use_src2_q;
  logic mac_use_local_psum_q;
  logic mac_bias_enable_q;
  logic mac_requant_enable_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;
  logic local_psum_valid_q;
  logic local_psum_has_data_q;
  logic local_psum_dirty_q;
  logic [31:0] local_psum_m_q;
  logic [31:0] local_psum_n_q;
  logic [31:0] local_psum_ldc_q;
  logic [63:0] local_psum_c_base_q;
  logic signed [127:0] requant_product_q;
  logic dp_local_psum_overflow;
  logic requant_mul_phase_q;
  logic dp_requant_shift_positive;
  logic dp_epilogue_clip_overflow;
  logic dp_pe_req_valid;
  logic [10:0] dp_pe_req_local_tag;
  logic dp_pe_req_elementwise;
  logic [1:0] dp_pe_req_dtype_a;
  logic [1:0] dp_pe_req_dtype_b;
  logic [3:0] dp_pe_req_group_enable;
  logic [255:0] dp_pe_req_operand_a;
  logic [255:0] dp_pe_req_operand_b;
  logic [63:0] dp_write_wdata;
  logic [7:0] dp_write_wstrb;
  logic signed [63:0] epilogue_value_q;

  wire [7:0] desc_version = desc_q[7:0];
  wire [7:0] desc_type = desc_q[15:8];
  wire [15:0] desc_bytes = desc_q[31:16];
  wire [63:0] a_base = desc_q[64 +: 64];
  wire [63:0] b_base = desc_q[128 +: 64];
  wire [63:0] src2_base = desc_q[192 +: 64];
  wire [63:0] c_base = desc_q[256 +: 64];
  wire [63:0] bias_base = desc_q[320 +: 64];
  wire [63:0] requant_base = desc_q[384 +: 64];
  wire [31:0] numeric_cfg = desc_q[448 +: 32];
  wire [1:0] a_dtype = numeric_cfg[1:0];
  wire [1:0] b_dtype = numeric_cfg[3:2];
  wire [1:0] src2_dtype = numeric_cfg[5:4];
  wire [1:0] c_dtype = numeric_cfg[7:6];
  wire [1:0] round_mode = numeric_cfg[11:10];
  wire unused_numeric_cfg = ^numeric_cfg[16:12];
  wire unused_command_id = ^command_id_i;
  wire unused_requant_product = ^requant_product_q;
  wire unused_epilogue_value = ^epilogue_value_q;
  wire unused_pe_rsp_payload = ^{
    pe_rsp_dot_contributions_i,
    pe_rsp_elements_i[511:32]
  };
  wire unused_desc_fields = ^{
    desc_q[2047:1424],
    desc_q[1215:1200],
    desc_q[511:480],
    desc_q[63:32]
  };

  wire [31:0] matrix_m = desc_q[16'h40 * 8 +: 32];
  wire [31:0] matrix_n = desc_q[16'h44 * 8 +: 32];
  wire [31:0] matrix_k = desc_q[16'h48 * 8 +: 32];
  wire [31:0] batch_count = desc_q[16'h4c * 8 +: 32];
  wire [31:0] last_valid_m = desc_q[16'h50 * 8 +: 32];
  wire [31:0] last_valid_n = desc_q[16'h54 * 8 +: 32];
  wire [31:0] last_valid_k = desc_q[16'h58 * 8 +: 32];
  wire [31:0] matrix_flags = desc_q[16'h5c * 8 +: 32];
  wire [31:0] lda_bytes = desc_q[16'h60 * 8 +: 32];
  wire [31:0] ldb_bytes = desc_q[16'h64 * 8 +: 32];
  wire [31:0] ldc_bytes = desc_q[16'h68 * 8 +: 32];
  wire [31:0] bias_stride_bytes = desc_q[16'h6c * 8 +: 32];
  wire [63:0] a_batch_stride = desc_q[16'h70 * 8 +: 64];
  wire [63:0] b_batch_stride = desc_q[16'h78 * 8 +: 64];
  wire [63:0] c_batch_stride = desc_q[16'h80 * 8 +: 64];
  wire [63:0] src2_batch_stride = desc_q[16'h88 * 8 +: 64];
  wire [7:0] a_pack_format = desc_q[16'h90 * 8 +: 8];
  wire [7:0] b_pack_format = desc_q[16'h91 * 8 +: 8];
  wire [7:0] c_pack_format = desc_q[16'h92 * 8 +: 8];
  wire [7:0] pack_version = desc_q[16'h93 * 8 +: 8];
  wire [7:0] overflow_mode = desc_q[16'h94 * 8 +: 8];
  wire [7:0] activation_mode = desc_q[16'h95 * 8 +: 8];
  wire signed [31:0] output_zero_point =
    desc_q[16'h98 * 8 +: 32];
  wire [31:0] requant_count = desc_q[16'h9c * 8 +: 32];
  wire [31:0] bias_count = desc_q[16'ha0 * 8 +: 32];
  wire [7:0] requant_mode = desc_q[16'ha4 * 8 +: 8];
  wire [7:0] residual_mode = desc_q[16'ha5 * 8 +: 8];
  wire [7:0] requant_entry_bytes = desc_q[16'ha6 * 8 +: 8];
  wire [31:0] requant_region_bytes = desc_q[16'ha8 * 8 +: 32];
  wire inline_requant = desc_q[16'hb0 * 8];
  wire [7:0] inline_requant_shift = desc_q[16'hb1 * 8 +: 8];

  wire transpose_a = matrix_flags[0];
  wire transpose_b = matrix_flags[1];
  wire bias_enable = matrix_flags[2];
  wire residual_enable = matrix_flags[3];
  wire relu_enable = matrix_flags[4];
  wire requant_enable = matrix_flags[5];
  wire accum_from_src2 = matrix_flags[6];
  wire final_output = matrix_flags[7];
  wire local_psum_opcode =
    opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD ||
    (
      opcode_q == NPU_MATRIX_GEMM_ACCUM &&
      local_psum_valid_q
    );
  wire local_psum_match =
    local_psum_valid_q &&
    local_psum_m_q == matrix_m &&
    local_psum_n_q == matrix_n &&
    local_psum_ldc_q == ldc_bytes &&
    local_psum_c_base_q == c_base;
  wire [11:0] local_psum_index = {
    row_q[5:0], col_q[5:0]
  };
  wire zero_local_desc_valid =
    matrix_m != 0 && matrix_m <= 32'd64 &&
    matrix_n != 0 && matrix_n <= 32'd64 &&
    matrix_k == 0 &&
    batch_count == 1 &&
    c_dtype == NPU_DTYPE_INT32 &&
    c_pack_format == 8'd4 &&
    ldc_bytes >= (matrix_n << 2) &&
    ldc_bytes[1:0] == 0 &&
    c_base[63:20] == 0;
  wire [13:0] zero_local_progress =
    matrix_m[6:0] * matrix_n[6:0];
  assign local_psum_valid_o = local_psum_valid_q;

  function automatic logic opcode_known(input logic [7:0] opcode);
    return opcode >= NPU_MATRIX_GEMM &&
           opcode <= NPU_MATRIX_GEMM_ACCUM_HOLD;
  endfunction

  function automatic logic [31:0] expected_tail(
    input logic [31:0] size,
    input logic [31:0] tile
  );
    if (size == 0)
      return 32'd0;
    if ((size % tile) == 0)
      return tile;
    return size % tile;
  endfunction

  wire b_is_tiled =
    b_pack_format == 8'd2 || b_pack_format == 8'd6;
  wire [63:0] a_k_delta =
    transpose_a ? {32'd0, lda_bytes} :
    {61'd0, dtype_bytes(a_dtype)};
  wire [63:0] a_row_delta =
    transpose_a ? {61'd0, dtype_bytes(a_dtype)} :
    {32'd0, lda_bytes};
  wire [63:0] b_linear_k_delta =
    transpose_b ? {61'd0, dtype_bytes(b_dtype)} :
    {32'd0, ldb_bytes};
  wire [63:0] b_linear_col_delta =
    transpose_b ? {32'd0, ldb_bytes} :
    {61'd0, dtype_bytes(b_dtype)};
  wire [63:0] b_tiled_inner_k_delta =
    b_dtype == NPU_DTYPE_INT16 ? 64'd16 : 64'd8;
  wire [63:0] b_tiled_wrap_elements =
    ({32'd0, b_n_tiles_q} << 7) - 64'd120;
  wire [63:0] b_tiled_wrap_delta =
    b_dtype == NPU_DTYPE_INT16 ?
      (b_tiled_wrap_elements << 1) :
      b_tiled_wrap_elements;
  wire [63:0] b_k_delta =
    b_is_tiled ?
      (k_q[3:0] == 4'd15 ?
        b_tiled_wrap_delta : b_tiled_inner_k_delta) :
      b_linear_k_delta;
  wire [63:0] b_tiled_col_delta =
    col_q[2:0] == 3'd7 ?
      (b_dtype == NPU_DTYPE_INT16 ? 64'd242 : 64'd121) :
      {61'd0, dtype_bytes(b_dtype)};
  wire [63:0] b_col_delta =
    b_is_tiled ? b_tiled_col_delta : b_linear_col_delta;
  wire a_addr_valid =
    a_addr_q[63:20] == 0 &&
    !crosses_beat(a_addr_q[2:0], a_dtype);
  wire b_addr_valid =
    b_addr_q[63:20] == 0 &&
    !crosses_beat(b_addr_q[2:0], b_dtype);
  wire c_addr_valid =
    c_addr_q[63:20] == 0 &&
    !crosses_beat(c_addr_q[2:0], c_dtype);
  wire src2_addr_valid =
    src2_addr_q[63:20] == 0 &&
    !crosses_beat(src2_addr_q[2:0], NPU_DTYPE_INT32);
  wire bias_addr_valid =
    bias_addr_q[63:20] == 0 &&
    !crosses_beat(bias_addr_q[2:0], NPU_DTYPE_INT32);
  wire requant_addr_valid =
    requant_addr_q[47:20] == 0 &&
    requant_addr_q[2:0] == 0;
  wire [63:0] a_beat_addr = {a_addr_q[63:3], 3'b000};
  wire [63:0] b_beat_addr = {b_addr_q[63:3], 3'b000};
  wire a_beat_cache_hit = a_beat_cache_valid_q &&
    a_beat_cache_addr_q == a_beat_addr;
  wire b_beat_cache_hit = b_beat_cache_valid_q &&
    b_beat_cache_addr_q == b_beat_addr;
  wire [63:0] datapath_l1_rdata =
    (state_q == ST_A_REQ && a_beat_cache_hit) ?
      a_beat_cache_data_q :
    (state_q == ST_B_REQ && b_beat_cache_hit) ?
      b_beat_cache_data_q :
    l1_rsp_rdata_i;
  /*
   * This single-core implementation exposes a 48-bit architectural fault
   * address.  Descriptor validation constrains every L1 base address, so the
   * arithmetic high bits are intentionally outside the reported address.
   */
  wire unused_address_upper = ^{
    a_addr_q[63:48],
    b_addr_q[63:48],
    c_addr_q[63:48],
    src2_addr_q[63:48],
    bias_addr_q[63:48],
    a_batch_base_cursor_q[63:48],
    b_batch_base_cursor_q[63:48],
    c_batch_base_cursor_q[63:48],
    src2_batch_base_cursor_q[63:48],
    a_row_start_q[63:48],
    b_col_start_q[63:48],
    c_row_start_q[63:48],
    src2_row_start_q[63:48]
  };
  function automatic logic crosses_beat(
    input logic [2:0] byte_lane,
    input logic [1:0] dtype
  );
    return (dtype == NPU_DTYPE_INT32 && byte_lane > 3'd4) ||
           (dtype == NPU_DTYPE_INT16 && byte_lane > 3'd6);
  endfunction

  function automatic logic [4:0] pe_element_count(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    case ({dtype_a, dtype_b})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
        return 5'd1;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:
        return 5'd4;
      default:
        return 5'd0;
    endcase
  endfunction

  wire pe_rsp_protocol_ok =
    pe_rsp_local_tag_i == SCALAR_PE_TAG &&
    pe_rsp_elementwise_i &&
    pe_rsp_dtype_a_i == a_dtype &&
    pe_rsp_dtype_b_i == b_dtype &&
    pe_rsp_group_enable_i == 4'b0001 &&
    pe_rsp_pair_valid_i &&
    !pe_rsp_error_i &&
    pe_rsp_element_count_i == pe_element_count(a_dtype, b_dtype);
  wire dp_start_output = state_q == ST_START_OUTPUT;
  wire dp_capture_a =
    ((state_q == ST_A_REQ && a_beat_cache_hit) ||
     (state_q == ST_A_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0));
  wire dp_capture_b =
    ((state_q == ST_B_REQ && b_beat_cache_hit) ||
     (state_q == ST_B_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0));
  wire dp_pe_issue = state_q == ST_MAC_MUL;
  wire dp_mac_accumulate =
    state_q == ST_MAC_ACC && pe_rsp_valid_i && pe_rsp_protocol_ok;
  wire dp_local_psum_read = state_q == ST_LOCAL_PSUM_READ;
  wire dp_local_psum_use = state_q == ST_LOCAL_PSUM_USE;
  wire dp_local_psum_write =
    state_q == ST_LOCAL_PSUM_WRITE &&
    !(dp_local_psum_overflow && overflow_mode == 8'd1);
  wire dp_add_src2 =
    state_q == ST_SRC2_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0;
  wire dp_add_bias =
    state_q == ST_BIAS_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0;
  wire dp_capture_requant =
    (state_q == ST_REQUANT_REQ && inline_requant) ||
    (state_q == ST_REQUANT_RSP && l1_rsp_valid_i &&
     l1_rsp_status_i == 0 && l1_rsp_rdata_i[63:40] == 0);
  wire [39:0] dp_requant_entry = inline_requant ?
    {inline_requant_shift, 32'd1} : l1_rsp_rdata_i[39:0];
  wire dp_epilogue_start = state_q == ST_EPILOGUE;
  wire dp_requant_mul = state_q == ST_EP_MUL;
  wire dp_requant_abs = state_q == ST_EP_ABS;
  wire dp_requant_shift = state_q == ST_EP_SHIFT;
  wire dp_requant_round = state_q == ST_EP_ROUND;
  wire dp_requant_increment = state_q == ST_EP_INCREMENT;
  wire dp_requant_sign = state_q == ST_EP_SIGN;
  wire dp_requant_narrow = state_q == ST_EP_NARROW;
  wire dp_requant_zero_point = state_q == ST_EP_ZERO_POINT;
  wire dp_epilogue_clip =
    state_q == ST_EP_CLIP &&
    !(dp_epilogue_clip_overflow && overflow_mode == 8'd1);

  npu_matrix_scalar_datapath u_datapath (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .start_output_i(dp_start_output),
    .capture_a_i(dp_capture_a),
    .capture_b_i(dp_capture_b),
    .pe_issue_i(dp_pe_issue),
    .mac_accumulate_i(dp_mac_accumulate),
    .local_psum_read_i(dp_local_psum_read),
    .local_psum_use_i(dp_local_psum_use),
    .local_psum_write_i(dp_local_psum_write),
    .add_src2_i(dp_add_src2),
    .add_bias_i(dp_add_bias),
    .capture_requant_i(dp_capture_requant),
    .requant_entry_i(dp_requant_entry),
    .epilogue_start_i(dp_epilogue_start),
    .requant_mul_i(dp_requant_mul),
    .requant_abs_i(dp_requant_abs),
    .requant_shift_i(dp_requant_shift),
    .requant_round_i(dp_requant_round),
    .requant_increment_i(dp_requant_increment),
    .requant_sign_i(dp_requant_sign),
    .requant_narrow_i(dp_requant_narrow),
    .requant_zero_point_i(dp_requant_zero_point),
    .epilogue_clip_i(dp_epilogue_clip),
    .opcode_i(opcode_q),
    .a_dtype_i(a_dtype),
    .b_dtype_i(b_dtype),
    .c_dtype_i(c_dtype),
    .overflow_mode_i(overflow_mode),
    .relu_enable_i(relu_enable),
    .requant_enable_i(requant_enable),
    .round_mode_i(round_mode),
    .output_zero_point_i(output_zero_point),
    .a_byte_offset_i(a_addr_q[2:0]),
    .b_byte_offset_i(b_addr_q[2:0]),
    .c_byte_offset_i(c_addr_q[2:0]),
    .src2_byte_offset_i(src2_addr_q[2:0]),
    .bias_byte_offset_i(bias_addr_q[2:0]),
    .local_psum_index_i(local_psum_index),
    .l1_rdata_i(datapath_l1_rdata),
    .pe_rsp_elements_i(pe_rsp_elements_i),
    .pe_req_valid_o(dp_pe_req_valid),
    .pe_req_local_tag_o(dp_pe_req_local_tag),
    .pe_req_elementwise_o(dp_pe_req_elementwise),
    .pe_req_dtype_a_o(dp_pe_req_dtype_a),
    .pe_req_dtype_b_o(dp_pe_req_dtype_b),
    .pe_req_group_enable_o(dp_pe_req_group_enable),
    .pe_req_operand_a_o(dp_pe_req_operand_a),
    .pe_req_operand_b_o(dp_pe_req_operand_b),
    .write_wdata_o(dp_write_wdata),
    .write_wstrb_o(dp_write_wstrb),
    .local_psum_overflow_o(dp_local_psum_overflow),
    .requant_mul_phase_o(requant_mul_phase_q),
    .requant_shift_positive_o(dp_requant_shift_positive),
    .epilogue_clip_overflow_o(dp_epilogue_clip_overflow),
    .requant_product_o(requant_product_q),
    .epilogue_value_o(epilogue_value_q)
  );


  always_comb begin
    task_ready_o = (state_q == ST_IDLE);
    done_valid_o = (state_q == ST_DONE);
    done_status_o = status_q;
    done_fault_addr_o = fault_addr_q;
    done_progress_o = progress_q;

    pe_req_valid_o = dp_pe_req_valid;
    pe_req_local_tag_o = dp_pe_req_local_tag;
    pe_req_elementwise_o = dp_pe_req_elementwise;
    pe_req_dtype_a_o = dp_pe_req_dtype_a;
    pe_req_dtype_b_o = dp_pe_req_dtype_b;
    pe_req_group_enable_o = dp_pe_req_group_enable;
    pe_req_operand_a_o = dp_pe_req_operand_a;
    pe_req_operand_b_o = dp_pe_req_operand_b;

    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;

    case (state_q)
      ST_A_REQ: begin
        if (a_addr_valid && !a_beat_cache_hit) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {a_addr_q[19:3], 3'b000};
        end
      end
      ST_B_REQ: begin
        if (b_addr_valid && !b_beat_cache_hit) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {b_addr_q[19:3], 3'b000};
        end
      end
      ST_SRC2_REQ: begin
        if (src2_addr_valid) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {src2_addr_q[19:3], 3'b000};
        end
      end
      ST_BIAS_REQ: begin
        if (bias_addr_valid) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {bias_addr_q[19:3], 3'b000};
        end
      end
      ST_REQUANT_REQ: begin
        if (!inline_requant && requant_addr_valid) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {requant_addr_q[19:3], 3'b000};
        end
      end
      ST_WRITE_REQ: begin
        if (c_addr_valid) begin
          l1_req_valid_o = 1'b1;
          l1_req_write_o = 1'b1;
          l1_req_addr_o = {c_addr_q[19:3], 3'b000};
          l1_req_wdata_o = dp_write_wdata;
          l1_req_wstrb_o = dp_write_wstrb;
        end
      end
      ST_A_RSP,
      ST_B_RSP,
      ST_SRC2_RSP,
      ST_BIAS_RSP,
      ST_REQUANT_RSP,
      ST_WRITE_RSP: l1_rsp_ready_o = 1'b1;
      default: begin end
    endcase
  end

  // A cache hit is completed in REQ without entering RSP. Once a miss
  // has been accepted, the address/cache tag remain unchanged until its
  // response arrives. RSP therefore always owns an external response and
  // must not put a 64-bit cache comparison in its ready path.
  // synthesis translate_off
  always_ff @(posedge clk_i) begin
    if (reset_n) begin
      assert (!(state_q == ST_A_RSP && a_beat_cache_hit));
      assert (!(state_q == ST_B_RSP && b_beat_cache_hit));
    end
  end
  // synthesis translate_on

  state_t state_d;
  logic [$bits(status_q)-1:0] status_d;
  logic [$bits(fault_addr_q)-1:0] fault_addr_d;
  logic [$bits(progress_q)-1:0] progress_d;
  logic [$bits(a_batch_base_cursor_q)-1:0] a_batch_base_cursor_d;
  logic [$bits(b_batch_base_cursor_q)-1:0] b_batch_base_cursor_d;
  logic [$bits(c_batch_base_cursor_q)-1:0] c_batch_base_cursor_d;
  logic [$bits(src2_batch_base_cursor_q)-1:0] src2_batch_base_cursor_d;
  logic [$bits(a_row_start_q)-1:0] a_row_start_d;
  logic [$bits(b_col_start_q)-1:0] b_col_start_d;
  logic [$bits(c_row_start_q)-1:0] c_row_start_d;
  logic [$bits(src2_row_start_q)-1:0] src2_row_start_d;
  logic [$bits(a_addr_q)-1:0] a_addr_d;
  logic [$bits(b_addr_q)-1:0] b_addr_d;
  logic [$bits(c_addr_q)-1:0] c_addr_d;
  logic [$bits(src2_addr_q)-1:0] src2_addr_d;
  logic [$bits(bias_addr_q)-1:0] bias_addr_d;
  logic [$bits(requant_addr_q)-1:0] requant_addr_d;
  logic [$bits(mac_use_local_psum_q)-1:0] mac_use_local_psum_d;
  logic [$bits(local_psum_valid_q)-1:0] local_psum_valid_d;
  logic [$bits(local_psum_has_data_q)-1:0] local_psum_has_data_d;
  logic [$bits(local_psum_dirty_q)-1:0] local_psum_dirty_d;
  logic [$bits(local_psum_m_q)-1:0] local_psum_m_d;
  logic [$bits(local_psum_n_q)-1:0] local_psum_n_d;
  logic [$bits(local_psum_ldc_q)-1:0] local_psum_ldc_d;
  logic [$bits(local_psum_c_base_q)-1:0] local_psum_c_base_d;
  logic [$bits(desc_q)-1:0] desc_d;
  logic [$bits(opcode_q)-1:0] opcode_d;
  logic [$bits(batch_q)-1:0] batch_d;
  logic [$bits(row_q)-1:0] row_d;
  logic [$bits(col_q)-1:0] col_d;
  logic [$bits(k_q)-1:0] k_d;
  logic [$bits(b_n_tiles_q)-1:0] b_n_tiles_d;
  logic [$bits(mac_last_q)-1:0] mac_last_d;
  logic [$bits(mac_use_src2_q)-1:0] mac_use_src2_d;
  logic [$bits(mac_bias_enable_q)-1:0] mac_bias_enable_d;
  logic [$bits(mac_requant_enable_q)-1:0] mac_requant_enable_d;

  // A single combinational owner preserves state transitions and priority.
  // Valid/state registers reset asynchronously; their payload remains local
  // and reset-free, with no additional execution cycle.
  always_comb begin
    state_d = state_q;
    status_d = status_q;
    fault_addr_d = fault_addr_q;
    progress_d = progress_q;
    a_batch_base_cursor_d = a_batch_base_cursor_q;
    b_batch_base_cursor_d = b_batch_base_cursor_q;
    c_batch_base_cursor_d = c_batch_base_cursor_q;
    src2_batch_base_cursor_d = src2_batch_base_cursor_q;
    a_row_start_d = a_row_start_q;
    b_col_start_d = b_col_start_q;
    c_row_start_d = c_row_start_q;
    src2_row_start_d = src2_row_start_q;
    a_addr_d = a_addr_q;
    b_addr_d = b_addr_q;
    c_addr_d = c_addr_q;
    src2_addr_d = src2_addr_q;
    bias_addr_d = bias_addr_q;
    requant_addr_d = requant_addr_q;
    mac_use_local_psum_d = mac_use_local_psum_q;
    local_psum_valid_d = local_psum_valid_q;
    local_psum_has_data_d = local_psum_has_data_q;
    local_psum_dirty_d = local_psum_dirty_q;
    local_psum_m_d = local_psum_m_q;
    local_psum_n_d = local_psum_n_q;
    local_psum_ldc_d = local_psum_ldc_q;
    local_psum_c_base_d = local_psum_c_base_q;
    desc_d = desc_q;
    opcode_d = opcode_q;
    batch_d = batch_q;
    row_d = row_q;
    col_d = col_q;
    k_d = k_q;
    b_n_tiles_d = b_n_tiles_q;
    mac_last_d = mac_last_q;
    mac_use_src2_d = mac_use_src2_q;
    mac_bias_enable_d = mac_bias_enable_q;
    mac_requant_enable_d = mac_requant_enable_q;

      case (state_q)
        ST_IDLE: begin
          status_d = NPU_STATUS_SUCCESS;
          fault_addr_d = 48'd0;
          progress_d = 64'd0;
          if (task_valid_i) begin
            desc_d = desc_i;
            opcode_d = opcode_i;
            local_psum_dirty_d = 1'b0;
            state_d = ST_CHECK;
          end
        end

        ST_CHECK: begin
          if (!opcode_known(opcode_q))
            begin
      status_d = (NPU_STATUS_ILLEGAL_OPCODE);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (desc_version != 8'h01 || desc_type != 8'h02 ||
                   desc_bytes != 16'd256)
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (opcode_q == NPU_MATRIX_GEMM_ZERO_LOCAL) begin
            if (!zero_local_desc_valid)
              begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else begin
              local_psum_valid_d = 1'b1;
              local_psum_has_data_d = 1'b0;
              local_psum_m_d = matrix_m;
              local_psum_n_d = matrix_n;
              local_psum_ldc_d = ldc_bytes;
              local_psum_c_base_d = c_base;
              progress_d = {50'd0, zero_local_progress};
              status_d = NPU_STATUS_SUCCESS;
              state_d = ST_DONE;
            end
          end
          else if (!dtype_valid(a_dtype) || !dtype_valid(b_dtype) ||
                   !dtype_valid(c_dtype) ||
                   ((accum_from_src2 || residual_enable) &&
                    !dtype_valid(src2_dtype)) ||
                   numeric_cfg[9:8] != 2'd0 ||
                   numeric_cfg[31:17] != 15'd0)
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (a_pack_format > 8'd6 || b_pack_format > 8'd6 ||
                   c_pack_format > 8'd6 || pack_version != 0 ||
                   overflow_mode > 2 || activation_mode > 1 ||
                   matrix_flags[31:8] != 0 ||
                   residual_mode > 1 ||
                   desc_q[16'ha7 * 8 +: 8] != 0 ||
                   desc_q[16'hac * 8 +: 32] != 0)
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (a_base[63:20] != 0 || b_base[63:20] != 0 ||
                   c_base[63:20] != 0 ||
                   ((accum_from_src2 || residual_enable) &&
                    src2_base[63:20] != 0) ||
                   (bias_enable && bias_base[63:20] != 0) ||
                   (requant_enable && !inline_requant &&
                    requant_base[63:20] != 0))
            begin
      status_d = (NPU_STATUS_ADDR_FAULT);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (desc_q[16'hb0 * 8 + 7 -: 7] != 0 ||
                   (inline_requant &&
                    (!requant_enable || requant_mode != 1 ||
                     requant_count != 1)))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (batch_count == 0 ||
                   (opcode_q == NPU_MATRIX_GEMM && batch_count != 1) ||
                   (opcode_q == NPU_MATRIX_BMM && batch_count < 1) ||
                   (
                     (
                       opcode_q == NPU_MATRIX_GEMM_ACCUM ||
                       opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD
                     ) &&
                     batch_count != 1
                   ))
            begin
      status_d = (NPU_STATUS_BAD_SHAPE);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (last_valid_m != expected_tail(matrix_m, MATRIX_MT) ||
                   last_valid_n != expected_tail(matrix_n, MATRIX_NT) ||
                   last_valid_k != expected_tail(matrix_k, MATRIX_KT))
            begin
      status_d = (NPU_STATUS_BAD_SHAPE);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (
                   (
                     opcode_q == NPU_MATRIX_GEMM_ACCUM ||
                     opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD
                   ) &&
                   local_psum_valid_q &&
                   matrix_k == 0
                 )
            begin
      status_d = (NPU_STATUS_BAD_SHAPE);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (opcode_q != NPU_MATRIX_GEMM_ZERO &&
                   !(((a_dtype == NPU_DTYPE_INT8) &&
                      (b_dtype == NPU_DTYPE_INT8)) ||
                     ((a_dtype == NPU_DTYPE_INT16) &&
                      (b_dtype == NPU_DTYPE_INT16))))
            begin
      status_d = (NPU_STATUS_DTYPE_UNSUPPORTED);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (opcode_q != NPU_MATRIX_GEMM_ZERO &&
                   !((a_dtype == NPU_DTYPE_INT8 &&
                      a_pack_format == 8'd0) ||
                     (a_dtype == NPU_DTYPE_INT16 &&
                      a_pack_format == 8'd5)))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (opcode_q != NPU_MATRIX_GEMM_ZERO &&
                   !((b_dtype == NPU_DTYPE_INT8 &&
                      (b_pack_format == 8'd0 ||
                       b_pack_format == 8'd2)) ||
                     (b_dtype == NPU_DTYPE_INT16 &&
                      (b_pack_format == 8'd5 ||
                       b_pack_format == 8'd6))))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (!((c_dtype == NPU_DTYPE_INT8 &&
                      c_pack_format == 8'd0) ||
                     (c_dtype == NPU_DTYPE_INT32 &&
                      c_pack_format == 8'd4) ||
                     (c_dtype == NPU_DTYPE_INT16 &&
                      c_pack_format == 8'd5)))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (b_is_tiled && transpose_b)
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (output_zero_point != 0)
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (residual_enable && accum_from_src2)
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (
                   (
                     opcode_q == NPU_MATRIX_GEMM_ACCUM ||
                     opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD
                   ) &&
                   (!accum_from_src2 || final_output ||
                    bias_enable || residual_enable || relu_enable ||
                    requant_enable || c_dtype != NPU_DTYPE_INT32))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (
                   (
                     opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD ||
                     (
                       opcode_q == NPU_MATRIX_GEMM_ACCUM &&
                       local_psum_valid_q
                     )
                   ) &&
                   !local_psum_match
                 )
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (opcode_q == NPU_MATRIX_GEMM_ZERO &&
                   (c_dtype != NPU_DTYPE_INT32 ||
                    bias_enable || residual_enable || accum_from_src2 ||
                    requant_enable || relu_enable))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (!final_output && opcode_q != NPU_MATRIX_GEMM_ZERO &&
                   (c_dtype != NPU_DTYPE_INT32 ||
                    bias_enable || residual_enable || relu_enable ||
                    requant_enable))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (final_output && c_dtype != NPU_DTYPE_INT32 &&
                   (!requant_enable ||
                    !(requant_mode == 1 || requant_mode == 2) ||
                    requant_entry_bytes != 8 ||
                    !((requant_mode == 1 && requant_count == 1) ||
                      (requant_mode == 2 &&
                       requant_count == matrix_n)) ||
                    requant_region_bytes < requant_count * 8))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (c_dtype == NPU_DTYPE_INT32 &&
                   (requant_enable || requant_count != 0 ||
                    requant_mode != 0))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if ((bias_enable &&
                    (bias_count != matrix_n ||
                     bias_stride_bytes < 4 ||
                     bias_stride_bytes[1:0] != 0)) ||
                   (!bias_enable && bias_count != 0))
            begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (matrix_m == 0 || matrix_n == 0) begin
            status_d = NPU_STATUS_SUCCESS;
            state_d = ST_DONE;
          end else begin
            batch_d = 0;
            row_d = 0;
            col_d = 0;
            k_d = 0;
            b_n_tiles_d =
              32'(({1'b0, matrix_n} + 33'd7) >> 3);
            a_batch_base_cursor_d = a_base;
            b_batch_base_cursor_d = b_base;
            c_batch_base_cursor_d = c_base;
            src2_batch_base_cursor_d = src2_base;
            a_row_start_d = a_base;
            b_col_start_d = b_base;
            c_row_start_d = c_base;
            src2_row_start_d = src2_base;
            c_addr_d = c_base;
            src2_addr_d = src2_base;
            bias_addr_d = bias_base;
            requant_addr_d = requant_base[47:0];
            state_d = ST_START_OUTPUT;
          end
        end

        ST_START_OUTPUT: begin
          k_d = 32'd0;
          a_addr_d = a_row_start_q;
          b_addr_d = b_col_start_q;
          state_d = ST_OUTPUT_CHECK;
        end

        ST_OUTPUT_CHECK: begin
          if (!c_addr_valid)
            begin
      status_d = (NPU_STATUS_ADDR_FAULT);
      fault_addr_d = (c_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (opcode_q == NPU_MATRIX_GEMM_ZERO ||
                   matrix_k == 0) begin
            if (opcode_q == NPU_MATRIX_GEMM_ZERO)
              state_d = ST_EPILOGUE;
            else if (accum_from_src2 || residual_enable)
              state_d = ST_SRC2_REQ;
            else if (bias_enable)
              state_d = ST_BIAS_REQ;
            else if (requant_enable)
              state_d = ST_REQUANT_REQ;
            else
              state_d = ST_EPILOGUE;
          end else
            state_d = ST_A_REQ;
        end

        ST_A_REQ: begin
          if (!a_addr_valid)
            begin
      status_d = (NPU_STATUS_ADDR_FAULT);
      fault_addr_d = (a_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (a_beat_cache_hit)
            state_d = ST_B_REQ;
          else if (l1_req_ready_i)
            state_d = ST_A_RSP;
        end

        ST_A_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_valid_i && l1_rsp_status_i != 0)
              begin
      status_d = (memory_status_to_task(l1_rsp_status_i));
      fault_addr_d = (a_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else begin
              state_d = ST_B_REQ;
            end
          end

        ST_B_REQ:
          if (!b_addr_valid)
            begin
      status_d = (NPU_STATUS_ADDR_FAULT);
      fault_addr_d = (b_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (b_beat_cache_hit)
            state_d = ST_MAC_MUL;
          else if (l1_req_ready_i)
            state_d = ST_B_RSP;

        ST_B_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_valid_i && l1_rsp_status_i != 0)
              begin
      status_d = (memory_status_to_task(l1_rsp_status_i));
      fault_addr_d = (b_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else begin
              state_d = ST_MAC_MUL;
            end
          end

        ST_MAC_MUL:
          if (pe_req_ready_i) begin
            mac_last_d = k_q + 1 >= matrix_k;
            mac_use_local_psum_d = local_psum_opcode;
            mac_use_src2_d =
              (accum_from_src2 || residual_enable) &&
              !local_psum_opcode;
            mac_bias_enable_d = bias_enable;
            mac_requant_enable_d = requant_enable;
            state_d = ST_MAC_ACC;
          end

        ST_MAC_ACC: begin
          if (pe_rsp_valid_i) begin
            if (!pe_rsp_protocol_ok)
              begin
      status_d = (NPU_STATUS_NUMERIC_EXCEPTION);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else begin
              if (!mac_last_q) begin
                k_d = k_q + 1;
                a_addr_d = a_addr_q + a_k_delta;
                b_addr_d = b_addr_q + b_k_delta;
                state_d = ST_A_REQ;
              end else if (
                mac_use_local_psum_q &&
                local_psum_has_data_q
              )
                state_d = ST_LOCAL_PSUM_READ;
              else if (
                opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD
              )
                state_d = ST_MAC_COMMIT_HOLD;
              else if (mac_use_src2_q)
                state_d = ST_SRC2_REQ;
              else if (mac_bias_enable_q)
                state_d = ST_BIAS_REQ;
              else if (mac_requant_enable_q)
                state_d = ST_REQUANT_REQ;
              else
                state_d = ST_MAC_COMMIT;
            end
          end
        end

        ST_LOCAL_PSUM_READ:
          state_d = ST_LOCAL_PSUM_USE;

        ST_LOCAL_PSUM_USE: begin
          if (opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD)
            state_d = ST_LOCAL_PSUM_WRITE;
          else
            state_d = ST_EPILOGUE;
        end

        ST_SRC2_REQ:
          if (!src2_addr_valid)
            begin
      status_d = (NPU_STATUS_ADDR_FAULT);
      fault_addr_d = (src2_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (l1_req_ready_i)
            state_d = ST_SRC2_RSP;

        ST_SRC2_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              begin
      status_d = (memory_status_to_task(l1_rsp_status_i));
      fault_addr_d = (src2_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else begin
              state_d = bias_enable ? ST_BIAS_REQ :
                         (requant_enable ? ST_REQUANT_REQ : ST_EPILOGUE);
            end
          end

        ST_BIAS_REQ:
          if (!bias_addr_valid)
            begin
      status_d = (NPU_STATUS_ADDR_FAULT);
      fault_addr_d = (bias_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (l1_req_ready_i)
            state_d = ST_BIAS_RSP;

        ST_BIAS_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              begin
      status_d = (memory_status_to_task(l1_rsp_status_i));
      fault_addr_d = (bias_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else begin
              state_d = requant_enable ? ST_REQUANT_REQ : ST_EPILOGUE;
            end
          end

        ST_REQUANT_REQ:
          if (inline_requant) begin
            state_d = ST_EPILOGUE;
          end else if (!requant_addr_valid) begin
            begin
      status_d = (NPU_STATUS_ADDR_FAULT);
      fault_addr_d = (requant_addr_q);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          end else if (l1_req_ready_i)
            state_d = ST_REQUANT_RSP;

        ST_REQUANT_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              begin
      status_d = (memory_status_to_task(l1_rsp_status_i));
      fault_addr_d = (requant_addr_q);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else if (l1_rsp_rdata_i[63:40] != 0)
              begin
      status_d = (NPU_STATUS_BAD_DESC);
      fault_addr_d = (requant_addr_q);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else begin
              state_d = ST_EPILOGUE;
            end
          end

        ST_EPILOGUE:
          state_d = requant_enable ? ST_EP_MUL : ST_EP_CLIP;

        ST_EP_MUL:
          if (requant_mul_phase_q)
            state_d = ST_EP_ABS;

        ST_EP_ABS:
          state_d = ST_EP_SHIFT;

        ST_EP_SHIFT:
          state_d = dp_requant_shift_positive ?
            ST_EP_ROUND : ST_EP_NARROW;

        ST_EP_ROUND:
          state_d = ST_EP_INCREMENT;

        ST_EP_INCREMENT:
          state_d = ST_EP_SIGN;

        ST_EP_SIGN:
          state_d = ST_EP_NARROW;

        ST_EP_NARROW:
          state_d = ST_EP_ZERO_POINT;

        ST_EP_ZERO_POINT:
          state_d = ST_EP_CLIP;

        ST_EP_CLIP: begin
          if (dp_epilogue_clip_overflow && overflow_mode == 1)
            begin
      status_d = (NPU_STATUS_NUMERIC_EXCEPTION);
      fault_addr_d = (c_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else
            state_d = ST_WRITE_REQ;
        end

        ST_WRITE_REQ:
          if (!c_addr_valid)
            begin
      status_d = (NPU_STATUS_ADDR_FAULT);
      fault_addr_d = (c_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else if (l1_req_ready_i)
            state_d = ST_WRITE_RSP;

        ST_WRITE_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              begin
      status_d = (memory_status_to_task(l1_rsp_status_i));
      fault_addr_d = (c_addr_q[47:0]);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
            else begin
              progress_d = progress_q + 1;
              state_d = ST_ADVANCE_OUTPUT;
            end
          end

        ST_LOCAL_PSUM_WRITE: begin
          if (dp_local_psum_overflow && overflow_mode == 8'd1)
            begin
      status_d = (NPU_STATUS_NUMERIC_EXCEPTION);
      fault_addr_d = (48'd0);
      if (
        opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
        local_psum_dirty_q
      ) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
          else begin
            local_psum_dirty_d = 1'b1;
            progress_d = progress_q + 1'b1;
            state_d = ST_ADVANCE_OUTPUT;
          end
        end

        ST_MAC_COMMIT:
          state_d = ST_EPILOGUE;

        ST_MAC_COMMIT_HOLD:
          state_d = ST_LOCAL_PSUM_WRITE;

        ST_ADVANCE_OUTPUT: begin
          if (col_q + 1 < matrix_n) begin
            col_d = col_q + 1'b1;
            b_col_start_d = b_col_start_q + b_col_delta;
            c_addr_d =
              c_addr_q + {61'd0, dtype_bytes(c_dtype)};
            src2_addr_d = src2_addr_q + 64'd4;
            bias_addr_d =
              bias_addr_q + {32'd0, bias_stride_bytes};
            if (requant_mode == 8'd2)
              requant_addr_d = requant_addr_q + 48'd8;
            state_d = ST_START_OUTPUT;
          end else if (row_q + 1 < matrix_m) begin
            row_d = row_q + 1'b1;
            col_d = 32'd0;
            a_row_start_d = a_row_start_q + a_row_delta;
            b_col_start_d = b_batch_base_cursor_q;
            c_row_start_d =
              c_row_start_q + {32'd0, ldc_bytes};
            src2_row_start_d =
              src2_row_start_q + {32'd0, ldc_bytes};
            c_addr_d = c_row_start_q + {32'd0, ldc_bytes};
            src2_addr_d =
              src2_row_start_q + {32'd0, ldc_bytes};
            bias_addr_d = bias_base;
            requant_addr_d = requant_base[47:0];
            state_d = ST_START_OUTPUT;
          end else if (batch_q + 1 < batch_count) begin
            batch_d = batch_q + 1'b1;
            row_d = 32'd0;
            col_d = 32'd0;
            a_batch_base_cursor_d =
              a_batch_base_cursor_q + a_batch_stride;
            b_batch_base_cursor_d =
              b_batch_base_cursor_q + b_batch_stride;
            c_batch_base_cursor_d =
              c_batch_base_cursor_q + c_batch_stride;
            src2_batch_base_cursor_d =
              src2_batch_base_cursor_q + src2_batch_stride;
            a_row_start_d =
              a_batch_base_cursor_q + a_batch_stride;
            b_col_start_d =
              b_batch_base_cursor_q + b_batch_stride;
            c_row_start_d =
              c_batch_base_cursor_q + c_batch_stride;
            src2_row_start_d =
              src2_batch_base_cursor_q + src2_batch_stride;
            c_addr_d =
              c_batch_base_cursor_q + c_batch_stride;
            src2_addr_d =
              src2_batch_base_cursor_q + src2_batch_stride;
            bias_addr_d = bias_base;
            requant_addr_d = requant_base[47:0];
            state_d = ST_START_OUTPUT;
          end else begin
            if (opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD)
              local_psum_has_data_d = 1'b1;
            if (
              opcode_q == NPU_MATRIX_GEMM_ACCUM &&
              local_psum_valid_q
            ) begin
              local_psum_valid_d = 1'b0;
              local_psum_has_data_d = 1'b0;
            end
            status_d = NPU_STATUS_SUCCESS;
            state_d = ST_DONE;
          end
        end

        ST_DONE:
          if (done_ready_i)
            state_d = ST_IDLE;

        default: state_d = ST_IDLE;
      endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= 64'd0;
      a_batch_base_cursor_q <= 64'd0;
      b_batch_base_cursor_q <= 64'd0;
      c_batch_base_cursor_q <= 64'd0;
      src2_batch_base_cursor_q <= 64'd0;
      a_row_start_q <= 64'd0;
      b_col_start_q <= 64'd0;
      c_row_start_q <= 64'd0;
      src2_row_start_q <= 64'd0;
      a_addr_q <= 64'd0;
      b_addr_q <= 64'd0;
      c_addr_q <= 64'd0;
      src2_addr_q <= 64'd0;
      bias_addr_q <= 64'd0;
      requant_addr_q <= 48'd0;
      mac_use_local_psum_q <= 1'b0;
      local_psum_valid_q <= 1'b0;
      local_psum_has_data_q <= 1'b0;
      local_psum_dirty_q <= 1'b0;
      local_psum_m_q <= 32'd0;
      local_psum_n_q <= 32'd0;
      local_psum_ldc_q <= 32'd0;
      local_psum_c_base_q <= 64'd0;
    end else begin
      state_q <= state_d;
      status_q <= status_d;
      fault_addr_q <= fault_addr_d;
      progress_q <= progress_d;
      a_batch_base_cursor_q <= a_batch_base_cursor_d;
      b_batch_base_cursor_q <= b_batch_base_cursor_d;
      c_batch_base_cursor_q <= c_batch_base_cursor_d;
      src2_batch_base_cursor_q <= src2_batch_base_cursor_d;
      a_row_start_q <= a_row_start_d;
      b_col_start_q <= b_col_start_d;
      c_row_start_q <= c_row_start_d;
      src2_row_start_q <= src2_row_start_d;
      a_addr_q <= a_addr_d;
      b_addr_q <= b_addr_d;
      c_addr_q <= c_addr_d;
      src2_addr_q <= src2_addr_d;
      bias_addr_q <= bias_addr_d;
      requant_addr_q <= requant_addr_d;
      mac_use_local_psum_q <= mac_use_local_psum_d;
      local_psum_valid_q <= local_psum_valid_d;
      local_psum_has_data_q <= local_psum_has_data_d;
      local_psum_dirty_q <= local_psum_dirty_d;
      local_psum_m_q <= local_psum_m_d;
      local_psum_n_q <= local_psum_n_d;
      local_psum_ldc_q <= local_psum_ldc_d;
      local_psum_c_base_q <= local_psum_c_base_d;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      a_beat_cache_valid_q <= 1'b0;
      a_beat_cache_addr_q <= 64'd0;
      a_beat_cache_data_q <= 64'd0;
      b_beat_cache_valid_q <= 1'b0;
      b_beat_cache_addr_q <= 64'd0;
      b_beat_cache_data_q <= 64'd0;
    end else begin
      /* A task may point at a different tensor, so never carry a beat
       * across descriptor boundaries.  Refill only on a successful external
       * response; cache hits are consumed locally in the corresponding RSP
       * state without touching the L1 response channel. */
      if (state_q == ST_IDLE && task_valid_i) begin
        a_beat_cache_valid_q <= 1'b0;
        b_beat_cache_valid_q <= 1'b0;
      end
      if (state_q == ST_A_RSP && l1_rsp_valid_i &&
          l1_rsp_status_i == 0) begin
        a_beat_cache_valid_q <= 1'b1;
        a_beat_cache_addr_q <= a_beat_addr;
        a_beat_cache_data_q <= l1_rsp_rdata_i;
      end
      if (state_q == ST_B_RSP && l1_rsp_valid_i &&
          l1_rsp_status_i == 0) begin
        b_beat_cache_valid_q <= 1'b1;
        b_beat_cache_addr_q <= b_beat_addr;
        b_beat_cache_data_q <= l1_rsp_rdata_i;
      end
    end
  end

  always_ff @(posedge clk_i) begin
      desc_q <= desc_d;
      opcode_q <= opcode_d;
      batch_q <= batch_d;
      row_q <= row_d;
      col_q <= col_d;
      k_q <= k_d;
      b_n_tiles_q <= b_n_tiles_d;
      mac_last_q <= mac_last_d;
      mac_use_src2_q <= mac_use_src2_d;
      mac_bias_enable_q <= mac_bias_enable_d;
      mac_requant_enable_q <= mac_requant_enable_d;
  end

endmodule
