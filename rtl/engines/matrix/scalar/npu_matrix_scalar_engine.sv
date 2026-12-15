module npu_matrix_scalar_engine (
  input  wire           clk_i,
  input  wire           reset_n,

  input  wire           task_valid_i,
  output wire           task_ready_o,
  input  wire [7:0]     opcode_i,
  input  wire [11:0]    command_id_i,
  input  wire [2047:0]  desc_i,
  output wire           local_psum_valid_o,

  output wire           pe_req_valid_o,
  input  wire           pe_req_ready_i,
  output wire [10:0]    pe_req_local_tag_o,
  output wire           pe_req_elementwise_o,
  output wire [1:0]     pe_req_dtype_a_o,
  output wire [1:0]     pe_req_dtype_b_o,
  output wire [3:0]     pe_req_group_enable_o,
  output wire [255:0]   pe_req_operand_a_o,
  output wire [255:0]   pe_req_operand_b_o,
  input  wire           pe_rsp_valid_i,
  input  wire [10:0]    pe_rsp_local_tag_i,
  input  wire           pe_rsp_elementwise_i,
  input  wire [1:0]     pe_rsp_dtype_a_i,
  input  wire [1:0]     pe_rsp_dtype_b_i,
  input  wire [3:0]     pe_rsp_group_enable_i,
  input  wire           pe_rsp_pair_valid_i,
  input  wire           pe_rsp_error_i,
  input  wire [255:0]   pe_rsp_dot_contributions_i,
  input  wire [4:0]     pe_rsp_element_count_i,
  input  wire [511:0]   pe_rsp_elements_i,

  output wire           done_valid_o,
  input  wire           done_ready_i,
  output wire [7:0]     done_status_o,
  output wire [47:0]    done_fault_addr_o,
  output wire [63:0]    done_progress_o,

  output wire           l1_req_valid_o,
  input  wire           l1_req_ready_i,
  output wire           l1_req_write_o,
  output wire [20:0]    l1_req_addr_o,
  output wire [63:0]    l1_req_wdata_o,
  output wire [7:0]     l1_req_wstrb_o,
  input  wire           l1_rsp_valid_i,
  output wire           l1_rsp_ready_o,
  input  wire [63:0]    l1_rsp_rdata_i,
  input  wire [2:0]     l1_rsp_status_i
);

  import npu_engine_pkg::*;
  import npu_matrix_scalar_pkg::*;

  localparam logic [10:0] SCALAR_PE_TAG = 11'h001;

  npu_matrix_scalar_state_t state_q;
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
  // 跟踪共享 PE 在途请求与协议异常，使下一拍 k 的 L1 供数与当前 PE 计算重叠。
  logic pe_inflight_q;
  logic pe_error_q;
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

  wire [63:0] a_base = desc_q[64 +: 64];
  wire [63:0] b_base = desc_q[128 +: 64];
  wire [63:0] src2_base = desc_q[192 +: 64];
  wire [63:0] c_base = desc_q[256 +: 64];
  wire [63:0] bias_base = desc_q[320 +: 64];
  wire [47:0] requant_base = desc_q[384 +: 48];
  wire [1:0] a_dtype = desc_q[448 +: 2];
  wire [1:0] b_dtype = desc_q[450 +: 2];
  wire [1:0] c_dtype = desc_q[454 +: 2];
  wire [1:0] round_mode = desc_q[458 +: 2];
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
  wire [6:0] matrix_flags = desc_q[16'h5c * 8 +: 7];
  wire [31:0] lda_bytes = desc_q[16'h60 * 8 +: 32];
  wire [31:0] ldb_bytes = desc_q[16'h64 * 8 +: 32];
  wire [31:0] ldc_bytes = desc_q[16'h68 * 8 +: 32];
  wire [31:0] bias_stride_bytes = desc_q[16'h6c * 8 +: 32];
  wire [63:0] a_batch_stride = desc_q[16'h70 * 8 +: 64];
  wire [63:0] b_batch_stride = desc_q[16'h78 * 8 +: 64];
  wire [63:0] c_batch_stride = desc_q[16'h80 * 8 +: 64];
  wire [63:0] src2_batch_stride = desc_q[16'h88 * 8 +: 64];
  wire [7:0] b_pack_format = desc_q[16'h91 * 8 +: 8];
  wire [7:0] overflow_mode = desc_q[16'h94 * 8 +: 8];
  wire signed [31:0] output_zero_point =
    desc_q[16'h98 * 8 +: 32];
  wire [7:0] requant_mode = desc_q[16'ha4 * 8 +: 8];
  wire inline_requant = desc_q[16'hb0 * 8];
  wire [7:0] inline_requant_shift = desc_q[16'hb1 * 8 +: 8];

  wire transpose_a = matrix_flags[0];
  wire transpose_b = matrix_flags[1];
  wire bias_enable = matrix_flags[2];
  wire residual_enable = matrix_flags[3];
  wire relu_enable = matrix_flags[4];
  wire requant_enable = matrix_flags[5];
  wire accum_from_src2 = matrix_flags[6];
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
  wire [13:0] zero_local_progress =
    matrix_m[6:0] * matrix_n[6:0];
  assign local_psum_valid_o = local_psum_valid_q;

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
    a_addr_q[63:21] == 0 &&
    !scalar_crosses_beat(a_addr_q[2:0], a_dtype);
  wire b_addr_valid =
    b_addr_q[63:21] == 0 &&
    !scalar_crosses_beat(b_addr_q[2:0], b_dtype);
  wire c_addr_valid =
    c_addr_q[63:21] == 0 &&
    !scalar_crosses_beat(c_addr_q[2:0], c_dtype);
  wire src2_addr_valid =
    src2_addr_q[63:21] == 0 &&
    !scalar_crosses_beat(src2_addr_q[2:0], NPU_DTYPE_INT32);
  wire bias_addr_valid =
    bias_addr_q[63:21] == 0 &&
    !scalar_crosses_beat(bias_addr_q[2:0], NPU_DTYPE_INT32);
  wire requant_addr_valid =
    requant_addr_q[47:21] == 0 &&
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
  wire pe_rsp_protocol_ok =
    pe_rsp_local_tag_i == SCALAR_PE_TAG &&
    pe_rsp_elementwise_i &&
    pe_rsp_dtype_a_i == a_dtype &&
    pe_rsp_dtype_b_i == b_dtype &&
    pe_rsp_group_enable_i == 4'b0001 &&
    pe_rsp_pair_valid_i &&
    !pe_rsp_error_i &&
    pe_rsp_element_count_i == scalar_pe_element_count(a_dtype, b_dtype);
  wire dp_start_output = state_q == ST_START_OUTPUT;
  wire dp_capture_a =
    ((state_q == ST_A_REQ && a_beat_cache_hit) ||
     (state_q == ST_A_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0));
  wire dp_capture_b =
    ((state_q == ST_B_REQ && b_beat_cache_hit) ||
     (state_q == ST_B_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0));
  wire pe_rsp_fire = pe_inflight_q && pe_rsp_valid_i;
  wire [31:0] k_next = k_q + 32'd1;
  wire mac_is_last = k_next >= matrix_k;
  // 仅在无在途 PE 请求且未锁存协议异常时发射新的标量乘法微操作。
  wire dp_pe_issue =
    (state_q == ST_MAC_MUL) && !pe_inflight_q && !pe_error_q;
  wire pe_issue_fire = dp_pe_issue && pe_req_ready_i;
  // PE 响应可在预取下一拍操作数期间到达，由在途标志门控写入累加器。
  wire dp_mac_accumulate = pe_rsp_fire && pe_rsp_protocol_ok;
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

  logic [7:0] scalar_desc_status;
  npu_matrix_scalar_validate u_desc_validate (
    .opcode_i(opcode_q),
    .desc_i(desc_q),
    .local_psum_valid_i(local_psum_valid_q),
    .local_psum_match_i(local_psum_match),
    .status_o(scalar_desc_status)
  );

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


  npu_matrix_scalar_l1_issue u_l1_issue (
    .state_i(state_q),
    .inline_requant_i(inline_requant),
    .a_addr_valid_i(a_addr_valid),
    .b_addr_valid_i(b_addr_valid),
    .c_addr_valid_i(c_addr_valid),
    .src2_addr_valid_i(src2_addr_valid),
    .bias_addr_valid_i(bias_addr_valid),
    .requant_addr_valid_i(requant_addr_valid),
    .a_beat_cache_hit_i(a_beat_cache_hit),
    .b_beat_cache_hit_i(b_beat_cache_hit),
    .a_addr_i(a_addr_q[20:3]),
    .b_addr_i(b_addr_q[20:3]),
    .c_addr_i(c_addr_q[20:3]),
    .src2_addr_i(src2_addr_q[20:3]),
    .bias_addr_i(bias_addr_q[20:3]),
    .requant_addr_i(requant_addr_q[20:3]),
    .write_data_i(dp_write_wdata),
    .write_strobe_i(dp_write_wstrb),
    .l1_req_valid_o(l1_req_valid_o),
    .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_ready_o(l1_rsp_ready_o)
  );

  assign task_ready_o = (state_q == ST_IDLE);
  // 异常提前进入 ST_DONE 时，须等在途 PE 响应排空后再对外报告完成。
  assign done_valid_o = (state_q == ST_DONE) && !pe_inflight_q;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  assign pe_req_valid_o = dp_pe_req_valid;
  assign pe_req_local_tag_o = dp_pe_req_local_tag;
  assign pe_req_elementwise_o = dp_pe_req_elementwise;
  assign pe_req_dtype_a_o = dp_pe_req_dtype_a;
  assign pe_req_dtype_b_o = dp_pe_req_dtype_b;
  assign pe_req_group_enable_o = dp_pe_req_group_enable;
  assign pe_req_operand_a_o = dp_pe_req_operand_a;
  assign pe_req_operand_b_o = dp_pe_req_operand_b;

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

  npu_matrix_scalar_state_t state_d;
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
  logic pe_inflight_d;
  logic pe_error_d;
  logic [$bits(mac_use_src2_q)-1:0] mac_use_src2_d;
  logic [$bits(mac_bias_enable_q)-1:0] mac_bias_enable_d;
  logic [$bits(mac_requant_enable_q)-1:0] mac_requant_enable_d;

  // 统一处理访存/数值/描述符错误，并使尚未提交的 local-psum 失效。
  task automatic scalar_fail(
    input logic [7:0] status_i,
    input logic [47:0] fault_addr_i
  );
    begin
      status_d = status_i;
      fault_addr_d = fault_addr_i;
      if (opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD && local_psum_dirty_q) begin
        local_psum_valid_d = 1'b0;
        local_psum_has_data_d = 1'b0;
      end
      state_d = ST_DONE;
    end
  endtask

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
    pe_inflight_d = pe_inflight_q;
    pe_error_d = pe_error_q;
    if (pe_rsp_fire) begin
      pe_inflight_d = 1'b0;
      if (!pe_rsp_protocol_ok)
        pe_error_d = 1'b1;
    end
    if (pe_issue_fire)
      pe_inflight_d = 1'b1;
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
            pe_error_d = 1'b0;
            state_d = ST_CHECK;
          end
        end

        ST_CHECK: begin
          if (scalar_desc_status != NPU_STATUS_SUCCESS) begin
            status_d = scalar_desc_status;
            fault_addr_d = 48'd0;
            if (opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD &&
                local_psum_dirty_q) begin
              local_psum_valid_d = 1'b0;
              local_psum_has_data_d = 1'b0;
            end
            state_d = ST_DONE;
          end else if (opcode_q == NPU_MATRIX_GEMM_ZERO_LOCAL) begin
            local_psum_valid_d = 1'b1;
            local_psum_has_data_d = 1'b0;
            local_psum_m_d = matrix_m;
            local_psum_n_d = matrix_n;
            local_psum_ldc_d = ldc_bytes;
            local_psum_c_base_d = c_base;
            progress_d = {50'd0, zero_local_progress};
            status_d = NPU_STATUS_SUCCESS;
            state_d = ST_DONE;
          end else if (matrix_m == 0 || matrix_n == 0) begin
            status_d = NPU_STATUS_SUCCESS;
            state_d = ST_DONE;
          end else begin
            batch_d = 0;
            row_d = 0;
            col_d = 0;
            k_d = 0;
            b_n_tiles_d = 32'(({1'b0, matrix_n} + 33'd7) >> 3);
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
            requant_addr_d = requant_base;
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
      scalar_fail(NPU_STATUS_ADDR_FAULT, c_addr_q[47:0]);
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
      scalar_fail(NPU_STATUS_ADDR_FAULT, a_addr_q[47:0]);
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
      scalar_fail(memory_status_to_task(l1_rsp_status_i), a_addr_q[47:0]);
    end
            else begin
              state_d = ST_B_REQ;
            end
          end

        ST_B_REQ:
          if (!b_addr_valid)
            begin
      scalar_fail(NPU_STATUS_ADDR_FAULT, b_addr_q[47:0]);
    end
          else if (b_beat_cache_hit)
            state_d = ST_MAC_MUL;
          else if (l1_req_ready_i)
            state_d = ST_B_RSP;

        ST_B_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_valid_i && l1_rsp_status_i != 0)
              begin
      scalar_fail(memory_status_to_task(l1_rsp_status_i), b_addr_q[47:0]);
    end
            else begin
              state_d = ST_MAC_MUL;
            end
          end

        ST_MAC_MUL: begin
          if (pe_error_q) begin
            scalar_fail(NPU_STATUS_NUMERIC_EXCEPTION, 48'd0);
          end else if (!pe_inflight_q && pe_req_ready_i) begin
            // 发射当前乘法后立即推进下一拍地址与 k（末次 k 后的值在下一输出点会被重载），
            // 避免用 32 位比较结果门控 160 位地址/计数寄存器使能，同时隐藏 PE/L1 串行延迟。
            k_d = k_next;
            a_addr_d = a_addr_q + a_k_delta;
            b_addr_d = b_addr_q + b_k_delta;
            mac_use_local_psum_d = local_psum_opcode;
            mac_use_src2_d =
              (accum_from_src2 || residual_enable) &&
              !local_psum_opcode;
            mac_bias_enable_d = bias_enable;
            mac_requant_enable_d = requant_enable;
            state_d = mac_is_last ? ST_MAC_ACC : ST_A_REQ;
          end
        end

        ST_MAC_ACC: begin
          if (pe_rsp_valid_i) begin
            if (!pe_rsp_protocol_ok || pe_error_q) begin
              scalar_fail(NPU_STATUS_NUMERIC_EXCEPTION, 48'd0);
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
      scalar_fail(NPU_STATUS_ADDR_FAULT, src2_addr_q[47:0]);
    end
          else if (l1_req_ready_i)
            state_d = ST_SRC2_RSP;

        ST_SRC2_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              begin
      scalar_fail(memory_status_to_task(l1_rsp_status_i), src2_addr_q[47:0]);
    end
            else begin
              state_d = bias_enable ? ST_BIAS_REQ :
                         (requant_enable ? ST_REQUANT_REQ : ST_EPILOGUE);
            end
          end

        ST_BIAS_REQ:
          if (!bias_addr_valid)
            begin
      scalar_fail(NPU_STATUS_ADDR_FAULT, bias_addr_q[47:0]);
    end
          else if (l1_req_ready_i)
            state_d = ST_BIAS_RSP;

        ST_BIAS_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              begin
      scalar_fail(memory_status_to_task(l1_rsp_status_i), bias_addr_q[47:0]);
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
      scalar_fail(NPU_STATUS_ADDR_FAULT, requant_addr_q);
    end
          end else if (l1_req_ready_i)
            state_d = ST_REQUANT_RSP;

        ST_REQUANT_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              begin
      scalar_fail(memory_status_to_task(l1_rsp_status_i), requant_addr_q);
    end
            else if (l1_rsp_rdata_i[63:40] != 0)
              begin
      scalar_fail(NPU_STATUS_BAD_DESC, requant_addr_q);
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
      scalar_fail(NPU_STATUS_NUMERIC_EXCEPTION, c_addr_q[47:0]);
    end
          else
            state_d = ST_WRITE_REQ;
        end

        ST_WRITE_REQ:
          if (!c_addr_valid)
            begin
      scalar_fail(NPU_STATUS_ADDR_FAULT, c_addr_q[47:0]);
    end
          else if (l1_req_ready_i)
            state_d = ST_WRITE_RSP;

        ST_WRITE_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              begin
      scalar_fail(memory_status_to_task(l1_rsp_status_i), c_addr_q[47:0]);
    end
            else begin
              progress_d = progress_q + 1;
              state_d = ST_ADVANCE_OUTPUT;
            end
          end

        ST_LOCAL_PSUM_WRITE: begin
          if (dp_local_psum_overflow && overflow_mode == 8'd1)
            begin
      scalar_fail(NPU_STATUS_NUMERIC_EXCEPTION, 48'd0);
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
            requant_addr_d = requant_base;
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
            requant_addr_d = requant_base;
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
          if (done_ready_i && !pe_inflight_q)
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
      pe_inflight_q <= 1'b0;
      pe_error_q <= 1'b0;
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
      pe_inflight_q <= pe_inflight_d;
      pe_error_q <= pe_error_d;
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
      mac_use_src2_q <= mac_use_src2_d;
      mac_bias_enable_q <= mac_bias_enable_d;
      mac_requant_enable_q <= mac_requant_enable_d;
  end

endmodule
