module npu_matrix_multi_dtype_outer_engine #(
  parameter bit LOCAL_PSUM_ENABLE = 1'b1
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          task_supported_o,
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

  localparam logic [2:0] OUTER_PE_TAG_PREFIX = 3'b100;

  /*
   * Four arithmetic groups share the same sixteen 4x4 multipliers per group.
   * Let u be 1, 2, or 4 for INT16, INT8, or INT4.  A group computes u output
   * columns and u K terms for every column.  Four groups are divided between
   * rows and columns according to the remaining M extent:
   *
   *   row_parallel  column bundles per row
   *       4                    1
   *       2                    2
   *       1                    4
   *
   * The segmented contribution remains at 1x64, 2x32, or 4x16 precision
   * across all K steps in one sixteen-element K block.  It is narrowed only
   * when that K block is complete, then sign-extended into the wide output
   * accumulator.
   */
  typedef enum logic [4:0] {
    ST_IDLE,
    ST_START_TILE,
    ST_START_K_BLOCK,
    ST_START_K_STEP,
    ST_A_REQ,
    ST_A_RSP,
    ST_B_REQ,
    ST_B_RSP,
    ST_CORE_ISSUE,
    ST_CORE_DRAIN,
    ST_C_REQ,
    ST_C_RSP,
    ST_C_WRITE_REQ,
    ST_C_WRITE_RSP,
    ST_C_PACK,
    ST_PSUM_LOAD_REQ,
    ST_PSUM_LOAD_CAPTURE,
    ST_PSUM_STORE,
    ST_NEXT_TILE,
    ST_DONE
  } state_t;

  localparam integer PSUM_WORDS = 4096;

  state_t state_q;

  logic [7:0] opcode_q;
  logic [1:0] dtype_q;
  logic [1:0] c_dtype_q;
  logic [7:0] requant_shift_q;
  logic [31:0] matrix_m_q;
  logic [31:0] matrix_n_q;
  logic [31:0] matrix_k_q;
  logic [31:0] lda_bytes_q;
  logic [31:0] ldc_bytes_q;
  logic [31:0] b_n_tiles_q;
  logic [63:0] a_base_q;
  logic [63:0] b_base_q;
  logic [63:0] c_base_q;

  logic [31:0] row_base_q;
  logic [31:0] col_base_q;
  logic [31:0] k_block_base_q;
  logic [4:0] k_step_q;
  logic [2:0] u_q;
  logic [2:0] row_parallel_q;
  logic [2:0] col_bundle_count_q;
  logic [4:0] col_span_q;
  logic [2:0] valid_rows_q;
  logic [4:0] valid_cols_q;
  logic [2:0] valid_k_q;

  logic [2:0] a_load_row_q;
  logic [2:0] a_load_k_q;
  logic [2:0] b_load_k_q;
  logic [4:0] b_load_col_q;
  logic [2:0] output_row_q;
  logic [4:0] output_col_q;

  logic a_read_cache_valid_q;
  logic [60:0] a_read_cache_tag_q;
  logic [63:0] a_read_cache_data_q;
  logic b_read_cache_valid_q;
  logic [60:0] b_read_cache_tag_q;
  logic [63:0] b_read_cache_data_q;

  logic signed [15:0] a_local_q [0:3][0:3];
  logic signed [15:0] b_local_q [0:3][0:15];
  logic signed [63:0] output_accum_q [0:3][0:15];

  logic [63:0] core_operand_a [0:3];
  logic [63:0] core_operand_b [0:3];
  logic [7:0] pe_request_sequence_q;
  logic psum_request_slot_ready;
  logic psum_response_update;
  logic psum_response_error;
  logic psum_block_done;
  logic [255:0] psum_block_sum;
  logic psum_request_outstanding;

  logic [63:0] c_write_data_q;
  logic [7:0] c_write_strobe_q;

  logic psum_ram_read_en;
  logic psum_ram_write_en;
  logic [11:0] psum_ram_addr;
  logic [31:0] psum_ram_write_data;
  logic [31:0] psum_ram_read_data_q;
  logic psum_valid_q;
  logic psum_has_data_q;
  logic [31:0] psum_m_q;
  logic [31:0] psum_n_q;
  logic [31:0] psum_ldc_q;
  logic [63:0] psum_c_base_q;
  logic bypass_active_q;

  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;

  logic [63:0] compute_cycle_count;
  logic [63:0] base_multiplier_slot_count;
  logic [63:0] useful_product_count;
  logic [63:0] operand_load_cycle_count;
  logic [63:0] l1_wait_cycle_count;
  logic [63:0] local_buffer_wait_cycle_count;
  logic [63:0] response_load_overlap_count_q;

  wire [31:0] incoming_m = desc_i[16'h40 * 8 +: 32];
  wire [31:0] incoming_n = desc_i[16'h44 * 8 +: 32];
  wire [31:0] incoming_k = desc_i[16'h48 * 8 +: 32];
  wire [31:0] incoming_lda = desc_i[16'h60 * 8 +: 32];
  wire [31:0] incoming_ldb = desc_i[16'h64 * 8 +: 32];
  wire [31:0] incoming_ldc = desc_i[16'h68 * 8 +: 32];
  wire [31:0] incoming_numeric = desc_i[448 +: 32];
  wire [1:0] incoming_a_dtype = incoming_numeric[1:0];
  wire [1:0] incoming_b_dtype = incoming_numeric[3:2];
  wire [1:0] incoming_src2_dtype = incoming_numeric[5:4];
  wire [1:0] incoming_c_dtype = incoming_numeric[7:6];
  wire [7:0] incoming_a_pack = desc_i[16'h90 * 8 +: 8];
  wire [7:0] incoming_b_pack = desc_i[16'h91 * 8 +: 8];
  wire [7:0] incoming_c_pack = desc_i[16'h92 * 8 +: 8];

  wire incoming_pack_valid =
    (incoming_a_dtype == NPU_DTYPE_INT4 &&
     incoming_a_pack == 8'd1 && incoming_b_pack == 8'd3) ||
    (incoming_a_dtype == NPU_DTYPE_INT8 &&
     incoming_a_pack == 8'd0 && incoming_b_pack == 8'd2) ||
    (incoming_a_dtype == NPU_DTYPE_INT16 &&
     incoming_a_pack == 8'd5 && incoming_b_pack == 8'd6);

  wire [31:0] incoming_a_row_bytes =
    incoming_a_dtype == NPU_DTYPE_INT4
      ? (incoming_k + 1'b1) >> 1 :
    incoming_a_dtype == NPU_DTYPE_INT8
      ? incoming_k :
      incoming_k << 1;
  wire [31:0] incoming_b_row_bytes =
    incoming_a_dtype == NPU_DTYPE_INT4
      ? (incoming_n + 1'b1) >> 1 :
    incoming_a_dtype == NPU_DTYPE_INT8
      ? incoming_n :
      incoming_n << 1;
  wire [31:0] incoming_c_row_bytes =
    incoming_c_dtype == NPU_DTYPE_INT4
      ? (incoming_n + 1'b1) >> 1 :
    incoming_c_dtype == NPU_DTYPE_INT8
      ? incoming_n :
    incoming_c_dtype == NPU_DTYPE_INT16
      ? incoming_n << 1 :
      incoming_n << 2;
  wire incoming_c_pack_valid =
    (incoming_c_dtype == NPU_DTYPE_INT4 &&
     incoming_c_pack == 8'd1) ||
    (incoming_c_dtype == NPU_DTYPE_INT8 &&
     incoming_c_pack == 8'd0) ||
    (incoming_c_dtype == NPU_DTYPE_INT16 &&
     incoming_c_pack == 8'd5) ||
    (incoming_c_dtype == NPU_DTYPE_INT32 &&
     incoming_c_pack == 8'd4);
  wire incoming_a_alignment_valid =
    incoming_a_dtype != NPU_DTYPE_INT16 ||
    (
      desc_i[64] == 1'b0 &&
      incoming_lda[0] == 1'b0
    );
  wire incoming_b_alignment_valid =
    incoming_b_dtype != NPU_DTYPE_INT16 ||
    desc_i[128] == 1'b0;
  wire incoming_c_alignment_valid =
    (
      incoming_c_dtype == NPU_DTYPE_INT4 ||
      incoming_c_dtype == NPU_DTYPE_INT8
    ) ||
    (
      incoming_c_dtype == NPU_DTYPE_INT16 &&
      desc_i[256] == 1'b0 &&
      incoming_ldc[0] == 1'b0
    ) ||
    (
      incoming_c_dtype == NPU_DTYPE_INT32 &&
      desc_i[257:256] == 2'b00 &&
      incoming_ldc[1:0] == 2'b00
    );
  wire incoming_accum_valid =
    (
      opcode_i == NPU_MATRIX_GEMM_ACCUM ||
      opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD
    ) &&
    desc_i[16'h5c * 8 +: 32] == 32'h0000_0040 &&
    incoming_src2_dtype == NPU_DTYPE_INT32 &&
    incoming_c_dtype == NPU_DTYPE_INT32 &&
    incoming_c_pack == 8'd4 &&
    desc_i[192 +: 64] == desc_i[256 +: 64] &&
    desc_i[16'h9c * 8 +: 32] == 0 &&
    desc_i[16'ha4 * 8 +: 16] == 0 &&
    desc_i[16'hb0 * 8 +: 16] == 0;
  wire incoming_zero_local_valid =
    opcode_i == NPU_MATRIX_GEMM_ZERO_LOCAL &&
    desc_i[7:0] == 8'h01 &&
    desc_i[15:8] == 8'h02 &&
    desc_i[31:16] == 16'd256 &&
    incoming_m != 0 && incoming_m <= 32'd64 &&
    incoming_n != 0 && incoming_n <= 32'd64 &&
    incoming_k == 0 &&
    desc_i[16'h4c * 8 +: 32] == 32'd1 &&
    incoming_c_dtype == NPU_DTYPE_INT32 &&
    incoming_c_pack == 8'd4 &&
    incoming_c_alignment_valid &&
    incoming_ldc >= (incoming_n << 2) &&
    desc_i[256 + 20 +: 44] == 0;
  wire incoming_gemm_int32_valid =
    opcode_i == NPU_MATRIX_GEMM &&
    desc_i[16'h5c * 8 +: 32] == 32'h0000_0080 &&
    incoming_c_dtype == NPU_DTYPE_INT32 &&
    incoming_c_pack == 8'd4 &&
    desc_i[16'h9c * 8 +: 32] == 0 &&
    desc_i[16'ha4 * 8 +: 16] == 0 &&
    desc_i[16'hb0 * 8 +: 16] == 0;
  wire incoming_gemm_narrow_valid =
    opcode_i == NPU_MATRIX_GEMM &&
    desc_i[16'h5c * 8 +: 32] == 32'h0000_00a0 &&
    incoming_c_dtype != NPU_DTYPE_INT32 &&
    incoming_c_pack_valid &&
    desc_i[16'h9c * 8 +: 32] == 32'd1 &&
    desc_i[16'ha4 * 8 +: 8] == 8'd1 &&
    desc_i[16'ha6 * 8 +: 8] == 8'd8 &&
    desc_i[16'ha8 * 8 +: 32] >= 32'd8 &&
    desc_i[16'hb0 * 8 +: 8] == 8'd1 &&
    desc_i[16'hb1 * 8 +: 8] <= 8'd31;

  wire incoming_compute_desc_valid =
    (
      incoming_accum_valid ||
      incoming_gemm_int32_valid ||
      incoming_gemm_narrow_valid
    ) &&
    desc_i[7:0] == 8'h01 &&
    desc_i[15:8] == 8'h02 &&
    desc_i[31:16] == 16'd256 &&
    incoming_m != 0 && incoming_m <= 32'd64 &&
    incoming_n != 0 && incoming_n <= 32'd64 &&
    incoming_k != 0 &&
    desc_i[16'h4c * 8 +: 32] == 32'd1 &&
    incoming_a_dtype == incoming_b_dtype &&
    incoming_a_dtype != NPU_DTYPE_INT32 &&
    incoming_pack_valid &&
    incoming_c_pack_valid &&
    incoming_a_alignment_valid &&
    incoming_b_alignment_valid &&
    incoming_c_alignment_valid &&
    incoming_lda >= incoming_a_row_bytes &&
    incoming_ldb >= incoming_b_row_bytes &&
    incoming_ldc >= incoming_c_row_bytes &&
    desc_i[64 + 20 +: 44] == 0 &&
    desc_i[128 + 20 +: 44] == 0 &&
    desc_i[192 + 20 +: 44] == 0 &&
    desc_i[256 + 20 +: 44] == 0 &&
    desc_i[16'h93 * 8 +: 8] == 0 &&
    desc_i[16'h94 * 8 +: 8] == 0 &&
    desc_i[16'h95 * 8 +: 8] == 0 &&
    desc_i[16'h98 * 8 +: 32] == 0 &&
    desc_i[16'ha0 * 8 +: 32] == 0 &&
    desc_i[16'ha5 * 8 +: 8] == 0;
  wire incoming_desc_valid =
    (LOCAL_PSUM_ENABLE && incoming_zero_local_valid) ||
    (
      incoming_compute_desc_valid &&
      (
        LOCAL_PSUM_ENABLE ||
        (
          opcode_i != NPU_MATRIX_GEMM_ACCUM_HOLD &&
          opcode_i != NPU_MATRIX_GEMM_ACCUM
        )
      )
    );
  assign task_supported_o = incoming_desc_valid;
  assign local_psum_valid_o =
    LOCAL_PSUM_ENABLE && psum_valid_q;
  wire incoming_psum_match =
    psum_valid_q &&
    psum_m_q == incoming_m &&
    psum_n_q == incoming_n &&
    psum_ldc_q == incoming_ldc &&
    psum_c_base_q == desc_i[256 +: 64];

  wire [31:0] m_remaining = matrix_m_q - row_base_q;
  wire [31:0] n_remaining = matrix_n_q - col_base_q;
  wire [2:0] selected_row_parallel =
    m_remaining >= 32'd4 ? 3'd4 :
    m_remaining >= 32'd2 ? 3'd2 : 3'd1;
  wire [2:0] selected_col_bundle_count =
    m_remaining >= 32'd4 ? 3'd1 :
    m_remaining >= 32'd2 ? 3'd2 : 3'd4;
  wire [2:0] selected_u =
    dtype_q == NPU_DTYPE_INT16 ? 3'd1 :
    dtype_q == NPU_DTYPE_INT8 ? 3'd2 : 3'd4;
  wire [4:0] selected_col_span =
    {2'd0, selected_col_bundle_count} *
    {2'd0, selected_u};
  wire [4:0] selected_valid_cols =
    n_remaining >= {27'd0, selected_col_span}
      ? selected_col_span : n_remaining[4:0];

  wire [31:0] global_a_row =
    row_base_q + {29'd0, a_load_row_q};
  wire [31:0] global_a_k =
    k_block_base_q + {27'd0, k_step_q} +
    {29'd0, a_load_k_q};
  wire [63:0] a_row_offset =
    {32'd0, global_a_row} * {32'd0, lda_bytes_q};
  wire [63:0] a_element_offset =
    dtype_q == NPU_DTYPE_INT4
      ? {33'd0, global_a_k[31:1]} :
    dtype_q == NPU_DTYPE_INT8
      ? {32'd0, global_a_k} :
      {31'd0, global_a_k, 1'b0};
  wire [63:0] a_element_addr =
    a_base_q + a_row_offset + a_element_offset;
  wire [63:0] a_beat_addr = {a_element_addr[63:3], 3'b000};
  wire a_read_cache_hit =
    a_read_cache_valid_q &&
    a_read_cache_tag_q == a_beat_addr[63:3];

  wire [31:0] global_b_k =
    k_block_base_q + {27'd0, k_step_q} +
    {29'd0, b_load_k_q};
  wire [31:0] global_b_col =
    col_base_q + {27'd0, b_load_col_q};
  wire [63:0] b_element_index =
    (
      (
        (
          {32'd0, global_b_k[31:4]} *
          {32'd0, b_n_tiles_q}
        ) +
        {35'd0, global_b_col[31:3]}
      ) << 7
    ) +
    {57'd0, global_b_k[3:0], 3'b000} +
    {61'd0, global_b_col[2:0]};
  wire [63:0] b_element_offset =
    dtype_q == NPU_DTYPE_INT4
      ? b_element_index >> 1 :
    dtype_q == NPU_DTYPE_INT8
      ? b_element_index :
      b_element_index << 1;
  wire [63:0] b_element_addr = b_base_q + b_element_offset;
  wire [63:0] b_beat_addr = {b_element_addr[63:3], 3'b000};
  wire b_read_cache_hit =
    b_read_cache_valid_q &&
    b_read_cache_tag_q == b_beat_addr[63:3];

  wire [31:0] global_c_row =
    row_base_q + {29'd0, output_row_q};
  wire [31:0] global_c_col =
    col_base_q + {27'd0, output_col_q};
  wire [63:0] c_element_offset =
    c_dtype_q == NPU_DTYPE_INT4
      ? {33'd0, global_c_col[31:1]} :
    c_dtype_q == NPU_DTYPE_INT8
      ? {32'd0, global_c_col} :
    c_dtype_q == NPU_DTYPE_INT16
      ? {31'd0, global_c_col, 1'b0} :
      {30'd0, global_c_col, 2'b00};
  wire [63:0] c_element_addr =
    c_base_q +
    ({32'd0, global_c_row} * {32'd0, ldc_bytes_q}) +
    c_element_offset;
  wire [63:0] c_beat_addr = {c_element_addr[63:3], 3'b000};
  wire [11:0] current_psum_addr = {
    global_c_row[5:0],
    global_c_col[5:0]
  };

  wire [31:0] k_block_remaining =
    matrix_k_q - k_block_base_q;
  wire [4:0] k_block_length =
    k_block_remaining >= 32'd16
      ? 5'd16 : k_block_remaining[4:0];
  wire [5:0] k_step_remaining =
    {1'b0, k_block_length} - {1'b0, k_step_q};
  wire [2:0] selected_valid_k =
    k_step_remaining >= {3'd0, u_q}
      ? u_q : k_step_remaining[2:0];
  wire last_k_step =
    {1'b0, k_step_q} + {3'd0, u_q} >=
    {1'b0, k_block_length};
  wire last_k_block =
    k_block_base_q + 32'd16 >= matrix_k_q;
  wire [10:0] current_pe_request_tag = {
    OUTER_PE_TAG_PREFIX,
    pe_request_sequence_q
  };
  wire pe_request_accept =
    pe_req_valid_o && pe_req_ready_i;
  wire next_step_load_active =
    state_q == ST_START_K_STEP ||
    state_q == ST_A_REQ ||
    state_q == ST_A_RSP ||
    state_q == ST_B_REQ ||
    state_q == ST_B_RSP ||
    state_q == ST_CORE_ISSUE;

  wire [63:0] loaded_a_value = load_element(
    a_read_cache_hit ? a_read_cache_data_q : l1_rsp_rdata_i,
    a_element_addr[2:0],
    dtype_q == NPU_DTYPE_INT4 && global_a_k[0],
    dtype_q
  );
  wire [63:0] loaded_b_value = load_element(
    b_read_cache_hit ? b_read_cache_data_q : l1_rsp_rdata_i,
    b_element_addr[2:0],
    dtype_q == NPU_DTYPE_INT4 && b_element_index[0],
    dtype_q
  );

  function automatic logic [31:0] add_int32_saturate(
    input logic signed [63:0] accumulator,
    input logic [31:0] old_value
  );
    logic signed [64:0] sum;
    begin
      sum =
        {accumulator[63], accumulator} +
        {{33{old_value[31]}}, old_value};
      if (sum < -65'sd2147483648)
        return 32'h8000_0000;
      if (sum > 65'sd2147483647)
        return 32'h7fff_ffff;
      return sum[31:0];
    end
  endfunction

  function automatic logic signed [63:0] round_shift_nearest_even(
    input logic signed [63:0] value,
    input logic [7:0] shift
  );
    logic negative;
    logic [63:0] magnitude;
    logic [63:0] quotient;
    logic [63:0] remainder;
    logic [63:0] halfway;
    logic increment;
    logic [63:0] rounded_magnitude;
    begin
      negative = value < 0;
      magnitude =
        negative ? $unsigned(-value) : $unsigned(value);
      if (shift == 0) begin
        quotient = magnitude;
        remainder = 64'd0;
        halfway = 64'd0;
        increment = 1'b0;
      end else begin
        quotient = magnitude >> shift;
        remainder = magnitude & ((64'd1 << shift) - 1'b1);
        halfway = 64'd1 << (shift - 1'b1);
        increment =
          remainder > halfway ||
          (remainder == halfway && quotient[0]);
      end
      rounded_magnitude =
        quotient + {{63{1'b0}}, increment};
      if (negative)
        return -$signed(rounded_magnitude);
      return $signed(rounded_magnitude);
    end
  endfunction

  function automatic logic signed [31:0] requant_output32(
    input logic signed [63:0] value,
    input logic [7:0] shift,
    input logic [1:0] dtype
  );
    begin
      return 32'(
        clip_to_dtype(
          round_shift_nearest_even(value, shift), dtype
        )
      );
    end
  endfunction

  function automatic logic signed [63:0] full_segment(
    input logic [1:0] dtype,
    input logic [63:0] packed_value,
    input integer lane
  );
    logic signed [31:0] value32;
    logic signed [15:0] value16;
    begin
      value32 = 32'sd0;
      value16 = 16'sd0;
      case (dtype)
        NPU_DTYPE_INT16: begin
          return $signed(packed_value);
        end
        NPU_DTYPE_INT8: begin
          value32 = $signed(32'(packed_value >> (lane * 32)));
          return {{32{value32[31]}}, value32};
        end
        default: begin
          value16 = $signed(16'(packed_value >> (lane * 16)));
          return {{48{value16[15]}}, value16};
        end
      endcase
    end
  endfunction

  function automatic integer group_row_index(
    input integer group_value,
    input logic [2:0] bundle_count
  );
    case (bundle_count)
      3'd1: return group_value;
      3'd2: return group_value >> 1;
      default: return 0;
    endcase
  endfunction

  function automatic integer group_col_base(
    input integer group_value,
    input logic [2:0] bundle_count,
    input logic [2:0] lanes_per_group
  );
    case (bundle_count)
      3'd1: return 0;
      3'd2: return (group_value & 1) * lanes_per_group;
      default: return group_value * lanes_per_group;
    endcase
  endfunction

  task automatic fail_task(
    input logic [7:0] fail_status,
    input logic [47:0] fail_addr
  );
    begin
      status_q <= fail_status;
      fault_addr_q <= fail_addr;
      psum_valid_q <= 1'b0;
      psum_has_data_q <= 1'b0;
      bypass_active_q <= 1'b0;
      state_q <= ST_DONE;
    end
  endtask

  integer pack_group;
  integer pack_col;
  integer pack_k;
  always_comb begin : pack_core_operands
    integer local_row;
    integer local_col;
    integer logical_index;

    for (pack_group = 0; pack_group < 4; pack_group++) begin
      core_operand_a[pack_group] = 64'd0;
      core_operand_b[pack_group] = 64'd0;
      local_row =
        group_row_index(pack_group, col_bundle_count_q);
      for (pack_col = 0; pack_col < 4; pack_col++) begin
        local_col =
          group_col_base(
            pack_group, col_bundle_count_q, u_q
          ) + pack_col;
        for (pack_k = 0; pack_k < 4; pack_k++) begin
          logical_index = pack_col * u_q + pack_k;
          if (
            pack_col < u_q &&
            pack_k < valid_k_q &&
            local_row < valid_rows_q &&
            local_col < valid_cols_q
          ) begin
            case (dtype_q)
              NPU_DTYPE_INT16: begin
                core_operand_a[pack_group][15:0] =
                  a_local_q[local_row][pack_k];
                core_operand_b[pack_group][15:0] =
                  b_local_q[pack_k][local_col];
              end
              NPU_DTYPE_INT8: begin
                core_operand_a[pack_group][
                  logical_index * 8 +: 8
                ] = a_local_q[local_row][pack_k][7:0];
                core_operand_b[pack_group][
                  logical_index * 8 +: 8
                ] = b_local_q[pack_k][local_col][7:0];
              end
              default: begin
                core_operand_a[pack_group][
                  logical_index * 4 +: 4
                ] = a_local_q[local_row][pack_k][3:0];
                core_operand_b[pack_group][
                  logical_index * 4 +: 4
                ] = b_local_q[pack_k][local_col][3:0];
              end
            endcase
          end
        end
      end
    end
  end

  always_comb begin : drive_pe_request
    pe_req_valid_o =
      state_q == ST_CORE_ISSUE &&
      psum_request_slot_ready;
    pe_req_local_tag_o = current_pe_request_tag;
    pe_req_elementwise_o = 1'b0;
    pe_req_dtype_a_o = dtype_q;
    pe_req_dtype_b_o = dtype_q;
    pe_req_group_enable_o = 4'b1111;
    pe_req_operand_a_o = 256'd0;
    pe_req_operand_b_o = 256'd0;
    for (integer pe_group = 0; pe_group < 4; pe_group++) begin
      pe_req_operand_a_o[pe_group * 64 +: 64] =
        core_operand_a[pe_group];
      pe_req_operand_b_o[pe_group * 64 +: 64] =
        core_operand_b[pe_group];
    end
  end

  npu_matrix_psum_pipeline u_psum_pipeline (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(state_q == ST_IDLE || state_q == ST_DONE),
    .block_start_i(state_q == ST_START_K_BLOCK),
    .block_dtype_i(dtype_q),
    .request_slot_ready_o(psum_request_slot_ready),
    .request_accept_i(pe_request_accept),
    .request_tag_i(current_pe_request_tag),
    .request_last_step_i(last_k_step),
    .response_valid_i(pe_rsp_valid_i),
    .response_tag_i(pe_rsp_local_tag_i),
    .response_elementwise_i(pe_rsp_elementwise_i),
    .response_dtype_a_i(pe_rsp_dtype_a_i),
    .response_dtype_b_i(pe_rsp_dtype_b_i),
    .response_group_enable_i(pe_rsp_group_enable_i),
    .response_pair_valid_i(pe_rsp_pair_valid_i),
    .response_error_i(pe_rsp_error_i),
    .response_contributions_i(pe_rsp_dot_contributions_i),
    .response_update_o(psum_response_update),
    .response_error_o(psum_response_error),
    .block_done_o(psum_block_done),
    .block_sum_o(psum_block_sum),
    .request_outstanding_o(psum_request_outstanding)
  );

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  always_comb begin
    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;
    psum_ram_read_en = 1'b0;
    psum_ram_write_en = 1'b0;
    psum_ram_addr = current_psum_addr;
    psum_ram_write_data =
      add_int32_saturate(
        output_accum_q[
          output_row_q[1:0]
        ][output_col_q[3:0]],
        32'd0
      );

    case (state_q)
      ST_A_REQ: begin
        l1_req_valid_o =
          !a_read_cache_hit && a_beat_addr[63:20] == 0;
        l1_req_addr_o = a_beat_addr[19:0];
      end
      ST_A_RSP:
        l1_rsp_ready_o = 1'b1;
      ST_B_REQ: begin
        l1_req_valid_o =
          !b_read_cache_hit && b_beat_addr[63:20] == 0;
        l1_req_addr_o = b_beat_addr[19:0];
      end
      ST_B_RSP:
        l1_rsp_ready_o = 1'b1;
      ST_C_REQ: begin
        l1_req_valid_o = c_beat_addr[63:20] == 0;
        l1_req_addr_o = c_beat_addr[19:0];
      end
      ST_C_RSP:
        l1_rsp_ready_o = 1'b1;
      ST_C_WRITE_REQ: begin
        l1_req_valid_o = c_beat_addr[63:20] == 0;
        l1_req_write_o = 1'b1;
        l1_req_addr_o = c_beat_addr[19:0];
        l1_req_wdata_o = c_write_data_q;
        l1_req_wstrb_o = c_write_strobe_q;
      end
      ST_C_WRITE_RSP:
        l1_rsp_ready_o = 1'b1;
      ST_PSUM_LOAD_REQ:
        psum_ram_read_en = 1'b1;
      ST_PSUM_STORE:
        psum_ram_write_en = 1'b1;
      default: begin end
    endcase
  end

  generate
    if (LOCAL_PSUM_ENABLE) begin : g_local_psum_ram
      (* ram_style = "block" *)
      logic [31:0] psum_ram_q [0:PSUM_WORDS-1];

      always_ff @(posedge clk_i) begin
        if (psum_ram_read_en)
          psum_ram_read_data_q <= psum_ram_q[psum_ram_addr];
        if (psum_ram_write_en)
          psum_ram_q[psum_ram_addr] <= psum_ram_write_data;
      end
    end else begin : g_no_local_psum_ram
      wire unused_psum_ram_controls = ^{
        psum_ram_read_en,
        psum_ram_write_en,
        psum_ram_addr,
        psum_ram_write_data
      };

      always_ff @(posedge clk_i)
        psum_ram_read_data_q <= 32'd0;
    end
  endgenerate

  integer row_index;
  integer col_index;
  integer group;
  integer lane;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      opcode_q <= NPU_MATRIX_GEMM_ACCUM;
      dtype_q <= NPU_DTYPE_INT8;
      c_dtype_q <= NPU_DTYPE_INT32;
      requant_shift_q <= 8'd0;
      matrix_m_q <= 32'd0;
      matrix_n_q <= 32'd0;
      matrix_k_q <= 32'd0;
      lda_bytes_q <= 32'd0;
      ldc_bytes_q <= 32'd0;
      b_n_tiles_q <= 32'd0;
      a_base_q <= 64'd0;
      b_base_q <= 64'd0;
      c_base_q <= 64'd0;
      row_base_q <= 32'd0;
      col_base_q <= 32'd0;
      k_block_base_q <= 32'd0;
      k_step_q <= 5'd0;
      u_q <= 3'd1;
      row_parallel_q <= 3'd1;
      col_bundle_count_q <= 3'd4;
      col_span_q <= 5'd4;
      valid_rows_q <= 3'd1;
      valid_cols_q <= 5'd0;
      valid_k_q <= 3'd0;
      a_load_row_q <= 3'd0;
      a_load_k_q <= 3'd0;
      b_load_k_q <= 3'd0;
      b_load_col_q <= 5'd0;
      output_row_q <= 3'd0;
      output_col_q <= 5'd0;
      a_read_cache_valid_q <= 1'b0;
      a_read_cache_tag_q <= 61'd0;
      a_read_cache_data_q <= 64'd0;
      b_read_cache_valid_q <= 1'b0;
      b_read_cache_tag_q <= 61'd0;
      b_read_cache_data_q <= 64'd0;
      pe_request_sequence_q <= 8'd0;
      c_write_data_q <= 64'd0;
      c_write_strobe_q <= 8'd0;
      psum_valid_q <= 1'b0;
      psum_has_data_q <= 1'b0;
      psum_m_q <= 32'd0;
      psum_n_q <= 32'd0;
      psum_ldc_q <= 32'd0;
      psum_c_base_q <= 64'd0;
      bypass_active_q <= 1'b0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= 64'd0;
      compute_cycle_count <= 64'd0;
      base_multiplier_slot_count <= 64'd0;
      useful_product_count <= 64'd0;
      operand_load_cycle_count <= 64'd0;
      l1_wait_cycle_count <= 64'd0;
      local_buffer_wait_cycle_count <= 64'd0;
      response_load_overlap_count_q <= 64'd0;
      for (row_index = 0; row_index < 4; row_index++) begin
        for (col_index = 0; col_index < 4; col_index++)
          a_local_q[row_index][col_index] <= 16'sd0;
        for (col_index = 0; col_index < 16; col_index++) begin
          b_local_q[row_index][col_index] <= 16'sd0;
          output_accum_q[row_index][col_index] <= 64'sd0;
        end
      end
    end else begin
      if (
        state_q == ST_A_REQ || state_q == ST_A_RSP ||
        state_q == ST_B_REQ || state_q == ST_B_RSP
      )
        operand_load_cycle_count <= operand_load_cycle_count + 1'b1;
      if (
        (state_q == ST_A_REQ && !a_read_cache_hit &&
         a_beat_addr[63:20] == 0 &&
         !l1_req_ready_i) ||
        (state_q == ST_B_REQ && !b_read_cache_hit &&
         b_beat_addr[63:20] == 0 &&
         !l1_req_ready_i) ||
        ((state_q == ST_A_RSP || state_q == ST_B_RSP) &&
         !l1_rsp_valid_i)
      )
        l1_wait_cycle_count <= l1_wait_cycle_count + 1'b1;
      if (
        state_q == ST_CORE_ISSUE &&
        (!psum_request_slot_ready || !pe_req_ready_i)
      )
        local_buffer_wait_cycle_count <=
          local_buffer_wait_cycle_count + 1'b1;
      if (psum_response_update && next_step_load_active)
        response_load_overlap_count_q <=
          response_load_overlap_count_q + 1'b1;

      if (
        psum_response_error &&
        state_q != ST_IDLE &&
        state_q != ST_DONE
      )
        fail_task(NPU_STATUS_NUMERIC_EXCEPTION, 48'd0);
      else case (state_q)
        ST_IDLE: begin
          status_q <= NPU_STATUS_SUCCESS;
          fault_addr_q <= 48'd0;
          progress_q <= 64'd0;
          if (task_valid_i) begin
            a_read_cache_valid_q <= 1'b0;
            b_read_cache_valid_q <= 1'b0;
            compute_cycle_count <= 64'd0;
            base_multiplier_slot_count <= 64'd0;
            useful_product_count <= 64'd0;
            operand_load_cycle_count <= 64'd0;
            l1_wait_cycle_count <= 64'd0;
            local_buffer_wait_cycle_count <= 64'd0;
            response_load_overlap_count_q <= 64'd0;
            pe_request_sequence_q <= 8'd0;
            if (!incoming_desc_valid) begin
              status_q <= NPU_STATUS_BAD_DESC;
              state_q <= ST_DONE;
            end else if (incoming_zero_local_valid) begin
              psum_valid_q <= 1'b1;
              psum_has_data_q <= 1'b0;
              psum_m_q <= incoming_m;
              psum_n_q <= incoming_n;
              psum_ldc_q <= incoming_ldc;
              psum_c_base_q <= desc_i[256 +: 64];
              bypass_active_q <= 1'b0;
              progress_q <=
                {32'd0, incoming_m} * {32'd0, incoming_n};
              state_q <= ST_DONE;
            end else if (
              (
                opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD ||
                (
                  opcode_i == NPU_MATRIX_GEMM_ACCUM &&
                  psum_valid_q
                )
              ) &&
              !incoming_psum_match
            ) begin
              psum_valid_q <= 1'b0;
              psum_has_data_q <= 1'b0;
              bypass_active_q <= 1'b0;
              status_q <= NPU_STATUS_BAD_DESC;
              state_q <= ST_DONE;
            end else begin
              opcode_q <= opcode_i;
              dtype_q <= incoming_a_dtype;
              c_dtype_q <= incoming_c_dtype;
              requant_shift_q <= desc_i[16'hb1 * 8 +: 8];
              matrix_m_q <= incoming_m;
              matrix_n_q <= incoming_n;
              matrix_k_q <= incoming_k;
              lda_bytes_q <= incoming_lda;
              ldc_bytes_q <= incoming_ldc;
              b_n_tiles_q <= (incoming_n + 32'd7) >> 3;
              a_base_q <= desc_i[64 +: 64];
              b_base_q <= desc_i[128 +: 64];
              c_base_q <= desc_i[256 +: 64];
              row_base_q <= 32'd0;
              col_base_q <= 32'd0;
              bypass_active_q <=
                opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD ||
                (
                  opcode_i == NPU_MATRIX_GEMM_ACCUM &&
                  psum_valid_q
                );
              if (
                opcode_i != NPU_MATRIX_GEMM_ACCUM_HOLD &&
                opcode_i != NPU_MATRIX_GEMM_ACCUM
              ) begin
                psum_valid_q <= 1'b0;
                psum_has_data_q <= 1'b0;
              end
              state_q <= ST_START_TILE;
            end
          end
        end

        ST_START_TILE: begin
          u_q <= selected_u;
          row_parallel_q <= selected_row_parallel;
          col_bundle_count_q <= selected_col_bundle_count;
          col_span_q <= selected_col_span;
          valid_rows_q <= selected_row_parallel;
          valid_cols_q <= selected_valid_cols;
          k_block_base_q <= 32'd0;
          output_row_q <= 3'd0;
          output_col_q <= 5'd0;
          for (row_index = 0; row_index < 4; row_index++)
            for (col_index = 0; col_index < 16; col_index++)
              output_accum_q[row_index][col_index] <= 64'sd0;
          if (bypass_active_q && psum_has_data_q)
            state_q <= ST_PSUM_LOAD_REQ;
          else
            state_q <= ST_START_K_BLOCK;
        end

        ST_PSUM_LOAD_REQ:
          state_q <= ST_PSUM_LOAD_CAPTURE;

        ST_PSUM_LOAD_CAPTURE: begin
          output_accum_q[
            output_row_q[1:0]
          ][output_col_q[3:0]] <=
            {{32{psum_ram_read_data_q[31]}},
             psum_ram_read_data_q};
          if (output_col_q + 1 < valid_cols_q) begin
            output_col_q <= output_col_q + 1'b1;
            state_q <= ST_PSUM_LOAD_REQ;
          end else if (output_row_q + 1 < valid_rows_q) begin
            output_row_q <= output_row_q + 1'b1;
            output_col_q <= 5'd0;
            state_q <= ST_PSUM_LOAD_REQ;
          end else begin
            output_row_q <= 3'd0;
            output_col_q <= 5'd0;
            state_q <= ST_START_K_BLOCK;
          end
        end

        ST_START_K_BLOCK: begin
          k_step_q <= 5'd0;
          state_q <= ST_START_K_STEP;
        end

        ST_START_K_STEP: begin
          valid_k_q <= selected_valid_k;
          a_load_row_q <= 3'd0;
          a_load_k_q <= 3'd0;
          for (row_index = 0; row_index < 4; row_index++)
            for (col_index = 0; col_index < 4; col_index++)
              a_local_q[row_index][col_index] <= 16'sd0;
          for (row_index = 0; row_index < 4; row_index++)
            for (col_index = 0; col_index < 16; col_index++)
              b_local_q[row_index][col_index] <= 16'sd0;
          state_q <= ST_A_REQ;
        end

        ST_A_REQ:
          if (a_beat_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, a_beat_addr[47:0]);
          else if (a_read_cache_hit) begin
            a_local_q[a_load_row_q[1:0]][a_load_k_q[1:0]] <=
              loaded_a_value[15:0];
            if (a_load_k_q + 1 < valid_k_q) begin
              a_load_k_q <= a_load_k_q + 1'b1;
            end else if (a_load_row_q + 1 < valid_rows_q) begin
              a_load_row_q <= a_load_row_q + 1'b1;
              a_load_k_q <= 3'd0;
            end else begin
              b_load_k_q <= 3'd0;
              b_load_col_q <= 5'd0;
              state_q <= ST_B_REQ;
            end
          end else if (l1_req_ready_i)
            state_q <= ST_A_RSP;

        ST_A_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                a_beat_addr[47:0]
              );
            else begin
              a_read_cache_valid_q <= 1'b1;
              a_read_cache_tag_q <= a_beat_addr[63:3];
              a_read_cache_data_q <= l1_rsp_rdata_i;
              a_local_q[a_load_row_q[1:0]][a_load_k_q[1:0]] <=
                loaded_a_value[15:0];
              if (a_load_k_q + 1 < valid_k_q) begin
                a_load_k_q <= a_load_k_q + 1'b1;
                state_q <= ST_A_REQ;
              end else if (a_load_row_q + 1 < valid_rows_q) begin
                a_load_row_q <= a_load_row_q + 1'b1;
                a_load_k_q <= 3'd0;
                state_q <= ST_A_REQ;
              end else begin
                b_load_k_q <= 3'd0;
                b_load_col_q <= 5'd0;
                state_q <= ST_B_REQ;
              end
            end
          end

        ST_B_REQ:
          if (b_beat_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, b_beat_addr[47:0]);
          else if (b_read_cache_hit) begin
            b_local_q[b_load_k_q[1:0]][b_load_col_q[3:0]] <=
              loaded_b_value[15:0];
            if (b_load_col_q + 1 < valid_cols_q) begin
              b_load_col_q <= b_load_col_q + 1'b1;
            end else if (b_load_k_q + 1 < valid_k_q) begin
              b_load_k_q <= b_load_k_q + 1'b1;
              b_load_col_q <= 5'd0;
            end else begin
              state_q <= ST_CORE_ISSUE;
            end
          end else if (l1_req_ready_i)
            state_q <= ST_B_RSP;

        ST_B_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                b_beat_addr[47:0]
              );
            else begin
              b_read_cache_valid_q <= 1'b1;
              b_read_cache_tag_q <= b_beat_addr[63:3];
              b_read_cache_data_q <= l1_rsp_rdata_i;
              b_local_q[b_load_k_q[1:0]][b_load_col_q[3:0]] <=
                loaded_b_value[15:0];
              if (b_load_col_q + 1 < valid_cols_q) begin
                b_load_col_q <= b_load_col_q + 1'b1;
                state_q <= ST_B_REQ;
              end else if (b_load_k_q + 1 < valid_k_q) begin
                b_load_k_q <= b_load_k_q + 1'b1;
                b_load_col_q <= 5'd0;
                state_q <= ST_B_REQ;
              end else begin
                state_q <= ST_CORE_ISSUE;
              end
            end
          end

        ST_CORE_ISSUE: begin
          if (pe_request_accept) begin
            compute_cycle_count <= compute_cycle_count + 1'b1;
            base_multiplier_slot_count <=
              base_multiplier_slot_count + 64'd64;
            useful_product_count <=
              useful_product_count +
              ({61'd0, valid_rows_q} *
               {59'd0, valid_cols_q} *
               {61'd0, valid_k_q});
            pe_request_sequence_q <=
              pe_request_sequence_q + 1'b1;
            if (last_k_step)
              state_q <= ST_CORE_DRAIN;
            else begin
              k_step_q <= k_step_q + {2'd0, u_q};
              state_q <= ST_START_K_STEP;
            end
          end
        end

        ST_CORE_DRAIN: begin
          if (psum_block_done) begin
            for (group = 0; group < 4; group++) begin
              for (lane = 0; lane < 4; lane++) begin
                if (
                  lane < u_q &&
                  group_row_index(
                    group, col_bundle_count_q
                  ) < valid_rows_q &&
                  (
                    group_col_base(
                      group, col_bundle_count_q, u_q
                    ) + lane
                  ) < valid_cols_q
                )
                  output_accum_q[
                    group_row_index(
                      group, col_bundle_count_q
                    )
                  ][
                    group_col_base(
                      group, col_bundle_count_q, u_q
                    ) + lane
                  ] <=
                    output_accum_q[
                      group_row_index(
                        group, col_bundle_count_q
                      )
                    ][
                      group_col_base(
                        group, col_bundle_count_q, u_q
                      ) + lane
                    ] +
                    full_segment(
                      dtype_q,
                      psum_block_sum[group * 64 +: 64],
                      lane
                    );
              end
            end
            if (!last_k_block) begin
              k_block_base_q <= k_block_base_q + 32'd16;
              state_q <= ST_START_K_BLOCK;
            end else begin
              output_row_q <= 3'd0;
              output_col_q <= 5'd0;
              if (opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD)
                state_q <= ST_PSUM_STORE;
              else if (bypass_active_q)
                state_q <= ST_C_PACK;
              else
                state_q <= ST_C_REQ;
            end
          end
        end

        ST_C_PACK: begin
          c_write_data_q <= 64'd0;
          if (c_element_addr[2]) begin
            c_write_data_q[63:32] <=
              add_int32_saturate(
                output_accum_q[
                  output_row_q[1:0]
                ][output_col_q[3:0]],
                32'd0
              );
            c_write_strobe_q <= 8'hf0;
          end else begin
            c_write_data_q[31:0] <=
              add_int32_saturate(
                output_accum_q[
                  output_row_q[1:0]
                ][output_col_q[3:0]],
                32'd0
              );
            c_write_strobe_q <= 8'h0f;
          end
          state_q <= ST_C_WRITE_REQ;
        end

        ST_C_REQ:
          if (c_beat_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, c_beat_addr[47:0]);
          else if (l1_req_ready_i)
            state_q <= ST_C_RSP;

        ST_C_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                c_beat_addr[47:0]
              );
            else begin
              if (
                opcode_q == NPU_MATRIX_GEMM_ACCUM ||
                c_dtype_q == NPU_DTYPE_INT32
              ) begin
                c_write_data_q <= l1_rsp_rdata_i;
                if (c_element_addr[2]) begin
                  c_write_data_q[63:32] <=
                    add_int32_saturate(
                      output_accum_q[
                        output_row_q[1:0]
                      ][output_col_q[3:0]],
                      opcode_q == NPU_MATRIX_GEMM_ACCUM
                        ? l1_rsp_rdata_i[63:32] : 32'd0
                    );
                  c_write_strobe_q <= 8'hf0;
                end else begin
                  c_write_data_q[31:0] <=
                    add_int32_saturate(
                      output_accum_q[
                        output_row_q[1:0]
                      ][output_col_q[3:0]],
                      opcode_q == NPU_MATRIX_GEMM_ACCUM
                        ? l1_rsp_rdata_i[31:0] : 32'd0
                    );
                  c_write_strobe_q <= 8'h0f;
                end
              end else begin
                c_write_data_q <=
                  store_element_data(
                    l1_rsp_rdata_i,
                    requant_output32(
                      output_accum_q[
                        output_row_q[1:0]
                      ][output_col_q[3:0]],
                      requant_shift_q,
                      c_dtype_q
                    ),
                    c_element_addr[2:0],
                    c_dtype_q == NPU_DTYPE_INT4 &&
                      global_c_col[0],
                    c_dtype_q
                  );
                c_write_strobe_q <=
                  store_element_strb(
                    c_element_addr[2:0], c_dtype_q
                  );
              end
              state_q <= ST_C_WRITE_REQ;
            end
          end

        ST_C_WRITE_REQ:
          if (c_beat_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, c_beat_addr[47:0]);
          else if (l1_req_ready_i)
            state_q <= ST_C_WRITE_RSP;

        ST_C_WRITE_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                c_beat_addr[47:0]
              );
            else begin
              progress_q <= progress_q + 1'b1;
              if (output_col_q + 1 < valid_cols_q) begin
                output_col_q <= output_col_q + 1'b1;
                if (bypass_active_q)
                  state_q <= ST_C_PACK;
                else
                  state_q <= ST_C_REQ;
              end else if (output_row_q + 1 < valid_rows_q) begin
                output_row_q <= output_row_q + 1'b1;
                output_col_q <= 5'd0;
                if (bypass_active_q)
                  state_q <= ST_C_PACK;
                else
                  state_q <= ST_C_REQ;
              end else begin
                state_q <= ST_NEXT_TILE;
              end
            end
          end

        ST_PSUM_STORE: begin
          progress_q <= progress_q + 1'b1;
          if (output_col_q + 1 < valid_cols_q) begin
            output_col_q <= output_col_q + 1'b1;
          end else if (output_row_q + 1 < valid_rows_q) begin
            output_row_q <= output_row_q + 1'b1;
            output_col_q <= 5'd0;
          end else begin
            output_row_q <= 3'd0;
            output_col_q <= 5'd0;
            state_q <= ST_NEXT_TILE;
          end
        end

        ST_NEXT_TILE:
          if (
            col_base_q + {27'd0, col_span_q} < matrix_n_q
          ) begin
            col_base_q <= col_base_q + {27'd0, col_span_q};
            state_q <= ST_START_TILE;
          end else if (
            row_base_q + {29'd0, row_parallel_q} < matrix_m_q
          ) begin
            row_base_q <=
              row_base_q + {29'd0, row_parallel_q};
            col_base_q <= 32'd0;
            state_q <= ST_START_TILE;
          end else begin
            status_q <= NPU_STATUS_SUCCESS;
            if (opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD)
              psum_has_data_q <= 1'b1;
            else if (
              opcode_q == NPU_MATRIX_GEMM_ACCUM &&
              bypass_active_q
            ) begin
              psum_valid_q <= 1'b0;
              psum_has_data_q <= 1'b0;
              bypass_active_q <= 1'b0;
            end
            state_q <= ST_DONE;
          end

        ST_DONE:
          if (done_ready_i)
            state_q <= ST_IDLE;

        default:
          state_q <= ST_IDLE;
      endcase
    end
  end

  wire unused_command_id = ^command_id_i;
  wire unused_address_bits = ^{
    c_element_addr[1:0],
    loaded_a_value[63:16],
    loaded_b_value[63:16]
  };
  wire unused_pe_rsp_payload = ^{
    pe_rsp_element_count_i,
    pe_rsp_elements_i
  };
  wire unused_statistics = ^{
    compute_cycle_count,
    base_multiplier_slot_count,
    useful_product_count,
    operand_load_cycle_count,
    l1_wait_cycle_count,
    local_buffer_wait_cycle_count,
    response_load_overlap_count_q,
    psum_request_outstanding
  };
  wire unused_desc_fields = ^{
    desc_i[2047:1424],
    desc_i[1415:864],
    desc_i[831:800],
    desc_i[767:608],
    desc_i[511:320],
    desc_i[255:192],
    desc_i[63:0],
    incoming_numeric[31:8]
  };

endmodule
