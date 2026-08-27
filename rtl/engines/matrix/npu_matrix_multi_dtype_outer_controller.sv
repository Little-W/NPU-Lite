module npu_matrix_multi_dtype_outer_controller #(
  parameter bit LOCAL_PSUM_ENABLE = 1'b1,
  /*
   * The Matrix top level sends this engine only complete GEMM tasks that
   * use the direct PE array.  Keeping the streamed partial-sum protocol as
   * an optional mode is useful to retain its dedicated unit tests, while the
   * production instance removes that unused control state and its storage
   * dependencies.
   */
  parameter bit DIRECT_ARRAY_ONLY = 1'b0,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_INDEX_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT),
  localparam int unsigned ROW_COUNT_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT + 1),
  localparam int unsigned COL_COUNT = GROUP_COUNT * 4,
  localparam int unsigned COL_INDEX_W =
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT),
  localparam int unsigned COL_COUNT_W =
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT + 1),
  localparam int unsigned OUTER_PE_COUNT =
    BASE_MUL_ROWS * BASE_MUL_COLS,
  localparam int unsigned OUTER_PE_COUNT_W =
    (OUTER_PE_COUNT <= 1) ? 1 : $clog2(OUTER_PE_COUNT + 1)
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          task_supported_o,
  output logic          direct_array_candidate_o,
  output logic          local_psum_valid_o,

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
  input  logic [2:0]    l1_rsp_status_i,

  output logic [4:0]    state_o,
  output logic [7:0]    dp_opcode_o,
  output logic [1:0]    dp_dtype_o,
  output logic [1:0]    dp_c_dtype_o,
  output logic [7:0]    dp_requant_shift_o,
  output logic [31:0]   dp_matrix_m_o,
  output logic [31:0]   dp_matrix_n_o,
  output logic [31:0]   dp_matrix_k_o,
  output logic [31:0]   dp_lda_bytes_o,
  output logic [31:0]   dp_ldc_bytes_o,
  output logic [31:0]   dp_b_n_tiles_o,
  output logic [63:0]   dp_a_base_o,
  output logic [63:0]   dp_b_base_o,
  output logic [63:0]   dp_c_base_o,
  output logic [31:0]   dp_row_base_o,
  output logic [31:0]   dp_col_base_o,
  output logic [31:0]   dp_k_block_base_o,
  output logic [4:0]    dp_k_step_o,
  output logic [2:0]    dp_lanes_per_group_o,
  output logic [ROW_COUNT_W-1:0] dp_row_parallel_o,
  output logic [ROW_COUNT_W-1:0] dp_col_bundle_count_o,
  output logic [COL_COUNT_W-1:0] dp_col_span_o,
  output logic [ROW_COUNT_W-1:0] dp_valid_rows_o,
  output logic [COL_COUNT_W-1:0] dp_valid_cols_o,
  output logic [2:0]    dp_valid_k_o,
  output logic [GROUP_INDEX_W-1:0] dp_a_load_row_o,
  output logic [2:0]    dp_a_load_k_o,
  output logic [2:0]    dp_b_load_k_o,
  output logic [COL_INDEX_W-1:0] dp_b_load_col_o,
  output logic [GROUP_INDEX_W-1:0] dp_output_row_o,
  output logic [COL_INDEX_W-1:0] dp_output_col_o,
  output logic [GROUP_INDEX_W-1:0] dp_output_issue_row_o,
  output logic [COL_INDEX_W-1:0] dp_output_issue_col_o,
  output logic          dp_output_issue_active_o,
  output logic [7:0]    dp_pe_request_sequence_o,
  output logic          dp_array_outer_active_o,

  input  logic [63:0]   dp_a_beat_addr_i,
  input  logic [63:0]   dp_b_beat_addr_i,
  input  logic [63:0]   dp_c_beat_addr_i,
  input  logic          dp_a_cache_hit_i,
  input  logic          dp_b_cache_hit_i,
  input  logic          dp_pe_request_accept_i,
  input  logic          dp_psum_request_slot_ready_i,
  input  logic          dp_psum_response_update_i,
  input  logic          dp_psum_response_error_i,
  input  logic          dp_psum_block_done_i,
  input  logic          dp_psum_request_outstanding_i,
  input  logic          dp_output_accum_add_ready_i,
  input  logic          dp_output_accum_add_busy_i,
  input  logic          dp_output_accum_add_last_cycle_i,
  input  logic          dp_output_pipe_input_accept_i,
  input  logic          dp_output_pipe_output_valid_i,
  input  logic          dp_output_pipe_local_accept_i,
  input  logic [12:0]   dp_output_pipe_tag_i,
  input  logic [63:0]   dp_c_write_data_i,
  input  logic [7:0]    dp_c_write_strobe_i,
  input  logic [OUTER_PE_COUNT_W-1:0] dp_array_active_pe_count_i,
  input  logic [63:0]   dp_array_compute_window_cycles_i,
  input  logic [63:0]   dp_array_active_step_cycles_i,
  input  logic [63:0]   dp_array_active_pe_slots_i,
  input  logic [63:0]   dp_array_available_pe_slots_i
);

  import npu_engine_pkg::*;

  localparam int unsigned BASE_MULTIPLIER_COUNT = GROUP_COUNT * 4;

  initial begin : check_outer_engine_parameters
    if (BASE_MUL_ROWS == 0 || BASE_MUL_COLS == 0)
      $fatal(1, "Base multiplier dimensions must be positive");
    if ((BASE_MUL_ROWS % 4) != 0 ||
        (BASE_MUL_COLS % 4) != 0)
      $fatal(1, "Base multiplier dimensions must be multiples of 4");
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Outer engine supports 4 to 16 groups");
    if ((GROUP_COUNT & (GROUP_COUNT - 1)) != 0)
      $fatal(1, "Outer engine group count must be a power of 2");
  end

  /*
   * Each arithmetic group contains four direct INT8 multipliers. Let u be 1
   * or 2 for INT16 or INT8. A group computes u output columns and u
   * K terms for every column.  The configured groups are divided between
   * rows and column bundles.  The selected row count and bundle count are
   * powers of two whose product equals GROUP_COUNT.
   *
   * The segmented contribution remains at 1x64 or 2x32 precision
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
    ST_ACCUM_SUBMIT,
    ST_ACCUM_DRAIN,
    ST_C_REQ,
    ST_C_RSP,
    ST_C_FORMAT_WAIT,
    ST_C_WRITE_REQ,
    ST_C_WRITE_RSP,
    ST_PSUM_LOAD_REQ,
    ST_PSUM_LOAD_CAPTURE,
    ST_PSUM_STORE,
    ST_NEXT_TILE,
    ST_DONE
  } state_t;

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
  logic [ROW_COUNT_W-1:0] row_parallel_q;
  logic [ROW_COUNT_W-1:0] col_bundle_count_q;
  logic [COL_COUNT_W-1:0] col_span_q;
  logic [ROW_COUNT_W-1:0] valid_rows_q;
  logic [COL_COUNT_W-1:0] valid_cols_q;
  logic [2:0] valid_k_q;

  logic [GROUP_INDEX_W-1:0] a_load_row_q;
  logic [2:0] a_load_k_q;
  logic [2:0] b_load_k_q;
  logic [COL_INDEX_W-1:0] b_load_col_q;
  logic [GROUP_INDEX_W-1:0] output_row_q;
  logic [COL_INDEX_W-1:0] output_col_q;
  logic [GROUP_INDEX_W-1:0] output_issue_row_q;
  logic [COL_INDEX_W-1:0] output_issue_col_q;
  logic output_issue_active_q;

  logic array_outer_active_q;
  wire [63:0] array_compute_window_cycles =
    dp_array_compute_window_cycles_i;
  wire [63:0] array_active_step_cycles =
    dp_array_active_step_cycles_i;
  wire [63:0] array_active_pe_slots = dp_array_active_pe_slots_i;
  wire [63:0] array_available_pe_slots =
    dp_array_available_pe_slots_i;
  wire [OUTER_PE_COUNT_W-1:0] array_active_pe_count =
    dp_array_active_pe_count_i;

  logic [7:0] pe_request_sequence_q;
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
    (incoming_a_dtype == NPU_DTYPE_INT8 &&
     incoming_a_pack == 8'd0 && incoming_b_pack == 8'd2) ||
    (incoming_a_dtype == NPU_DTYPE_INT16 &&
     incoming_a_pack == 8'd5 && incoming_b_pack == 8'd6);

  wire [31:0] incoming_a_row_bytes =
    incoming_a_dtype == NPU_DTYPE_INT8
      ? incoming_k :
    incoming_a_dtype == NPU_DTYPE_INT16
      ? incoming_k << 1 : 32'd0;
  wire [31:0] incoming_b_row_bytes =
    incoming_a_dtype == NPU_DTYPE_INT8
      ? incoming_n :
    incoming_a_dtype == NPU_DTYPE_INT16
      ? incoming_n << 1 : 32'd0;
  wire [31:0] incoming_c_row_bytes =
    incoming_c_dtype == NPU_DTYPE_INT8
      ? incoming_n :
    incoming_c_dtype == NPU_DTYPE_INT16
      ? incoming_n << 1 :
    incoming_c_dtype == NPU_DTYPE_INT32
      ? incoming_n << 2 : 32'd0;
  wire incoming_c_pack_valid =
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
    incoming_c_dtype == NPU_DTYPE_INT8 ||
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

  /*
   * Descriptor validation limits M and N to 64.  Keep the progress-counter
   * arithmetic at the actual operand width: the result is at most 4096.
   * Widening both operands to 64 bits here would infer a large multiplier
   * that has no effect on the architectural result.
   */
  wire [12:0] incoming_element_count =
    incoming_m[6:0] * incoming_n[6:0];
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
    dtype_valid(incoming_a_dtype) &&
    dtype_valid(incoming_b_dtype) &&
    dtype_valid(incoming_c_dtype) &&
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
  /*
   * This is the descriptor subset consumed by the direct 16x16 array.  It
   * deliberately keeps the public GEMM layout checks, while leaving fields
   * used only by the streamed partial-sum implementation outside this path.
   */
  /*
   * The direct outer-product array currently consumes one ordinary GEMM
   * descriptor at a time.  K-tiled sequences use local partial-sum RAM;
   * its elementwise restore path has a different storage format and stays
   * on the streamed datapath.
   */
  wire incoming_array_outer_compute_valid =
    opcode_i == NPU_MATRIX_GEMM && incoming_gemm_int32_valid;
  wire incoming_array_outer_desc_valid =
    incoming_compute_desc_valid &&
    incoming_array_outer_compute_valid;
  /*
   * The direct outer-product array is used for a complete GEMM descriptor.
   * The local partial-sum RAM continues to define the lifetime between
   * separate K-tiled instructions.
   */
  wire incoming_array_outer_candidate =
    BASE_MUL_ROWS == 16 &&
    BASE_MUL_COLS == 16 &&
    /*
     * An INT8 array accumulator is 24 bits.  A signed INT8 dot product of
     * 511 terms is within that range.  The full signed INT8 input range has
     * (-128) * (-128) = 16384, so 512 terms produce 8388608, one larger
     * than the largest signed INT24 value.  The direct path does not yet
     * perform periodic INT32 partial-sum merging, so longer K dimensions use
     * the exact streamed path.
     */
    incoming_k <= 32'd511 &&
    incoming_array_outer_desc_valid;
  wire incoming_desc_valid = DIRECT_ARRAY_ONLY
    ? incoming_array_outer_candidate
    : (
      (LOCAL_PSUM_ENABLE && incoming_zero_local_valid) ||
      (
        (incoming_compute_desc_valid || incoming_array_outer_desc_valid) &&
        (
          LOCAL_PSUM_ENABLE ||
          (
            opcode_i != NPU_MATRIX_GEMM_ACCUM_HOLD &&
            opcode_i != NPU_MATRIX_GEMM_ACCUM
          )
        )
      )
    );
  assign task_supported_o = incoming_desc_valid;
  assign direct_array_candidate_o = incoming_array_outer_candidate;
  assign local_psum_valid_o =
    LOCAL_PSUM_ENABLE && psum_valid_q;
  wire incoming_psum_match =
    psum_valid_q &&
    psum_m_q == incoming_m &&
    psum_n_q == incoming_n &&
    psum_ldc_q == incoming_ldc &&
    psum_c_base_q == desc_i[256 +: 64];

  /*
   * Matrix dimensions are limited to 64 by descriptor validation.  Keeping
   * the tile-choice arithmetic at seven bits avoids carrying the 32-bit
   * descriptor width through the shape scorer.
   */
  wire [6:0] m_remaining =
    matrix_m_q[6:0] - row_base_q[6:0];
  wire [6:0] n_remaining =
    matrix_n_q[6:0] - col_base_q[6:0];
  logic [6:0] shape_m_remaining;
  logic [6:0] shape_matrix_n;
  logic [1:0] shape_dtype;
  logic [6:0] shape_col_bundle_need;
  logic [2:0] selected_u;
  logic [ROW_COUNT_W-1:0] shape_floor_rows;
  logic [ROW_COUNT_W-1:0] shape_floor_bundles;
  logic [ROW_COUNT_W-1:0] shape_next_rows;
  logic [ROW_COUNT_W-1:0] shape_next_bundles;
  logic [ROW_COUNT_W-1:0] shape_plateau_rows;
  logic [ROW_COUNT_W-1:0] shape_plateau_bundles;
  logic [ROW_COUNT_W-1:0] shape_floor_score;
  logic [ROW_COUNT_W-1:0] shape_next_score;
  logic [ROW_COUNT_W-1:0] selected_row_parallel;
  logic [ROW_COUNT_W-1:0] selected_col_bundle_count;

  /*
   * For candidate row counts r=1,2,4,...,GROUP_COUNT, the score
   *
   *   min(M, r) * min(N_bundles, GROUP_COUNT/r)
   *
   * rises, may remain equal for several candidates, then falls.  The best
   * candidate is therefore found from the power-of-two limits of M and N.
   * Only the one possible transition between adjacent candidates needs a
   * score comparison.  Both products in that comparison have a constant
   * power-of-two operand and are written as fixed shifts below.
   */
  always_comb begin : select_tile_shape
    shape_m_remaining = m_remaining;
    shape_matrix_n = matrix_n_q[6:0];
    shape_dtype = dtype_q;

    if (state_q == ST_IDLE) begin
      shape_m_remaining = incoming_m[6:0];
      shape_matrix_n = incoming_n[6:0];
      shape_dtype = incoming_a_dtype;
    end else if (
      state_q == ST_NEXT_TILE &&
      !(
        col_base_q +
          {{(32-COL_COUNT_W){1'b0}}, col_span_q} <
          matrix_n_q
      ) &&
      row_base_q +
        {{(32-ROW_COUNT_W){1'b0}}, row_parallel_q} <
        matrix_m_q
    ) begin
      shape_m_remaining =
        matrix_m_q[6:0] -
        (
          row_base_q[6:0] +
          7'(row_parallel_q)
        );
    end

    case (shape_dtype)
      NPU_DTYPE_INT16: begin
        selected_u = 3'd1;
        shape_col_bundle_need = shape_matrix_n;
      end
      NPU_DTYPE_INT8: begin
        selected_u = 3'd2;
        shape_col_bundle_need =
          (shape_matrix_n + 7'd1) >> 1;
      end
      default: begin
        selected_u = 3'd0;
        shape_col_bundle_need = 7'd0;
      end
    endcase

    shape_floor_rows = ROW_COUNT_W'(1);
    shape_floor_bundles = ROW_COUNT_W'(GROUP_COUNT);
    shape_next_rows = ROW_COUNT_W'(2);
    shape_next_bundles = ROW_COUNT_W'(GROUP_COUNT / 2);
    shape_plateau_rows = '0;
    shape_plateau_bundles = ROW_COUNT_W'(GROUP_COUNT);
    shape_floor_score = ROW_COUNT_W'(shape_col_bundle_need);
    shape_next_score = ROW_COUNT_W'(shape_m_remaining);

    case (GROUP_COUNT)
      4: begin
        if (shape_m_remaining >= 7'd4) begin
          shape_floor_rows = ROW_COUNT_W'(4);
          shape_floor_bundles = ROW_COUNT_W'(1);
          shape_next_rows = ROW_COUNT_W'(4);
          shape_next_bundles = ROW_COUNT_W'(1);
          shape_floor_score = ROW_COUNT_W'(4);
          shape_next_score = ROW_COUNT_W'(4);
        end else if (shape_m_remaining >= 7'd2) begin
          shape_floor_rows = ROW_COUNT_W'(2);
          shape_floor_bundles = ROW_COUNT_W'(2);
          shape_next_rows = ROW_COUNT_W'(4);
          shape_next_bundles = ROW_COUNT_W'(1);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need) << 1;
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining);
        end else begin
          shape_floor_rows = ROW_COUNT_W'(1);
          shape_floor_bundles = ROW_COUNT_W'(4);
          shape_next_rows = ROW_COUNT_W'(2);
          shape_next_bundles = ROW_COUNT_W'(2);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need);
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining) << 1;
        end

        if (shape_col_bundle_need <= 7'd1) begin
          shape_plateau_rows = ROW_COUNT_W'(4);
          shape_plateau_bundles = ROW_COUNT_W'(1);
        end else if (shape_col_bundle_need <= 7'd2) begin
          shape_plateau_rows = ROW_COUNT_W'(2);
          shape_plateau_bundles = ROW_COUNT_W'(2);
        end else if (shape_col_bundle_need <= 7'd4) begin
          shape_plateau_rows = ROW_COUNT_W'(1);
          shape_plateau_bundles = ROW_COUNT_W'(4);
        end
      end

      8: begin
        if (shape_m_remaining >= 7'd8) begin
          shape_floor_rows = ROW_COUNT_W'(8);
          shape_floor_bundles = ROW_COUNT_W'(1);
          shape_next_rows = ROW_COUNT_W'(8);
          shape_next_bundles = ROW_COUNT_W'(1);
          shape_floor_score = ROW_COUNT_W'(8);
          shape_next_score = ROW_COUNT_W'(8);
        end else if (shape_m_remaining >= 7'd4) begin
          shape_floor_rows = ROW_COUNT_W'(4);
          shape_floor_bundles = ROW_COUNT_W'(2);
          shape_next_rows = ROW_COUNT_W'(8);
          shape_next_bundles = ROW_COUNT_W'(1);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need) << 2;
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining);
        end else if (shape_m_remaining >= 7'd2) begin
          shape_floor_rows = ROW_COUNT_W'(2);
          shape_floor_bundles = ROW_COUNT_W'(4);
          shape_next_rows = ROW_COUNT_W'(4);
          shape_next_bundles = ROW_COUNT_W'(2);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need) << 1;
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining) << 1;
        end else begin
          shape_floor_rows = ROW_COUNT_W'(1);
          shape_floor_bundles = ROW_COUNT_W'(8);
          shape_next_rows = ROW_COUNT_W'(2);
          shape_next_bundles = ROW_COUNT_W'(4);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need);
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining) << 2;
        end

        if (shape_col_bundle_need <= 7'd1) begin
          shape_plateau_rows = ROW_COUNT_W'(8);
          shape_plateau_bundles = ROW_COUNT_W'(1);
        end else if (shape_col_bundle_need <= 7'd2) begin
          shape_plateau_rows = ROW_COUNT_W'(4);
          shape_plateau_bundles = ROW_COUNT_W'(2);
        end else if (shape_col_bundle_need <= 7'd4) begin
          shape_plateau_rows = ROW_COUNT_W'(2);
          shape_plateau_bundles = ROW_COUNT_W'(4);
        end else if (shape_col_bundle_need <= 7'd8) begin
          shape_plateau_rows = ROW_COUNT_W'(1);
          shape_plateau_bundles = ROW_COUNT_W'(8);
        end
      end

      default: begin
        if (shape_m_remaining >= 7'd16) begin
          shape_floor_rows = ROW_COUNT_W'(16);
          shape_floor_bundles = ROW_COUNT_W'(1);
          shape_next_rows = ROW_COUNT_W'(16);
          shape_next_bundles = ROW_COUNT_W'(1);
          shape_floor_score = ROW_COUNT_W'(16);
          shape_next_score = ROW_COUNT_W'(16);
        end else if (shape_m_remaining >= 7'd8) begin
          shape_floor_rows = ROW_COUNT_W'(8);
          shape_floor_bundles = ROW_COUNT_W'(2);
          shape_next_rows = ROW_COUNT_W'(16);
          shape_next_bundles = ROW_COUNT_W'(1);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need) << 3;
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining);
        end else if (shape_m_remaining >= 7'd4) begin
          shape_floor_rows = ROW_COUNT_W'(4);
          shape_floor_bundles = ROW_COUNT_W'(4);
          shape_next_rows = ROW_COUNT_W'(8);
          shape_next_bundles = ROW_COUNT_W'(2);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need) << 2;
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining) << 1;
        end else if (shape_m_remaining >= 7'd2) begin
          shape_floor_rows = ROW_COUNT_W'(2);
          shape_floor_bundles = ROW_COUNT_W'(8);
          shape_next_rows = ROW_COUNT_W'(4);
          shape_next_bundles = ROW_COUNT_W'(4);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need) << 1;
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining) << 2;
        end else begin
          shape_floor_rows = ROW_COUNT_W'(1);
          shape_floor_bundles = ROW_COUNT_W'(16);
          shape_next_rows = ROW_COUNT_W'(2);
          shape_next_bundles = ROW_COUNT_W'(8);
          shape_floor_score =
            ROW_COUNT_W'(shape_col_bundle_need);
          shape_next_score =
            ROW_COUNT_W'(shape_m_remaining) << 3;
        end

        if (shape_col_bundle_need <= 7'd1) begin
          shape_plateau_rows = ROW_COUNT_W'(16);
          shape_plateau_bundles = ROW_COUNT_W'(1);
        end else if (shape_col_bundle_need <= 7'd2) begin
          shape_plateau_rows = ROW_COUNT_W'(8);
          shape_plateau_bundles = ROW_COUNT_W'(2);
        end else if (shape_col_bundle_need <= 7'd4) begin
          shape_plateau_rows = ROW_COUNT_W'(4);
          shape_plateau_bundles = ROW_COUNT_W'(4);
        end else if (shape_col_bundle_need <= 7'd8) begin
          shape_plateau_rows = ROW_COUNT_W'(2);
          shape_plateau_bundles = ROW_COUNT_W'(8);
        end else if (shape_col_bundle_need <= 7'd16) begin
          shape_plateau_rows = ROW_COUNT_W'(1);
          shape_plateau_bundles = ROW_COUNT_W'(16);
        end
      end
    endcase

    selected_row_parallel = shape_floor_rows;
    selected_col_bundle_count = shape_floor_bundles;
    if (
      7'(shape_floor_bundles) >
      shape_col_bundle_need
    ) begin
      if (shape_plateau_rows > shape_floor_rows) begin
        selected_row_parallel = shape_plateau_rows;
        selected_col_bundle_count = shape_plateau_bundles;
      end else if (shape_next_score >= shape_floor_score) begin
        selected_row_parallel = shape_next_rows;
        selected_col_bundle_count = shape_next_bundles;
      end
    end

    if (
      BASE_MUL_ROWS == 16 &&
      BASE_MUL_COLS == 16 &&
      (
        (state_q == ST_IDLE &&
         incoming_array_outer_desc_valid) ||
        array_outer_active_q
      )
    ) begin
      selected_row_parallel = ROW_COUNT_W'(16);
      if (shape_dtype == NPU_DTYPE_INT8) begin
        selected_u = 3'd4;
        selected_col_bundle_count = ROW_COUNT_W'(4);
      end else begin
        selected_u = 3'd1;
        selected_col_bundle_count = ROW_COUNT_W'(16);
      end
    end
  end

  /*
   * Tile shape selection and tile-limit calculation are separated by
   * row_parallel_q/col_bundle_count_q.  The descriptor dimensions therefore
   * no longer cross the complete score loop before reaching valid_cols_q.
   */
  logic [COL_COUNT_W-1:0] tile_col_span;
  logic [ROW_COUNT_W-1:0] tile_valid_rows;
  logic [COL_COUNT_W-1:0] tile_valid_cols;

  always_comb begin
    case (u_q)
      3'd1:
        tile_col_span = COL_COUNT_W'(col_bundle_count_q);
      3'd2:
        tile_col_span =
          COL_COUNT_W'(col_bundle_count_q) << 1;
      default:
        tile_col_span =
          COL_COUNT_W'(col_bundle_count_q) << 2;
    endcase

    if (
      m_remaining <
      7'(row_parallel_q)
    )
      tile_valid_rows = ROW_COUNT_W'(m_remaining);
    else
      tile_valid_rows = row_parallel_q;
    if (
      n_remaining <
      7'(tile_col_span)
    )
      tile_valid_cols = COL_COUNT_W'(n_remaining);
    else
      tile_valid_cols = tile_col_span;
  end

  /*
   * The controller observes only data-path progress and addresses.  Operand
   * contents, PE payloads, partial sums, and output formatting remain inside
   * npu_matrix_multi_dtype_outer_datapath.
   */
  wire [63:0] a_beat_addr = dp_a_beat_addr_i;
  wire [63:0] b_beat_addr = dp_b_beat_addr_i;
  wire [63:0] c_beat_addr = dp_c_beat_addr_i;
  wire a_read_cache_hit = dp_a_cache_hit_i;
  wire b_read_cache_hit = dp_b_cache_hit_i;
  wire pe_request_accept = dp_pe_request_accept_i;
  wire psum_request_slot_ready = dp_psum_request_slot_ready_i;
  wire psum_response_update = dp_psum_response_update_i;
  wire psum_response_error = dp_psum_response_error_i;
  wire psum_block_done = dp_psum_block_done_i;
  wire psum_request_outstanding = dp_psum_request_outstanding_i;
  wire output_accum_add_ready = dp_output_accum_add_ready_i;
  wire output_accum_add_busy = dp_output_accum_add_busy_i;
  wire output_accum_add_last_cycle = dp_output_accum_add_last_cycle_i;
  wire output_pipe_input_accept = dp_output_pipe_input_accept_i;
  wire output_pipe_output_valid = dp_output_pipe_output_valid_i;
  wire output_pipe_local_accept = dp_output_pipe_local_accept_i;
  wire output_pipe_last = dp_output_pipe_tag_i[12];

  wire [31:0] k_block_remaining =
    matrix_k_q - k_block_base_q;
  wire [4:0] k_block_length =
    k_block_remaining >= 32'd16 ? 5'd16 : k_block_remaining[4:0];
  wire [5:0] k_step_remaining =
    {1'b0, k_block_length} - {1'b0, k_step_q};
  wire [2:0] selected_valid_k =
    k_step_remaining >= {3'd0, u_q} ? u_q : k_step_remaining[2:0];
  wire last_k_step =
    {1'b0, k_step_q} + {3'd0, u_q} >=
    {1'b0, k_block_length};
  wire last_k_block =
    k_block_base_q + 32'd16 >= matrix_k_q;

  /*
   * A single issue contains at most 64x64x4 products in the streamed path
   * and 16x16x4 products in the direct array.  The performance counter only
   * needs fifteen result bits before accumulation into its 64-bit register.
   */
  wire [14:0] issue_useful_product_count =
    tile_valid_rows * tile_valid_cols * selected_valid_k;
  wire next_step_load_active =
    state_q == ST_START_K_STEP ||
    state_q == ST_A_REQ ||
    state_q == ST_A_RSP ||
    state_q == ST_B_REQ ||
    state_q == ST_B_RSP ||
    state_q == ST_CORE_ISSUE;

  wire output_issue_last =
    output_issue_col_q + 1 >= valid_cols_q &&
    output_issue_row_q + 1 >= valid_rows_q;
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
      output_issue_active_q <= 1'b0;
      state_q <= ST_DONE;
    end
  endtask

  task automatic begin_output_phase;
    begin
      output_row_q <= '0;
      output_col_q <= '0;
      output_issue_row_q <= '0;
      output_issue_col_q <= '0;
      output_issue_active_q <= 1'b1;
      if (opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD)
        state_q <= ST_PSUM_STORE;
      else if (bypass_active_q)
        state_q <= ST_C_FORMAT_WAIT;
      else
        state_q <= ST_C_REQ;
    end
  endtask

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  assign state_o = state_q;
  assign dp_opcode_o = opcode_q;
  assign dp_dtype_o = dtype_q;
  assign dp_c_dtype_o = c_dtype_q;
  assign dp_requant_shift_o = requant_shift_q;
  assign dp_matrix_m_o = matrix_m_q;
  assign dp_matrix_n_o = matrix_n_q;
  assign dp_matrix_k_o = matrix_k_q;
  assign dp_lda_bytes_o = lda_bytes_q;
  assign dp_ldc_bytes_o = ldc_bytes_q;
  assign dp_b_n_tiles_o = b_n_tiles_q;
  assign dp_a_base_o = a_base_q;
  assign dp_b_base_o = b_base_q;
  assign dp_c_base_o = c_base_q;
  assign dp_row_base_o = row_base_q;
  assign dp_col_base_o = col_base_q;
  assign dp_k_block_base_o = k_block_base_q;
  assign dp_k_step_o = k_step_q;
  assign dp_lanes_per_group_o = u_q;
  assign dp_row_parallel_o = row_parallel_q;
  assign dp_col_bundle_count_o = col_bundle_count_q;
  assign dp_col_span_o = col_span_q;
  assign dp_valid_rows_o = valid_rows_q;
  assign dp_valid_cols_o = valid_cols_q;
  assign dp_valid_k_o = valid_k_q;
  assign dp_a_load_row_o = a_load_row_q;
  assign dp_a_load_k_o = a_load_k_q;
  assign dp_b_load_k_o = b_load_k_q;
  assign dp_b_load_col_o = b_load_col_q;
  assign dp_output_row_o = output_row_q;
  assign dp_output_col_o = output_col_q;
  assign dp_output_issue_row_o = output_issue_row_q;
  assign dp_output_issue_col_o = output_issue_col_q;
  assign dp_output_issue_active_o = output_issue_active_q;
  assign dp_pe_request_sequence_o = pe_request_sequence_q;
  assign dp_array_outer_active_o = array_outer_active_q;

  always_comb begin
    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;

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
        l1_rsp_ready_o = output_pipe_output_valid;
      ST_C_WRITE_REQ: begin
        l1_req_valid_o = c_beat_addr[63:20] == 0;
        l1_req_write_o = 1'b1;
        l1_req_addr_o = c_beat_addr[19:0];
        l1_req_wdata_o = dp_c_write_data_i;
        l1_req_wstrb_o = dp_c_write_strobe_i;
      end
      ST_C_WRITE_RSP:
        l1_rsp_ready_o = 1'b1;
      default: begin end
    endcase
  end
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
      row_parallel_q <= ROW_COUNT_W'(1);
      col_bundle_count_q <= ROW_COUNT_W'(GROUP_COUNT);
      col_span_q <= COL_COUNT_W'(GROUP_COUNT);
      valid_rows_q <= ROW_COUNT_W'(1);
      valid_cols_q <= '0;
      valid_k_q <= 3'd0;
      a_load_row_q <= '0;
      a_load_k_q <= 3'd0;
      b_load_k_q <= 3'd0;
      b_load_col_q <= '0;
      output_row_q <= '0;
      output_col_q <= '0;
      output_issue_row_q <= '0;
      output_issue_col_q <= '0;
      output_issue_active_q <= 1'b0;
      pe_request_sequence_q <= 8'd0;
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
      array_outer_active_q <= 1'b0;
    end else begin
      if (output_pipe_input_accept) begin
        if (output_issue_last) begin
          output_issue_row_q <= '0;
          output_issue_col_q <= '0;
          output_issue_active_q <= 1'b0;
        end else if (
          output_issue_col_q + 1 < valid_cols_q
        ) begin
          output_issue_col_q <= output_issue_col_q + 1'b1;
        end else begin
          output_issue_row_q <= output_issue_row_q + 1'b1;
          output_issue_col_q <= '0;
        end
      end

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
        (!psum_request_slot_ready ||
         (!array_outer_active_q && !pe_request_accept))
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
          output_issue_active_q <= 1'b0;
          if (task_valid_i) begin
            compute_cycle_count <= 64'd0;
            base_multiplier_slot_count <= 64'd0;
            useful_product_count <= 64'd0;
            operand_load_cycle_count <= 64'd0;
            l1_wait_cycle_count <= 64'd0;
            local_buffer_wait_cycle_count <= 64'd0;
            response_load_overlap_count_q <= 64'd0;
            pe_request_sequence_q <= 8'd0;
            array_outer_active_q <= 1'b0;
            if (!incoming_desc_valid) begin
              status_q <= NPU_STATUS_BAD_DESC;
              state_q <= ST_DONE;
            end else if (!DIRECT_ARRAY_ONLY && incoming_zero_local_valid) begin
              psum_valid_q <= 1'b1;
              psum_has_data_q <= 1'b0;
              psum_m_q <= incoming_m;
              psum_n_q <= incoming_n;
              psum_ldc_q <= incoming_ldc;
              psum_c_base_q <= desc_i[256 +: 64];
              bypass_active_q <= 1'b0;
              progress_q <= {51'd0, incoming_element_count};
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
              u_q <= selected_u;
              row_parallel_q <= selected_row_parallel;
              col_bundle_count_q <=
                selected_col_bundle_count;
              bypass_active_q <= !DIRECT_ARRAY_ONLY &&
                (
                  opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD ||
                  (
                    opcode_i == NPU_MATRIX_GEMM_ACCUM &&
                    psum_valid_q
                  )
                );
              array_outer_active_q <= DIRECT_ARRAY_ONLY
                ? 1'b1 : incoming_array_outer_candidate;
              if (
                DIRECT_ARRAY_ONLY ||
                (
                  opcode_i != NPU_MATRIX_GEMM_ACCUM_HOLD &&
                  opcode_i != NPU_MATRIX_GEMM_ACCUM
                )
              ) begin
                psum_valid_q <= 1'b0;
                psum_has_data_q <= 1'b0;
              end
              state_q <= ST_START_TILE;
            end
          end
        end

        ST_START_TILE: begin
          col_span_q <= tile_col_span;
          valid_rows_q <= tile_valid_rows;
          valid_cols_q <= tile_valid_cols;
          k_block_base_q <= 32'd0;
          output_row_q <= '0;
          output_col_q <= '0;
          if (bypass_active_q && psum_has_data_q)
            state_q <= ST_PSUM_LOAD_REQ;
          else
            state_q <= ST_START_K_BLOCK;
        end

        ST_PSUM_LOAD_REQ:
          state_q <= ST_PSUM_LOAD_CAPTURE;

        ST_PSUM_LOAD_CAPTURE: begin
          if (output_col_q + 1 < valid_cols_q) begin
            output_col_q <= output_col_q + 1'b1;
            state_q <= ST_PSUM_LOAD_REQ;
          end else if (output_row_q + 1 < valid_rows_q) begin
            output_row_q <= output_row_q + 1'b1;
            output_col_q <= '0;
            state_q <= ST_PSUM_LOAD_REQ;
          end else begin
            output_row_q <= '0;
            output_col_q <= '0;
            state_q <= ST_START_K_BLOCK;
          end
        end

        ST_START_K_BLOCK: begin
          k_step_q <= 5'd0;
          state_q <= ST_START_K_STEP;
        end

        ST_START_K_STEP: begin
          valid_k_q <= selected_valid_k;
          a_load_row_q <= '0;
          a_load_k_q <= 3'd0;
          state_q <= ST_A_REQ;
        end

        ST_A_REQ:
          if (a_beat_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, a_beat_addr[47:0]);
          else if (a_read_cache_hit) begin
            if (a_load_k_q + 1 < valid_k_q) begin
              a_load_k_q <= a_load_k_q + 1'b1;
            end else if (a_load_row_q + 1 < valid_rows_q) begin
              a_load_row_q <= a_load_row_q + 1'b1;
              a_load_k_q <= 3'd0;
            end else begin
              b_load_k_q <= 3'd0;
              b_load_col_q <= '0;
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
              if (a_load_k_q + 1 < valid_k_q) begin
                a_load_k_q <= a_load_k_q + 1'b1;
                state_q <= ST_A_REQ;
              end else if (a_load_row_q + 1 < valid_rows_q) begin
                a_load_row_q <= a_load_row_q + 1'b1;
                a_load_k_q <= 3'd0;
                state_q <= ST_A_REQ;
              end else begin
                b_load_k_q <= 3'd0;
                b_load_col_q <= '0;
                state_q <= ST_B_REQ;
              end
            end
          end

        ST_B_REQ:
          if (b_beat_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, b_beat_addr[47:0]);
          else if (b_read_cache_hit) begin
            if (b_load_col_q + 1 < valid_cols_q) begin
              b_load_col_q <= b_load_col_q + 1'b1;
            end else if (b_load_k_q + 1 < valid_k_q) begin
              b_load_k_q <= b_load_k_q + 1'b1;
              b_load_col_q <= '0;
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
              if (b_load_col_q + 1 < valid_cols_q) begin
                b_load_col_q <= b_load_col_q + 1'b1;
                state_q <= ST_B_REQ;
              end else if (b_load_k_q + 1 < valid_k_q) begin
                b_load_k_q <= b_load_k_q + 1'b1;
                b_load_col_q <= '0;
                state_q <= ST_B_REQ;
              end else begin
                state_q <= ST_CORE_ISSUE;
              end
            end
          end

        ST_CORE_ISSUE: begin
          if (array_outer_active_q) begin
            compute_cycle_count <= compute_cycle_count + 1'b1;
            base_multiplier_slot_count <=
              base_multiplier_slot_count +
              64'(OUTER_PE_COUNT * 4);
            useful_product_count <=
              useful_product_count +
              {49'd0, issue_useful_product_count};
            if (last_k_step && last_k_block)
              begin_output_phase();
            else if (last_k_step) begin
              k_block_base_q <= k_block_base_q + 32'd16;
              state_q <= ST_START_K_BLOCK;
            end else begin
              k_step_q <= k_step_q + {2'd0, u_q};
              state_q <= ST_START_K_STEP;
            end
          end else if (pe_request_accept) begin
            compute_cycle_count <= compute_cycle_count + 1'b1;
            base_multiplier_slot_count <=
              base_multiplier_slot_count +
              64'(BASE_MULTIPLIER_COUNT);
            useful_product_count <=
              useful_product_count +
              {49'd0, issue_useful_product_count};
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
            if (
              !output_accum_add_ready ||
              output_accum_add_busy
            )
              state_q <= ST_ACCUM_SUBMIT;
            else if (!last_k_block) begin
              k_block_base_q <= k_block_base_q + 32'd16;
              state_q <= ST_START_K_BLOCK;
            end else if (output_accum_add_last_cycle)
              begin_output_phase();
            else
              state_q <= ST_ACCUM_DRAIN;
          end
        end

        ST_ACCUM_SUBMIT: begin
          if (
            output_accum_add_ready &&
            !output_accum_add_busy
          ) begin
            if (!last_k_block) begin
              k_block_base_q <= k_block_base_q + 32'd16;
              state_q <= ST_START_K_BLOCK;
            end else if (output_accum_add_last_cycle)
              begin_output_phase();
            else
              state_q <= ST_ACCUM_DRAIN;
          end
        end

        ST_ACCUM_DRAIN:
          if (output_accum_add_last_cycle)
            begin_output_phase();

        ST_C_FORMAT_WAIT: begin
          if (output_pipe_output_valid) begin
            state_q <= ST_C_WRITE_REQ;
          end
        end

        ST_C_REQ:
          if (c_beat_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, c_beat_addr[47:0]);
          else if (l1_req_ready_i)
            state_q <= ST_C_RSP;

        ST_C_RSP:
          if (l1_rsp_valid_i && l1_rsp_ready_o) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                c_beat_addr[47:0]
              );
            else begin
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
                  state_q <= ST_C_FORMAT_WAIT;
                else
                  state_q <= ST_C_REQ;
              end else if (output_row_q + 1 < valid_rows_q) begin
                output_row_q <= output_row_q + 1'b1;
                output_col_q <= '0;
                if (bypass_active_q)
                  state_q <= ST_C_FORMAT_WAIT;
                else
                  state_q <= ST_C_REQ;
              end else begin
                state_q <= ST_NEXT_TILE;
              end
            end
          end

        ST_PSUM_STORE: begin
          if (output_pipe_local_accept) begin
            progress_q <= progress_q + 1'b1;
            if (output_pipe_last) begin
              output_row_q <= '0;
              output_col_q <= '0;
              state_q <= ST_NEXT_TILE;
            end
          end
        end

        ST_NEXT_TILE:
          if (
            col_base_q +
              {{(32-COL_COUNT_W){1'b0}}, col_span_q} <
              matrix_n_q
          ) begin
            col_base_q <=
              col_base_q +
              {{(32-COL_COUNT_W){1'b0}}, col_span_q};
            state_q <= ST_START_TILE;
          end else if (
            row_base_q +
              {{(32-ROW_COUNT_W){1'b0}}, row_parallel_q} <
              matrix_m_q
          ) begin
            row_base_q <=
              row_base_q +
              {{(32-ROW_COUNT_W){1'b0}}, row_parallel_q};
            col_base_q <= 32'd0;
            row_parallel_q <= selected_row_parallel;
            col_bundle_count_q <=
              selected_col_bundle_count;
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
    a_beat_addr[63:20],
    b_beat_addr[63:20],
    c_beat_addr[63:20]
  };
  wire unused_output_pipe_tag_bits = ^dp_output_pipe_tag_i[11:0];
  wire unused_statistics = ^{
    compute_cycle_count,
    base_multiplier_slot_count,
    useful_product_count,
    operand_load_cycle_count,
    l1_wait_cycle_count,
    local_buffer_wait_cycle_count,
    response_load_overlap_count_q,
    psum_request_outstanding,
    array_compute_window_cycles,
    array_active_step_cycles,
    array_active_pe_slots,
    array_available_pe_slots,
    array_active_pe_count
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
