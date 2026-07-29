module npu_matrix_multi_dtype_outer_engine #(
  parameter bit LOCAL_PSUM_ENABLE = 1'b1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64,
  localparam int unsigned A_LOCAL_W = GROUP_COUNT * 64,
  localparam int unsigned B_LOCAL_W = GROUP_COUNT * 256,
  localparam int unsigned GROUP_INDEX_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT),
  localparam int unsigned ROW_COUNT_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT + 1),
  localparam int unsigned COL_COUNT = GROUP_COUNT * 4,
  localparam int unsigned COL_INDEX_W =
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT),
  localparam int unsigned COL_COUNT_W =
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT + 1)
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
  output logic [GROUP_COUNT-1:0] pe_req_group_enable_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_a_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_b_o,
  input  logic          pe_rsp_valid_i,
  input  logic [10:0]   pe_rsp_local_tag_i,
  input  logic          pe_rsp_elementwise_i,
  input  logic [1:0]    pe_rsp_dtype_a_i,
  input  logic [1:0]    pe_rsp_dtype_b_i,
  input  logic [GROUP_COUNT-1:0] pe_rsp_group_enable_i,
  input  logic          pe_rsp_pair_valid_i,
  input  logic          pe_rsp_error_i,
  input  logic [GROUP_OPERAND_W-1:0]
                       pe_rsp_dot_contributions_i,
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
  localparam int unsigned BASE_MULTIPLIER_COUNT =
    BASE_MUL_ROWS * BASE_MUL_COLS;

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
   * Each arithmetic group contains sixteen 4x4 multipliers.  Let u be 1, 2,
   * or 4 for INT16, INT8, or INT4.  A group computes u output columns and u
   * K terms for every column.  The configured groups are divided between
   * rows and column bundles.  The selected row count and bundle count are
   * powers of two whose product equals GROUP_COUNT.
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

  logic a_read_cache_valid_q;
  logic [16:0] a_read_cache_tag_q;
  logic [63:0] a_read_cache_data_q;
  logic b_read_cache_valid_q;
  logic [16:0] b_read_cache_tag_q;
  logic [63:0] b_read_cache_data_q;

  logic signed [63:0] output_accum_value;

  logic [A_LOCAL_W-1:0] a_local_flat;
  logic [B_LOCAL_W-1:0] b_local_flat;
  logic a_buffer_write_valid;
  logic b_buffer_write_valid;
  logic [GROUP_OPERAND_W-1:0] packed_operand_a;
  logic [GROUP_OPERAND_W-1:0] packed_operand_b;
  logic [7:0] pe_request_sequence_q;
  logic psum_request_slot_ready;
  logic psum_response_update;
  logic psum_response_error;
  logic psum_block_done;
  logic [GROUP_OPERAND_W-1:0] psum_block_sum;
  logic psum_request_outstanding;
  logic output_accum_add_ready;
  logic output_accum_add_busy;
  logic output_accum_add_last_cycle;

  logic [63:0] c_write_data_q;
  logic [7:0] c_write_strobe_q;
  logic [31:0] output_local_psum_data;
  logic [63:0] output_direct_write_data;
  logic [7:0] output_direct_write_strobe;
  logic [63:0] output_merged_write_data;
  logic [7:0] output_merged_write_strobe;
  logic output_pipe_input_ready;
  logic output_pipe_output_valid;
  logic output_pipe_output_ready;
  logic [12:0] output_pipe_tag;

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
        selected_u = 3'd4;
        shape_col_bundle_need =
          (shape_matrix_n + 7'd3) >> 2;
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

  logic [63:0] a_beat_addr;
  logic [2:0] a_byte_lane;
  logic a_high_nibble;
  wire a_read_cache_hit =
    a_read_cache_valid_q &&
    a_read_cache_tag_q == a_beat_addr[19:3];

  logic [63:0] b_beat_addr;
  logic [2:0] b_byte_lane;
  logic b_high_nibble;
  wire b_read_cache_hit =
    b_read_cache_valid_q &&
    b_read_cache_tag_q == b_beat_addr[19:3];

  logic [63:0] c_beat_addr;
  logic [2:0] c_byte_lane;
  logic c_high_nibble;
  logic [11:0] current_psum_addr;

  wire pe_request_accept =
    pe_req_valid_o && pe_req_ready_i;
  wire output_accum_add_valid =
    (state_q == ST_CORE_DRAIN && psum_block_done) ||
    state_q == ST_ACCUM_SUBMIT;
  wire output_accum_add_accept =
    output_accum_add_valid &&
    output_accum_add_ready &&
    !output_accum_add_busy;

  wire address_first_tile =
    row_base_q == 0 && col_base_q == 0;
  wire address_tile_col_advance =
    state_q == ST_NEXT_TILE &&
    col_base_q +
      {{(32-COL_COUNT_W){1'b0}}, col_span_q} <
      matrix_n_q;
  wire address_tile_row_advance =
    state_q == ST_NEXT_TILE &&
    !address_tile_col_advance &&
    row_base_q +
      {{(32-ROW_COUNT_W){1'b0}}, row_parallel_q} <
      matrix_m_q;
  wire address_next_k_block =
    output_accum_add_accept &&
    k_block_base_q + 32'd16 < matrix_k_q;

  wire a_load_success =
    (state_q == ST_A_REQ && a_read_cache_hit) ||
    (
      state_q == ST_A_RSP &&
      l1_rsp_valid_i &&
      l1_rsp_status_i == 0
    );
  wire address_a_next_k =
    a_load_success &&
    a_load_k_q + 1 < valid_k_q;
  wire address_a_next_row =
    a_load_success &&
    !address_a_next_k &&
    a_load_row_q + 1 < valid_rows_q;

  wire b_load_success =
    (state_q == ST_B_REQ && b_read_cache_hit) ||
    (
      state_q == ST_B_RSP &&
      l1_rsp_valid_i &&
      l1_rsp_status_i == 0
    );
  wire address_b_next_col =
    b_load_success &&
    b_load_col_q + 1 < valid_cols_q;
  wire address_b_next_k =
    b_load_success &&
    !address_b_next_col &&
    b_load_k_q + 1 < valid_k_q;

  wire c_write_success =
    state_q == ST_C_WRITE_RSP &&
    l1_rsp_valid_i &&
    l1_rsp_status_i == 0;
  wire address_c_next_col =
    c_write_success &&
    output_col_q + 1 < valid_cols_q;
  wire address_c_next_row =
    c_write_success &&
    !address_c_next_col &&
    output_row_q + 1 < valid_rows_q;

  wire output_issue_last =
    output_issue_col_q + 1 >= valid_cols_q &&
    output_issue_row_q + 1 >= valid_rows_q;
  wire output_pipe_input_valid = output_issue_active_q;
  wire output_pipe_input_accept =
    output_pipe_input_valid && output_pipe_input_ready;
  wire output_pipe_local_accept =
    state_q == ST_PSUM_STORE &&
    output_pipe_output_valid &&
    output_pipe_output_ready;

  always_comb begin
    output_pipe_output_ready = 1'b0;
    if (state_q == ST_PSUM_STORE)
      output_pipe_output_ready = 1'b1;
    else if (state_q == ST_C_FORMAT_WAIT)
      output_pipe_output_ready = 1'b1;
    else if (state_q == ST_C_RSP)
      output_pipe_output_ready = l1_rsp_valid_i;
  end

  npu_matrix_outer_address_gen #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_address_gen (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .dtype_i(dtype_q),
    .c_dtype_i(c_dtype_q),
    .row_parallel_i(row_parallel_q),
    .col_span_i(col_span_q),
    .first_tile_i(address_first_tile),
    .tile_start_i(state_q == ST_START_TILE),
    .tile_col_advance_i(address_tile_col_advance),
    .tile_row_advance_i(address_tile_row_advance),
    .step_start_i(state_q == ST_START_K_STEP),
    .pe_step_accept_i(pe_request_accept),
    .next_k_block_i(address_next_k_block),
    .a_next_k_i(address_a_next_k),
    .a_next_row_i(address_a_next_row),
    .b_next_col_i(address_b_next_col),
    .b_next_k_i(address_b_next_k),
    .c_next_col_i(address_c_next_col),
    .c_next_row_i(address_c_next_row),
    .row_base_i(row_base_q[5:0]),
    .col_base_i(col_base_q[5:0]),
    .output_row_i(
      output_issue_active_q ? output_issue_row_q : output_row_q
    ),
    .output_col_i(
      output_issue_active_q ? output_issue_col_q : output_col_q
    ),
    .lda_bytes_i(lda_bytes_q),
    .ldc_bytes_i(ldc_bytes_q),
    .b_n_tiles_i(b_n_tiles_q),
    .a_base_i(a_base_q),
    .b_base_i(b_base_q),
    .c_base_i(c_base_q),
    .a_beat_addr_o(a_beat_addr),
    .a_byte_lane_o(a_byte_lane),
    .a_high_nibble_o(a_high_nibble),
    .b_beat_addr_o(b_beat_addr),
    .b_byte_lane_o(b_byte_lane),
    .b_high_nibble_o(b_high_nibble),
    .c_beat_addr_o(c_beat_addr),
    .c_byte_lane_o(c_byte_lane),
    .c_high_nibble_o(c_high_nibble),
    .psum_addr_o(current_psum_addr)
  );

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
  wire next_step_load_active =
    state_q == ST_START_K_STEP ||
    state_q == ST_A_REQ ||
    state_q == ST_A_RSP ||
    state_q == ST_B_REQ ||
    state_q == ST_B_RSP ||
    state_q == ST_CORE_ISSUE;

  wire [63:0] loaded_a_value = load_element(
    a_read_cache_hit ? a_read_cache_data_q : l1_rsp_rdata_i,
    a_byte_lane,
    a_high_nibble,
    dtype_q
  );
  wire [63:0] loaded_b_value = load_element(
    b_read_cache_hit ? b_read_cache_data_q : l1_rsp_rdata_i,
    b_byte_lane,
    b_high_nibble,
    dtype_q
  );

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

  assign a_buffer_write_valid =
    (state_q == ST_A_REQ && a_read_cache_hit) ||
    (
      state_q == ST_A_RSP &&
      l1_rsp_valid_i &&
      l1_rsp_status_i == 0
    );
  assign b_buffer_write_valid =
    (state_q == ST_B_REQ && b_read_cache_hit) ||
    (
      state_q == ST_B_RSP &&
      l1_rsp_valid_i &&
      l1_rsp_status_i == 0
    );

  npu_matrix_outer_operand_buffer #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_operand_buffer (
    .clk_i(clk_i),
    .clear_i(state_q == ST_START_K_STEP),
    .a_write_valid_i(a_buffer_write_valid),
    .a_write_row_i(a_load_row_q),
    .a_write_k_i(a_load_k_q[1:0]),
    .a_write_data_i(loaded_a_value[15:0]),
    .b_write_valid_i(b_buffer_write_valid),
    .b_write_k_i(b_load_k_q[1:0]),
    .b_write_col_i(b_load_col_q),
    .b_write_data_i(loaded_b_value[15:0]),
    .a_local_o(a_local_flat),
    .b_local_o(b_local_flat)
  );

  npu_matrix_outer_operand_packer #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_operand_packer (
    .dtype_i(dtype_q),
    .col_bundle_count_i(col_bundle_count_q),
    .a_local_i(a_local_flat),
    .b_local_i(b_local_flat),
    .operand_a_o(packed_operand_a),
    .operand_b_o(packed_operand_b)
  );

  always_comb begin : drive_pe_request
    pe_req_valid_o =
      state_q == ST_CORE_ISSUE &&
      psum_request_slot_ready;
    pe_req_local_tag_o = current_pe_request_tag;
    pe_req_elementwise_o = 1'b0;
    pe_req_dtype_a_o = dtype_q;
    pe_req_dtype_b_o = dtype_q;
    pe_req_group_enable_o = {GROUP_COUNT{1'b1}};
    pe_req_operand_a_o = packed_operand_a;
    pe_req_operand_b_o = packed_operand_b;
  end

  npu_matrix_psum_pipeline #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_psum_pipeline (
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

  npu_matrix_outer_accum_bank #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_output_accum_bank (
    .clk_i(clk_i),
    .clear_i(state_q == ST_START_TILE),
    .load_valid_i(state_q == ST_PSUM_LOAD_CAPTURE),
    .load_row_i(output_row_q),
    .load_col_i(output_col_q),
    .load_data_i({
      {32{psum_ram_read_data_q[31]}},
      psum_ram_read_data_q
    }),
    .add_valid_i(output_accum_add_valid),
    .dtype_i(dtype_q),
    .lanes_per_group_i(u_q),
    .col_bundle_count_i(col_bundle_count_q),
    .add_segments_i(psum_block_sum),
    .add_ready_o(output_accum_add_ready),
    .add_busy_o(output_accum_add_busy),
    .add_last_cycle_o(output_accum_add_last_cycle),
    .read_row_i(output_issue_row_q),
    .read_col_i(output_issue_col_q),
    .read_data_o(output_accum_value)
  );

  npu_matrix_outer_output_stage #(
    .TAG_W(13)
  ) u_output_stage (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(state_q == ST_IDLE || state_q == ST_DONE),
    .input_valid_i(output_pipe_input_valid),
    .input_ready_o(output_pipe_input_ready),
    .accumulator_i(output_accum_value),
    .opcode_i(opcode_q),
    .dtype_i(c_dtype_q),
    .shift_i(requant_shift_q),
    .tag_i({output_issue_last, current_psum_addr}),
    .output_valid_o(output_pipe_output_valid),
    .output_ready_i(output_pipe_output_ready),
    .tag_o(output_pipe_tag),
    .old_beat_i(l1_rsp_rdata_i),
    .byte_lane_i(c_byte_lane),
    .high_nibble_i(c_high_nibble),
    .local_psum_data_o(output_local_psum_data),
    .direct_write_data_o(output_direct_write_data),
    .direct_write_strobe_o(output_direct_write_strobe),
    .merged_write_data_o(output_merged_write_data),
    .merged_write_strobe_o(output_merged_write_strobe)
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
    psum_ram_write_data = output_local_psum_data;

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
        l1_req_wdata_o = c_write_data_q;
        l1_req_wstrb_o = c_write_strobe_q;
      end
      ST_C_WRITE_RSP:
        l1_rsp_ready_o = 1'b1;
      ST_PSUM_LOAD_REQ:
        psum_ram_read_en = 1'b1;
      ST_PSUM_STORE: begin
        psum_ram_write_en = output_pipe_local_accept;
        psum_ram_addr = output_pipe_tag[11:0];
      end
      default: begin end
    endcase
  end

  npu_matrix_outer_local_psum_ram #(
    .ENABLE(LOCAL_PSUM_ENABLE),
    .ADDR_W(12)
  ) u_local_psum_ram (
    .clk_i(clk_i),
    .read_en_i(psum_ram_read_en),
    .write_en_i(psum_ram_write_en),
    .addr_i(psum_ram_addr),
    .write_data_i(psum_ram_write_data),
    .read_data_o(psum_ram_read_data_q)
  );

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
      a_read_cache_valid_q <= 1'b0;
      a_read_cache_tag_q <= 17'd0;
      a_read_cache_data_q <= 64'd0;
      b_read_cache_valid_q <= 1'b0;
      b_read_cache_tag_q <= 17'd0;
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
          output_issue_active_q <= 1'b0;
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
              u_q <= selected_u;
              row_parallel_q <= selected_row_parallel;
              col_bundle_count_q <=
                selected_col_bundle_count;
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
              a_read_cache_valid_q <= 1'b1;
              a_read_cache_tag_q <= a_beat_addr[19:3];
              a_read_cache_data_q <= l1_rsp_rdata_i;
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
              b_read_cache_valid_q <= 1'b1;
              b_read_cache_tag_q <= b_beat_addr[19:3];
              b_read_cache_data_q <= l1_rsp_rdata_i;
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
          if (pe_request_accept) begin
            compute_cycle_count <= compute_cycle_count + 1'b1;
            base_multiplier_slot_count <=
              base_multiplier_slot_count +
              64'(BASE_MULTIPLIER_COUNT);
            useful_product_count <=
              useful_product_count +
              (
                {{(64-ROW_COUNT_W){1'b0}}, valid_rows_q} *
                {{(64-COL_COUNT_W){1'b0}}, valid_cols_q} *
                {61'd0, valid_k_q}
              );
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
            c_write_data_q <= output_direct_write_data;
            c_write_strobe_q <= output_direct_write_strobe;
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
              c_write_data_q <= output_merged_write_data;
              c_write_strobe_q <= output_merged_write_strobe;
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
            if (output_pipe_tag[12]) begin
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
