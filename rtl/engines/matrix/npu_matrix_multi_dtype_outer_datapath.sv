/*
 * Operand storage, PE traffic, partial-sum accumulation, and result formatting
 * for the multi-dtype outer-product Matrix execution path.  The companion
 * controller supplies state, addresses, and per-task configuration.
 */
module npu_matrix_multi_dtype_outer_datapath #(
  parameter bit LOCAL_PSUM_ENABLE = 1'b1,
  parameter bit DIRECT_ARRAY_ONLY = 1'b0,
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
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT + 1),
  localparam int unsigned OUTER_PE_COUNT =
    BASE_MUL_ROWS * BASE_MUL_COLS,
  localparam int unsigned OUTER_PE_COUNT_W =
    (OUTER_PE_COUNT <= 1) ? 1 : $clog2(OUTER_PE_COUNT + 1)
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic [4:0]    state_i,
  input  logic [7:0]    opcode_i,
  input  logic [1:0]    dtype_i,
  input  logic [1:0]    c_dtype_i,
  input  logic [7:0]    requant_shift_i,
  input  logic [31:0]   matrix_m_i,
  input  logic [31:0]   matrix_n_i,
  input  logic [31:0]   matrix_k_i,
  input  logic [31:0]   lda_bytes_i,
  input  logic [31:0]   ldc_bytes_i,
  input  logic [31:0]   b_n_tiles_i,
  input  logic [63:0]   a_base_i,
  input  logic [63:0]   b_base_i,
  input  logic [63:0]   c_base_i,
  input  logic [31:0]   row_base_i,
  input  logic [31:0]   col_base_i,
  input  logic [31:0]   k_block_base_i,
  input  logic [4:0]    k_step_i,
  input  logic [2:0]    lanes_per_group_i,
  input  logic [ROW_COUNT_W-1:0] row_parallel_i,
  input  logic [ROW_COUNT_W-1:0] col_bundle_count_i,
  input  logic [COL_COUNT_W-1:0] col_span_i,
  input  logic [ROW_COUNT_W-1:0] valid_rows_i,
  input  logic [COL_COUNT_W-1:0] valid_cols_i,
  input  logic [2:0]    valid_k_i,
  input  logic [GROUP_INDEX_W-1:0] a_load_row_i,
  input  logic [2:0]    a_load_k_i,
  input  logic [2:0]    b_load_k_i,
  input  logic [COL_INDEX_W-1:0] b_load_col_i,
  input  logic [GROUP_INDEX_W-1:0] output_row_i,
  input  logic [COL_INDEX_W-1:0] output_col_i,
  input  logic [GROUP_INDEX_W-1:0] output_issue_row_i,
  input  logic [COL_INDEX_W-1:0] output_issue_col_i,
  input  logic          output_issue_active_i,
  input  logic [7:0]    pe_request_sequence_i,
  input  logic          array_outer_active_i,

  input  logic          pe_req_ready_i,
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

  input  logic          l1_rsp_valid_i,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i,

  output logic [63:0]   a_beat_addr_o,
  output logic [63:0]   b_beat_addr_o,
  output logic [63:0]   c_beat_addr_o,
  output logic          a_cache_hit_o,
  output logic          b_cache_hit_o,
  output logic          pe_req_valid_o,
  output logic [10:0]   pe_req_local_tag_o,
  output logic          pe_req_elementwise_o,
  output logic [1:0]    pe_req_dtype_a_o,
  output logic [1:0]    pe_req_dtype_b_o,
  output logic [GROUP_COUNT-1:0] pe_req_group_enable_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_a_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_b_o,
  output logic          pe_request_accept_o,
  output logic          psum_request_slot_ready_o,
  output logic          psum_response_update_o,
  output logic          psum_response_error_o,
  output logic          psum_block_done_o,
  output logic          psum_request_outstanding_o,
  output logic          output_accum_add_ready_o,
  output logic          output_accum_add_busy_o,
  output logic          output_accum_add_last_cycle_o,
  output logic          output_pipe_input_ready_o,
  output logic          output_pipe_input_accept_o,
  output logic          output_pipe_output_valid_o,
  output logic          output_pipe_local_accept_o,
  output logic [12:0]   output_pipe_tag_o,
  output logic [63:0]   c_write_data_o,
  output logic [7:0]    c_write_strobe_o,
  output logic [OUTER_PE_COUNT_W-1:0] array_active_pe_count_o,
  output logic [63:0]   array_compute_window_cycles_o,
  output logic [63:0]   array_active_step_cycles_o,
  output logic [63:0]   array_active_pe_slots_o,
  output logic [63:0]   array_available_pe_slots_o
);

  import npu_engine_pkg::*;

  localparam logic [2:0] OUTER_PE_TAG_PREFIX = 3'b100;
  localparam int unsigned BASE_MULTIPLIER_COUNT = GROUP_COUNT * 4;

  localparam logic [4:0] ST_IDLE = 5'd0;
  localparam logic [4:0] ST_START_TILE = 5'd1;
  localparam logic [4:0] ST_START_K_BLOCK = 5'd2;
  localparam logic [4:0] ST_START_K_STEP = 5'd3;
  localparam logic [4:0] ST_A_REQ = 5'd4;
  localparam logic [4:0] ST_A_RSP = 5'd5;
  localparam logic [4:0] ST_B_REQ = 5'd6;
  localparam logic [4:0] ST_B_RSP = 5'd7;
  localparam logic [4:0] ST_CORE_ISSUE = 5'd8;
  localparam logic [4:0] ST_CORE_DRAIN = 5'd9;
  localparam logic [4:0] ST_ACCUM_SUBMIT = 5'd10;
  localparam logic [4:0] ST_C_RSP = 5'd13;
  localparam logic [4:0] ST_C_FORMAT_WAIT = 5'd14;
  localparam logic [4:0] ST_C_WRITE_RSP = 5'd16;
  localparam logic [4:0] ST_PSUM_LOAD_REQ = 5'd17;
  localparam logic [4:0] ST_PSUM_LOAD_CAPTURE = 5'd18;
  localparam logic [4:0] ST_PSUM_STORE = 5'd19;
  localparam logic [4:0] ST_NEXT_TILE = 5'd20;
  localparam logic [4:0] ST_DONE = 5'd21;

  logic [16:0] a_read_cache_tag_q;
  logic [63:0] a_read_cache_data_q;
  logic a_read_cache_valid_q;
  logic [16:0] b_read_cache_tag_q;
  logic [63:0] b_read_cache_data_q;
  logic b_read_cache_valid_q;
  logic [63:0] c_write_data_q;
  logic [7:0] c_write_strobe_q;

  logic [2:0] a_byte_lane;
  logic [2:0] b_byte_lane;
  logic [2:0] c_byte_lane;
  logic [11:0] current_psum_addr;
  logic [A_LOCAL_W-1:0] a_local_flat;
  logic [B_LOCAL_W-1:0] b_local_flat;
  logic [GROUP_OPERAND_W-1:0] packed_operand_a;
  logic [GROUP_OPERAND_W-1:0] packed_operand_b;
  logic [GROUP_OPERAND_W-1:0] psum_block_sum;
  logic [31:0] psum_ram_read_data_q;
  logic [31:0] output_local_psum_data;
  logic [63:0] output_direct_write_data;
  logic [7:0] output_direct_write_strobe;
  logic [63:0] output_merged_write_data;
  logic [7:0] output_merged_write_strobe;
  logic output_pipe_output_ready;
  logic psum_ram_read_en;
  logic psum_ram_write_en;
  logic [11:0] psum_ram_addr;
  logic [31:0] psum_ram_write_data;
  logic signed [63:0] legacy_output_accum_value;
  logic signed [63:0] array_output_accum_value;
  logic signed [63:0] output_accum_value;
  logic [BASE_MUL_ROWS*32-1:0] array_row_operands;
  logic [BASE_MUL_COLS*32-1:0] array_col_operands;
  logic [BASE_MUL_ROWS-1:0] array_row_enable;
  logic [BASE_MUL_COLS-1:0] array_col_enable;
  logic [OUTER_PE_COUNT*48-1:0] array_accums;
  logic [BASE_MUL_ROWS*48-1:0] array_row_col0_accums_unused;
  logic [BASE_MUL_ROWS*48-1:0] array_row_col1_accums_unused;
  logic [OUTER_PE_COUNT*24-1:0] array_int8_accums_unused;
  logic [OUTER_PE_COUNT*48-1:0] array_int16_accums_unused;
  logic array_pipeline_pending_unused;

  wire a_cache_hit =
    a_read_cache_valid_q &&
    a_read_cache_tag_q == a_beat_addr_o[19:3];
  wire b_cache_hit =
    b_read_cache_valid_q &&
    b_read_cache_tag_q == b_beat_addr_o[19:3];
  wire a_load_success =
    (state_i == ST_A_REQ && a_cache_hit) ||
    (state_i == ST_A_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0);
  wire b_load_success =
    (state_i == ST_B_REQ && b_cache_hit) ||
    (state_i == ST_B_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0);
  wire [15:0] loaded_a_value = 16'(load_element(
    a_cache_hit ? a_read_cache_data_q : l1_rsp_rdata_i,
    a_byte_lane,
    dtype_i
  ));
  wire [15:0] loaded_b_value = 16'(load_element(
    b_cache_hit ? b_read_cache_data_q : l1_rsp_rdata_i,
    b_byte_lane,
    dtype_i
  ));
  wire a_buffer_write_valid = a_load_success;
  wire b_buffer_write_valid = b_load_success;

  wire [31:0] k_block_remaining = matrix_k_i - k_block_base_i;
  wire [4:0] k_block_length =
    k_block_remaining >= 32'd16 ? 5'd16 : k_block_remaining[4:0];
  wire [5:0] k_step_remaining =
    {1'b0, k_block_length} - {1'b0, k_step_i};
  wire [2:0] selected_valid_k =
    k_step_remaining >= {3'd0, lanes_per_group_i} ?
      lanes_per_group_i : k_step_remaining[2:0];
  wire last_k_step =
    {1'b0, k_step_i} + {3'd0, lanes_per_group_i} >=
    {1'b0, k_block_length};
  wire last_k_block = k_block_base_i + 32'd16 >= matrix_k_i;
  wire direct_address_next_k_block =
    array_outer_active_i && state_i == ST_START_K_BLOCK &&
    k_block_base_i != 0;
  wire output_accum_add_valid =
    (state_i == ST_CORE_DRAIN && psum_block_done_o) ||
    state_i == ST_ACCUM_SUBMIT;
  wire output_accum_add_accept =
    output_accum_add_valid && output_accum_add_ready_o &&
    !output_accum_add_busy_o;
  wire address_next_k_block =
    (
      output_accum_add_accept &&
      k_block_base_i + 32'd16 < matrix_k_i
    ) || direct_address_next_k_block;
  wire address_first_tile = row_base_i == 0 && col_base_i == 0;
  wire address_tile_col_advance =
    state_i == ST_NEXT_TILE &&
    col_base_i + {{(32-COL_COUNT_W){1'b0}}, col_span_i} < matrix_n_i;
  wire address_tile_row_advance =
    state_i == ST_NEXT_TILE && !address_tile_col_advance &&
    row_base_i + {{(32-ROW_COUNT_W){1'b0}}, row_parallel_i} < matrix_m_i;
  wire address_a_next_k =
    a_load_success && a_load_k_i + 1 < valid_k_i;
  wire address_a_next_row =
    a_load_success && !address_a_next_k &&
    a_load_row_i + 1 < valid_rows_i;
  wire address_b_next_col =
    b_load_success && b_load_col_i + 1 < valid_cols_i;
  wire address_b_next_k =
    b_load_success && !address_b_next_col &&
    b_load_k_i + 1 < valid_k_i;
  wire c_write_success =
    state_i == ST_C_WRITE_RSP && l1_rsp_valid_i && l1_rsp_status_i == 0;
  wire address_c_next_col =
    c_write_success && output_col_i + 1 < valid_cols_i;
  wire address_c_next_row =
    c_write_success && !address_c_next_col &&
    output_row_i + 1 < valid_rows_i;
  wire output_issue_last =
    output_issue_col_i + 1 >= valid_cols_i &&
    output_issue_row_i + 1 >= valid_rows_i;
  wire output_pipe_input_valid = output_issue_active_i;
  wire output_pipe_local_accept =
    state_i == ST_PSUM_STORE && output_pipe_output_valid_o &&
    output_pipe_output_ready;
  wire [10:0] current_pe_request_tag = {
    OUTER_PE_TAG_PREFIX, pe_request_sequence_i
  };

  always_comb begin
    output_pipe_output_ready = 1'b0;
    if (state_i == ST_PSUM_STORE || state_i == ST_C_FORMAT_WAIT)
      output_pipe_output_ready = 1'b1;
    else if (state_i == ST_C_RSP)
      output_pipe_output_ready = l1_rsp_valid_i;
  end

  npu_matrix_outer_address_gen #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_address_gen (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .dtype_i(dtype_i),
    .c_dtype_i(c_dtype_i),
    .row_parallel_i(row_parallel_i),
    .col_span_i(col_span_i),
    .first_tile_i(address_first_tile),
    .tile_start_i(state_i == ST_START_TILE),
    .tile_col_advance_i(address_tile_col_advance),
    .tile_row_advance_i(address_tile_row_advance),
    .step_start_i(state_i == ST_START_K_STEP),
    .pe_step_accept_i(pe_request_accept_o ||
                       (array_outer_active_i && state_i == ST_CORE_ISSUE)),
    .k_step_elements_i(lanes_per_group_i),
    .next_k_block_i(address_next_k_block),
    .a_next_k_i(address_a_next_k),
    .a_next_row_i(address_a_next_row),
    .b_next_col_i(address_b_next_col),
    .b_next_k_i(address_b_next_k),
    .c_next_col_i(address_c_next_col),
    .c_next_row_i(address_c_next_row),
    .row_base_i(row_base_i[5:0]),
    .col_base_i(col_base_i[5:0]),
    .output_row_i(output_issue_active_i ? output_issue_row_i : output_row_i),
    .output_col_i(output_issue_active_i ? output_issue_col_i : output_col_i),
    .lda_bytes_i(lda_bytes_i),
    .ldc_bytes_i(ldc_bytes_i),
    .b_n_tiles_i(b_n_tiles_i),
    .a_base_i(a_base_i),
    .b_base_i(b_base_i),
    .c_base_i(c_base_i),
    .a_beat_addr_o(a_beat_addr_o),
    .a_byte_lane_o(a_byte_lane),
    .b_beat_addr_o(b_beat_addr_o),
    .b_byte_lane_o(b_byte_lane),
    .c_beat_addr_o(c_beat_addr_o),
    .c_byte_lane_o(c_byte_lane),
    .psum_addr_o(current_psum_addr)
  );

  npu_matrix_outer_operand_buffer #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_operand_buffer (
    .clk_i(clk_i),
    .clear_i(state_i == ST_START_K_STEP),
    .a_write_valid_i(a_buffer_write_valid),
    .a_write_row_i(a_load_row_i),
    .a_write_k_i(a_load_k_i[1:0]),
    .a_write_data_i(loaded_a_value),
    .b_write_valid_i(b_buffer_write_valid),
    .b_write_k_i(b_load_k_i[1:0]),
    .b_write_col_i(b_load_col_i),
    .b_write_data_i(loaded_b_value),
    .a_local_o(a_local_flat),
    .b_local_o(b_local_flat)
  );

  npu_matrix_outer_operand_packer #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_operand_packer (
    .dtype_i(dtype_i),
    .col_bundle_count_i(col_bundle_count_i),
    .a_local_i(a_local_flat),
    .b_local_i(b_local_flat),
    .operand_a_o(packed_operand_a),
    .operand_b_o(packed_operand_b)
  );

  generate
    if (BASE_MUL_ROWS == 16 && BASE_MUL_COLS == 16) begin
      : g_default_outer_pe_array
      for (genvar array_row = 0;
           array_row < BASE_MUL_ROWS;
           array_row++) begin : g_array_row_enable
        always_comb
          array_row_enable[array_row] =
            valid_rows_i > ROW_COUNT_W'(array_row);
      end

      for (genvar array_col = 0;
           array_col < BASE_MUL_COLS;
           array_col++) begin : g_array_col_enable
        always_comb
          array_col_enable[array_col] =
            valid_cols_i > COL_COUNT_W'(array_col);
      end

      npu_matrix_outer_operand_array_packer #(
        .PE_ROWS(BASE_MUL_ROWS),
        .PE_COLS(BASE_MUL_COLS)
      ) u_array_operand_packer (
        .dtype_i(dtype_i),
        .a_local_i(a_local_flat),
        .b_local_i(b_local_flat),
        .row_operands_o(array_row_operands),
        .col_operands_o(array_col_operands)
      );

      npu_matrix_outer_pe_array #(
        .PE_ROWS(BASE_MUL_ROWS),
        .PE_COLS(BASE_MUL_COLS)
      ) u_outer_pe_array (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .accum_clear_i(array_outer_active_i && state_i == ST_START_TILE),
        .accum_load_valid_i(1'b0),
        .accum_load_pair_i('0),
        .accum_load_data_i('0),
        .output_shift_i(1'b0),
        .output_pair_select_i('0),
        .step_valid_i(array_outer_active_i && state_i == ST_CORE_ISSUE),
        .window_close_i(array_outer_active_i && state_i == ST_CORE_ISSUE &&
                        last_k_step && last_k_block),
        .dtype_i(dtype_i),
        .row_enable_i(array_row_enable),
        .col_enable_i(array_col_enable),
        .row_operands_i(array_row_operands),
        .col_operands_i(array_col_operands),
        .accums_o(array_accums),
        .row_col0_accums_o(array_row_col0_accums_unused),
        .row_col1_accums_o(array_row_col1_accums_unused),
        .int8_accums_o(array_int8_accums_unused),
        .int16_accums_o(array_int16_accums_unused),
        .pipeline_pending_o(array_pipeline_pending_unused),
        .compute_window_cycles_o(array_compute_window_cycles_o),
        .active_step_cycles_o(array_active_step_cycles_o),
        .active_pe_slots_o(array_active_pe_slots_o),
        .available_pe_slots_o(array_available_pe_slots_o),
        .active_pe_count_o(array_active_pe_count_o)
      );
    end else begin : g_no_default_outer_pe_array
      assign array_row_enable = '0;
      assign array_col_enable = '0;
      assign array_row_operands = '0;
      assign array_col_operands = '0;
      assign array_accums = '0;
      assign array_row_col0_accums_unused = '0;
      assign array_row_col1_accums_unused = '0;
      assign array_int8_accums_unused = '0;
      assign array_int16_accums_unused = '0;
      assign array_pipeline_pending_unused = 1'b0;
      assign array_compute_window_cycles_o = '0;
      assign array_active_step_cycles_o = '0;
      assign array_active_pe_slots_o = '0;
      assign array_available_pe_slots_o = '0;
      assign array_active_pe_count_o = '0;
    end
  endgenerate

  wire unused_array_precision_accums = ^{
    array_row_col0_accums_unused,
    array_row_col1_accums_unused,
    array_int8_accums_unused,
    array_int16_accums_unused,
    array_pipeline_pending_unused
  };

  always_comb begin
    array_output_accum_value = 64'sd0;
    if (int'(output_issue_row_i) < BASE_MUL_ROWS &&
        int'(output_issue_col_i) < BASE_MUL_COLS) begin
      array_output_accum_value = {
        {16{array_accums[
          (int'(output_issue_row_i) * BASE_MUL_COLS +
           int'(output_issue_col_i)) * 48 + 47
        ]}},
        array_accums[
          (int'(output_issue_row_i) * BASE_MUL_COLS +
           int'(output_issue_col_i)) * 48 +: 48
        ]
      };
    end
  end

  always_comb begin
    if (array_outer_active_i) begin
      output_accum_value = array_output_accum_value;
    end else begin
      output_accum_value = legacy_output_accum_value;
    end
  end

  always_comb begin
    pe_req_valid_o =
      state_i == ST_CORE_ISSUE && psum_request_slot_ready_o &&
      !array_outer_active_i;
    pe_req_local_tag_o = current_pe_request_tag;
    pe_req_elementwise_o = 1'b0;
    pe_req_dtype_a_o = dtype_i;
    pe_req_dtype_b_o = dtype_i;
    pe_req_group_enable_o = {GROUP_COUNT{1'b1}};
    pe_req_operand_a_o = packed_operand_a;
    pe_req_operand_b_o = packed_operand_b;
  end

  assign pe_request_accept_o = pe_req_valid_o && pe_req_ready_i;

  npu_matrix_psum_pipeline #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_psum_pipeline (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(state_i == ST_IDLE || state_i == ST_DONE),
    .block_start_i(state_i == ST_START_K_BLOCK),
    .block_dtype_i(dtype_i),
    .request_slot_ready_o(psum_request_slot_ready_o),
    .request_accept_i(pe_request_accept_o),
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
    .response_update_o(psum_response_update_o),
    .response_error_o(psum_response_error_o),
    .block_done_o(psum_block_done_o),
    .block_sum_o(psum_block_sum),
    .request_outstanding_o(psum_request_outstanding_o)
  );

  npu_matrix_outer_accum_bank #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_output_accum_bank (
    .clk_i(clk_i),
    .clear_i(state_i == ST_START_TILE),
    .load_valid_i(state_i == ST_PSUM_LOAD_CAPTURE),
    .load_row_i(output_row_i),
    .load_col_i(output_col_i),
    .load_data_i({{32{psum_ram_read_data_q[31]}}, psum_ram_read_data_q}),
    .add_valid_i(output_accum_add_valid),
    .dtype_i(dtype_i),
    .lanes_per_group_i(lanes_per_group_i),
    .col_bundle_count_i(col_bundle_count_i),
    .add_segments_i(psum_block_sum),
    .add_ready_o(output_accum_add_ready_o),
    .add_busy_o(output_accum_add_busy_o),
    .add_last_cycle_o(output_accum_add_last_cycle_o),
    .read_row_i(output_issue_row_i),
    .read_col_i(output_issue_col_i),
    .read_data_o(legacy_output_accum_value)
  );

  npu_matrix_outer_output_stage #(
    .TAG_W(13)
  ) u_output_stage (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(state_i == ST_IDLE || state_i == ST_DONE),
    .input_valid_i(output_pipe_input_valid),
    .input_ready_o(output_pipe_input_ready_o),
    .accumulator_i(output_accum_value),
    .opcode_i(opcode_i),
    .dtype_i(c_dtype_i),
    .shift_i(requant_shift_i),
    .tag_i({output_issue_last, current_psum_addr}),
    .output_valid_o(output_pipe_output_valid_o),
    .output_ready_i(output_pipe_output_ready),
    .tag_o(output_pipe_tag_o),
    .old_beat_i(l1_rsp_rdata_i),
    .byte_lane_i(c_byte_lane),
    .local_psum_data_o(output_local_psum_data),
    .direct_write_data_o(output_direct_write_data),
    .direct_write_strobe_o(output_direct_write_strobe),
    .merged_write_data_o(output_merged_write_data),
    .merged_write_strobe_o(output_merged_write_strobe)
  );

  always_comb begin
    psum_ram_read_en = state_i == ST_PSUM_LOAD_REQ;
    psum_ram_write_en = output_pipe_local_accept;
    psum_ram_addr = current_psum_addr;
    if (state_i == ST_PSUM_STORE)
      psum_ram_addr = output_pipe_tag_o[11:0];
    psum_ram_write_data = output_local_psum_data;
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
      a_read_cache_valid_q <= 1'b0;
      a_read_cache_tag_q <= '0;
      a_read_cache_data_q <= '0;
      b_read_cache_valid_q <= 1'b0;
      b_read_cache_tag_q <= '0;
      b_read_cache_data_q <= '0;
      c_write_data_q <= '0;
      c_write_strobe_q <= '0;
    end else begin
      if (state_i == ST_IDLE) begin
        a_read_cache_valid_q <= 1'b0;
        b_read_cache_valid_q <= 1'b0;
      end
      if (state_i == ST_A_RSP && l1_rsp_valid_i &&
          l1_rsp_status_i == 0) begin
        a_read_cache_valid_q <= 1'b1;
        a_read_cache_tag_q <= a_beat_addr_o[19:3];
        a_read_cache_data_q <= l1_rsp_rdata_i;
      end
      if (state_i == ST_B_RSP && l1_rsp_valid_i &&
          l1_rsp_status_i == 0) begin
        b_read_cache_valid_q <= 1'b1;
        b_read_cache_tag_q <= b_beat_addr_o[19:3];
        b_read_cache_data_q <= l1_rsp_rdata_i;
      end
      if (state_i == ST_C_FORMAT_WAIT && output_pipe_output_valid_o) begin
        c_write_data_q <= output_direct_write_data;
        c_write_strobe_q <= output_direct_write_strobe;
      end
      if (state_i == ST_C_RSP && l1_rsp_valid_i &&
          l1_rsp_status_i == 0) begin
        c_write_data_q <= output_merged_write_data;
        c_write_strobe_q <= output_merged_write_strobe;
      end
    end
  end

  assign a_cache_hit_o = a_cache_hit;
  assign b_cache_hit_o = b_cache_hit;
  assign output_pipe_input_accept_o =
    output_pipe_input_valid && output_pipe_input_ready_o;
  assign output_pipe_local_accept_o = output_pipe_local_accept;
  assign c_write_data_o = c_write_data_q;
  assign c_write_strobe_o = c_write_strobe_q;

  wire unused_data_inputs = ^{
    pe_rsp_element_count_i,
    pe_rsp_elements_i,
    selected_valid_k,
    BASE_MULTIPLIER_COUNT
  };
  wire unused_direct_array_shape = ^{
    array_row_operands,
    array_col_operands,
    array_row_enable,
    array_col_enable,
    last_k_block
  };

endmodule
