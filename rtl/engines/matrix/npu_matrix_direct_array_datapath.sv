/*
 * Datapath for a logical 16x16 Direct GEMM tile on four physical PEs.
 *
 * A complete A/B panel is buffered once.  The controller selects 1x16 for a
 * decode row, 2x8 for two rows, and 4x4 for larger tiles.  Up to sixteen
 * accumulator contexts remain live across K groups, so every accepted panel
 * is reused across the complete logical MxN tile.
 */
module npu_matrix_direct_array_datapath #(
  parameter bit W4A8_ONLY = 1'b0
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          perf_clear_i,
  input  logic          accum_clear_i,
  input  logic          accum_restart_i,
  input  logic          accum_load_valid_i,
  output logic          accum_load_ready_o,
  input  logic [2:0]    accum_load_pair_i,
  input  logic [16*64-1:0] accum_load_data_i,
  input  logic          output_shift_i,
  input  logic [2:0]    output_pair_select_i,
  input  logic          output_compact_row_i,
  input  logic          output_prepare_i,
  output logic          output_prepare_done_o,
  input  logic          compute_step_i,
  output logic          compute_step_ready_o,
  input  logic [3:0]    compute_context_i,
  input  logic [3:0]    compute_a_group_i,
  input  logic [1:0]    compute_b_group_i,
  input  logic          compute_last_context_i,
  input  logic          compute_capture_result_i,
  input  logic [1:0]    dtype_i,
  input  logic          w4a8_i,
  input  logic          w6a8_i,
  input  logic [1:0]    topology_i,
  input  logic [4:0]    logical_m_i,
  input  logic [4:0]    logical_n_i,
  input  logic          compact_a_i,
  input  logic          a_cache_write_valid_i,
  input  logic [8:0]    a_cache_write_index_i,
  input  logic [63:0]   a_cache_write_data_i,
  input  logic          a_cache_read_valid_i,
  input  logic [8:0]    a_cache_read_index_i,
  output logic          a_cache_read_ready_o,
  input  logic          use_a_cache_i,
  input  logic          operand_load_valid_i,
  output logic          operand_load_ready_o,
  input  logic [32*64-1:0] operand_panel_data_i,

  input  logic          array_uop_valid_i,
  output logic          array_uop_ready_o,
  input  logic [1:0]    array_uop_mode_i,
  input  logic          array_uop_start_i,
  input  logic          array_uop_last_i,
  input  logic [1:0]    array_uop_dtype_i,
  input  logic [15:0]   array_uop_row_mask_i,
  input  logic [15:0]   array_uop_col_mask_i,
  input  logic [16*32-1:0] array_uop_row_operands_i,
  input  logic [16*32-1:0] array_uop_col_operands_i,
  input  logic [2:0]    array_uop_result_pair_i,
  output logic          array_uop_rsp_valid_o,
  output logic [16*48-1:0] array_uop_rsp_low_o,
  output logic [16*48-1:0] array_uop_rsp_high_o,

  output logic [16*32-1:0] output_low_o,
  output logic [16*32-1:0] output_high_o,
  output logic [16*32-1:0] mqr4_partial_o,
  output logic          compute_pipeline_pending_o,
  output logic [63:0]   compute_window_cycles_o,
  output logic [63:0]   active_step_cycles_o,
  output logic [63:0]   active_pe_slots_o,
  output logic [63:0]   available_pe_slots_o
);

  import npu_engine_pkg::*;

  /* Generic result consumers use either the raw low INT32 word (MQR4)
   * or its INT32 saturation (normal output). Encode both overflow directions
   * beside the low word; PE accumulation and vector responses retain all
   * 48 bits. Compact W4A8 storage keeps its original 33-bit format. */
  localparam integer RESULT_BITS = W4A8_ONLY ? 33 : 34;

  localparam logic [1:0] TOPOLOGY_4X4 = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8 = 2'd1;
  localparam logic [1:0] TOPOLOGY_1X16 = 2'd2;
  localparam logic [1:0] TOPOLOGY_ELEMENTWISE = 2'd3;

  typedef enum logic [2:0] {
    UOP_IDLE,
    UOP_CLEAR,
    UOP_LOAD,
    UOP_ISSUE,
    UOP_DRAIN,
    UOP_RESPONSE
  } uop_state_t;

  uop_state_t uop_state_q;
  logic [1:0] uop_mode_q;
  logic [1:0] uop_dtype_q;
  logic [15:0] uop_row_mask_q;
  logic [15:0] uop_col_mask_q;
  logic [16*32-1:0] uop_row_operands_q;
  logic [16*32-1:0] uop_col_operands_q;

  logic [16*64-1:0] panel_a_roots;
  logic [16*64-1:0] panel_b_roots;
  logic [16*64-1:0] uop_a_roots;
  logic [16*64-1:0] uop_b_roots;
  logic [16*64-1:0] array_a_roots;
  logic [16*64-1:0] array_b_roots;
  logic array_a_valid;
  logic array_a_ready;
  logic array_b_valid;
  logic array_b_ready;
  logic array_step_valid;
  logic array_step_ready;
  logic [3:0] array_step_context;
  logic [3:0] array_a_group;
  logic [1:0] array_b_group;
  logic array_a_advance;
  logic array_b_advance;
  logic [15:0] array_pe_enable;
  logic array_operand_clear;
  logic array_config_valid;
  logic [1:0] array_config_topology;
  logic [1:0] array_config_dtype;
  logic array_config_w4a8;
  logic array_config_w6a8;
  logic array_accum_clear;
  logic array_accum_load_valid;
  logic array_accum_load_ready;
  logic [3:0] array_accum_control_context;
  logic [3:0] array_accum_read_context;
  logic [15:0] array_accum_load_mask;
  logic [16*48-1:0] array_accum_load_data;
  logic [16*48-1:0] array_accums;
  logic array_pipeline_pending;
  logic array_physical_step_active;
  logic [4:0] array_physical_active_pe_count;
  logic unused_a_empty_after;
  logic unused_b_empty_after;

  logic accum_load_active_q;
  logic [1:0] accum_load_row_group_q;
  logic [2:0] accum_load_pair_q;
  logic [16*64-1:0] accum_load_data_q;

  /* Four physical phases plus the PE product register must retire before
   * the logical sixteen-lane result is sampled. */
  logic [4:0] result_capture_valid_q;
  logic [3:0] result_capture_context_q [0:4];
  logic [3:0] result_capture_a_group_q [0:4];
  logic [1:0] result_capture_b_group_q [0:4];
  logic signed [RESULT_BITS-1:0] result_tile_q [0:255];
  wire [16*RESULT_BITS-1:0] captured_result;
  generate
    for (genvar lane = 0; lane < 16; lane++) begin : g_capture_encode
      if (W4A8_ONLY) begin : g_compact
        assign captured_result[lane*RESULT_BITS +: RESULT_BITS] =
          array_accums[lane*48 +: RESULT_BITS];
      end else begin : g_saturation_flags
        wire [47:0] value = array_accums[lane*48 +: 48];
        assign captured_result[lane*RESULT_BITS +: RESULT_BITS] = {
          !value[47] && (|value[47:31]),
           value[47] && !(&value[47:31]), value[31:0]};
      end
    end
  endgenerate

  logic [1:0] accum_load_last_a_group;
  logic [63:0] a_cache_read_data;
  logic a_cache_read_pending_q;
  logic a_cache_response_valid_q;
  logic [63:0] a_cache_response_data_q;
  logic [1:0] a_cache_reservation_count_q;
  logic a_cache_array_pop;
  logic a_cache_ingress_push;

  wire uop_dtype_supported =
    array_uop_dtype_i == NPU_DTYPE_INT8 ||
    array_uop_dtype_i == NPU_DTYPE_INT16;
  wire uop_outer_request_supported =
    array_uop_mode_i == 2'd0 &&
    uop_dtype_supported &&
    array_uop_start_i && array_uop_last_i &&
    array_uop_result_pair_i == 3'd0 &&
    array_uop_row_mask_i[3:0] != 4'd0 &&
    array_uop_col_mask_i[3:0] != 4'd0 &&
    array_uop_row_mask_i[15:4] == 12'd0 &&
    array_uop_col_mask_i[15:4] == 12'd0;
  wire uop_elementwise_request_supported =
    array_uop_mode_i == 2'd1 &&
    uop_dtype_supported &&
    array_uop_start_i && array_uop_last_i &&
    array_uop_result_pair_i == 3'd0 &&
    array_uop_row_mask_i != 16'd0;
  wire uop_request_supported =
    uop_outer_request_supported || uop_elementwise_request_supported;
  wire uop_accept = array_uop_valid_i && array_uop_ready_o;
  wire direct_step_accept = compute_step_i && compute_step_ready_o;

  always @* begin
    panel_a_roots = '0;
    panel_b_roots = '0;
    if (W4A8_ONLY) begin
      /* The SoC deployment profile admits only W4A8 Direct GEMM. Decode its
       * fixed panel layout directly instead of retaining runtime dtype and
       * compact-A selection muxes for generic INT8/INT16 paths. */
      for (integer row = 0; row < 16; row++)
        panel_a_roots[row*64 +: 64] =
          operand_panel_data_i[row*64 +: 64];
      for (integer k = 0; k < 8; k++) begin
        for (integer col = 0; col < 16; col++) begin
          panel_b_roots[col*64+k*4 +: 4] =
            operand_panel_data_i[(16+k)*64+(col/2)*8+
                                 (col%2)*4 +: 4];
        end
      end
    end else if (dtype_i == NPU_DTYPE_INT8 && w4a8_i) begin
      for (integer row = 0; row < 16; row++)
        panel_a_roots[row*64 +: 64] =
          operand_panel_data_i[row*64 +: 64];
      for (integer k = 0; k < 8; k++) begin
        for (integer col = 0; col < 16; col++) begin
          panel_b_roots[col*64+k*4 +: 4] =
            operand_panel_data_i[(16+k)*64+(col/2)*8+
                                 (col%2)*4 +: 4];
        end
      end
    end else if (dtype_i == NPU_DTYPE_INT8) begin
      for (integer row = 0; row < 16; row++)
        panel_a_roots[row*64 +: 64] = {
          32'd0,
          compact_a_i
            ? operand_panel_data_i[(row/2)*64+(row%2)*32 +: 32]
            : operand_panel_data_i[row*64 +: 32]
        };
      for (integer k = 0; k < 4; k++) begin
        for (integer col = 0; col < 16; col++) begin
          panel_b_roots[col*64+k*8 +: 8] =
            operand_panel_data_i[(16+k*2+col/8)*64+
                                 (col%8)*8 +: 8];
        end
      end
    end else begin
      for (integer row = 0; row < 16; row++)
        panel_a_roots[row*64 +: 64] = {
          48'd0,
          compact_a_i
            ? operand_panel_data_i[(row/4)*64+(row%4)*16 +: 16]
            : operand_panel_data_i[row*64 +: 16]
        };
      for (integer col = 0; col < 16; col++)
        panel_b_roots[col*64 +: 64] = {
          48'd0,
          operand_panel_data_i[(16+col/4)*64+(col%4)*16 +: 16]
        };
    end
    if (use_a_cache_i) begin
      panel_a_roots = '0;
      panel_a_roots[63:0] = a_cache_response_valid_q
        ? a_cache_response_data_q : a_cache_read_data;
    end

    uop_a_roots = '0;
    uop_b_roots = '0;
    for (integer row = 0; row < 16; row++)
      uop_a_roots[row*64 +: 64] = {
        32'd0, uop_row_operands_q[row*32 +: 32]
      };
    for (integer col = 0; col < 16; col++)
      uop_b_roots[col*64 +: 64] = {
        32'd0, uop_col_operands_q[col*32 +: 32]
      };
  end

  npu_sync_sdp_ram #(
    .WIDTH(64),
    .DEPTH(512)
  ) u_a_root_cache (
    .clk_i(clk_i),
    .write_valid_i(a_cache_write_valid_i),
    .write_addr_i(a_cache_write_index_i),
    .write_data_i(a_cache_write_data_i),
    .read_valid_i(a_cache_read_valid_i),
    .read_addr_i(a_cache_read_index_i),
    .read_data_o(a_cache_read_data)
  );

  always @* begin
    case (topology_i)
      TOPOLOGY_4X4:
        accum_load_last_a_group = 2'((logical_m_i - 1'b1) >> 2);
      TOPOLOGY_2X8:
        accum_load_last_a_group = 2'((logical_m_i - 1'b1) >> 1);
      TOPOLOGY_1X16:
        accum_load_last_a_group = 2'(logical_m_i - 1'b1);
      default:
        accum_load_last_a_group = 2'd0;
    endcase
  end

  always @* begin
    array_config_valid = accum_clear_i;
    array_config_topology = topology_i;
    array_config_dtype = dtype_i;
    array_config_w4a8 = w4a8_i;
    array_config_w6a8 = w6a8_i;
    array_operand_clear = accum_clear_i;
    array_accum_clear = accum_clear_i || accum_restart_i;
    array_a_valid = use_a_cache_i
        ? (a_cache_response_valid_q || a_cache_read_pending_q)
        : operand_load_valid_i && operand_load_ready_o;
    array_b_valid = operand_load_valid_i && operand_load_ready_o;
    array_a_roots = panel_a_roots;
    array_b_roots = panel_b_roots;
    array_step_valid = compute_step_i;
    array_step_context = compute_context_i;
    array_a_group = compute_a_group_i;
    array_b_group = compute_b_group_i;
    array_a_advance = compute_last_context_i;
    array_b_advance = compute_last_context_i;
    array_pe_enable = 16'd0;
    array_accum_load_valid = accum_load_active_q;
    array_accum_control_context = 4'd0;
    array_accum_read_context = result_capture_context_q[3];
    array_accum_load_mask = 16'd0;
    array_accum_load_data = '0;

    case (topology_i)
      TOPOLOGY_4X4: begin
        array_accum_control_context =
          {accum_load_row_group_q, 2'b00} +
          {2'b00, accum_load_pair_q[2:1]};
        for (integer local_row = 0; local_row < 4; local_row++) begin
          for (integer local_col = 0; local_col < 4; local_col++) begin
            if (local_col[1] == accum_load_pair_q[0] &&
                accum_load_row_group_q*4+local_row < logical_m_i &&
                {1'b0, accum_load_pair_q, local_col[0]} < logical_n_i) begin
              array_accum_load_mask[local_row*4+local_col] = 1'b1;
              if (local_col[0] == 1'b0)
                array_accum_load_data[(local_row*4+local_col)*48 +: 48] = {
                  {16{accum_load_data_q[
                    (accum_load_row_group_q*4+local_row)*64+31
                  ]}},
                  accum_load_data_q[
                    (accum_load_row_group_q*4+local_row)*64 +: 32
                  ]
                };
              else
                array_accum_load_data[(local_row*4+local_col)*48 +: 48] = {
                  {16{accum_load_data_q[
                    (accum_load_row_group_q*4+local_row)*64+63
                  ]}},
                  accum_load_data_q[
                    (accum_load_row_group_q*4+local_row)*64+32 +: 32
                  ]
                };
            end
          end
        end
      end
      TOPOLOGY_2X8: begin
        array_accum_control_context =
          {1'b0, accum_load_row_group_q, accum_load_pair_q[2]};
        for (integer local_row = 0; local_row < 2; local_row++) begin
          for (integer local_col = 0; local_col < 8; local_col++) begin
            if (local_col[2:1] == accum_load_pair_q[1:0] &&
                accum_load_row_group_q*2+local_row < logical_m_i &&
                {1'b0, accum_load_pair_q, local_col[0]} < logical_n_i) begin
              array_accum_load_mask[local_row*8+local_col] = 1'b1;
              if (local_col[0] == 1'b0)
                array_accum_load_data[(local_row*8+local_col)*48 +: 48] = {
                  {16{accum_load_data_q[
                    (accum_load_row_group_q*2+local_row)*64+31
                  ]}},
                  accum_load_data_q[
                    (accum_load_row_group_q*2+local_row)*64 +: 32
                  ]
                };
              else
                array_accum_load_data[(local_row*8+local_col)*48 +: 48] = {
                  {16{accum_load_data_q[
                    (accum_load_row_group_q*2+local_row)*64+63
                  ]}},
                  accum_load_data_q[
                    (accum_load_row_group_q*2+local_row)*64+32 +: 32
                  ]
                };
            end
          end
        end
      end
      TOPOLOGY_1X16: begin
        array_accum_control_context = {2'b00, accum_load_row_group_q};
        for (integer local_col = 0; local_col < 16; local_col++) begin
          if (local_col[3:1] == accum_load_pair_q &&
              {3'b000, accum_load_row_group_q} < logical_m_i &&
              local_col < logical_n_i) begin
            array_accum_load_mask[local_col] = 1'b1;
            if (local_col[0] == 1'b0)
              array_accum_load_data[local_col*48 +: 48] = {
                {16{accum_load_data_q[accum_load_row_group_q*64+31]}},
                accum_load_data_q[accum_load_row_group_q*64 +: 32]
              };
            else
              array_accum_load_data[local_col*48 +: 48] = {
                {16{accum_load_data_q[accum_load_row_group_q*64+63]}},
                accum_load_data_q[accum_load_row_group_q*64+32 +: 32]
              };
          end
        end
      end
      default: begin
        array_accum_control_context = 4'd0;
      end
    endcase

    case (topology_i)
      TOPOLOGY_4X4: begin
        for (integer local_row = 0; local_row < 4; local_row++) begin
          for (integer local_col = 0; local_col < 4; local_col++) begin
            array_pe_enable[local_row*4+local_col] =
              compute_a_group_i*4+local_row < logical_m_i &&
              compute_b_group_i*4+local_col < logical_n_i;
          end
        end
      end
      TOPOLOGY_2X8: begin
        for (integer local_row = 0; local_row < 2; local_row++) begin
          for (integer local_col = 0; local_col < 8; local_col++) begin
            array_pe_enable[local_row*8+local_col] =
              compute_a_group_i*2+local_row < logical_m_i &&
              compute_b_group_i*8+local_col < logical_n_i;
          end
        end
      end
      TOPOLOGY_1X16: begin
        for (integer local_col = 0; local_col < 16; local_col++) begin
          array_pe_enable[local_col] =
            {1'b0, compute_a_group_i} < logical_m_i &&
            local_col < logical_n_i;
        end
      end
      default: array_pe_enable = 16'd0;
    endcase

    if (uop_state_q != UOP_IDLE) begin
      array_config_valid = uop_state_q == UOP_CLEAR;
      array_config_topology = uop_mode_q == 2'd1 ?
        TOPOLOGY_ELEMENTWISE : TOPOLOGY_4X4;
      array_config_dtype = uop_dtype_q;
      array_config_w4a8 = 1'b0;
      array_config_w6a8 = 1'b0;
      array_operand_clear = uop_state_q == UOP_CLEAR;
      array_accum_clear = uop_state_q == UOP_CLEAR;
      array_accum_load_valid = 1'b0;
      array_a_valid = uop_state_q == UOP_LOAD;
      array_b_valid = uop_state_q == UOP_LOAD;
      array_a_roots = uop_a_roots;
      array_b_roots = uop_b_roots;
      array_step_valid = uop_state_q == UOP_ISSUE;
      array_step_context = 4'd0;
      array_a_group = 4'd0;
      array_b_group = 2'd0;
      array_a_advance = 1'b1;
      array_b_advance = 1'b1;
      if (uop_mode_q == 2'd1) begin
        array_pe_enable = uop_row_mask_q;
      end else begin
        array_pe_enable = 16'd0;
        for (integer row = 0; row < 4; row++) begin
          for (integer col = 0; col < 4; col++) begin
            array_pe_enable[row*4+col] =
              uop_row_mask_q[row] && uop_col_mask_q[col];
          end
        end
      end
      array_accum_read_context = 4'd0;
    end
  end

  assign operand_load_ready_o =
    uop_state_q == UOP_IDLE && !accum_load_active_q &&
    array_b_ready && (use_a_cache_i || array_a_ready);
  assign accum_load_ready_o =
    uop_state_q == UOP_IDLE && !accum_load_active_q;
  assign compute_step_ready_o =
    uop_state_q == UOP_IDLE && !accum_load_active_q && array_step_ready;
  assign output_prepare_done_o = output_prepare_i &&
    !(|result_capture_valid_q) && !array_pipeline_pending;
  assign compute_pipeline_pending_o = array_pipeline_pending;
  assign array_uop_ready_o =
    uop_state_q == UOP_IDLE && uop_request_supported &&
    !accum_clear_i && !accum_load_active_q && !output_prepare_i &&
    !compute_step_i && !operand_load_valid_i;
  assign array_uop_rsp_valid_o = uop_state_q == UOP_RESPONSE;

  /* The A-root cache is synchronous.  Track every cache read from issue
   * through its eventual A-FIFO pop.  A 64-bit response staging slot absorbs
   * the one cache return that can arrive while the two-entry array FIFO is
   * full.  The reservation therefore covers exactly three roots: the two
   * FIFO entries plus that staged/in-flight response.  This restores the
   * three-group prefetch needed to hide L1 response latency without relying
   * on controller request distance as a safety proof. */
  assign a_cache_ingress_push = use_a_cache_i && array_a_valid &&
    array_a_ready;
  /* Do not spend a pop credit combinationally.  The array FIFO's ready path
   * is intentionally cut, so a root popped this edge may not free its input
   * slot until the following edge.  Issuing a replacement read at count=3
   * could therefore return while the single response staging slot is still
   * occupied.  The registered count observes the pop one cycle later and
   * reopens issue without risking a second staging entry. */
  assign a_cache_read_ready_o = a_cache_reservation_count_q < 2'd3;

  always @* begin
    array_uop_rsp_low_o = '0;
    array_uop_rsp_high_o = '0;
    if (uop_mode_q == 2'd1) begin
      array_uop_rsp_low_o = array_accums;
    end else begin
      for (integer row = 0; row < 4; row++) begin
        array_uop_rsp_low_o[row*48 +: 48] =
          array_accums[(row*4)*48 +: 48];
        array_uop_rsp_high_o[row*48 +: 48] =
          array_accums[(row*4+1)*48 +: 48];
      end
    end
  end

  generate
    if (W4A8_ONLY) begin : g_w4a8_result_output
      always @* begin
        output_low_o = '0;
        output_high_o = '0;
        mqr4_partial_o = '0;
        for (integer row = 0; row < 16; row++) begin
          integer result_index;
          result_index = output_compact_row_i
            ? row*2 : row*16+output_pair_select_i*2;
          if (result_tile_q[result_index][32] == result_tile_q[result_index][31])
            output_low_o[row*32 +: 32] = result_tile_q[result_index][31:0];
          else if (result_tile_q[result_index][32])
            output_low_o[row*32 +: 32] = 32'h8000_0000;
          else
            output_low_o[row*32 +: 32] = 32'h7fff_ffff;
          if (result_tile_q[result_index+1][32] == result_tile_q[result_index+1][31])
            output_high_o[row*32 +: 32] = result_tile_q[result_index+1][31:0];
          else if (result_tile_q[result_index+1][32])
            output_high_o[row*32 +: 32] = 32'h8000_0000;
          else
            output_high_o[row*32 +: 32] = 32'h7fff_ffff;
          mqr4_partial_o[row*32 +: 32] = result_tile_q[row];
        end
      end
    end else begin : g_wide_result_output
      always @* begin
        output_low_o = '0;
        output_high_o = '0;
        mqr4_partial_o = '0;
        for (integer row = 0; row < 16; row++) begin
          integer result_index;
          result_index = output_compact_row_i
            ? row*2 : row*16+output_pair_select_i*2;
          if (result_tile_q[result_index][33])
            output_low_o[row*32 +: 32] = 32'h7fff_ffff;
          else if (result_tile_q[result_index][32])
            output_low_o[row*32 +: 32] = 32'h8000_0000;
          else
            output_low_o[row*32 +: 32] = result_tile_q[result_index][31:0];
          if (result_tile_q[result_index+1][33])
            output_high_o[row*32 +: 32] = 32'h7fff_ffff;
          else if (result_tile_q[result_index+1][32])
            output_high_o[row*32 +: 32] = 32'h8000_0000;
          else
            output_high_o[row*32 +: 32] = result_tile_q[result_index+1][31:0];
          mqr4_partial_o[row*32 +: 32] = result_tile_q[row][31:0];
        end
      end
    end
  endgenerate

  npu_reconfigurable_matrix_vector_array #(
    .W4A8_ONLY(W4A8_ONLY)
  ) u_array (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .config_valid_i(array_config_valid),
    .topology_i(array_config_topology),
    .dtype_i(array_config_dtype),
    .w4a8_i(array_config_w4a8),
    .w6a8_i(array_config_w6a8),
    .operand_clear_i(array_operand_clear),
    .a_valid_i(array_a_valid),
    .a_ready_o(array_a_ready),
    .a_empty_after_o(unused_a_empty_after),
    .b_valid_i(array_b_valid),
    .b_ready_o(array_b_ready),
    .b_empty_after_o(unused_b_empty_after),
    .a_root_operands_i(array_a_roots),
    .b_root_operands_i(array_b_roots),
    .accum_clear_i(array_accum_clear),
    .accum_load_valid_i(array_accum_load_valid),
    .accum_load_ready_o(array_accum_load_ready),
    .accum_control_context_i(array_accum_control_context),
    .accum_read_context_i(array_accum_read_context),
    .accum_load_mask_i(array_accum_load_mask),
    .accum_load_data_i(array_accum_load_data),
    .step_valid_i(array_step_valid),
    .step_ready_o(array_step_ready),
    .step_context_i(array_step_context),
    .a_group_i(array_a_group),
    .b_group_i(array_b_group),
    .a_advance_i(array_a_advance),
    .b_advance_i(array_b_advance),
    .pe_enable_i(array_pe_enable),
    .accums_o(array_accums),
    .physical_step_active_o(array_physical_step_active),
    .physical_active_pe_count_o(array_physical_active_pe_count),
    .pipeline_pending_o(array_pipeline_pending),
    .a_pop_o(a_cache_array_pop),
    .b_pop_o()
  );

  /* The cache RAM is synchronous.  The cycle after an accepted B-only
   * request, enqueue the matching A root independently of the B response.
   * The controller limits unconsumed cache reads to the array FIFO depth. */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      a_cache_read_pending_q <= 1'b0;
      a_cache_response_valid_q <= 1'b0;
      a_cache_response_data_q <= 64'd0;
      a_cache_reservation_count_q <= 2'd0;
    end else if (accum_clear_i) begin
      a_cache_read_pending_q <= 1'b0;
      a_cache_response_valid_q <= 1'b0;
      a_cache_reservation_count_q <= 2'd0;
    end else begin
      a_cache_read_pending_q <= a_cache_read_valid_i;
      case ({a_cache_read_valid_i, a_cache_array_pop})
        2'b10: a_cache_reservation_count_q <=
          a_cache_reservation_count_q + 1'b1;
        2'b01: a_cache_reservation_count_q <=
          a_cache_reservation_count_q - 1'b1;
        default: begin end
      endcase

      /* A staged root has priority at the array ingress.  If it drains on
       * the same edge that the synchronous cache returns another root, that
       * response replaces it in the staging slot.  With the three-credit
       * contract, a pending response can never need a second staging slot. */
      if (a_cache_response_valid_q) begin
        if (a_cache_ingress_push) begin
          if (a_cache_read_pending_q) begin
            a_cache_response_valid_q <= 1'b1;
            a_cache_response_data_q <= a_cache_read_data;
          end else begin
            a_cache_response_valid_q <= 1'b0;
          end
        end
      end else if (a_cache_read_pending_q && !a_cache_ingress_push) begin
        a_cache_response_valid_q <= 1'b1;
        a_cache_response_data_q <= a_cache_read_data;
      end
    end
  end

`ifndef SYNTHESIS
  always @(posedge clk_i) begin
    if (a_cache_read_valid_i && !a_cache_read_ready_o)
      $fatal(1, "Direct A-cache read issued without an A-ingress credit");
    if (a_cache_response_valid_q && a_cache_read_pending_q &&
        !a_cache_ingress_push)
      $fatal(1, "Direct A-cache response staging slot overflowed");
  end
`endif

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      accum_load_active_q <= 1'b0;
      accum_load_row_group_q <= 2'd0;
      accum_load_pair_q <= 3'd0;
      accum_load_data_q <= '0;
    end else begin
      if (accum_load_valid_i && accum_load_ready_o) begin
        accum_load_active_q <= 1'b1;
        accum_load_row_group_q <= 2'd0;
        accum_load_pair_q <= accum_load_pair_i;
        accum_load_data_q <= accum_load_data_i;
      end else if (accum_load_active_q && array_accum_load_ready) begin
        if (accum_load_row_group_q == accum_load_last_a_group)
          accum_load_active_q <= 1'b0;
        else
          accum_load_row_group_q <= accum_load_row_group_q + 1'b1;
      end
      if (accum_clear_i)
        accum_load_active_q <= 1'b0;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      result_capture_valid_q <= 5'b00000;
      result_capture_context_q[0] <= 4'd0;
      result_capture_context_q[1] <= 4'd0;
      result_capture_context_q[2] <= 4'd0;
      result_capture_context_q[3] <= 4'd0;
      result_capture_context_q[4] <= 4'd0;
      result_capture_a_group_q[0] <= 4'd0;
      result_capture_a_group_q[1] <= 4'd0;
      result_capture_a_group_q[2] <= 4'd0;
      result_capture_a_group_q[3] <= 4'd0;
      result_capture_a_group_q[4] <= 4'd0;
      result_capture_b_group_q[0] <= 2'd0;
      result_capture_b_group_q[1] <= 2'd0;
      result_capture_b_group_q[2] <= 2'd0;
      result_capture_b_group_q[3] <= 2'd0;
      result_capture_b_group_q[4] <= 2'd0;
    end else begin
      result_capture_valid_q[0] <=
        direct_step_accept && compute_capture_result_i;
      result_capture_valid_q[1] <= result_capture_valid_q[0];
      result_capture_valid_q[2] <= result_capture_valid_q[1];
      result_capture_valid_q[3] <= result_capture_valid_q[2];
      result_capture_valid_q[4] <= result_capture_valid_q[3];
      if (direct_step_accept && compute_capture_result_i) begin
        result_capture_context_q[0] <= compute_context_i;
        result_capture_a_group_q[0] <= compute_a_group_i;
        result_capture_b_group_q[0] <= compute_b_group_i;
      end
      if (result_capture_valid_q[0]) begin
        result_capture_context_q[1] <= result_capture_context_q[0];
        result_capture_a_group_q[1] <= result_capture_a_group_q[0];
        result_capture_b_group_q[1] <= result_capture_b_group_q[0];
      end
      if (result_capture_valid_q[1]) begin
        result_capture_context_q[2] <= result_capture_context_q[1];
        result_capture_a_group_q[2] <= result_capture_a_group_q[1];
        result_capture_b_group_q[2] <= result_capture_b_group_q[1];
      end
      if (result_capture_valid_q[2]) begin
        result_capture_context_q[3] <= result_capture_context_q[2];
        result_capture_a_group_q[3] <= result_capture_a_group_q[2];
        result_capture_b_group_q[3] <= result_capture_b_group_q[2];
      end
      if (result_capture_valid_q[3]) begin
        result_capture_context_q[4] <= result_capture_context_q[3];
        result_capture_a_group_q[4] <= result_capture_a_group_q[3];
        result_capture_b_group_q[4] <= result_capture_b_group_q[3];
      end
      if (accum_clear_i)
        result_capture_valid_q <= 5'b00000;
    end
  end

  // Each tile slot has a fixed source lane in each topology. Decode the
  // destination group once per slot rather than describing sixteen writes
  // through independent variable indices into the full tile register array.
  generate
    for (genvar r = 0; r < 16; r++) begin : g_result_row
      for (genvar c = 0; c < 16; c++) begin : g_result_col
        wire write_4x4 = topology_i == TOPOLOGY_4X4 &&
          result_capture_a_group_q[4] == (r / 4) &&
          result_capture_b_group_q[4] == (c / 4);
        wire write_2x8 = topology_i == TOPOLOGY_2X8 &&
          result_capture_a_group_q[4] == (r / 2) &&
          result_capture_b_group_q[4] == (c / 8);
        wire write_1x16 = topology_i == TOPOLOGY_1X16 &&
          result_capture_a_group_q[4] == r;
        always_ff @(posedge clk_i or negedge reset_n) begin
          if (!reset_n)
            result_tile_q[r*16+c] <= '0;
          else if (result_capture_valid_q[4]) begin
            if (write_4x4)
              result_tile_q[r*16+c] <= captured_result[((r%4)*4+c%4)*RESULT_BITS +: RESULT_BITS];
            else if (write_2x8)
              result_tile_q[r*16+c] <= captured_result[((r%2)*8+c%8)*RESULT_BITS +: RESULT_BITS];
            else if (write_1x16)
              result_tile_q[r*16+c] <= captured_result[c*RESULT_BITS +: RESULT_BITS];
          end
        end
      end
    end
  endgenerate

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      uop_state_q <= UOP_IDLE;
      uop_mode_q <= 2'd0;
      uop_dtype_q <= NPU_DTYPE_INT8;
      uop_row_mask_q <= 16'd0;
      uop_col_mask_q <= 16'd0;
      uop_row_operands_q <= '0;
      uop_col_operands_q <= '0;
    end else begin
      case (uop_state_q)
        UOP_IDLE: begin
          if (uop_accept) begin
            uop_mode_q <= array_uop_mode_i;
            uop_dtype_q <= array_uop_dtype_i;
            uop_row_mask_q <= array_uop_row_mask_i;
            uop_col_mask_q <= array_uop_col_mask_i;
            uop_row_operands_q <= array_uop_row_operands_i;
            uop_col_operands_q <= array_uop_col_operands_i;
            uop_state_q <= UOP_CLEAR;
          end
        end
        UOP_CLEAR:
          uop_state_q <= UOP_LOAD;
        UOP_LOAD: begin
          if (array_a_ready && array_b_ready)
            uop_state_q <= UOP_ISSUE;
        end
        UOP_ISSUE: begin
          if (array_step_ready)
            uop_state_q <= UOP_DRAIN;
        end
        UOP_DRAIN: begin
          if (!array_pipeline_pending)
            uop_state_q <= UOP_RESPONSE;
        end
        UOP_RESPONSE:
          uop_state_q <= UOP_IDLE;
        default:
          uop_state_q <= UOP_IDLE;
      endcase
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      compute_window_cycles_o <= 64'd0;
      active_step_cycles_o <= 64'd0;
      active_pe_slots_o <= 64'd0;
      available_pe_slots_o <= 64'd0;
    end else if (perf_clear_i) begin
      compute_window_cycles_o <= 64'd0;
      active_step_cycles_o <= 64'd0;
      active_pe_slots_o <= 64'd0;
      available_pe_slots_o <= 64'd0;
    end else if (compute_step_i || array_physical_step_active) begin
      compute_window_cycles_o <= compute_window_cycles_o + 1'b1;
      available_pe_slots_o <= available_pe_slots_o + 64'd4;
      if (direct_step_accept) begin
        active_step_cycles_o <= active_step_cycles_o + 1'b1;
      end
      if (array_physical_step_active)
        active_pe_slots_o <= active_pe_slots_o +
          {59'd0, array_physical_active_pe_count};
    end
  end

  wire unused_output_shift = ^{
    output_shift_i, unused_a_empty_after, unused_b_empty_after
  };

endmodule
