/*
 * Control path for the direct 16x16 array.
 *
 * The array reads a complete operand panel through the L1 panel port.  An
 * W4A8 panel has 16 A words and 8 packed B words; an INT8 panel has 16 A words and
 * 8 B words; an INT16 panel has 16 A words and 4 B words.  Each word is
 * 64 bit.  The next panel is requested while the
 * current panel is consumed by the PE array. A missing next response returns
 * the controller to PANEL_WAIT; each accepted panel is computed exactly once.
 * With 1R1W banks, general tiles gather A and B in two read phases.  A
 * decode-row W4A8 tile first caches its compact A stream, then each
 * panel request uses one B-only phase.  Result pairs use the same panel port,
 * writing one 64-bit word for every output row in parallel.
 */
module npu_matrix_direct_array_controller #(
  parameter bit W4A8_ONLY = 1'b0,
  parameter bit MQR1_REQUANT_ENABLE = 1'b1
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          task_supported_o,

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
  input  logic [2:0]    l1_rsp_status_i,

  output logic          panel_req_valid_o,
  input  logic          panel_req_ready_i,
  output logic          panel_req_write_o,
  output logic          panel_req_b_only_o,
  output logic          panel_req_compact_a_o,
  output logic [1:0]    panel_req_dtype_o,
  output logic [19:0]   panel_req_a_base_o,
  output logic [19:0]   panel_req_b_base_o,
  output logic [19:0]   panel_req_c_base_o,
  output logic [14:0]   panel_req_group_o,
  output logic [2:0]    panel_req_pair_o,
  output logic [16*64-1:0] panel_req_wdata_o,
  input  logic          panel_rsp_valid_i,
  output logic          panel_rsp_ready_o,
  input  logic [32*64-1:0] panel_rsp_rdata_i,
  input  logic [2:0]    panel_rsp_status_i,

  output logic          accum_clear_o,
  output logic          accum_restart_o,
  output logic          accum_load_valid_o,
  input  logic          accum_load_ready_i,
  output logic [2:0]    accum_load_pair_o,
  output logic [16*64-1:0] accum_load_data_o,
  output logic          compute_step_o,
  input  logic          compute_step_ready_i,
  output logic [3:0]    compute_context_o,
  output logic [3:0]    compute_a_group_o,
  output logic [1:0]    compute_b_group_o,
  output logic          compute_last_context_o,
  output logic          compute_capture_result_o,
  output logic          output_shift_o,
  output logic [2:0]    output_pair_select_o,
  output logic          output_compact_row_o,
  output logic          output_prepare_o,
  input  logic          output_prepare_done_i,
  output logic [1:0]    dtype_o,
  output logic          w4a8_o,
  output logic          w6a8_o,
  output logic [1:0]    topology_o,
  output logic [4:0]    logical_m_o,
  output logic [4:0]    logical_n_o,
  output logic          compact_a_o,
  output logic          operand_load_valid_o,
  input  logic          operand_load_ready_i,
  output logic [32*64-1:0] operand_panel_data_o,
  output logic          a_cache_write_valid_o,
  output logic [8:0]    a_cache_write_index_o,
  output logic [63:0]   a_cache_write_data_o,
  output logic          a_cache_read_valid_o,
  output logic [8:0]    a_cache_read_index_o,
  /* A cached-A panel request reserves a synchronous-RAM response for the
   * array's A ingress one cycle later.  This credit is owned by the
   * datapath (two FIFO entries plus one response staging slot), not inferred
   * from B-panel request distance. */
  input  logic          a_cache_read_ready_i,
  output logic          use_a_cache_o,
  input  logic          compute_pipeline_pending_i,
  input  logic [16*32-1:0] output_low_i,
  input  logic [16*32-1:0] output_high_i
);

  import npu_engine_pkg::*;

  typedef enum logic [4:0] {
    ST_IDLE,
    ST_VALIDATE,
    ST_VALIDATE_AWQ,
    ST_PARAM_REQ0,
    ST_PARAM_WAIT0,
    ST_PARAM_REQ1,
    ST_PARAM_WAIT1,
    ST_PARAM_CHECK,
    ST_TILE_SETUP,
    ST_ACCUM_LOAD,
    ST_A_CACHE_REQ,
    ST_PANEL_PRIME,
    ST_PANEL_WAIT,
    ST_COMPUTE,
    ST_COMPUTE_DRAIN,
    ST_OUT_PREP,
    ST_OUT_STORE,
    ST_OUT_WAIT,
    ST_QUANT_ISSUE,
    ST_QUANT_DRAIN,
    ST_QUANT_STORE,
    ST_QUANT_WAIT,
    ST_BLOCK_CLEAR,
    ST_DONE
  } state_t;

  state_t state_q;
  logic incoming_base_valid_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;

  logic [1:0] dtype_q;
  logic w4a8_q;
  logic w6a8_q;
  logic [1:0] topology_q;
  logic [4:0] logical_m_q;
  logic [4:0] logical_n_q;
  logic accumulate_c_q;
  logic compact_a_q;
  logic compact_c_q;
  logic q4_block_partials_q;
  logic q6_block_partials_q;
  logic awq_grouped_requant_q;
  logic compact_requant_q;
  logic ultra_compact_requant_q;
  logic [5:0] awq_group_index_q;
  logic [5:0] awq_group_count_q;
  logic requant_enable_q;
  logic [19:0] requant_addr_q;
  logic [12:0] logical_k_q;
  logic [511:0] requant_header_q;
  logic [63:0] requant_entry_q [0:15];
  logic signed [31:0] activation_sum_q [0:15];
  logic signed [31:0] prior_result_q [0:15];
  logic [2:0] quant_issue_pair_q;
  logic quant_issue_half_q;
  logic [3:0] quant_response_count_q;
  logic [2:0] quant_chunk_q;
  /* While the final vector of an AWQ group drains through the registered
   * epilogue, its profile entries have already been captured by the
   * pipeline.  Use that otherwise idle panel interval to fetch the next
   * static profile.  Two beats are required by MQR1, one by MQR2/MQR3. */
  logic [1:0] quant_profile_prefetch_request_count_q;
  logic [1:0] quant_profile_prefetch_response_count_q;
  logic quant_results_complete_q;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [16*64-1:0] quant_chunk_data_q;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [7:0] compact_a_group_bytes_q;
  logic [14:0] group_count_q;
  logic [14:0] request_group_q;
  logic [14:0] compute_group_q;
  logic [3:0] spatial_context_q;
  logic [3:0] spatial_a_group_q;
  logic [1:0] spatial_b_group_q;
  logic [3:0] last_a_group_q;
  logic [1:0] last_b_group_q;
  logic [19:0] a_tile_base_q;
  logic [19:0] a_panel_addr_q;
  logic [19:0] b_tile_base_q;
  logic [19:0] c_tile_base_q;
  logic [2:0] output_pair_q;
  logic [3:0] output_response_count_q;
  logic [3:0] accum_request_count_q;
  logic [3:0] accum_response_count_q;
  logic [9:0] a_cache_request_count_q;
  logic [9:0] a_cache_response_count_q;
  logic [6:0] partial_block_q;

  localparam logic [1:0] TOPOLOGY_4X4 = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8 = 2'd1;
  localparam logic [1:0] TOPOLOGY_1X16 = 2'd2;

  wire [31:0] incoming_m = desc_i[16'h40 * 8 +: 32];
  wire [31:0] incoming_n = desc_i[16'h44 * 8 +: 32];
  wire [31:0] incoming_k = desc_i[16'h48 * 8 +: 32];
  wire [1:0] incoming_a_dtype = desc_i[448 +: 2];
  wire [1:0] incoming_b_dtype = desc_i[450 +: 2];
  wire incoming_w4a8 = incoming_a_dtype == NPU_DTYPE_INT8 &&
                       incoming_b_dtype == NPU_DTYPE_INT4;
  wire incoming_accumulate_c = desc_i[16'h5c * 8 + 6];
  wire incoming_compact_a = desc_i[16'h5c * 8 + 8];
  wire incoming_compact_c = desc_i[16'h5c * 8 + 9];
  wire incoming_q4_block_partials = desc_i[16'h5c * 8 + 10];
  wire incoming_q6_block_partials = desc_i[16'h5c * 8 + 11];
  wire incoming_awq_grouped_requant = desc_i[16'h5c * 8 + 12];
  wire incoming_compact_requant = desc_i[16'h5c * 8 + 13];
  wire incoming_ultra_compact_requant = desc_i[16'h5c * 8 + 14];
  wire incoming_requant_enable = desc_i[16'h5c * 8 + 5];
  wire [19:0] incoming_requant_addr = desc_i[384 +: 20];
  wire incoming_w6a8 = incoming_a_dtype == NPU_DTYPE_INT8 &&
                       incoming_b_dtype == NPU_DTYPE_INT8 &&
                       incoming_q6_block_partials;
  logic [14:0] incoming_group_count;
  logic [1:0] incoming_topology;
  logic [3:0] incoming_last_a_group;
  logic [1:0] incoming_last_b_group;

  function automatic logic signed [31:0] sum_int8_word(
    input logic [63:0] value
  );
    logic signed [31:0] total;
    begin
      total = 32'sd0;
      for (integer byte_index = 0; byte_index < 8; byte_index++)
        total = total +
          {{24{value[byte_index*8+7]}}, value[byte_index*8 +: 8]};
      return total;
    end
  endfunction
  always @* begin
    case (incoming_a_dtype)
      NPU_DTYPE_INT8:
        incoming_group_count = incoming_w4a8
          ? 15'((incoming_k + 32'd7) >> 3)
          : 15'((incoming_k + 32'd3) >> 2);
      default:
        incoming_group_count = incoming_k[14:0];
    endcase
    if (incoming_m == 32'd1) begin
      incoming_topology = TOPOLOGY_1X16;
      incoming_last_a_group = 4'd0;
      incoming_last_b_group = 2'd0;
    end else if (incoming_m == 32'd2) begin
      incoming_topology = TOPOLOGY_2X8;
      incoming_last_a_group = 4'd0;
      incoming_last_b_group = 2'((incoming_n - 1'b1) >> 3);
    end else begin
      incoming_topology = TOPOLOGY_4X4;
      incoming_last_a_group = 4'((incoming_m - 1'b1) >> 2);
      incoming_last_b_group = 2'((incoming_n - 1'b1) >> 2);
    end
  end
  /*
   * All Matrix tasks originate in npu_inline_desc_decode.  Its DIRECT_GEMM
   * branch checks opcode, data types, dimensions, alignment, reserved bits
   * and address references before a task reaches the scheduler.  Repeating
   * that complete check against a 2048-bit dispatch descriptor here made a
   * large combinational cone that is not on the execution data path.  This
   * controller therefore uses the decoder's valid-task contract and only
   * classifies the already-decoded direct opcode.
   */
  wire incoming_direct_opcode = opcode_i == NPU_MATRIX_DIRECT_GEMM;
  wire incoming_same_dtype = incoming_a_dtype == incoming_b_dtype &&
    (incoming_a_dtype == NPU_DTYPE_INT8 ||
     incoming_a_dtype == NPU_DTYPE_INT16);
  wire incoming_dtype_supported = incoming_same_dtype || incoming_w4a8 ||
    incoming_w6a8;
  wire incoming_k_supported = incoming_w4a8 ? incoming_k <= 32'd4864
    : (incoming_w6a8 ? incoming_k <= 32'd2048 : 1'b1);
  wire incoming_awq_grouped_shape_valid =
    !incoming_awq_grouped_requant ||
    (incoming_w4a8 && incoming_m == 32'd1 && incoming_compact_c &&
     incoming_requant_enable && !incoming_q4_block_partials &&
     !incoming_q6_block_partials && incoming_k >= 32'd256 &&
     incoming_k <= 32'd4864 && incoming_k[6:0] == 7'd0);
  wire incoming_dimensions_supported =
    incoming_m >= 32'd1 && incoming_m <= 32'd16 &&
    incoming_n >= 32'd1 && incoming_n <= 32'd16 && incoming_k != 32'd0;
  wire incoming_base_valid = incoming_direct_opcode &&
    incoming_dtype_supported && incoming_dimensions_supported &&
    incoming_k_supported &&
    (!incoming_requant_enable || MQR1_REQUANT_ENABLE) &&
    incoming_awq_grouped_shape_valid &&
    (!incoming_compact_c || incoming_m == 32'd1) &&
    (!incoming_q4_block_partials ||
     (incoming_w4a8 && incoming_m == 32'd1 && incoming_compact_c &&
      !incoming_accumulate_c)) &&
    (!incoming_q6_block_partials ||
     (incoming_w6a8 && !incoming_w4a8 && incoming_m == 32'd1 &&
      incoming_compact_c && !incoming_accumulate_c &&
      !incoming_q4_block_partials)) &&
    (!incoming_requant_enable ||
     (incoming_w4a8 && incoming_m == 32'd1 &&
      incoming_compact_c &&
      !incoming_q4_block_partials && !incoming_q6_block_partials &&
      incoming_requant_addr[2:0] == 3'd0)) &&
    (!incoming_compact_requant ||
     (incoming_w4a8 && incoming_requant_enable)) &&
    (!incoming_ultra_compact_requant || incoming_compact_requant);

  /* The AWQ profile range check is deliberately performed from registered
   * fields in its own validation cycle.  The three legal strides are powers
   * of two or their sum, so no general multiplier belongs in this control
   * path. */
  wire [19:0] awq_group_offset = ultra_compact_requant_q
    ? ({14'd0, awq_group_count_q - 1'b1} << 6)
    : compact_requant_q
      ? ({14'd0, awq_group_count_q - 1'b1} << 7)
      : (({14'd0, awq_group_count_q - 1'b1} << 7) +
         ({14'd0, awq_group_count_q - 1'b1} << 6));
  wire [20:0] awq_profile_end =
    {1'b0, requant_addr_q} + {1'b0, awq_group_offset};
  wire [20:0] awq_profile_limit = ultra_compact_requant_q
    ? 21'h0f_ffc0 : compact_requant_q ? 21'h0f_ff80 : 21'h0f_ff40;
  wire awq_profile_range_valid = awq_profile_end <= awq_profile_limit;

  wire request_more_panel = request_group_q < group_count_q;
  /* M=1 exposes one complete sixteen-column row.  The existing 32-lane
   * epilogue can consume that row in one issue instead of spending eight
   * issues on the otherwise idle row lanes. */
  wire compact_row_requant = requant_enable_q &&
    topology_q == TOPOLOGY_1X16;
  wire awq_group_intermediate = awq_grouped_requant_q &&
    awq_group_index_q + 1'b1 < awq_group_count_q;
  wire [19:0] awq_profile_record_bytes = ultra_compact_requant_q ? 20'd64 :
    compact_requant_q ? 20'd128 : 20'd192;
  wire [1:0] quant_profile_prefetch_beats = compact_requant_q ? 2'd1 :
    2'd2;
  wire quant_profile_prefetch_active = awq_group_intermediate &&
    state_q == ST_QUANT_DRAIN;
  wire quant_profile_prefetch_complete =
    quant_profile_prefetch_request_count_q >= quant_profile_prefetch_beats &&
    quant_profile_prefetch_response_count_q >= quant_profile_prefetch_beats;
  wire panel_response_error = panel_rsp_status_i != 3'd0;
  wire [1:0] requant_output_dtype = compact_requant_q
    ? requant_entry_q[0][39:38] : requant_header_q[33:32];
  wire requant_per_output = compact_requant_q ? 1'b1 : requant_header_q[34];
  wire signed [31:0] requant_input_zero_point = compact_requant_q
    ? 32'sd0 : requant_header_q[95:64];
  wire signed [31:0] requant_output_zero_point = compact_requant_q
    ? 32'sd0 : requant_header_q[127:96];
  wire signed [31:0] requant_activation_min = compact_requant_q
    ? (requant_output_dtype == NPU_DTYPE_INT4 ? -32'sd8 :
       requant_output_dtype == NPU_DTYPE_INT8 ? -32'sd128 :
       requant_output_dtype == NPU_DTYPE_INT16 ? -32'sd32768 :
       32'sh8000_0000)
    : requant_header_q[159:128];
  wire signed [31:0] requant_activation_max = compact_requant_q
    ? (requant_output_dtype == NPU_DTYPE_INT4 ? 32'sd7 :
       requant_output_dtype == NPU_DTYPE_INT8 ? 32'sd127 :
       requant_output_dtype == NPU_DTYPE_INT16 ? 32'sd32767 :
       32'sh7fff_ffff)
    : requant_header_q[191:160];
  wire [31:0] requant_group_size = compact_requant_q
    ? {19'd0, logical_k_q} : requant_header_q[223:192];
  wire [31:0] requant_entry_count = compact_requant_q
    ? 32'd16 : requant_header_q[255:224];
  logic requant_params_valid;
  logic signed [32*32-1:0] quant_accumulator;
  logic signed [32*32-1:0] quant_activation_sum;
  logic signed [32*16-1:0] quant_weight_sum;
  logic signed [32*8-1:0] quant_weight_zero_point;
  logic signed [32*32-1:0] quant_prior_result;
  logic [32*32-1:0] quant_multiplier;
  logic [32*6-1:0] quant_shift;
  logic quant_input_valid;
  logic quant_output_valid;
  logic signed [32*32-1:0] quant_result;
  logic [2:0] quant_pairs_per_chunk_minus1;
  logic [2:0] quant_chunk_count_minus1;
  logic [2:0] quant_output_pair;

  always @* begin
    requant_params_valid =
      (compact_requant_q ||
       (requant_header_q[31:0] == 32'h3152_514d &&
        requant_header_q[63:35] == 29'd0 &&
        requant_header_q[511:288] == 224'd0 &&
        requant_header_q[287:256] == 32'd64)) &&
      requant_group_size == {19'd0, logical_k_q} &&
      ((requant_entry_count == 32'd1 && !requant_per_output) ||
       (requant_entry_count == 32'd16 && requant_per_output)) &&
      requant_input_zero_point[31:8] ==
        {24{requant_input_zero_point[7]}} &&
      (!W4A8_ONLY || requant_input_zero_point == 32'sd0) &&
      $signed(requant_activation_min) <= $signed(requant_activation_max);
    unique case (requant_output_dtype)
      NPU_DTYPE_INT4:
        if ($signed(requant_output_zero_point) < -32'sd8 ||
            $signed(requant_output_zero_point) > 32'sd7 ||
            $signed(requant_activation_min) < -32'sd8 ||
            $signed(requant_activation_max) > 32'sd7)
          requant_params_valid = 1'b0;
      NPU_DTYPE_INT8:
        if ($signed(requant_output_zero_point) < -32'sd128 ||
            $signed(requant_output_zero_point) > 32'sd127 ||
            $signed(requant_activation_min) < -32'sd128 ||
            $signed(requant_activation_max) > 32'sd127)
          requant_params_valid = 1'b0;
      NPU_DTYPE_INT16:
        if ($signed(requant_output_zero_point) < -32'sd32768 ||
            $signed(requant_output_zero_point) > 32'sd32767 ||
            $signed(requant_activation_min) < -32'sd32768 ||
            $signed(requant_activation_max) > 32'sd32767)
          requant_params_valid = 1'b0;
      NPU_DTYPE_INT32: begin end
      default: requant_params_valid = 1'b0;
    endcase
    for (integer entry_index = 0; entry_index < 16; entry_index++) begin
      if (entry_index < requant_entry_count &&
          (requant_entry_q[entry_index][31:0] == 32'd0 ||
           requant_entry_q[entry_index][31] ||
           requant_entry_q[entry_index][37:32] == 6'd0 ||
           (compact_requant_q
             ? ((!ultra_compact_requant_q &&
                 requant_entry_q[entry_index][47:44] != 4'ha) ||
                requant_entry_q[entry_index][39:38] != requant_output_dtype)
             : (requant_entry_q[entry_index][39:38] != 2'd0 ||
                requant_entry_q[entry_index][47:44] !=
                  {4{requant_entry_q[entry_index][43]}}))))
        requant_params_valid = 1'b0;
    end
  end

  always @* begin
    quant_accumulator = '0;
    quant_activation_sum = '0;
    quant_weight_sum = '0;
    quant_weight_zero_point = '0;
    quant_prior_result = '0;
    quant_multiplier = '0;
    quant_shift = '0;
    for (integer lane = 0; lane < 32; lane++) begin
      if (compact_row_requant) begin
        if (lane < (W4A8_ONLY ? 8 : 16)) begin
          if (W4A8_ONLY) begin
            quant_accumulator[lane*32 +: 32] = lane[0]
              ? output_high_i[((lane + (quant_issue_half_q ? 8 : 0))/2)*32 +: 32]
              : output_low_i[((lane + (quant_issue_half_q ? 8 : 0))/2)*32 +: 32];
            quant_prior_result[lane*32 +: 32] =
              prior_result_q[lane + (quant_issue_half_q ? 8 : 0)];
            if (requant_per_output) begin
              quant_multiplier[lane*32 +: 32] =
                requant_entry_q[lane + (quant_issue_half_q ? 8 : 0)][31:0];
              quant_shift[lane*6 +: 6] =
                requant_entry_q[lane + (quant_issue_half_q ? 8 : 0)][37:32];
              quant_weight_zero_point[lane*8 +: 8] = compact_requant_q
                ? {{4{requant_entry_q[lane + (quant_issue_half_q ? 8 : 0)][43]}},
                   requant_entry_q[lane + (quant_issue_half_q ? 8 : 0)][43:40]}
                : requant_entry_q[lane + (quant_issue_half_q ? 8 : 0)][47:40];
              quant_weight_sum[lane*16 +: 16] =
                requant_entry_q[lane + (quant_issue_half_q ? 8 : 0)][63:48];
            end else begin
              quant_multiplier[lane*32 +: 32] = requant_entry_q[0][31:0];
              quant_shift[lane*6 +: 6] = requant_entry_q[0][37:32];
              quant_weight_zero_point[lane*8 +: 8] = compact_requant_q
                ? {{4{requant_entry_q[0][43]}}, requant_entry_q[0][43:40]}
                : requant_entry_q[0][47:40];
              quant_weight_sum[lane*16 +: 16] = requant_entry_q[0][63:48];
            end
          end else begin
            quant_accumulator[lane*32 +: 32] = lane[0]
              ? output_high_i[(lane/2)*32 +: 32]
              : output_low_i[(lane/2)*32 +: 32];
            quant_activation_sum[lane*32 +: 32] = activation_sum_q[0];
            quant_prior_result[lane*32 +: 32] = prior_result_q[lane];
            if (requant_per_output) begin
              quant_multiplier[lane*32 +: 32] = requant_entry_q[lane][31:0];
              quant_shift[lane*6 +: 6] = requant_entry_q[lane][37:32];
              quant_weight_zero_point[lane*8 +: 8] = compact_requant_q
                ? {{4{requant_entry_q[lane][43]}}, requant_entry_q[lane][43:40]}
                : requant_entry_q[lane][47:40];
              quant_weight_sum[lane*16 +: 16] = requant_entry_q[lane][63:48];
            end else begin
              quant_multiplier[lane*32 +: 32] = requant_entry_q[0][31:0];
              quant_shift[lane*6 +: 6] = requant_entry_q[0][37:32];
              quant_weight_zero_point[lane*8 +: 8] = compact_requant_q
                ? {{4{requant_entry_q[0][43]}}, requant_entry_q[0][43:40]}
                : requant_entry_q[0][47:40];
              quant_weight_sum[lane*16 +: 16] = requant_entry_q[0][63:48];
            end
          end
          quant_activation_sum[lane*32 +: 32] = activation_sum_q[0];
        end
      end else begin
        quant_accumulator[lane*32 +: 32] = lane[0]
          ? output_high_i[(lane/2)*32 +: 32]
          : output_low_i[(lane/2)*32 +: 32];
        quant_activation_sum[lane*32 +: 32] =
          activation_sum_q[lane/2];
        quant_prior_result[lane*32 +: 32] = lane/2 == 0
          ? prior_result_q[quant_issue_pair_q*2 + {2'd0, lane[0]}] : 32'd0;
        if (requant_per_output) begin
          quant_multiplier[lane*32 +: 32] =
            requant_entry_q[quant_issue_pair_q*2 + {2'd0, lane[0]}][31:0];
          quant_shift[lane*6 +: 6] =
            requant_entry_q[quant_issue_pair_q*2 + {2'd0, lane[0]}][37:32];
          quant_weight_zero_point[lane*8 +: 8] = compact_requant_q
            ? {{4{requant_entry_q[quant_issue_pair_q*2 +
                  {2'd0, lane[0]}][43]}},
               requant_entry_q[quant_issue_pair_q*2 +
                  {2'd0, lane[0]}][43:40]}
            : requant_entry_q[quant_issue_pair_q*2 +
                  {2'd0, lane[0]}][47:40];
          quant_weight_sum[lane*16 +: 16] =
            requant_entry_q[quant_issue_pair_q*2 + {2'd0, lane[0]}][63:48];
        end else begin
          quant_multiplier[lane*32 +: 32] = requant_entry_q[0][31:0];
          quant_shift[lane*6 +: 6] = requant_entry_q[0][37:32];
          quant_weight_zero_point[lane*8 +: 8] = compact_requant_q
            ? {{4{requant_entry_q[0][43]}}, requant_entry_q[0][43:40]}
            : requant_entry_q[0][47:40];
          quant_weight_sum[lane*16 +: 16] = requant_entry_q[0][63:48];
        end
      end
    end
    unique case (requant_output_dtype)
      NPU_DTYPE_INT4: begin
        quant_pairs_per_chunk_minus1 = 3'd7;
        quant_chunk_count_minus1 = 3'd0;
        quant_output_pair = quant_response_count_q[2:0];
      end
      NPU_DTYPE_INT8: begin
        quant_pairs_per_chunk_minus1 = 3'd3;
        quant_chunk_count_minus1 = 3'd1;
        quant_output_pair = {quant_chunk_q[0], 2'b00} +
          quant_response_count_q[2:0];
      end
      NPU_DTYPE_INT16: begin
        quant_pairs_per_chunk_minus1 = 3'd1;
        quant_chunk_count_minus1 = 3'd3;
        quant_output_pair = {quant_chunk_q[1:0], 1'b0} +
          quant_response_count_q[2:0];
      end
      default: begin
        quant_pairs_per_chunk_minus1 = 3'd0;
        quant_chunk_count_minus1 = 3'd7;
        quant_output_pair = quant_chunk_q;
      end
    endcase
    /* Intermediate AWQ groups never write a packed output chunk.  They only
     * feed the sixteen column partials back into prior_result_q.  Treat all
     * eight output pairs as one internal chunk so the fully pipelined MQR1
     * datapath accepts one pair per cycle, then drains once.  The ordinary
     * dtype-dependent chunking remains unchanged for the final L1 write. */
    if (awq_group_intermediate) begin
      quant_pairs_per_chunk_minus1 = 3'd7;
      quant_chunk_count_minus1 = 3'd0;
      quant_output_pair = quant_response_count_q[2:0];
    end
    if (compact_row_requant) begin
      quant_pairs_per_chunk_minus1 = 3'd0;
      quant_output_pair = 3'd0;
    end
  end

  assign quant_input_valid = state_q == ST_QUANT_ISSUE;

  /* Requant descriptors accepted by incoming_base_valid are M=1 compact-C
   * rows. Their complete output vector is exactly 16 columns. */
  if (!MQR1_REQUANT_ENABLE) begin : g_no_mqr1_requant
    assign quant_output_valid = 1'b0;
    assign quant_result = '0;
  end else if (W4A8_ONLY) begin : g_requant_result_zero_extend
    npu_matrix_requant_pipeline #(
      .LANES(8), .ACTIVATION_SUM_BITS(21),
      .ASSUME_ZERO_INPUT_ZERO_POINT(1'b1),
      .ASSUME_Q31_LOW7_ZERO(1'b1)
    ) u_requant_pipeline (
      .clk_i(clk_i), .reset_n(reset_n), .flush_i(state_q == ST_IDLE),
      .valid_i(quant_input_valid),
      .accumulator_i(quant_accumulator[8*32-1:0]),
      .activation_sum_i(quant_activation_sum[8*32-1:0]),
      .weight_sum_i(quant_weight_sum[8*16-1:0]),
      .weight_zero_point_i(quant_weight_zero_point[8*8-1:0]),
      .prior_result_i(quant_prior_result[8*32-1:0]),
      .multiplier_i(quant_multiplier[8*32-1:0]),
      .shift_i(quant_shift[8*6-1:0]),
      .input_zero_point_i(requant_input_zero_point),
      .group_size_i(logical_k_q),
      .output_zero_point_i(requant_output_zero_point),
      .activation_min_i(requant_activation_min),
      .activation_max_i(requant_activation_max),
      .valid_o(quant_output_valid),
      .result_o(quant_result[8*32-1:0])
    );
    assign quant_result[32*32-1:8*32] = '0;
  end else begin : g_requant_result_zero_extend_generic
    npu_matrix_requant_pipeline #(
      .LANES(16), .ACTIVATION_SUM_BITS(21),
      .ASSUME_ZERO_INPUT_ZERO_POINT(1'b0),
      .ASSUME_Q31_LOW7_ZERO(1'b1)
    ) u_requant_pipeline (
      .clk_i(clk_i), .reset_n(reset_n), .flush_i(state_q == ST_IDLE),
      .valid_i(quant_input_valid),
      .accumulator_i(quant_accumulator[16*32-1:0]),
      .activation_sum_i(quant_activation_sum[16*32-1:0]),
      .weight_sum_i(quant_weight_sum[16*16-1:0]),
      .weight_zero_point_i(quant_weight_zero_point[16*8-1:0]),
      .prior_result_i(quant_prior_result[16*32-1:0]),
      .multiplier_i(quant_multiplier[16*32-1:0]),
      .shift_i(quant_shift[16*6-1:0]),
      .input_zero_point_i(requant_input_zero_point),
      .group_size_i(logical_k_q),
      .output_zero_point_i(requant_output_zero_point),
      .activation_min_i(requant_activation_min),
      .activation_max_i(requant_activation_max),
      .valid_o(quant_output_valid),
      .result_o(quant_result[16*32-1:0])
    );
    assign quant_result[32*32-1:16*32] = '0;
  end
  wire use_a_cache = topology_q == TOPOLOGY_1X16 &&
                     (w4a8_q || w6a8_q);
  wire a_cache_quant_prefetch_active = quant_profile_prefetch_active &&
    use_a_cache;
  wire a_cache_quant_prefetch_complete = !a_cache_quant_prefetch_active ||
    {5'd0, a_cache_response_count_q} >= group_count_q;
  /* Limit B-panel distance for latency hiding.  It is deliberately not the
   * A-cache safety proof: actual B-only admission below also reserves the
   * datapath-owned cached-A ingress credit. */
  wire a_cache_panel_credit = request_group_q < compute_group_q + 15'd3 ||
      (state_q == ST_COMPUTE && compute_step_ready_i &&
       compute_last_context_o &&
       request_group_q == compute_group_q + 15'd3);

  /* Keep the opcode routed to this controller so malformed Direct commands
   * complete with BAD_DESC instead of falling through to another engine. */
  assign task_supported_o = incoming_direct_opcode;
  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;
  assign dtype_o = dtype_q;
  assign w4a8_o = w4a8_q;
  assign w6a8_o = w6a8_q;
  assign topology_o = topology_q;
  assign logical_m_o = logical_m_q;
  assign logical_n_o = logical_n_q;
  assign compact_a_o = compact_a_q;
  assign use_a_cache_o = use_a_cache;
  assign accum_clear_o = state_q == ST_TILE_SETUP;
  assign accum_restart_o = state_q == ST_BLOCK_CLEAR;
  assign accum_load_valid_o = !requant_enable_q &&
    state_q == ST_ACCUM_LOAD &&
    (compact_c_q
      ? (l1_rsp_valid_i && l1_rsp_ready_o && l1_rsp_status_i == 3'd0)
      : (panel_rsp_valid_i && panel_rsp_ready_o && !panel_response_error));
  assign accum_load_pair_o = accum_response_count_q[2:0];
  always @* begin
    accum_load_data_o = panel_rsp_rdata_i[16*64-1:0];
    if (compact_c_q) begin
      accum_load_data_o = '0;
      accum_load_data_o[63:0] = l1_rsp_rdata_i;
    end
  end
  assign compute_step_o = state_q == ST_COMPUTE;
  assign compute_context_o = spatial_context_q;
  assign compute_a_group_o = spatial_a_group_q;
  assign compute_b_group_o = spatial_b_group_q;
  assign compute_last_context_o =
    spatial_a_group_q == last_a_group_q &&
    spatial_b_group_q == last_b_group_q;
  assign compute_capture_result_o = state_q == ST_COMPUTE &&
    (compute_group_q + 1'b1 >= group_count_q ||
     ((q4_block_partials_q || q6_block_partials_q) &&
      compute_group_q[1:0] == 2'd3));
  /*
   * Output selection is performed at the PE-array result interface.  The
   * accumulator registers are not moved while result pairs are written,
   * keeping the multiply-accumulate registers and their input routing local
   * to each PE.  Accumulation has already drained in ST_OUT_STORE.
   */
  assign output_shift_o = 1'b0;
  assign output_prepare_o = state_q == ST_OUT_PREP;
  /* L1 captures panel write data on the request handshake.  Hold the PE
   * selector at the current pair while back-pressured and drive that capture
   * boundary directly, avoiding a duplicate 1024-bit holding register. */
  assign output_pair_select_o = state_q == ST_QUANT_ISSUE
    ? quant_issue_pair_q : output_pair_q;
  assign output_compact_row_o = compact_row_requant &&
    (state_q == ST_QUANT_ISSUE || state_q == ST_QUANT_DRAIN);
  assign operand_panel_data_o = panel_rsp_rdata_i;

  for (genvar row = 0; row < 16; row++) begin : g_output_wdata
    assign panel_req_wdata_o[row*64 +: 64] = {
        output_high_i[row*32 +: 32],
        output_low_i[row*32 +: 32]
      };
  end

  always @* begin
    panel_req_valid_o = 1'b0;
    panel_req_write_o = 1'b0;
    panel_req_b_only_o = 1'b0;
    panel_req_compact_a_o = compact_a_q;
    panel_req_dtype_o = dtype_q;
    panel_req_a_base_o = compact_a_q ? a_panel_addr_q : a_tile_base_q;
    panel_req_b_base_o = b_tile_base_q[19:0];
    panel_req_c_base_o = c_tile_base_q[19:0];
    panel_req_group_o = request_group_q;
    panel_req_pair_o = output_pair_q;
    panel_rsp_ready_o = 1'b0;
    operand_load_valid_o = 1'b0;

    if (state_q == ST_PARAM_REQ0 || state_q == ST_PARAM_REQ1) begin
      panel_req_valid_o = 1'b1;
      panel_req_dtype_o = NPU_DTYPE_INT32;
      panel_req_c_base_o = requant_addr_q;
      panel_req_pair_o = state_q == ST_PARAM_REQ0 ? 3'd0 : 3'd1;
    end
    if (state_q == ST_PARAM_WAIT0 || state_q == ST_PARAM_WAIT1)
      panel_rsp_ready_o = 1'b1;

    /* The last epilogue result is still moving through registered stages in
     * ST_QUANT_DRAIN, so the current profile is no longer read by the
     * requant datapath.  Fetch the following group's static record on the
     * independent panel path.  This is deliberately limited to an
     * intermediate AWQ group: no speculative read crosses a command or
     * group boundary. */
    if (quant_profile_prefetch_active) begin
      panel_rsp_ready_o = 1'b1;
      if (quant_profile_prefetch_request_count_q <
          quant_profile_prefetch_beats) begin
        panel_req_valid_o = 1'b1;
        panel_req_dtype_o = NPU_DTYPE_INT32;
        panel_req_c_base_o = requant_addr_q + awq_profile_record_bytes;
        panel_req_pair_o = {2'd0,
                            quant_profile_prefetch_request_count_q[0]};
      end
    end

    if (state_q == ST_TILE_SETUP && accumulate_c_q && !compact_c_q) begin
      panel_req_valid_o = 1'b1;
      panel_req_dtype_o = NPU_DTYPE_INT32;
      panel_req_pair_o = 3'd0;
    /* A compact-C continuation uses the scalar L1 port during TILE_SETUP.
     * It must not also launch the first operand panel: that panel response
     * has no consumer in ST_ACCUM_LOAD and can hold the shared panel channel
     * indefinitely.  PANEL_PRIME issues it after all eight C words have
     * reached the accumulator contexts. */
    end else if ((state_q == ST_TILE_SETUP && !accumulate_c_q &&
                  !use_a_cache) ||
        state_q == ST_PANEL_PRIME ||
        ((state_q == ST_PANEL_WAIT || state_q == ST_COMPUTE) &&
         request_more_panel && (!use_a_cache || a_cache_panel_credit))) begin
      panel_req_valid_o = 1'b1;
      panel_req_b_only_o = use_a_cache;
    end

    if (state_q == ST_ACCUM_LOAD && !compact_c_q) begin
      if (accum_request_count_q < 4'd8) begin
        panel_req_valid_o = 1'b1;
        panel_req_dtype_o = NPU_DTYPE_INT32;
        panel_req_pair_o = accum_request_count_q[2:0];
      end
      panel_rsp_ready_o = accum_load_ready_i;
    end

    if (state_q == ST_PANEL_WAIT || state_q == ST_COMPUTE ||
        state_q == ST_COMPUTE_DRAIN) begin
      panel_rsp_ready_o = operand_load_ready_i;
      operand_load_valid_o = panel_rsp_valid_i && panel_rsp_ready_o &&
                             !panel_response_error;
    end

    if (state_q == ST_OUT_STORE && !compact_c_q) begin
      panel_req_valid_o = 1'b1;
      panel_req_write_o = 1'b1;
      panel_rsp_ready_o = panel_rsp_valid_i;
    end else if (state_q == ST_OUT_WAIT && !compact_c_q) begin
      panel_rsp_ready_o = panel_rsp_valid_i;
    end

    /* A B-only request and its cached-A read form one ordered pair.  Do not
     * accept the B half unless the synchronous A-cache path has reserved a
     * place for its response.  The prior request_group/compute_group distance
   * estimate could overrun the cached-A ingress when L1 accepted several
   * B-only requests before a PE step consumed an A root. */
    if (panel_req_b_only_o && !a_cache_read_ready_i)
      panel_req_valid_o = 1'b0;
  end

  wire compact_c_load_request = compact_c_q &&
    ((state_q == ST_TILE_SETUP && accumulate_c_q) ||
     (state_q == ST_ACCUM_LOAD && accum_request_count_q < 4'd8));
  wire compact_c_store_request = compact_c_q &&
    state_q == ST_OUT_STORE && !requant_enable_q;
  wire quant_c_store_request = requant_enable_q &&
    state_q == ST_QUANT_STORE && !awq_group_intermediate;
  /* Profile panels use the 1024-bit panel path, while the compact decode-A
   * roots use the independent scalar L1 port.  For grouped MQR4, start
   * filling the A cache as soon as the profile header is fetched instead of
   * serializing all sixteen reads after ST_TILE_SETUP.  The counters remain
   * owned by the ordinary ST_A_CACHE_REQ drain state, so no response may be
   * reused across an AWQ group boundary. */
  wire a_cache_profile_prefetch = use_a_cache && awq_grouped_requant_q &&
    (state_q == ST_PARAM_REQ0 || state_q == ST_PARAM_WAIT0 ||
     state_q == ST_PARAM_REQ1 || state_q == ST_PARAM_WAIT1 ||
     state_q == ST_PARAM_CHECK || a_cache_quant_prefetch_active);
  wire a_cache_load_active = state_q == ST_A_CACHE_REQ ||
    a_cache_profile_prefetch;
  wire [19:0] a_cache_load_base = a_cache_quant_prefetch_active
    ? a_tile_base_q + 20'd128 : a_tile_base_q;
  assign l1_req_valid_o =
    (a_cache_load_active &&
     {5'd0, a_cache_request_count_q} < group_count_q) ||
    compact_c_load_request || compact_c_store_request ||
    quant_c_store_request;
  assign l1_req_write_o = compact_c_store_request || quant_c_store_request;
  assign l1_req_addr_o = quant_c_store_request
    ? c_tile_base_q + {14'd0, quant_chunk_q, 3'd0}
    : a_cache_load_active
    ? a_cache_load_base +
      (compact_a_q
        ? {7'd0, a_cache_request_count_q, 3'd0}
        : {3'd0, a_cache_request_count_q, 7'd0})
    : c_tile_base_q +
      ((q4_block_partials_q || q6_block_partials_q)
        ? {7'd0, partial_block_q, 6'd0} : 20'd0) +
      (compact_c_store_request
        ? {14'd0, output_pair_q, 3'd0}
        : {13'd0, accum_request_count_q, 3'd0});
  assign l1_req_wdata_o = quant_c_store_request
    ? quant_chunk_data_q[63:0]
    : {output_high_i[31:0], output_low_i[31:0]};
  assign l1_req_wstrb_o = compact_c_store_request || quant_c_store_request
    ? 8'hff : 8'd0;
  assign l1_rsp_ready_o =
    a_cache_load_active ||
    (compact_c_q && state_q == ST_ACCUM_LOAD &&
     (requant_enable_q || accum_load_ready_i)) ||
    (compact_c_q &&
     (state_q == ST_OUT_STORE || state_q == ST_OUT_WAIT)) ||
    state_q == ST_QUANT_WAIT;
  assign a_cache_write_valid_o = a_cache_load_active &&
    l1_rsp_valid_i && l1_rsp_ready_o && l1_rsp_status_i == 3'd0;
  assign a_cache_write_index_o = a_cache_response_count_q[8:0];
  assign a_cache_write_data_o = l1_rsp_rdata_i;
  assign a_cache_read_valid_o = panel_req_valid_o && panel_req_ready_i &&
    panel_req_b_only_o && !panel_req_write_o;
  assign a_cache_read_index_o = request_group_q[8:0];

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      incoming_base_valid_q <= 1'b0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= 64'd0;
      dtype_q <= NPU_DTYPE_INT8;
      w4a8_q <= 1'b0;
      w6a8_q <= 1'b0;
      topology_q <= TOPOLOGY_4X4;
      logical_m_q <= 5'd16;
      logical_n_q <= 5'd16;
      accumulate_c_q <= 1'b0;
      compact_a_q <= 1'b0;
      compact_c_q <= 1'b0;
      q4_block_partials_q <= 1'b0;
      q6_block_partials_q <= 1'b0;
      awq_grouped_requant_q <= 1'b0;
      compact_requant_q <= 1'b0;
      ultra_compact_requant_q <= 1'b0;
      awq_group_index_q <= 6'd0;
      awq_group_count_q <= 6'd1;
      requant_enable_q <= 1'b0;
      requant_addr_q <= 20'd0;
      logical_k_q <= 13'd0;
      requant_header_q <= '0;
      quant_issue_pair_q <= 3'd0;
      quant_issue_half_q <= 1'b0;
      quant_response_count_q <= 4'd0;
      quant_chunk_q <= 3'd0;
      quant_profile_prefetch_request_count_q <= 2'd0;
      quant_profile_prefetch_response_count_q <= 2'd0;
      quant_results_complete_q <= 1'b0;
      quant_chunk_data_q <= '0;
      compact_a_group_bytes_q <= 8'd128;
      group_count_q <= 15'd0;
      request_group_q <= 15'd0;
      compute_group_q <= 15'd0;
      spatial_context_q <= 4'd0;
      spatial_a_group_q <= 4'd0;
      spatial_b_group_q <= 2'd0;
      last_a_group_q <= 4'd3;
      last_b_group_q <= 2'd3;
      a_tile_base_q <= 20'd0;
      a_panel_addr_q <= 20'd0;
      b_tile_base_q <= 20'd0;
      c_tile_base_q <= 20'd0;
      output_pair_q <= 3'd0;
      output_response_count_q <= 4'd0;
      accum_request_count_q <= 4'd0;
      accum_response_count_q <= 4'd0;
      a_cache_request_count_q <= 10'd0;
      a_cache_response_count_q <= 10'd0;
      partial_block_q <= 7'd0;
      for (integer entry_index = 0; entry_index < 16; entry_index++) begin
        requant_entry_q[entry_index] <= 64'd0;
        activation_sum_q[entry_index] <= 32'sd0;
        prior_result_q[entry_index] <= 32'sd0;
      end
    end else begin
      case (state_q)
        ST_IDLE: begin
          status_q <= NPU_STATUS_SUCCESS;
          fault_addr_q <= 48'd0;
          progress_q <= 64'd0;
          if (task_valid_i) begin
              /* Capture first, validate on the following cycle.  This keeps
               * descriptor arithmetic out of every state/data register CE
               * cone while preserving fail-closed standalone behavior. */
              incoming_base_valid_q <= incoming_base_valid;
              dtype_q <= incoming_a_dtype;
              w4a8_q <= incoming_w4a8;
              w6a8_q <= incoming_w6a8;
              topology_q <= incoming_topology;
              logical_m_q <= incoming_m[4:0];
              logical_n_q <= incoming_n[4:0];
              last_a_group_q <= incoming_last_a_group;
              last_b_group_q <= incoming_last_b_group;
              accumulate_c_q <= incoming_accumulate_c;
              compact_a_q <= incoming_compact_a;
              compact_c_q <= incoming_compact_c;
              q4_block_partials_q <= incoming_q4_block_partials;
              q6_block_partials_q <= incoming_q6_block_partials;
              awq_grouped_requant_q <= incoming_awq_grouped_requant;
              compact_requant_q <= incoming_compact_requant;
              ultra_compact_requant_q <= incoming_ultra_compact_requant;
              awq_group_index_q <= 6'd0;
              awq_group_count_q <= incoming_awq_grouped_requant
                ? incoming_k[12:7] : 6'd1;
              requant_enable_q <= incoming_requant_enable;
              requant_addr_q <= incoming_requant_addr;
              logical_k_q <= incoming_awq_grouped_requant
                ? 13'd128 : incoming_k[12:0];
              requant_header_q <= '0;
              quant_chunk_data_q <= '0;
              for (integer entry_index = 0; entry_index < 16;
                   entry_index++) begin
                requant_entry_q[entry_index] <= 64'd0;
                activation_sum_q[entry_index] <= 32'sd0;
                prior_result_q[entry_index] <= 32'sd0;
              end
              if (incoming_a_dtype == NPU_DTYPE_INT8)
                compact_a_group_bytes_q <= incoming_w4a8
                  ? {incoming_m[4:0], 3'b000}
                  : {(incoming_m[4:0] + 1'b1) >> 1, 3'b000};
              else
                compact_a_group_bytes_q <=
                  {(incoming_m[4:0] + 5'd3) >> 2, 3'b000};
              group_count_q <= incoming_awq_grouped_requant
                ? 15'd16 : incoming_group_count[14:0];
              a_tile_base_q <= desc_i[64 +: 20];
              a_panel_addr_q <= desc_i[64 +: 20];
              b_tile_base_q <= desc_i[128 +: 20];
              c_tile_base_q <= desc_i[256 +: 20];
              request_group_q <= 15'd0;
              compute_group_q <= 15'd0;
              spatial_context_q <= 4'd0;
              spatial_a_group_q <= 4'd0;
              spatial_b_group_q <= 2'd0;
              accum_request_count_q <= 4'd0;
              accum_response_count_q <= 4'd0;
              a_cache_request_count_q <= 10'd0;
              a_cache_response_count_q <= 10'd0;
              partial_block_q <= 7'd0;
              state_q <= ST_VALIDATE;
          end
        end
        ST_VALIDATE: begin
          if (!incoming_base_valid_q) begin
            status_q <= NPU_STATUS_BAD_DESC;
            state_q <= ST_DONE;
          end else if (awq_grouped_requant_q)
            state_q <= ST_VALIDATE_AWQ;
          else if (requant_enable_q)
            state_q <= ST_PARAM_REQ0;
          else
            state_q <= ST_TILE_SETUP;
        end
        ST_VALIDATE_AWQ: begin
          if (!awq_profile_range_valid) begin
            status_q <= NPU_STATUS_BAD_DESC;
            state_q <= ST_DONE;
          end else if (requant_enable_q)
            state_q <= ST_PARAM_REQ0;
          else
            state_q <= ST_TILE_SETUP;
        end
        ST_PARAM_REQ0: begin
          if (panel_req_valid_o && panel_req_ready_i)
            state_q <= ST_PARAM_WAIT0;
        end
        ST_PARAM_WAIT0: begin
          if (panel_rsp_valid_i && panel_rsp_ready_o) begin
            if (panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {28'd0, requant_addr_q};
              state_q <= ST_DONE;
            end else begin
              if (compact_requant_q) begin
                for (integer entry_index = 0; entry_index < 16;
                     entry_index++) begin
                  if (ultra_compact_requant_q)
                    requant_entry_q[entry_index] <= {
                      16'd0,
                      4'd0,
                      panel_rsp_rdata_i[entry_index*32+26 +: 4],
                      panel_rsp_rdata_i[entry_index*32+30 +: 2],
                      (6'd23 + {2'd0,
                        panel_rsp_rdata_i[entry_index*32+22 +: 4]}),
                      1'b0,
                      panel_rsp_rdata_i[entry_index*32 +: 22],
                      9'd0
                    };
                  else
                    requant_entry_q[entry_index] <=
                      panel_rsp_rdata_i[entry_index*64 +: 64];
                end
                state_q <= ST_PARAM_CHECK;
              end else begin
                requant_header_q <= panel_rsp_rdata_i[511:0];
                for (integer entry_index = 0; entry_index < 8;
                     entry_index++)
                  requant_entry_q[entry_index] <=
                    panel_rsp_rdata_i[(8+entry_index)*64 +: 64];
                state_q <= ST_PARAM_REQ1;
              end
            end
          end
        end
        ST_PARAM_REQ1: begin
          if (panel_req_valid_o && panel_req_ready_i)
            state_q <= ST_PARAM_WAIT1;
        end
        ST_PARAM_WAIT1: begin
          if (panel_rsp_valid_i && panel_rsp_ready_o) begin
            if (panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {27'd0, ({1'b0, requant_addr_q} + 21'd128)};
              state_q <= ST_DONE;
            end else begin
              for (integer entry_index = 0; entry_index < 8;
                   entry_index++)
                requant_entry_q[8+entry_index] <=
                  panel_rsp_rdata_i[entry_index*64 +: 64];
              state_q <= ST_PARAM_CHECK;
            end
          end
        end
        ST_PARAM_CHECK: begin
          if (!requant_params_valid ||
              (awq_group_intermediate &&
               requant_output_dtype != NPU_DTYPE_INT32)) begin
            status_q <= NPU_STATUS_BAD_DESC;
            fault_addr_q <= {28'd0, requant_addr_q};
            state_q <= ST_DONE;
          end else begin
            state_q <= ST_TILE_SETUP;
          end
        end
        ST_TILE_SETUP: begin
          compute_group_q <= 15'd0;
          spatial_context_q <= 4'd0;
          spatial_a_group_q <= 4'd0;
          spatial_b_group_q <= 2'd0;
          accum_request_count_q <= 4'd0;
          accum_response_count_q <= 4'd0;
          /* A continuing K block seeds the PE accumulators from the
           * existing C tile.  A first block instead requests its first A/B
           * panel while the accumulator clear is active. */
          if (accumulate_c_q) begin
            if (compact_c_q ? l1_req_ready_i : panel_req_ready_i) begin
              accum_request_count_q <= 4'd1;
              state_q <= ST_ACCUM_LOAD;
            end
          end else if (use_a_cache) begin
            if (awq_grouped_requant_q &&
                {5'd0, a_cache_response_count_q} >= group_count_q) begin
              request_group_q <= 15'd0;
              state_q <= ST_PANEL_PRIME;
            end else begin
              /* Non-grouped Direct commands retain their original serialized
               * cache fill.  Grouped MQR4 preserves any profile-overlapped
               * requests and only enters this state to drain late responses. */
              if (!awq_grouped_requant_q) begin
                a_cache_request_count_q <= 10'd0;
                a_cache_response_count_q <= 10'd0;
              end
              state_q <= ST_A_CACHE_REQ;
            end
          end else if (panel_req_ready_i) begin
            request_group_q <= 15'd1;
            state_q <= ST_PANEL_WAIT;
          end
        end
        ST_ACCUM_LOAD: begin
          if ((compact_c_q && l1_req_valid_o && l1_req_ready_i) ||
              (!compact_c_q && panel_req_valid_o && panel_req_ready_i))
            accum_request_count_q <= accum_request_count_q + 1'b1;
          if ((compact_c_q && l1_rsp_valid_i && l1_rsp_ready_o) ||
              (!compact_c_q && panel_rsp_valid_i && panel_rsp_ready_o)) begin
            if (compact_c_q ? l1_rsp_status_i != 3'd0
                            : panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {28'd0, c_tile_base_q[19:0]};
              state_q <= ST_DONE;
            end else if (accum_response_count_q == 4'd7) begin
              accum_response_count_q <= 4'd8;
              request_group_q <= 15'd0;
              if (use_a_cache) begin
                a_cache_request_count_q <= 10'd0;
                a_cache_response_count_q <= 10'd0;
                state_q <= ST_A_CACHE_REQ;
              end else begin
                state_q <= ST_PANEL_PRIME;
              end
            end else begin
              accum_response_count_q <= accum_response_count_q + 1'b1;
            end
          end
        end
        ST_A_CACHE_REQ: begin
          if (l1_req_valid_o && l1_req_ready_i)
            a_cache_request_count_q <= a_cache_request_count_q + 1'b1;
          if (l1_rsp_valid_i && l1_rsp_ready_o) begin
            if (l1_rsp_status_i != 3'd0) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {27'd0,
                ({1'b0, a_tile_base_q} +
                 (compact_a_q
                   ? {8'd0, a_cache_response_count_q, 3'd0}
                   : {4'd0, a_cache_response_count_q, 7'd0}))};
              state_q <= ST_DONE;
            end else if ({5'd0, a_cache_response_count_q} + 1'b1 >=
                         group_count_q) begin
              a_cache_request_count_q <= 10'd0;
              a_cache_response_count_q <= 10'd0;
              request_group_q <= 15'd0;
              state_q <= ST_PANEL_PRIME;
            end else begin
              a_cache_response_count_q <= a_cache_response_count_q + 1'b1;
            end
          end
        end
        ST_PANEL_PRIME: begin
          if (panel_req_valid_o && panel_req_ready_i) begin
            request_group_q <= 15'd1;
            state_q <= ST_PANEL_WAIT;
          end
        end
        ST_PANEL_WAIT: begin
          if (panel_req_valid_o && panel_req_ready_i)
            request_group_q <= request_group_q + 1'b1;
          if (panel_rsp_valid_i && panel_rsp_ready_o) begin
            if (panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {28'd0, a_tile_base_q[19:0]};
              state_q <= ST_DONE;
            end else begin
              spatial_context_q <= 4'd0;
              spatial_a_group_q <= 4'd0;
              spatial_b_group_q <= 2'd0;
              state_q <= ST_COMPUTE;
            end
          end
        end
        ST_COMPUTE: begin
          if (panel_req_valid_o && panel_req_ready_i)
            request_group_q <= request_group_q + 1'b1;
          if (panel_rsp_valid_i && panel_rsp_ready_o && panel_response_error) begin
            status_q <= NPU_STATUS_BUS_SLVERR;
            fault_addr_q <= {28'd0, a_tile_base_q[19:0]};
            state_q <= ST_DONE;
          end else if (compute_step_ready_i) begin
            if (compute_last_context_o) begin
              spatial_context_q <= 4'd0;
              spatial_a_group_q <= 4'd0;
              spatial_b_group_q <= 2'd0;
              compute_group_q <= compute_group_q + 1'b1;
              if (compute_group_q + 1'b1 >= group_count_q ||
                  ((q4_block_partials_q || q6_block_partials_q) &&
                   compute_group_q[1:0] == 2'd3))
                state_q <= ST_COMPUTE_DRAIN;
            end else begin
              spatial_context_q <= spatial_context_q + 1'b1;
              if (spatial_b_group_q == last_b_group_q) begin
                spatial_b_group_q <= 2'd0;
                spatial_a_group_q <= spatial_a_group_q + 1'b1;
              end else begin
                spatial_b_group_q <= spatial_b_group_q + 1'b1;
              end
            end
          end
        end
        ST_COMPUTE_DRAIN: begin
          if (panel_rsp_valid_i && panel_rsp_ready_o &&
              panel_response_error) begin
            status_q <= NPU_STATUS_BUS_SLVERR;
            fault_addr_q <= {28'd0, a_tile_base_q[19:0]};
            state_q <= ST_DONE;
          end else if (!compute_pipeline_pending_i) begin
            output_pair_q <= 3'd0;
            state_q <= ST_OUT_PREP;
          end
        end
        ST_OUT_PREP: begin
          if (output_prepare_done_i) begin
            output_response_count_q <= 4'd0;
            output_pair_q <= 3'd0;
              quant_issue_pair_q <= 3'd0;
              quant_issue_half_q <= 1'b0;
              quant_response_count_q <= 4'd0;
              quant_chunk_q <= 3'd0;
              quant_profile_prefetch_request_count_q <= 2'd0;
              quant_profile_prefetch_response_count_q <= 2'd0;
              quant_results_complete_q <= 1'b0;
            quant_chunk_data_q <= '0;
            if (requant_enable_q)
              state_q <= ST_QUANT_ISSUE;
            else
              state_q <= ST_OUT_STORE;
          end
        end
        ST_OUT_STORE: begin
          if (((compact_c_q && l1_rsp_valid_i && l1_rsp_ready_o) &&
               l1_rsp_status_i != 3'd0) ||
              ((!compact_c_q && panel_rsp_valid_i && panel_rsp_ready_o) &&
               panel_response_error)) begin
            status_q <= NPU_STATUS_BUS_SLVERR;
            fault_addr_q <= {28'd0, c_tile_base_q[19:0]};
            state_q <= ST_DONE;
          end else begin
            if ((compact_c_q && l1_rsp_valid_i && l1_rsp_ready_o) ||
                (!compact_c_q && panel_rsp_valid_i && panel_rsp_ready_o))
              output_response_count_q <= output_response_count_q + 1'b1;
            if ((compact_c_q && l1_req_valid_o && l1_req_ready_i) ||
                (!compact_c_q && panel_req_valid_o && panel_req_ready_i)) begin
              if (output_pair_q == 3'd7)
                state_q <= ST_OUT_WAIT;
              else
                output_pair_q <= output_pair_q + 1'b1;
            end
          end
        end
        ST_OUT_WAIT: begin
          if ((compact_c_q && l1_rsp_valid_i && l1_rsp_ready_o) ||
              (!compact_c_q && panel_rsp_valid_i && panel_rsp_ready_o)) begin
            if (compact_c_q ? l1_rsp_status_i != 3'd0
                            : panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {28'd0, c_tile_base_q[19:0]};
              state_q <= ST_DONE;
            end else if (output_response_count_q == 4'd7) begin
              if (q4_block_partials_q || q6_block_partials_q) begin
                progress_q <= progress_q + {59'd0, logical_n_q};
                if (compute_group_q < group_count_q) begin
                  partial_block_q <= partial_block_q + 1'b1;
                  state_q <= ST_BLOCK_CLEAR;
                end else begin
                  state_q <= ST_DONE;
                end
              end else begin
                progress_q <= logical_m_q * logical_n_q;
                state_q <= ST_DONE;
              end
            end else begin
              output_response_count_q <= output_response_count_q + 1'b1;
            end
          end
        end
        ST_QUANT_ISSUE: begin
          if (compact_row_requant && W4A8_ONLY && !quant_issue_half_q) begin
            /* The W4A8 FPGA profile uses eight requant lanes. Issue the
             * second half of the compact M=1 vector on the next beat. */
            quant_issue_half_q <= 1'b1;
          end else if (compact_row_requant || quant_issue_pair_q ==
              quant_chunk_q * (quant_pairs_per_chunk_minus1 + 1'b1) +
              quant_pairs_per_chunk_minus1) begin
            quant_issue_half_q <= 1'b0;
            /* The final input has captured all current profile fields.  The
             * drain state may therefore overwrite them with the next group
             * profile without changing any in-flight result. */
            quant_profile_prefetch_request_count_q <= 2'd0;
            quant_profile_prefetch_response_count_q <= 2'd0;
            quant_results_complete_q <= 1'b0;
            if (awq_group_intermediate && use_a_cache) begin
              a_cache_request_count_q <= 10'd0;
              a_cache_response_count_q <= 10'd0;
              for (integer entry_index = 0; entry_index < 16;
                   entry_index++)
                activation_sum_q[entry_index] <= 32'sd0;
            end
            state_q <= ST_QUANT_DRAIN;
          end else
            quant_issue_pair_q <= quant_issue_pair_q + 1'b1;
        end
        ST_QUANT_DRAIN: begin
          /* A speculative profile response can legitimately arrive later
           * than the six-stage quant pipeline.  Keep the drain state alive
           * after the final result until every requested beat is accepted;
           * this prevents a late response being mistaken for a normal
           * ST_PARAM_WAIT response. */
          if (quant_results_complete_q &&
              (!awq_group_intermediate ||
               (quant_profile_prefetch_complete &&
                a_cache_quant_prefetch_complete)))
            state_q <= ST_QUANT_STORE;
        end
        ST_QUANT_STORE: begin
          if (awq_group_intermediate) begin
            if (quant_chunk_q == quant_chunk_count_minus1) begin
              awq_group_index_q <= awq_group_index_q + 1'b1;
              requant_addr_q <= requant_addr_q +
                (ultra_compact_requant_q ? 20'd64 :
                 compact_requant_q ? 20'd128 : 20'd192);
              a_tile_base_q <= a_tile_base_q + 20'd128;
              a_panel_addr_q <= a_tile_base_q + 20'd128;
              b_tile_base_q <= b_tile_base_q + 20'd1024;
              accumulate_c_q <= 1'b0;
              request_group_q <= 15'd0;
              compute_group_q <= 15'd0;
              /* The tail prefetch has already filled the next group's
               * roots and sums.  Retain those credits; otherwise retain the
               * original reset-before-profile behavior. */
              if (!a_cache_quant_prefetch_complete) begin
                a_cache_request_count_q <= 10'd0;
                a_cache_response_count_q <= 10'd0;
                for (integer entry_index = 0; entry_index < 16;
                     entry_index++)
                  activation_sum_q[entry_index] <= 32'sd0;
              end
              if (quant_profile_prefetch_complete) begin
                /* ST_PARAM_CHECK validates the profile captured while the
                 * old epilogue drained.  Keep its entries intact. */
                state_q <= ST_PARAM_CHECK;
              end else begin
                for (integer entry_index = 0; entry_index < 16;
                     entry_index++)
                  requant_entry_q[entry_index] <= 64'd0;
                state_q <= ST_PARAM_REQ0;
              end
            end else begin
              quant_chunk_q <= quant_chunk_q + 1'b1;
              quant_response_count_q <= 4'd0;
              quant_chunk_data_q <= '0;
              unique case (requant_output_dtype)
                NPU_DTYPE_INT4:
                  quant_issue_pair_q <= 3'd0;
                NPU_DTYPE_INT8:
                  quant_issue_pair_q <= {quant_chunk_q[0] + 1'b1, 2'b00};
                NPU_DTYPE_INT16:
                  quant_issue_pair_q <= {quant_chunk_q[1:0] + 1'b1, 1'b0};
                default:
                  quant_issue_pair_q <= quant_chunk_q + 1'b1;
              endcase
              state_q <= ST_QUANT_ISSUE;
            end
          end else if (l1_req_valid_o && l1_req_ready_i)
            state_q <= ST_QUANT_WAIT;
        end
        ST_QUANT_WAIT: begin
          if (l1_rsp_valid_i && l1_rsp_ready_o) begin
            if (l1_rsp_status_i != 3'd0) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {27'd0,
                ({1'b0, c_tile_base_q} +
                 {15'd0, quant_chunk_q, 3'd0})};
              state_q <= ST_DONE;
            end else if (quant_chunk_q == quant_chunk_count_minus1) begin
              progress_q <= logical_m_q * logical_n_q;
              state_q <= ST_DONE;
            end else begin
              quant_chunk_q <= quant_chunk_q + 1'b1;
              if (compact_row_requant) begin
                quant_chunk_data_q <= quant_chunk_data_q >> 64;
                state_q <= ST_QUANT_STORE;
              end else begin
                quant_response_count_q <= 4'd0;
                quant_chunk_data_q <= '0;
                unique case (requant_output_dtype)
                  NPU_DTYPE_INT4:
                    quant_issue_pair_q <= 3'd0;
                  NPU_DTYPE_INT8:
                    quant_issue_pair_q <= {quant_chunk_q[0] + 1'b1, 2'b00};
                  NPU_DTYPE_INT16:
                    quant_issue_pair_q <= {quant_chunk_q[1:0] + 1'b1, 1'b0};
                  default:
                    quant_issue_pair_q <= quant_chunk_q + 1'b1;
                endcase
                state_q <= ST_QUANT_ISSUE;
              end
            end
          end
        end
        ST_BLOCK_CLEAR: begin
          state_q <= ST_COMPUTE;
        end
        ST_DONE: begin
          if (done_ready_i)
            state_q <= ST_IDLE;
        end
        default: state_q <= ST_IDLE;
      endcase
      if (a_cache_profile_prefetch && l1_req_valid_o && l1_req_ready_i)
        a_cache_request_count_q <= a_cache_request_count_q + 1'b1;
      if (a_cache_profile_prefetch && l1_rsp_valid_i && l1_rsp_ready_o) begin
        if (l1_rsp_status_i != 3'd0) begin
          status_q <= NPU_STATUS_BUS_SLVERR;
          fault_addr_q <= {27'd0,
            ({1'b0, a_cache_load_base} +
             (compact_a_q
               ? {8'd0, a_cache_response_count_q, 3'd0}
               : {4'd0, a_cache_response_count_q, 7'd0}))};
          state_q <= ST_DONE;
        end else begin
          a_cache_response_count_q <= a_cache_response_count_q + 1'b1;
        end
      end

      if (quant_profile_prefetch_active && panel_req_valid_o &&
          panel_req_ready_i)
        quant_profile_prefetch_request_count_q <=
          quant_profile_prefetch_request_count_q + 1'b1;
      if (quant_profile_prefetch_active && panel_rsp_valid_i &&
          panel_rsp_ready_o) begin
        if (panel_response_error) begin
          status_q <= NPU_STATUS_BUS_SLVERR;
          fault_addr_q <= {26'd0,
            ({2'b0, requant_addr_q} +
             {2'b0, awq_profile_record_bytes} +
             (quant_profile_prefetch_response_count_q[0]
               ? 22'd128 : 22'd0))};
          state_q <= ST_DONE;
        end else begin
          if (compact_requant_q) begin
            for (integer entry_index = 0; entry_index < 16;
                 entry_index++) begin
              if (ultra_compact_requant_q)
                requant_entry_q[entry_index] <= {
                  16'd0,
                  4'd0,
                  panel_rsp_rdata_i[entry_index*32+26 +: 4],
                  panel_rsp_rdata_i[entry_index*32+30 +: 2],
                  (6'd23 + {2'd0,
                    panel_rsp_rdata_i[entry_index*32+22 +: 4]}),
                  1'b0,
                  panel_rsp_rdata_i[entry_index*32 +: 22],
                  9'd0
                };
              else
                requant_entry_q[entry_index] <=
                  panel_rsp_rdata_i[entry_index*64 +: 64];
            end
          end else if (quant_profile_prefetch_response_count_q == 2'd0) begin
            requant_header_q <= panel_rsp_rdata_i[511:0];
            for (integer entry_index = 0; entry_index < 8;
                 entry_index++)
              requant_entry_q[entry_index] <=
                panel_rsp_rdata_i[(8+entry_index)*64 +: 64];
          end else begin
            for (integer entry_index = 0; entry_index < 8;
                 entry_index++)
              requant_entry_q[8+entry_index] <=
                panel_rsp_rdata_i[entry_index*64 +: 64];
          end
          quant_profile_prefetch_response_count_q <=
            quant_profile_prefetch_response_count_q + 1'b1;
        end
      end

      if (compact_a_q && panel_req_valid_o && panel_req_ready_i &&
          !panel_req_write_o && !panel_req_b_only_o &&
          panel_req_dtype_o != NPU_DTYPE_INT32)
        a_panel_addr_q <= a_panel_addr_q +
                          {12'd0, compact_a_group_bytes_q};

      if (requant_enable_q && a_cache_load_active &&
          l1_rsp_valid_i && l1_rsp_ready_o && l1_rsp_status_i == 3'd0)
        activation_sum_q[0] <= activation_sum_q[0] +
          sum_int8_word(l1_rsp_rdata_i);
      if (requant_enable_q && state_q == ST_ACCUM_LOAD &&
          l1_rsp_valid_i && l1_rsp_ready_o && l1_rsp_status_i == 3'd0) begin
        prior_result_q[accum_response_count_q*2] <= l1_rsp_rdata_i[31:0];
        prior_result_q[accum_response_count_q*2+1] <= l1_rsp_rdata_i[63:32];
      end
      if (quant_output_valid &&
        !(quant_profile_prefetch_active && panel_rsp_valid_i &&
            panel_rsp_ready_o && panel_response_error)) begin
        if (awq_group_intermediate && compact_row_requant) begin
          if (W4A8_ONLY) begin
            if (quant_response_count_q[0]) begin
              for (integer column = 0; column < 8; column++)
                prior_result_q[column+8] <= quant_result[column*32 +: 32];
            end else begin
              for (integer column = 0; column < 8; column++)
                prior_result_q[column] <= quant_result[column*32 +: 32];
            end
          end else begin
            for (integer column = 0; column < 16; column++)
              prior_result_q[column] <= quant_result[column*32 +: 32];
          end
        end else if (awq_group_intermediate) begin
          prior_result_q[quant_output_pair*2] <= quant_result[31:0];
          prior_result_q[quant_output_pair*2+1] <= quant_result[63:32];
        end
        if (compact_row_requant) begin
          if (W4A8_ONLY) begin
            if (quant_response_count_q[0]) begin
              for (integer column = 0; column < 8; column++) begin
                if (column + 8 < logical_n_q) begin
                  unique case (requant_output_dtype)
                    NPU_DTYPE_INT4:
                      quant_chunk_data_q[(column+8)*4 +: 4] <=
                        quant_result[column*32 +: 4];
                    NPU_DTYPE_INT8:
                      quant_chunk_data_q[(column+8)*8 +: 8] <=
                        quant_result[column*32 +: 8];
                    NPU_DTYPE_INT16:
                      quant_chunk_data_q[(column+8)*16 +: 16] <=
                        quant_result[column*32 +: 16];
                    default:
                      quant_chunk_data_q[(column+8)*32 +: 32] <=
                        quant_result[column*32 +: 32];
                  endcase
                end
              end
            end else begin
              for (integer column = 0; column < 8; column++) begin
                if (column < logical_n_q) begin
                  unique case (requant_output_dtype)
                    NPU_DTYPE_INT4:
                      quant_chunk_data_q[column*4 +: 4] <=
                        quant_result[column*32 +: 4];
                    NPU_DTYPE_INT8:
                      quant_chunk_data_q[column*8 +: 8] <=
                        quant_result[column*32 +: 8];
                    NPU_DTYPE_INT16:
                      quant_chunk_data_q[column*16 +: 16] <=
                        quant_result[column*32 +: 16];
                    default:
                      quant_chunk_data_q[column*32 +: 32] <=
                        quant_result[column*32 +: 32];
                  endcase
                end
              end
            end
          end else begin
            for (integer column = 0; column < 16; column++) begin
              if (column < logical_n_q) begin
                unique case (requant_output_dtype)
                  NPU_DTYPE_INT4:
                    quant_chunk_data_q[column*4 +: 4] <=
                      quant_result[column*32 +: 4];
                  NPU_DTYPE_INT8:
                    quant_chunk_data_q[column*8 +: 8] <=
                      quant_result[column*32 +: 8];
                  NPU_DTYPE_INT16:
                    quant_chunk_data_q[column*16 +: 16] <=
                      quant_result[column*32 +: 16];
                  default:
                    quant_chunk_data_q[column*32 +: 32] <=
                      quant_result[column*32 +: 32];
                endcase
              end
            end
          end
        end else begin
          /* Results arrive in increasing output-pair order.  Insert the new
           * pair at the high end while shifting older pairs down, so the
           * first pair settles in the low bits after the final pair.  This
           * replaces a 1024-bit variable part-select write network indexed by
           * quant_response_count_q with fixed-width shifts. */
          for (integer row = 0; row < 16; row++) begin
            if (requant_output_dtype == NPU_DTYPE_INT4) begin
              quant_chunk_data_q[row*64 +: 64] <= {
                ({quant_output_pair, 1'b0} + 1'b1 < logical_n_q
                  ? quant_result[(row*2+1)*32 +: 4] : 4'd0),
                ({1'b0, quant_output_pair, 1'b0} < logical_n_q
                  ? quant_result[(row*2)*32 +: 4] : 4'd0),
                quant_chunk_data_q[row*64+8 +: 56]
              };
            end else if (requant_output_dtype == NPU_DTYPE_INT8) begin
              quant_chunk_data_q[row*64 +: 64] <= {
                ({quant_output_pair, 1'b0} + 1'b1 < logical_n_q
                  ? quant_result[(row*2+1)*32 +: 8] : 8'd0),
                ({1'b0, quant_output_pair, 1'b0} < logical_n_q
                  ? quant_result[(row*2)*32 +: 8] : 8'd0),
                quant_chunk_data_q[row*64+16 +: 48]
              };
            end else if (requant_output_dtype == NPU_DTYPE_INT16) begin
              quant_chunk_data_q[row*64 +: 64] <= {
                ({quant_output_pair, 1'b0} + 1'b1 < logical_n_q
                  ? quant_result[(row*2+1)*32 +: 16] : 16'd0),
                ({1'b0, quant_output_pair, 1'b0} < logical_n_q
                  ? quant_result[(row*2)*32 +: 16] : 16'd0),
                quant_chunk_data_q[row*64+32 +: 32]
              };
            end else begin
              quant_chunk_data_q[row*64 +: 64] <= {
                ({quant_output_pair, 1'b0} + 1'b1 < logical_n_q
                  ? quant_result[(row*2+1)*32 +: 32] : 32'd0),
                ({1'b0, quant_output_pair, 1'b0} < logical_n_q
                  ? quant_result[(row*2)*32 +: 32] : 32'd0)
              };
            end
          end
        end
        if ((compact_row_requant && W4A8_ONLY &&
             quant_response_count_q == 4'd1) ||
            (!(compact_row_requant && W4A8_ONLY) &&
             quant_response_count_q == {1'b0, quant_pairs_per_chunk_minus1})) begin
          quant_results_complete_q <= 1'b1;
          if (!awq_group_intermediate)
            state_q <= ST_QUANT_STORE;
        end else
          quant_response_count_q <= quant_response_count_q + 1'b1;
      end
    end
  end

`ifndef SYNTHESIS
  /* Compact M=1 C is served by the scalar L1 port.  A continuation must
   * consume all eight packed C words before its first operand panel enters
   * the panel path; otherwise a response would be stranded while this state
   * has no panel response consumer. */
  always @(posedge clk_i) begin
    if (compact_c_q && accumulate_c_q &&
        (state_q == ST_TILE_SETUP || state_q == ST_ACCUM_LOAD) &&
        panel_req_valid_o)
      $fatal(1, "Direct compact-C continuation issued an operand panel before C load completed");
    if (compact_c_q && accumulate_c_q && state_q == ST_PANEL_PRIME &&
        accum_response_count_q != 4'd8)
      $fatal(1, "Direct compact-C continuation primed operands before all C words arrived");
    if (a_cache_profile_prefetch &&
        {5'd0, a_cache_request_count_q} > group_count_q)
      $fatal(1, "MQR4 A-cache profile prefetch exceeded its group window");
  end
`endif

  // The common engine interface retains the full descriptor. Direct Array
  // uses the panel path for A/B and legacy C, and the scalar L1 path for the
  // compact M=1 C row.
  wire unused_common_interface = ^{command_id_i, desc_i};
endmodule
