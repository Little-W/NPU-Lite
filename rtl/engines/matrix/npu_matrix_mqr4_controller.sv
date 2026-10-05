/* Executable tiled MQR4 controller.  Each 128-element W4A8 group is
 * evaluated by the existing Direct engine; this controller only performs
 * zero-point correction, shared scale multiplication and wide accumulation. */
module npu_matrix_mqr4_controller #(
  parameter bit DIRECT_RESULT_BYPASS = 1'b0
) (
  input logic clk_i, input logic reset_n,
  input logic task_valid_i, output logic task_ready_o,
  input logic [7:0] opcode_i, input logic [11:0] command_id_i,
  input logic [2047:0] desc_i, output logic task_supported_o,
  output logic direct_task_valid_o, input logic direct_task_ready_i,
  output logic [2047:0] direct_desc_o,
  input logic direct_done_valid_i, output logic direct_done_ready_o,
  input logic [7:0] direct_done_status_i,
  input logic [47:0] direct_done_fault_addr_i,
  input logic [16*32-1:0] direct_result_i,
  output logic direct_active_o,
  output logic done_valid_o, input logic done_ready_i,
  output logic [7:0] done_status_o,
  output logic [47:0] done_fault_addr_o,
  output logic [63:0] done_progress_o,
  output logic l1_req_valid_o, input logic l1_req_ready_i,
  output logic l1_req_write_o, output logic [19:0] l1_req_addr_o,
  output logic [63:0] l1_req_wdata_o, output logic [7:0] l1_req_wstrb_o,
  input logic l1_rsp_valid_i, output logic l1_rsp_ready_o,
  input logic [63:0] l1_rsp_rdata_i, input logic [2:0] l1_rsp_status_i
);
  import npu_engine_pkg::*;
  localparam logic [31:0] MQR4_MAGIC = 32'h3452_514d;
  localparam logic [31:0] M4TS_MAGIC = 32'h5354_344d;
  localparam logic [31:0] M4TS_READY = 32'h1;
  localparam logic [31:0] M4TS_REDUCED = 32'h2;
  localparam integer unsigned SCALE_LANES = 4;
  localparam logic [4:0] SCALE_LANE_COUNT = 5'd4;

  typedef enum logic [6:0] {
    IDLE, CHECK, VALIDATE, MEM_REQ, MEM_WAIT, STATE0,
    ACC_CHECK, PROF_HEAD, PROF_ENTRY, ACT_SUM, DIRECT_REQ, DIRECT_WAIT,
    PIPE_WAIT, PIPE_ABORT,
    SCRATCH, CACHE_SUM, ACC_PREP, ACC_MUL_REQ, ACC_MUL_WAIT, ACC_MUL_ADD,
    ACC_COMMIT,
    TILE_MAX_SHIFT_PREP, TILE_MAX_PREP,
    TILE_MAX_REDUCE_PAIR, TILE_MAX_REDUCE_GROUP, TILE_MAX_COMMIT,
    WIDE_LO, SHIFT_WR, ACC_FINISH,
    RED_CHECK, RED0, RED1, RED2, RED3, RED_MUL_REQ, RED_MUL_WAIT,
    RED_MAX0, RED_MAX1, RED_CONTROL, RED_COUNTS, RED_FLAGS,
    RED_STATE_SCALE, RED_OUTPUT_SCALE, RED_FINISH,
    FIN_CHECK, FIN_SHIFT, FIN_WIDE0, FIN_ALIGN,
    FIN_MUL_REQ, FIN_MUL_WAIT, FIN_RNE_REQ, FIN_RNE_WAIT,
    FIN_STORE_PREP, FIN_STORE,
    FIN_COUNT_WR, FIN_FINISH,
    DONE
  } state_t;
  state_t state_q, mem_resume_q;
  logic [2047:0] desc_q;
  logic desc_valid_q;
  logic mem_write_q;
  logic [19:0] mem_addr_q;
  logic [63:0] mem_wdata_q, mem_rdata_q;
  logic [7:0] mem_wstrb_q;
  logic [7:0] status_q;
  logic [47:0] fault_q;
  logic [63:0] progress_q;

  logic desc_valid, desc_first, desc_last, desc_compact_wide;
  logic [1:0] desc_phase;
  /* Keep the full descriptor in desc_q for validation, but size execution
   * registers from the accepted L1 contract: N/tile base <= 20 bits,
   * K <= 4864, tile columns <= 16, rows <= 4, and summary tiles <= 32767. */
  logic [19:0] desc_n, desc_tile_base;
  logic [12:0] desc_k;
  logic [4:0] desc_tile_cols;
  logic [14:0] desc_total_tiles;
  logic [2:0] desc_rows;
  logic [1:0] batch_row_q;
  logic [19:0] weights_addr_base, profile_addr_base, output_addr_base;
  logic [19:0] activation_addr_base, wide_addr_base, shift_addr_base;
  logic [19:0] output_scale_addr_base, state_addr_base, summary_addr_base;
  logic [19:0] weights_addr, profile_addr, output_addr, activation_addr;
  logic [19:0] wide_addr, shift_addr, output_scale_addr;
  logic [19:0] state_addr, summary_addr;
  logic [31:0] batch_activation_stride;
  logic [31:0] batch_output_stride, batch_wide_stride, batch_shift_stride;
  logic [31:0] batch_summary_stride;
  logic [19:0] output_row_offset, activation_row_offset;
  logic [19:0] wide_row_offset, shift_row_offset, state_row_offset;
  logic [19:0] summary_row_offset, scale_row_offset;
  logic [63:0] output_bytes, profile_bytes;
  logic [63:0] profile_bytes_q;
  logic [9:0] profile_entry_count_q;
  logic [13:0] required_profile_bytes_compact_q;
  logic [13:0] required_profile_bytes_legacy_q;
  logic [4:0] profile_tile_cols_q;
  logic [4:0] profile_beat_count_q;
  logic [19:0] profile_addr_q;
  logic [19:0] profile_group_addr_q;

  logic [31:0] state_flags_q, state_total_q;
  logic [31:0] accum_count_q, reduce_count_q, final_count_q;
  logic [31:0] output_scale_bits_q;
  logic [63:0] control_beat_q;
  logic [30:0] activation_multiplier_q;
  logic [7:0] activation_shift_q, row_shift_q, output_shift_q;
  logic [5:0] group_count_q, group_q;
  logic [5:0] direct_group_q;
  logic pipe_direct_pending_q, pipe_direct_inflight_q;
  logic pipe_direct_done_q;
  logic [7:0] pipe_direct_status_q;
  logic [47:0] pipe_direct_fault_q;
  logic [16*32-1:0] pipe_direct_result_q;
  /* Once the previous group's scale consumers release the profile registers,
   * load the current group's profile/activation sum while its Direct child is
   * still running.  The captured partial is read only after both producers
   * are ready, so no second profile bank or scratch RAM is required. */
  logic context_before_scratch_q;
  logic [4:0] column_q;
  logic [4:0] profile_req_q, profile_rsp_q;
  logic profile_error_q;
  logic [3:0] profile_header_req_q, profile_header_rsp_q;
  logic profile_header_error_q;
  logic [2:0] state_req_q, state_rsp_q;
  logic state_error_q;
  logic [4:0] activation_req_q, activation_rsp_q;
  logic activation_error_q;
  logic [3:0] scratch_req_q, scratch_rsp_q;
  logic scratch_error_q;
  logic [5:0] wide_req_q, wide_rsp_q;
  logic wide_error_q;
  logic [3:0] final_wide_req_q, final_wide_rsp_q;
  logic final_wide_error_q;
  logic [3:0] accum_meta_req_q, accum_meta_rsp_q;
  logic accum_meta_error_q;
  logic profile_compact_q;
  logic [7:0] profile_base_shift_q;
  logic [3:0] beat_q;
  logic [15:0] reduce_tile_q;
  logic signed [31:0] activation_sum_q;
  /* Every N tile of one Linear consumes the same quantized activation row.
   * Retain its 128-element group sums after the first tile so later tiles do
   * not rescan K bytes solely for affine zero-point correction.  first_tile
   * is the generation boundary, so reuse never depends on an L1 address
   * heuristic when the compiler reuses the activation scratch address. */
  logic [31:0] activation_sum_cache_k_q;
  logic activation_sum_cache_valid_q;
  logic activation_sum_cache_hit_q;
  logic [31:0] activation_sum_cache_rdata;
  logic signed [31:0] partial_q [0:15];
  logic [30:0] weight_multiplier_q [0:15];
  logic [7:0] weight_shift_q [0:15];
  logic signed [7:0] weight_zero_q [0:15];
  /* Version 2 retains two 64-bit beats per column.  Version 3 stores the same
   * profiled signed 64-bit accumulator in one beat, removing redundant sign
   * extension traffic without changing the arithmetic. */
  logic signed [63:0] wide_q [0:15];
  logic [7:0] common_shift_q [0:15];
  logic [7:0] tile_shift_q, summary_shift_q, global_shift_q;
  logic [63:0] tile_max_q, summary_value_q, global_max_q;
  logic [94:0] scaled_max_q, scale_threshold_q;
  logic signed [15:0] output_code_q [0:15];

  logic [SCALE_LANES-1:0] mul_start, mul_ready, mul_valid, mul_overflow;
  logic [SCALE_LANES-1:0] mul_lane_active;
  logic mul_issue_ready, mul_response_valid;
  logic mul_narrow;
  logic signed [63:0] mul_value [0:SCALE_LANES-1];
  logic signed [94:0] mul_result [0:SCALE_LANES-1];
  logic [30:0] mul_multiplier [0:SCALE_LANES-1];
  logic signed [32:0] corrected_partial [0:SCALE_LANES-1];
  logic signed [32:0] corrected_partial_q [0:SCALE_LANES-1];
  logic signed [63:0] accum_candidate_q [0:SCALE_LANES-1];
  logic signed [63:0] shifted_product_q [0:SCALE_LANES-1];
  logic [7:0] accum_shift_q [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] accum_product_error_q;
  logic [SCALE_LANES-1:0] accum_error_q;
  logic [SCALE_LANES-1:0] shift_align_error_q;
  logic signed [79:0] shifted_existing_q [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] shifted_existing_overflow_q;
  /* ACCUM, TILE_MAX, row-output and RED3 alignments are mutually exclusive;
   * each lane shares one 80-bit variable shifter across those FSM states. */
  logic signed [79:0] scale_shift_operand [0:SCALE_LANES-1];
  /* MQR4 rejects an exponent alignment larger than 15.  Keep that full-width
   * range check in the control path, but expose only the legal 0..15 shift to
   * the datapath so synthesis does not build an 80-bit, 8-stage barrel shifter. */
  logic [3:0] scale_shift_amount [0:SCALE_LANES-1];
  logic signed [79:0] scale_shift_result [0:SCALE_LANES-1];
  logic signed [79:0] shifted_product [0:SCALE_LANES-1];
  logic signed [64:0] accum_sum [0:SCALE_LANES-1];
  logic signed [63:0] accum_candidate [0:SCALE_LANES-1];
  logic [7:0] accum_shift [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] accum_overflow;
  logic [63:0] aligned_input_magnitude [0:SCALE_LANES-1];
  logic [63:0] tile_align_operand_q [0:SCALE_LANES-1];
  logic [3:0] tile_align_amount_q [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] tile_align_range_error_q;
  logic [63:0] aligned_magnitude [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] align_overflow;
  logic [63:0] aligned_magnitude_q [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] align_overflow_q;
  logic [63:0] tile_pair_max_q [0:1];
  logic [63:0] tile_batch_max_q;
  logic [7:0] accum_batch_shift_max;
  logic [63:0] red_existing, red_incoming;
  logic red_overflow;
  logic [63:0] red_existing_q, red_incoming_q;
  logic red_overflow_q;
  logic [31:0] selected_output_scale;
  logic signed [63:0] final_aligned [0:SCALE_LANES-1];
  logic signed [63:0] final_aligned_q [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] final_align_overflow;
  logic [SCALE_LANES-1:0] final_align_overflow_q;
  logic signed [15:0] final_code [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] final_sat, final_round_overflow;
  logic [SCALE_LANES-1:0] rne_start, rne_ready, rne_valid;
  logic rne_issue_ready, rne_response_valid;
  logic [63:0] store_data;
  logic [7:0] store_strobe;
  logic [63:0] shift_store_data0, shift_store_data1;
  logic [7:0] shift_store_strobe0, shift_store_strobe1;
  logic [19:0] shift_byte_address;
  logic shift_second_q;
  logic signed [10:0] scale_exponent;

  wire [31:0] tile_index = desc_tile_base >> 4;
  wire task_fire = task_valid_i && task_ready_o;
  wire batch_rows_enabled = desc_rows > 1;
  wire [31:0] batch_row_next = {30'd0,batch_row_q}+32'd1;
  wire batch_row_last = batch_row_next >= desc_rows;
  /* Two compact-C images let Direct fill one 64-byte bank while SCRATCH
   * drains the other.  A 64-byte output region remains the compatible
   * single-buffer path for older descriptors. */
  wire double_scratch = desc_phase == 2'd1 && output_bytes >= 64'd128;
  wire [5:0] direct_descriptor_group =
    pipe_direct_pending_q || pipe_direct_inflight_q
      ? direct_group_q : group_q;

  /* Capture the execution fields with the command.  The full descriptor
   * validator continues to inspect desc_q, while the executor consumes these
   * stable registers instead of keeping wide decoder wires on request paths. */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      desc_first <= 1'b0;
      desc_last <= 1'b0;
      desc_compact_wide <= 1'b0;
      desc_phase <= 2'd0;
      desc_rows <= 3'd0;
      desc_n <= 20'd0;
      desc_k <= 13'd0;
      desc_tile_base <= 20'd0;
      desc_tile_cols <= 5'd0;
      desc_total_tiles <= 15'd0;
      weights_addr_base <= 20'd0;
      profile_addr_base <= 20'd0;
      output_addr_base <= 20'd0;
      activation_addr_base <= 20'd0;
      wide_addr_base <= 20'd0;
      shift_addr_base <= 20'd0;
      output_scale_addr_base <= 20'd0;
      state_addr_base <= 20'd0;
      summary_addr_base <= 20'd0;
      profile_bytes <= 64'd0;
      output_bytes <= 64'd0;
    end else if (task_fire) begin
      desc_first <= desc_i[32'h5c*8];
      desc_last <= desc_i[32'h5c*8+1];
      desc_compact_wide <= desc_i[7:0] == 8'd3 || desc_i[7:0] == 8'd4;
      desc_phase <= desc_i[32'h58*8 +: 2];
      desc_rows <= desc_i[32'h40*8 +: 3];
      desc_n <= desc_i[32'h44*8 +: 20];
      desc_k <= desc_i[32'h48*8 +: 13];
      desc_tile_base <= desc_i[32'h50*8 +: 20];
      desc_tile_cols <= desc_i[32'h54*8 +: 5];
      desc_total_tiles <= desc_i[32'hc4*8 +: 15];
      weights_addr_base <= desc_i[32'h10*8 +: 20];
      profile_addr_base <= desc_i[32'h18*8 +: 20];
      output_addr_base <= desc_i[32'h20*8 +: 20];
      activation_addr_base <= desc_i[32'h28*8 +: 20];
      wide_addr_base <= desc_i[32'h30*8 +: 20];
      shift_addr_base <= desc_i[32'h90*8 +: 20];
      output_scale_addr_base <= desc_i[32'ha0*8 +: 20];
      state_addr_base <= desc_i[32'hb8*8 +: 20];
      summary_addr_base <= desc_i[32'hc8*8 +: 20];
      profile_bytes <= desc_i[32'h70*8 +: 64];
      output_bytes <= desc_i[32'h78*8 +: 64];
    end
  end

  wire profile_req_fire = state_q == PROF_ENTRY && l1_req_valid_o &&
                          l1_req_ready_i;
  wire profile_rsp_fire = state_q == PROF_ENTRY && l1_rsp_valid_i &&
                          l1_rsp_ready_o;
  wire profile_header_req_fire = state_q == PROF_HEAD && l1_req_valid_o &&
                                 l1_req_ready_i;
  wire profile_header_rsp_fire = state_q == PROF_HEAD && l1_rsp_valid_i &&
                                 l1_rsp_ready_o;
  wire state_req_fire = state_q == STATE0 && l1_req_valid_o &&
                        l1_req_ready_i;
  wire state_rsp_fire = state_q == STATE0 && l1_rsp_valid_i &&
                        l1_rsp_ready_o;
  wire scratch_req_fire = state_q == SCRATCH && l1_req_valid_o &&
                          l1_req_ready_i;
  wire scratch_rsp_fire = state_q == SCRATCH && l1_rsp_valid_i &&
                          l1_rsp_ready_o;
  wire activation_req_fire = state_q == ACT_SUM && l1_req_valid_o &&
                             l1_req_ready_i;
  wire activation_rsp_fire = state_q == ACT_SUM && l1_rsp_valid_i &&
                             l1_rsp_ready_o;
  wire wide_req_fire = state_q == WIDE_LO && l1_req_valid_o &&
                       l1_req_ready_i;
  wire wide_rsp_fire = state_q == WIDE_LO && l1_rsp_valid_i &&
                       l1_rsp_ready_o;
  wire final_wide_req_fire = state_q == FIN_WIDE0 && l1_req_valid_o &&
                             l1_req_ready_i;
  wire final_wide_rsp_fire = state_q == FIN_WIDE0 && l1_rsp_valid_i &&
                             l1_rsp_ready_o;
  wire accum_meta_req_fire = state_q == SHIFT_WR && l1_req_valid_o &&
                             l1_req_ready_i;
  wire accum_meta_rsp_fire = state_q == SHIFT_WR && l1_rsp_valid_i &&
                             l1_rsp_ready_o;
  /* Walk profile groups with a registered base.  Recomputing
   * (group * beats_per_group + request) * 8 on every request put a variable
   * multiplier and six carry blocks directly in the L1 address path. */
  wire [19:0] profile_stream_addr = profile_group_addr_q+
    ({15'd0,profile_req_q}<<3);
  wire [19:0] profile_header_stream_addr = profile_addr_q+
    ({16'd0,profile_header_req_q}<<3);
  wire [2:0] state_stream_beat = state_req_q == 0 ? 3'd0 :
                                 state_req_q == 1 ? 3'd1 :
                                 state_req_q == 2 ? 3'd3 :
                                 state_req_q == 3 ? 3'd6 : 3'd7;
  wire [19:0] state_stream_addr = state_addr+
    ({17'd0,state_stream_beat}<<3);
  wire [19:0] scratch_stream_addr = output_addr+
    (double_scratch ? ({19'd0,group_q[0]}<<6) : 20'd0)+
    ({16'd0,scratch_req_q}<<3);
  wire [19:0] activation_stream_addr = activation_addr+
    {7'd0,group_q,activation_req_q[3:0],3'b000};
  wire [5:0] wide_beat_count = desc_compact_wide
    ? {1'b0,desc_tile_cols[4:0]} : {desc_tile_cols[4:0],1'b0};
  wire [19:0] wide_stream_addr = wide_addr+({14'd0,wide_req_q}<<3);
  wire [3:0] wide_stream_column = desc_compact_wide
    ? wide_req_q[3:0] : wide_req_q[4:1];
  wire [63:0] wide_stream_data = !desc_compact_wide && wide_req_q[0]
    ? {64{wide_q[wide_stream_column][63]}}
    : wide_q[wide_stream_column][63:0];
  wire [4:0] final_columns_remaining = desc_tile_cols[4:0]-column_q;
  wire [2:0] final_batch_columns = final_columns_remaining >=
    SCALE_LANE_COUNT ? 3'd4 : final_columns_remaining[2:0];
  wire [3:0] final_wide_beat_count = desc_compact_wide
    ? {1'b0,final_batch_columns} : {final_batch_columns,1'b0};
  wire [3:0] final_wide_req_column = desc_compact_wide
    ? final_wide_req_q : {1'b0,final_wide_req_q[3:1]};
  wire [3:0] final_wide_rsp_column = desc_compact_wide
    ? final_wide_rsp_q : {1'b0,final_wide_rsp_q[3:1]};
  wire [19:0] final_wide_stream_addr = wide_addr+
    (desc_compact_wide
      ? (({15'd0,column_q}+{16'd0,final_wide_req_column})<<3)
      : (({15'd0,column_q}+{16'd0,final_wide_req_column})<<4)+
        ({19'd0,final_wide_req_q[0]}<<3));
  wire final_wide_high_invalid = !desc_compact_wide &&
    final_wide_rsp_q[0] && l1_rsp_rdata_i !=
      {64{wide_q[column_q[3:0]+final_wide_rsp_column][63]}};
  wire [3:0] accum_shift_beat_count = desc_tile_cols > 8 ? 4'd2 : 4'd1;
  wire [3:0] accum_meta_beat_count = accum_shift_beat_count+4'd5;
  wire accum_meta_req_is_shift = accum_meta_req_q < accum_shift_beat_count;
  wire accum_meta_rsp_is_shift = accum_meta_rsp_q < accum_shift_beat_count;
  wire [3:0] accum_meta_req_index = accum_meta_req_q-
    accum_shift_beat_count;
  wire [3:0] accum_meta_rsp_index = accum_meta_rsp_q-
    accum_shift_beat_count;
  wire [19:0] accum_meta_req_addr = accum_meta_req_is_shift
    ? shift_addr+({16'd0,accum_meta_req_q}<<3)
    : accum_meta_req_index < 4
      ? summary_addr+({5'd0,tile_index[14:0]}<<5)+
        ({16'd0,accum_meta_req_index}<<3)
      : state_addr+20'd48;
  wire [19:0] accum_meta_rsp_addr = accum_meta_rsp_is_shift
    ? shift_addr+({16'd0,accum_meta_rsp_q}<<3)
    : accum_meta_rsp_index < 4
      ? summary_addr+({5'd0,tile_index[14:0]}<<5)+
        ({16'd0,accum_meta_rsp_index}<<3)
      : state_addr+20'd48;
  wire [63:0] accum_meta_req_data = accum_meta_req_is_shift
    ? (accum_meta_req_q == 0 ? shift_store_data0 : shift_store_data1)
    : accum_meta_req_index == 0
      ? {27'd0,desc_tile_cols,12'd0,desc_tile_base}
    : accum_meta_req_index == 1 ? {56'd0,tile_shift_q}
    : accum_meta_req_index == 2 ? tile_max_q
    : accum_meta_req_index == 3 ? 64'd0
    : {reduce_count_q,tile_index+1'b1};
  wire [7:0] accum_meta_req_strobe = accum_meta_req_is_shift
    ? (accum_meta_req_q == 0 ? shift_store_strobe0 : shift_store_strobe1)
    : 8'hff;
  wire [7:0] compact_shift0 = profile_base_shift_q+
    {4'd0,l1_rsp_rdata_i[31:28]};
  wire [7:0] compact_shift1 = profile_base_shift_q+
    {4'd0,l1_rsp_rdata_i[63:60]};
  wire compact_entry0_invalid = l1_rsp_rdata_i[23] ||
    compact_shift0 == 0 || compact_shift0 > 63;
  wire compact_entry1_invalid = l1_rsp_rdata_i[55] ||
    compact_shift1 == 0 || compact_shift1 > 63;
  wire legacy_entry_invalid = l1_rsp_rdata_i[31] ||
    !l1_rsp_rdata_i[30] || l1_rsp_rdata_i[6:0] != 7'd0 ||
    l1_rsp_rdata_i[39:32] == 0 ||
    l1_rsp_rdata_i[39:32] > 63 || $signed(l1_rsp_rdata_i[47:40]) < -8 ||
    $signed(l1_rsp_rdata_i[47:40]) > 7 || l1_rsp_rdata_i[63:48] != 0;
  wire compact_has_entry1 =
    ({profile_rsp_q,1'b1} < {1'b0,profile_tile_cols_q});
  wire signed [31:0] activation_beat_sum =
    {{24{l1_rsp_rdata_i[7]}},l1_rsp_rdata_i[7:0]}+
    {{24{l1_rsp_rdata_i[15]}},l1_rsp_rdata_i[15:8]}+
    {{24{l1_rsp_rdata_i[23]}},l1_rsp_rdata_i[23:16]}+
    {{24{l1_rsp_rdata_i[31]}},l1_rsp_rdata_i[31:24]}+
    {{24{l1_rsp_rdata_i[39]}},l1_rsp_rdata_i[39:32]}+
    {{24{l1_rsp_rdata_i[47]}},l1_rsp_rdata_i[47:40]}+
    {{24{l1_rsp_rdata_i[55]}},l1_rsp_rdata_i[55:48]}+
    {{24{l1_rsp_rdata_i[63]}},l1_rsp_rdata_i[63:56]};
  /* The descriptor limits this product to 38 groups by 16 columns.  Capture
   * that narrow count before descriptor validation reaches the profile
   * header, then use shifts for the 4/8-byte formats.  Keeping the original
   * 64-bit expression here made Vivado build two DSP levels and a long carry
   * chain directly into the FSM state register. */
  wire [13:0] required_profile_bytes = profile_compact_q
    ? required_profile_bytes_compact_q
    : required_profile_bytes_legacy_q;
  wire profile_entry_invalid = profile_compact_q
    ? (compact_entry0_invalid ||
       (compact_has_entry1 && compact_entry1_invalid))
    : legacy_entry_invalid;
  wire profile_header_invalid =
    (profile_header_rsp_q == 0 &&
      (l1_rsp_rdata_i[31:0] != MQR4_MAGIC ||
       (l1_rsp_rdata_i[63:32] != 32'd2 &&
        l1_rsp_rdata_i[63:32] != 32'd3))) ||
    (profile_header_rsp_q == 1 &&
      (l1_rsp_rdata_i[31:0] != 32'd128 ||
       l1_rsp_rdata_i[63:32] != {26'd0,group_count_q})) ||
    (profile_header_rsp_q == 2 &&
      (l1_rsp_rdata_i[31:0] != desc_n ||
       (profile_compact_q
         ? (l1_rsp_rdata_i[63:32] == 0 || l1_rsp_rdata_i[63:32] > 63)
         : l1_rsp_rdata_i[63:32] != 0))) ||
    (profile_header_rsp_q == 3 &&
      (l1_rsp_rdata_i[31:0] != 0 ||
       l1_rsp_rdata_i[63:32] != (profile_compact_q ? 32'd4 : 32'd8) ||
       profile_bytes_q < {50'd0,required_profile_bytes})) ||
    (profile_header_rsp_q >= 4 && l1_rsp_rdata_i != 0);
  wire state_header_invalid =
    (state_rsp_q == 0 &&
      (l1_rsp_rdata_i[31:0] != M4TS_MAGIC ||
       l1_rsp_rdata_i[63:32] != 32'd2)) ||
    (state_rsp_q == 1 &&
      ((l1_rsp_rdata_i[31:0] & M4TS_READY) == 0 ||
       l1_rsp_rdata_i[63:32] != desc_total_tiles)) ||
    (state_rsp_q == 2 && desc_phase != 2'd1 &&
      (l1_rsp_rdata_i[31] || !l1_rsp_rdata_i[30] ||
       l1_rsp_rdata_i[6:0] != 7'd0 ||
       l1_rsp_rdata_i[39:32] == 0 || l1_rsp_rdata_i[39:32] > 63));
  wire unused_command_id = ^{command_id_i, output_bytes[63:6]};

  function automatic logic [19:0] row_offset20(
    input logic [31:0] stride,
    input logic [1:0] row
  );
    begin
      case (row)
        2'd0: row_offset20 = 20'd0;
        2'd1: row_offset20 = stride[19:0];
        2'd2: row_offset20 = {stride[18:0],1'b0};
        default: row_offset20 = {stride[18:0],1'b0}+stride[19:0];
      endcase
    end
  endfunction

  /* Only the fields consumed by the executor are named here; descriptor
   * validation still covers the complete frozen ABI in the decoder. */
  /* verilator lint_off PINCONNECTEMPTY */
  npu_matrix_mqr4_desc_decode u_desc_decode (
    .desc_i(desc_q), .valid_o(desc_valid), .v2_o(),
    .compact_wide_o(), .phase_o(), .first_o(), .last_o(),
    .rows_o(), .n_o(), .k_o(), .tile_base_o(), .tile_cols_o(),
    .total_tiles_o(), .source_addr_o(),
    .weights_addr_o(), .profile_addr_o(), .output_addr_o(), .activation_addr_o(),
    .wide_addr_o(), .common_shift_addr_o(),
    .bias_addr_o(), .output_scale_addr_o(),
    .state_addr_o(), .summary_addr_o(),
    .source_bytes_o(), .weights_bytes_o(), .profile_bytes_o(),
    .output_bytes_o(), .activation_bytes_o(), .wide_bytes_o(),
    .state_bytes_o(), .summary_bytes_o(), .summary_stride_o()
  );
  always @* begin
    batch_activation_stride = (desc_k+32'd7)&32'hffff_fff8;
    batch_output_stride = (desc_n*32'd2+32'd7)&32'hffff_fff8;
    batch_wide_stride = desc_n<<3;
    batch_shift_stride = (desc_n+32'd7)&32'hffff_fff8;
    batch_summary_stride = desc_total_tiles<<5;
    output_row_offset = batch_rows_enabled && desc_phase == 2'd3
      ? row_offset20(batch_output_stride,batch_row_q) : 20'd0;
    activation_row_offset = batch_rows_enabled
      ? row_offset20(batch_activation_stride,batch_row_q) : 20'd0;
    wide_row_offset = batch_rows_enabled
      ? row_offset20(batch_wide_stride,batch_row_q) : 20'd0;
    shift_row_offset = batch_rows_enabled
      ? row_offset20(batch_shift_stride,batch_row_q) : 20'd0;
    state_row_offset = batch_rows_enabled
      ? row_offset20(32'd64,batch_row_q) : 20'd0;
    summary_row_offset = batch_rows_enabled
      ? row_offset20(batch_summary_stride,batch_row_q) : 20'd0;
    scale_row_offset = batch_rows_enabled
      ? row_offset20(32'd4,batch_row_q) : 20'd0;
    weights_addr = weights_addr_base;
    profile_addr = profile_addr_base;
    output_addr = output_addr_base+output_row_offset;
    activation_addr = activation_addr_base+activation_row_offset;
    wide_addr = wide_addr_base+wide_row_offset;
    shift_addr = shift_addr_base+shift_row_offset;
    output_scale_addr = output_scale_addr_base+scale_row_offset;
    state_addr = state_addr_base+state_row_offset;
    summary_addr = summary_addr_base+summary_row_offset;
  end
  npu_sync_sdp_ram #(.WIDTH(32), .DEPTH(64)) u_activation_sum_cache (
    .clk_i(clk_i),
    .write_valid_i(activation_rsp_fire && activation_rsp_q == 5'd15 &&
                   l1_rsp_status_i == 0 && !activation_error_q),
    .write_addr_i(group_q),
    .write_data_i(activation_sum_q+activation_beat_sum),
    .read_valid_i(state_q == PROF_ENTRY && profile_rsp_fire &&
                  profile_rsp_q+5'd1 >= profile_beat_count_q &&
                  activation_sum_cache_hit_q && !profile_error_q &&
                  l1_rsp_status_i == 0 && !profile_entry_invalid),
    .read_addr_i(group_q),
    .read_data_o(activation_sum_cache_rdata)
  );
  /* verilator lint_on PINCONNECTEMPTY */
  generate
    for (genvar scale_lane=0; scale_lane<SCALE_LANES; scale_lane++) begin : g_scale_lane
      npu_matrix_mqr4_scale_mul u_scale_mul (
        .clk_i(clk_i), .reset_n(reset_n), .start_i(mul_start[scale_lane]),
        .narrow_i(mul_narrow),
        .value_i(mul_value[scale_lane]),
        .multiplier_i(mul_multiplier[scale_lane]),
        .ready_o(mul_ready[scale_lane]),
        .result_valid_o(mul_valid[scale_lane]),
        .result_o(mul_result[scale_lane]),
        .overflow_o(mul_overflow[scale_lane])
      );
      npu_matrix_mqr4_final_rne u_final_rne (
        .clk_i(clk_i), .reset_n(reset_n), .start_i(rne_start[scale_lane]),
        .raw_i(mul_result[scale_lane]), .output_shift_i(output_shift_q),
        .ready_o(rne_ready[scale_lane]),
        .result_valid_o(rne_valid[scale_lane]),
        .code_o(final_code[scale_lane]),
        .saturated_o(final_sat[scale_lane]),
        .overflow_o(final_round_overflow[scale_lane])
      );
    end
  endgenerate

  assign task_supported_o = opcode_i == NPU_MATRIX_MQR4_GEMM;
  assign task_ready_o = state_q == IDLE;
  assign done_valid_o = state_q == DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_q;
  assign done_progress_o = progress_q;
  /* Profile entries are an ordered 64-bit stream.  The ordinary L1 port can
   * retain multiple accepted requests, so keep requests flowing while the
   * preceding responses fill the 16-entry register file.  All other controller
   * traffic keeps the conservative single-outstanding MEM_REQ/MEM_WAIT path. */
  assign l1_req_valid_o = state_q == MEM_REQ ||
                         (state_q == STATE0 && !state_error_q &&
                           state_req_q < 3'd5) ||
                         (state_q == PROF_HEAD && !profile_header_error_q &&
                           profile_header_req_q < 4'd8) ||
                         (state_q == PROF_ENTRY && !profile_error_q &&
                           profile_req_q < profile_beat_count_q) ||
                         (state_q == SCRATCH && !scratch_error_q &&
                           scratch_req_q < 4'd8) ||
                         (state_q == ACT_SUM && !activation_error_q &&
                           activation_req_q < 5'd16) ||
                         (state_q == WIDE_LO && !wide_error_q &&
                           wide_req_q < wide_beat_count) ||
                         (state_q == FIN_WIDE0 && !final_wide_error_q &&
                           final_wide_req_q < final_wide_beat_count) ||
                         (state_q == SHIFT_WR && !accum_meta_error_q &&
                           accum_meta_req_q < accum_meta_beat_count);
  wire sel_state0 = state_q == STATE0;
  wire sel_prof_head = state_q == PROF_HEAD;
  wire sel_prof_entry = state_q == PROF_ENTRY;
  wire sel_scratch = state_q == SCRATCH;
  wire sel_act_sum = state_q == ACT_SUM;
  wire sel_wide_lo = state_q == WIDE_LO;
  wire sel_final_wide = state_q == FIN_WIDE0;
  wire sel_shift_wr = state_q == SHIFT_WR;
  wire sel_mem_default = !(sel_state0 || sel_prof_head || sel_prof_entry ||
                           sel_scratch || sel_act_sum || sel_wide_lo ||
                           sel_final_wide || sel_shift_wr);
  /* These states are mutually exclusive by construction.  Decode the bus
   * source once and OR masked terms, avoiding priority mux chains on the
   * wide L1 request payload. */
  assign l1_req_write_o = (sel_wide_lo || sel_shift_wr) ||
                          (sel_mem_default && mem_write_q);
  assign l1_req_addr_o =
      ({20{sel_state0}}      & state_stream_addr) |
      ({20{sel_prof_head}}   & profile_header_stream_addr) |
      ({20{sel_prof_entry}}  & profile_stream_addr) |
      ({20{sel_scratch}}    & scratch_stream_addr) |
      ({20{sel_act_sum}}    & activation_stream_addr) |
      ({20{sel_wide_lo}}    & wide_stream_addr) |
      ({20{sel_final_wide}} & final_wide_stream_addr) |
      ({20{sel_shift_wr}}   & accum_meta_req_addr) |
      ({20{sel_mem_default}}& mem_addr_q);
  assign l1_req_wdata_o =
      ({64{sel_wide_lo}}     & wide_stream_data) |
      ({64{sel_shift_wr}}    & accum_meta_req_data) |
      ({64{sel_mem_default}} & mem_wdata_q);
  assign l1_req_wstrb_o =
      ({8{sel_wide_lo}}     & 8'hff) |
      ({8{sel_shift_wr}}    & accum_meta_req_strobe) |
      ({8{sel_mem_default}} & mem_wstrb_q);
  assign l1_rsp_ready_o = state_q == MEM_WAIT || state_q == STATE0 ||
                          state_q == PROF_HEAD ||
                          state_q == PROF_ENTRY ||
                          state_q == SCRATCH || state_q == ACT_SUM ||
                          state_q == WIDE_LO || state_q == FIN_WIDE0 ||
                          state_q == SHIFT_WR;
  assign direct_task_valid_o = state_q == DIRECT_REQ ||
                               pipe_direct_pending_q;
  assign direct_done_ready_o = state_q == DIRECT_WAIT ||
                               pipe_direct_inflight_q;
  assign direct_active_o = direct_task_valid_o || direct_done_ready_o;

  always @* begin
    direct_desc_o = '0;
    direct_desc_o[7:0] = 8'd1;
    direct_desc_o[15:8] = 8'd2;
    direct_desc_o[31:16] = 16'd256;
    direct_desc_o[16'h08*8 +: 64] =
      {44'd0, activation_addr +
       ({14'd0,direct_descriptor_group} << 7)};
    direct_desc_o[16'h10*8 +: 64] =
      {44'd0, weights_addr +
       ({14'd0,direct_descriptor_group} << 10)};
    direct_desc_o[16'h20*8 +: 64] =
      {44'd0,output_addr+
       (double_scratch ? ({19'd0,direct_descriptor_group[0]}<<6) : 20'd0)};
    direct_desc_o[16'h38*8 +: 32] = 32'h0000_00a1;
    direct_desc_o[16'h40*8 +: 32] = 32'd1;
    direct_desc_o[16'h44*8 +: 32] = desc_tile_cols;
    direct_desc_o[16'h48*8 +: 32] = 32'd128;
    direct_desc_o[16'h4c*8 +: 32] = 32'd1;
    direct_desc_o[16'h50*8 +: 32] = 32'd1;
    direct_desc_o[16'h54*8 +: 32] = desc_tile_cols;
    direct_desc_o[16'h58*8 +: 32] = 32'd128;
    direct_desc_o[16'h5c*8 +: 32] = 32'h0000_0380;
    direct_desc_o[16'h60*8 +: 32] = 32'd128;
    direct_desc_o[16'h64*8 +: 32] = 32'd1024;
    direct_desc_o[16'h68*8 +: 32] = 32'd64;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= IDLE;
      mem_resume_q <= IDLE;
      desc_q <= '0;
      desc_valid_q <= 1'b0;
      mem_write_q <= 1'b0;
      mem_addr_q <= '0;
      mem_wdata_q <= '0;
      mem_wstrb_q <= '0;
      mem_rdata_q <= '0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_q <= '0;
      progress_q <= '0;
      state_flags_q <= '0;
      state_total_q <= '0;
      accum_count_q <= '0;
      reduce_count_q <= '0;
      final_count_q <= '0;
      output_scale_bits_q <= '0;
      shift_second_q <= 1'b0;
      control_beat_q <= '0;
      activation_multiplier_q <= '0;
      activation_shift_q <= '0;
      row_shift_q <= '0;
      output_shift_q <= '0;
      group_count_q <= '0;
      group_q <= '0;
      direct_group_q <= '0;
      pipe_direct_pending_q <= 1'b0;
      pipe_direct_inflight_q <= 1'b0;
      pipe_direct_done_q <= 1'b0;
      pipe_direct_status_q <= NPU_STATUS_SUCCESS;
      pipe_direct_fault_q <= '0;
      pipe_direct_result_q <= '0;
      context_before_scratch_q <= 1'b0;
      column_q <= '0;
      profile_req_q <= '0;
      profile_rsp_q <= '0;
      profile_error_q <= 1'b0;
      profile_header_req_q <= '0;
      profile_header_rsp_q <= '0;
      profile_header_error_q <= 1'b0;
      state_req_q <= '0;
      state_rsp_q <= '0;
      state_error_q <= 1'b0;
      activation_req_q <= '0;
      activation_rsp_q <= '0;
      activation_error_q <= 1'b0;
      scratch_req_q <= '0;
      scratch_rsp_q <= '0;
      scratch_error_q <= 1'b0;
      wide_req_q <= '0;
      wide_rsp_q <= '0;
      wide_error_q <= 1'b0;
      final_wide_req_q <= '0;
      final_wide_rsp_q <= '0;
      final_wide_error_q <= 1'b0;
      accum_meta_req_q <= '0;
      accum_meta_rsp_q <= '0;
      accum_meta_error_q <= 1'b0;
      profile_compact_q <= 1'b0;
      profile_base_shift_q <= '0;
      profile_bytes_q <= '0;
      profile_entry_count_q <= '0;
      required_profile_bytes_compact_q <= 14'd64;
      required_profile_bytes_legacy_q <= 14'd64;
      profile_tile_cols_q <= '0;
      profile_beat_count_q <= '0;
      profile_addr_q <= '0;
      profile_group_addr_q <= '0;
      beat_q <= '0;
      reduce_tile_q <= '0;
      activation_sum_q <= '0;
      activation_sum_cache_k_q <= '0;
      activation_sum_cache_valid_q <= 1'b0;
      activation_sum_cache_hit_q <= 1'b0;
      tile_shift_q <= '0;
      summary_shift_q <= '0;
      global_shift_q <= '0;
      tile_max_q <= '0;
      summary_value_q <= '0;
      global_max_q <= '0;
      scaled_max_q <= '0;
      scale_threshold_q <= '0;
      for (integer lane=0; lane<16; lane=lane+1) begin
        partial_q[lane] <= '0;
        weight_multiplier_q[lane] <= '0;
        weight_shift_q[lane] <= '0;
        weight_zero_q[lane] <= '0;
        wide_q[lane] <= '0;
        common_shift_q[lane] <= '0;
        output_code_q[lane] <= '0;
      end
      accum_error_q <= '0;
      accum_product_error_q <= '0;
      shift_align_error_q <= '0;
      align_overflow_q <= '0;
      final_align_overflow_q <= '0;
      tile_align_range_error_q <= '0;
      for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
        corrected_partial_q[lane] <= '0;
        shifted_existing_q[lane] <= '0;
        accum_candidate_q[lane] <= '0;
        shifted_product_q[lane] <= '0;
        accum_shift_q[lane] <= '0;
        aligned_magnitude_q[lane] <= '0;
        tile_align_operand_q[lane] <= '0;
        tile_align_amount_q[lane] <= '0;
        final_aligned_q[lane] <= '0;
      end
      tile_pair_max_q[0] <= '0;
      tile_pair_max_q[1] <= '0;
      tile_batch_max_q <= '0;
      shifted_existing_overflow_q <= '0;
    end else begin
      /* After the current group's compact-C image has been captured, the
       * Direct array may produce the following group while the single scale
       * bank consumes the captured partials.  Keep the child transaction
       * state independent from the main FSM so task and completion
       * backpressure cannot lose either handshake. */
      if (pipe_direct_pending_q && direct_task_ready_i) begin
        pipe_direct_pending_q <= 1'b0;
        pipe_direct_inflight_q <= 1'b1;
      end
      if (pipe_direct_inflight_q && direct_done_valid_i) begin
        pipe_direct_inflight_q <= 1'b0;
        pipe_direct_done_q <= 1'b1;
        pipe_direct_status_q <= direct_done_status_i;
        pipe_direct_fault_q <= direct_done_fault_addr_i;
        pipe_direct_result_q <= direct_result_i;
      end
      case (state_q)
        IDLE: begin
          status_q <= NPU_STATUS_SUCCESS;
          fault_q <= '0;
          progress_q <= '0;
          mem_write_q <= 1'b0;
          pipe_direct_pending_q <= 1'b0;
          pipe_direct_inflight_q <= 1'b0;
          pipe_direct_done_q <= 1'b0;
          context_before_scratch_q <= 1'b0;
          batch_row_q <= 0;
          if (task_fire) begin
            desc_q <= desc_i;
            state_q <= CHECK;
          end
        end
        CHECK: begin
          /* Register the potentially broad descriptor contract before it
           * controls memory/FSM enables.  VALIDATE is an intentional timing
           * boundary; one setup cycle is immaterial beside tile execution. */
          desc_valid_q <= desc_valid;
          group_count_q <= desc_k[12:7];
          profile_bytes_q <= profile_bytes;
          profile_entry_count_q <=
            desc_k[12:7] * desc_tile_cols[4:0];
          profile_tile_cols_q <= desc_tile_cols[4:0];
          profile_addr_q <= profile_addr;
          batch_row_q <= 0;
          state_q <= VALIDATE;
        end
        VALIDATE: begin
          /* Profile length is checked several dozen cycles after descriptor
           * capture. Compute both wire formats here so the header-response
           * FSM only sees a registered size and a compare. */
          required_profile_bytes_compact_q <= 14'd64 +
            (({8'd0,group_count_q}*
              {9'd0,((profile_tile_cols_q+5'd1)>>1)})<<3);
          required_profile_bytes_legacy_q <=
            14'd64 + {profile_entry_count_q,3'b000};
          if (!desc_valid_q) begin
            status_q <= NPU_STATUS_BAD_DESC;
            state_q <= DONE;
          end else begin
            state_req_q <= 0;
            state_rsp_q <= 0;
            state_error_q <= 1'b0;
            state_q <= STATE0;
          end
        end
        MEM_REQ: if (l1_req_ready_i) state_q <= MEM_WAIT;
        MEM_WAIT: if (l1_rsp_valid_i) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_q <= {28'd0,mem_addr_q};
            if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
              pipe_direct_pending_q <= 1'b0;
              state_q <= PIPE_ABORT;
            end else state_q <= DONE;
          end else begin
            mem_rdata_q <= l1_rsp_rdata_i;
            state_q <= mem_resume_q;
          end
        end
        STATE0: begin
          if (state_req_fire)
            state_req_q <= state_req_q+1'b1;
          if (state_rsp_fire) begin
            state_rsp_q <= state_rsp_q+1'b1;
            if (!state_error_q) begin
              if (l1_rsp_status_i != 0) begin
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_q <= {28'd0,state_addr+
                  ((state_rsp_q == 0 ? 20'd0 :
                    state_rsp_q == 1 ? 20'd1 :
                    state_rsp_q == 2 ? 20'd3 :
                    state_rsp_q == 3 ? 20'd6 : 20'd7)<<3)};
                state_error_q <= 1'b1;
              end else if (state_header_invalid) begin
                status_q <= NPU_STATUS_BAD_DESC;
                state_error_q <= 1'b1;
              end else begin
                case (state_rsp_q)
                  1: begin
                    state_flags_q <= l1_rsp_rdata_i[31:0];
                    state_total_q <= l1_rsp_rdata_i[63:32];
                  end
                  2: begin
                    control_beat_q <= l1_rsp_rdata_i;
                    activation_multiplier_q <= l1_rsp_rdata_i[30:0];
                    activation_shift_q <= l1_rsp_rdata_i[39:32];
                    row_shift_q <= l1_rsp_rdata_i[47:40];
                    output_shift_q <= l1_rsp_rdata_i[55:48];
                  end
                  3: begin
                    accum_count_q <= l1_rsp_rdata_i[31:0];
                    reduce_count_q <= l1_rsp_rdata_i[63:32];
                  end
                  4: begin
                    final_count_q <= l1_rsp_rdata_i[31:0];
                    output_scale_bits_q <= l1_rsp_rdata_i[63:32];
                  end
                  default: begin end
                endcase
              end
            end
            if (state_error_q || l1_rsp_status_i != 0 ||
                state_header_invalid) begin
              if (state_rsp_q+1'b1 ==
                  state_req_q+{2'd0,state_req_fire}) begin
                if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
                  pipe_direct_pending_q <= 1'b0;
                  state_q <= PIPE_ABORT;
                end else state_q <= DONE;
              end
            end else if (state_rsp_q == 3'd4) begin
              case (desc_phase)
                2'd1: state_q <= ACC_CHECK;
                2'd2: state_q <= RED_CHECK;
                2'd3: state_q <= FIN_CHECK;
                default: begin
                  status_q <= NPU_STATUS_BAD_DESC;
                  state_q <= DONE;
                end
              endcase
            end
          end
        end

        ACC_CHECK: begin
          if (accum_count_q != tile_index ||
              desc_first != (tile_index == 0)) begin
            status_q <= NPU_STATUS_BAD_DESC;
            state_q <= DONE;
          end else begin
            activation_sum_cache_hit_q <=
              !desc_first && activation_sum_cache_valid_q &&
              activation_sum_cache_k_q == desc_k;
            if (desc_first || activation_sum_cache_k_q != desc_k) begin
              activation_sum_cache_valid_q <= 1'b0;
              activation_sum_cache_k_q <= desc_k;
            end
            group_q <= 0;
            column_q <= 0;
            tile_shift_q <= 0;
            for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
              accum_shift_q[lane] <= 0;
            profile_header_req_q <= 0;
            profile_header_rsp_q <= 0;
            profile_header_error_q <= 1'b0;
            state_q <= PROF_HEAD;
          end
        end
        PROF_HEAD: begin
          if (profile_header_req_fire)
            profile_header_req_q <= profile_header_req_q+1'b1;
          if (profile_header_rsp_fire) begin
            profile_header_rsp_q <= profile_header_rsp_q+1'b1;
            if (!profile_header_error_q) begin
              if (l1_rsp_status_i != 0) begin
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_q <= {28'd0,profile_addr_q+
                  ({16'd0,profile_header_rsp_q}<<3)};
                profile_header_error_q <= 1'b1;
              end else if (profile_header_invalid) begin
                status_q <= NPU_STATUS_BAD_DESC;
                profile_header_error_q <= 1'b1;
              end else begin
                if (profile_header_rsp_q == 0)
                  profile_compact_q <= l1_rsp_rdata_i[63:32] == 32'd3;
                if (profile_header_rsp_q == 2)
                  profile_base_shift_q <= l1_rsp_rdata_i[39:32];
              end
            end
            if (profile_header_error_q || l1_rsp_status_i != 0 ||
                profile_header_invalid) begin
              if (profile_header_rsp_q+1'b1 ==
                  profile_header_req_q+{3'd0,profile_header_req_fire}) begin
                if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
                  pipe_direct_pending_q <= 1'b0;
                  state_q <= PIPE_ABORT;
                end else state_q <= DONE;
              end
            end else if (profile_header_rsp_q == 4'd7) begin
              profile_req_q <= 0;
              profile_rsp_q <= 0;
              profile_error_q <= 1'b0;
              profile_beat_count_q <= profile_compact_q
                ? ((profile_tile_cols_q+5'd1)>>1) : profile_tile_cols_q;
              profile_group_addr_q <= profile_addr_q+20'd64;
              state_q <= PROF_ENTRY;
            end
          end
        end
        PROF_ENTRY: begin
          if (profile_req_fire)
            profile_req_q <= profile_req_q+1'b1;
          if (profile_rsp_fire) begin
            profile_rsp_q <= profile_rsp_q+1'b1;
            if (!profile_error_q) begin
              if (l1_rsp_status_i != 0) begin
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_q <= {28'd0,profile_group_addr_q+
                  ({15'd0,profile_rsp_q}<<3)};
                profile_error_q <= 1'b1;
              end else if (profile_entry_invalid) begin
                status_q <= NPU_STATUS_BAD_DESC;
                profile_error_q <= 1'b1;
              end else begin
                if (profile_compact_q) begin
                  weight_multiplier_q[{profile_rsp_q[2:0],1'b0}] <=
                    {1'b1,l1_rsp_rdata_i[22:0],7'd0};
                  weight_shift_q[{profile_rsp_q[2:0],1'b0}] <=
                    compact_shift0;
                  weight_zero_q[{profile_rsp_q[2:0],1'b0}] <=
                    {{4{l1_rsp_rdata_i[27]}},l1_rsp_rdata_i[27:24]};
                  if (compact_has_entry1) begin
                    weight_multiplier_q[{profile_rsp_q[2:0],1'b0}+1'b1] <=
                      {1'b1,l1_rsp_rdata_i[54:32],7'd0};
                    weight_shift_q[{profile_rsp_q[2:0],1'b0}+1'b1] <=
                      compact_shift1;
                    weight_zero_q[{profile_rsp_q[2:0],1'b0}+1'b1] <=
                      {{4{l1_rsp_rdata_i[59]}},l1_rsp_rdata_i[59:56]};
                  end
                end else begin
                  weight_multiplier_q[profile_rsp_q[3:0]] <=
                    l1_rsp_rdata_i[30:0];
                  weight_shift_q[profile_rsp_q[3:0]] <=
                    l1_rsp_rdata_i[39:32];
                  weight_zero_q[profile_rsp_q[3:0]] <=
                    l1_rsp_rdata_i[47:40];
                end
              end
            end

            /* A bad response may coincide with one final accepted request.
             * Stop issuing immediately after that edge and drain every already
             * accepted response before DONE, preserving the shared L1 stream. */
            if (profile_error_q || l1_rsp_status_i != 0 ||
                profile_entry_invalid) begin
              if (profile_rsp_q+1'b1 ==
                  profile_req_q+{4'd0,profile_req_fire}) begin
                if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
                  pipe_direct_pending_q <= 1'b0;
                  state_q <= PIPE_ABORT;
                end else state_q <= DONE;
              end
            end else if (profile_rsp_q+5'd1 >= profile_beat_count_q) begin
              column_q <= 0;
              beat_q <= 0;
              if (activation_sum_cache_hit_q) begin
                state_q <= CACHE_SUM;
              end else begin
                activation_sum_q <= 0;
                activation_req_q <= 0;
                activation_rsp_q <= 0;
                activation_error_q <= 1'b0;
                state_q <= ACT_SUM;
              end
            end
          end
        end
        ACT_SUM: begin
          if (activation_req_fire)
            activation_req_q <= activation_req_q+1'b1;
          if (activation_rsp_fire) begin
            activation_rsp_q <= activation_rsp_q+1'b1;
            if (!activation_error_q && l1_rsp_status_i == 0)
              activation_sum_q <= activation_sum_q+activation_beat_sum;
            if (l1_rsp_status_i != 0) begin
              status_q <= memory_status_to_task(l1_rsp_status_i);
              fault_q <= {28'd0,activation_addr+
                          {7'd0,group_q,activation_rsp_q[3:0],3'b000}};
              activation_error_q <= 1'b1;
            end
            if (activation_error_q || l1_rsp_status_i != 0) begin
              if (activation_rsp_q+1'b1 ==
                  activation_req_q+{4'd0,activation_req_fire}) begin
                if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
                  pipe_direct_pending_q <= 1'b0;
                  state_q <= PIPE_ABORT;
                end else state_q <= DONE;
              end
            end else if (activation_rsp_q == 5'd15) begin
              if (context_before_scratch_q) begin
                context_before_scratch_q <= 1'b0;
                state_q <= PIPE_WAIT;
              end else state_q <= DIRECT_REQ;
            end
          end
        end
        CACHE_SUM: begin
          activation_sum_q <= activation_sum_cache_rdata;
          if (context_before_scratch_q) begin
            context_before_scratch_q <= 1'b0;
            state_q <= PIPE_WAIT;
          end else state_q <= DIRECT_REQ;
        end
        DIRECT_REQ: if (direct_task_ready_i) state_q <= DIRECT_WAIT;
        DIRECT_WAIT: if (direct_done_valid_i) begin
          if (direct_done_status_i != NPU_STATUS_SUCCESS) begin
            status_q <= direct_done_status_i;
            fault_q <= direct_done_fault_addr_i;
            state_q <= DONE;
          end else begin
            if ((DIRECT_RESULT_BYPASS || double_scratch) &&
                group_q+1'b1 < group_count_q) begin
              direct_group_q <= group_q+1'b1;
              pipe_direct_pending_q <= 1'b1;
            end
            reduce_tile_q <= 0;
            mem_write_q <= 0;
            if (DIRECT_RESULT_BYPASS) begin
              /* The Direct result is already registered and narrowed at the
               * array boundary.  Capture it before launching the next group,
               * removing eight scratch reads and their L1 arbitration from
               * every 128-element W4A8 group. */
              for (integer lane=0; lane<16; lane=lane+1)
                partial_q[lane] <=
                  $signed(direct_result_i[lane*32 +: 32]);
              column_q <= 0;
              state_q <= ACC_PREP;
            end else begin
              /* Compatibility path for integrations that exchange partials
               * through ordinary L1 scratch memory. */
              scratch_req_q <= 0;
              scratch_rsp_q <= 0;
              scratch_error_q <= 1'b0;
              state_q <= SCRATCH;
            end
          end
        end
        SCRATCH: begin
          if (scratch_req_fire)
            scratch_req_q <= scratch_req_q+1'b1;
          if (scratch_rsp_fire) begin
            scratch_rsp_q <= scratch_rsp_q+1'b1;
            if (!scratch_error_q && l1_rsp_status_i == 0) begin
              partial_q[{scratch_rsp_q[2:0],1'b0}] <=
                $signed(l1_rsp_rdata_i[31:0]);
              partial_q[{scratch_rsp_q[2:0],1'b0}+1'b1] <=
                $signed(l1_rsp_rdata_i[63:32]);
            end
            if (l1_rsp_status_i != 0) begin
              status_q <= memory_status_to_task(l1_rsp_status_i);
              fault_q <= {28'd0,output_addr+
                (double_scratch ? ({19'd0,group_q[0]}<<6) : 20'd0)+
                ({16'd0,scratch_rsp_q}<<3)};
              scratch_error_q <= 1'b1;
            end
            if (scratch_error_q || l1_rsp_status_i != 0) begin
              if (scratch_rsp_q+1'b1 ==
                  scratch_req_q+{3'd0,scratch_req_fire}) begin
                if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
                  pipe_direct_pending_q <= 1'b0;
                  state_q <= PIPE_ABORT;
                end else state_q <= DONE;
              end
            end else if (scratch_rsp_q == 4'd7) begin
              column_q <= 0;
              if (!double_scratch && group_q+1'b1 < group_count_q) begin
                direct_group_q <= group_q+1'b1;
                pipe_direct_pending_q <= 1'b1;
              end
              state_q <= ACC_PREP;
            end
          end
        end
        ACC_PREP: begin
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
            if ({27'd0,column_q} + 32'(lane) < desc_tile_cols) begin
              corrected_partial_q[lane] <= corrected_partial[lane];
              shifted_existing_q[lane] <= group_q == 0
                ? 80'sd0 : scale_shift_result[lane];
              shifted_existing_overflow_q[lane] <= group_q != 0 &&
                scale_shift_result[lane][79:64] !=
                  {16{scale_shift_result[lane][63]}};
              shift_align_error_q[lane] <= group_q != 0 &&
                ((weight_shift_q[column_q[3:0]+4'(lane)] >
                  common_shift_q[column_q[3:0]+4'(lane)] &&
                  weight_shift_q[column_q[3:0]+4'(lane)] -
                    common_shift_q[column_q[3:0]+4'(lane)] > 8'd15) ||
                 (common_shift_q[column_q[3:0]+4'(lane)] >
                  weight_shift_q[column_q[3:0]+4'(lane)] &&
                  common_shift_q[column_q[3:0]+4'(lane)] -
                    weight_shift_q[column_q[3:0]+4'(lane)] > 8'd15));
            end else begin
              shift_align_error_q[lane] <= 1'b0;
            end
          end
          state_q <= ACC_MUL_REQ;
        end
        ACC_MUL_REQ: if (mul_issue_ready) state_q <= ACC_MUL_WAIT;
        ACC_MUL_WAIT: if (mul_response_valid) begin
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
            if (mul_lane_active[lane]) begin
              shifted_product_q[lane] <= shifted_product[lane][63:0];
              accum_product_error_q[lane] <= mul_overflow[lane] ||
                (mul_result[lane][94:64] !=
                  {31{mul_result[lane][63]}}) ||
                (shifted_product[lane][79:64] !=
                  {16{shifted_product[lane][63]}});
            end
          state_q <= ACC_MUL_ADD;
        end
        ACC_MUL_ADD: begin
          accum_error_q <= (accum_product_error_q | accum_overflow) &
                           mul_lane_active;
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
            if (mul_lane_active[lane]) begin
              accum_candidate_q[lane] <= accum_candidate[lane];
              accum_shift_q[lane] <= accum_shift[lane];
            end
          state_q <= ACC_COMMIT;
        end
        ACC_COMMIT: begin
            if (|accum_error_q) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
            if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
              pipe_direct_pending_q <= 1'b0;
              state_q <= PIPE_ABORT;
            end else state_q <= DONE;
          end else begin
            if (accum_batch_shift_max > tile_shift_q)
              tile_shift_q <= accum_batch_shift_max;
            for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
              if (mul_lane_active[lane]) begin
                wide_q[column_q[3:0]+4'(lane)] <= accum_candidate_q[lane];
                common_shift_q[column_q[3:0]+4'(lane)] <= accum_shift_q[lane];
              end
            if ({27'd0,column_q} + 32'd4 >= desc_tile_cols) begin
              if (group_q+1'b1 >= group_count_q) begin
                if (!activation_sum_cache_hit_q)
                  activation_sum_cache_valid_q <= 1'b1;
                column_q <= 0;
                tile_max_q <= 0;
                state_q <= TILE_MAX_SHIFT_PREP;
              end else begin
                group_q <= group_q+1'b1;
                profile_group_addr_q <= profile_group_addr_q+
                  ({15'd0,profile_beat_count_q}<<3);
                column_q <= 0;
                /* The following Direct child was launched after SCRATCH.
                 * Fetch this group's scale context now, after the previous
                 * scale batch has stopped using the shared registers but
                 * before that child completes. */
                profile_req_q <= 0;
                profile_rsp_q <= 0;
                profile_error_q <= 1'b0;
                context_before_scratch_q <= 1'b1;
                state_q <= PROF_ENTRY;
              end
            end else begin
              column_q <= column_q+SCALE_LANE_COUNT;
              state_q <= ACC_PREP;
            end
          end
        end
        PIPE_WAIT: begin
          if (pipe_direct_done_q) begin
            if (pipe_direct_status_q != NPU_STATUS_SUCCESS) begin
              status_q <= pipe_direct_status_q;
              fault_q <= pipe_direct_fault_q;
              pipe_direct_done_q <= 1'b0;
              state_q <= DONE;
            end else begin
              if ((DIRECT_RESULT_BYPASS || double_scratch) &&
                  direct_group_q+1'b1 < group_count_q) begin
                direct_group_q <= direct_group_q+1'b1;
                pipe_direct_pending_q <= 1'b1;
              end
              mem_write_q <= 0;
              pipe_direct_done_q <= 1'b0;
              if (DIRECT_RESULT_BYPASS) begin
                for (integer lane=0; lane<16; lane=lane+1)
                  partial_q[lane] <=
                    $signed(pipe_direct_result_q[lane*32 +: 32]);
                column_q <= 0;
                state_q <= ACC_PREP;
              end else begin
                scratch_req_q <= 0;
                scratch_rsp_q <= 0;
                scratch_error_q <= 1'b0;
                state_q <= SCRATCH;
              end
            end
          end
        end
        /* Once a child task has been accepted it must be retired even when
         * concurrent context/scale work fails.  The original failure remains
         * authoritative; the child completion is drained only to restore the
         * shared Direct/L1 boundary before publishing DONE. */
        PIPE_ABORT: begin
          pipe_direct_pending_q <= 1'b0;
          if (!pipe_direct_inflight_q) begin
            pipe_direct_done_q <= 1'b0;
            state_q <= DONE;
          end
        end
        TILE_MAX_SHIFT_PREP: begin
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
            if ({27'd0,column_q} + 32'(lane) < desc_tile_cols) begin
              tile_align_operand_q[lane] <= aligned_input_magnitude[lane];
              if (tile_shift_q > common_shift_q[column_q[3:0]+4'(lane)] &&
                  tile_shift_q-common_shift_q[column_q[3:0]+4'(lane)] > 8'd15) begin
                tile_align_amount_q[lane] <= 0;
                tile_align_range_error_q[lane] <= 1'b1;
              end else begin
                tile_align_amount_q[lane] <= tile_shift_q >
                  common_shift_q[column_q[3:0]+4'(lane)]
                  ? 4'(tile_shift_q-common_shift_q[column_q[3:0]+4'(lane)])
                  : 4'd0;
                tile_align_range_error_q[lane] <= 1'b0;
              end
            end else begin
              tile_align_operand_q[lane] <= 0;
              tile_align_amount_q[lane] <= 0;
              tile_align_range_error_q[lane] <= 1'b0;
            end
          state_q <= TILE_MAX_PREP;
        end
        TILE_MAX_PREP: begin
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
            if ({27'd0,column_q} + 32'(lane) < desc_tile_cols) begin
              aligned_magnitude_q[lane] <= aligned_magnitude[lane];
              align_overflow_q[lane] <= align_overflow[lane];
            end else begin
              aligned_magnitude_q[lane] <= 0;
              align_overflow_q[lane] <= 0;
            end
          state_q <= TILE_MAX_REDUCE_PAIR;
        end
        TILE_MAX_REDUCE_PAIR: begin
          tile_pair_max_q[0] <= aligned_magnitude_q[0] > aligned_magnitude_q[1]
            ? aligned_magnitude_q[0] : aligned_magnitude_q[1];
          tile_pair_max_q[1] <= aligned_magnitude_q[2] > aligned_magnitude_q[3]
            ? aligned_magnitude_q[2] : aligned_magnitude_q[3];
          state_q <= TILE_MAX_REDUCE_GROUP;
        end
        TILE_MAX_REDUCE_GROUP: begin
          tile_batch_max_q <= tile_pair_max_q[0] > tile_pair_max_q[1]
            ? tile_pair_max_q[0] : tile_pair_max_q[1];
          state_q <= TILE_MAX_COMMIT;
        end
        TILE_MAX_COMMIT: begin
          if (|align_overflow_q) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= DONE;
          end else begin
            if (tile_batch_max_q > tile_max_q) tile_max_q <= tile_batch_max_q;
            if ({27'd0,column_q} + 32'd4 >= desc_tile_cols) begin
              column_q <= 0;
              mem_write_q <= 1;
              wide_req_q <= 0;
              wide_rsp_q <= 0;
              wide_error_q <= 1'b0;
              state_q <= WIDE_LO;
            end else begin
              column_q <= column_q+SCALE_LANE_COUNT;
              state_q <= TILE_MAX_SHIFT_PREP;
            end
          end
        end
        WIDE_LO: begin
          if (wide_req_fire)
            wide_req_q <= wide_req_q+1'b1;
          if (wide_rsp_fire) begin
            wide_rsp_q <= wide_rsp_q+1'b1;
            if (l1_rsp_status_i != 0) begin
              status_q <= memory_status_to_task(l1_rsp_status_i);
              fault_q <= {28'd0,wide_addr+({14'd0,wide_rsp_q}<<3)};
              wide_error_q <= 1'b1;
            end
            if (wide_error_q || l1_rsp_status_i != 0) begin
              if (wide_rsp_q+1'b1 ==
                  wide_req_q+{5'd0,wide_req_fire}) begin
                if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
                  pipe_direct_pending_q <= 1'b0;
                  state_q <= PIPE_ABORT;
                end else state_q <= DONE;
              end
            end else if (wide_rsp_q+1'b1 >= wide_beat_count) begin
              column_q <= 0;
              accum_meta_req_q <= 0;
              accum_meta_rsp_q <= 0;
              accum_meta_error_q <= 1'b0;
              state_q <= SHIFT_WR;
            end
          end
        end
        SHIFT_WR: begin
          /* Publish the one/two packed shifts, four summary beats and the
           * updated tile count through one ordered request/response stream.
           * Keeping independent counters lets L1 accept the next beat while
           * the previous response is returning. */
          if (accum_meta_req_fire)
            accum_meta_req_q <= accum_meta_req_q+1'b1;
          if (accum_meta_rsp_fire) begin
            accum_meta_rsp_q <= accum_meta_rsp_q+1'b1;
            if (l1_rsp_status_i != 0) begin
              status_q <= memory_status_to_task(l1_rsp_status_i);
              fault_q <= {28'd0,accum_meta_rsp_addr};
              accum_meta_error_q <= 1'b1;
            end
            if (accum_meta_error_q || l1_rsp_status_i != 0) begin
              if (accum_meta_rsp_q+1'b1 ==
                  accum_meta_req_q+{3'd0,accum_meta_req_fire}) begin
                if (pipe_direct_pending_q || pipe_direct_inflight_q) begin
                  pipe_direct_pending_q <= 1'b0;
                  state_q <= PIPE_ABORT;
                end else state_q <= DONE;
              end
            end else if (accum_meta_rsp_q+1'b1 >= accum_meta_beat_count)
              state_q <= ACC_FINISH;
          end
        end
        ACC_FINISH: begin
          if (desc_last != (tile_index+1'b1 == desc_total_tiles))
            begin status_q <= NPU_STATUS_BAD_DESC; state_q <= DONE; end
          else begin
            progress_q <= progress_q+{32'd0,desc_tile_cols};
            if (!batch_row_last) begin
              batch_row_q <= batch_row_q+1'b1;
              activation_sum_cache_valid_q <= 1'b0;
              state_req_q <= 0;
              state_rsp_q <= 0;
              state_error_q <= 1'b0;
              state_q <= STATE0;
            end else state_q <= DONE;
          end
        end

        RED_CHECK: begin
          if (accum_count_q != desc_total_tiles || !desc_first || !desc_last ||
              activation_shift_q+row_shift_q > 126) begin
            status_q <= NPU_STATUS_BAD_DESC;
            state_q <= DONE;
          end else begin
            beat_q <= 0;
            reduce_tile_q <= 0;
      global_shift_q <= 0;
      global_max_q <= 0;
      red_existing_q <= 0;
      red_incoming_q <= 0;
      red_overflow_q <= 1'b0;
            mem_write_q <= 0;
            mem_addr_q <= summary_addr;
            mem_resume_q <= RED0;
            state_q <= MEM_REQ;
          end
        end
        RED0: begin
          if (mem_rdata_q[31:0] != ({16'd0,reduce_tile_q}<<4)) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= DONE;
          end else begin
            mem_addr_q <= summary_addr+({4'd0,reduce_tile_q}<<5)+20'd8;
            mem_resume_q <= RED1;
            state_q <= MEM_REQ;
          end
        end
        RED1: begin
          summary_shift_q <= mem_rdata_q[7:0];
          mem_addr_q <= summary_addr+({4'd0,reduce_tile_q}<<5)+20'd16;
          mem_resume_q <= RED2;
          state_q <= MEM_REQ;
        end
        RED2: begin
          summary_value_q[63:0] <= mem_rdata_q;
          red_existing_q <= red_existing;
          red_incoming_q <= red_incoming;
          red_overflow_q <= red_overflow;
          mem_addr_q <= summary_addr+({4'd0,reduce_tile_q}<<5)+20'd24;
          mem_resume_q <= RED3;
          state_q <= MEM_REQ;
        end
        RED3: begin
          if (mem_rdata_q != 0) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
            state_q <= DONE;
          end else if (reduce_tile_q == 0) begin
            global_shift_q <= summary_shift_q;
            global_max_q <= summary_value_q;
            if ({16'd0,reduce_tile_q}+1'b1 >= desc_total_tiles)
              state_q <= RED_MUL_REQ;
            else begin
              reduce_tile_q <= reduce_tile_q+1'b1;
              mem_addr_q <= summary_addr+
                ({4'd0,reduce_tile_q+1'b1}<<5);
              mem_resume_q <= RED0;
              state_q <= MEM_REQ;
            end
          end else if (red_overflow_q) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
            state_q <= DONE;
          end else begin
            if (summary_shift_q > global_shift_q) begin
              global_shift_q <= summary_shift_q;
              global_max_q <= red_existing_q > summary_value_q
                ? red_existing_q : summary_value_q;
            end else if (red_incoming_q > global_max_q)
              global_max_q <= red_incoming_q;
            if ({16'd0,reduce_tile_q}+1'b1 >= desc_total_tiles)
              state_q <= RED_MUL_REQ;
            else begin
              reduce_tile_q <= reduce_tile_q+1'b1;
              mem_addr_q <= summary_addr+
                ({4'd0,reduce_tile_q+1'b1}<<5);
              mem_resume_q <= RED0;
              state_q <= MEM_REQ;
            end
          end
        end
        RED_MUL_REQ: begin
          if (mul_issue_ready) state_q <= RED_MUL_WAIT;
        end
        RED_MUL_WAIT: if (mul_response_valid) begin
          if (mul_overflow[0]) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= DONE;
          end else begin
            scaled_max_q <= mul_result[0];
            scale_threshold_q <= 95'd32767;
            output_shift_q <= 0;
            state_q <= RED_MAX0;
          end
        end
        RED_MAX0: begin
          if (scaled_max_q > scale_threshold_q && output_shift_q < 8'd94) begin
            scale_threshold_q <= scale_threshold_q << 1;
            output_shift_q <= output_shift_q+1'b1;
          end else if (scaled_max_q > scale_threshold_q ||
              {1'b0,global_shift_q}+{1'b0,activation_shift_q} > 9'd126 ||
              scale_exponent < -11'sd126 || scale_exponent > 11'sd127) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= DONE;
          end else begin
            row_shift_q <= global_shift_q;
            output_scale_bits_q <= selected_output_scale;
            mem_write_q <= 1;
            mem_wstrb_q <= 8'hff;
            mem_addr_q <= state_addr+20'd32;
            mem_wdata_q <= scaled_max_q[63:0];
            mem_resume_q <= RED_MAX1;
            state_q <= MEM_REQ;
          end
        end
        RED_MAX1: begin
          mem_addr_q <= state_addr+20'd40;
          mem_wdata_q <= {{33{1'b0}},scaled_max_q[94:64]};
          mem_resume_q <= RED_CONTROL;
          state_q <= MEM_REQ;
        end
        RED_CONTROL: begin
          mem_addr_q <= state_addr+20'd24;
          mem_wdata_q <= (control_beat_q & 64'hff00_00ff_ffff_ffff) |
                         ({56'd0,global_shift_q} << 40) |
                         ({56'd0,output_shift_q} << 48);
          mem_resume_q <= RED_COUNTS;
          state_q <= MEM_REQ;
        end
        RED_COUNTS: begin
          mem_addr_q <= state_addr+20'd48;
          mem_wdata_q <= {desc_total_tiles,accum_count_q};
          mem_resume_q <= RED_FLAGS;
          state_q <= MEM_REQ;
        end
        RED_FLAGS: begin
          mem_addr_q <= state_addr+20'd8;
          mem_wdata_q <= {state_total_q,state_flags_q|M4TS_REDUCED};
          mem_resume_q <= RED_STATE_SCALE;
          state_q <= MEM_REQ;
        end
        RED_STATE_SCALE: begin
          mem_addr_q <= state_addr+20'd56;
          mem_wdata_q <= {output_scale_bits_q,final_count_q};
          mem_resume_q <= RED_OUTPUT_SCALE;
          state_q <= MEM_REQ;
        end
        RED_OUTPUT_SCALE: begin
          mem_addr_q <= {output_scale_addr[19:3],3'd0};
          mem_wdata_q <= 64'(output_scale_bits_q) <<
                         (output_scale_addr[2:0]*8);
          mem_wstrb_q <= 8'h0f << output_scale_addr[2:0];
          mem_resume_q <= RED_FINISH;
          state_q <= MEM_REQ;
        end
        RED_FINISH: begin
          progress_q <= progress_q+{32'd0,desc_total_tiles};
          if (!batch_row_last) begin
            batch_row_q <= batch_row_q+1'b1;
            activation_sum_cache_valid_q <= 1'b0;
            state_req_q <= 0;
            state_rsp_q <= 0;
            state_error_q <= 1'b0;
            state_q <= STATE0;
          end else state_q <= DONE;
        end

        FIN_CHECK: begin
          if ((state_flags_q&M4TS_REDUCED) == 0 ||
              reduce_count_q != desc_total_tiles ||
              final_count_q != tile_index ||
              desc_first != (tile_index == 0) ||
              output_shift_q > 126 ||
              activation_shift_q+row_shift_q > 126 ||
              output_scale_bits_q[31] ||
              output_scale_bits_q[30:23] == 0 ||
              output_scale_bits_q[30:23] == 8'hff ||
              output_scale_bits_q[22:0] != 0 ||
              integer'(output_scale_bits_q[30:23])-127 !=
                integer'(output_shift_q)-integer'(row_shift_q)-
                integer'(activation_shift_q)) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= DONE;
          end else begin
            column_q <= 0;
            shift_second_q <= 1'b0;
            shift_byte_address <= shift_addr;
            mem_write_q <= 0;
            mem_addr_q <= {shift_addr[19:3],3'd0};
            mem_resume_q <= FIN_SHIFT;
            state_q <= MEM_REQ;
          end
        end
        FIN_SHIFT: begin
          /* Up to eight consecutive shifts occupy at most two L1 beats.
           * Capture every byte present in this beat instead of rereading the
           * same packed word once per scale lane. */
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
            if ({27'd0,column_q} + 32'(lane) < desc_tile_cols) begin
              if (!shift_second_q &&
                  {1'b0,shift_byte_address[2:0]}+4'(lane) < 4'd8)
                common_shift_q[column_q[3:0]+4'(lane)] <=
                  mem_rdata_q[((({1'b0,shift_byte_address[2:0]}+
                                  4'(lane))*8)) +: 8];
              else if (shift_second_q &&
                       {1'b0,shift_byte_address[2:0]}+4'(lane) >= 4'd8)
                common_shift_q[column_q[3:0]+4'(lane)] <=
                  mem_rdata_q[((({1'b0,shift_byte_address[2:0]}+
                                  4'(lane)-4'd8)*8)) +: 8];
            end
          end
          if (!shift_second_q &&
              ({1'b0,shift_byte_address[2:0]}+SCALE_LANE_COUNT > 8) &&
              {27'd0,column_q}+(32'd8-{29'd0,shift_byte_address[2:0]}) <
                desc_tile_cols) begin
            shift_second_q <= 1'b1;
            mem_addr_q <= {shift_byte_address[19:3]+1'b1,3'd0};
            mem_resume_q <= FIN_SHIFT;
            state_q <= MEM_REQ;
          end else begin
            shift_second_q <= 1'b0;
            final_wide_req_q <= 0;
            final_wide_rsp_q <= 0;
            final_wide_error_q <= 1'b0;
            state_q <= FIN_WIDE0;
          end
        end
        FIN_WIDE0: begin
          if (final_wide_req_fire)
            final_wide_req_q <= final_wide_req_q+1'b1;
          if (final_wide_rsp_fire) begin
            final_wide_rsp_q <= final_wide_rsp_q+1'b1;
            if (!final_wide_error_q) begin
              if (l1_rsp_status_i != 0) begin
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_q <= {28'd0,wide_addr+
                  (desc_compact_wide
                    ? (({15'd0,column_q}+
                        {16'd0,final_wide_rsp_column})<<3)
                    : (({15'd0,column_q}+
                        {16'd0,final_wide_rsp_column})<<4)+
                      ({19'd0,final_wide_rsp_q[0]}<<3))};
                final_wide_error_q <= 1'b1;
              end else if (final_wide_high_invalid) begin
                status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
                final_wide_error_q <= 1'b1;
              end else if (desc_compact_wide || !final_wide_rsp_q[0]) begin
                wide_q[column_q[3:0]+final_wide_rsp_column][63:0] <=
                  l1_rsp_rdata_i;
              end
            end
            if (final_wide_error_q || l1_rsp_status_i != 0 ||
                final_wide_high_invalid) begin
              if (final_wide_rsp_q+1'b1 ==
                  final_wide_req_q+{3'd0,final_wide_req_fire})
                state_q <= DONE;
            end else if (final_wide_rsp_q+1'b1 >= final_wide_beat_count) begin
              state_q <= FIN_ALIGN;
            end
          end
        end
        FIN_ALIGN: begin
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
            if ({27'd0,column_q} + 32'(lane) < desc_tile_cols) begin
              final_aligned_q[lane] <= final_aligned[lane];
              final_align_overflow_q[lane] <= final_align_overflow[lane];
            end else begin
              final_aligned_q[lane] <= 0;
              final_align_overflow_q[lane] <= 0;
            end
          state_q <= FIN_MUL_REQ;
        end
        FIN_MUL_REQ: begin
          if (|(final_align_overflow_q & mul_lane_active)) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= DONE;
          end else if (mul_issue_ready) state_q <= FIN_MUL_WAIT;
        end
        FIN_MUL_WAIT: if (mul_response_valid) begin
          if (|(mul_overflow & mul_lane_active)) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= DONE;
          end else state_q <= FIN_RNE_REQ;
        end
        FIN_RNE_REQ: if (rne_issue_ready) state_q <= FIN_RNE_WAIT;
        FIN_RNE_WAIT: if (rne_response_valid) begin
          if (|(final_round_overflow & mul_lane_active)) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= DONE;
          end else begin
            for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
              if (mul_lane_active[lane])
                output_code_q[column_q[3:0]+4'(lane)] <= final_code[lane];
            if ({27'd0,column_q} + 32'd4 >= desc_tile_cols) begin
              beat_q <= 0;
              mem_write_q <= 1;
              state_q <= FIN_STORE_PREP;
            end else begin
              column_q <= column_q+SCALE_LANE_COUNT;
              shift_second_q <= 1'b0;
              shift_byte_address <= shift_addr+{15'd0,column_q}+
                                    {15'd0,SCALE_LANE_COUNT};
              mem_write_q <= 0;
              mem_addr_q <= (shift_addr+{15'd0,column_q}+
                             {15'd0,SCALE_LANE_COUNT}) & 20'hffff8;
              mem_resume_q <= FIN_SHIFT;
              state_q <= MEM_REQ;
            end
          end
        end
        FIN_STORE_PREP: begin
          mem_addr_q <= output_addr+({16'd0,beat_q}<<3);
          mem_wdata_q <= store_data;
          mem_wstrb_q <= store_strobe;
          mem_resume_q <= FIN_STORE;
          state_q <= MEM_REQ;
        end
        FIN_STORE: begin
          if (({28'd0,beat_q}+32'd1)*32'd4 >= desc_tile_cols) begin
            mem_addr_q <= state_addr+20'd56;
            mem_wdata_q <= {output_scale_bits_q,tile_index+1'b1};
            mem_wstrb_q <= 8'hff;
            mem_resume_q <= FIN_COUNT_WR;
          end else begin
            beat_q <= beat_q+1'b1;
            /* Re-enter PREP after the beat counter changes.  Sampling
             * store_data in this state would still see the old beat_q and
             * duplicate the preceding four output columns. */
            state_q <= FIN_STORE_PREP;
          end
          if (({28'd0,beat_q}+32'd1)*32'd4 >= desc_tile_cols)
            state_q <= MEM_REQ;
        end
        FIN_COUNT_WR: state_q <= FIN_FINISH;
        FIN_FINISH: begin
          if (desc_last != (tile_index+1'b1 == desc_total_tiles))
            begin status_q <= NPU_STATUS_BAD_DESC; state_q <= DONE; end
          else begin
            progress_q <= progress_q+{32'd0,desc_tile_cols};
            if (!batch_row_last) begin
              batch_row_q <= batch_row_q+1'b1;
              activation_sum_cache_valid_q <= 1'b0;
              state_req_q <= 0;
              state_rsp_q <= 0;
              state_error_q <= 1'b0;
              state_q <= STATE0;
            end else state_q <= DONE;
          end
        end
        DONE: if (done_ready_i) state_q <= IDLE;
        default: state_q <= IDLE;
      endcase
    end
  end

  always @* begin
    store_data = '0;
    store_strobe = '0;
    for (integer lane=0; lane<4; lane=lane+1)
      if ((beat_q*4+lane) < desc_tile_cols) begin
        store_data[lane*16 +: 16] = output_code_q[beat_q*4+lane];
        store_strobe[lane*2 +: 2] = 2'b11;
      end
  end

  always @* begin
    rne_issue_ready = 1'b1;
    rne_response_valid = 1'b1;
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      if (mul_lane_active[lane]) begin
        rne_issue_ready = rne_issue_ready && rne_ready[lane];
        rne_response_valid = rne_response_valid && rne_valid[lane];
      end
    end
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      rne_start[lane] = mul_lane_active[lane] && rne_issue_ready &&
                        state_q == FIN_RNE_REQ;
    end
  end

  always @* begin
    mul_narrow = state_q == ACC_MUL_REQ || state_q == ACC_MUL_WAIT ||
                 state_q == ACC_MUL_ADD ||
                 state_q == ACC_COMMIT;
    mul_issue_ready = 1'b1;
    mul_response_valid = 1'b1;
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      mul_lane_active[lane] = 1'b0;
      mul_start[lane] = 1'b0;
      mul_value[lane] = '0;
      mul_multiplier[lane] = '0;
      if ((state_q == ACC_MUL_REQ || state_q == ACC_MUL_WAIT ||
           state_q == ACC_MUL_ADD ||
           state_q == ACC_COMMIT ||
           state_q == FIN_MUL_REQ || state_q == FIN_MUL_WAIT ||
           state_q == FIN_RNE_REQ || state_q == FIN_RNE_WAIT) &&
          {27'd0,column_q} + 32'(lane) < desc_tile_cols)
        mul_lane_active[lane] = 1'b1;
      else if ((state_q == RED_MUL_REQ || state_q == RED_MUL_WAIT) && lane == 0)
        mul_lane_active[lane] = 1'b1;
      if (mul_lane_active[lane]) begin
        mul_issue_ready = mul_issue_ready && mul_ready[lane];
        mul_response_valid = mul_response_valid && mul_valid[lane];
      end
    end
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      mul_start[lane] = mul_lane_active[lane] && mul_issue_ready &&
        (state_q == ACC_MUL_REQ || state_q == RED_MUL_REQ ||
         state_q == FIN_MUL_REQ);
      if (state_q == ACC_MUL_REQ || state_q == ACC_MUL_WAIT ||
          state_q == ACC_MUL_ADD ||
          state_q == ACC_COMMIT) begin
        mul_value[lane] = {{31{corrected_partial_q[lane][32]}},
                           corrected_partial_q[lane]};
        mul_multiplier[lane] =
          weight_multiplier_q[column_q[3:0]+4'(lane)];
      end else if (state_q == RED_MUL_REQ || state_q == RED_MUL_WAIT) begin
        mul_value[lane] = $signed(global_max_q[63:0]);
        mul_multiplier[lane] = activation_multiplier_q;
      end else if (state_q == FIN_MUL_REQ || state_q == FIN_MUL_WAIT ||
                   state_q == FIN_RNE_REQ || state_q == FIN_RNE_WAIT) begin
        mul_value[lane] = final_aligned_q[lane][63:0];
        mul_multiplier[lane] = activation_multiplier_q;
      end
    end
  end

  always @* begin
    shift_store_data0 = '0;
    shift_store_data1 = '0;
    shift_store_strobe0 = '0;
    shift_store_strobe1 = '0;
    for (integer lane=0; lane<8; lane=lane+1) begin
      if (lane < desc_tile_cols) begin
        shift_store_data0[lane*8 +: 8] = common_shift_q[lane];
        shift_store_strobe0[lane] = 1'b1;
      end
      if (lane+8 < desc_tile_cols) begin
        shift_store_data1[lane*8 +: 8] = common_shift_q[lane+8];
        shift_store_strobe1[lane] = 1'b1;
      end
    end
  end

  always @* begin
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      scale_shift_operand[lane] = '0;
          scale_shift_amount[lane] = 0;
      if (state_q == ACC_PREP) begin
        scale_shift_operand[lane] = {
          {16{wide_q[column_q[3:0]+4'(lane)][63]}},
          wide_q[column_q[3:0]+4'(lane)]};
        if (group_q != 0 &&
            weight_shift_q[column_q[3:0]+4'(lane)] >
              common_shift_q[column_q[3:0]+4'(lane)] &&
            weight_shift_q[column_q[3:0]+4'(lane)] -
              common_shift_q[column_q[3:0]+4'(lane)] <= 8'd15)
          scale_shift_amount[lane] = 4'(
            weight_shift_q[column_q[3:0]+4'(lane)] -
            common_shift_q[column_q[3:0]+4'(lane)]);
      end else if (state_q == TILE_MAX_PREP) begin
        scale_shift_operand[lane] = {16'd0,tile_align_operand_q[lane]};
          scale_shift_amount[lane] = tile_align_amount_q[lane];
      end else if (state_q == FIN_ALIGN) begin
        scale_shift_operand[lane] = {
          {16{wide_q[column_q[3:0]+4'(lane)][63]}},
          wide_q[column_q[3:0]+4'(lane)]};
        if (row_shift_q >= common_shift_q[column_q[3:0]+4'(lane)] &&
            row_shift_q-common_shift_q[column_q[3:0]+4'(lane)] <= 8'd15)
          scale_shift_amount[lane] = 4'(
            row_shift_q-common_shift_q[column_q[3:0]+4'(lane)]);
      end else if (state_q == RED2 && lane == 0) begin
        if (summary_shift_q > global_shift_q) begin
          scale_shift_operand[lane] = {16'd0,global_max_q};
          if (summary_shift_q-global_shift_q <= 8'd15)
            scale_shift_amount[lane] = 4'(summary_shift_q-global_shift_q);
        end else if (global_shift_q > summary_shift_q) begin
          scale_shift_operand[lane] = {16'd0,mem_rdata_q};
          if (global_shift_q-summary_shift_q <= 8'd15)
            scale_shift_amount[lane] = 4'(global_shift_q-summary_shift_q);
        end
      end else begin
        scale_shift_operand[lane] = {
          {16{mul_result[lane][63]}}, mul_result[lane][63:0]};
        if (group_q != 0 &&
            common_shift_q[column_q[3:0]+4'(lane)] >
              weight_shift_q[column_q[3:0]+4'(lane)] &&
            common_shift_q[column_q[3:0]+4'(lane)] -
              weight_shift_q[column_q[3:0]+4'(lane)] <= 8'd15)
          scale_shift_amount[lane] = 4'(
            common_shift_q[column_q[3:0]+4'(lane)] -
            weight_shift_q[column_q[3:0]+4'(lane)]);
      end
      scale_shift_result[lane] = scale_shift_operand[lane] <<<
                                 scale_shift_amount[lane];
      corrected_partial[lane] =
        $signed(partial_q[column_q[3:0]+4'(lane)]) -
        ($signed(weight_zero_q[column_q[3:0]+4'(lane)]) *
         $signed(activation_sum_q));
      shifted_product[lane] = scale_shift_result[lane];
      accum_shift[lane] = common_shift_q[column_q[3:0]+4'(lane)];
      if (group_q == 0) begin
        accum_shift[lane] = weight_shift_q[column_q[3:0]+4'(lane)];
      end else if (weight_shift_q[column_q[3:0]+4'(lane)] >
                   common_shift_q[column_q[3:0]+4'(lane)]) begin
        accum_shift[lane] = weight_shift_q[column_q[3:0]+4'(lane)];
      end
      accum_sum[lane] = $signed(shifted_existing_q[lane][63:0]) +
                        $signed(shifted_product_q[lane]);
      accum_candidate[lane] = accum_sum[lane][63:0];
      accum_overflow[lane] =
        shifted_existing_overflow_q[lane] ||
        accum_sum[lane][64] != accum_sum[lane][63] ||
        shift_align_error_q[lane];
    end
  end

  always @* begin
    accum_batch_shift_max = accum_shift_q[0];
    for (integer lane=1; lane<SCALE_LANES; lane=lane+1)
      if (accum_shift_q[lane] > accum_batch_shift_max)
        accum_batch_shift_max = accum_shift_q[lane];
  end

  always @* begin
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
      aligned_input_magnitude[lane] =
        wide_q[column_q[3:0]+4'(lane)][63]
          ? (~wide_q[column_q[3:0]+4'(lane)] + 1'b1)
          : wide_q[column_q[3:0]+4'(lane)];
  end

  always @* begin
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      aligned_magnitude[lane] = aligned_input_magnitude[lane];
      align_overflow[lane] = 1'b0;
      align_overflow[lane] = tile_align_range_error_q[lane] ||
        (tile_align_amount_q[lane] != 0 &&
         scale_shift_result[lane][79:64] != 0);
      if (state_q == TILE_MAX_PREP)
        aligned_magnitude[lane] = scale_shift_result[lane][63:0];
    end
  end

  always @* begin
    red_overflow = 1'b0;
    red_existing = global_max_q;
    red_incoming = mem_rdata_q;
    if (summary_shift_q > global_shift_q) begin
      if (summary_shift_q-global_shift_q > 8'd15)
        red_overflow = 1'b1;
      else begin
        red_existing = scale_shift_result[0][63:0];
        if (|scale_shift_result[0][79:64]) red_overflow = 1'b1;
      end
    end else if (global_shift_q > summary_shift_q) begin
      if (global_shift_q-summary_shift_q > 8'd15)
        red_overflow = 1'b1;
      else begin
        red_incoming = scale_shift_result[0][63:0];
        if (|scale_shift_result[0][79:64]) red_overflow = 1'b1;
      end
    end
  end

  always @* begin
    scale_exponent = $signed({3'd0,output_shift_q}) -
                     $signed({3'd0,global_shift_q}) -
                     $signed({3'd0,activation_shift_q});
    selected_output_scale = '0;
    if (scale_exponent >= -126 && scale_exponent <= 127)
      selected_output_scale[30:23] = scale_exponent[7:0]+8'd127;
  end

  always @* begin
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      final_align_overflow[lane] =
        common_shift_q[column_q[3:0]+4'(lane)] > row_shift_q;
      if (!final_align_overflow[lane]) begin
        if (row_shift_q-common_shift_q[column_q[3:0]+4'(lane)] > 8'd15)
          final_align_overflow[lane] = 1'b1;
        else if (scale_shift_result[lane][79:64] !=
                 {16{scale_shift_result[lane][63]}})
          final_align_overflow[lane] = 1'b1;
      end
      final_aligned[lane] = scale_shift_result[lane][63:0];
    end
  end

endmodule
