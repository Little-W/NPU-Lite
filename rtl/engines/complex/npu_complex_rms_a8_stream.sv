/*
 * Fused symmetric INT16 RMSNorm and per-token Dynamic A8 producer.
 *
 * A single 64-bit L1 port supplies four residual or gamma elements per beat.
 * Pass 1 alternates the two operands and reduces four lanes in parallel:
 *
 *   sumsq = sum(qx^2), maximum = max(abs(qx*qg)).
 *
 * The common inverse-RMS factor cancels from the A8 codes.  The shared
 * Complex FP sequencer is therefore used only for the scalar activation-scale
 * metadata; pass 2 emits codes from the integer product and one reusable
 * fixed-point scale multiplier.  A8_READY is published only after the row and
 * all Matrix-consumed M4TS words are visible.
 */
module npu_complex_rms_a8_stream #(
  // A Qwen deployment may select a smaller row cache from its known hidden
  // size; generic builds retain enough entries for the full 8191-element ABI.
  parameter int unsigned CACHE_DEPTH = 2048
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [19:0]   src_base_i,
  input  logic [19:0]   gamma_base_i,
  input  logic [19:0]   state_base_i,
  input  logic [19:0]   qparams_base_i,
  input  logic [19:0]   dst_base_i,
  input  logic [12:0]   length_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          write_intent_o,
  output logic [19:0]   write_intent_addr_o,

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

  output logic          fma0_req_valid_o,
  input  logic          fma0_req_ready_i,
  output logic [31:0]   fma0_req_a_o,
  output logic [31:0]   fma0_req_b_o,
  output logic [31:0]   fma0_req_c_o,
  output logic [22:0]   fma0_req_tag_o,
  input  logic          fma0_rsp_valid_i,
  output logic          fma0_rsp_ready_o,
  input  logic [31:0]   fma0_rsp_result_i,
  input  logic [22:0]   fma0_rsp_tag_i,

  output logic          fma1_req_valid_o,
  input  logic          fma1_req_ready_i,
  output logic [31:0]   fma1_req_a_o,
  output logic [31:0]   fma1_req_b_o,
  output logic [31:0]   fma1_req_c_o,
  output logic [22:0]   fma1_req_tag_o,
  input  logic          fma1_rsp_valid_i,
  output logic          fma1_rsp_ready_o,
  input  logic [31:0]   fma1_rsp_result_i,
  input  logic [22:0]   fma1_rsp_tag_i,

  output logic          math_req_valid_o,
  input  logic          math_req_ready_i,
  output logic [3:0]    math_operation_o,
  output logic [31:0]   math_operand0_o,
  output logic [31:0]   math_operand1_o,
  input  logic          math_rsp_valid_i,
  output logic          math_rsp_ready_o,
  input  logic [31:0]   math_result_i
);
  import npu_engine_pkg::*;

  localparam logic [31:0] M4TS_MAGIC = 32'h5354_344d;
  localparam logic [31:0] M4TS_VERSION = 32'd2;
  localparam logic [31:0] M4TS_STATIC_OUTPUT_SCALE = 32'd2;
  localparam logic [31:0] QNORM_MAGIC = 32'h314d_4e51;
  localparam logic [31:0] SCALE_FLOOR = 32'h3380_0000;
  localparam logic [31:0] ONE_OVER_127 = 32'h3c01_0204;
  localparam logic [3:0] MATH_RSQRT = 4'd5;
  localparam logic [3:0] MATH_MUL = 4'd6;
  localparam logic [3:0] MATH_DIV = 4'd7;
  localparam logic [3:0] MATH_ADD = 4'd8;
  localparam logic [3:0] MATH_RECIP = 4'd10;
  localparam logic [1:0] FP_ALU_SUB = 2'd1;
  localparam logic [1:0] FP_ALU_MUL = 2'd2;

  typedef enum logic [5:0] {
    ST_IDLE,
    ST_STATE0_REQ, ST_STATE0_RSP,
    ST_STATE1_REQ, ST_STATE1_RSP,
    ST_STATE2_REQ, ST_STATE2_RSP,
    ST_QPARAM_REQ, ST_QPARAM_RSP,
    ST_CLEAR_READY_REQ, ST_CLEAR_READY_RSP,
    ST_PASS1,
    ST_MATH_REQ, ST_MATH_RSP,
    ST_INT_TO_FP32_CAPTURE,
    ST_INT_TO_FP32_LEADING,
    ST_INT_TO_FP32_ROUND,
    ST_INT_TO_FP32_PACK,
    ST_PASS2,
    ST_META_REQ, ST_META_RSP,
    ST_DONE
  } state_t;

  state_t state_q;
  logic [19:0] src_base_q, gamma_base_q, state_base_q;
  logic [19:0] qparams_base_q, dst_base_q;
  logic [12:0] length_q, group_count_q;
  logic [31:0] flags_q, total_tiles_q, clipping_q;
  logic [31:0] input_scale_q, gamma_scale_q, epsilon_q, output_scale_q;
  logic [63:0] source_beat_q;
  // length_i is 13 bits, so a row contains at most 8191 signed INT16
  // values. 8191 * 32768^2 is strictly less than 2^43; keep the reduction
  // at its proven 43-bit bound instead of carrying 21 unused upper bits.
  logic [42:0] sumsq_q;
  logic [42:0] int_to_fp32_value_q;
  logic [5:0] int_to_fp32_leading_q;
  logic [22:0] int_to_fp32_fraction_q;
  logic int_to_fp32_round_up_q;
  logic [7:0] int_to_fp32_exponent_q;
  logic [31:0] maximum_fp32_q;
  logic [31:0] sumsq_fp32_q;
  logic [30:0] maximum_q;
  logic [31:0] clipped_max_q, math_work_q;
  logic [24:0] code_multiplier_q;
  logic [31:0] scale_multiplier_q;
  logic [7:0] code_shift_q, scale_shift_q;
  logic [31:0] activation_scale_q;
  logic [3:0] qparam_index_q, math_step_q, meta_index_q;
  logic [63:0] output_pack_q;
  logic [3:0] output_bytes_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  // One row has at most 8191 elements; packed groups round up to 8192.
  logic [13:0] progress_q;
  logic error_q;

  // The hot row loops are counter-driven request/response pipelines.  The
  // controller state only marks row-level protocol boundaries; it does not
  // serialize every L1 request or arithmetic lane.
  logic [13:0] pass_issue_q;
  logic [12:0] pass1_reduce_q;
  logic [12:0] pass2_pair_rsp_q;
  // Pass 1 already fetches every source/gamma beat. Keep those beats in
  // RAM-inferable arrays so pass 2 does not re-arbitrate the same L1 lines.
  // 4864 INT16 elements is the architectural maximum (1216 beats).
  // The state machine never reads beyond group_count_q. A deployment-selected
  // depth must be a power of two and large enough for the descriptor length.
  localparam int unsigned CACHE_ADDR_W = $clog2(CACHE_DEPTH);
  localparam logic [13:0] CACHE_ELEMENTS = CACHE_DEPTH * 4;
  logic [12:0] pass2_cache_issue_q;
  logic cache_read_valid_q;
  logic [12:0] cache_read_group_q;
  logic [3:0] cache_read_lanes_q;
  logic [63:0] source_cache_read_q, gamma_cache_read_q;
  logic [10:0] pass2_write_rsp_q;
  logic [9:0] output_enqueue_q;
  logic prefer_write_q;

  logic p0_reduce_valid_q, p1_reduce_valid_q;
  logic [32:0] p0_reduce_sumsq_q;
  logic [30:0] p0_reduce_magnitude_q [0:3];
  logic [32:0] p1_reduce_sumsq_q;
  logic [30:0] p1_reduce_maximum_q;
  logic [30:0] p0_reduce_maximum;

  logic p2_product_valid_q;
  logic [12:0] p2_product_group_q;
  logic [3:0] p2_product_lanes_q;
  logic signed [31:0] p2_product_q [0:3];

  logic tag_s_valid, tag_s_ready, tag_m_valid, tag_m_ready;
  logic [14:0] tag_s_data, tag_m_data;
  logic unused_tag_empty_after;
  wire tag_is_write = tag_m_data[14];
  wire tag_is_gamma = tag_m_data[13];
  wire [12:0] tag_index = tag_m_data[12:0];

  logic out_s_valid, out_s_ready, out_m_valid, out_m_ready;
  logic [81:0] out_s_data, out_m_data;
  logic unused_out_empty_after;
  wire [63:0] out_data = out_m_data[63:0];
  wire [7:0] out_strb = out_m_data[71:64];
  wire [9:0] out_index = out_m_data[81:72];

  wire math_req_valid = math_req_valid_o;
  wire math_req_ready = math_req_ready_i;
  wire math_rsp_valid = math_rsp_valid_i;
  wire math_rsp_ready = math_rsp_ready_o;
  logic [3:0] math_operation;
  logic [31:0] math_operand0, math_operand1, math_result;

  function automatic logic fp32_positive_finite(input logic [31:0] value);
    return !value[31] && value[30:0] != 0 && value[30:23] != 8'hff;
  endfunction

  function automatic logic [31:0] uint64_to_fp32(input logic [63:0] value);
    integer bit_index;
    integer leading;
    integer shift;
    logic found;
    logic [22:0] shifted_fraction;
    logic [63:0] remainder;
    logic [63:0] halfway;
    logic [22:0] rounded_fraction;
    logic round_up;
    logic [7:0] exponent;
    begin
      leading = 0;
      found = 1'b0;
      for (bit_index = 63; bit_index >= 0; bit_index = bit_index - 1) begin
        if (!found && value[bit_index]) begin
          leading = bit_index;
          found = 1'b1;
        end
      end
      if (!found) begin
        uint64_to_fp32 = 32'd0;
      end else if (leading <= 23) begin
        shifted_fraction = 23'(value << (23 - leading));
        uint64_to_fp32 = {1'b0, 8'(127 + leading), shifted_fraction};
      end else begin
        shift = leading - 23;
        shifted_fraction = 23'(value >> shift);
        remainder = value & ((64'd1 << shift) - 1'b1);
        halfway = 64'd1 << (shift - 1);
        round_up = remainder > halfway ||
                   (remainder == halfway && shifted_fraction[0]);
        rounded_fraction = shifted_fraction + {22'd0, round_up};
        exponent = 8'(127 + leading);
        if (round_up && shifted_fraction == 23'h7f_ffff)
          uint64_to_fp32 = {1'b0, exponent + 1'b1, 23'd0};
        else
          uint64_to_fp32 = {1'b0, exponent, rounded_fraction};
      end
    end
  endfunction

  logic [5:0] int_to_fp32_leading_comb;
  logic [5:0] int_to_fp32_shift_comb;
  logic [63:0] int_to_fp32_remainder_comb, int_to_fp32_halfway_comb;
  logic [22:0] int_to_fp32_fraction_comb;
  logic int_to_fp32_round_up_comb;
  always_comb begin
    int_to_fp32_leading_comb = 6'd0;
    for (int bit_index = 0; bit_index < 43; bit_index++) begin
      if (int_to_fp32_value_q[bit_index])
        int_to_fp32_leading_comb = 6'(bit_index);
    end
    int_to_fp32_shift_comb = int_to_fp32_leading_q - 6'd23;
    int_to_fp32_fraction_comb = 23'd0;
    int_to_fp32_remainder_comb = 64'd0;
    int_to_fp32_halfway_comb = 64'd0;
    int_to_fp32_round_up_comb = 1'b0;
    if (int_to_fp32_leading_q <= 6'd23) begin
      int_to_fp32_fraction_comb = 23'(int_to_fp32_value_q <<
                                      (6'd23 - int_to_fp32_leading_q));
    end else begin
      int_to_fp32_fraction_comb = 23'(int_to_fp32_value_q >> int_to_fp32_shift_comb);
      int_to_fp32_remainder_comb = int_to_fp32_value_q &
          ((64'd1 << int_to_fp32_shift_comb) - 64'd1);
      int_to_fp32_halfway_comb = 64'd1 << (int_to_fp32_shift_comb - 6'd1);
      int_to_fp32_round_up_comb = int_to_fp32_remainder_comb >
          int_to_fp32_halfway_comb ||
          (int_to_fp32_remainder_comb == int_to_fp32_halfway_comb &&
           int_to_fp32_fraction_comb[0]);
    end
  end

  function automatic logic q31_valid(input logic [31:0] value);
    integer fixed_shift;
    begin
      fixed_shift = 157 - integer'(value[30:23]);
      q31_valid = fp32_positive_finite(value) &&
                  fixed_shift >= 1 && fixed_shift <= 63;
    end
  endfunction

  function automatic logic [31:0] q31_multiplier(input logic [22:0] fraction);
    return {1'b0, 1'b1, fraction, 7'd0};
  endfunction

  function automatic logic [7:0] q31_shift(input logic [7:0] exponent);
    return 8'(157 - integer'(exponent));
  endfunction

  logic [32:0] pair_sumsq;
  logic [31:0] source_square_q [0:3];
  logic signed [31:0] pair_product_lane [0:3];
  logic [30:0] pair_magnitude_lane [0:3];
  logic [31:0] pair_sumsq_01, pair_sumsq_23;
  logic [32:0] pair_sumsq_total;
  wire [3:0] response_valid_lanes =
      tag_index + 1'b1 == group_count_q && |length_q[1:0]
          ? {2'd0, length_q[1:0]} : 4'd4;
  wire [3:0] cache_valid_lanes =
      pass2_cache_issue_q + 1'b1 == group_count_q && |length_q[1:0]
          ? {2'd0, length_q[1:0]} : 4'd4;
  integer pair_lane;
  integer reset_lane;
  integer product_lane;
  always_comb begin
    pair_sumsq = 33'd0;
    pair_sumsq_01 = 32'd0;
    pair_sumsq_23 = 32'd0;
    pair_sumsq_total = 33'd0;
    for (pair_lane = 0; pair_lane < 4; pair_lane = pair_lane + 1) begin
      if (pair_lane < response_valid_lanes) begin
        pair_product_lane[pair_lane] =
            $signed(source_beat_q[pair_lane*16 +: 16]) *
            $signed(l1_rsp_rdata_i[pair_lane*16 +: 16]);
        pair_magnitude_lane[pair_lane] = pair_product_lane[pair_lane][31]
            ? 31'((~pair_product_lane[pair_lane]) + 1'b1)
            : pair_product_lane[pair_lane][30:0];
      end else begin
        pair_product_lane[pair_lane] = 32'sd0;
        pair_magnitude_lane[pair_lane] = 31'd0;
      end
    end
    pair_sumsq_01 = (response_valid_lanes > 0 ? source_square_q[0] : 32'd0) +
                    (response_valid_lanes > 1 ? source_square_q[1] : 32'd0);
    pair_sumsq_23 = (response_valid_lanes > 2 ? source_square_q[2] : 32'd0) +
                    (response_valid_lanes > 3 ? source_square_q[3] : 32'd0);
    pair_sumsq_total = {1'b0, pair_sumsq_01} + {1'b0, pair_sumsq_23};
    pair_sumsq = pair_sumsq_total;
  end

  /* Keep the four-lane product/magnitude stage separate from max reduction.
   * This preserves one response per cycle while preventing the DSP product,
   * absolute-value conversion and 4-way compare tree from sharing one path. */
  always_comb begin
    p0_reduce_maximum = p0_reduce_magnitude_q[0] > p0_reduce_magnitude_q[1]
        ? p0_reduce_magnitude_q[0] : p0_reduce_magnitude_q[1];
    if (p0_reduce_magnitude_q[2] > p0_reduce_magnitude_q[3]) begin
      if (p0_reduce_magnitude_q[2] > p0_reduce_maximum)
        p0_reduce_maximum = p0_reduce_magnitude_q[2];
    end else if (p0_reduce_magnitude_q[3] > p0_reduce_maximum) begin
      p0_reduce_maximum = p0_reduce_magnitude_q[3];
    end
  end

  logic [63:0] pack_with_codes;
  logic [31:0] pipeline_codes;
  logic [7:0] pipeline_strb;
  logic scale_product_valid_q;
  logic [12:0] scale_product_group_q;
  logic [3:0] scale_product_lanes_q;
  logic signed [56:0] scale_product_q [0:3];
  logic [7:0] scale_product_shift_q;
  logic quotient_valid_q;
  logic [12:0] quotient_group_q;
  logic [3:0] quotient_lanes_q;
  logic [6:0] quotient_low_q [0:3];
  logic quotient_high_nonzero_q [0:3];
  logic quotient_guard_q [0:3];
  logic quotient_sticky_q [0:3];
  logic quotient_negative_q [0:3];
  logic code_valid_q;
  logic [12:0] code_group_q;
  logic [3:0] code_lanes_q;
  logic [31:0] code_data_q;
  wire code_last_group = code_group_q + 1'b1 == group_count_q;
  wire code_complete_pack = output_bytes_q + code_lanes_q == 8 ||
      code_last_group;
  wire code_stage_ready = !code_valid_q || !code_complete_pack || out_s_ready;
  wire quotient_stage_ready = !quotient_valid_q || code_stage_ready;
  wire scale_product_ready = !scale_product_valid_q || quotient_stage_ready;
  wire p2_codes_ready = !p2_product_valid_q || scale_product_ready;
  wire cache_read_req = state_q == ST_PASS2 && !error_q &&
      pass2_cache_issue_q < group_count_q && !cache_read_valid_q &&
      p2_codes_ready;
  logic signed [56:0] scale_product_next [0:3];
  logic [7:0] scale_product_shift_next;
  logic signed [56:0] quotient_magnitude [0:3];
  logic [56:0] quotient_shifted [0:3];
  logic quotient_guard_next [0:3];
  logic quotient_sticky_next [0:3];
  logic quotient_high_nonzero_next [0:3];
  logic [6:0] quotient_low_next [0:3];
  logic [7:0] code_next [0:3];
  integer requant_lane;
  integer sticky_bit;
  always_comb begin
    scale_product_shift_next = code_shift_q > 7
        ? code_shift_q - 8'd7 : 8'd0;
    for (requant_lane = 0; requant_lane < 4; requant_lane++) begin
      scale_product_next[requant_lane] =
          $signed({{25{p2_product_q[requant_lane][31]}},
                   p2_product_q[requant_lane]}) *
          $signed({32'd0, code_multiplier_q});
      quotient_magnitude[requant_lane] = scale_product_q[requant_lane][56]
          ? -scale_product_q[requant_lane] : scale_product_q[requant_lane];
      quotient_shifted[requant_lane] = scale_product_shift_q >= 57
          ? 57'd0
          : quotient_magnitude[requant_lane] >> scale_product_shift_q;
      quotient_guard_next[requant_lane] = 1'b0;
      quotient_sticky_next[requant_lane] = 1'b0;
      if (scale_product_shift_q != 0 && scale_product_shift_q <= 57) begin
        quotient_guard_next[requant_lane] =
            quotient_magnitude[requant_lane]
                [6'(scale_product_shift_q - 8'd1)];
        for (sticky_bit = 0; sticky_bit < 57; sticky_bit++)
          if (sticky_bit < int'(scale_product_shift_q) - 1)
            quotient_sticky_next[requant_lane] =
                quotient_sticky_next[requant_lane] |
                quotient_magnitude[requant_lane][sticky_bit];
      end
      quotient_low_next[requant_lane] = quotient_shifted[requant_lane][6:0];
      quotient_high_nonzero_next[requant_lane] =
          |quotient_shifted[requant_lane][56:7];
      if (quotient_negative_q[requant_lane]) begin
        if (quotient_high_nonzero_q[requant_lane] ||
            quotient_low_q[requant_lane] +
              (quotient_guard_q[requant_lane] &&
               (quotient_sticky_q[requant_lane] || quotient_low_q[requant_lane][0])) >= 127)
          code_next[requant_lane] = 8'h81;
        else
          code_next[requant_lane] = -$signed({1'b0,
              quotient_low_q[requant_lane] +
              (quotient_guard_q[requant_lane] &&
               (quotient_sticky_q[requant_lane] || quotient_low_q[requant_lane][0]))});
      end else if (quotient_high_nonzero_q[requant_lane] ||
          quotient_low_q[requant_lane] +
            (quotient_guard_q[requant_lane] &&
             (quotient_sticky_q[requant_lane] || quotient_low_q[requant_lane][0])) >= 127)
        code_next[requant_lane] = 8'h7f;
      else
        code_next[requant_lane] = quotient_low_q[requant_lane] +
            (quotient_guard_q[requant_lane] &&
             (quotient_sticky_q[requant_lane] || quotient_low_q[requant_lane][0]));
    end
  end

  integer quant_lane;
  always_comb begin
    pipeline_codes = 32'd0;
    pack_with_codes = output_pack_q;
    for (quant_lane = 0; quant_lane < 4; quant_lane = quant_lane + 1) begin
      if (quant_lane < code_lanes_q)
        pipeline_codes[quant_lane*8 +: 8] = maximum_q == 0
            ? 8'd0 : code_data_q[quant_lane*8 +: 8];
      pack_with_codes[(integer'(output_bytes_q) + quant_lane)*8 +: 8] =
          pipeline_codes[quant_lane*8 +: 8];
    end
    pipeline_strb = output_bytes_q + code_lanes_q == 8
        ? 8'hff
        : 8'((9'd1 << (output_bytes_q + code_lanes_q)) - 1'b1);
  end

  assign out_s_valid = code_valid_q && code_complete_pack;
  assign out_s_data = {output_enqueue_q, pipeline_strb, pack_with_codes};

  wire task_start = task_valid_i && task_ready_o;
  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = {{50{1'b0}}, progress_q};

  npu_sync_fifo #(.WIDTH(15), .DEPTH(32), .CUT_READY(1'b1))
      u_request_tag_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(tag_s_valid), .s_ready_o(tag_s_ready), .s_data_i(tag_s_data),
    .m_valid_o(tag_m_valid), .m_ready_i(tag_m_ready), .m_data_o(tag_m_data),
    .empty_after_o(unused_tag_empty_after)
  );

  // A completed output beat is produced every two four-lane groups at most.
  // Two stationary register entries preserve one-beat-per-cycle acceptance
  // while avoiding the shallow 82x8 LUTRAM payload and its wide bypass mux.
  npu_sync_fifo #(
    .WIDTH(82), .DEPTH(2), .CIRCULAR_DEPTH2(1'b1), .CUT_READY(1'b1)
  ) u_output_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(out_s_valid), .s_ready_o(out_s_ready), .s_data_i(out_s_data),
    .m_valid_o(out_m_valid), .m_ready_i(out_m_ready), .m_data_o(out_m_data),
    .empty_after_o(unused_out_empty_after)
  );

  always_comb begin
    math_operation = MATH_MUL;
    math_operand0 = math_work_q;
    math_operand1 = 32'h3f80_0000;
      case (math_step_q)
      4'd0: begin
        math_operand0 = maximum_fp32_q;
        math_operand1 = clipping_q;
      end
      4'd1: begin math_operand0 = math_work_q; math_operand1 = ONE_OVER_127; end
      4'd2: begin math_operation = MATH_RECIP; math_operand0 = math_work_q; end
      4'd3: begin
        math_operation = MATH_DIV;
        math_operand0 = sumsq_fp32_q;
        math_operand1 = uint64_to_fp32({51'd0, length_q});
      end
      4'd4, 4'd5: begin math_operand0 = math_work_q; math_operand1 = input_scale_q; end
      4'd6: begin
        math_operation = MATH_ADD;
        math_operand0 = math_work_q;
        math_operand1 = epsilon_q;
      end
      4'd7: begin math_operation = MATH_RSQRT; math_operand0 = math_work_q; end
      4'd8: begin math_operand0 = math_work_q; math_operand1 = input_scale_q; end
      4'd9: begin math_operand0 = math_work_q; math_operand1 = gamma_scale_q; end
      4'd10: begin
        if ((flags_q & M4TS_STATIC_OUTPUT_SCALE) != 0) begin
          math_operation = MATH_DIV;
          math_operand0 = math_work_q;
          math_operand1 = output_scale_q;
        end else begin
          math_operand0 = math_work_q;
          math_operand1 = clipped_max_q;
        end
      end
      default: begin math_operand0 = math_work_q; math_operand1 = ONE_OVER_127; end
    endcase
  end

  assign math_req_valid_o = state_q == ST_MATH_REQ;
  assign math_rsp_ready_o = state_q == ST_MATH_RSP;
  assign math_operation_o = math_operation;
  assign math_operand0_o = math_operand0;
  assign math_operand1_o = math_operand1;
  assign math_result = math_result_i;
  assign fma0_req_valid_o = 1'b0;
  assign fma0_req_a_o = 32'd0;
  assign fma0_req_b_o = 32'd0;
  assign fma0_req_c_o = 32'd0;
  assign fma0_req_tag_o = 23'd0;
  assign fma0_rsp_ready_o = 1'b0;
  assign fma1_req_valid_o = 1'b0;
  assign fma1_req_a_o = 32'd0;
  assign fma1_req_b_o = 32'd0;
  assign fma1_req_c_o = 32'd0;
  assign fma1_req_tag_o = 23'd0;
  assign fma1_rsp_ready_o = 1'b1;

  wire [13:0] pass_item_count = {group_count_q, 1'b0};
  wire [10:0] output_beat_count = {1'b0, length_q[12:3]} +
      {10'd0, |length_q[2:0]};
  wire pass_read_candidate = !error_q && state_q == ST_PASS1 &&
      pass_issue_q < pass_item_count;
  wire pass_write_candidate = state_q == ST_PASS2 && out_m_valid;
  wire choose_pass_write = pass_write_candidate &&
      (!pass_read_candidate || prefer_write_q);
  wire issue_gamma = pass_issue_q[0];
  wire [12:0] issue_group = pass_issue_q[13:1];

  always_comb begin
    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;
    tag_s_valid = 1'b0;
    tag_s_data = 15'd0;
    tag_m_ready = 1'b0;
    out_m_ready = 1'b0;
    case (state_q)
      ST_STATE0_REQ: begin l1_req_valid_o = 1'b1; l1_req_addr_o = state_base_q; end
      ST_STATE1_REQ, ST_CLEAR_READY_REQ: begin
        l1_req_valid_o = 1'b1;
        l1_req_write_o = state_q == ST_CLEAR_READY_REQ;
        l1_req_addr_o = state_base_q + 20'd8;
        l1_req_wdata_o = {total_tiles_q, flags_q & ~32'd1};
        l1_req_wstrb_o = 8'hff;
      end
      ST_STATE2_REQ: begin
        l1_req_valid_o = 1'b1; l1_req_addr_o = state_base_q + 20'd16;
      end
      ST_QPARAM_REQ: begin
        l1_req_valid_o = 1'b1;
        l1_req_addr_o = qparams_base_q + {13'd0, qparam_index_q, 3'b000};
      end
      ST_PASS1, ST_PASS2: begin
        l1_req_valid_o = (pass_read_candidate || pass_write_candidate) &&
            tag_s_ready;
        l1_req_write_o = choose_pass_write;
        l1_req_addr_o = choose_pass_write
            ? dst_base_q + {7'd0, out_index, 3'b000}
            : (issue_gamma ? gamma_base_q : src_base_q) +
              {4'd0, issue_group, 3'b000};
        l1_req_wdata_o = choose_pass_write ? out_data : 64'd0;
        l1_req_wstrb_o = choose_pass_write ? out_strb : 8'd0;
        tag_s_valid = l1_req_valid_o && l1_req_ready_i;
        tag_s_data = choose_pass_write
            ? {1'b1, 1'b0, {3'd0, out_index}}
            : {1'b0, issue_gamma, issue_group};
        out_m_ready = tag_s_valid && choose_pass_write;
        l1_rsp_ready_o = tag_m_valid &&
            (tag_is_write || l1_rsp_status_i != 0 ||
             state_q == ST_PASS1 || !tag_is_gamma || p2_codes_ready);
        tag_m_ready = l1_rsp_valid_i && l1_rsp_ready_o;
      end
      ST_META_REQ: begin
        l1_req_valid_o = 1'b1; l1_req_write_o = 1'b1;
        l1_req_wstrb_o = 8'hff;
        case (meta_index_q)
          4'd0: begin
            l1_req_addr_o = state_base_q + 20'd16;
            l1_req_wdata_o = {clipping_q, activation_scale_q};
          end
          4'd1: begin
            l1_req_addr_o = state_base_q + 20'd24;
            l1_req_wdata_o = {24'd0, scale_shift_q, scale_multiplier_q};
          end
          4'd2: begin l1_req_addr_o = state_base_q + 20'd32; l1_req_wdata_o = 0; end
          4'd3: begin l1_req_addr_o = state_base_q + 20'd40; l1_req_wdata_o = 0; end
          4'd4: begin l1_req_addr_o = state_base_q + 20'd48; l1_req_wdata_o = 0; end
          4'd5: begin l1_req_addr_o = state_base_q + 20'd56; l1_req_wdata_o = 0; end
          default: begin
            l1_req_addr_o = state_base_q + 20'd8;
            l1_req_wdata_o = {total_tiles_q, flags_q | 32'd1};
          end
        endcase
      end
      ST_STATE0_RSP, ST_STATE1_RSP, ST_STATE2_RSP, ST_QPARAM_RSP,
      ST_CLEAR_READY_RSP, ST_META_RSP: l1_rsp_ready_o = 1'b1;
      default: begin end
    endcase
  end

  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;
  wire l1_request_fire = l1_req_valid_o && l1_req_ready_i;
  wire l1_response_fire = l1_rsp_valid_i && l1_rsp_ready_o;

  // Source and gamma beats are written during pass 1 and read synchronously
  // during pass 2. Use the shared simple-dual-port RAM primitive so FPGA
  // synthesis sees the canonical one-write/one-read inference template.
  wire cache_write_valid = l1_response_fire && tag_m_valid &&
      state_q == ST_PASS1 && l1_rsp_status_i == 0;
  wire [CACHE_ADDR_W-1:0] cache_write_addr = tag_index[CACHE_ADDR_W-1:0];
  wire [CACHE_ADDR_W-1:0] cache_read_addr =
      pass2_cache_issue_q[CACHE_ADDR_W-1:0];

  npu_sync_sdp_ram #(
    .WIDTH(64), .DEPTH(CACHE_DEPTH), .BLOCK_RAM(1'b1)
  ) u_source_cache (
    .clk_i,
    .write_valid_i(cache_write_valid && !tag_is_gamma),
    .write_addr_i(cache_write_addr), .write_data_i(l1_rsp_rdata_i),
    .read_valid_i(cache_read_req), .read_addr_i(cache_read_addr),
    .read_data_o(source_cache_read_q)
  );

  npu_sync_sdp_ram #(
    .WIDTH(64), .DEPTH(CACHE_DEPTH), .BLOCK_RAM(1'b1)
  ) u_gamma_cache (
    .clk_i,
    .write_valid_i(cache_write_valid && tag_is_gamma),
    .write_addr_i(cache_write_addr), .write_data_i(l1_rsp_rdata_i),
    .read_valid_i(cache_read_req), .read_addr_i(cache_read_addr),
    .read_data_o(gamma_cache_read_q)
  );

  logic qparam_word_valid;
  always_comb begin
    qparam_word_valid = 1'b1;
    case (qparam_index_q)
      4'd0: qparam_word_valid =
          l1_rsp_rdata_i[31:0] == QNORM_MAGIC &&
          fp32_positive_finite(l1_rsp_rdata_i[63:32]);
      4'd1: qparam_word_valid =
          fp32_positive_finite(l1_rsp_rdata_i[31:0]) &&
          l1_rsp_rdata_i[63:32] == 0;
      4'd2: qparam_word_valid =
          fp32_positive_finite(l1_rsp_rdata_i[31:0]) &&
          fp32_positive_finite(l1_rsp_rdata_i[63:32]) &&
          (((flags_q & M4TS_STATIC_OUTPUT_SCALE) == 0) ||
           q31_valid(l1_rsp_rdata_i[31:0]));
      default: qparam_word_valid = l1_rsp_rdata_i == 0;
    endcase
  end

  task automatic fail_memory(input logic [19:0] address);
    begin
      status_q <= memory_status_to_task(l1_rsp_status_i);
      fault_addr_q <= {28'd0, address};
      state_q <= ST_DONE;
    end
  endtask

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      src_base_q <= 0; gamma_base_q <= 0; state_base_q <= 0;
      qparams_base_q <= 0; dst_base_q <= 0; length_q <= 0;
      group_count_q <= 0;
      flags_q <= 0; total_tiles_q <= 0; clipping_q <= 0;
      input_scale_q <= 0; gamma_scale_q <= 0; epsilon_q <= 0;
      output_scale_q <= 0;
      source_beat_q <= 0;
      sumsq_q <= 0; int_to_fp32_value_q <= 0; int_to_fp32_leading_q <= 0;
      int_to_fp32_fraction_q <= 0; int_to_fp32_round_up_q <= 0;
      int_to_fp32_exponent_q <= 0; maximum_fp32_q <= 0; sumsq_fp32_q <= 0;
      maximum_q <= 0; clipped_max_q <= 0;
      math_work_q <= 0; code_multiplier_q <= 0; code_shift_q <= 0;
      scale_multiplier_q <= 32'h4000_0000; scale_shift_q <= 8'd54;
      activation_scale_q <= SCALE_FLOOR;
      qparam_index_q <= 0; math_step_q <= 0; meta_index_q <= 0;
      output_pack_q <= 0; output_bytes_q <= 0;
      pass_issue_q <= 0; pass1_reduce_q <= 0;
      pass2_pair_rsp_q <= 0; pass2_cache_issue_q <= 0;
      cache_read_valid_q <= 1'b0; cache_read_group_q <= 0;
      cache_read_lanes_q <= 0;
      pass2_write_rsp_q <= 0;
      output_enqueue_q <= 0; prefer_write_q <= 1'b0;
      p1_reduce_valid_q <= 1'b0; p1_reduce_sumsq_q <= 0;
      p1_reduce_maximum_q <= 0; p2_product_valid_q <= 1'b0;
      p2_product_group_q <= 0; p2_product_lanes_q <= 0;
      scale_product_valid_q <= 1'b0; scale_product_group_q <= 0;
      scale_product_lanes_q <= 0; scale_product_shift_q <= 0;
      quotient_valid_q <= 1'b0; quotient_group_q <= 0;
      quotient_lanes_q <= 0;
      code_valid_q <= 1'b0; code_group_q <= 0; code_lanes_q <= 0;
      code_data_q <= 0;
      for (reset_lane = 0; reset_lane < 4; reset_lane = reset_lane + 1)
        begin
          source_square_q[reset_lane] <= 0;
          p2_product_q[reset_lane] <= 0;
          scale_product_q[reset_lane] <= 0;
          quotient_low_q[reset_lane] <= 0;
          quotient_high_nonzero_q[reset_lane] <= 1'b0;
          quotient_guard_q[reset_lane] <= 1'b0;
          quotient_sticky_q[reset_lane] <= 1'b0;
          quotient_negative_q[reset_lane] <= 1'b0;
        end
      status_q <= NPU_STATUS_SUCCESS; fault_addr_q <= 0; progress_q <= 0;
      error_q <= 1'b0;
    end else begin
      if (task_start) begin
        src_base_q <= src_base_i; gamma_base_q <= gamma_base_i;
        state_base_q <= state_base_i; qparams_base_q <= qparams_base_i;
        dst_base_q <= dst_base_i; length_q <= length_i;
        group_count_q <= {1'b0, length_i[12:2]} +
            {12'd0, |length_i[1:0]};
        sumsq_q <= 0; int_to_fp32_value_q <= 0; int_to_fp32_leading_q <= 0;
        int_to_fp32_fraction_q <= 0; int_to_fp32_round_up_q <= 0;
        int_to_fp32_exponent_q <= 0; maximum_fp32_q <= 0; sumsq_fp32_q <= 0;
        maximum_q <= 0;
        qparam_index_q <= 0; math_step_q <= 0; meta_index_q <= 0;
        output_pack_q <= 0; output_bytes_q <= 0;
        pass_issue_q <= 0; pass1_reduce_q <= 0;
        pass2_pair_rsp_q <= 0; pass2_cache_issue_q <= 0;
        cache_read_valid_q <= 1'b0;
        pass2_write_rsp_q <= 0;
        output_enqueue_q <= 0; prefer_write_q <= 1'b0;
      p0_reduce_valid_q <= 1'b0; p1_reduce_valid_q <= 1'b0;
      p0_reduce_sumsq_q <= '0;
      for (reset_lane = 0; reset_lane < 4; reset_lane = reset_lane + 1) begin
        p0_reduce_magnitude_q[reset_lane] <= '0;
        source_square_q[reset_lane] <= '0;
      end
      p2_product_valid_q <= 1'b0;
        scale_product_valid_q <= 1'b0; quotient_valid_q <= 1'b0;
        code_valid_q <= 1'b0;
        progress_q <= 0; fault_addr_q <= 0;
        error_q <= !(desc_valid_i && length_i <= CACHE_ELEMENTS);
        status_q <= (desc_valid_i && length_i <= CACHE_ELEMENTS)
            ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        state_q <= (desc_valid_i && length_i <= CACHE_ELEMENTS)
            ? ST_STATE0_REQ : ST_DONE;
      end else case (state_q)
        ST_IDLE: begin end
        ST_STATE0_REQ: if (l1_request_fire) state_q <= ST_STATE0_RSP;
        ST_STATE0_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) fail_memory(state_base_q);
          else if (l1_rsp_rdata_i[31:0] != M4TS_MAGIC ||
                   l1_rsp_rdata_i[63:32] != M4TS_VERSION) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
          end else state_q <= ST_STATE1_REQ;
        end
        ST_STATE1_REQ: if (l1_request_fire) state_q <= ST_STATE1_RSP;
        ST_STATE1_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) fail_memory(state_base_q + 20'd8);
          else if ((l1_rsp_rdata_i[31:0] != 0 &&
                    l1_rsp_rdata_i[31:0] != M4TS_STATIC_OUTPUT_SCALE) ||
                   l1_rsp_rdata_i[63:32] == 0) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
          end else begin
            flags_q <= l1_rsp_rdata_i[31:0];
            total_tiles_q <= l1_rsp_rdata_i[63:32];
            state_q <= ST_STATE2_REQ;
          end
        end
        ST_STATE2_REQ: if (l1_request_fire) state_q <= ST_STATE2_RSP;
        ST_STATE2_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) fail_memory(state_base_q + 20'd16);
          else if (!fp32_positive_finite(l1_rsp_rdata_i[63:32]) ||
                   l1_rsp_rdata_i[63:32] > 32'h3f80_0000) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
          end else begin
            clipping_q <= l1_rsp_rdata_i[63:32];
            qparam_index_q <= 0; state_q <= ST_QPARAM_REQ;
          end
        end
        ST_QPARAM_REQ: if (l1_request_fire) state_q <= ST_QPARAM_RSP;
        ST_QPARAM_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0)
            fail_memory(qparams_base_q + {13'd0, qparam_index_q, 3'b000});
          else if (!qparam_word_valid) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
          end
          else begin
            case (qparam_index_q)
              4'd0: begin
                input_scale_q <= l1_rsp_rdata_i[63:32];
              end
              4'd1: begin
                gamma_scale_q <= l1_rsp_rdata_i[31:0];
              end
              4'd2: begin
                output_scale_q <= l1_rsp_rdata_i[31:0];
                epsilon_q <= l1_rsp_rdata_i[63:32];
              end
              default: begin end
            endcase
            if (qparam_index_q == 4'd7)
              state_q <= ST_CLEAR_READY_REQ;
            else begin qparam_index_q <= qparam_index_q + 1'b1; state_q <= ST_QPARAM_REQ; end
          end
        end
        ST_CLEAR_READY_REQ: if (l1_request_fire) state_q <= ST_CLEAR_READY_RSP;
        ST_CLEAR_READY_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) fail_memory(state_base_q + 20'd8);
          else begin
            pass_issue_q <= 0; pass1_reduce_q <= 0;
            p0_reduce_valid_q <= 1'b0;
            p1_reduce_valid_q <= 1'b0; state_q <= ST_PASS1;
          end
        end
        ST_PASS1: begin
          if (l1_request_fire) pass_issue_q <= pass_issue_q + 1'b1;

          /* Stage 0 carries products and sumsq; stage 1 reduces max. Both
           * stages accept one gamma response every cycle. */
          p0_reduce_valid_q <= 1'b0;
          p1_reduce_valid_q <= p0_reduce_valid_q;
          if (p0_reduce_valid_q) begin
            p1_reduce_sumsq_q <= p0_reduce_sumsq_q;
            p1_reduce_maximum_q <= p0_reduce_maximum;
          end

          // Registered four-lane reduction stage.  The next source response
          // can arrive while this stage updates the row accumulators.
          if (p1_reduce_valid_q) begin
            pass1_reduce_q <= pass1_reduce_q + 1'b1;
            sumsq_q <= sumsq_q + p1_reduce_sumsq_q;
            if (p1_reduce_maximum_q > maximum_q)
              maximum_q <= p1_reduce_maximum_q;
            if (pass1_reduce_q + 1'b1 == group_count_q && !error_q) begin
              if (p1_reduce_maximum_q > maximum_q)
                maximum_q <= p1_reduce_maximum_q;
              if ((p1_reduce_maximum_q > maximum_q
                   ? p1_reduce_maximum_q : maximum_q) == 0) begin
                activation_scale_q <=
                    (flags_q & M4TS_STATIC_OUTPUT_SCALE) != 0
                        ? output_scale_q : SCALE_FLOOR;
                if ((flags_q & M4TS_STATIC_OUTPUT_SCALE) != 0 &&
                    q31_valid(output_scale_q)) begin
                  scale_multiplier_q <= q31_multiplier(output_scale_q[22:0]);
                  scale_shift_q <= q31_shift(output_scale_q[30:23]);
                end else begin
                  scale_multiplier_q <= 32'h4000_0000;
                  scale_shift_q <= 8'd54;
                end
                code_multiplier_q <= 0; code_shift_q <= 0;
                pass_issue_q <= 0; pass2_pair_rsp_q <= 0;
                pass2_cache_issue_q <= 0;
                cache_read_valid_q <= 1'b0;
                pass2_write_rsp_q <= 0; output_enqueue_q <= 0;
                p2_product_valid_q <= 1'b0;
                state_q <= ST_PASS2;
              end else begin
              math_step_q <= 0; state_q <= ST_INT_TO_FP32_CAPTURE;
              end
            end
          end

          if (l1_response_fire && tag_m_valid) begin
            if (l1_rsp_status_i != 0 && !error_q) begin
              error_q <= 1'b1;
              status_q <= memory_status_to_task(l1_rsp_status_i);
              fault_addr_q <= {28'd0,
                  (tag_is_gamma ? gamma_base_q : src_base_q) +
                  {4'd0, tag_index, 3'b000}};
            end else if (l1_rsp_status_i == 0) begin
              if (tag_is_gamma) begin
                p0_reduce_valid_q <= 1'b1;
                p0_reduce_sumsq_q <= pair_sumsq;
                for (integer lane = 0; lane < 4; lane = lane + 1)
                  p0_reduce_magnitude_q[lane] <= pair_magnitude_lane[lane];
              end else begin
                source_beat_q <= l1_rsp_rdata_i;
                for (integer lane = 0; lane < 4; lane = lane + 1)
                  source_square_q[lane] <=
                      $signed(l1_rsp_rdata_i[lane*16 +: 16]) *
                      $signed(l1_rsp_rdata_i[lane*16 +: 16]);
              end
            end
          end
          if (error_q && !tag_m_valid && !p0_reduce_valid_q &&
              !p1_reduce_valid_q)
            state_q <= ST_DONE;
        end
        ST_MATH_REQ: if (math_req_valid && math_req_ready) state_q <= ST_MATH_RSP;
        ST_MATH_RSP: if (math_rsp_valid && math_rsp_ready) begin
          if (!fp32_positive_finite(math_result)) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= ST_DONE;
          end else if (math_step_q == 4'd2) begin
            if (!q31_valid(math_result)) begin
              status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= ST_DONE;
            end else begin
              code_multiplier_q <= {1'b0, 1'b1, math_result[22:0]};
              code_shift_q <= q31_shift(math_result[30:23]);
              math_step_q <= 4'd3; state_q <= ST_INT_TO_FP32_CAPTURE;
            end
          end else if (math_step_q == 4'd10 &&
                       (flags_q & M4TS_STATIC_OUTPUT_SCALE) != 0) begin
            if (!q31_valid(math_result) || !q31_valid(output_scale_q)) begin
              status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= ST_DONE;
            end else begin
              code_multiplier_q <= {1'b0, 1'b1, math_result[22:0]};
              code_shift_q <= q31_shift(math_result[30:23]);
              activation_scale_q <= output_scale_q;
              scale_multiplier_q <= q31_multiplier(output_scale_q[22:0]);
              scale_shift_q <= q31_shift(output_scale_q[30:23]);
              pass_issue_q <= 0; pass2_pair_rsp_q <= 0;
              pass2_cache_issue_q <= 0;
              cache_read_valid_q <= 1'b0;
              pass2_write_rsp_q <= 0; output_enqueue_q <= 0;
              p2_product_valid_q <= 1'b0; state_q <= ST_PASS2;
            end
          end else if (math_step_q == 4'd11) begin
            if (math_result[30:0] < SCALE_FLOOR[30:0]) begin
              activation_scale_q <= SCALE_FLOOR;
              scale_multiplier_q <= 32'h4000_0000;
              scale_shift_q <= 8'd54;
              pass_issue_q <= 0; pass2_pair_rsp_q <= 0;
              pass2_cache_issue_q <= 0;
              cache_read_valid_q <= 1'b0;
              pass2_write_rsp_q <= 0; output_enqueue_q <= 0;
              p2_product_valid_q <= 1'b0; state_q <= ST_PASS2;
            end else if (!q31_valid(math_result)) begin
              status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= ST_DONE;
            end else begin
              activation_scale_q <= math_result;
              scale_multiplier_q <= q31_multiplier(math_result[22:0]);
              scale_shift_q <= q31_shift(math_result[30:23]);
              pass_issue_q <= 0; pass2_pair_rsp_q <= 0;
              pass2_cache_issue_q <= 0;
              cache_read_valid_q <= 1'b0;
              pass2_write_rsp_q <= 0; output_enqueue_q <= 0;
              p2_product_valid_q <= 1'b0; state_q <= ST_PASS2;
            end
          end else begin
            if (math_step_q == 0) clipped_max_q <= math_result;
            math_work_q <= math_result;
            math_step_q <= math_step_q + 1'b1;
            state_q <= ST_MATH_REQ;
          end
        end
        ST_INT_TO_FP32_CAPTURE: begin
          if (math_step_q == 4'd3)
            int_to_fp32_value_q <= sumsq_q;
          else
            int_to_fp32_value_q <= {12'd0, maximum_q};
          state_q <= ST_INT_TO_FP32_LEADING;
        end
        ST_INT_TO_FP32_LEADING: begin
          // The highest set-bit scan is registered before the barrel shift
          // and round-bit calculation; maximum and sumsq share this one
          // converter rather than building parallel 43-bit paths.
          int_to_fp32_leading_q <= int_to_fp32_leading_comb;
          state_q <= ST_INT_TO_FP32_ROUND;
        end
        ST_INT_TO_FP32_ROUND: begin
          int_to_fp32_fraction_q <= int_to_fp32_fraction_comb;
          int_to_fp32_round_up_q <= int_to_fp32_round_up_comb;
          int_to_fp32_exponent_q <= 8'(127 + int_to_fp32_leading_q);
          state_q <= ST_INT_TO_FP32_PACK;
        end
        ST_INT_TO_FP32_PACK: begin
          if (int_to_fp32_value_q == 0) begin
            if (math_step_q == 4'd3) sumsq_fp32_q <= 32'd0;
            else maximum_fp32_q <= 32'd0;
          end else if (int_to_fp32_round_up_q &&
                       int_to_fp32_fraction_q == 23'h7f_ffff) begin
            if (math_step_q == 4'd3)
              sumsq_fp32_q <= {1'b0, int_to_fp32_exponent_q + 1'b1, 23'd0};
            else
              maximum_fp32_q <= {1'b0, int_to_fp32_exponent_q + 1'b1, 23'd0};
          end else if (math_step_q == 4'd3) begin
            sumsq_fp32_q <= {1'b0, int_to_fp32_exponent_q,
                int_to_fp32_fraction_q + {22'd0, int_to_fp32_round_up_q}};
          end else begin
            maximum_fp32_q <= {1'b0, int_to_fp32_exponent_q,
                int_to_fp32_fraction_q + {22'd0, int_to_fp32_round_up_q}};
          end
          state_q <= ST_MATH_REQ;
        end
        ST_PASS2: begin
          if (l1_request_fire) begin
            prefer_write_q <= ~prefer_write_q;
            if (!choose_pass_write) pass_issue_q <= pass_issue_q + 1'b1;
          end

          // Elastic stages keep the four lane products, scale multiply,
          // quotient/round bits, and packed output on separate cycle paths.
          if (code_stage_ready) begin
            code_valid_q <= quotient_valid_q;
            if (quotient_valid_q) begin
              code_group_q <= quotient_group_q;
              code_lanes_q <= quotient_lanes_q;
              for (product_lane = 0; product_lane < 4;
                   product_lane = product_lane + 1)
                code_data_q[product_lane*8 +: 8] <=
                    code_next[product_lane];
            end
          end
          if (quotient_stage_ready) begin
            quotient_valid_q <= scale_product_valid_q;
            if (scale_product_valid_q) begin
              quotient_group_q <= scale_product_group_q;
              quotient_lanes_q <= scale_product_lanes_q;
              for (product_lane = 0; product_lane < 4;
                   product_lane = product_lane + 1) begin
                quotient_low_q[product_lane] <= quotient_low_next[product_lane];
                quotient_high_nonzero_q[product_lane] <=
                    quotient_high_nonzero_next[product_lane];
                quotient_guard_q[product_lane] <= quotient_guard_next[product_lane];
                quotient_sticky_q[product_lane] <= quotient_sticky_next[product_lane];
                quotient_negative_q[product_lane] <=
                    scale_product_q[product_lane][56];
              end
            end
          end
          if (scale_product_ready) begin
            scale_product_valid_q <= p2_product_valid_q;
            if (p2_product_valid_q) begin
              scale_product_group_q <= p2_product_group_q;
              scale_product_lanes_q <= p2_product_lanes_q;
              scale_product_shift_q <= scale_product_shift_next;
              for (product_lane = 0; product_lane < 4;
                   product_lane = product_lane + 1)
                scale_product_q[product_lane] <=
                    scale_product_next[product_lane];
            end
          end

          // Consume one rounded four-lane group per cycle. Complete 8-byte
          // rows enter the output FIFO while newer groups are requantized.
          if (code_valid_q && code_stage_ready) begin
            progress_q <= progress_q + {10'd0, code_lanes_q};
            if (code_complete_pack) begin
              output_pack_q <= 0; output_bytes_q <= 0;
              output_enqueue_q <= output_enqueue_q + 1'b1;
            end else begin
              output_pack_q <= pack_with_codes;
              output_bytes_q <= output_bytes_q + code_lanes_q;
            end
          end

          if (p2_product_valid_q && p2_codes_ready) begin
            p2_product_valid_q <= 1'b0;
          end

          // Pass 1 populated both local beat arrays.  Generate the next
          // four products directly from them while the write FIFO drains;
          // this removes the second source/gamma read pass from L1/DDR.
          if (cache_read_valid_q && p2_codes_ready) begin
            cache_read_valid_q <= 1'b0;
            p2_product_valid_q <= 1'b1;
            p2_product_group_q <= cache_read_group_q;
            p2_product_lanes_q <= cache_read_lanes_q;
            for (product_lane = 0; product_lane < 4;
                 product_lane = product_lane + 1)
              if (product_lane < cache_read_lanes_q)
                p2_product_q[product_lane] <=
                    $signed(source_cache_read_q[product_lane*16 +: 16]) *
                    $signed(gamma_cache_read_q[product_lane*16 +: 16]);
          end
          if (cache_read_req) begin
            cache_read_valid_q <= 1'b1;
            cache_read_group_q <= pass2_cache_issue_q;
            cache_read_lanes_q <= cache_valid_lanes;
            pass2_cache_issue_q <= pass2_cache_issue_q + 1'b1;
          end

          if (l1_response_fire && tag_m_valid) begin
            if (l1_rsp_status_i != 0 && !error_q) begin
              error_q <= 1'b1;
              status_q <= memory_status_to_task(l1_rsp_status_i);
              fault_addr_q <= {28'd0, tag_is_write
                  ? dst_base_q + {7'd0, tag_index[9:0], 3'b000}
                  : (tag_is_gamma ? gamma_base_q : src_base_q) +
                    {4'd0, tag_index, 3'b000}};
            end
            if (tag_is_write) begin
              pass2_write_rsp_q <= pass2_write_rsp_q + 1'b1;
            end else if (l1_rsp_status_i == 0) begin
              if (tag_is_gamma) begin
                pass2_pair_rsp_q <= pass2_pair_rsp_q + 1'b1;
                p2_product_valid_q <= 1'b1;
                p2_product_group_q <= tag_index;
                p2_product_lanes_q <= response_valid_lanes;
                for (product_lane = 0; product_lane < 4;
                     product_lane = product_lane + 1)
                  p2_product_q[product_lane] <=
                      $signed(source_beat_q[product_lane*16 +: 16]) *
                      $signed(l1_rsp_rdata_i[product_lane*16 +: 16]);
              end else source_beat_q <= l1_rsp_rdata_i;
            end
          end

          if (error_q && !tag_m_valid && !out_m_valid &&
              !p2_product_valid_q && !scale_product_valid_q &&
              !quotient_valid_q && !code_valid_q) state_q <= ST_DONE;
          else if (!error_q && pass2_cache_issue_q == group_count_q &&
              pass2_write_rsp_q == output_beat_count &&
              !tag_m_valid && !out_m_valid && !p2_product_valid_q &&
              !scale_product_valid_q && !quotient_valid_q && !code_valid_q &&
              !cache_read_valid_q &&
              output_bytes_q == 0) begin
            meta_index_q <= 0; state_q <= ST_META_REQ;
          end
        end
        ST_META_REQ: if (l1_request_fire) state_q <= ST_META_RSP;
        ST_META_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0)
            fail_memory(state_base_q +
                (meta_index_q == 0 ? 20'd16 : meta_index_q == 1 ? 20'd24 :
                 meta_index_q == 2 ? 20'd32 : meta_index_q == 3 ? 20'd40 :
                 meta_index_q == 4 ? 20'd48 : meta_index_q == 5 ? 20'd56 : 20'd8));
          else if (meta_index_q == 4'd6) state_q <= ST_DONE;
          else begin meta_index_q <= meta_index_q + 1'b1; state_q <= ST_META_REQ; end
        end
        ST_DONE: if (done_ready_i) state_q <= ST_IDLE;
        default: state_q <= ST_IDLE;
      endcase
    end
  end

  initial begin
    if (CACHE_DEPTH < 2 || CACHE_DEPTH > 2048 ||
        (CACHE_DEPTH & (CACHE_DEPTH - 1)) != 0)
      $error("RMS_A8 CACHE_DEPTH must be a power of two in [2, 2048]");
  end

  wire unused_fma_inputs = ^{fma0_rsp_tag_i, fma1_req_ready_i,
      fma1_rsp_valid_i, fma1_rsp_result_i, fma1_rsp_tag_i};
endmodule
