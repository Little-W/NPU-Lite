/*
 * Per-token dynamic FP32-to-INT8 quantization for MQR4.
 *
 * The source row is scanned twice.  The first pass finds the finite absolute
 * maximum.  The shared Complex FP sequencer then computes
 *
 *   scale = max(absmax * clipping_ratio / 127, 2^-24)
 *
 * and its reciprocal.  The second pass uses the two shared FP32 FMA lanes to
 * multiply two source elements per L1 beat by 1/scale.  This module contains
 * only control, comparison, packing and FP32-to-INT8 RNE logic; it does not
 * instantiate another floating-point multiplier or adder.
 *
 * M4TS v2 state (little endian, 64-byte aligned):
 *   +0 magic "M4TS", +4 version, +8 flags, +12 total_tiles,
 *   +16 FP32 activation_scale, +20 FP32 clipping_ratio,
 *   +24 signed Q31 M_A, +28 N_A, +29 row_shift, +30 output_shift,
 *   +31 reserved, +32..+63 Matrix-owned reduction state.
 * A8_READY is published last by the 64-bit write at state+8.
 */
module npu_complex_dynamic_a8_stream (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic          source_int8_i,
  input  logic [19:0]   src_base_i,
  input  logic [19:0]   state_base_i,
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
  input  logic           fma0_req_ready_i,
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
  input  logic [22:0]   fma1_rsp_tag_i
);
  import npu_engine_pkg::*;

  localparam logic [31:0] M4TS_MAGIC = 32'h5354_344d;
  localparam logic [31:0] M4TS_VERSION = 32'd2;
  localparam logic [31:0] SCALE_FLOOR = 32'h3380_0000; // 2^-24
  localparam logic [31:0] SCALE_FLOOR_RECIP = 32'h4b80_0000; // 2^24
  localparam logic [31:0] ONE_OVER_127 = 32'h3c01_0204;
  localparam logic [3:0] MATH_MUL = 4'd6;
  localparam logic [3:0] MATH_RECIP = 4'd10;
  localparam logic [1:0] FP_ALU_SUB = 2'd1;
  localparam logic [1:0] FP_ALU_MUL = 2'd2;

  typedef enum logic [5:0] {
    ST_IDLE,
    ST_STATE0_REQ, ST_STATE0_RSP,
    ST_STATE1_REQ, ST_STATE1_RSP,
    ST_STATE2_REQ, ST_STATE2_RSP,
    ST_CLEAR_READY_REQ, ST_CLEAR_READY_RSP,
    ST_PASS1,
    ST_CLIP_REQ, ST_CLIP_RSP,
    ST_SCALE_REQ, ST_SCALE_RSP,
    ST_RECIP_REQ, ST_RECIP_RSP,
    ST_SOURCE_SCALE_REQ, ST_SOURCE_SCALE_RSP,
    ST_PASS2,
    ST_WRITE_SCALE_REQ, ST_WRITE_SCALE_RSP,
    ST_WRITE_Q31_REQ, ST_WRITE_Q31_RSP,
    ST_CLEAR_SUMMARY0_REQ, ST_CLEAR_SUMMARY0_RSP,
    ST_CLEAR_SUMMARY1_REQ, ST_CLEAR_SUMMARY1_RSP,
    ST_CLEAR_COUNTS_REQ, ST_CLEAR_COUNTS_RSP,
    ST_CLEAR_FINAL_REQ, ST_CLEAR_FINAL_RSP,
    ST_PUBLISH_REQ, ST_PUBLISH_RSP,
    ST_DONE
  } state_t;

  state_t state_q;
  logic [19:0] src_base_q, state_base_q, dst_base_q;
  logic [12:0] length_q;
  logic [12:0] source_beats_q;
  logic [9:0] output_beats_q;
  logic [31:0] flags_q, total_tiles_q, clipping_q;
  logic [31:0] absmax_q, clipped_max_q, scale_q, inverse_scale_q;
  logic [31:0] source_scale_q, code_multiplier_q;
  logic [8:0] int_absmax_q;
  logic source_int8_q;
  logic [31:0] multiplier_q;
  logic [7:0] exponent_q, code_exponent_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;
  logic error_q;

  logic [12:0] pass1_issue_q, pass1_receive_q;
  logic [12:0] pass2_issue_q, pass2_read_rsp_q;
  logic [12:0] pass2_fma_issue_q, pass2_fma_rsp_q;
  logic [9:0] pass2_write_rsp_q;
  logic prefer_write_q;

  logic [63:0] pack_data_q;
  logic [1:0] pack_pairs_q;
  logic [9:0] pack_output_index_q;

  logic math_req_valid, math_req_ready, math_rsp_valid, math_rsp_ready;
  logic [3:0] math_operation;
  logic [31:0] math_operand0, math_operand1, math_result;
  logic math_alu_req_valid, math_alu_req_ready;
  logic [1:0] math_alu_operation;
  logic [31:0] math_alu_operand0, math_alu_operand1;
  logic math_alu_rsp_valid, math_alu_rsp_ready;
  logic [31:0] math_alu_rsp_result;

  logic tag_s_valid, tag_s_ready, tag_m_valid, tag_m_ready;
  logic [13:0] tag_s_data, tag_m_data;
  logic unused_tag_empty_after;
  wire tag_is_write = tag_m_data[13];
  wire [12:0] tag_beat = tag_m_data[12:0];

  logic out_s_valid, out_s_ready, out_m_valid, out_m_ready;
  logic [81:0] out_s_data, out_m_data;
  logic unused_out_empty_after;
  wire [63:0] out_data = out_m_data[63:0];
  wire [7:0] out_strb = out_m_data[71:64];
  wire [9:0] out_index = out_m_data[81:72];

  wire task_start = task_valid_i && task_ready_o;
  wire math_phase = state_q == ST_CLIP_REQ || state_q == ST_CLIP_RSP ||
      state_q == ST_SCALE_REQ || state_q == ST_SCALE_RSP ||
      state_q == ST_RECIP_REQ || state_q == ST_RECIP_RSP ||
      state_q == ST_SOURCE_SCALE_REQ || state_q == ST_SOURCE_SCALE_RSP;

  function automatic logic fp32_invalid(input logic [7:0] exponent);
    return exponent == 8'hff;
  endfunction

  function automatic logic [31:0] uint8_magnitude_to_fp32(
    input logic [8:0] value
  );
    logic [7:0] exponent;
    logic [22:0] fraction;
    logic [22:0] extended;
    integer bit_index;
    integer top;
    begin
      exponent = 0;
      fraction = 0;
      extended = {14'd0, value};
      top = 0;
      for (bit_index = 0; bit_index < 9; bit_index = bit_index + 1)
        if (value[bit_index]) top = bit_index;
      if (value != 0) begin
        exponent = 8'(127 + top);
        fraction = (extended - (23'd1 << top)) << (23 - top);
      end
      uint8_magnitude_to_fp32 = {1'b0, exponent, fraction};
    end
  endfunction

  function automatic logic [8:0] int8_beat_absmax(
    input logic [63:0] data,
    input logic [3:0] valid_bytes
  );
    logic [8:0] magnitude;
    logic [8:0] maximum;
    logic [7:0] lane;
    integer index;
    begin
      maximum = 0;
      for (index = 0; index < 8; index = index + 1) begin
        lane = data[index*8 +: 8];
        magnitude = lane[7] ? {1'b0, (~lane) + 1'b1} : {1'b0, lane};
        if (index < valid_bytes && magnitude > maximum)
          maximum = magnitude;
      end
      int8_beat_absmax = maximum;
    end
  endfunction

  function automatic logic [7:0] int8_scale_rne(
    input logic [7:0] value,
    input logic [31:0] multiplier,
    input logic [7:0] shift
  );
    logic negative;
    logic [7:0] magnitude8;
    logic [39:0] product, magnitude, quotient, remainder, halfway;
    begin
      negative = value[7];
      magnitude8 = negative ? (~value) + 1'b1 : value;
      product = magnitude8 * multiplier;
      magnitude = product;
      quotient = shift >= 40 ? 0 : magnitude >> shift;
      remainder = shift == 0 ? 0 :
          (shift >= 40 ? magnitude : magnitude & ((40'd1 << shift) - 1'b1));
      halfway = shift == 0 || shift > 40 ? 0 : 40'd1 << (shift - 1'b1);
      if (shift != 0 && (remainder > halfway ||
          (remainder == halfway && quotient[0])))
        quotient = quotient + 1'b1;
      if (negative) begin
        if (quotient >= 128) int8_scale_rne = 8'h80;
        else int8_scale_rne = (~quotient[7:0]) + 1'b1;
      end else if (quotient >= 127) int8_scale_rne = 8'h7f;
      else int8_scale_rne = quotient[7:0];
    end
  endfunction

  function automatic logic fp32_positive_nonzero(input logic [31:0] value);
    return !value[31] && value[30:0] != 0 && value[30:23] != 8'hff;
  endfunction

  function automatic logic [8:0] fp32_to_int8_rne(input logic [31:0] value);
    logic sign;
    logic [7:0] biased_exp;
    logic [31:0] significand;
    logic [31:0] whole, remainder, halfway, rounded;
    integer unbiased_exp;
    integer shift_amount;
    begin
      sign = value[31];
      biased_exp = value[30:23];
      significand = {8'd0, 1'b1, value[22:0]};
      whole = 0;
      rounded = 0;
      if (biased_exp == 8'hff) begin
        fp32_to_int8_rne = {1'b1, sign ? 8'h80 : 8'h7f};
      end else if (biased_exp == 0) begin
        fp32_to_int8_rne = 9'd0;
      end else begin
        unbiased_exp = integer'(biased_exp) - 127;
        if (unbiased_exp < -1) begin
          rounded = 0;
        end else if (unbiased_exp == -1) begin
          // Exactly 0.5 is the tie to even zero; all larger values round to 1.
          rounded = value[22:0] == 0 ? 0 : 1;
        end else if (unbiased_exp >= 23) begin
          rounded = unbiased_exp >= 31
              ? 32'hffff_ffff : significand << (unbiased_exp - 23);
        end else begin
          shift_amount = 23 - unbiased_exp;
          whole = significand >> shift_amount;
          remainder = significand & ((32'd1 << shift_amount) - 1'b1);
          halfway = 32'd1 << (shift_amount - 1);
          rounded = whole + {31'd0, (remainder > halfway ||
              (remainder == halfway && whole[0]))};
        end
        if (sign) begin
          if (rounded >= 128)
            fp32_to_int8_rne = {1'b0, 8'h80};
          else
            fp32_to_int8_rne = {1'b0, (~rounded[7:0]) + 1'b1};
        end else if (rounded >= 127) begin
          fp32_to_int8_rne = {1'b0, 8'h7f};
        end else begin
          fp32_to_int8_rne = {1'b0, rounded[7:0]};
        end
      end
    end
  endfunction

  task automatic q31_from_scale(
    input logic [30:0] value,
    output logic [31:0] multiplier,
    output logic [7:0] exponent
  );
    begin
      // scale is positive, normal and no smaller than 2^-24 here.
      multiplier = {1'b0, 1'b1, value[22:0], 7'd0};
      exponent = 8'(157 - integer'(value[30:23]));
    end
  endtask

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  npu_sync_fifo #(.WIDTH(14), .DEPTH(32), .CUT_READY(1'b1))
      u_request_tag_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(tag_s_valid), .s_ready_o(tag_s_ready), .s_data_i(tag_s_data),
    .m_valid_o(tag_m_valid), .m_ready_i(tag_m_ready), .m_data_o(tag_m_data),
    .empty_after_o(unused_tag_empty_after)
  );

  npu_sync_fifo #(.WIDTH(82), .DEPTH(8), .CUT_READY(1'b1)) u_output_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(out_s_valid), .s_ready_o(out_s_ready), .s_data_i(out_s_data),
    .m_valid_o(out_m_valid), .m_ready_i(out_m_ready), .m_data_o(out_m_data),
    .empty_after_o(unused_out_empty_after)
  );

  npu_complex_math_seq u_math_seq (
    .clk_i(clk_i), .reset_n(reset_n),
    .req_valid_i(math_req_valid), .req_ready_o(math_req_ready),
    .operation_i(math_operation), .operand0_i(math_operand0),
    .operand1_i(math_operand1), .rsp_valid_o(math_rsp_valid),
    .rsp_ready_i(math_rsp_ready), .result_o(math_result),
    .alu_req_valid_o(math_alu_req_valid),
    .alu_req_ready_i(math_alu_req_ready),
    .alu_operation_o(math_alu_operation),
    .alu_operand0_o(math_alu_operand0),
    .alu_operand1_o(math_alu_operand1),
    .alu_rsp_valid_i(math_alu_rsp_valid),
    .alu_rsp_ready_o(math_alu_rsp_ready),
    .alu_rsp_result_i(math_alu_rsp_result)
  );

  always_comb begin
    math_req_valid = 1'b0;
    math_operation = MATH_MUL;
    math_operand0 = 32'd0;
    math_operand1 = 32'd0;
    math_rsp_ready = 1'b0;
    case (state_q)
      ST_CLIP_REQ: begin
        math_req_valid = 1'b1;
        math_operation = MATH_MUL;
        math_operand0 = source_int8_q
            ? uint8_magnitude_to_fp32(int_absmax_q) : absmax_q;
        math_operand1 = clipping_q;
      end
      ST_SCALE_REQ: begin
        math_req_valid = 1'b1;
        math_operation = MATH_MUL;
        math_operand0 = clipped_max_q;
        math_operand1 = ONE_OVER_127;
      end
      ST_RECIP_REQ: begin
        math_req_valid = 1'b1;
        math_operation = MATH_RECIP;
        math_operand0 = scale_q;
      end
      ST_SOURCE_SCALE_REQ: begin
        math_req_valid = 1'b1;
        math_operation = MATH_MUL;
        math_operand0 = source_scale_q;
        math_operand1 = scale_q;
      end
      ST_CLIP_RSP, ST_SCALE_RSP, ST_RECIP_RSP,
      ST_SOURCE_SCALE_RSP: math_rsp_ready = 1'b1;
      default: begin end
    endcase
  end

  wire [31:0] math_c = math_alu_operation == FP_ALU_MUL ? 32'd0 :
      (math_alu_operation == FP_ALU_SUB
       ? {~math_alu_operand1[31], math_alu_operand1[30:0]}
       : math_alu_operand1);
  wire [31:0] math_b = math_alu_operation == FP_ALU_MUL
      ? math_alu_operand1 : 32'h3f80_0000;

  wire pass2_read_response = state_q == ST_PASS2 && tag_m_valid &&
      !tag_is_write && l1_rsp_valid_i;
  wire pass2_pair_ready = fma0_req_ready_i && fma1_req_ready_i;
  assign fma0_req_valid_o = math_phase ? math_alu_req_valid :
      (!source_int8_q && pass2_read_response &&
       l1_rsp_status_i == 0 && fma1_req_ready_i);
  assign fma0_req_a_o = math_phase ? math_alu_operand0 : l1_rsp_rdata_i[31:0];
  assign fma0_req_b_o = math_phase ? math_b : inverse_scale_q;
  assign fma0_req_c_o = math_phase ? math_c : 32'd0;
  assign fma0_req_tag_o = math_phase ? 23'h40_0000 : {10'd0, tag_beat};
  assign fma1_req_valid_o = !math_phase && !source_int8_q && pass2_read_response &&
      l1_rsp_status_i == 0 && fma0_req_ready_i;
  assign fma1_req_a_o = l1_rsp_rdata_i[63:32];
  assign fma1_req_b_o = inverse_scale_q;
  assign fma1_req_c_o = 32'd0;
  assign fma1_req_tag_o = {10'd0, tag_beat};
  assign math_alu_req_ready = math_phase && fma0_req_ready_i;
  assign math_alu_rsp_valid = math_phase && fma0_rsp_valid_i;
  assign math_alu_rsp_result = fma0_rsp_result_i;

  wire pair_response_valid = state_q == ST_PASS2 && !source_int8_q &&
      fma0_rsp_valid_i && fma1_rsp_valid_i;
  wire [8:0] quant0 = fp32_to_int8_rne(fma0_rsp_result_i);
  wire [8:0] quant1 = fp32_to_int8_rne(fma1_rsp_result_i);
  wire [12:0] result_beat = fma0_rsp_tag_i[12:0];
  wire result_last_beat = result_beat + 1'b1 == source_beats_q;
  wire complete_pack = pack_pairs_q == 2'd3 || result_last_beat;
  wire accept_pair = pair_response_valid && (!complete_pack || out_s_ready);
  assign fma0_rsp_ready_o = math_phase ? math_alu_rsp_ready :
      (fma1_rsp_valid_i && (!complete_pack || out_s_ready));
  assign fma1_rsp_ready_o = !math_phase && fma0_rsp_valid_i &&
      (!complete_pack || out_s_ready);

  logic [63:0] pack_with_pair, int8_pack_data;
  logic [7:0] pack_strb;
  logic [7:0] int8_pack_strb;
  wire int8_read_response = source_int8_q && pass2_read_response;
  integer int8_lane;
  always_comb begin
    pack_with_pair = pack_data_q;
    pack_with_pair[pack_pairs_q*16 +: 8] = quant0[7:0];
    pack_with_pair[pack_pairs_q*16 + 8 +: 8] = quant1[7:0];
    if (result_last_beat && length_q[0])
      pack_with_pair[pack_pairs_q*16 + 8 +: 8] = 8'd0;
    case (pack_pairs_q)
      2'd0: pack_strb = result_last_beat && length_q[0] ? 8'h01 : 8'h03;
      2'd1: pack_strb = result_last_beat && length_q[0] ? 8'h07 : 8'h0f;
      2'd2: pack_strb = result_last_beat && length_q[0] ? 8'h1f : 8'h3f;
      default: pack_strb = result_last_beat && length_q[0] ? 8'h7f : 8'hff;
    endcase
    int8_pack_data = 0;
    for (int8_lane = 0; int8_lane < 8; int8_lane = int8_lane + 1)
      int8_pack_data[int8_lane*8 +: 8] = int8_scale_rne(
          l1_rsp_rdata_i[int8_lane*8 +: 8],
          code_multiplier_q, code_exponent_q);
    if (tag_beat + 1'b1 == source_beats_q && |length_q[2:0])
      int8_pack_strb = 8'((9'd1 << length_q[2:0]) - 1'b1);
    else
      int8_pack_strb = 8'hff;
  end
  assign out_s_valid = source_int8_q
      ? (int8_read_response && l1_rsp_status_i == 0)
      : (accept_pair && complete_pack);
  assign out_s_data = source_int8_q
      ? {tag_beat[9:0], int8_pack_strb, int8_pack_data}
      : {pack_output_index_q, pack_strb, pack_with_pair};

  wire pass2_read_candidate = state_q == ST_PASS2 && !error_q &&
      pass2_issue_q < source_beats_q;
  wire pass2_write_candidate = state_q == ST_PASS2 && out_m_valid;
  wire choose_pass2_write = pass2_write_candidate &&
      (!pass2_read_candidate || prefer_write_q);

  always_comb begin
    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;
    tag_s_valid = 1'b0;
    tag_s_data = 14'd0;
    tag_m_ready = 1'b0;
    out_m_ready = 1'b0;
    case (state_q)
      ST_STATE0_REQ: begin
        l1_req_valid_o = 1'b1; l1_req_addr_o = state_base_q;
      end
      ST_STATE0_RSP: l1_rsp_ready_o = 1'b1;
      ST_STATE1_REQ, ST_CLEAR_READY_REQ, ST_PUBLISH_REQ: begin
        l1_req_valid_o = 1'b1;
        l1_req_write_o = state_q != ST_STATE1_REQ;
        l1_req_addr_o = state_base_q + 20'd8;
        l1_req_wdata_o = {total_tiles_q,
            state_q == ST_PUBLISH_REQ ? (flags_q | 32'd1)
                                      : (flags_q & ~32'd1)};
        l1_req_wstrb_o = 8'hff;
      end
      ST_STATE1_RSP, ST_CLEAR_READY_RSP, ST_PUBLISH_RSP:
        l1_rsp_ready_o = 1'b1;
      ST_STATE2_REQ: begin
        l1_req_valid_o = 1'b1; l1_req_addr_o = state_base_q + 20'd16;
      end
      ST_STATE2_RSP: l1_rsp_ready_o = 1'b1;
      ST_PASS1: begin
        // Once a read has failed or contained a non-finite value, continue
        // issuing and draining the ordered row.  This avoids abandoning
        // already accepted requests before their responses have returned.
        l1_req_valid_o = pass1_issue_q < source_beats_q;
        l1_req_addr_o = src_base_q + {4'd0, pass1_issue_q, 3'b000};
        l1_rsp_ready_o = 1'b1;
      end
      ST_PASS2: begin
        l1_req_valid_o = (pass2_read_candidate || pass2_write_candidate) &&
            tag_s_ready;
        l1_req_write_o = choose_pass2_write;
        l1_req_addr_o = choose_pass2_write
            ? dst_base_q + {7'd0, out_index, 3'b000}
            : src_base_q + {4'd0, pass2_issue_q, 3'b000};
        l1_req_wdata_o = choose_pass2_write ? out_data : 64'd0;
        l1_req_wstrb_o = choose_pass2_write ? out_strb : 8'd0;
        tag_s_valid = l1_req_valid_o && l1_req_ready_i;
        tag_s_data = {choose_pass2_write,
            choose_pass2_write ? {3'd0, out_index} : pass2_issue_q};
        out_m_ready = tag_s_valid && choose_pass2_write;
        l1_rsp_ready_o = tag_m_valid &&
            (tag_is_write || l1_rsp_status_i != 0 ||
             (source_int8_q ? out_s_ready : pass2_pair_ready));
        tag_m_ready = l1_rsp_valid_i && l1_rsp_ready_o;
      end
      ST_WRITE_SCALE_REQ: begin
        l1_req_valid_o = 1'b1; l1_req_write_o = 1'b1;
        l1_req_addr_o = state_base_q + 20'd16;
        l1_req_wdata_o = {clipping_q, scale_q}; l1_req_wstrb_o = 8'hff;
      end
      ST_WRITE_SCALE_RSP: l1_rsp_ready_o = 1'b1;
      ST_WRITE_Q31_REQ: begin
        l1_req_valid_o = 1'b1; l1_req_write_o = 1'b1;
        l1_req_addr_o = state_base_q + 20'd24;
        l1_req_wdata_o = {8'd0, 8'd0, 8'd0, exponent_q, multiplier_q};
        l1_req_wstrb_o = 8'hff;
      end
      ST_WRITE_Q31_RSP: l1_rsp_ready_o = 1'b1;
      ST_CLEAR_SUMMARY0_REQ, ST_CLEAR_SUMMARY1_REQ,
      ST_CLEAR_COUNTS_REQ, ST_CLEAR_FINAL_REQ: begin
        l1_req_valid_o = 1'b1; l1_req_write_o = 1'b1;
        case (state_q)
          ST_CLEAR_SUMMARY0_REQ: l1_req_addr_o = state_base_q + 20'd32;
          ST_CLEAR_SUMMARY1_REQ: l1_req_addr_o = state_base_q + 20'd40;
          ST_CLEAR_COUNTS_REQ:   l1_req_addr_o = state_base_q + 20'd48;
          default:               l1_req_addr_o = state_base_q + 20'd56;
        endcase
        l1_req_wdata_o = 64'd0; l1_req_wstrb_o = 8'hff;
      end
      ST_CLEAR_SUMMARY0_RSP, ST_CLEAR_SUMMARY1_RSP,
      ST_CLEAR_COUNTS_RSP, ST_CLEAR_FINAL_RSP: l1_rsp_ready_o = 1'b1;
      default: begin end
    endcase
  end

  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;

  wire l1_request_fire = l1_req_valid_o && l1_req_ready_i;
  wire l1_response_fire = l1_rsp_valid_i && l1_rsp_ready_o;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      src_base_q <= 0; state_base_q <= 0; dst_base_q <= 0; length_q <= 0;
      source_beats_q <= 0; output_beats_q <= 0;
      flags_q <= 0; total_tiles_q <= 0; clipping_q <= 0;
      source_scale_q <= 0; code_multiplier_q <= 0;
      int_absmax_q <= 0; source_int8_q <= 1'b0;
      absmax_q <= 0; clipped_max_q <= 0; scale_q <= SCALE_FLOOR;
      inverse_scale_q <= SCALE_FLOOR_RECIP;
      multiplier_q <= 32'h4000_0000; exponent_q <= 8'd54;
      code_exponent_q <= 8'd0;
      status_q <= NPU_STATUS_SUCCESS; fault_addr_q <= 0; progress_q <= 0;
      error_q <= 1'b0;
      pass1_issue_q <= 0; pass1_receive_q <= 0;
      pass2_issue_q <= 0; pass2_read_rsp_q <= 0;
      pass2_fma_issue_q <= 0; pass2_fma_rsp_q <= 0;
      pass2_write_rsp_q <= 0; prefer_write_q <= 1'b0;
      pack_data_q <= 0; pack_pairs_q <= 0; pack_output_index_q <= 0;
    end else begin
      if (task_start) begin
        src_base_q <= src_base_i;
        state_base_q <= state_base_i;
        dst_base_q <= dst_base_i;
        length_q <= length_i;
        source_int8_q <= source_int8_i;
        source_beats_q <= source_int8_i
            ? ({3'd0, length_i[12:3]} + {12'd0, |length_i[2:0]})
            : ({1'b0, length_i[12:1]} + {12'd0, length_i[0]});
        output_beats_q <= length_i[12:3] + {9'd0, |length_i[2:0]};
        status_q <= desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 0; progress_q <= 0; error_q <= !desc_valid_i;
        absmax_q <= 0;
        int_absmax_q <= 0;
        code_multiplier_q <= 0;
        code_exponent_q <= 0;
        pass1_issue_q <= 0; pass1_receive_q <= 0;
        pass2_issue_q <= 0; pass2_read_rsp_q <= 0;
        pass2_fma_issue_q <= 0; pass2_fma_rsp_q <= 0;
        pass2_write_rsp_q <= 0; prefer_write_q <= 1'b0;
        pack_data_q <= 0; pack_pairs_q <= 0; pack_output_index_q <= 0;
        state_q <= desc_valid_i ? ST_STATE0_REQ : ST_DONE;
      end else case (state_q)
        ST_IDLE: begin end
        ST_STATE0_REQ: if (l1_request_fire) state_q <= ST_STATE0_RSP;
        ST_STATE0_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q}; state_q <= ST_DONE;
          end else if (l1_rsp_rdata_i[31:0] != M4TS_MAGIC ||
                       l1_rsp_rdata_i[63:32] != M4TS_VERSION) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
          end else state_q <= ST_STATE1_REQ;
        end
        ST_STATE1_REQ: if (l1_request_fire) state_q <= ST_STATE1_RSP;
        ST_STATE1_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd8}; state_q <= ST_DONE;
          end else if (l1_rsp_rdata_i[31:0] != 0 ||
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
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd16}; state_q <= ST_DONE;
          end else if (!fp32_positive_nonzero(l1_rsp_rdata_i[63:32]) ||
                       l1_rsp_rdata_i[63:32] > 32'h3f80_0000) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
          end else if (source_int8_q &&
                       !fp32_positive_nonzero(l1_rsp_rdata_i[31:0])) begin
            status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
          end else begin
            source_scale_q <= l1_rsp_rdata_i[31:0];
            clipping_q <= l1_rsp_rdata_i[63:32];
            state_q <= ST_CLEAR_READY_REQ;
          end
        end
        ST_CLEAR_READY_REQ: if (l1_request_fire) state_q <= ST_CLEAR_READY_RSP;
        ST_CLEAR_READY_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd8}; state_q <= ST_DONE;
          end else state_q <= ST_PASS1;
        end
        ST_PASS1: begin
          if (l1_request_fire) pass1_issue_q <= pass1_issue_q + 1'b1;
          if (l1_response_fire) begin
            pass1_receive_q <= pass1_receive_q + 1'b1;
            if (l1_rsp_status_i != 0 && !error_q) begin
              error_q <= 1'b1; status_q <= memory_status_to_task(l1_rsp_status_i);
              fault_addr_q <= {28'd0, src_base_q +
                  {4'd0, pass1_receive_q, 3'b000}};
            end else if (l1_rsp_status_i == 0) begin
              if (!source_int8_q &&
                  (fp32_invalid(l1_rsp_rdata_i[30:23]) ||
                  (!((pass1_receive_q + 1'b1 == source_beats_q) && length_q[0]) &&
                   fp32_invalid(l1_rsp_rdata_i[62:55])))) begin
                error_q <= 1'b1; status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
                fault_addr_q <= {28'd0, src_base_q +
                    {4'd0, pass1_receive_q, 3'b000}};
              end else if (source_int8_q) begin
                if (int8_beat_absmax(
                    l1_rsp_rdata_i,
                    (pass1_receive_q + 1'b1 == source_beats_q &&
                     |length_q[2:0]) ? {1'b0, length_q[2:0]} : 4'd8) >
                    int_absmax_q)
                  int_absmax_q <= int8_beat_absmax(
                      l1_rsp_rdata_i,
                      (pass1_receive_q + 1'b1 == source_beats_q &&
                       |length_q[2:0]) ? {1'b0, length_q[2:0]} : 4'd8);
              end else begin
                if (l1_rsp_rdata_i[30:0] > absmax_q[30:0])
                  absmax_q <= {1'b0, l1_rsp_rdata_i[30:0]};
                if (!((pass1_receive_q + 1'b1 == source_beats_q) && length_q[0]) &&
                    l1_rsp_rdata_i[62:32] >
                    (l1_rsp_rdata_i[30:0] > absmax_q[30:0]
                       ? l1_rsp_rdata_i[30:0] : absmax_q[30:0]))
                  absmax_q <= {1'b0, l1_rsp_rdata_i[62:32]};
              end
            end
            if (pass1_receive_q + 1'b1 == source_beats_q) begin
              if (error_q || l1_rsp_status_i != 0 ||
                  (!source_int8_q &&
                   (fp32_invalid(l1_rsp_rdata_i[30:23]) ||
                    (!length_q[0] && fp32_invalid(l1_rsp_rdata_i[62:55])))))
                state_q <= ST_DONE;
              else if ((source_int8_q && int_absmax_q == 0 &&
                        int8_beat_absmax(
                          l1_rsp_rdata_i,
                          |length_q[2:0] ? {1'b0, length_q[2:0]} : 4'd8) == 0) ||
                       (!source_int8_q && absmax_q == 0 &&
                        l1_rsp_rdata_i[30:0] == 0 &&
                        (length_q[0] || l1_rsp_rdata_i[62:32] == 0))) begin
                scale_q <= SCALE_FLOOR;
                inverse_scale_q <= SCALE_FLOOR_RECIP;
                multiplier_q <= 32'h4000_0000;
                exponent_q <= 8'd54;
                state_q <= ST_PASS2;
              end else state_q <= ST_CLIP_REQ;
            end
          end
        end
        ST_CLIP_REQ: if (math_req_valid && math_req_ready) state_q <= ST_CLIP_RSP;
        ST_CLIP_RSP: if (math_rsp_valid && math_rsp_ready) begin
          clipped_max_q <= math_result;
          state_q <= fp32_invalid(math_result[30:23]) ? ST_DONE : ST_SCALE_REQ;
          if (fp32_invalid(math_result[30:23]))
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
        end
        ST_SCALE_REQ: if (math_req_valid && math_req_ready) state_q <= ST_SCALE_RSP;
        ST_SCALE_RSP: if (math_rsp_valid && math_rsp_ready) begin
          if (fp32_invalid(math_result[30:23])) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= ST_DONE;
          end else if (!source_int8_q &&
                       math_result[30:0] < SCALE_FLOOR[30:0]) begin
            scale_q <= SCALE_FLOOR;
            inverse_scale_q <= SCALE_FLOOR_RECIP;
            multiplier_q <= 32'h4000_0000;
            exponent_q <= 8'd54;
            state_q <= ST_PASS2;
          end else begin
            scale_q <= math_result;
            if (!source_int8_q)
              q31_from_scale(math_result[30:0], multiplier_q, exponent_q);
            state_q <= ST_RECIP_REQ;
          end
        end
        ST_RECIP_REQ: if (math_req_valid && math_req_ready) state_q <= ST_RECIP_RSP;
        ST_RECIP_RSP: if (math_rsp_valid && math_rsp_ready) begin
          if (fp32_invalid(math_result[30:23]) || math_result[30:0] == 0) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= ST_DONE;
          end else if (source_int8_q) begin
            q31_from_scale(
                math_result[30:0], code_multiplier_q, code_exponent_q);
            state_q <= ST_SOURCE_SCALE_REQ;
          end else begin
            inverse_scale_q <= math_result; state_q <= ST_PASS2;
          end
        end
        ST_SOURCE_SCALE_REQ:
          if (math_req_valid && math_req_ready) state_q <= ST_SOURCE_SCALE_RSP;
        ST_SOURCE_SCALE_RSP: if (math_rsp_valid && math_rsp_ready) begin
          if (fp32_invalid(math_result[30:23]) || math_result[30:0] == 0) begin
            status_q <= NPU_STATUS_NUMERIC_EXCEPTION; state_q <= ST_DONE;
          end else if (math_result[30:0] < SCALE_FLOOR[30:0]) begin
            scale_q <= SCALE_FLOOR;
            multiplier_q <= 32'h4000_0000;
            exponent_q <= 8'd54;
            state_q <= ST_PASS2;
          end else begin
            scale_q <= math_result;
            q31_from_scale(math_result[30:0], multiplier_q, exponent_q);
            state_q <= ST_PASS2;
          end
        end
        ST_PASS2: begin
          if (l1_request_fire) begin
            prefer_write_q <= ~prefer_write_q;
            if (choose_pass2_write) begin end
            else pass2_issue_q <= pass2_issue_q + 1'b1;
          end
          if (l1_response_fire && tag_m_valid) begin
            if (l1_rsp_status_i != 0 && !error_q) begin
              error_q <= 1'b1; status_q <= memory_status_to_task(l1_rsp_status_i);
              fault_addr_q <= {28'd0, tag_is_write
                  ? dst_base_q + {7'd0, tag_beat[9:0], 3'b000}
                  : src_base_q + {4'd0, tag_beat, 3'b000}};
            end
            if (tag_is_write)
              pass2_write_rsp_q <= pass2_write_rsp_q + 1'b1;
            else begin
              pass2_read_rsp_q <= pass2_read_rsp_q + 1'b1;
              if (l1_rsp_status_i == 0) begin
                pass2_fma_issue_q <= pass2_fma_issue_q + 1'b1;
                if (source_int8_q)
                  pass2_fma_rsp_q <= pass2_fma_rsp_q + 1'b1;
              end
            end
          end
          if (!source_int8_q && accept_pair) begin
            pass2_fma_rsp_q <= pass2_fma_rsp_q + 1'b1;
            if (complete_pack) begin
              pack_data_q <= 0; pack_pairs_q <= 0;
              pack_output_index_q <= pack_output_index_q + 1'b1;
            end else begin
              pack_data_q <= pack_with_pair;
              pack_pairs_q <= pack_pairs_q + 1'b1;
            end
          end
          if (error_q && pass2_read_rsp_q == pass2_issue_q &&
              pass2_fma_rsp_q == pass2_fma_issue_q &&
              !tag_m_valid && !out_m_valid) state_q <= ST_DONE;
          else if (!error_q && pass2_write_rsp_q == output_beats_q &&
              pass2_fma_rsp_q == source_beats_q && !tag_m_valid &&
              !out_m_valid && pack_pairs_q == 0) begin
            progress_q <= {51'd0, length_q};
            state_q <= ST_WRITE_SCALE_REQ;
          end
        end
        ST_WRITE_SCALE_REQ: if (l1_request_fire) state_q <= ST_WRITE_SCALE_RSP;
        ST_WRITE_SCALE_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd16}; state_q <= ST_DONE;
          end else state_q <= ST_WRITE_Q31_REQ;
        end
        ST_WRITE_Q31_REQ: if (l1_request_fire) state_q <= ST_WRITE_Q31_RSP;
        ST_WRITE_Q31_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd24}; state_q <= ST_DONE;
          end else state_q <= ST_CLEAR_SUMMARY0_REQ;
        end
        ST_CLEAR_SUMMARY0_REQ:
          if (l1_request_fire) state_q <= ST_CLEAR_SUMMARY0_RSP;
        ST_CLEAR_SUMMARY0_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd32};
            state_q <= ST_DONE;
          end else state_q <= ST_CLEAR_SUMMARY1_REQ;
        end
        ST_CLEAR_SUMMARY1_REQ:
          if (l1_request_fire) state_q <= ST_CLEAR_SUMMARY1_RSP;
        ST_CLEAR_SUMMARY1_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd40};
            state_q <= ST_DONE;
          end else state_q <= ST_CLEAR_COUNTS_REQ;
        end
        ST_CLEAR_COUNTS_REQ:
          if (l1_request_fire) state_q <= ST_CLEAR_COUNTS_RSP;
        ST_CLEAR_COUNTS_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd48};
            state_q <= ST_DONE;
          end else state_q <= ST_CLEAR_FINAL_REQ;
        end
        ST_CLEAR_FINAL_REQ:
          if (l1_request_fire) state_q <= ST_CLEAR_FINAL_RSP;
        ST_CLEAR_FINAL_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd56};
            state_q <= ST_DONE;
          end else state_q <= ST_PUBLISH_REQ;
        end
        ST_PUBLISH_REQ: if (l1_request_fire) state_q <= ST_PUBLISH_RSP;
        ST_PUBLISH_RSP: if (l1_response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, state_base_q + 20'd8};
          end
          state_q <= ST_DONE;
        end
        ST_DONE: if (done_ready_i) state_q <= ST_IDLE;
        default: state_q <= ST_IDLE;
      endcase
    end
  end

  wire unused_fma_tag_check = ^{fma0_rsp_tag_i[22:13], fma1_rsp_tag_i,
      quant0[8], quant1[8]};

endmodule
