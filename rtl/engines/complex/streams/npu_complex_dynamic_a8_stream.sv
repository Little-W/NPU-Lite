/*
 * Per-token dynamic FP32-to-INT8 quantization for GROUP_REQUANT.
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
  input  wire           clk_i,
  input  wire           reset_n,

  input  wire           task_valid_i,
  output wire           task_ready_o,
  input  wire           desc_valid_i,
  input  wire           source_int8_i,
  input  wire  [20:0]   src_base_i,
  input  wire  [20:0]   state_base_i,
  input  wire  [20:0]   dst_base_i,
  input  wire  [12:0]   length_i,

  output wire           done_valid_o,
  input  wire           done_ready_i,
  output wire  [7:0]    done_status_o,
  output wire  [47:0]   done_fault_addr_o,
  output wire  [63:0]   done_progress_o,

  output wire           write_intent_o,
  output wire  [20:0]   write_intent_addr_o,

  output wire           l1_req_valid_o,
  input  wire           l1_req_ready_i,
  output wire           l1_req_write_o,
  output wire  [20:0]   l1_req_addr_o,
  output wire  [63:0]   l1_req_wdata_o,
  output wire  [7:0]    l1_req_wstrb_o,
  input  wire           l1_rsp_valid_i,
  output wire           l1_rsp_ready_o,
  input  wire  [63:0]   l1_rsp_rdata_i,
  input  wire  [2:0]    l1_rsp_status_i,

  output wire           fma0_req_valid_o,
  input  wire            fma0_req_ready_i,
  output wire  [31:0]   fma0_req_a_o,
  output wire  [31:0]   fma0_req_b_o,
  output wire  [31:0]   fma0_req_c_o,
  output wire  [22:0]   fma0_req_tag_o,
  input  wire           fma0_rsp_valid_i,
  output wire           fma0_rsp_ready_o,
  input  wire  [31:0]   fma0_rsp_result_i,
  input  wire  [22:0]   fma0_rsp_tag_i,

  output wire           fma1_req_valid_o,
  input  wire           fma1_req_ready_i,
  output wire  [31:0]   fma1_req_a_o,
  output wire  [31:0]   fma1_req_b_o,
  output wire  [31:0]   fma1_req_c_o,
  output wire  [22:0]   fma1_req_tag_o,
  input  wire           fma1_rsp_valid_i,
  output wire           fma1_rsp_ready_o,
  input  wire  [31:0]   fma1_rsp_result_i,
  input  wire  [22:0]   fma1_rsp_tag_i,

  output wire           math_req_valid_o,
  input  wire           math_req_ready_i,
  output wire  [3:0]    math_operation_o,
  output wire  [31:0]   math_operand0_o,
  output wire  [31:0]   math_operand1_o,
  input  wire           math_rsp_valid_i,
  output wire           math_rsp_ready_o,
  input  wire  [31:0]   math_result_i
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

  // The state only selects coarse task phases.  State-record words, dependent
  // scalar math and result metadata are advanced by compact indices below;
  // the row scans themselves remain valid/ready streams with tag/output FIFOs.
  typedef enum logic [3:0] {
    ST_IDLE,
    ST_STATE_REQ, ST_STATE_RSP,
    ST_CLEAR_READY_REQ, ST_CLEAR_READY_RSP,
    ST_PASS1, ST_PASS1_DRAIN,
    ST_MATH_REQ, ST_MATH_RSP,
    ST_PASS2,
    ST_META_REQ, ST_META_RSP,
    ST_DONE
  } state_t;

  state_t state_q;
  logic [20:0] src_base_q, state_base_q, dst_base_q;
  logic [12:0] length_q;
  logic [12:0] source_beats_q;
  logic [12:0] source_last_beat_q;
  logic [9:0] output_beats_q;
  logic [31:0] flags_q, total_tiles_q, clipping_q;
  logic [31:0] absmax_q, clipped_max_q, scale_q, inverse_scale_q;
  logic [31:0] source_scale_q, code_multiplier_q;
  logic [8:0] int_absmax_q;
  logic [8:0] int_absmax_partial_q;
  logic int_absmax_partial_valid_q;
  logic [63:0] int8_absmax_data_q;
  logic [3:0] int8_absmax_valid_bytes_q;
  logic int8_absmax_data_valid_q;
  logic source_int8_q;
  logic [31:0] multiplier_q;
  logic [7:0] exponent_q, code_exponent_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;
  logic error_q;
  // 状态头读取与元数据写回流水计数器，消除逐拍停等 L1 往返气泡。
  logic [1:0] state_index_q, state_rsp_q, math_step_q;
  logic [2:0] meta_index_q, meta_rsp_q;

  logic [12:0] pass1_issue_q, pass1_receive_q;
  logic [12:0] pass2_issue_q, pass2_read_rsp_q;
  logic [12:0] pass2_fma_issue_q, pass2_fma_rsp_q;
  logic [9:0] pass2_write_rsp_q;
  logic prefer_write_q;

  // Elastic boundary between the shared FMA result FIFOs and INT8 RNE/pack.
  // This keeps the converter off the FMA result FIFO's data/ready cone while
  // allowing one result pair per cycle when the output path is ready.
  logic pair_stage_valid_q;
  logic [31:0] pair_stage_result0_q, pair_stage_result1_q;
  logic [12:0] pair_stage_beat_q;
  logic quant_stage_valid_q;
  logic [8:0] quant_stage_result0_q, quant_stage_result1_q;
  logic [12:0] quant_stage_beat_q;

  logic [63:0] pack_data_q;
  logic [1:0] pack_pairs_q;
  logic [9:0] pack_output_index_q;
  logic int8_product_valid_q;
  logic [319:0] int8_product_data_q;
  logic [7:0] int8_product_negative_q;
  logic [7:0] int8_product_strb_q;
  logic [9:0] int8_product_index_q;
  logic int8_result_valid_q;
  logic [63:0] int8_result_data_q;
  logic [7:0] int8_result_strb_q;
  logic [9:0] int8_result_index_q;

  wire math_req_valid = math_req_valid_o;
  wire math_req_ready = math_req_ready_i;
  wire math_rsp_valid = math_rsp_valid_i;
  wire math_rsp_ready = math_rsp_ready_o;
  wire [31:0] math_result = math_result_i;
  logic [3:0] math_operation;
  logic [31:0] math_operand0, math_operand1;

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
  wire math_phase = state_q == ST_MATH_REQ || state_q == ST_MATH_RSP;
  assign math_operation_o = math_operation;
  assign math_operand0_o = math_operand0;
  assign math_operand1_o = math_operand1;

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
    logic [8:0] lane_magnitude [0:7];
    logic [8:0] pair_maximum [0:3];
    logic [8:0] group_maximum [0:1];
    logic [7:0] lane;
    integer index;
    begin
      for (index = 0; index < 8; index = index + 1) begin
        lane = data[index*8 +: 8];
        magnitude = lane[7] ? {1'b0, (~lane) + 1'b1} : {1'b0, lane};
        lane_magnitude[index] = index < valid_bytes ? magnitude : 9'd0;
      end
      // Keep the eight-way reduction balanced.  A serial maximum chain puts
      // seven dependent comparisons on the L1-response-to-absmax path.
      for (index = 0; index < 4; index = index + 1)
        pair_maximum[index] = lane_magnitude[2*index] >
                              lane_magnitude[2*index + 1]
                            ? lane_magnitude[2*index]
                            : lane_magnitude[2*index + 1];
      for (index = 0; index < 2; index = index + 1)
        group_maximum[index] = pair_maximum[2*index] >
                               pair_maximum[2*index + 1]
                             ? pair_maximum[2*index]
                             : pair_maximum[2*index + 1];
      int8_beat_absmax = group_maximum[0] > group_maximum[1]
                       ? group_maximum[0] : group_maximum[1];
    end
  endfunction

  function automatic logic [39:0] int8_scale_product(
    input logic [7:0] value,
    input logic [31:0] multiplier
  );
    logic [7:0] magnitude8;
    logic [31:0] significand_product;
    begin
      magnitude8 = value[7] ? (~value) + 1'b1 : value;
      // q31_from_scale 恒为 {0,1,fraction[22:0],7'b0}；仅乘 24 位有效尾数。
      // 固定七个零位在乘积末端补回，40 位 RNE 输入及 exponent 完全不变。
      significand_product = magnitude8 * multiplier[30:7];
      int8_scale_product = {1'b0, significand_product, 7'd0};
    end
  endfunction

  // 八条 lane 共用标准移位辅助单元的实现结构：商、guard、sticky 来自同一桶形网络。
  // 保持原超范围 shift 清零及正负饱和合同，不新增流水级或回压路径。
  wire [63:0] int8_rounded_codes;
  for (genvar lane = 0; lane < 8; lane++) begin : g_int8_round
    wire [7:0] quotient, rounded;
    wire overflow, guard_bit, sticky_bit;
    npu_unsigned_round_shift #(.WIDTH(40), .KEPT_BITS(8)) u_shift (
      .magnitude_i(int8_product_data_q[lane*40 +: 40]),
      .shift_i(code_exponent_q), .quotient_o(quotient),
      .upper_nonzero_o(overflow), .guard_o(guard_bit), .sticky_o(sticky_bit)
    );
    assign rounded = quotient + {7'd0, guard_bit && (sticky_bit || quotient[0])};
    assign int8_rounded_codes[lane*8 +: 8] = int8_product_negative_q[lane]
        ? ((overflow || quotient >= 8'd128 || rounded >= 8'd128)
            ? 8'h80 : (~rounded) + 8'd1)
        : ((overflow || quotient >= 8'd127 || rounded >= 8'd127)
            ? 8'h7f : rounded);
  end


  function automatic logic fp32_positive_nonzero(input logic [31:0] value);
    return !value[31] && value[30:0] != 0 && value[30:23] != 8'hff;
  endfunction

  function automatic logic [8:0] fp32_to_int8_rne(input logic [31:0] value);
    logic sign;
    logic [7:0] biased_exp;
    logic [23:0] significand;
    logic [7:0] whole, rounded;
    logic guard_bit, sticky_bit;
    begin
      sign = value[31];
      biased_exp = value[30:23];
      significand = {1'b1, value[22:0]};
      whole = 8'd0;
      rounded = 0;
      guard_bit = 1'b0;
      sticky_bit = 1'b0;
      if (biased_exp == 8'hff) begin
        fp32_to_int8_rne = {1'b1, sign ? 8'h80 : 8'h7f};
      end else if (biased_exp < 8'd126) begin
        // Subnormals and magnitudes below 0.5 round to zero.
        fp32_to_int8_rne = 9'd0;
      end else if (biased_exp == 8'd126) begin
        // At exactly 0.5, ties-to-even selects zero.
        fp32_to_int8_rne = {1'b0, (value[22:0] == 0)
            ? 8'd0 : (sign ? 8'hff : 8'd1)};
      end else if (biased_exp >= 8'd134) begin
        // Exponent 7 or greater is outside the signed INT8 range.
        fp32_to_int8_rne = {1'b0, sign ? 8'h80 : 8'h7f};
      end else begin
        // For exponents 0..6, select the retained integer, guard, and
        // sticky bits directly. This keeps the conversion within an 8-bit
        // rounding add and avoids a 32-bit variable mask/shift chain.
        case (biased_exp)
          8'd127: begin
            whole = {7'd0, significand[23]};
            guard_bit = significand[22];
            sticky_bit = |significand[21:0];
          end
          8'd128: begin
            whole = {6'd0, significand[23:22]};
            guard_bit = significand[21];
            sticky_bit = |significand[20:0];
          end
          8'd129: begin
            whole = {5'd0, significand[23:21]};
            guard_bit = significand[20];
            sticky_bit = |significand[19:0];
          end
          8'd130: begin
            whole = {4'd0, significand[23:20]};
            guard_bit = significand[19];
            sticky_bit = |significand[18:0];
          end
          8'd131: begin
            whole = {3'd0, significand[23:19]};
            guard_bit = significand[18];
            sticky_bit = |significand[17:0];
          end
          8'd132: begin
            whole = {2'd0, significand[23:18]};
            guard_bit = significand[17];
            sticky_bit = |significand[16:0];
          end
          default: begin
            whole = {1'd0, significand[23:17]};
            guard_bit = significand[16];
            sticky_bit = |significand[15:0];
          end
        endcase
        rounded = whole + {7'd0, (guard_bit && (sticky_bit || whole[0]))};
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

  // 将归一化正浮点 scale 拆解为 Q31 尾数与移位指数（纯组合逻辑，避免 always_ff 中 task 输出引发阻塞/非阻塞混用）。
  wire [31:0] math_q31_multiplier = {1'b0, 1'b1, math_result[22:0], 7'd0};
  wire [7:0]  math_q31_exponent   = 8'(157 - integer'(math_result[30:23]));

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  // 明确同步BRAM，避免LUTRAM到同slice读寄存器的过短保持路径；读延迟不变。
  npu_sync_fifo #(.WIDTH(14), .DEPTH(32), .BLOCK_RAM(1'b1), .CUT_READY(1'b1))
      u_request_tag_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(tag_s_valid), .s_ready_o(tag_s_ready), .s_data_i(tag_s_data),
    .m_valid_o(tag_m_valid), .m_ready_i(tag_m_ready), .m_data_o(tag_m_data),
    .empty_after_o(unused_tag_empty_after)
  );

  npu_sync_fifo #(.WIDTH(82), .DEPTH(8), .BLOCK_RAM(1'b1), .CUT_READY(1'b1)) u_output_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(out_s_valid), .s_ready_o(out_s_ready), .s_data_i(out_s_data),
    .m_valid_o(out_m_valid), .m_ready_i(out_m_ready), .m_data_o(out_m_data),
    .empty_after_o(unused_out_empty_after)
  );

  always_comb begin
    math_operation = MATH_MUL;
    math_operand0 = 32'd0;
    math_operand1 = 32'd0;
    case (math_step_q)
      2'd0: begin
        math_operand0 = source_int8_q
            ? uint8_magnitude_to_fp32(int_absmax_q) : absmax_q;
        math_operand1 = clipping_q;
      end
      2'd1: begin
        math_operand0 = clipped_max_q;
        math_operand1 = ONE_OVER_127;
      end
      2'd2: begin
        math_operation = MATH_RECIP;
        math_operand0 = scale_q;
      end
      default: begin
        math_operand0 = source_scale_q;
        math_operand1 = scale_q;
      end
    endcase
  end

  wire pass2_read_response = state_q == ST_PASS2 && tag_m_valid &&
      !tag_is_write && l1_rsp_valid_i;
  wire pass2_pair_ready = fma0_req_ready_i && fma1_req_ready_i;
  assign fma0_req_valid_o = !math_phase &&
      (!source_int8_q && pass2_read_response &&
       l1_rsp_status_i == 0 && fma1_req_ready_i);
  assign fma0_req_a_o = l1_rsp_rdata_i[31:0];
  assign fma0_req_b_o = inverse_scale_q;
  assign fma0_req_c_o = 32'd0;
  assign fma0_req_tag_o = {10'd0, tag_beat};
  assign fma1_req_valid_o = !math_phase && !source_int8_q && pass2_read_response &&
      l1_rsp_status_i == 0 && fma0_req_ready_i;
  assign fma1_req_a_o = l1_rsp_rdata_i[63:32];
  assign fma1_req_b_o = inverse_scale_q;
  assign fma1_req_c_o = 32'd0;
  assign fma1_req_tag_o = {10'd0, tag_beat};
  assign math_req_valid_o = state_q == ST_MATH_REQ;
  assign math_rsp_ready_o = state_q == ST_MATH_RSP;

  wire pair_input_valid = state_q == ST_PASS2 && !source_int8_q &&
      fma0_rsp_valid_i && fma1_rsp_valid_i;
  wire [8:0] quant0 = fp32_to_int8_rne(pair_stage_result0_q);
  wire [8:0] quant1 = fp32_to_int8_rne(pair_stage_result1_q);
  wire [12:0] result_beat = quant_stage_beat_q;
  wire result_last_beat = result_beat == source_last_beat_q;
  wire complete_pack = pack_pairs_q == 2'd3 || result_last_beat;
  wire accept_pair = quant_stage_valid_q && (!complete_pack || out_s_ready);
  wire quant_stage_ready = !quant_stage_valid_q || accept_pair;
  wire pair_stage_fire = pair_stage_valid_q && quant_stage_ready;
  wire pair_stage_ready = !pair_stage_valid_q || pair_stage_fire;
  assign fma0_rsp_ready_o = !math_phase && !source_int8_q && pair_stage_ready &&
      fma1_rsp_valid_i;
  assign fma1_rsp_ready_o = !math_phase && !source_int8_q && pair_stage_ready &&
      fma0_rsp_valid_i;
  wire pair_input_fire = pair_input_valid && fma0_rsp_ready_o &&
      fma1_rsp_ready_o;

  logic [63:0] pack_with_pair;
  logic [7:0] pack_strb;
  logic [7:0] int8_pack_strb;
  wire int8_read_response = source_int8_q && pass2_read_response;
  wire int8_result_slot_ready = !int8_result_valid_q || out_s_ready;
  wire int8_product_slot_ready = !int8_product_valid_q ||
                                 int8_result_slot_ready;
  integer int8_capture_lane;
  integer int8_round_lane;
  always_comb begin
    pack_with_pair = pack_data_q;
    pack_with_pair[pack_pairs_q*16 +: 8] = quant_stage_result0_q[7:0];
    pack_with_pair[pack_pairs_q*16 + 8 +: 8] = quant_stage_result1_q[7:0];
    if (result_last_beat && length_q[0])
      pack_with_pair[pack_pairs_q*16 + 8 +: 8] = 8'd0;
    case (pack_pairs_q)
      2'd0: pack_strb = result_last_beat && length_q[0] ? 8'h01 : 8'h03;
      2'd1: pack_strb = result_last_beat && length_q[0] ? 8'h07 : 8'h0f;
      2'd2: pack_strb = result_last_beat && length_q[0] ? 8'h1f : 8'h3f;
      default: pack_strb = result_last_beat && length_q[0] ? 8'h7f : 8'hff;
    endcase
    if (tag_beat == source_last_beat_q && |length_q[2:0])
      int8_pack_strb = 8'((9'd1 << length_q[2:0]) - 1'b1);
    else
      int8_pack_strb = 8'hff;
  end
  assign out_s_valid = source_int8_q
      ? int8_result_valid_q
      : (accept_pair && complete_pack);
  assign out_s_data = source_int8_q
      ? {int8_result_index_q, int8_result_strb_q, int8_result_data_q}
      : {pack_output_index_q, pack_strb, pack_with_pair};

  wire [12:0] task_source_beats = source_int8_i
      ? ({3'd0, length_i[12:3]} + {12'd0, |length_i[2:0]})
      : ({1'b0, length_i[12:1]} + {12'd0, length_i[0]});

  wire pass2_read_candidate = state_q == ST_PASS2 && !error_q &&
      pass2_issue_q < source_beats_q;
  wire pass2_write_candidate = state_q == ST_PASS2 && out_m_valid;
  wire choose_pass2_write = pass2_write_candidate &&
      (!pass2_read_candidate || prefer_write_q);

  // L1 请求/响应控制由组合逻辑驱动内部信号，再经连续赋值输出至显式 wire 端口。
  logic        l1_req_valid_comb;
  logic        l1_req_write_comb;
  logic [20:0] l1_req_addr_comb;
  logic [63:0] l1_req_wdata_comb;
  logic [7:0]  l1_req_wstrb_comb;
  logic        l1_rsp_ready_comb;

  always_comb begin
    l1_req_valid_comb = 1'b0;
    l1_req_write_comb = 1'b0;
    l1_req_addr_comb = 20'd0;
    l1_req_wdata_comb = 64'd0;
    l1_req_wstrb_comb = 8'd0;
    l1_rsp_ready_comb = 1'b0;
    tag_s_valid = 1'b0;
    tag_s_data = 14'd0;
    tag_m_ready = 1'b0;
    out_m_ready = 1'b0;
    case (state_q)
      ST_STATE_REQ: begin
        // 连续发射 3 拍状态头读请求并并行回收响应，异常时停止新发并排空在途读。
        l1_req_valid_comb = !error_q && state_index_q < 2'd3;
        l1_req_addr_comb = state_base_q + {16'd0, state_index_q, 3'b000};
        l1_rsp_ready_comb = 1'b1;
      end
      ST_CLEAR_READY_REQ: begin
        l1_req_valid_comb = 1'b1;
        l1_req_write_comb = 1'b1;
        l1_req_addr_comb = state_base_q + 20'd8;
        l1_req_wdata_comb = {total_tiles_q, flags_q & ~32'd1};
        l1_req_wstrb_comb = 8'hff;
      end
      ST_CLEAR_READY_RSP: l1_rsp_ready_comb = 1'b1;
      ST_PASS1: begin
        // Once a read has failed or contained a non-finite value, continue
        // issuing and draining the ordered row.  This avoids abandoning
        // already accepted requests before their responses have returned.
        l1_req_valid_comb = pass1_issue_q < source_beats_q;
        l1_req_addr_comb = src_base_q + {4'd0, pass1_issue_q, 3'b000};
        l1_rsp_ready_comb = 1'b1;
      end
      ST_PASS2: begin
        l1_req_valid_comb = (pass2_read_candidate || pass2_write_candidate) &&
            tag_s_ready;
        l1_req_write_comb = choose_pass2_write;
        l1_req_addr_comb = choose_pass2_write
            ? dst_base_q + {7'd0, out_index, 3'b000}
            : src_base_q + {4'd0, pass2_issue_q, 3'b000};
        l1_req_wdata_comb = choose_pass2_write ? out_data : 64'd0;
        l1_req_wstrb_comb = choose_pass2_write ? out_strb : 8'd0;
        tag_s_valid = l1_req_valid_comb && l1_req_ready_i;
        tag_s_data = {choose_pass2_write,
            choose_pass2_write ? {3'd0, out_index} : pass2_issue_q};
        out_m_ready = tag_s_valid && choose_pass2_write;
        l1_rsp_ready_comb = tag_m_valid &&
            (tag_is_write || l1_rsp_status_i != 0 ||
             (source_int8_q ? int8_product_slot_ready : pass2_pair_ready));
        tag_m_ready = l1_rsp_valid_i && l1_rsp_ready_comb;
      end
      ST_META_REQ: begin
        // 前 6 拍元数据写回连续发射，待 6 拍响应全部无错完成后再发布第 7 拍 A8_READY。
        l1_req_valid_comb = !error_q &&
            (meta_index_q < 3'd6 ||
             (meta_index_q == 3'd6 && meta_rsp_q == 3'd6));
        l1_req_write_comb = 1'b1;
        l1_req_wstrb_comb = 8'hff;
        l1_rsp_ready_comb = 1'b1;
        case (meta_index_q)
          3'd0: begin
            l1_req_addr_comb = state_base_q + 21'd16;
            l1_req_wdata_comb = {clipping_q, scale_q};
          end
          3'd1: begin
            l1_req_addr_comb = state_base_q + 21'd24;
            l1_req_wdata_comb = {8'd0, 8'd0, 8'd0, exponent_q, multiplier_q};
          end
          3'd2: l1_req_addr_comb = state_base_q + 21'd32;
          3'd3: l1_req_addr_comb = state_base_q + 21'd40;
          3'd4: l1_req_addr_comb = state_base_q + 21'd48;
          3'd5: l1_req_addr_comb = state_base_q + 21'd56;
          default: begin
            l1_req_addr_comb = state_base_q + 21'd8;
            l1_req_wdata_comb = {total_tiles_q, flags_q | 32'd1};
          end
        endcase
      end
      default: begin end
    endcase
  end

  assign l1_req_valid_o = l1_req_valid_comb;
  assign l1_req_write_o = l1_req_write_comb;
  assign l1_req_addr_o = l1_req_addr_comb;
  assign l1_req_wdata_o = l1_req_wdata_comb;
  assign l1_req_wstrb_o = l1_req_wstrb_comb;
  assign l1_rsp_ready_o = l1_rsp_ready_comb;

  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;

  wire l1_request_fire = l1_req_valid_o && l1_req_ready_i;
  wire l1_response_fire = l1_rsp_valid_i && l1_rsp_ready_o;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      src_base_q <= 0; state_base_q <= 0; dst_base_q <= 0; length_q <= 0;
      source_beats_q <= 0; output_beats_q <= 0;
      source_last_beat_q <= 0;
      flags_q <= 0; total_tiles_q <= 0; clipping_q <= 0;
      source_scale_q <= 0; code_multiplier_q <= 0;
      int_absmax_q <= 0; source_int8_q <= 1'b0;
      int_absmax_partial_q <= 0; int_absmax_partial_valid_q <= 1'b0;
      int8_absmax_data_q <= 0; int8_absmax_valid_bytes_q <= 0;
      int8_absmax_data_valid_q <= 1'b0;
      absmax_q <= 0; clipped_max_q <= 0; scale_q <= SCALE_FLOOR;
      inverse_scale_q <= SCALE_FLOOR_RECIP;
      multiplier_q <= 32'h4000_0000; exponent_q <= 8'd54;
      code_exponent_q <= 8'd0;
      status_q <= NPU_STATUS_SUCCESS; fault_addr_q <= 0; progress_q <= 0;
      error_q <= 1'b0;
      state_index_q <= 0; state_rsp_q <= 0; math_step_q <= 0; meta_index_q <= 0; meta_rsp_q <= 0;
      pass1_issue_q <= 0; pass1_receive_q <= 0;
      pass2_issue_q <= 0; pass2_read_rsp_q <= 0;
      pass2_fma_issue_q <= 0; pass2_fma_rsp_q <= 0;
      pass2_write_rsp_q <= 0; prefer_write_q <= 1'b0;
      pair_stage_valid_q <= 1'b0;
      pair_stage_result0_q <= 0; pair_stage_result1_q <= 0;
      pair_stage_beat_q <= 0;
      pack_data_q <= 0; pack_pairs_q <= 0; pack_output_index_q <= 0;
      quant_stage_valid_q <= 1'b0;
      quant_stage_result0_q <= 0; quant_stage_result1_q <= 0;
      quant_stage_beat_q <= 0;
      int8_product_valid_q <= 1'b0;
      int8_product_data_q <= 0; int8_product_negative_q <= 0;
      int8_product_strb_q <= 0; int8_product_index_q <= 0;
      int8_result_valid_q <= 1'b0;
      int8_result_data_q <= 0; int8_result_strb_q <= 0;
      int8_result_index_q <= 0;
    end else begin
      if (task_start) begin
        src_base_q <= src_base_i;
        state_base_q <= state_base_i;
        dst_base_q <= dst_base_i;
        length_q <= length_i;
        source_int8_q <= source_int8_i;
        source_beats_q <= task_source_beats;
        source_last_beat_q <= task_source_beats - 13'd1;
        output_beats_q <= length_i[12:3] + {9'd0, |length_i[2:0]};
        status_q <= desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 0; progress_q <= 0; error_q <= !desc_valid_i;
        absmax_q <= 0;
        int_absmax_q <= 0;
        int_absmax_partial_q <= 0;
        int_absmax_partial_valid_q <= 1'b0;
        int8_absmax_data_q <= 0;
        int8_absmax_valid_bytes_q <= 0;
        int8_absmax_data_valid_q <= 1'b0;
        code_multiplier_q <= 0;
        code_exponent_q <= 0;
        state_index_q <= 0; state_rsp_q <= 0; math_step_q <= 0; meta_index_q <= 0; meta_rsp_q <= 0;
        pass1_issue_q <= 0; pass1_receive_q <= 0;
        pass2_issue_q <= 0; pass2_read_rsp_q <= 0;
        pass2_fma_issue_q <= 0; pass2_fma_rsp_q <= 0;
        pass2_write_rsp_q <= 0; prefer_write_q <= 1'b0;
        pair_stage_valid_q <= 1'b0;
        pair_stage_result0_q <= 0; pair_stage_result1_q <= 0;
        pair_stage_beat_q <= 0;
        quant_stage_valid_q <= 1'b0;
        quant_stage_result0_q <= 0; quant_stage_result1_q <= 0;
        quant_stage_beat_q <= 0;
        pack_data_q <= 0; pack_pairs_q <= 0; pack_output_index_q <= 0;
        int8_product_valid_q <= 1'b0;
        int8_product_data_q <= 0; int8_product_negative_q <= 0;
        int8_product_strb_q <= 0; int8_product_index_q <= 0;
        int8_result_valid_q <= 1'b0;
        int8_result_data_q <= 0; int8_result_strb_q <= 0;
        int8_result_index_q <= 0;
        state_q <= desc_valid_i ? ST_STATE_REQ : ST_DONE;
      end else begin
        if (state_q != ST_PASS2 || source_int8_q) begin
          pair_stage_valid_q <= 1'b0;
          quant_stage_valid_q <= 1'b0;
        end else begin
          if (pair_stage_ready) begin
            pair_stage_valid_q <= pair_input_fire;
            if (pair_input_fire) begin
              pair_stage_result0_q <= fma0_rsp_result_i;
              pair_stage_result1_q <= fma1_rsp_result_i;
              pair_stage_beat_q <= fma0_rsp_tag_i[12:0];
            end
          end
          if (quant_stage_ready) begin
            quant_stage_valid_q <= pair_stage_valid_q;
            if (pair_stage_valid_q) begin
              quant_stage_result0_q <= quant0;
              quant_stage_result1_q <= quant1;
              quant_stage_beat_q <= pair_stage_beat_q;
            end
          end
        end
        /* Keep one INT8 beat per cycle of scan bandwidth while splitting the
         * byte-lane reduction from the running maximum update.  The L1
         * response only drives the local beat tree; the global max consumes
         * its registered result on the following cycle. */
        if (int_absmax_partial_valid_q) begin
          if (int_absmax_partial_q > int_absmax_q)
            int_absmax_q <= int_absmax_partial_q;
          int_absmax_partial_valid_q <= 1'b0;
        end
        // Register the L1 response before doing the byte-lane absolute-max
        // tree.  L1's selected response data is shared across clients and
        // has a long bank/slot mux path; this boundary keeps that mux out of
        // the reduction path without reducing the one-beat-per-cycle rate.
        if (int8_absmax_data_valid_q) begin
          int_absmax_partial_q <= int8_beat_absmax(
              int8_absmax_data_q, int8_absmax_valid_bytes_q);
          int_absmax_partial_valid_q <= 1'b1;
          int8_absmax_data_valid_q <= 1'b0;
        end
        if (out_s_valid && out_s_ready && source_int8_q)
          int8_result_valid_q <= 1'b0;
        if (int8_product_valid_q && int8_result_slot_ready) begin
          int8_result_valid_q <= 1'b1;
          int8_result_strb_q <= int8_product_strb_q;
          int8_result_index_q <= int8_product_index_q;
          for (int8_round_lane = 0; int8_round_lane < 8;
               int8_round_lane = int8_round_lane + 1)
            int8_result_data_q[int8_round_lane*8 +: 8] <=
                int8_rounded_codes[int8_round_lane*8 +: 8];
        end
        if (int8_product_valid_q && int8_result_slot_ready)
          int8_product_valid_q <= 1'b0;
        if (l1_response_fire && int8_read_response &&
            l1_rsp_status_i == 0) begin
          int8_product_valid_q <= 1'b1;
          int8_product_strb_q <= int8_pack_strb;
          int8_product_index_q <= tag_beat[9:0];
          for (int8_capture_lane = 0; int8_capture_lane < 8;
               int8_capture_lane = int8_capture_lane + 1) begin
            int8_product_negative_q[int8_capture_lane] <=
                l1_rsp_rdata_i[int8_capture_lane*8 + 7];
            int8_product_data_q[int8_capture_lane*40 +: 40] <=
                int8_scale_product(
                    l1_rsp_rdata_i[int8_capture_lane*8 +: 8],
                    code_multiplier_q);
          end
        end
        case (state_q)
        ST_IDLE: begin end
        ST_STATE_REQ: begin
          logic [1:0] next_state_issue;
          logic [1:0] next_state_rsp;
          logic       state_err_now;
          next_state_issue = state_index_q + {1'b0, l1_request_fire};
          next_state_rsp = state_rsp_q + {1'b0, l1_response_fire};
          state_err_now = 1'b0;
          if (l1_request_fire)
            state_index_q <= next_state_issue;
          if (l1_response_fire) begin
            state_rsp_q <= next_state_rsp;
            if (l1_rsp_status_i != 3'd0) begin
              if (!error_q) begin
                error_q <= 1'b1;
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_addr_q <= {27'd0, state_base_q +
                    {16'd0, state_rsp_q, 3'b000}};
              end
              state_err_now = 1'b1;
            end else if (!error_q) begin
              case (state_rsp_q)
                2'd0: begin
                  if (l1_rsp_rdata_i[31:0] != M4TS_MAGIC ||
                      l1_rsp_rdata_i[63:32] != M4TS_VERSION) begin
                    error_q <= 1'b1;
                    status_q <= NPU_STATUS_BAD_DESC;
                    state_err_now = 1'b1;
                  end
                end
                2'd1: begin
                  if (l1_rsp_rdata_i[31:0] != 32'd0 ||
                      l1_rsp_rdata_i[63:32] == 32'd0) begin
                    error_q <= 1'b1;
                    status_q <= NPU_STATUS_BAD_DESC;
                    state_err_now = 1'b1;
                  end else begin
                    flags_q <= l1_rsp_rdata_i[31:0];
                    total_tiles_q <= l1_rsp_rdata_i[63:32];
                  end
                end
                default: begin
                  if (!fp32_positive_nonzero(l1_rsp_rdata_i[63:32]) ||
                      l1_rsp_rdata_i[63:32] > 32'h3f80_0000 ||
                      (source_int8_q &&
                       !fp32_positive_nonzero(l1_rsp_rdata_i[31:0]))) begin
                    error_q <= 1'b1;
                    status_q <= NPU_STATUS_BAD_DESC;
                    state_err_now = 1'b1;
                  end else begin
                    source_scale_q <= l1_rsp_rdata_i[31:0];
                    clipping_q <= l1_rsp_rdata_i[63:32];
                  end
                end
              endcase
            end
          end
          if ((error_q || state_err_now) &&
              next_state_rsp == next_state_issue)
            state_q <= ST_DONE;
          else if (!(error_q || state_err_now) &&
                   next_state_rsp == 2'd3)
            state_q <= ST_CLEAR_READY_REQ;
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
                  (!(pass1_receive_q == source_last_beat_q && length_q[0]) &&
                   fp32_invalid(l1_rsp_rdata_i[62:55])))) begin
                error_q <= 1'b1; status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
                fault_addr_q <= {28'd0, src_base_q +
                    {4'd0, pass1_receive_q, 3'b000}};
              end else if (source_int8_q) begin
                int8_absmax_data_q <= l1_rsp_rdata_i;
                int8_absmax_valid_bytes_q <=
                    (pass1_receive_q == source_last_beat_q &&
                     |length_q[2:0]) ? {1'b0, length_q[2:0]} : 4'd8;
                int8_absmax_data_valid_q <= 1'b1;
              end else begin
                if (l1_rsp_rdata_i[30:0] > absmax_q[30:0])
                  absmax_q <= {1'b0, l1_rsp_rdata_i[30:0]};
                if (!(pass1_receive_q == source_last_beat_q && length_q[0]) &&
                    l1_rsp_rdata_i[62:32] >
                    (l1_rsp_rdata_i[30:0] > absmax_q[30:0]
                       ? l1_rsp_rdata_i[30:0] : absmax_q[30:0]))
                  absmax_q <= {1'b0, l1_rsp_rdata_i[62:32]};
              end
            end
            if (pass1_receive_q == source_last_beat_q) begin
              if (error_q || l1_rsp_status_i != 0 ||
                  (!source_int8_q &&
                   (fp32_invalid(l1_rsp_rdata_i[30:23]) ||
                    (!length_q[0] && fp32_invalid(l1_rsp_rdata_i[62:55])))))
                state_q <= ST_DONE;
              else if (source_int8_q)
                state_q <= ST_PASS1_DRAIN;
              else if (absmax_q == 0 &&
                        l1_rsp_rdata_i[30:0] == 0 &&
                        (length_q[0] || l1_rsp_rdata_i[62:32] == 0)) begin
                scale_q <= SCALE_FLOOR;
                inverse_scale_q <= SCALE_FLOOR_RECIP;
                multiplier_q <= 32'h4000_0000;
                exponent_q <= 8'd54;
                state_q <= ST_PASS2;
              end else begin
                math_step_q <= 2'd0;
                state_q <= ST_MATH_REQ;
              end
            end
          end
        end
        ST_PASS1_DRAIN: begin
          if (error_q) begin
            state_q <= ST_DONE;
          end else if (int8_absmax_data_valid_q ||
                       int_absmax_partial_valid_q) begin
            state_q <= ST_PASS1_DRAIN;
          end else if (int_absmax_q == 0 && int_absmax_partial_q == 0) begin
            scale_q <= SCALE_FLOOR;
            inverse_scale_q <= SCALE_FLOOR_RECIP;
            multiplier_q <= 32'h4000_0000;
            exponent_q <= 8'd54;
            state_q <= ST_PASS2;
          end else begin
            math_step_q <= 2'd0;
            state_q <= ST_MATH_REQ;
          end
        end
        ST_MATH_REQ:
          if (math_req_valid && math_req_ready) state_q <= ST_MATH_RSP;
        ST_MATH_RSP: if (math_rsp_valid && math_rsp_ready) begin
          case (math_step_q)
            2'd0: begin
              clipped_max_q <= math_result;
              if (fp32_invalid(math_result[30:23])) begin
                status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
                state_q <= ST_DONE;
              end else begin
                math_step_q <= 2'd1;
                state_q <= ST_MATH_REQ;
              end
            end
            2'd1: begin
              if (fp32_invalid(math_result[30:23])) begin
                status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
                state_q <= ST_DONE;
              end else if (!source_int8_q &&
                           math_result[30:0] < SCALE_FLOOR[30:0]) begin
                scale_q <= SCALE_FLOOR;
                inverse_scale_q <= SCALE_FLOOR_RECIP;
                multiplier_q <= 32'h4000_0000;
                exponent_q <= 8'd54;
                state_q <= ST_PASS2;
              end else begin
                scale_q <= math_result;
                if (!source_int8_q) begin
                  multiplier_q <= math_q31_multiplier;
                  exponent_q <= math_q31_exponent;
                end
                math_step_q <= 2'd2;
                state_q <= ST_MATH_REQ;
              end
            end
            2'd2: begin
              if (fp32_invalid(math_result[30:23]) ||
                  math_result[30:0] == 0) begin
                status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
                state_q <= ST_DONE;
              end else if (source_int8_q) begin
                code_multiplier_q <= math_q31_multiplier;
                code_exponent_q <= math_q31_exponent;
                math_step_q <= 2'd3;
                state_q <= ST_MATH_REQ;
              end else begin
                inverse_scale_q <= math_result;
                state_q <= ST_PASS2;
              end
            end
            default: begin
              if (fp32_invalid(math_result[30:23]) ||
                  math_result[30:0] == 0) begin
                status_q <= NPU_STATUS_NUMERIC_EXCEPTION;
                state_q <= ST_DONE;
              end else if (math_result[30:0] < SCALE_FLOOR[30:0]) begin
                scale_q <= SCALE_FLOOR;
                multiplier_q <= 32'h4000_0000;
                exponent_q <= 8'd54;
                state_q <= ST_PASS2;
              end else begin
                scale_q <= math_result;
                multiplier_q <= math_q31_multiplier;
                exponent_q <= math_q31_exponent;
                state_q <= ST_PASS2;
              end
            end
          endcase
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
              !tag_m_valid && !out_m_valid && !int8_product_valid_q &&
              !int8_result_valid_q && !pair_stage_valid_q &&
              !quant_stage_valid_q)
            state_q <= ST_DONE;
          else if (!error_q && pass2_write_rsp_q == output_beats_q &&
              pass2_fma_rsp_q == source_beats_q && !tag_m_valid &&
              !out_m_valid && !int8_product_valid_q &&
              !int8_result_valid_q && !pair_stage_valid_q &&
              !quant_stage_valid_q &&
              pack_pairs_q == 0) begin
            progress_q <= {51'd0, length_q};
            meta_index_q <= 3'd0;
            meta_rsp_q <= 3'd0;
            state_q <= ST_META_REQ;
          end
        end
        ST_META_REQ: begin
          logic [2:0] next_meta_issue;
          logic [2:0] next_meta_rsp;
          logic       meta_err_now;
          next_meta_issue = meta_index_q + {2'd0, l1_request_fire};
          next_meta_rsp = meta_rsp_q + {2'd0, l1_response_fire};
          meta_err_now = 1'b0;
          if (l1_request_fire)
            meta_index_q <= next_meta_issue;
          if (l1_response_fire) begin
            meta_rsp_q <= next_meta_rsp;
            if (l1_rsp_status_i != 3'd0) begin
              if (!error_q) begin
                error_q <= 1'b1;
                status_q <= memory_status_to_task(l1_rsp_status_i);
                case (meta_rsp_q)
                  3'd0: fault_addr_q <= {27'd0, state_base_q + 21'd16};
                  3'd1: fault_addr_q <= {27'd0, state_base_q + 21'd24};
                  3'd2: fault_addr_q <= {27'd0, state_base_q + 21'd32};
                  3'd3: fault_addr_q <= {27'd0, state_base_q + 21'd40};
                  3'd4: fault_addr_q <= {27'd0, state_base_q + 21'd48};
                  3'd5: fault_addr_q <= {27'd0, state_base_q + 21'd56};
                  default: fault_addr_q <= {27'd0, state_base_q + 21'd8};
                endcase
              end
              meta_err_now = 1'b1;
            end
          end
          if ((error_q || meta_err_now) &&
              next_meta_rsp == next_meta_issue)
            state_q <= ST_DONE;
          else if (!(error_q || meta_err_now) &&
                   next_meta_rsp == 3'd7)
            state_q <= ST_DONE;
        end
        ST_DONE: if (done_ready_i) state_q <= ST_IDLE;
        default: state_q <= ST_IDLE;
        endcase
      end
    end
  end

  wire unused_fma_tag_check = ^{fma0_rsp_tag_i[22:13], fma1_rsp_tag_i,
      quant0[8], quant1[8]};

endmodule
