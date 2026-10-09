/*
 * Reconfigurable IEEE-754 fused multiply-add pipeline.
 *
 * FP32 mode consumes the low binary32 word and computes one A*B+C result.
 * FP16 mode treats each 64-bit operand as four packed binary16 lanes.  Four
 * physical 12x12 multiplier tiles are either combined into a 24x24 FP32
 * product or kept independent as four 11x11 FP16 products.  ADD and MUL are
 * represented by exact FMA operands (B=1 or C=0), so users share this unit
 * instead of instantiating separate floating-point add and multiply blocks.
 *
 * Only round-to-nearest-even is exposed by the Complex ISA.  NaNs are
 * canonicalized, gradual underflow is supported, and every result is rounded
 * once after the fused operation.
 */
module npu_mixed_fma_pipeline #(
  parameter int unsigned TAG_WIDTH = 54
) (
  input  logic                 clk_i,
  input  logic                 reset_n,
  input  logic                 clear_i,
  input  logic                 s_valid_i,
  output logic                 s_ready_o,
  input  logic                 s_fp16_i,
  input  logic [63:0]          s_a_i,
  input  logic [63:0]          s_b_i,
  input  logic [63:0]          s_c_i,
  input  logic                 s_a_i32_i,
  input  logic [4:0]           s_a_fraction_bits_i,
  input  logic [TAG_WIDTH-1:0] s_tag_i,
  output logic                 m_valid_o,
  input  logic                 m_ready_i,
  output logic [63:0]          m_result_o,
  output logic [TAG_WIDTH-1:0] m_tag_o
);

  localparam int FP32_TOP = 52;
  localparam int FP16_TOP = 26;

  function automatic logic [31:0] i32_mag_to_fp32(
    input logic sign,
    input logic [31:0] magnitude,
    input logic [4:0] msb_index,
    input logic [4:0] fraction_bits
  );
    logic [31:0] remainder, halfway;
    logic [23:0] mantissa;
    logic [24:0] rounded;
    integer shift_amount, exponent;
    begin
      if (magnitude == 0)
        return 32'd0;
      exponent = 127 + integer'(msb_index) - integer'(fraction_bits);
      if (msb_index <= 23) begin
        mantissa = 24'(magnitude << (23 - integer'(msb_index)));
        return {sign, 8'(exponent), mantissa[22:0]};
      end
      shift_amount = integer'(msb_index) - 23;
      mantissa = 24'(magnitude >> shift_amount);
      remainder = magnitude & ((32'd1 << shift_amount) - 1'b1);
      halfway = 32'd1 << (shift_amount - 1);
      rounded = {1'b0, mantissa} +
          {24'd0, remainder > halfway ||
                   (remainder == halfway && mantissa[0])};
      if (rounded[24])
        return {sign, 8'(exponent + 1), rounded[23:1]};
      return {sign, 8'(exponent), rounded[22:0]};
    end
  endfunction

  function automatic logic [15:0] i16_mag_to_fp16(
    input logic sign,
    input logic [15:0] magnitude,
    input logic [3:0] msb_index,
    input logic [4:0] fraction_bits
  );
    logic [31:0] work, remainder, halfway;
    integer exponent, shift_amount;
    begin
      if (magnitude == 0)
        return 16'd0;
      exponent = integer'(msb_index) - integer'(fraction_bits);
      if (exponent > 15)
        return {sign, 5'h1f, 10'd0};
      if (exponent >= -14) begin
        shift_amount = integer'(msb_index) - 10;
        if (shift_amount <= 0)
          work = {16'd0, magnitude} << -shift_amount;
        else begin
          work = {16'd0, magnitude} >> shift_amount;
          remainder = {16'd0, magnitude} & ((32'd1 << shift_amount) - 1'b1);
          halfway = 32'd1 << (shift_amount - 1);
          work = work + 32'(remainder > halfway ||
                            (remainder == halfway && work[0]));
        end
        if (work[11]) begin
          work = work >> 1;
          exponent = exponent + 1;
        end
        if (exponent > 15)
          return {sign, 5'h1f, 10'd0};
        return {sign, 5'(exponent + 15), work[9:0]};
      end
      // A binary16 subnormal has an LSB weight of 2^-24.
      shift_amount = integer'(fraction_bits) - 24;
      if (shift_amount <= 0)
        work = {16'd0, magnitude} << -shift_amount;
      else begin
        work = {16'd0, magnitude} >> shift_amount;
        remainder = {16'd0, magnitude} & ((32'd1 << shift_amount) - 1'b1);
        halfway = 32'd1 << (shift_amount - 1);
        work = work + 32'(remainder > halfway ||
                          (remainder == halfway && work[0]));
      end
      if (work >= 1024)
        return {sign, 5'd1, 10'd0};
      return {sign, 5'd0, work[9:0]};
    end
  endfunction

  // Balanced, constant-slice encoders. Zero is handled by each caller.
  function automatic logic [4:0] leading32_tree(input logic [31:0] value);
    logic [15:0] half;
    logic [7:0] octet;
    logic [3:0] nibble;
    logic [1:0] pair;
    begin
      leading32_tree[4] = |value[31:16];
      half = leading32_tree[4] ? value[31:16] : value[15:0];
      leading32_tree[3] = |half[15:8];
      octet = leading32_tree[3] ? half[15:8] : half[7:0];
      leading32_tree[2] = |octet[7:4];
      nibble = leading32_tree[2] ? octet[7:4] : octet[3:0];
      leading32_tree[1] = |nibble[3:2];
      pair = leading32_tree[1] ? nibble[3:2] : nibble[1:0];
      leading32_tree[0] = pair[1];
    end
  endfunction

  function automatic logic [5:0] lzc24(input logic [23:0] value);
    begin
      lzc24 = value == 0 ? 6'd24 :
          6'd23 - {1'b0, leading32_tree({8'd0, value})};
    end
  endfunction

  function automatic logic [3:0] lzc11(input logic [10:0] value);
    begin
      lzc11 = value == 0 ? 4'd11 :
          4'(5'd10 - leading32_tree({21'd0, value}));
    end
  endfunction

  function automatic logic [5:0] leading54(input logic [53:0] value);
    logic upper;
    logic [31:0] half;
    begin
      upper = |value[53:32];
      half = upper ? {10'd0, value[53:32]} : value[31:0];
      leading54 = {upper, leading32_tree(half)};
    end
  endfunction

  function automatic logic [4:0] leading28(input logic [27:0] value);
    begin
      leading28 = leading32_tree({4'd0, value});
    end
  endfunction

  function automatic logic [53:0] shr_sticky54(
    input logic [53:0] value,
    input logic [5:0] amount
  );
    logic [53:0] shifted;
    logic sticky;
    begin
      shifted = value;
      sticky = 1'b0;
      if (amount[5]) begin
        sticky = |shifted[31:0];
        shifted = {32'd0, shifted[53:32]};
      end
      if (amount[4]) begin
        sticky = sticky | (|shifted[15:0]);
        shifted = {16'd0, shifted[53:16]};
      end
      if (amount[3]) begin
        sticky = sticky | (|shifted[7:0]);
        shifted = {8'd0, shifted[53:8]};
      end
      if (amount[2]) begin
        sticky = sticky | (|shifted[3:0]);
        shifted = {4'd0, shifted[53:4]};
      end
      if (amount[1]) begin
        sticky = sticky | (|shifted[1:0]);
        shifted = {2'd0, shifted[53:2]};
      end
      if (amount[0]) begin
        sticky = sticky | shifted[0];
        shifted = {1'b0, shifted[53:1]};
      end
      shifted[0] = shifted[0] | sticky;
      return shifted;
    end
  endfunction

  function automatic logic [27:0] shr_sticky28(
    input logic [27:0] value,
    input logic [4:0] amount
  );
    logic [27:0] shifted;
    logic sticky;
    begin
      shifted = value;
      sticky = 1'b0;
      if (amount[4]) begin
        sticky = |shifted[15:0];
        shifted = {16'd0, shifted[27:16]};
      end
      if (amount[3]) begin
        sticky = sticky | (|shifted[7:0]);
        shifted = {8'd0, shifted[27:8]};
      end
      if (amount[2]) begin
        sticky = sticky | (|shifted[3:0]);
        shifted = {4'd0, shifted[27:4]};
      end
      if (amount[1]) begin
        sticky = sticky | (|shifted[1:0]);
        shifted = {2'd0, shifted[27:2]};
      end
      if (amount[0]) begin
        sticky = sticky | shifted[0];
        shifted = {1'b0, shifted[27:1]};
      end
      shifted[0] = shifted[0] | sticky;
      return shifted;
    end
  endfunction

  logic v0_q, vi_q, vx_q, vc_q, v1_q, v2_q, v3_q, ve_q, v4_q, v5_q, vl_q, v6_q, vd_q, vp_q, v7_q, v8_q;

  // A single clock enable stalls the complete pipeline when its output is
  // blocked.  This retains one-result-per-cycle throughput while avoiding a
  // combinational ready chain across every arithmetic stage.
  wire advance = !v8_q || m_ready_i;
  assign s_ready_o = advance;
  assign m_valid_o = v8_q;

  logic fp16_0_q, a_i32_0_q;
  logic [4:0] a_fraction_bits_0_q;
  logic [63:0] a0_q, b0_q, c0_q;
  logic [TAG_WIDTH-1:0] tag0_q;

  logic fp16_i_q, a_i32_i_q, ai_sign_q;
  logic [4:0] ai_msb_q;
  logic [31:0] ai_mag_q;
  logic ai16_sign_q [0:3];
  logic [3:0] ai16_msb_q [0:3];
  logic [15:0] ai16_mag_q [0:3];
  logic [4:0] a_fraction_bits_i_q;
  logic [63:0] ai_raw_q, bi_q, ci_q;
  logic [TAG_WIDTH-1:0] tagi_q;

  // The fixed-to-float frontend has an explicit normalize/round boundary.
  // Keeping the barrel shift and RNE increment in separate cycles prevents
  // the optional I2F mode from becoming the FMA pipeline's critical path.
  logic fp16_x_q, a_i32_x_q, ai_sign_x_q, ai_zero_x_q;
  logic [23:0] ai_mant_x_q;
  logic [31:0] ai_remainder_x_q, ai_halfway_x_q;
  logic [7:0] ai_exponent_x_q;
  logic ai16_sign_x_q [0:3], ai16_zero_x_q [0:3];
  logic ai16_subnormal_x_q [0:3];
  logic signed [7:0] ai16_exponent_x_q [0:3];
  logic [15:0] ai16_work_x_q [0:3];
  logic [15:0] ai16_remainder_x_q [0:3], ai16_halfway_x_q [0:3];
  logic [63:0] ai_raw_x_q, bi_x_q, ci_x_q;
  logic [TAG_WIDTH-1:0] tagx_q;

  // INT32 conversion is isolated from unpack/normalization so the conversion,
  // LZC and multiplier input mux are never placed in one timing stage.
  logic fp16_c_q;
  logic [63:0] ac_q, bc_q, cc_q;
  logic [TAG_WIDTH-1:0] tagc_q;

  logic fp16_1_q;
  logic [11:0] tile_a1_q [0:3], tile_b1_q [0:3];
  logic signed [9:0] ae32_1_q, be32_1_q, ce32_1_q;
  logic [23:0] cm32_1_q;
  logic as32_1_q, bs32_1_q, cs32_1_q;
  logic special32_1_q;
  logic [31:0] special_result32_1_q;
  logic signed [7:0] ae16_1_q [0:3], be16_1_q [0:3], ce16_1_q [0:3];
  logic [10:0] cm16_1_q [0:3];
  logic as16_1_q [0:3], bs16_1_q [0:3], cs16_1_q [0:3];
  logic special16_1_q [0:3];
  logic [15:0] special_result16_1_q [0:3];
  logic [TAG_WIDTH-1:0] tag1_q;

  logic fp16_2_q;
  // Preserve the four registered tile outputs as the sole multiplier results.
  // Without this boundary Vivado may duplicate a cross term into a fifth DSP
  // while absorbing the FP32 reconstruction adder.
  logic [23:0] tile_product2_q [0:3];
  logic signed [9:0] ae32_2_q, be32_2_q, ce32_2_q;
  logic [23:0] cm32_2_q;
  logic as32_2_q, bs32_2_q, cs32_2_q;
  logic special32_2_q;
  logic [31:0] special_result32_2_q;
  logic signed [7:0] ae16_2_q [0:3], be16_2_q [0:3], ce16_2_q [0:3];
  logic [10:0] cm16_2_q [0:3];
  logic as16_2_q [0:3], bs16_2_q [0:3], cs16_2_q [0:3];
  logic special16_2_q [0:3];
  logic [15:0] special_result16_2_q [0:3];
  logic [TAG_WIDTH-1:0] tag2_q;

  logic fp16_3_q;
  // Keep product reconstruction in the carry fabric.  The four DSP-capable
  // multiplications above are the physical multiplier tiles; allowing Vivado
  // to absorb this adder into a fifth DSP would no longer match that topology.
  logic [53:0] pmag32_3_q;
  logic [53:0] cmag32_3_q;
  logic signed [9:0] pe32_3_q, ce32_3_q;
  logic ps32_3_q, cs32_3_q, special32_3_q;
  logic [31:0] special_result32_3_q;
  logic [27:0] pmag16_3_q [0:3], cmag16_3_q [0:3];
  logic signed [7:0] pe16_3_q [0:3], ce16_3_q [0:3];
  logic ps16_3_q [0:3], cs16_3_q [0:3], special16_3_q [0:3];
  logic [15:0] special_result16_3_q [0:3];
  logic [TAG_WIDTH-1:0] tag3_q;

  logic fp16_e_q;
  // Alignment keeps the operand with the larger exponent unchanged and sends
  // only the smaller operand through the shared sticky right shifter.  The
  // pmag/ps fields below hold the larger operand after this selection; the
  // cmag/cs fields hold the operand that may need shifting.
  logic [53:0] pmag32_e_q, cmag32_e_q;
  logic [5:0] pshift32_e_q;
  logic signed [9:0] common_exp32_e_q;
  logic ps32_e_q, cs32_e_q, special32_e_q;
  logic [31:0] special_result32_e_q;
  logic [27:0] pmag16_e_q [0:3], cmag16_e_q [0:3];
  logic [4:0] pshift16_e_q [0:3];
  logic signed [7:0] common_exp16_e_q [0:3];
  logic ps16_e_q [0:3], cs16_e_q [0:3], special16_e_q [0:3];
  logic [15:0] special_result16_e_q [0:3];
  logic [TAG_WIDTH-1:0] tage_q;

  logic fp16_4_q;
  logic [53:0] palign32_4_q, calign32_4_q;
  logic signed [9:0] common_exp32_4_q;
  logic ps32_4_q, cs32_4_q, special32_4_q;
  logic [31:0] special_result32_4_q;
  logic [27:0] palign16_4_q [0:3], calign16_4_q [0:3];
  logic signed [7:0] common_exp16_4_q [0:3];
  logic ps16_4_q [0:3], cs16_4_q [0:3], special16_4_q [0:3];
  logic [15:0] special_result16_4_q [0:3];
  logic [TAG_WIDTH-1:0] tag4_q;

  logic fp16_5_q;
  logic [53:0] sum32_5_q;
  logic signed [9:0] exp32_5_q;
  logic sign32_5_q, special32_5_q;
  logic [31:0] special_result32_5_q;
  logic [27:0] sum16_5_q [0:3];
  logic signed [7:0] exp16_5_q [0:3];
  logic sign16_5_q [0:3], special16_5_q [0:3];
  logic [15:0] special_result16_5_q [0:3];
  logic [TAG_WIDTH-1:0] tag5_q;

  logic fp16_l_q;
  logic [53:0] sum32_l_q;
  logic [5:0] lead32_l_q;
  logic signed [9:0] exp32_l_q;
  logic sign32_l_q, special32_l_q;
  logic [31:0] special_result32_l_q;
  logic [27:0] sum16_l_q [0:3];
  logic [4:0] lead16_l_q [0:3];
  logic signed [7:0] exp16_l_q [0:3];
  logic sign16_l_q [0:3], special16_l_q [0:3];
  logic [15:0] special_result16_l_q [0:3];
  logic [TAG_WIDTH-1:0] tagl_q;

  logic fp16_6_q;
  logic [53:0] norm32_6_q;
  logic shift_left32_6_q;
  logic [5:0] final_shift32_6_q;
  logic signed [9:0] exp32_6_q;
  logic sign32_6_q, sub32_6_q, zero32_6_q, special32_6_q;
  logic [31:0] special_result32_6_q;
  logic [27:0] norm16_6_q [0:3];
  logic shift_left16_6_q [0:3];
  logic [4:0] final_shift16_6_q [0:3];
  logic signed [7:0] exp16_6_q [0:3];
  logic sign16_6_q [0:3], sub16_6_q [0:3];
  logic zero16_6_q [0:3], special16_6_q [0:3];
  logic [15:0] special_result16_6_q [0:3];
  logic [TAG_WIDTH-1:0] tag6_q;

  logic fp16_d_q;
  logic [53:0] norm32_d_q;
  logic signed [9:0] exp32_d_q;
  logic sign32_d_q, sub32_d_q, zero32_d_q, special32_d_q;
  logic [31:0] special_result32_d_q;
  logic [27:0] norm16_d_q [0:3];
  logic signed [7:0] exp16_d_q [0:3];
  logic sign16_d_q [0:3], sub16_d_q [0:3], zero16_d_q [0:3];
  logic special16_d_q [0:3];
  logic [15:0] special_result16_d_q [0:3];
  logic [TAG_WIDTH-1:0] tagd_q;

  logic fp16_p_q;
  logic [53:0] work32_p_q;
  logic signed [9:0] exp32_p_q;
  logic sign32_p_q, sub32_p_q, zero32_p_q, special32_p_q;
  logic [31:0] special_result32_p_q;
  logic [27:0] work16_p_q [0:3];
  logic signed [7:0] exp16_p_q [0:3];
  logic sign16_p_q [0:3], sub16_p_q [0:3], zero16_p_q [0:3];
  logic special16_p_q [0:3];
  logic [15:0] special_result16_p_q [0:3];
  logic [TAG_WIDTH-1:0] tagp_q;

  logic fp16_7_q;
  logic [63:0] result7_q;
  logic [TAG_WIDTH-1:0] tag7_q;
  logic [63:0] result8_q;
  logic [TAG_WIDTH-1:0] tag8_q;
  assign m_result_o = result8_q;
  assign m_tag_o = tag8_q;

  /*
   * FP32 and FP16 execution are mutually exclusive.  Reuse the wider sticky
   * shifter for FP16 lane zero rather than building a fifth shifter in each
   * of the two variable-shift stages.  Zero extension preserves lane-zero
   * sticky behavior because every discarded bit remains in the low 28 bits.
   */
  wire [53:0] align_shift_input = fp16_e_q
      ? {26'd0, cmag16_e_q[0]} : cmag32_e_q;
  wire [5:0] align_shift_amount = fp16_e_q
      ? {1'b0, pshift16_e_q[0]} : pshift32_e_q;
  wire [53:0] align_shift_shared =
      shr_sticky54(align_shift_input, align_shift_amount);

  wire [53:0] normalize_shift_input = fp16_6_q
      ? {26'd0, norm16_6_q[0]} : norm32_6_q;
  wire [5:0] normalize_shift_amount = fp16_6_q
      ? {1'b0, final_shift16_6_q[0]} : final_shift32_6_q;
  wire normalize_shift_left = fp16_6_q
      ? shift_left16_6_q[0] : shift_left32_6_q;
  wire [53:0] normalize_shift_shared = normalize_shift_left
      ? normalize_shift_input << normalize_shift_amount
      : shr_sticky54(normalize_shift_input, normalize_shift_amount);

  wire subtract32 = ps32_4_q != cs32_4_q;
  wire swap32 = palign32_4_q < calign32_4_q;
  wire [53:0] add_left32 = swap32 ? calign32_4_q : palign32_4_q;
  wire [53:0] add_right32 = swap32 ? palign32_4_q : calign32_4_q;
  wire result_sign32 = subtract32 && swap32 ? cs32_4_q : ps32_4_q;
  wire [3:0] subtract16, swap16, result_sign16;
  wire [27:0] add_left16 [0:3], add_right16 [0:3], add_result16 [0:3];
  for (genvar l = 0; l < 4; l++) begin : g_magnitude_add
    assign subtract16[l] = ps16_4_q[l] != cs16_4_q[l];
    assign swap16[l] = palign16_4_q[l] < calign16_4_q[l];
    assign add_left16[l] = swap16[l] ? calign16_4_q[l] : palign16_4_q[l];
    assign add_right16[l] = swap16[l] ? palign16_4_q[l] : calign16_4_q[l];
    assign result_sign16[l] = subtract16[l] && swap16[l] ? cs16_4_q[l] : ps16_4_q[l];
    if (l != 0) begin : g_independent
      assign add_result16[l] = add_left16[l] +
        (add_right16[l] ^ {28{subtract16[l]}}) + {{27{1'b0}}, subtract16[l]};
    end
  end
  wire shared_subtract = fp16_4_q ? subtract16[0] : subtract32;
  wire [53:0] shared_left = fp16_4_q ? {26'd0,add_left16[0]} : add_left32;
  wire [53:0] shared_right = fp16_4_q ? {26'd0,add_right16[0]} : add_right32;
  wire [53:0] add_result32 = shared_left +
    (shared_right ^ {54{shared_subtract}}) + {{53{1'b0}},shared_subtract};
  assign add_result16[0] = add_result32[27:0];

  always_ff @(posedge clk_i) begin : pipeline_regs
    integer lane;
    if (!reset_n) begin
      v0_q <= 1'b0; vi_q <= 1'b0; vx_q <= 1'b0; vc_q <= 1'b0;
      v1_q <= 1'b0; v2_q <= 1'b0;
      v3_q <= 1'b0; ve_q <= 1'b0; v4_q <= 1'b0; v5_q <= 1'b0;
      vl_q <= 1'b0; v6_q <= 1'b0; vd_q <= 1'b0; vp_q <= 1'b0;
      v7_q <= 1'b0; v8_q <= 1'b0;
    end else if (clear_i) begin
      v0_q <= 1'b0; vi_q <= 1'b0; vx_q <= 1'b0; vc_q <= 1'b0;
      v1_q <= 1'b0; v2_q <= 1'b0;
      v3_q <= 1'b0; ve_q <= 1'b0; v4_q <= 1'b0; v5_q <= 1'b0;
      vl_q <= 1'b0; v6_q <= 1'b0; vd_q <= 1'b0; vp_q <= 1'b0;
      v7_q <= 1'b0; v8_q <= 1'b0;
    end else begin
      if (advance) begin
        v8_q <= v7_q;
        v7_q <= vp_q;
        vp_q <= vd_q;
        vd_q <= v6_q;
        v6_q <= vl_q;
        vl_q <= v5_q;
        v5_q <= v4_q;
        v4_q <= ve_q;
        ve_q <= v3_q;
        v3_q <= v2_q;
        v2_q <= v1_q;
        v1_q <= vc_q;
        vc_q <= vx_q;
        vx_q <= vi_q;
        vi_q <= v0_q;
        v0_q <= s_valid_i;
      end
    end

    if (advance && s_valid_i) begin
      fp16_0_q <= s_fp16_i;
      a_i32_0_q <= s_a_i32_i;
      a_fraction_bits_0_q <= s_a_fraction_bits_i;
      a0_q <= s_a_i;
      b0_q <= s_b_i;
      c0_q <= s_c_i;
      tag0_q <= s_tag_i;
    end

    if (advance && v0_q) begin : integer_analyze_stage
      logic [31:0] magnitude;
      logic [4:0] msb_index;
      magnitude = a0_q[31] ? (~a0_q[31:0] + 1'b1) : a0_q[31:0];
      msb_index = 5'd0;
      for (integer bit_index = 0; bit_index < 32; bit_index++)
        if (magnitude[bit_index]) msb_index = 5'(bit_index);
      fp16_i_q <= fp16_0_q;
      a_i32_i_q <= a_i32_0_q;
      ai_sign_q <= a0_q[31];
      ai_msb_q <= msb_index;
      ai_mag_q <= magnitude;
      for (lane = 0; lane < 4; lane++) begin
        logic [15:0] lane_value, lane_magnitude;
        logic [3:0] lane_msb;
        lane_value = a0_q[lane*16 +: 16];
        lane_magnitude = lane_value[15] ? (~lane_value + 1'b1) : lane_value;
        lane_msb = 4'd0;
        for (integer bit_index = 0; bit_index < 16; bit_index++)
          if (lane_magnitude[bit_index]) lane_msb = 4'(bit_index);
        ai16_sign_q[lane] <= lane_value[15];
        ai16_msb_q[lane] <= lane_msb;
        ai16_mag_q[lane] <= lane_magnitude;
      end
      a_fraction_bits_i_q <= a_fraction_bits_0_q;
      ai_raw_q <= a0_q;
      bi_q <= b0_q;
      ci_q <= c0_q;
      tagi_q <= tag0_q;
    end

    if (advance && vi_q) begin : integer_normalize_stage
      logic [3:0] shift_amount;
      logic [31:0] mask;
      fp16_x_q <= fp16_i_q;
      a_i32_x_q <= a_i32_i_q;
      ai_sign_x_q <= ai_sign_q;
      ai_zero_x_q <= ai_mag_q == 0;
      ai_exponent_x_q <= 8'd127 + {3'd0, ai_msb_q} - {3'd0, a_fraction_bits_i_q};
      ai_mant_x_q <= 24'd0;
      ai_remainder_x_q <= 32'd0;
      ai_halfway_x_q <= 32'd0;
      if (ai_mag_q != 0) begin
        if (ai_msb_q <= 23) begin
          ai_mant_x_q <= 24'(ai_mag_q << (5'd23 - ai_msb_q));
        end else begin
          shift_amount = ai_msb_q[3:0] - 4'd7;
          mask = ~(32'hffff_ffff << shift_amount);
          ai_mant_x_q <= 24'(ai_mag_q >> shift_amount);
          ai_remainder_x_q <= ai_mag_q & mask;
          ai_halfway_x_q <= 32'd1 << (shift_amount - 1);
        end
      end
      for (lane = 0; lane < 4; lane++) begin
        logic signed [5:0] exponent, lane_shift;
        logic [3:0] left_shift;
        logic [15:0] lane_mask;
        // Exact ranges: exponent -31..15, lane_shift -24..7.
        exponent = $signed({2'd0, ai16_msb_q[lane]}) -
                   $signed({1'b0, a_fraction_bits_i_q});
        ai16_sign_x_q[lane] <= ai16_sign_q[lane];
        ai16_zero_x_q[lane] <= ai16_mag_q[lane] == 0;
        ai16_subnormal_x_q[lane] <= exponent < -14;
        ai16_exponent_x_q[lane] <= 8'(exponent);
        ai16_work_x_q[lane] <= 16'd0;
        ai16_remainder_x_q[lane] <= 16'd0;
        ai16_halfway_x_q[lane] <= 16'd0;
        if (ai16_mag_q[lane] != 0) begin
          lane_shift = exponent >= -14
              ? $signed({2'd0, ai16_msb_q[lane]}) - 6'sd10
              : $signed({1'b0, a_fraction_bits_i_q}) - 6'sd24;
          if (lane_shift <= 0) begin
            // Normal left shifts are at most ten bits; the subnormal
            // branch implies fraction_bits > msb+14, so at most nine.
            left_shift = 4'(-lane_shift);
            ai16_work_x_q[lane] <=
                ai16_mag_q[lane] << left_shift;
          end else if (lane_shift <= 15) begin
            lane_mask = ~(16'hffff << lane_shift[3:0]);
            ai16_work_x_q[lane] <= ai16_mag_q[lane] >> lane_shift[3:0];
            ai16_remainder_x_q[lane] <= ai16_mag_q[lane] & lane_mask;
            ai16_halfway_x_q[lane] <= 16'd1 << (lane_shift[3:0] - 4'd1);
          end
        end
      end
      ai_raw_x_q <= ai_raw_q;
      bi_x_q <= bi_q;
      ci_x_q <= ci_q;
      tagx_q <= tagi_q;
    end

    if (advance && vx_q) begin : integer_round_stage
      logic [24:0] rounded32;
      logic [31:0] converted32;
      rounded32 = {1'b0, ai_mant_x_q} +
          {24'd0, ai_remainder_x_q > ai_halfway_x_q ||
                   (ai_remainder_x_q == ai_halfway_x_q &&
                    ai_remainder_x_q != 0 && ai_mant_x_q[0])};
      if (ai_zero_x_q)
        converted32 = 32'd0;
      else if (rounded32[24])
        converted32 = {ai_sign_x_q, ai_exponent_x_q + 1'b1,
                       rounded32[23:1]};
      else
        converted32 = {ai_sign_x_q, ai_exponent_x_q, rounded32[22:0]};
      fp16_c_q <= fp16_x_q;
      ac_q <= {ai_raw_x_q[63:32], a_i32_x_q
          ? converted32 : ai_raw_x_q[31:0]};
      if (fp16_x_q && a_i32_x_q)
        for (lane = 0; lane < 4; lane++) begin
          logic [16:0] rounded16;
          logic signed [8:0] rounded_exponent;
          rounded16 = {1'b0, ai16_work_x_q[lane]} +
              {16'd0, ai16_remainder_x_q[lane] > ai16_halfway_x_q[lane] ||
                       (ai16_remainder_x_q[lane] == ai16_halfway_x_q[lane] &&
                        ai16_remainder_x_q[lane] != 0 &&
                        ai16_work_x_q[lane][0])};
          rounded_exponent = {{1{ai16_exponent_x_q[lane][7]}},
                              ai16_exponent_x_q[lane]};
          if (ai16_zero_x_q[lane]) begin
            ac_q[lane*16 +: 16] <= 16'd0;
          end else if (ai16_subnormal_x_q[lane]) begin
            ac_q[lane*16 +: 16] <= rounded16 >= 1024
                ? {ai16_sign_x_q[lane], 5'd1, 10'd0}
                : {ai16_sign_x_q[lane], 5'd0, rounded16[9:0]};
          end else begin
            if (rounded16[11]) begin
              rounded16 = rounded16 >> 1;
              rounded_exponent = rounded_exponent + 1'b1;
            end
            ac_q[lane*16 +: 16] <= rounded_exponent > 15
                ? {ai16_sign_x_q[lane], 5'h1f, 10'd0}
                : {ai16_sign_x_q[lane],
                   5'(rounded_exponent + 9'sd15), rounded16[9:0]};
          end
        end
      bc_q <= bi_x_q;
      cc_q <= ci_x_q;
      tagc_q <= tagx_q;
    end

    if (advance && vc_q) begin : unpack_stage
      logic [31:0] av32, bv32, cv32;
      logic [23:0] am32, bm32, cm32;
      logic [5:0] az32, bz32, cz32;
      logic a_nan, b_nan, c_nan, a_inf, b_inf, c_inf;
      logic a_zero, b_zero, product_sign;
      fp16_1_q <= fp16_c_q;
      tag1_q <= tagc_q;
      av32 = ac_q[31:0];
      bv32 = bc_q[31:0];
      cv32 = cc_q[31:0];
      am32 = av32[30:23] == 0 ? {1'b0, av32[22:0]} :
                                        {1'b1, av32[22:0]};
      bm32 = bv32[30:23] == 0 ? {1'b0, bv32[22:0]} :
                                        {1'b1, bv32[22:0]};
      cm32 = cv32[30:23] == 0 ? {1'b0, cv32[22:0]} :
                                        {1'b1, cv32[22:0]};
      az32 = lzc24(am32); bz32 = lzc24(bm32); cz32 = lzc24(cm32);
      ae32_1_q <= av32[30:23] == 0 ? -10'sd126 - 10'(az32) :
                    $signed({2'd0, av32[30:23]}) - 10'sd127;
      be32_1_q <= bv32[30:23] == 0 ? -10'sd126 - 10'(bz32) :
                    $signed({2'd0, bv32[30:23]}) - 10'sd127;
      ce32_1_q <= cv32[30:23] == 0 ? -10'sd126 - 10'(cz32) :
                    $signed({2'd0, cv32[30:23]}) - 10'sd127;
      am32 = am32 << az32;
      bm32 = bm32 << bz32;
      cm32 = cm32 << cz32;
      cm32_1_q <= cm32;
      as32_1_q <= av32[31]; bs32_1_q <= bv32[31]; cs32_1_q <= cv32[31];
      if (!fp16_c_q) begin
        tile_a1_q[0] <= am32[11:0]; tile_b1_q[0] <= bm32[11:0];
        tile_a1_q[1] <= am32[11:0]; tile_b1_q[1] <= bm32[23:12];
        tile_a1_q[2] <= am32[23:12]; tile_b1_q[2] <= bm32[11:0];
        tile_a1_q[3] <= am32[23:12]; tile_b1_q[3] <= bm32[23:12];
      end
      a_nan = av32[30:23] == 8'hff && av32[22:0] != 0;
      b_nan = bv32[30:23] == 8'hff && bv32[22:0] != 0;
      c_nan = cv32[30:23] == 8'hff && cv32[22:0] != 0;
      a_inf = av32[30:23] == 8'hff && av32[22:0] == 0;
      b_inf = bv32[30:23] == 8'hff && bv32[22:0] == 0;
      c_inf = cv32[30:23] == 8'hff && cv32[22:0] == 0;
      a_zero = av32[30:0] == 0; b_zero = bv32[30:0] == 0;
      product_sign = av32[31] ^ bv32[31];
      special32_1_q <= 1'b1;
      if (a_nan || b_nan || c_nan ||
          ((a_inf && b_zero) || (b_inf && a_zero)) ||
          ((a_inf || b_inf) && c_inf && product_sign != cv32[31]))
        special_result32_1_q <= 32'h7fc0_0000;
      else if (a_inf || b_inf)
        special_result32_1_q <= {product_sign, 8'hff, 23'd0};
      else if (c_inf)
        special_result32_1_q <= cv32;
      else begin
        special32_1_q <= 1'b0;
        special_result32_1_q <= 32'd0;
      end

      for (lane = 0; lane < 4; lane++) begin : unpack_fp16
        logic [15:0] av, bv, cv;
        logic [10:0] am, bm, cm;
        logic [3:0] az, bz, cz;
        logic an, bn, cn, ai, bi, ci, azero, bzero, psign;
        av = ac_q[lane*16 +: 16];
        bv = bc_q[lane*16 +: 16];
        cv = cc_q[lane*16 +: 16];
        am = av[14:10] == 0 ? {1'b0, av[9:0]} : {1'b1, av[9:0]};
        bm = bv[14:10] == 0 ? {1'b0, bv[9:0]} : {1'b1, bv[9:0]};
        cm = cv[14:10] == 0 ? {1'b0, cv[9:0]} : {1'b1, cv[9:0]};
        az = lzc11(am); bz = lzc11(bm); cz = lzc11(cm);
        ae16_1_q[lane] <= av[14:10] == 0 ? -8'sd14 - 8'(az) :
            $signed({3'd0, av[14:10]}) - 8'sd15;
        be16_1_q[lane] <= bv[14:10] == 0 ? -8'sd14 - 8'(bz) :
            $signed({3'd0, bv[14:10]}) - 8'sd15;
        ce16_1_q[lane] <= cv[14:10] == 0 ? -8'sd14 - 8'(cz) :
            $signed({3'd0, cv[14:10]}) - 8'sd15;
        am = am << az; bm = bm << bz; cm = cm << cz;
        if (fp16_c_q) begin
          tile_a1_q[lane] <= {1'b0, am};
          tile_b1_q[lane] <= {1'b0, bm};
        end
        cm16_1_q[lane] <= cm;
        as16_1_q[lane] <= av[15]; bs16_1_q[lane] <= bv[15];
        cs16_1_q[lane] <= cv[15];
        an = av[14:10] == 5'h1f && av[9:0] != 0;
        bn = bv[14:10] == 5'h1f && bv[9:0] != 0;
        cn = cv[14:10] == 5'h1f && cv[9:0] != 0;
        ai = av[14:10] == 5'h1f && av[9:0] == 0;
        bi = bv[14:10] == 5'h1f && bv[9:0] == 0;
        ci = cv[14:10] == 5'h1f && cv[9:0] == 0;
        azero = av[14:0] == 0; bzero = bv[14:0] == 0;
        psign = av[15] ^ bv[15];
        special16_1_q[lane] <= 1'b1;
        if (an || bn || cn || ((ai && bzero) || (bi && azero)) ||
            ((ai || bi) && ci && psign != cv[15]))
          special_result16_1_q[lane] <= 16'h7e00;
        else if (ai || bi)
          special_result16_1_q[lane] <= {psign, 5'h1f, 10'd0};
        else if (ci)
          special_result16_1_q[lane] <= cv;
        else begin
          special16_1_q[lane] <= 1'b0;
          special_result16_1_q[lane] <= 16'd0;
        end
      end
    end

    if (advance && v1_q) begin
      fp16_2_q <= fp16_1_q; tag2_q <= tag1_q;
      for (lane = 0; lane < 4; lane++) begin
        tile_product2_q[lane] <= tile_a1_q[lane] * tile_b1_q[lane];
        ae16_2_q[lane] <= ae16_1_q[lane]; be16_2_q[lane] <= be16_1_q[lane];
        ce16_2_q[lane] <= ce16_1_q[lane]; cm16_2_q[lane] <= cm16_1_q[lane];
        as16_2_q[lane] <= as16_1_q[lane]; bs16_2_q[lane] <= bs16_1_q[lane];
        cs16_2_q[lane] <= cs16_1_q[lane]; special16_2_q[lane] <= special16_1_q[lane];
        special_result16_2_q[lane] <= special_result16_1_q[lane];
      end
      ae32_2_q <= ae32_1_q; be32_2_q <= be32_1_q; ce32_2_q <= ce32_1_q;
      cm32_2_q <= cm32_1_q; as32_2_q <= as32_1_q; bs32_2_q <= bs32_1_q;
      cs32_2_q <= cs32_1_q; special32_2_q <= special32_1_q;
      special_result32_2_q <= special_result32_1_q;
    end

    if (advance && v2_q) begin : route_stage
      logic [47:0] product32;
      logic [24:0] cross32;
      fp16_3_q <= fp16_2_q; tag3_q <= tag2_q;
      cross32 = {1'b0, tile_product2_q[1]} + {1'b0, tile_product2_q[2]};
      product32 = {24'd0, tile_product2_q[0]} +
                  ({23'd0, cross32} << 12) +
                  ({24'd0, tile_product2_q[3]} << 24);
      ps32_3_q <= as32_2_q ^ bs32_2_q; cs32_3_q <= cs32_2_q;
      if (product32 == 0) begin
        pmag32_3_q <= 54'd0; pe32_3_q <= ce32_2_q;
      end else if (product32[47]) begin
        pmag32_3_q <= {1'b0, product32, 5'd0};
        pe32_3_q <= ae32_2_q + be32_2_q + 1'b1;
      end else begin
        pmag32_3_q <= {product32, 6'd0};
        pe32_3_q <= ae32_2_q + be32_2_q;
      end
      cmag32_3_q <= cm32_2_q == 0 ? 54'd0 : {1'b0, cm32_2_q, 29'd0};
      ce32_3_q <= ce32_2_q; special32_3_q <= special32_2_q;
      special_result32_3_q <= special_result32_2_q;
      for (lane = 0; lane < 4; lane++) begin
        ps16_3_q[lane] <= as16_2_q[lane] ^ bs16_2_q[lane];
        cs16_3_q[lane] <= cs16_2_q[lane]; ce16_3_q[lane] <= ce16_2_q[lane];
        if (tile_product2_q[lane][21:0] == 0) begin
          pmag16_3_q[lane] <= 28'd0; pe16_3_q[lane] <= ce16_2_q[lane];
        end else if (tile_product2_q[lane][21]) begin
          pmag16_3_q[lane] <= {1'b0, tile_product2_q[lane][21:0], 5'd0};
          pe16_3_q[lane] <= ae16_2_q[lane] + be16_2_q[lane] + 1'b1;
        end else begin
          pmag16_3_q[lane] <= {tile_product2_q[lane][21:0], 6'd0};
          pe16_3_q[lane] <= ae16_2_q[lane] + be16_2_q[lane];
        end
        cmag16_3_q[lane] <= cm16_2_q[lane] == 0 ? 28'd0 :
                            {1'b0, cm16_2_q[lane], 16'd0};
        special16_3_q[lane] <= special16_2_q[lane];
        special_result16_3_q[lane] <= special_result16_2_q[lane];
      end
    end

    if (advance && v3_q) begin : align_distance_stage
      logic signed [9:0] delta32;
      fp16_e_q <= fp16_3_q; tage_q <= tag3_q;
      special32_e_q <= special32_3_q;
      special_result32_e_q <= special_result32_3_q;
      if (pmag32_3_q == 0) begin
        pmag32_e_q <= cmag32_3_q;
        cmag32_e_q <= 54'd0;
        ps32_e_q <= cs32_3_q;
        cs32_e_q <= ps32_3_q;
        pshift32_e_q <= 6'd0;
        common_exp32_e_q <= ce32_3_q;
      end else if (cmag32_3_q == 0) begin
        pmag32_e_q <= pmag32_3_q;
        cmag32_e_q <= 54'd0;
        ps32_e_q <= ps32_3_q;
        cs32_e_q <= cs32_3_q;
        pshift32_e_q <= 6'd0;
        common_exp32_e_q <= pe32_3_q;
      end else if (pe32_3_q >= ce32_3_q) begin
        delta32 = pe32_3_q - ce32_3_q;
        pmag32_e_q <= pmag32_3_q;
        cmag32_e_q <= cmag32_3_q;
        ps32_e_q <= ps32_3_q;
        cs32_e_q <= cs32_3_q;
        pshift32_e_q <= delta32 >= 10'sd54 ? 6'd54 : 6'(delta32);
        common_exp32_e_q <= pe32_3_q;
      end else begin
        delta32 = ce32_3_q - pe32_3_q;
        pmag32_e_q <= cmag32_3_q;
        cmag32_e_q <= pmag32_3_q;
        ps32_e_q <= cs32_3_q;
        cs32_e_q <= ps32_3_q;
        pshift32_e_q <= delta32 >= 10'sd54 ? 6'd54 : 6'(delta32);
        common_exp32_e_q <= ce32_3_q;
      end
      for (lane = 0; lane < 4; lane++) begin : align_fp16
        logic signed [8:0] delta16;
        special16_e_q[lane] <= special16_3_q[lane];
        special_result16_e_q[lane] <= special_result16_3_q[lane];
        if (pmag16_3_q[lane] == 0) begin
          pmag16_e_q[lane] <= cmag16_3_q[lane];
          cmag16_e_q[lane] <= 28'd0;
          ps16_e_q[lane] <= cs16_3_q[lane];
          cs16_e_q[lane] <= ps16_3_q[lane];
          pshift16_e_q[lane] <= 5'd0;
          common_exp16_e_q[lane] <= ce16_3_q[lane];
        end else if (cmag16_3_q[lane] == 0) begin
          pmag16_e_q[lane] <= pmag16_3_q[lane];
          cmag16_e_q[lane] <= 28'd0;
          ps16_e_q[lane] <= ps16_3_q[lane];
          cs16_e_q[lane] <= cs16_3_q[lane];
          pshift16_e_q[lane] <= 5'd0;
          common_exp16_e_q[lane] <= pe16_3_q[lane];
        end else if (pe16_3_q[lane] >= ce16_3_q[lane]) begin
          delta16 = 9'(pe16_3_q[lane]) - 9'(ce16_3_q[lane]);
          pmag16_e_q[lane] <= pmag16_3_q[lane];
          cmag16_e_q[lane] <= cmag16_3_q[lane];
          ps16_e_q[lane] <= ps16_3_q[lane];
          cs16_e_q[lane] <= cs16_3_q[lane];
          pshift16_e_q[lane] <= delta16 >= 9'sd28 ? 5'd28 : 5'(delta16);
          common_exp16_e_q[lane] <= pe16_3_q[lane];
        end else begin
          delta16 = 9'(ce16_3_q[lane]) - 9'(pe16_3_q[lane]);
          pmag16_e_q[lane] <= cmag16_3_q[lane];
          cmag16_e_q[lane] <= pmag16_3_q[lane];
          ps16_e_q[lane] <= cs16_3_q[lane];
          cs16_e_q[lane] <= ps16_3_q[lane];
          pshift16_e_q[lane] <= delta16 >= 9'sd28 ? 5'd28 : 5'(delta16);
          common_exp16_e_q[lane] <= ce16_3_q[lane];
        end
      end
    end

    if (advance && ve_q) begin : align_shift_stage
      fp16_4_q <= fp16_e_q; tag4_q <= tage_q;
      ps32_4_q <= ps32_e_q; cs32_4_q <= cs32_e_q;
      special32_4_q <= special32_e_q;
      special_result32_4_q <= special_result32_e_q;
      palign32_4_q <= pmag32_e_q;
      calign32_4_q <= align_shift_shared;
      common_exp32_4_q <= common_exp32_e_q;
      calign16_4_q[0] <= align_shift_shared[27:0];
      for (lane = 0; lane < 4; lane++) begin
        ps16_4_q[lane] <= ps16_e_q[lane]; cs16_4_q[lane] <= cs16_e_q[lane];
        special16_4_q[lane] <= special16_e_q[lane];
        special_result16_4_q[lane] <= special_result16_e_q[lane];
        palign16_4_q[lane] <= pmag16_e_q[lane];
        if (lane != 0)
          calign16_4_q[lane] <= shr_sticky28(
              cmag16_e_q[lane], pshift16_e_q[lane]);
        common_exp16_4_q[lane] <= common_exp16_e_q[lane];
      end
    end

    if (advance && v4_q) begin : add_stage
      fp16_5_q <= fp16_4_q; tag5_q <= tag4_q;
      exp32_5_q <= common_exp32_4_q; special32_5_q <= special32_4_q;
      special_result32_5_q <= special_result32_4_q;
      sum32_5_q <= add_result32;
      sign32_5_q <= result_sign32;
      for (lane = 0; lane < 4; lane++) begin
        exp16_5_q[lane] <= common_exp16_4_q[lane];
        special16_5_q[lane] <= special16_4_q[lane];
        special_result16_5_q[lane] <= special_result16_4_q[lane];
        sum16_5_q[lane] <= add_result16[lane];
        sign16_5_q[lane] <= result_sign16[lane];
      end
    end

    if (advance && v5_q) begin : normalize_lzc_stage
      fp16_l_q <= fp16_5_q;
      tagl_q <= tag5_q;
      sum32_l_q <= sum32_5_q;
      lead32_l_q <= leading54(sum32_5_q);
      exp32_l_q <= exp32_5_q;
      sign32_l_q <= sign32_5_q;
      special32_l_q <= special32_5_q;
      special_result32_l_q <= special_result32_5_q;
      for (lane = 0; lane < 4; lane++) begin
        sum16_l_q[lane] <= sum16_5_q[lane];
        lead16_l_q[lane] <= leading28(sum16_5_q[lane]);
        exp16_l_q[lane] <= exp16_5_q[lane];
        sign16_l_q[lane] <= sign16_5_q[lane];
        special16_l_q[lane] <= special16_5_q[lane];
        special_result16_l_q[lane] <= special_result16_5_q[lane];
      end
    end

    if (advance && vl_q) begin : normalize_shift_stage
      logic signed [6:0] normalize_left32;
      logic signed [9:0] normalized_exp32, final_shift32;
      fp16_6_q <= fp16_l_q; tag6_q <= tagl_q;
      sign32_6_q <= sign32_l_q; special32_6_q <= special32_l_q;
      special_result32_6_q <= special_result32_l_q;
      zero32_6_q <= sum32_l_q == 0;
      if (sum32_l_q == 0) begin
        norm32_6_q <= 0;
        exp32_6_q <= -10'sd126;
        sub32_6_q <= 1'b0;
      end else begin
        normalize_left32 = 7'sd52 - $signed({1'b0, lead32_l_q});
        normalized_exp32 = exp32_l_q -
            {{3{normalize_left32[6]}}, normalize_left32};
        final_shift32 = normalized_exp32 < -10'sd126
            ? exp32_l_q + 10'sd126
            : {{3{normalize_left32[6]}}, normalize_left32};
        norm32_6_q <= sum32_l_q;
        if (final_shift32 >= 0) begin
          shift_left32_6_q <= 1'b1;
          final_shift32_6_q <= final_shift32 > 10'sd53
              ? 6'd54 : 6'(final_shift32);
        end else begin
          shift_left32_6_q <= 1'b0;
          final_shift32_6_q <= -final_shift32 >= 10'sd54
              ? 6'd54 : 6'(-final_shift32);
        end
        exp32_6_q <= normalized_exp32 < -10'sd126
            ? -10'sd126 : normalized_exp32;
        sub32_6_q <= normalized_exp32 < -10'sd126;
      end
      for (lane = 0; lane < 4; lane++) begin : normalize_fp16
        logic signed [5:0] normalize_left16;
        logic signed [7:0] normalized_exp16, final_shift16;
        sign16_6_q[lane] <= sign16_l_q[lane];
        special16_6_q[lane] <= special16_l_q[lane];
        special_result16_6_q[lane] <= special_result16_l_q[lane];
        zero16_6_q[lane] <= sum16_l_q[lane] == 0;
        if (sum16_l_q[lane] == 0) begin
          norm16_6_q[lane] <= 0;
          exp16_6_q[lane] <= -8'sd14;
          sub16_6_q[lane] <= 1'b0;
        end else begin
          normalize_left16 = 6'sd26 -
              $signed({1'b0, lead16_l_q[lane]});
          normalized_exp16 = exp16_l_q[lane] -
              {{2{normalize_left16[5]}}, normalize_left16};
          final_shift16 = normalized_exp16 < -8'sd14
              ? exp16_l_q[lane] + 8'sd14
              : {{2{normalize_left16[5]}}, normalize_left16};
          norm16_6_q[lane] <= sum16_l_q[lane];
          if (final_shift16 >= 0) begin
            shift_left16_6_q[lane] <= 1'b1;
            final_shift16_6_q[lane] <= final_shift16 > 8'sd27
                ? 5'd28 : 5'(final_shift16);
          end else begin
            shift_left16_6_q[lane] <= 1'b0;
            final_shift16_6_q[lane] <= -final_shift16 >= 8'sd28
                ? 5'd28 : 5'(-final_shift16);
          end
          exp16_6_q[lane] <= normalized_exp16 < -8'sd14
              ? -8'sd14 : normalized_exp16;
          sub16_6_q[lane] <= normalized_exp16 < -8'sd14;
        end
      end
    end

    if (advance && v6_q) begin : denormalize_distance_stage
      fp16_d_q <= fp16_6_q; tagd_q <= tag6_q;
      sign32_d_q <= sign32_6_q; zero32_d_q <= zero32_6_q;
      special32_d_q <= special32_6_q;
      special_result32_d_q <= special_result32_6_q;
      norm32_d_q <= normalize_shift_shared;
      exp32_d_q <= exp32_6_q;
      sub32_d_q <= sub32_6_q;
      norm16_d_q[0] <= normalize_shift_shared[27:0];
      for (lane = 0; lane < 4; lane++) begin
        sign16_d_q[lane] <= sign16_6_q[lane];
        zero16_d_q[lane] <= zero16_6_q[lane];
        special16_d_q[lane] <= special16_6_q[lane];
        special_result16_d_q[lane] <= special_result16_6_q[lane];
        if (lane != 0)
          norm16_d_q[lane] <= shift_left16_6_q[lane]
              ? norm16_6_q[lane] << final_shift16_6_q[lane]
              : shr_sticky28(norm16_6_q[lane], final_shift16_6_q[lane]);
        exp16_d_q[lane] <= exp16_6_q[lane];
        sub16_d_q[lane] <= sub16_6_q[lane];
      end
    end

    if (advance && vd_q) begin : denormalize_shift_stage
      fp16_p_q <= fp16_d_q; tagp_q <= tagd_q;
      sign32_p_q <= sign32_d_q; zero32_p_q <= zero32_d_q;
      special32_p_q <= special32_d_q;
      special_result32_p_q <= special_result32_d_q;
      work32_p_q <= norm32_d_q;
      exp32_p_q <= exp32_d_q;
      sub32_p_q <= sub32_d_q;
      for (lane = 0; lane < 4; lane++) begin
        sign16_p_q[lane] <= sign16_d_q[lane];
        zero16_p_q[lane] <= zero16_d_q[lane];
        special16_p_q[lane] <= special16_d_q[lane];
        special_result16_p_q[lane] <= special_result16_d_q[lane];
        work16_p_q[lane] <= norm16_d_q[lane];
        exp16_p_q[lane] <= exp16_d_q[lane];
        sub16_p_q[lane] <= sub16_d_q[lane];
      end
    end

    if (advance && vp_q) begin : round_stage
      logic [23:0] mant32;
      logic [24:0] rounded32;
      logic inc32, sub32;
      integer e32;
      fp16_7_q <= fp16_p_q; tag7_q <= tagp_q;
      result7_q <= 64'd0;
      if (!fp16_p_q && special32_p_q)
        result7_q[31:0] <= special_result32_p_q;
      else if (!fp16_p_q && zero32_p_q)
        result7_q[31:0] <= 32'd0;
      else if (!fp16_p_q) begin
        e32 = integer'($signed(exp32_p_q));
        sub32 = sub32_p_q;
        mant32 = work32_p_q[FP32_TOP -: 24];
        inc32 = work32_p_q[FP32_TOP-24] &&
            ((|work32_p_q[FP32_TOP-25:0]) || mant32[0]);
        rounded32 = {1'b0, mant32} + {24'd0, inc32};
        if (rounded32[24]) begin
          mant32 = rounded32[24:1]; e32 = e32 + 1;
          sub32 = 1'b0;
        end else begin
          mant32 = rounded32[23:0];
          if (sub32 && mant32[23]) begin
            sub32 = 1'b0;
            e32 = -126;
          end
        end
        if (e32 > 127)
          result7_q[31:0] <= {sign32_p_q, 8'hff, 23'd0};
        else if (sub32)
          result7_q[31:0] <= {sign32_p_q, 8'd0, mant32[22:0]};
        else
          result7_q[31:0] <= {sign32_p_q, 8'(e32 + 127), mant32[22:0]};
      end
      if (fp16_p_q) for (lane = 0; lane < 4; lane++) begin : round_fp16
        logic [10:0] mant;
        logic [11:0] rounded;
        logic inc, sub;
        integer lane_exp;
        if (special16_p_q[lane])
          result7_q[lane*16 +: 16] <= special_result16_p_q[lane];
        else if (zero16_p_q[lane])
          result7_q[lane*16 +: 16] <= 16'd0;
        else begin
          lane_exp = integer'($signed(exp16_p_q[lane]));
          sub = sub16_p_q[lane];
          mant = work16_p_q[lane][FP16_TOP -: 11];
          inc = work16_p_q[lane][FP16_TOP-11] &&
              ((|work16_p_q[lane][FP16_TOP-12:0]) || mant[0]);
          rounded = {1'b0, mant} + {11'd0, inc};
          if (rounded[11]) begin
            mant = rounded[11:1]; lane_exp = lane_exp + 1;
            sub = 1'b0;
          end else begin
            mant = rounded[10:0];
            if (sub && mant[10]) begin
              sub = 1'b0;
              lane_exp = -14;
            end
          end
          if (lane_exp > 15)
            result7_q[lane*16 +: 16] <= {sign16_p_q[lane], 5'h1f, 10'd0};
          else if (sub)
            result7_q[lane*16 +: 16] <= {sign16_p_q[lane], 5'd0, mant[9:0]};
          else
            result7_q[lane*16 +: 16] <=
                {sign16_p_q[lane], 5'(lane_exp + 15), mant[9:0]};
        end
      end
    end

    if (advance && v7_q) begin
      result8_q <= fp16_7_q ? result7_q : {32'd0, result7_q[31:0]};
      tag8_q <= tag7_q;
    end
  end
endmodule
