module npu_complex_fp32_to_int_pipeline (
  input  logic                     clk_i,
  input  logic                     reset_n,
  input  logic                     start_i,
  input  logic [31:0]              fp32_i,
  input  logic signed [31:0]       zero_point_i,
  input  logic [1:0]               round_mode_i,
  output logic                     valid_o,
  output logic                     exceptional_o,
  output logic signed [33:0]       value_o
);
  // 中间格式在各级间成组传递，避免 controller 维护分散的转换状态。
  typedef struct packed {
    logic sign;
    logic exceptional;
    logic force_limit;
    logic [1:0] round_mode;
    logic signed [31:0] zero_point;
  } f2i_meta_t;

  typedef struct packed {
    f2i_meta_t meta;
    logic [23:0] significand;
    logic signed [9:0] unbiased_exponent;
  } f2i_prep_t;

  typedef struct packed {
    f2i_meta_t meta;
    logic [32:0] quotient;
    logic [23:0] remainder;
    logic [23:0] halfway;
  } f2i_align_t;

  typedef struct packed {
    f2i_meta_t meta;
    logic [32:0] quotient;
    logic increment;
  } f2i_round_t;

  typedef struct packed {
    f2i_meta_t meta;
    logic [32:0] magnitude;
  } f2i_magnitude_t;

  typedef struct packed {
    f2i_meta_t meta;
    logic signed [33:0] rounded;
  } f2i_sign_t;

  logic input_valid_q, prep_valid_q, align_valid_q, round_valid_q;
  logic magnitude_valid_q, sign_valid_q, offset_valid_q;
  f2i_prep_t prep_q;
  f2i_align_t align_q;
  f2i_round_t round_q;
  f2i_magnitude_t magnitude_q;
  f2i_sign_t sign_q;
  logic [31:0] input_fp32_q;
  logic signed [31:0] input_zero_point_q;
  logic [1:0] input_round_mode_q;
  logic signed [33:0] offset_value_q;
  logic offset_exceptional_q;

  function automatic logic is_inf(input logic [30:0] value);
    return value[30:23] == 8'hff && value[22:0] == 0;
  endfunction

  function automatic logic is_nan(input logic [30:0] value);
    return value[30:23] == 8'hff && value[22:0] != 0;
  endfunction

  function automatic f2i_prep_t prepare(input logic [31:0] value,
                                         input logic signed [31:0] zero_point,
                                         input logic [1:0] round_mode);
    f2i_prep_t result;
    begin
      result = '0;
      result.meta.sign = value[31];
      result.meta.exceptional = is_nan(value[30:0]) || is_inf(value[30:0]);
      result.meta.force_limit = is_inf(value[30:0]);
      result.meta.round_mode = round_mode;
      result.meta.zero_point = zero_point;
      result.significand = value[30:23] == 0
                         ? {1'b0, value[22:0]}
                         : {1'b1, value[22:0]};
      result.unbiased_exponent = value[30:23] == 0
                               ? -10'sd126
                               : $signed({2'd0, value[30:23]}) - 10'sd127;
      return result;
    end
  endfunction

  function automatic f2i_align_t align_value(input f2i_prep_t input_value);
    f2i_align_t result;
    logic [23:0] remainder_mask;
    integer shift_amount;
    begin
      result = '0;
      result.meta = input_value.meta;
      if (!input_value.meta.exceptional && input_value.significand != 0) begin
        if (input_value.unbiased_exponent >= 10'sd32)
          result.meta.force_limit = 1'b1;
        else if (input_value.unbiased_exponent >= 10'sd23)
          result.quotient = {9'd0, input_value.significand} <<
                            (input_value.unbiased_exponent - 10'sd23);
        else begin
          shift_amount = 32'sd23 - 32'($signed(input_value.unbiased_exponent));
          if (shift_amount >= 25) begin
            result.remainder = input_value.significand;
            result.halfway = 24'hff_ffff;
          end else begin
            result.quotient = {9'd0, input_value.significand} >> shift_amount;
            remainder_mask = (24'd1 << shift_amount) - 1'b1;
            result.remainder = input_value.significand & remainder_mask;
            result.halfway = 24'd1 << (shift_amount - 1);
          end
        end
      end
      return result;
    end
  endfunction

  function automatic logic round_increment(input f2i_align_t input_value);
    case (input_value.meta.round_mode)
      2'd0: return input_value.remainder > input_value.halfway ||
                   (input_value.remainder == input_value.halfway &&
                    input_value.quotient[0]);
      2'd2: return !input_value.meta.sign && input_value.remainder != 0;
      2'd3: return input_value.meta.sign && input_value.remainder != 0;
      default: return 1'b0;
    endcase
  endfunction

  // PREP、ALIGN、ROUND、MAG、SIGN、OFFSET 六级保持原 controller 的
  // 逐拍依赖关系；每级只在前一级有效时推进，单条指令的延迟不变。
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      input_valid_q <= 1'b0;
      prep_valid_q <= 1'b0;
      align_valid_q <= 1'b0;
      round_valid_q <= 1'b0;
      magnitude_valid_q <= 1'b0;
      sign_valid_q <= 1'b0;
      offset_valid_q <= 1'b0;
      offset_exceptional_q <= 1'b0;
    end else begin
      input_valid_q <= start_i;
      prep_valid_q <= input_valid_q;
      align_valid_q <= prep_valid_q;
      round_valid_q <= align_valid_q;
      magnitude_valid_q <= round_valid_q;
      sign_valid_q <= magnitude_valid_q;
      offset_valid_q <= sign_valid_q;
      if (sign_valid_q) begin
        offset_exceptional_q <= sign_q.meta.exceptional;
      end
    end
  end

  // Payload 寄存器由对应 valid 位保护，无效周期内容不参与输出或控制。
  // 不对宽数据通路寄存器复位，避免复位扇出和复位选择器；valid 位仍异步清零。
  always_ff @(posedge clk_i) begin
    if (start_i) begin
      input_fp32_q <= fp32_i;
      input_zero_point_q <= zero_point_i;
      input_round_mode_q <= round_mode_i;
    end
    if (input_valid_q)
      prep_q <= prepare(input_fp32_q, input_zero_point_q,
                        input_round_mode_q);
    if (prep_valid_q)
      align_q <= align_value(prep_q);
    if (align_valid_q) begin
      round_q.meta <= align_q.meta;
      round_q.quotient <= align_q.quotient;
      round_q.increment <= round_increment(align_q);
    end
    if (round_valid_q) begin
      magnitude_q.meta <= round_q.meta;
      magnitude_q.magnitude <= round_q.meta.force_limit
                             ? 33'h1_0000_0000
                             : round_q.quotient + {32'd0, round_q.increment};
    end
    if (magnitude_valid_q) begin
      sign_q.meta <= magnitude_q.meta;
      sign_q.rounded <= magnitude_q.meta.sign
                      ? -$signed({1'b0, magnitude_q.magnitude})
                      :  $signed({1'b0, magnitude_q.magnitude});
    end
    if (sign_valid_q)
      offset_value_q <= sign_q.rounded +
                        {{2{sign_q.meta.zero_point[31]}},
                         sign_q.meta.zero_point};
  end

  assign valid_o = offset_valid_q;
  assign exceptional_o = offset_exceptional_q;
  assign value_o = offset_value_q;
endmodule
