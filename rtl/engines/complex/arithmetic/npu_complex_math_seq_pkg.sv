// 复数运算共享数学流水的操作码、状态编码和常量系数。
package npu_complex_math_seq_pkg;
  localparam logic [3:0] MATH_SIGMOID  = 4'd0;
  localparam logic [3:0] MATH_TANH     = 4'd1;
  localparam logic [3:0] MATH_GELU     = 4'd2;
  localparam logic [3:0] MATH_SILU     = 4'd3;
  localparam logic [3:0] MATH_EXP      = 4'd4;
  localparam logic [3:0] MATH_RSQRT    = 4'd5;
  localparam logic [3:0] MATH_MUL      = 4'd6;
  localparam logic [3:0] MATH_DIV      = 4'd7;
  localparam logic [3:0] MATH_ADD      = 4'd8;
  localparam logic [3:0] MATH_SUB      = 4'd9;
  localparam logic [3:0] MATH_RECIP    = 4'd10;
  localparam logic [3:0] MATH_I2F_MUL  = 4'd11;
  localparam logic [3:0] MATH_DIV_APRX = 4'd12;
  // Complex内部流接口；不是ISA opcode。先逐步RNE减去共同最大值，再计算EXP。
  localparam logic [3:0] MATH_SUB_EXP_STREAM = 4'd13;

  localparam logic [1:0] ALU_ADD = 2'd0;
  localparam logic [1:0] ALU_SUB = 2'd1;
  localparam logic [1:0] ALU_MUL = 2'd2;

  typedef enum logic [7:0] {
    ST_IDLE,
    ST_RESPONSE,
    ST_TOP_FINISH,
    ST_BASE_DONE,
    ST_ALU_REQ,
    ST_ALU_RSP,

    ST_I2F_CONVERT,
    ST_I2F_WAIT,
    ST_I2F_MUL_START,

    ST_DIV_AFTER_RECIP,
    ST_DIV_MUL_START,

    ST_EXP_ENTRY,
    ST_EXP_RANGE_MUL_START,
    ST_EXP_RANGE_ROUND,
    ST_EXP_RANGE_SHIFT,
    ST_EXP_RANGE_INCREMENT,
    ST_EXP_RANGE_COMMIT,
    ST_EXP_RANGE_FROM_INT,
    ST_EXP_HI_MUL_START,
    ST_EXP_HI_SUB_START,
    ST_EXP_HI_SUB_DONE,
    ST_EXP_LO_MUL_START,
    ST_EXP_LO_SUB_START,
    ST_EXP_POLY_INIT,
    ST_EXP_POLY_MUL_START,
    ST_EXP_POLY_ADD_START,
    ST_EXP_POLY_ADD_DONE,
    ST_EXP_FINAL_MUL_START,
    ST_EXP_RETURN,

    ST_RECIP_ENTRY,
    ST_RECIP_SUBNORM_MUL_START,
    ST_RECIP_SUBNORM_DONE,
    ST_RECIP_EST_MUL_START,
    ST_RECIP_EST_SUB_START,
    ST_RECIP_EST_SUB_DONE,
    ST_RECIP_NEWTON_PRODUCT_START,
    ST_RECIP_NEWTON_CORR_START,
    ST_RECIP_NEWTON_UPDATE_START,
    ST_RECIP_NEWTON_UPDATE_DONE,
    ST_RECIP_SCALE_CALL,
    ST_RECIP_AFTER_SCALE,

    ST_SCALE_ENTRY,
    ST_SCALE_MUL_DONE,

    ST_SIG_ENTRY,
    ST_SIG_AFTER_EXP,
    ST_SIG_DENOM_ADD_START,
    ST_SIG_DENOM_DONE,
    ST_SIG_AFTER_RECIP,
    ST_SIG_NEG_MUL_START,
    ST_SIG_NEG_DONE,

    ST_TANH_ENTRY,
    ST_TANH_SMALL_SQUARE_START,
    ST_TANH_SMALL_INIT,
    ST_TANH_SMALL_MUL_START,
    ST_TANH_SMALL_ADD_START,
    ST_TANH_SMALL_ADD_DONE,
    ST_TANH_SMALL_FINAL_MUL_START,
    ST_TANH_SMALL_RETURN,
    ST_TANH_EXP_ARG_MUL_START,
    ST_TANH_EXP_CALL,
    ST_TANH_AFTER_EXP,
    ST_TANH_NUM_SUB_START,
    ST_TANH_NUM_DONE,
    ST_TANH_DEN_ADD_START,
    ST_TANH_DEN_DONE,
    ST_TANH_AFTER_RECIP,
    ST_TANH_FINAL_MUL_START,
    ST_TANH_RETURN,

    ST_GELU_ENTRY,
    ST_GELU_SQUARE_START,
    ST_GELU_SHAPE_MUL_START,
    ST_GELU_SHAPE_ADD_START,
    ST_GELU_SHAPE_DONE,
    ST_GELU_KX_MUL_START,
    ST_GELU_INNER_MUL_START,
    ST_GELU_TANH_CALL,
    ST_GELU_AFTER_TANH,
    ST_GELU_HALF_MUL_START,
    ST_GELU_HALF_DONE,
    ST_GELU_SUM_ADD_START,
    ST_GELU_FINAL_MUL_START,
    ST_GELU_RETURN,

    ST_SILU_ENTRY,
    ST_SILU_AFTER_SIGMOID,
    ST_SILU_MUL_START,
    ST_SILU_RETURN,

    ST_RSQRT_ENTRY,
    ST_RSQRT_SUBNORM_MUL_START,
    ST_RSQRT_SUBNORM_DONE,
    ST_RSQRT_PARITY,
    ST_RSQRT_ODD_MUL_START,
    ST_RSQRT_ODD_DONE,
    ST_RSQRT_HALF_MUL_START,
    ST_RSQRT_HALF_DONE,
    ST_RSQRT_NEWTON_SQUARE_START,
    ST_RSQRT_NEWTON_PRODUCT_START,
    ST_RSQRT_NEWTON_CORR_START,
    ST_RSQRT_NEWTON_UPDATE_START,
    ST_RSQRT_NEWTON_UPDATE_DONE,
    ST_RSQRT_SCALE_CALL,
    ST_RSQRT_AFTER_SCALE,
    ST_EXP_PIPE_REQ,
    ST_EXP_PIPE_RSP
  } state_t;

  function automatic logic [31:0] exp_coefficient(
    input logic [2:0] index
  );
    case (index)
      3'd0: return 32'h3c08_8889;
      3'd1: return 32'h3d2a_aaab;
      3'd2: return 32'h3e2a_aaab;
      3'd3: return 32'h3f00_0000;
      3'd4: return 32'h3f80_0000;
      default: return 32'h3f80_0000;
    endcase
  endfunction

  function automatic logic [31:0] fp32_from_exp_integer(
    input logic       sign,
    input logic [6:0] magnitude
  );
    logic [30:0] positive_value;
    begin
      case (magnitude)
        7'd0:  positive_value = 31'h0000_0000;
        7'd1:  positive_value = 31'h3f80_0000;
        7'd2:  positive_value = 31'h4000_0000;
        7'd3:  positive_value = 31'h4040_0000;
        7'd4:  positive_value = 31'h4080_0000;
        7'd5:  positive_value = 31'h40a0_0000;
        7'd6:  positive_value = 31'h40c0_0000;
        7'd7:  positive_value = 31'h40e0_0000;
        7'd8:  positive_value = 31'h4100_0000;
        7'd9:  positive_value = 31'h4110_0000;
        7'd10: positive_value = 31'h4120_0000;
        7'd11: positive_value = 31'h4130_0000;
        7'd12: positive_value = 31'h4140_0000;
        7'd13: positive_value = 31'h4150_0000;
        7'd14: positive_value = 31'h4160_0000;
        7'd15: positive_value = 31'h4170_0000;
        7'd16: positive_value = 31'h4180_0000;
        7'd17: positive_value = 31'h4188_0000;
        7'd18: positive_value = 31'h4190_0000;
        7'd19: positive_value = 31'h4198_0000;
        7'd20: positive_value = 31'h41a0_0000;
        7'd21: positive_value = 31'h41a8_0000;
        7'd22: positive_value = 31'h41b0_0000;
        7'd23: positive_value = 31'h41b8_0000;
        default: positive_value = 31'h0000_0000;
      endcase
      return magnitude == 0
        ? 32'h0000_0000
        : {sign, positive_value};
    end
  endfunction

  function automatic logic [31:0] tanh_small_coefficient(
    input logic [1:0] index
  );
    case (index)
      2'd0: return 32'h3e08_8889;
      2'd1: return 32'hbeaa_aaab;
      default: return 32'h3f80_0000;
    endcase
  endfunction

endpackage
