package npu_complex_controller_pkg;
  import npu_engine_pkg::*;

  // 标量 Complex 状态机的阶段编码与数学请求动作编码。
  localparam logic [3:0] PH_ELEMENT   = 4'd0;
  localparam logic [3:0] PH_SOFT_MAX  = 4'd1;
  localparam logic [3:0] PH_SOFT_SUM  = 4'd2;
  localparam logic [3:0] PH_SOFT_OUT  = 4'd3;
  localparam logic [3:0] PH_NORM_ACC  = 4'd4;
  localparam logic [3:0] PH_NORM_OUT  = 4'd5;
  localparam logic [3:0] PH_STAT_ACC  = 4'd6;
  localparam logic [3:0] PH_STAT_OUT  = 4'd7;
  localparam logic [3:0] PH_NORM_VAR  = 4'd8;

  typedef enum logic [5:0] {
    MA_SRC0_I2F, MA_SRC1_I2F, MA_SRC2_I2F, MA_ACT_VALUE, MA_ADD_VALUE,
    MA_SOFT_DIFF, MA_SOFT_EXP, MA_SOFT_VALUE, MA_LANE_ADD, MA_NORM_SQUARE,
    MA_NORM_CENTER, MA_NORM_BASE, MA_NORM_SCALED, MA_NORM_VALUE,
    MA_WELFORD_DELTA, MA_WELFORD_COUNT_FP, MA_WELFORD_COUNT_INV,
    MA_WELFORD_MEAN_STEP, MA_WELFORD_MEAN_NEW, MA_WELFORD_X_DIFF,
    MA_WELFORD_M2_TERM, MA_WELFORD_DONE, MA_TOTAL_01, MA_TOTAL_23,
    MA_TOTAL_FINAL, MA_COUNT_FP, MA_COUNT_INV, MA_MEAN_DONE, MA_VARIANCE,
    MA_VARIANCE_EPSILON, MA_INVSTD, MA_QFP32_RECIP_SCALE, MA_F2I
  } math_action_t;

  // 数学流水的请求源打包；一个 decoder 按 action 选择操作码及两个操作数。
  typedef struct packed {
    math_action_t action;
    logic [31:0] function_mode;
    logic [7:0] opcode;
    logic [3:0] phase;
    logic layer_norm_mode;
    logic qfp32_requant_mode;
    logic force_zero;
    logic [31:0] src0_centered;
    logic [31:0] src1_centered;
    logic [31:0] src2_centered;
    logic [31:0] src0_scale;
    logic [31:0] src1_scale;
    logic [31:0] src2_scale;
    logic [31:0] src0;
    logic [31:0] src1;
    logic [31:0] src2;
    logic [31:0] active_inverse;
    logic [31:0] reciprocal_scale;
    logic [31:0] tmp0;
    logic [31:0] tmp2;
    logic [31:0] row_max;
    logic [31:0] row_mean;
    logic [31:0] row_inverse;
    logic [31:0] row_invstd;
    logic [31:0] row_sumsq;
    logic [127:0] lane_sum;
    logic [31:0] math_result;
    logic [31:0] active_clip_min;
    logic [31:0] active_clip_max;
    logic [31:0] input_clip_min;
    logic [31:0] active_epsilon;
    logic [31:0] dst_scale;
    logic [31:0] normalization_count;
    logic [31:0] column;
    logic [31:0] lane_selected;
  } math_decode_request_t;

  typedef struct packed {
    logic [3:0] operation;
    logic [31:0] operand0;
    logic [31:0] operand1;
  } math_decode_response_t;

  // 复用 Complex 描述符的纯译码与地址辅助逻辑；参数显式传入，避免隐藏配置依赖。
  function automatic logic opcode_known(
    input logic [7:0] opcode,
    input logic enable_generic_softmax_stat
  );
    return opcode == NPU_COMPLEX_ACT ||
           (enable_generic_softmax_stat && opcode == NPU_COMPLEX_SOFTMAX) ||
           opcode == NPU_COMPLEX_NORM || opcode == NPU_COMPLEX_ROPE ||
           (enable_generic_softmax_stat && opcode == NPU_COMPLEX_STAT) ||
           opcode == NPU_COMPLEX_ARGMAX || opcode == NPU_COMPLEX_ADD_RESCALE ||
           opcode == NPU_COMPLEX_MUL_RESCALE || opcode == NPU_COMPLEX_REQUANTIZE ||
           opcode == NPU_COMPLEX_FP32_REQUANTIZE ||
           opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV;
  endfunction

  function automatic logic function_matches(
    input logic [7:0] opcode,
    input logic [31:0] function_value,
    input logic enable_generic_softmax_stat,
    input logic enable_layer_norm
  );
    case (opcode)
      NPU_COMPLEX_ACT: return function_value <= 3 || function_value == 26;
      NPU_COMPLEX_SOFTMAX:
        return enable_generic_softmax_stat && function_value == 4;
      NPU_COMPLEX_NORM:
        return (enable_layer_norm && function_value == 5) || function_value == 6;
      NPU_COMPLEX_ROPE: return function_value == 15;
      NPU_COMPLEX_STAT:
        return enable_generic_softmax_stat && function_value >= 7 && function_value <= 9;
      NPU_COMPLEX_ARGMAX: return function_value == 20;
      NPU_COMPLEX_ADD_RESCALE: return function_value == 12;
      NPU_COMPLEX_MUL_RESCALE: return function_value == 13;
      NPU_COMPLEX_REQUANTIZE: return function_value == 14;
      NPU_COMPLEX_FP32_REQUANTIZE: return function_value == 19;
      NPU_COMPLEX_ONLINE_SOFTMAX_PV: return function_value == 23;
      default: return 1'b0;
    endcase
  endfunction

  // 按当前元素类型将列索引转换为 L1 字节地址。
  function automatic logic [20:0] element_addr(
    input logic [20:0] row_base,
    input logic [19:0] col,
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT16: return row_base + {col, 1'b0};
      NPU_DTYPE_INT32: return row_base + {col[18:0], 2'b00};
      default: return row_base + {1'b0, col};
    endcase
  endfunction

  // 检查指定元素数按 dtype 展开后是否落在 1 MiB 的 L1 地址空间内。
  function automatic logic length_fits_l1(
    input logic [31:0] element_count,
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT16:
        return !(|element_count[31:20]) &&
               (!element_count[19] || !(|element_count[18:0]));
      NPU_DTYPE_INT32:
        return !(|element_count[31:19]) &&
               (!element_count[18] || !(|element_count[17:0]));
      default:
        return !(|element_count[31:21]) &&
               (!element_count[20] || !(|element_count[19:0]));
    endcase
  endfunction

  // 判断单个元素访问是否跨越 64-bit 总线 beat。
  function automatic logic crosses_beat(
    input logic [2:0] byte_lane,
    input logic [1:0] dtype
  );
    return (dtype == NPU_DTYPE_INT32 && byte_lane > 3'd4) ||
           (dtype == NPU_DTYPE_INT16 && byte_lane > 3'd6);
  endfunction

  function automatic logic fits_signed_dtype(
    input logic signed [31:0] value,
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT4: return value[31:3] == {29{value[3]}};
      NPU_DTYPE_INT8: return value[31:7] == {25{value[7]}};
      NPU_DTYPE_INT16: return value[31:15] == {17{value[15]}};
      default: return 1'b1;
    endcase
  endfunction

  // 允许 zero-point 使用有符号下界对应的正数偏移编码。
  function automatic logic fits_shifted_zero_point(
    input logic signed [31:0] value,
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT4:
        return (fits_signed_dtype(value, dtype) && value != -32'sd8) || value == 32'sd8;
      NPU_DTYPE_INT8:
        return (fits_signed_dtype(value, dtype) && value != -32'sd128) || value == 32'sd128;
      NPU_DTYPE_INT16:
        return (fits_signed_dtype(value, dtype) && value != -32'sd32768) || value == 32'sd32768;
      default: return 1'b1;
    endcase
  endfunction

  // 对称舍入的有符号除以 2^exponent，覆盖 exponent=0..31。
  function automatic logic signed [31:0] qadd_rounding_divide_by_pot(
    input logic signed [31:0] value,
    input logic [4:0] exponent
  );
    logic signed [63:0] shifted;
    logic increment;
    begin
      shifted = $signed({value, 32'd0}) >>> exponent;
      increment = shifted[31] && (!value[31] || |shifted[30:0]);
      return $signed(shifted[63:32]) + $signed({31'd0, increment});
    end
  endfunction
  localparam logic [2:0] SLICE_SINGLE          = 3'd0;
  localparam logic [2:0] SLICE_REDUCE0_PARTIAL = 3'd1;
  localparam logic [2:0] SLICE_REDUCE0_FINAL   = 3'd2;
  localparam logic [2:0] SLICE_REDUCE1_PARTIAL = 3'd3;
  localparam logic [2:0] SLICE_REDUCE1_FINAL   = 3'd4;
  localparam logic [2:0] SLICE_OUTPUT_PARTIAL  = 3'd5;
  localparam logic [2:0] SLICE_OUTPUT_FINAL    = 3'd6;

  localparam logic [1:0] SLICE_PHASE_REDUCE0 = 2'd0;
  localparam logic [1:0] SLICE_PHASE_REDUCE1 = 2'd1;
  localparam logic [1:0] SLICE_PHASE_OUTPUT  = 2'd2;

  // QAT1 is the public, generic quantized-activation record.  QLT1 has
  // exactly the same first seven words, but requests the static INT8 SiLU
  // cache below.  Keeping this as a distinct record magic leaves legacy ACT
  // commands and dynamic quantization completely unchanged.
  localparam logic [31:0] QACT_PARAMS_MAGIC = 32'h3154_4151;
  localparam logic [31:0] QACT_LUT_PARAMS_MAGIC = 32'h3154_4c51;

  typedef enum logic [5:0] {
    ST_IDLE,
    ST_CHECK,
    ST_CHECK_FUNCTION,
    ST_CHECK_MISC,
    ST_CHECK_ADDR,
    ST_CHECK_MODE,
    ST_CHECK_SLICE,
    ST_QPARAM_REQ,
    ST_QPARAM_RSP,
    ST_QPARAM_CHECK,
    ST_QPARAM_CHECK_ADD,
    ST_QPARAM_CHECK_ACT,
    ST_QPARAM_ACT_CACHE,
    ST_QACT_LUT_PRELOAD,
    ST_QPARAM_CHECK_NORM,
    ST_ROW_INIT,
    ST_VLEN_CHECK,
    ST_VLEN_REQ,
    ST_VLEN_RSP,
    ST_ELEMENT_BEGIN,
    ST_ADDR_PREP,
    ST_MASK_REQ,
    ST_MASK_RSP,
    ST_SRC0_REQ,
    ST_SRC0_RSP,
    ST_SRC1_REQ,
    ST_SRC1_RSP,
    ST_SRC2_REQ,
    ST_SRC2_RSP,
    ST_ROPE_CAPTURE,
    ST_ROPE_ENQUEUE,
    ST_ROPE_RESULT,
    ST_COMPUTE,
    ST_QPREP,
    ST_QMULT,
    ST_QHIGH_INCREMENT,
    ST_QROUND,
    ST_QCLAMP,
    ST_STAT_SQUARE,
    ST_STAT_ACCUM,
    ST_STAT_FINISH,
    ST_MATH_REQ,
    ST_MATH_RSP,
    ST_F2I_WAIT,
    ST_QACT_LUT_STORE,
    ST_ADVANCE,
    ST_WRITE_REQ,
    ST_WRITE_RSP,
    ST_DONE
  } state_t;

  function automatic logic phase_writes_tensor(input logic [3:0] phase);
    return phase == PH_ELEMENT || phase == PH_SOFT_OUT ||
           phase == PH_NORM_OUT || phase == PH_STAT_OUT;
  endfunction

  // 命令级模式在任务接受拍锁存；执行时不重复解码 opcode。
  typedef struct packed {
    logic qadd, qmul, qrequant, qact, qnorm, qfp32_requant;
    logic generic_softmax, generic_stat, qsoftmax;
  } complex_task_modes_t;
endpackage
