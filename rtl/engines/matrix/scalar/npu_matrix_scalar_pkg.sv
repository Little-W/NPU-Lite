// Scalar Matrix 控制状态在主控制器与 L1 请求译码模块间共享。
package npu_matrix_scalar_pkg;
  import npu_engine_pkg::*;

  typedef enum logic [5:0] {
    ST_IDLE,
    ST_CHECK,
    ST_START_OUTPUT,
    ST_A_REQ,
    ST_A_RSP,
    ST_B_REQ,
    ST_B_RSP,
    ST_MAC_MUL,
    ST_MAC_ACC,
    ST_SRC2_REQ,
    ST_SRC2_RSP,
    ST_BIAS_REQ,
    ST_BIAS_RSP,
    ST_REQUANT_REQ,
    ST_REQUANT_RSP,
    ST_EPILOGUE,
    ST_EP_MUL,
    ST_EP_SHIFT,
    ST_EP_CLIP,
    ST_WRITE_REQ,
    ST_WRITE_RSP,
    ST_DONE,
    ST_EP_ABS,
    ST_EP_ROUND,
    ST_EP_INCREMENT,
    ST_EP_SIGN,
    ST_EP_NARROW,
    ST_EP_ZERO_POINT,
    ST_OUTPUT_CHECK,
    ST_ADVANCE_OUTPUT,
    ST_LOCAL_PSUM_READ,
    ST_LOCAL_PSUM_USE,
    ST_LOCAL_PSUM_WRITE,
    ST_MAC_COMMIT,
    ST_MAC_COMMIT_HOLD
  } npu_matrix_scalar_state_t;

  // 判断一个元素访问是否跨越 64-bit L1 beat 边界。
  function automatic logic scalar_crosses_beat(
    input logic [2:0] byte_lane,
    input logic [1:0] dtype
  );
    return (dtype == NPU_DTYPE_INT32 && byte_lane > 3'd4) ||
           (dtype == NPU_DTYPE_INT16 && byte_lane > 3'd6);
  endfunction

  // 对 PE 响应协议检查当前 INT8/INT16 点积请求应返回的元素数。
  function automatic logic [4:0] scalar_pe_element_count(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    case ({dtype_a, dtype_b})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: return 5'd1;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: return 5'd4;
      default: return 5'd0;
    endcase
  endfunction
endpackage
