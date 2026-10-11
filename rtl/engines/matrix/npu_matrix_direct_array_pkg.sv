/* Direct Array 控制 FSM 与面板/L1 接口共享的类型定义。 */
package npu_matrix_direct_array_pkg;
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
  } direct_state_t;

  /* 将一个 64-bit 字中的八个有符号 INT8 激活累加为 MQR 输入和。 */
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
endpackage
