// Vector 命令解码的无状态判定，供控制器与验证模型共享。
package npu_vector_controller_pkg;
  import npu_engine_pkg::*;

  // 向量控制器状态编码集中放在包中，避免主模块混杂协议状态定义。
  typedef enum logic [4:0] {
    ST_IDLE,
    ST_CHECK,
    ST_MASK_REQ,
    ST_MASK_RSP,
    ST_SRC0_REQ,
    ST_SRC0_RSP,
    ST_SRC1_REQ,
    ST_SRC1_RSP,
    ST_SRC2_REQ,
    ST_SRC2_RSP,
    ST_KEEP_REQ,
    ST_KEEP_RSP,
    ST_EXEC,
    ST_MUL,
    ST_MUL_POST,
    ST_FAST_PAIR_REQ,
    ST_FAST_PAIR_RSP,
    ST_FAST_SRC1_REQ_UNUSED,
    ST_FAST_SRC1_RSP_UNUSED,
    ST_FAST_MUL_REQ,
    ST_FAST_MUL_WAIT,
    ST_FAST_WRITE_PREP,
    ST_FAST_WRITE_REQ,
    ST_FAST_WRITE_RSP,
    ST_WRITE_REQ,
    ST_WRITE_RSP,
    ST_DONE,
    ST_ADDR_CHECK,
    ST_FAST_ADDR_CHECK,
    ST_FAST_WRITE_CHECK,
    ST_MUL_PREP,
    ST_EXEC_PIPE_WAIT
  } state_t;

  typedef enum logic [1:0] {
    FAST_WRITE_NEXT_PAIR = 2'd0,
    FAST_WRITE_NEXT_BEAT = 2'd1,
    FAST_WRITE_NEXT_ROW  = 2'd2,
    FAST_WRITE_DONE      = 2'd3
  } fast_write_action_t;

  localparam logic [3:0] CAPTURE_NONE  = 4'd0;
  localparam logic [3:0] CAPTURE_MASK  = 4'd1;
  localparam logic [3:0] CAPTURE_SRC0  = 4'd2;
  localparam logic [3:0] CAPTURE_SRC1  = 4'd3;
  localparam logic [3:0] CAPTURE_SRC2  = 4'd4;
  localparam logic [3:0] CAPTURE_KEEP  = 4'd5;
  localparam logic [1:0] PE_ISSUE_NONE   = 2'd0;
  localparam logic [1:0] PE_ISSUE_SCALAR = 2'd1;
  localparam logic [1:0] PE_ISSUE_FAST   = 2'd2;

  typedef struct packed {
    logic [4:0]  elements_per_beat;
    logic [31:0] expected_element_stride;
    logic [63:0] source_row_bytes;
  } fast_format_t;

  // 统一计算快速乘法通路每拍元素数及紧凑行跨度，避免控制器重复展开位宽分支。
  function automatic fast_format_t fast_format(
    input logic [1:0] dtype,
    input logic [31:0] length
  );
    fast_format_t format;
    format = '0;
    case (dtype)
      NPU_DTYPE_INT4: begin
        format.elements_per_beat = 5'd16;
        format.expected_element_stride = 32'd1;
        format.source_row_bytes = ({32'd0, length} + 64'd1) >> 1;
      end
      NPU_DTYPE_INT8: begin
        format.elements_per_beat = 5'd8;
        format.expected_element_stride = 32'd1;
        format.source_row_bytes = {32'd0, length};
      end
      NPU_DTYPE_INT16: begin
        format.elements_per_beat = 5'd4;
        format.expected_element_stride = 32'd2;
        format.source_row_bytes = {31'd0, length, 1'b0};
      end
      default: format = '0;
    endcase
    return format;
  endfunction

  function automatic logic opcode_uses_src1(input logic [7:0] opcode);
    case (opcode)
      NPU_VECTOR_ADD, NPU_VECTOR_SUB, NPU_VECTOR_MUL, NPU_VECTOR_MAX,
      NPU_VECTOR_MIN, NPU_VECTOR_CMP, NPU_VECTOR_SELECT, NPU_VECTOR_FMA:
        return 1'b1;
      default: return 1'b0;
    endcase
  endfunction

  function automatic logic opcode_uses_src2(input logic [7:0] opcode);
    return opcode == NPU_VECTOR_FMA;
  endfunction

  function automatic logic opcode_known(input logic [7:0] opcode);
    return opcode >= NPU_VECTOR_ADD && opcode <= NPU_VECTOR_RELU;
  endfunction

  // Descriptor 的格式检查只依赖输入字段；与控制状态无关，集中定义为纯函数。
  function automatic logic descriptor_bad(input logic [2047:0] desc);
    return desc[31:0] != {16'd192, 8'h03, 8'h01} ||
           |desc[16'h38 * 8 + 8 +: 2] ||
           |desc[479:465] ||
           |desc[16'h4c * 8 + 31 -: 28] ||
           |desc[16'h78 * 8 + 7 -: 2] ||
           |desc[16'h79 * 8 + 7 -: 5] ||
           desc[16'h79 * 8 +: 3] > 3'd5 ||
           |desc[16'h7a * 8 + 7 -: 6] ||
           desc[16'h7a * 8 +: 2] > 2'd2 ||
           |desc[16'h7b * 8 + 7 -: 7] ||
           |desc[16'h7c * 8 +: 32] ||
           // ABI 中未分配位保持忽略；常量门控用于明确表达该兼容行为。
           ((|{desc[2047:1216], desc[1215:1152], desc[1151:1024], desc[984],
               desc[965:640], desc[611:480], desc[464:458],
               desc[455:32]}) && 1'b0);
  endfunction

  function automatic logic descriptor_base_high_error(
    input logic [7:0] opcode,
    input logic [2047:0] desc
  );
    return |desc[127:84] ||
           |desc[319:276] ||
           (opcode_uses_src1(opcode) && !desc[16'h4c * 8 + 2] &&
            |desc[191:148]) ||
           (opcode_uses_src2(opcode) && !desc[16'h4c * 8 + 3] &&
            |desc[255:212]) ||
           (desc[16'h4c * 8] && |desc[383:340]) ||
           // 地址字段之外的位不属于高位地址检查，保留其 ABI 忽略语义。
           ((|{desc[2047:612], desc[611:610], desc[609], desc[608],
               desc[607:384], desc[339:320], desc[275:256],
               desc[211:192], desc[147:128], desc[83:0]}) && 1'b0);
  endfunction

  function automatic logic element_crosses_beat(
    input logic [2:0] byte_lane,
    input logic [1:0] dtype
  );
    return ((dtype == NPU_DTYPE_INT32) && (byte_lane > 3'd4)) ||
           ((dtype == NPU_DTYPE_INT16) && (byte_lane > 3'd6));
  endfunction
endpackage
