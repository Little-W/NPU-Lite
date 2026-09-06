/*
 * Thirty-two-lane elementwise ALU used by the unified Matrix/elementwise
 * stream front end. Operands are packed at bit zero in element order.
 */
module npu_stream_elementwise_alu #(
  parameter int unsigned MATRIX_ROWS = 16,
  parameter int unsigned TOKEN_W = MATRIX_ROWS * 64,
  parameter int unsigned SIMD_LANES = MATRIX_ROWS * 2
) (
  input  logic [7:0]    opcode_i,
  input  logic [1:0]    src_dtype_i,
  input  logic [1:0]    dst_dtype_i,
  input  logic [2:0]    compare_mode_i,
  input  logic [1:0]    overflow_mode_i,
  input  logic signed [31:0] scalar0_i,
  input  logic signed [31:0] scalar1_i,
  input  logic [TOKEN_W-1:0] src0_i,
  input  logic [TOKEN_W-1:0] src1_i,
  input  logic [SIMD_LANES-1:0] predicate_i,
  input  logic [5:0]    element_count_i,
  output logic [TOKEN_W-1:0] result_o,
  output logic          overflow_fault_o
);
  import npu_engine_pkg::*;

  logic signed [31:0] src0_lane [0:SIMD_LANES-1];
  logic signed [31:0] src1_lane [0:SIMD_LANES-1];
  logic signed [32:0] arithmetic_lane [0:SIMD_LANES-1];
  logic signed [31:0] result_lane [0:SIMD_LANES-1];
  logic signed [32:0] minimum_value;
  logic signed [32:0] maximum_value;

  always_comb begin
    case (dst_dtype_i)
      NPU_DTYPE_INT4: begin
        minimum_value = -33'sd8;
        maximum_value = 33'sd7;
      end
      NPU_DTYPE_INT8: begin
        minimum_value = -33'sd128;
        maximum_value = 33'sd127;
      end
      NPU_DTYPE_INT16: begin
        minimum_value = -33'sd32768;
        maximum_value = 33'sd32767;
      end
      default: begin
        minimum_value = -33'sd2147483648;
        maximum_value = 33'sd2147483647;
      end
    endcase

    result_o = '0;
    overflow_fault_o = 1'b0;
    for (integer lane = 0; lane < SIMD_LANES; lane = lane + 1) begin
      src0_lane[lane] = 32'sd0;
      src1_lane[lane] = 32'sd0;
      case (src_dtype_i)
        NPU_DTYPE_INT4: begin
          src0_lane[lane] = $signed({
            {28{src0_i[lane * 4 + 3]}}, src0_i[lane * 4 +: 4]
          });
          src1_lane[lane] = $signed({
            {28{src1_i[lane * 4 + 3]}}, src1_i[lane * 4 +: 4]
          });
        end
        NPU_DTYPE_INT8: begin
          src0_lane[lane] = $signed({
            {24{src0_i[lane * 8 + 7]}}, src0_i[lane * 8 +: 8]
          });
          src1_lane[lane] = $signed({
            {24{src1_i[lane * 8 + 7]}}, src1_i[lane * 8 +: 8]
          });
        end
        NPU_DTYPE_INT16: begin
          src0_lane[lane] = $signed({
            {16{src0_i[lane * 16 + 15]}}, src0_i[lane * 16 +: 16]
          });
          src1_lane[lane] = $signed({
            {16{src1_i[lane * 16 + 15]}}, src1_i[lane * 16 +: 16]
          });
        end
        default: begin
          src0_lane[lane] = $signed(src0_i[lane * 32 +: 32]);
          src1_lane[lane] = $signed(src1_i[lane * 32 +: 32]);
        end
      endcase

      arithmetic_lane[lane] = 33'sd0;
      case (opcode_i)
        NPU_VECTOR_ADD:
          arithmetic_lane[lane] =
            {src0_lane[lane][31], src0_lane[lane]} +
            {src1_lane[lane][31], src1_lane[lane]};
        NPU_VECTOR_SUB:
          arithmetic_lane[lane] =
            {src0_lane[lane][31], src0_lane[lane]} -
            {src1_lane[lane][31], src1_lane[lane]};
        NPU_VECTOR_MAX:
          arithmetic_lane[lane] = src0_lane[lane] > src1_lane[lane] ?
            {src0_lane[lane][31], src0_lane[lane]} :
            {src1_lane[lane][31], src1_lane[lane]};
        NPU_VECTOR_MIN:
          arithmetic_lane[lane] = src0_lane[lane] < src1_lane[lane] ?
            {src0_lane[lane][31], src0_lane[lane]} :
            {src1_lane[lane][31], src1_lane[lane]};
        NPU_VECTOR_CMP: begin
          case (compare_mode_i)
            3'd0: arithmetic_lane[lane] =
              src0_lane[lane] == src1_lane[lane] ? 33'd1 : 33'd0;
            3'd1: arithmetic_lane[lane] =
              src0_lane[lane] != src1_lane[lane] ? 33'd1 : 33'd0;
            3'd2: arithmetic_lane[lane] =
              src0_lane[lane] < src1_lane[lane] ? 33'd1 : 33'd0;
            3'd3: arithmetic_lane[lane] =
              src0_lane[lane] <= src1_lane[lane] ? 33'd1 : 33'd0;
            3'd4: arithmetic_lane[lane] =
              src0_lane[lane] > src1_lane[lane] ? 33'd1 : 33'd0;
            default: arithmetic_lane[lane] =
              src0_lane[lane] >= src1_lane[lane] ? 33'd1 : 33'd0;
          endcase
        end
        NPU_VECTOR_SELECT:
          arithmetic_lane[lane] = predicate_i[lane] ?
            {src1_lane[lane][31], src1_lane[lane]} :
            {src0_lane[lane][31], src0_lane[lane]};
        NPU_VECTOR_CLAMP: begin
          if (src0_lane[lane] < scalar0_i)
            arithmetic_lane[lane] = {scalar0_i[31], scalar0_i};
          else if (src0_lane[lane] > scalar1_i)
            arithmetic_lane[lane] = {scalar1_i[31], scalar1_i};
          else
            arithmetic_lane[lane] =
              {src0_lane[lane][31], src0_lane[lane]};
        end
        NPU_VECTOR_RELU:
          arithmetic_lane[lane] = src0_lane[lane] < 0 ? 33'sd0 :
            {src0_lane[lane][31], src0_lane[lane]};
        default: arithmetic_lane[lane] = 33'sd0;
      endcase

      if (overflow_mode_i == 2'd2) begin
        case (dst_dtype_i)
          NPU_DTYPE_INT4: result_lane[lane] = {
            {28{arithmetic_lane[lane][3]}}, arithmetic_lane[lane][3:0]
          };
          NPU_DTYPE_INT8: result_lane[lane] = {
            {24{arithmetic_lane[lane][7]}}, arithmetic_lane[lane][7:0]
          };
          NPU_DTYPE_INT16: result_lane[lane] = {
            {16{arithmetic_lane[lane][15]}}, arithmetic_lane[lane][15:0]
          };
          default: result_lane[lane] = arithmetic_lane[lane][31:0];
        endcase
      end else if (arithmetic_lane[lane] < minimum_value) begin
        result_lane[lane] = minimum_value[31:0];
      end else if (arithmetic_lane[lane] > maximum_value) begin
        result_lane[lane] = maximum_value[31:0];
      end else begin
        result_lane[lane] = arithmetic_lane[lane][31:0];
      end

      if (lane < element_count_i) begin
        if (overflow_mode_i == 2'd1 &&
            (arithmetic_lane[lane] < minimum_value ||
             arithmetic_lane[lane] > maximum_value))
          overflow_fault_o = 1'b1;
        case (dst_dtype_i)
          NPU_DTYPE_INT4:
            result_o[lane * 4 +: 4] = result_lane[lane][3:0];
          NPU_DTYPE_INT8:
            result_o[lane * 8 +: 8] = result_lane[lane][7:0];
          NPU_DTYPE_INT16:
            result_o[lane * 16 +: 16] = result_lane[lane][15:0];
          default:
            result_o[lane * 32 +: 32] = result_lane[lane];
        endcase
      end
    end
  end

  initial begin
    if (TOKEN_W != MATRIX_ROWS * 64 || SIMD_LANES != MATRIX_ROWS * 2)
      $fatal(1, "stream ALU width must track MATRIX_ROWS");
  end
endmodule
