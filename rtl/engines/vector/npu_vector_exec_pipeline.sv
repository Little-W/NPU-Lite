module npu_vector_exec_pipeline (
  input  logic                 clk_i,
  input  logic                 reset_n,
  input  logic                 issue_valid_i,
  input  logic [7:0]           opcode_i,
  input  logic [1:0]           dst_dtype_i,
  input  logic [2:0]           compare_mode_i,
  input  logic [1:0]           overflow_mode_i,
  input  logic                 mask_value_i,
  input  logic signed [31:0]   scalar0_i,
  input  logic signed [31:0]   scalar1_i,
  input  logic signed [31:0]   src0_i,
  input  logic signed [31:0]   src1_i,
  output logic                 result_valid_o,
  output logic signed [31:0]   result_o,
  output logic                 fault_o
);

  import npu_engine_pkg::*;

  logic                 stage0_valid_q;
  logic [7:0]           stage0_opcode_q;
  logic [1:0]           stage0_dst_dtype_q;
  logic [2:0]           stage0_compare_mode_q;
  logic [1:0]           stage0_overflow_mode_q;
  logic                 stage0_mask_value_q;
  logic signed [31:0]   stage0_scalar0_q;
  logic signed [31:0]   stage0_scalar1_q;
  logic signed [31:0]   stage0_src0_q;
  logic signed [31:0]   stage0_src1_q;

  // One guard bit is sufficient for every non-multiply operation: adding or
  // subtracting two signed 32-bit inputs spans exactly the signed 33-bit
  // range.  Narrower dtypes reuse the same result and clamp comparators.
  logic signed [32:0]   arithmetic_s0;
  logic signed [32:0]   minimum_s0;
  logic signed [32:0]   maximum_s0;
  logic                 overflow_s0;
  logic signed [31:0]   result_s0;
  logic                 fault_s0;

  always_comb begin
    case (stage0_dst_dtype_q)
      NPU_DTYPE_INT4: begin
        minimum_s0 = -33'sd8;
        maximum_s0 = 33'sd7;
      end
      NPU_DTYPE_INT8: begin
        minimum_s0 = -33'sd128;
        maximum_s0 = 33'sd127;
      end
      NPU_DTYPE_INT16: begin
        minimum_s0 = -33'sd32768;
        maximum_s0 = 33'sd32767;
      end
      default: begin
        minimum_s0 = -33'sd2147483648;
        maximum_s0 = 33'sd2147483647;
      end
    endcase
    arithmetic_s0 = 33'sd0;

    case (stage0_opcode_q)
      NPU_VECTOR_ADD:
        arithmetic_s0 = {stage0_src0_q[31], stage0_src0_q} +
          {stage0_src1_q[31], stage0_src1_q};
      NPU_VECTOR_SUB:
        arithmetic_s0 = {stage0_src0_q[31], stage0_src0_q} -
          {stage0_src1_q[31], stage0_src1_q};
      NPU_VECTOR_MAX:
        arithmetic_s0 = stage0_src0_q > stage0_src1_q ?
          {stage0_src0_q[31], stage0_src0_q} :
          {stage0_src1_q[31], stage0_src1_q};
      NPU_VECTOR_MIN:
        arithmetic_s0 = stage0_src0_q < stage0_src1_q ?
          {stage0_src0_q[31], stage0_src0_q} :
          {stage0_src1_q[31], stage0_src1_q};
      NPU_VECTOR_CMP: begin
        case (stage0_compare_mode_q)
          3'd0: arithmetic_s0 =
            (stage0_src0_q == stage0_src1_q) ? 33'sd1 : 33'sd0;
          3'd1: arithmetic_s0 =
            (stage0_src0_q != stage0_src1_q) ? 33'sd1 : 33'sd0;
          3'd2: arithmetic_s0 =
            (stage0_src0_q < stage0_src1_q) ? 33'sd1 : 33'sd0;
          3'd3: arithmetic_s0 =
            (stage0_src0_q <= stage0_src1_q) ? 33'sd1 : 33'sd0;
          3'd4: arithmetic_s0 =
            (stage0_src0_q > stage0_src1_q) ? 33'sd1 : 33'sd0;
          default: arithmetic_s0 =
            (stage0_src0_q >= stage0_src1_q) ? 33'sd1 : 33'sd0;
        endcase
      end
      NPU_VECTOR_SELECT:
        arithmetic_s0 = stage0_mask_value_q ?
          {stage0_src1_q[31], stage0_src1_q} :
          {stage0_src0_q[31], stage0_src0_q};
      NPU_VECTOR_CLAMP: begin
        if (stage0_src0_q < stage0_scalar0_q)
          arithmetic_s0 = {stage0_scalar0_q[31], stage0_scalar0_q};
        else if (stage0_src0_q > stage0_scalar1_q)
          arithmetic_s0 = {stage0_scalar1_q[31], stage0_scalar1_q};
        else
          arithmetic_s0 = {stage0_src0_q[31], stage0_src0_q};
      end
      default:
        arithmetic_s0 = stage0_src0_q < 0 ? 33'sd0 :
          {stage0_src0_q[31], stage0_src0_q};
    endcase

    overflow_s0 = arithmetic_s0 < minimum_s0 ||
      arithmetic_s0 > maximum_s0;
    fault_s0 = overflow_s0 && stage0_overflow_mode_q == 2'd1;
    if (stage0_overflow_mode_q == 2'd2) begin
      case (stage0_dst_dtype_q)
        NPU_DTYPE_INT4:
          result_s0 = {{28{arithmetic_s0[3]}}, arithmetic_s0[3:0]};
        NPU_DTYPE_INT8:
          result_s0 = {{24{arithmetic_s0[7]}}, arithmetic_s0[7:0]};
        NPU_DTYPE_INT16:
          result_s0 = {{16{arithmetic_s0[15]}}, arithmetic_s0[15:0]};
        default:
          result_s0 = arithmetic_s0[31:0];
      endcase
    end
    else if (arithmetic_s0 < minimum_s0)
      result_s0 = minimum_s0[31:0];
    else if (arithmetic_s0 > maximum_s0)
      result_s0 = maximum_s0[31:0];
    else
      result_s0 = arithmetic_s0[31:0];
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      stage0_valid_q <= 1'b0;
      result_valid_o <= 1'b0;
      result_o <= 32'sd0;
      fault_o <= 1'b0;
    end else begin
      result_valid_o <= stage0_valid_q;
      if (stage0_valid_q) begin
        result_o <= result_s0;
        fault_o <= fault_s0;
      end else begin
        fault_o <= 1'b0;
      end

      stage0_valid_q <= issue_valid_i;
      if (issue_valid_i) begin
        stage0_opcode_q <= opcode_i;
        stage0_dst_dtype_q <= dst_dtype_i;
        stage0_compare_mode_q <= compare_mode_i;
        stage0_overflow_mode_q <= overflow_mode_i;
        stage0_mask_value_q <= mask_value_i;
        stage0_scalar0_q <= scalar0_i;
        stage0_scalar1_q <= scalar1_i;
        stage0_src0_q <= src0_i;
        stage0_src1_q <= src1_i;
      end
    end
  end

endmodule
