module npu_vector_packed_mul (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          req_valid_i,
  input  logic [1:0]    dtype_i,
  input  logic [1:0]    group_i,
  input  logic [63:0]   src0_beat_i,
  input  logic [63:0]   src1_beat_i,

  output logic          rsp_valid_o,
  output logic [1:0]    rsp_dtype_o,
  output logic [1:0]    rsp_group_o,
  output logic [4:0]    rsp_count_o,
  output logic [511:0]  rsp_products_o
);

  import npu_engine_pkg::*;

  logic signed [15:0] mul_a [0:3];
  logic signed [15:0] mul_b [0:3];
  (* use_dsp = "yes" *) logic signed [31:0] product [0:3];
  logic signed [31:0] product_q [0:3];
  logic [1:0] dtype_q;
  logic [1:0] group_q;
  logic valid_q;
  logic request_supported;

  always_comb begin
    for (integer lane = 0; lane < 4; lane++) begin
      mul_a[lane] = 16'sd0;
      mul_b[lane] = 16'sd0;
    end

    case (dtype_i)
      NPU_DTYPE_INT8: begin
        case (group_i)
          2'd0: begin
            for (integer lane = 0; lane < 4; lane++) begin
              mul_a[lane] = $signed({
                {8{src0_beat_i[lane * 8 + 7]}},
                src0_beat_i[lane * 8 +: 8]
              });
              mul_b[lane] = $signed({
                {8{src1_beat_i[lane * 8 + 7]}},
                src1_beat_i[lane * 8 +: 8]
              });
            end
          end
          2'd1: begin
            for (integer lane = 0; lane < 4; lane++) begin
              mul_a[lane] = $signed({
                {8{src0_beat_i[32 + lane * 8 + 7]}},
                src0_beat_i[32 + lane * 8 +: 8]
              });
              mul_b[lane] = $signed({
                {8{src1_beat_i[32 + lane * 8 + 7]}},
                src1_beat_i[32 + lane * 8 +: 8]
              });
            end
          end
          default: begin end
        endcase
      end

      NPU_DTYPE_INT16: begin
        case (group_i)
          2'd0: begin
            mul_a[0] = $signed(src0_beat_i[15:0]);
            mul_b[0] = $signed(src1_beat_i[15:0]);
          end
          2'd1: begin
            mul_a[0] = $signed(src0_beat_i[31:16]);
            mul_b[0] = $signed(src1_beat_i[31:16]);
          end
          2'd2: begin
            mul_a[0] = $signed(src0_beat_i[47:32]);
            mul_b[0] = $signed(src1_beat_i[47:32]);
          end
          default: begin
            mul_a[0] = $signed(src0_beat_i[63:48]);
            mul_b[0] = $signed(src1_beat_i[63:48]);
          end
        endcase
      end
      default: begin end
    endcase
  end

  generate
    for (genvar lane = 0; lane < 4; lane++) begin : gen_product
      always_comb product[lane] = mul_a[lane] * mul_b[lane];
    end
  endgenerate

  assign request_supported =
    (dtype_i == NPU_DTYPE_INT8 && group_i < 2) ||
    dtype_i == NPU_DTYPE_INT16;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      valid_q <= 1'b0;
    else
      valid_q <= req_valid_i && request_supported;
  end

  always_ff @(posedge clk_i) begin
    if (req_valid_i && request_supported) begin
      for (integer lane = 0; lane < 4; lane++)
        product_q[lane] <= product[lane];
      dtype_q <= dtype_i;
      group_q <= group_i;
    end
  end

  always_comb begin
    rsp_valid_o = valid_q;
    rsp_dtype_o = dtype_q;
    rsp_group_o = group_q;
    rsp_products_o = 512'd0;
    if (dtype_q == NPU_DTYPE_INT8) begin
      rsp_count_o = 5'd4;
      for (integer lane = 0; lane < 4; lane++)
        rsp_products_o[lane * 32 +: 32] = product_q[lane];
    end else if (dtype_q == NPU_DTYPE_INT16) begin
      rsp_count_o = 5'd1;
      rsp_products_o[31:0] = product_q[0];
    end else begin
      rsp_count_o = 5'd0;
    end
  end

endmodule
