module tb_npu_vector_packed_mul_model (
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

  logic signed [31:0] product_comb [0:15];
  logic signed [31:0] product_q [0:15];
  logic [1:0] dtype_q;
  logic [1:0] group_q;
  logic valid_q;
  logic request_supported;

  always_comb begin
    for (integer lane = 0; lane < 16; lane++)
      product_comb[lane] = 32'sd0;

    case (dtype_i)
      NPU_DTYPE_INT4: begin
        for (integer lane = 0; lane < 16; lane++)
          product_comb[lane] =
            $signed(src0_beat_i[lane * 4 +: 4]) *
            $signed(src1_beat_i[lane * 4 +: 4]);
      end

      NPU_DTYPE_INT8: begin
        for (integer lane = 0; lane < 8; lane++)
          product_comb[lane] =
            $signed(src0_beat_i[lane * 8 +: 8]) *
            $signed(src1_beat_i[lane * 8 +: 8]);
      end

      NPU_DTYPE_INT16: begin
        for (integer lane = 0; lane < 4; lane++)
          product_comb[lane] =
            $signed(src0_beat_i[lane * 16 +: 16]) *
            $signed(src1_beat_i[lane * 16 +: 16]);
      end

      default: begin end
    endcase
  end

  assign request_supported =
    group_i == 0 &&
    (dtype_i == NPU_DTYPE_INT4 ||
     dtype_i == NPU_DTYPE_INT8 ||
     dtype_i == NPU_DTYPE_INT16);

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      valid_q <= 1'b0;
    else
      valid_q <= req_valid_i && request_supported;
  end

  always_ff @(posedge clk_i) begin
    if (req_valid_i && request_supported) begin
      for (integer lane = 0; lane < 16; lane++)
        product_q[lane] <= product_comb[lane];
      dtype_q <= dtype_i;
      group_q <= group_i;
    end
  end

  always_comb begin
    rsp_valid_o = valid_q;
    rsp_dtype_o = dtype_q;
    rsp_group_o = group_q;
    rsp_products_o = 512'd0;
    case (dtype_q)
      NPU_DTYPE_INT4: begin
        rsp_count_o = 5'd16;
        for (integer lane = 0; lane < 16; lane++)
          rsp_products_o[lane * 32 +: 32] = product_q[lane];
      end
      NPU_DTYPE_INT8: begin
        rsp_count_o = 5'd8;
        for (integer lane = 0; lane < 8; lane++)
          rsp_products_o[lane * 32 +: 32] = product_q[lane];
      end
      NPU_DTYPE_INT16: begin
        rsp_count_o = 5'd4;
        for (integer lane = 0; lane < 4; lane++)
          rsp_products_o[lane * 32 +: 32] = product_q[lane];
      end
      default: rsp_count_o = 5'd0;
    endcase
  end

endmodule
