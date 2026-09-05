module npu_shared_mac_base_mul_stage (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          req_valid_i,
  input  logic [1:0]    dtype_a_i,
  input  logic [1:0]    dtype_b_i,
  input  logic [63:0]   operand_a_i,
  input  logic [63:0]   operand_b_i,
  output logic          product_valid_o,
  output logic [1:0]    product_dtype_a_o,
  output logic [1:0]    product_dtype_b_o,
  output logic [127:0]  base_products_o
);

  import npu_engine_pkg::*;

  logic [3:0] base_a [0:15];
  logic [3:0] base_b [0:15];
  logic base_a_signed [0:15];
  logic base_b_signed [0:15];
  logic [7:0] base_product [0:15];
  logic [7:0] byte_a [0:3];
  logic [7:0] byte_b [0:3];
  logic byte_a_signed [0:3];
  logic byte_b_signed [0:3];

  generate
    for (genvar base_index = 0;
         base_index < 16;
         base_index++) begin : g_base_multiplier
      npu_matrix_base_mul4 u_base_mul4 (
        .a_i(base_a[base_index]),
        .b_i(base_b[base_index]),
        .a_signed_i(base_a_signed[base_index]),
        .b_signed_i(base_b_signed[base_index]),
        .product_o(base_product[base_index])
      );
    end
  endgenerate

  always_comb begin : configure_multipliers
    for (integer index = 0; index < 16; index++) begin
      base_a[index] = 4'd0;
      base_b[index] = 4'd0;
      base_a_signed[index] = 1'b0;
      base_b_signed[index] = 1'b0;
    end
    for (integer byte_index = 0; byte_index < 4; byte_index++) begin
      byte_a[byte_index] = 8'd0;
      byte_b[byte_index] = 8'd0;
      byte_a_signed[byte_index] = 1'b0;
      byte_b_signed[byte_index] = 1'b0;
    end

    if (dtype_a_i == NPU_DTYPE_INT4 &&
        dtype_b_i == NPU_DTYPE_INT4) begin
      for (integer lane = 0; lane < 16; lane++) begin
        base_a[lane] = operand_a_i[lane * 4 +: 4];
        base_b[lane] = operand_b_i[lane * 4 +: 4];
        base_a_signed[lane] = 1'b1;
        base_b_signed[lane] = 1'b1;
      end
    end else begin
      if (dtype_a_i == NPU_DTYPE_INT8 &&
          dtype_b_i == NPU_DTYPE_INT8) begin
        for (integer product = 0; product < 4; product++) begin
          byte_a[product] = operand_a_i[product * 8 +: 8];
          byte_b[product] = operand_b_i[product * 8 +: 8];
          byte_a_signed[product] = 1'b1;
          byte_b_signed[product] = 1'b1;
        end
      end else if (dtype_a_i == NPU_DTYPE_INT16 &&
                   dtype_b_i == NPU_DTYPE_INT16) begin
        byte_a[0] = operand_a_i[7:0];
        byte_b[0] = operand_b_i[7:0];
        byte_a[1] = operand_a_i[7:0];
        byte_b[1] = operand_b_i[15:8];
        byte_a[2] = operand_a_i[15:8];
        byte_b[2] = operand_b_i[7:0];
        byte_a[3] = operand_a_i[15:8];
        byte_b[3] = operand_b_i[15:8];
        byte_b_signed[1] = 1'b1;
        byte_a_signed[2] = 1'b1;
        byte_a_signed[3] = 1'b1;
        byte_b_signed[3] = 1'b1;
      end

      for (integer product = 0; product < 4; product++) begin
        base_a[product * 4 + 0] = byte_a[product][3:0];
        base_b[product * 4 + 0] = byte_b[product][3:0];
        base_a[product * 4 + 1] = byte_a[product][3:0];
        base_b[product * 4 + 1] = byte_b[product][7:4];
        base_a[product * 4 + 2] = byte_a[product][7:4];
        base_b[product * 4 + 2] = byte_b[product][3:0];
        base_a[product * 4 + 3] = byte_a[product][7:4];
        base_b[product * 4 + 3] = byte_b[product][7:4];
        base_b_signed[product * 4 + 1] = byte_b_signed[product];
        base_a_signed[product * 4 + 2] = byte_a_signed[product];
        base_a_signed[product * 4 + 3] = byte_a_signed[product];
        base_b_signed[product * 4 + 3] = byte_b_signed[product];
      end
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      product_valid_o <= 1'b0;
    else
      product_valid_o <= req_valid_i &&
        ((dtype_a_i == NPU_DTYPE_INT4 &&
          dtype_b_i == NPU_DTYPE_INT4) ||
         (dtype_a_i == NPU_DTYPE_INT8 &&
          dtype_b_i == NPU_DTYPE_INT8) ||
         (dtype_a_i == NPU_DTYPE_INT16 &&
          dtype_b_i == NPU_DTYPE_INT16));
  end

  always_ff @(posedge clk_i) begin
    if (req_valid_i) begin
      product_dtype_a_o <= dtype_a_i;
      product_dtype_b_o <= dtype_b_i;
      for (integer product = 0; product < 16; product++)
        base_products_o[product * 8 +: 8] <= base_product[product];
    end
  end

endmodule
