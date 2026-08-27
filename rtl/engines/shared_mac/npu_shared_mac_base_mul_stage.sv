module npu_shared_mac_base_mul_stage (
  input  logic         clk_i,
  input  logic         reset_n,
  input  logic         req_valid_i,
  input  logic [1:0]   dtype_a_i,
  input  logic [1:0]   dtype_b_i,
  input  logic [63:0]  operand_a_i,
  input  logic [63:0]  operand_b_i,
  output logic         product_valid_o,
  output logic [1:0]   product_dtype_a_o,
  output logic [1:0]   product_dtype_b_o,
  output logic [63:0]  base_products_o
);

  import npu_engine_pkg::*;

  logic [7:0] base_a [0:3];
  logic [7:0] base_b [0:3];
  logic base_a_signed [0:3];
  logic base_b_signed [0:3];
  logic [15:0] base_product [0:3];

  generate
    for (genvar base_index = 0; base_index < 4; base_index++) begin : g_base_multiplier
      npu_matrix_base_mul8 u_base_mul8 (
        .a_i(base_a[base_index]),
        .b_i(base_b[base_index]),
        .a_signed_i(base_a_signed[base_index]),
        .b_signed_i(base_b_signed[base_index]),
        .product_o(base_product[base_index])
      );
    end
  endgenerate

  always_comb begin : configure_multipliers
    for (integer index = 0; index < 4; index++) begin
      base_a[index] = 8'd0;
      base_b[index] = 8'd0;
      base_a_signed[index] = 1'b0;
      base_b_signed[index] = 1'b0;
    end

    case ({dtype_a_i, dtype_b_i})
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        for (integer lane = 0; lane < 4; lane++) begin
          base_a[lane] = operand_a_i[lane * 8 +: 8];
          base_b[lane] = operand_b_i[lane * 8 +: 8];
          base_a_signed[lane] = 1'b1;
          base_b_signed[lane] = 1'b1;
        end
      end

      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        base_a[0] = operand_a_i[7:0];
        base_b[0] = operand_b_i[7:0];
        base_a[1] = operand_a_i[7:0];
        base_b[1] = operand_b_i[15:8];
        base_a[2] = operand_a_i[15:8];
        base_b[2] = operand_b_i[7:0];
        base_a[3] = operand_a_i[15:8];
        base_b[3] = operand_b_i[15:8];
        base_b_signed[1] = 1'b1;
        base_a_signed[2] = 1'b1;
        base_a_signed[3] = 1'b1;
        base_b_signed[3] = 1'b1;
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      product_valid_o <= 1'b0;
    else
      product_valid_o <= req_valid_i &&
        ((dtype_a_i == NPU_DTYPE_INT8 && dtype_b_i == NPU_DTYPE_INT8) ||
         (dtype_a_i == NPU_DTYPE_INT16 && dtype_b_i == NPU_DTYPE_INT16));
  end

  always_ff @(posedge clk_i) begin
    if (req_valid_i) begin
      product_dtype_a_o <= dtype_a_i;
      product_dtype_b_o <= dtype_b_i;
      for (integer product = 0; product < 4; product++)
        base_products_o[product * 16 +: 16] <= base_product[product];
    end
  end

endmodule
