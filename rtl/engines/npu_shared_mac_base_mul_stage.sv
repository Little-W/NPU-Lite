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
  output logic [127:0] base_products_o
);

  import npu_engine_pkg::*;

  logic [3:0] base_a [0:15];
  logic [3:0] base_b [0:15];
  logic       base_a_signed [0:15];
  logic       base_b_signed [0:15];
  logic [7:0] base_product [0:15];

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

  /*
   * The input digits select how the same sixteen 4x4 multipliers are
   * assigned to INT16, INT8, INT4, or mixed INT8/INT4 requests.
   */
  always_comb begin : configure_multipliers
    integer lane;
    integer a_digit;
    integer b_digit;
    logic [3:0] physical_index;

    for (integer clear_index = 0;
         clear_index < 16;
         clear_index++) begin
      base_a[clear_index] = 4'd0;
      base_b[clear_index] = 4'd0;
      base_a_signed[clear_index] = 1'b0;
      base_b_signed[clear_index] = 1'b0;
    end
    physical_index = 4'd0;

    case ({dtype_a_i, dtype_b_i})
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        for (lane = 0; lane < 16; lane++) begin
          base_a[lane] = operand_a_i[lane * 4 +: 4];
          base_b[lane] = operand_b_i[lane * 4 +: 4];
          base_a_signed[lane] = 1'b1;
          base_b_signed[lane] = 1'b1;
        end
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        for (lane = 0; lane < 4; lane++) begin
          for (a_digit = 0; a_digit < 2; a_digit++) begin
            for (b_digit = 0; b_digit < 2; b_digit++) begin
              physical_index =
                4'(lane * 4 + a_digit * 2 + b_digit);
              base_a[physical_index] =
                operand_a_i[lane * 8 + a_digit * 4 +: 4];
              base_b[physical_index] =
                operand_b_i[lane * 8 + b_digit * 4 +: 4];
              base_a_signed[physical_index] = a_digit == 1;
              base_b_signed[physical_index] = b_digit == 1;
            end
          end
        end
      end

      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        for (a_digit = 0; a_digit < 4; a_digit++) begin
          for (b_digit = 0; b_digit < 4; b_digit++) begin
            physical_index = 4'(a_digit * 4 + b_digit);
            base_a[physical_index] =
              operand_a_i[a_digit * 4 +: 4];
            base_b[physical_index] =
              operand_b_i[b_digit * 4 +: 4];
            base_a_signed[physical_index] = a_digit == 3;
            base_b_signed[physical_index] = b_digit == 3;
          end
        end
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4}: begin
        for (lane = 0; lane < 8; lane++) begin
          for (a_digit = 0; a_digit < 2; a_digit++) begin
            physical_index = 4'(lane * 2 + a_digit);
            base_a[physical_index] =
              operand_a_i[lane * 8 + a_digit * 4 +: 4];
            base_b[physical_index] =
              operand_b_i[lane * 4 +: 4];
            base_a_signed[physical_index] = a_digit == 1;
            base_b_signed[physical_index] = 1'b1;
          end
        end
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        for (lane = 0; lane < 8; lane++) begin
          for (b_digit = 0; b_digit < 2; b_digit++) begin
            physical_index = 4'(lane * 2 + b_digit);
            base_a[physical_index] =
              operand_a_i[lane * 4 +: 4];
            base_b[physical_index] =
              operand_b_i[lane * 8 + b_digit * 4 +: 4];
            base_a_signed[physical_index] = 1'b1;
            base_b_signed[physical_index] = b_digit == 1;
          end
        end
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      product_valid_o <= 1'b0;
    else
      product_valid_o <= req_valid_i;
  end

  always_ff @(posedge clk_i) begin
    if (req_valid_i) begin
      product_dtype_a_o <= dtype_a_i;
      product_dtype_b_o <= dtype_b_i;
      for (integer product = 0; product < 16; product++)
        base_products_o[product * 8 +: 8] <=
          base_product[product];
    end
  end

endmodule
