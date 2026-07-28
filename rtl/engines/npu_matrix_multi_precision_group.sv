module npu_matrix_multi_precision_group (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          req_valid_i,
  input  logic [1:0]    dtype_i,
  input  logic [63:0]   operand_a_i,
  input  logic [63:0]   operand_b_i,

  output logic          rsp_valid_o,
  output logic [1:0]    rsp_dtype_o,
  output logic [4:0]    rsp_logical_product_count_o,
  output logic [2:0]    rsp_result_lane_count_o,
  output logic [63:0]   rsp_contribution_o,
  output logic [31:0]   rsp_result_o
);

  import npu_engine_pkg::*;

  logic [3:0] base_a [0:15];
  logic [3:0] base_b [0:15];
  logic base_a_signed [0:15];
  logic base_b_signed [0:15];
  logic [7:0] base_product [0:15];

  logic [7:0] product_q [0:15];
  logic [1:0] product_dtype_q;
  logic product_valid_q;

  logic signed [39:0] logical_product_comb [0:15];
  logic signed [39:0] logical_product_q [0:15];
  logic [1:0] logical_dtype_q;
  logic logical_valid_q;

  logic [63:0] contribution_comb;
  logic [31:0] result_comb;
  logic [4:0] logical_count_comb;
  logic [2:0] result_lane_count_comb;

  function automatic logic signed [39:0] extend_base_product(
    input logic [7:0] product,
    input logic product_is_signed
  );
    if (product_is_signed)
      return $signed({{32{product[7]}}, product});
    return $signed({32'd0, product});
  endfunction

  function automatic logic signed [39:0] shifted_base_product(
    input logic [7:0] product,
    input logic product_is_signed,
    input integer shift_bits
  );
    return
      extend_base_product(product, product_is_signed) << shift_bits;
  endfunction

  genvar base_index;
  generate
    for (base_index = 0; base_index < 16; base_index++) begin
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
   * The same sixteen 4x4 multipliers implement:
   *   INT16: one 16x16 logical product;
   *   INT8 : four 8x8 logical products;
   *   INT4 : sixteen 4x4 logical products.
   */
  integer configure_index;
  always_comb begin : configure_multipliers
    integer logical_lane;
    integer a_digit;
    integer b_digit;
    logic [3:0] physical_index;

    for (
      configure_index = 0;
      configure_index < 16;
      configure_index++
    ) begin
      base_a[configure_index] = 4'd0;
      base_b[configure_index] = 4'd0;
      base_a_signed[configure_index] = 1'b0;
      base_b_signed[configure_index] = 1'b0;
    end

    case (dtype_i)
      NPU_DTYPE_INT4: begin
        for (logical_lane = 0; logical_lane < 16; logical_lane++) begin
          base_a[logical_lane] =
            operand_a_i[logical_lane * 4 +: 4];
          base_b[logical_lane] =
            operand_b_i[logical_lane * 4 +: 4];
          base_a_signed[logical_lane] = 1'b1;
          base_b_signed[logical_lane] = 1'b1;
        end
      end

      NPU_DTYPE_INT8: begin
        for (logical_lane = 0; logical_lane < 4; logical_lane++) begin
          for (a_digit = 0; a_digit < 2; a_digit++) begin
            for (b_digit = 0; b_digit < 2; b_digit++) begin
              physical_index =
                4'(
                  logical_lane * 4 + a_digit * 2 + b_digit
                );
              base_a[physical_index] =
                operand_a_i[
                  logical_lane * 8 + a_digit * 4 +: 4
                ];
              base_b[physical_index] =
                operand_b_i[
                  logical_lane * 8 + b_digit * 4 +: 4
                ];
              base_a_signed[physical_index] = a_digit == 1;
              base_b_signed[physical_index] = b_digit == 1;
            end
          end
        end
      end

      default: begin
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
    endcase
  end

  integer reassemble_lane;
  integer reassemble_base;
  always_comb begin : reassemble_products
    integer reassemble_a_digit;

    for (
      reassemble_lane = 0;
      reassemble_lane < 16;
      reassemble_lane++
    )
      logical_product_comb[reassemble_lane] = 40'sd0;

    case (product_dtype_q)
      NPU_DTYPE_INT4: begin
        for (reassemble_lane = 0;
             reassemble_lane < 16;
             reassemble_lane++)
          logical_product_comb[reassemble_lane] =
            extend_base_product(product_q[reassemble_lane], 1'b1);
      end

      NPU_DTYPE_INT8: begin
        for (reassemble_lane = 0;
             reassemble_lane < 4;
             reassemble_lane++) begin
          reassemble_base = reassemble_lane * 4;
          logical_product_comb[reassemble_lane] =
            (
              shifted_base_product(
                product_q[reassemble_base], 1'b0, 0
              ) +
              shifted_base_product(
                product_q[reassemble_base + 1], 1'b1, 4
              )
            ) +
            (
              shifted_base_product(
                product_q[reassemble_base + 2], 1'b1, 4
              ) +
              shifted_base_product(
                product_q[reassemble_base + 3], 1'b1, 8
              )
            );
        end
      end

      default: begin
        for (
          reassemble_a_digit = 0;
          reassemble_a_digit < 4;
          reassemble_a_digit++
        ) begin
          reassemble_base = reassemble_a_digit * 4;
          logical_product_comb[reassemble_a_digit] =
            (
              shifted_base_product(
                product_q[reassemble_base],
                reassemble_a_digit == 3,
                4 * reassemble_a_digit
              ) +
              shifted_base_product(
                product_q[reassemble_base + 1],
                reassemble_a_digit == 3,
                4 * (reassemble_a_digit + 1)
              )
            ) +
            (
              shifted_base_product(
                product_q[reassemble_base + 2],
                reassemble_a_digit == 3,
                4 * (reassemble_a_digit + 2)
              ) +
              shifted_base_product(
                product_q[reassemble_base + 3],
                1'b1,
                4 * (reassemble_a_digit + 3)
              )
            );
        end
      end
    endcase
  end

  always_comb begin
    logic signed [63:0] int16_product;
    logic signed [31:0] int8_lane0;
    logic signed [31:0] int8_lane1;
    logic signed [15:0] int4_lane [0:3];

    contribution_comb = 64'd0;
    result_comb = 32'd0;
    logical_count_comb = 5'd1;
    result_lane_count_comb = 3'd1;
    int16_product =
      {{24{logical_product_q[0][39]}}, logical_product_q[0]} +
      {{24{logical_product_q[1][39]}}, logical_product_q[1]} +
      {{24{logical_product_q[2][39]}}, logical_product_q[2]} +
      {{24{logical_product_q[3][39]}}, logical_product_q[3]};
    int8_lane0 =
      $signed(logical_product_q[0][31:0]) +
      $signed(logical_product_q[1][31:0]);
    int8_lane1 =
      $signed(logical_product_q[2][31:0]) +
      $signed(logical_product_q[3][31:0]);
    for (integer lane = 0; lane < 4; lane++)
      int4_lane[lane] =
        $signed(logical_product_q[lane * 4][15:0]) +
        $signed(logical_product_q[lane * 4 + 1][15:0]) +
        $signed(logical_product_q[lane * 4 + 2][15:0]) +
        $signed(logical_product_q[lane * 4 + 3][15:0]);

    case (logical_dtype_q)
      NPU_DTYPE_INT4: begin
        logical_count_comb = 5'd16;
        result_lane_count_comb = 3'd4;
        for (integer lane = 0; lane < 4; lane++) begin
          contribution_comb[lane * 16 +: 16] = int4_lane[lane];
          result_comb[lane * 8 +: 8] = int4_lane[lane][7:0];
        end
      end

      NPU_DTYPE_INT8: begin
        logical_count_comb = 5'd4;
        result_lane_count_comb = 3'd2;
        contribution_comb = {int8_lane1, int8_lane0};
        result_comb = {
          int8_lane1[15:0],
          int8_lane0[15:0]
        };
      end

      default: begin
        logical_count_comb = 5'd1;
        result_lane_count_comb = 3'd1;
        contribution_comb = int16_product;
        result_comb = int16_product[31:0];
      end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      product_valid_q <= 1'b0;
      logical_valid_q <= 1'b0;
      rsp_valid_o <= 1'b0;
    end else begin
      product_valid_q <= req_valid_i;
      logical_valid_q <= product_valid_q;
      rsp_valid_o <= logical_valid_q;

      if (req_valid_i) begin
        for (integer product = 0; product < 16; product++)
          product_q[product] <= base_product[product];
        product_dtype_q <= dtype_i;
      end

      if (product_valid_q) begin
        for (integer product = 0; product < 16; product++)
          logical_product_q[product] <=
            logical_product_comb[product];
        logical_dtype_q <= product_dtype_q;
      end

      if (logical_valid_q) begin
        rsp_dtype_o <= logical_dtype_q;
        rsp_logical_product_count_o <= logical_count_comb;
        rsp_result_lane_count_o <= result_lane_count_comb;
        rsp_contribution_o <= contribution_comb;
        rsp_result_o <= result_comb;
      end
    end
  end

endmodule
