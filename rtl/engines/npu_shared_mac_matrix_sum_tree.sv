module npu_shared_mac_matrix_sum_tree #(
  parameter int unsigned VECTOR_PRODUCT_LIMIT = 16,
  localparam int unsigned ACTIVE_PRODUCT_W =
    (VECTOR_PRODUCT_LIMIT == 0) ? 32 :
    (VECTOR_PRODUCT_LIMIT > 16) ? 512 :
    VECTOR_PRODUCT_LIMIT * 32
) (
  input  logic         clk_i,
  input  logic         reset_n,

  input  logic         result_valid_i,
  input  logic [1:0]   dtype_a_i,
  input  logic [1:0]   dtype_b_i,
  input  logic [127:0] base_products_i,

  output logic [2:0]   dot_lane_count_o,
  output logic [63:0]  dot_contribution_o,
  output logic [ACTIVE_PRODUCT_W-1:0] vector_products_comb_o
);

  import npu_engine_pkg::*;

  localparam integer INT8_VECTOR_PRODUCT_COUNT =
    (VECTOR_PRODUCT_LIMIT < 4) ? VECTOR_PRODUCT_LIMIT : 4;
  localparam integer INT4_VECTOR_PRODUCT_COUNT =
    (VECTOR_PRODUCT_LIMIT < 16) ? VECTOR_PRODUCT_LIMIT : 16;
  localparam integer MIXED_VECTOR_PRODUCT_COUNT =
    (VECTOR_PRODUCT_LIMIT < 8) ? VECTOR_PRODUCT_LIMIT : 8;

  logic signed [7:0]  int4_product [0:15];
  logic signed [15:0] int8_product [0:3];
  logic signed [31:0] int16_row_product [0:3];
  logic signed [11:0] mixed_product [0:7];

  logic signed [31:0] int16_row_pair_lo_comb;
  logic signed [31:0] int16_row_pair_hi_comb;
  logic signed [31:0] int16_product_comb;

  logic signed [16:0] int8_dot_comb [0:1];
  logic signed [8:0]  int4_dot_pair_comb [0:7];
  logic signed [9:0]  int4_dot_comb [0:3];
  logic signed [12:0] mixed_dot_pair_comb [0:3];
  logic signed [13:0] mixed_dot_quad_comb [0:1];

  logic [2:0]  dot_lane_count_comb;
  logic [63:0] dot_contribution_comb;

  /*
   * The previous pipeline stage has already composed the base-multiplier
   * digits into a type-dependent 128-bit payload.  This stage only performs
   * balanced additions and fixed sign extension.
   */
  generate
    for (genvar lane = 0; lane < 16; lane++) begin : g_int4_product
      assign int4_product[lane] =
        base_products_i[lane * 8 +: 8];
    end

    for (genvar lane = 0; lane < 4; lane++) begin : g_int8_product
      assign int8_product[lane] =
        base_products_i[lane * 16 +: 16];
      assign int16_row_product[lane] =
        base_products_i[lane * 32 +: 32];
    end

    for (genvar lane = 0; lane < 8; lane++) begin : g_mixed_product
      assign mixed_product[lane] =
        base_products_i[lane * 12 +: 12];
    end

    for (genvar lane = 0; lane < 2; lane++) begin : g_int8_dot
      assign int8_dot_comb[lane] =
        {int8_product[lane * 2 + 0][15],
         int8_product[lane * 2 + 0]} +
        {int8_product[lane * 2 + 1][15],
         int8_product[lane * 2 + 1]};
    end

    for (genvar pair_index = 0;
         pair_index < 8;
         pair_index++) begin : g_int4_dot_pair
      assign int4_dot_pair_comb[pair_index] =
        {int4_product[pair_index * 2 + 0][7],
         int4_product[pair_index * 2 + 0]} +
        {int4_product[pair_index * 2 + 1][7],
         int4_product[pair_index * 2 + 1]};
    end

    for (genvar lane = 0; lane < 4; lane++) begin : g_int4_dot
      assign int4_dot_comb[lane] =
        {int4_dot_pair_comb[lane * 2 + 0][8],
         int4_dot_pair_comb[lane * 2 + 0]} +
        {int4_dot_pair_comb[lane * 2 + 1][8],
         int4_dot_pair_comb[lane * 2 + 1]};
    end

    for (genvar pair_index = 0;
         pair_index < 4;
         pair_index++) begin : g_mixed_dot_pair
      assign mixed_dot_pair_comb[pair_index] =
        {mixed_product[pair_index * 2 + 0][11],
         mixed_product[pair_index * 2 + 0]} +
        {mixed_product[pair_index * 2 + 1][11],
         mixed_product[pair_index * 2 + 1]};
    end

    for (genvar lane = 0; lane < 2; lane++) begin : g_mixed_dot_quad
      assign mixed_dot_quad_comb[lane] =
        {mixed_dot_pair_comb[lane * 2 + 0][12],
         mixed_dot_pair_comb[lane * 2 + 0]} +
        {mixed_dot_pair_comb[lane * 2 + 1][12],
         mixed_dot_pair_comb[lane * 2 + 1]};
    end
  endgenerate

  assign int16_row_pair_lo_comb =
    int16_row_product[0] + int16_row_product[1];
  assign int16_row_pair_hi_comb =
    int16_row_product[2] + int16_row_product[3];
  assign int16_product_comb =
    int16_row_pair_lo_comb + int16_row_pair_hi_comb;

  always @* begin : select_sum_and_products
    dot_lane_count_comb = 3'd0;
    dot_contribution_comb = 64'd0;
    vector_products_comb_o = '0;

    case ({dtype_a_i, dtype_b_i})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        dot_lane_count_comb = 3'd1;
        dot_contribution_comb =
          {{32{int16_product_comb[31]}}, int16_product_comb};
        if (VECTOR_PRODUCT_LIMIT >= 1)
          vector_products_comb_o[31:0] = int16_product_comb;
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        dot_lane_count_comb = 3'd2;
        dot_contribution_comb[31:0] =
          {{15{int8_dot_comb[0][16]}}, int8_dot_comb[0]};
        dot_contribution_comb[63:32] =
          {{15{int8_dot_comb[1][16]}}, int8_dot_comb[1]};
        for (integer product = 0;
             product < INT8_VECTOR_PRODUCT_COUNT;
             product++) begin
          vector_products_comb_o[product * 32 +: 32] =
            {{16{int8_product[product][15]}},
             int8_product[product]};
        end
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        dot_lane_count_comb = 3'd4;
        for (integer lane = 0; lane < 4; lane++) begin
          dot_contribution_comb[lane * 16 +: 16] =
            {{6{int4_dot_comb[lane][9]}}, int4_dot_comb[lane]};
        end
        for (integer product = 0;
             product < INT4_VECTOR_PRODUCT_COUNT;
             product++) begin
          vector_products_comb_o[product * 32 +: 32] =
            {{24{int4_product[product][7]}},
             int4_product[product]};
        end
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4}: begin
        dot_lane_count_comb = 3'd4;
        for (integer lane = 0; lane < 4; lane++) begin
          dot_contribution_comb[lane * 16 +: 16] =
            {{3{mixed_dot_pair_comb[lane][12]}},
             mixed_dot_pair_comb[lane]};
        end
        for (integer product = 0;
             product < MIXED_VECTOR_PRODUCT_COUNT;
             product++) begin
          vector_products_comb_o[product * 32 +: 32] =
            {{20{mixed_product[product][11]}},
             mixed_product[product]};
        end
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        dot_lane_count_comb = 3'd2;
        dot_contribution_comb[31:0] =
          {{18{mixed_dot_quad_comb[0][13]}},
           mixed_dot_quad_comb[0]};
        dot_contribution_comb[63:32] =
          {{18{mixed_dot_quad_comb[1][13]}},
           mixed_dot_quad_comb[1]};
        for (integer product = 0;
             product < MIXED_VECTOR_PRODUCT_COUNT;
             product++) begin
          vector_products_comb_o[product * 32 +: 32] =
            {{20{mixed_product[product][11]}},
             mixed_product[product]};
        end
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      dot_lane_count_o <= 3'd0;
      dot_contribution_o <= 64'd0;
    end else if (result_valid_i) begin
      dot_lane_count_o <= dot_lane_count_comb;
      dot_contribution_o <= dot_contribution_comb;
    end
  end

  initial begin : check_vector_product_limit
    if (VECTOR_PRODUCT_LIMIT > 16)
      $fatal(1, "VECTOR_PRODUCT_LIMIT must not exceed 16");
  end

endmodule
