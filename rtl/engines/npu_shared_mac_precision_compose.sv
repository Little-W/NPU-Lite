module npu_shared_mac_precision_compose (
  input  logic         clk_i,
  input  logic         reset_n,

  input  logic         product_valid_i,
  input  logic [1:0]   product_dtype_a_i,
  input  logic [1:0]   product_dtype_b_i,
  input  logic [127:0] base_products_i,

  output logic         logical_valid_o,
  output logic [1:0]   logical_dtype_a_o,
  output logic [1:0]   logical_dtype_b_o,
  output logic [127:0] base_products_o
);

  import npu_engine_pkg::*;

  logic signed [7:0] int4_product_comb [0:15];

  logic signed [15:0] int8_term_uu_comb [0:3];
  logic signed [15:0] int8_term_us_comb [0:3];
  logic signed [15:0] int8_term_su_comb [0:3];
  logic signed [15:0] int8_term_ss_comb [0:3];
  logic signed [15:0] int8_pair_lo_comb [0:3];
  logic signed [15:0] int8_pair_hi_comb [0:3];
  logic signed [15:0] int8_product_comb [0:3];

  logic signed [31:0] int16_term_comb [0:15];
  logic signed [31:0] int16_pair_lo_comb [0:3];
  logic signed [31:0] int16_pair_hi_comb [0:3];
  logic signed [31:0] int16_row_product_comb [0:3];

  logic signed [11:0] mixed_term_lo_comb [0:7];
  logic signed [11:0] mixed_term_hi_comb [0:7];
  logic signed [11:0] mixed_product_comb [0:7];

  logic [127:0] composed_products_comb;

  /*
   * This stage keeps one 128-bit register for every data type.  Its layout
   * is selected by the registered data-type pair:
   *
   *   INT16 x INT16 : four 32-bit digit-row contributions
   *   INT8  x INT8  : four 16-bit products
   *   INT4  x INT4  : sixteen 8-bit products
   *   mixed         : eight 12-bit products
   *
   * The following stage only adds these already composed values.  All
   * shifts are elaboration-time constants and every part-select is fixed.
   */
  generate
    for (genvar lane = 0; lane < 16; lane++) begin : g_int4_product
      assign int4_product_comb[lane] =
        base_products_i[lane * 8 +: 8];
    end

    for (genvar lane = 0; lane < 4; lane++) begin : g_int8_product
      localparam int unsigned BASE_INDEX = lane * 4;
      wire [7:0] product_uu =
        base_products_i[(BASE_INDEX + 0) * 8 +: 8];
      wire [7:0] product_us =
        base_products_i[(BASE_INDEX + 1) * 8 +: 8];
      wire [7:0] product_su =
        base_products_i[(BASE_INDEX + 2) * 8 +: 8];
      wire [7:0] product_ss =
        base_products_i[(BASE_INDEX + 3) * 8 +: 8];

      assign int8_term_uu_comb[lane] =
        {8'd0, product_uu};
      assign int8_term_us_comb[lane] =
        {{4{product_us[7]}}, product_us, 4'd0};
      assign int8_term_su_comb[lane] =
        {{4{product_su[7]}}, product_su, 4'd0};
      assign int8_term_ss_comb[lane] =
        {product_ss, 8'd0};

      assign int8_pair_lo_comb[lane] =
        int8_term_uu_comb[lane] + int8_term_us_comb[lane];
      assign int8_pair_hi_comb[lane] =
        int8_term_su_comb[lane] + int8_term_ss_comb[lane];
      assign int8_product_comb[lane] =
        int8_pair_lo_comb[lane] + int8_pair_hi_comb[lane];
    end

    for (genvar a_digit = 0; a_digit < 4; a_digit++) begin : g_int16_a
      for (genvar b_digit = 0; b_digit < 4; b_digit++) begin : g_int16_b
        localparam int unsigned BASE_INDEX = a_digit * 4 + b_digit;
        localparam int unsigned SHIFT_BITS = 4 * (a_digit + b_digit);
        localparam bit PRODUCT_IS_SIGNED =
          (a_digit == 3) || (b_digit == 3);
        wire [7:0] base_product =
          base_products_i[BASE_INDEX * 8 +: 8];
        logic signed [31:0] extended_product;

        if (PRODUCT_IS_SIGNED) begin : g_signed_product
          assign extended_product =
            {{24{base_product[7]}}, base_product};
        end else begin : g_unsigned_product
          assign extended_product =
            {24'd0, base_product};
        end

        assign int16_term_comb[BASE_INDEX] =
          extended_product <<< SHIFT_BITS;
      end

      assign int16_pair_lo_comb[a_digit] =
        int16_term_comb[a_digit * 4 + 0] +
        int16_term_comb[a_digit * 4 + 1];
      assign int16_pair_hi_comb[a_digit] =
        int16_term_comb[a_digit * 4 + 2] +
        int16_term_comb[a_digit * 4 + 3];
      assign int16_row_product_comb[a_digit] =
        int16_pair_lo_comb[a_digit] +
        int16_pair_hi_comb[a_digit];
    end

    for (genvar lane = 0; lane < 8; lane++) begin : g_mixed_product
      localparam int unsigned BASE_INDEX = lane * 2;
      wire [7:0] product_lo =
        base_products_i[(BASE_INDEX + 0) * 8 +: 8];
      wire [7:0] product_hi =
        base_products_i[(BASE_INDEX + 1) * 8 +: 8];

      assign mixed_term_lo_comb[lane] =
        {{4{product_lo[7]}}, product_lo};
      assign mixed_term_hi_comb[lane] =
        {product_hi, 4'd0};
      assign mixed_product_comb[lane] =
        mixed_term_lo_comb[lane] + mixed_term_hi_comb[lane];
    end
  endgenerate

  always @* begin : pack_composed_products
    composed_products_comb = 128'd0;

    case ({product_dtype_a_i, product_dtype_b_i})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        for (integer row = 0; row < 4; row++)
          composed_products_comb[row * 32 +: 32] =
            int16_row_product_comb[row];
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        for (integer lane = 0; lane < 4; lane++)
          composed_products_comb[lane * 16 +: 16] =
            int8_product_comb[lane];
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        for (integer lane = 0; lane < 16; lane++)
          composed_products_comb[lane * 8 +: 8] =
            int4_product_comb[lane];
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        for (integer lane = 0; lane < 8; lane++)
          composed_products_comb[lane * 12 +: 12] =
            mixed_product_comb[lane];
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      logical_valid_o <= 1'b0;
    else
      logical_valid_o <= product_valid_i;
  end

  always_ff @(posedge clk_i) begin
    if (product_valid_i) begin
      logical_dtype_a_o <= product_dtype_a_i;
      logical_dtype_b_o <= product_dtype_b_i;
      base_products_o <= composed_products_comb;
    end
  end

endmodule
