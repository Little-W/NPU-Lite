/* Exact MQR4 fixed-point scale multiplier.
 *
 * Every accepted MQR4 Q31 scale is normalized and has seven trailing zeroes:
 *
 *   M31 = M24 << 7, M24[23] = 1.
 *
 * The datapath multiplies one 32-bit limb by M24 in twelve radix-4 cycles
 * and appends the seven known zeroes to the result.  A narrow request consumes
 * one signed 32-bit limb.  A wide request decomposes a signed 64-bit value
 * into two unsigned magnitude limbs and reuses the same datapath for the high
 * limb.  No physical multiplier operand is wider than 32 by 24 bits.
 */
module npu_matrix_mqr4_scale_mul (
  input  logic               clk_i,
  input  logic               reset_n,
  input  logic               start_i,
  input  logic               narrow_i,
  input  logic signed [63:0] value_i,
  input  logic [30:0]        multiplier_i,
  output logic               ready_o,
  output logic               result_valid_o,
  output logic signed [94:0] result_o,
  output logic               overflow_o
);
  logic busy_q;
  logic narrow_q;
  logic high_limb_q;
  logic negative_q;
  logic [3:0] digit_q;
  logic [63:0] magnitude_q;
  logic [55:0] low_product_q;
  logic [24:0] residue_shift_q;
  logic signed [56:0] multiplicand_q;
  logic signed [56:0] accumulator_q;
  logic signed [56:0] partial;
  logic signed [56:0] next_accumulator;
  logic [63:0] start_magnitude;
  logic [87:0] magnitude_product;
  logic signed [87:0] signed_product;
  logic input_contract_error;

  assign ready_o = !busy_q && !result_valid_o;
  assign start_magnitude = value_i[63] ? (~value_i + 1'b1) : value_i;
  assign input_contract_error = !multiplier_i[30] ||
                                multiplier_i[6:0] != 7'd0 ||
                                (narrow_i && value_i[63:32] !=
                                  {32{value_i[31]}});

  always @* begin
    partial = 57'sd0;
    case (residue_shift_q[2:0])
      3'b001, 3'b010: partial = multiplicand_q;
      3'b011: partial = multiplicand_q <<< 1;
      3'b100: partial = -(multiplicand_q <<< 1);
      3'b101, 3'b110: partial = -multiplicand_q;
      default: partial = 57'sd0;
    endcase
  end

  assign next_accumulator = accumulator_q + partial;
  assign magnitude_product = high_limb_q
    ? ({next_accumulator[55:0],32'd0}+{32'd0,low_product_q})
    : {32'd0,next_accumulator[55:0]};
  assign signed_product = negative_q ? -$signed(magnitude_product)
                                     : $signed(magnitude_product);

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      busy_q <= 1'b0;
      narrow_q <= 1'b0;
      high_limb_q <= 1'b0;
      negative_q <= 1'b0;
      digit_q <= 4'd0;
      magnitude_q <= 64'd0;
      low_product_q <= 56'd0;
      residue_shift_q <= 25'd0;
      multiplicand_q <= 57'sd0;
      accumulator_q <= 57'sd0;
      result_valid_o <= 1'b0;
      result_o <= 95'sd0;
      overflow_o <= 1'b0;
    end else begin
      if (result_valid_o)
        result_valid_o <= 1'b0;
      if (start_i && ready_o) begin
        if (input_contract_error) begin
          result_valid_o <= 1'b1;
          result_o <= 95'sd0;
          overflow_o <= 1'b1;
        end else begin
          busy_q <= 1'b1;
          narrow_q <= narrow_i;
          high_limb_q <= 1'b0;
          negative_q <= value_i[63];
          digit_q <= 4'd0;
          magnitude_q <= start_magnitude;
          low_product_q <= 56'd0;
          residue_shift_q <= {1'b0,multiplier_i[29:7],1'b0};
          multiplicand_q <= $signed({25'd0,start_magnitude[31:0]});
          accumulator_q <=
            $signed({25'd0,start_magnitude[31:0]}) <<< 5'd23;
          overflow_o <= 1'b0;
        end
      end else if (busy_q) begin
        residue_shift_q <= {2'b00,residue_shift_q[24:2]};
        multiplicand_q <= multiplicand_q <<< 2;
        if (digit_q == 4'd11) begin
          if (!narrow_q && !high_limb_q) begin
            high_limb_q <= 1'b1;
            low_product_q <= next_accumulator[55:0];
            digit_q <= 4'd0;
            residue_shift_q <= {1'b0,multiplier_i[29:7],1'b0};
            multiplicand_q <= $signed({25'd0,magnitude_q[63:32]});
            accumulator_q <=
              $signed({25'd0,magnitude_q[63:32]}) <<< 5'd23;
          end else begin
            busy_q <= 1'b0;
            result_valid_o <= 1'b1;
            /* Recreate the exact Q31 product without multiplying its seven
             * compile-time-zero bits. */
            result_o <= {signed_product,7'd0};
          end
        end else begin
          accumulator_q <= next_accumulator;
          digit_q <= digit_q + 1'b1;
        end
      end
    end
  end
endmodule
