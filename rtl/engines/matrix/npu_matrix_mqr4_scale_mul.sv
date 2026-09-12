/* Exact MQR4 fixed-point scale multiplier.
 *
 * Q31 scales use 24 significant bits (M31=M24<<7).  One 32x8 multiplier
 * consumes M24 in three byte-serial steps.  A signed64 request reuses that
 * multiplier for its low and high 32-bit limbs; registered combine/sign
 * stages keep the 100 MHz path bounded.  No multiplier operand exceeds
 * 32 bits and the arithmetic remains bit-exact with the Q31 contract. */
module npu_matrix_mqr4_scale_mul (
  input logic clk_i, input logic reset_n,
  input logic start_i, input logic narrow_i,
  input logic signed [63:0] value_i, input logic [30:0] multiplier_i,
  output logic ready_o, output logic result_valid_o,
  output logic signed [94:0] result_o, output logic overflow_o
);
  logic busy_q, narrow_q, high_limb_q, negative_q;
  logic [1:0] byte_q;
  logic [1:0] finalize_q;
  logic [63:0] magnitude_q;
  logic [23:0] multiplier_q;
  logic [55:0] accumulator_q, low_product_q;
  logic [55:0] last_product_q;
  logic [87:0] magnitude_product_q;
  logic [31:0] active_limb;
  logic [7:0] multiplier_byte;
  logic [39:0] byte_product;
  logic [55:0] shifted_product, next_accumulator;
  logic [63:0] start_magnitude;
  logic input_contract_error;

  assign ready_o = !busy_q && !result_valid_o;
  assign start_magnitude = value_i[63] ? (~value_i + 1'b1) : value_i;
  assign input_contract_error = !multiplier_i[30] ||
                                multiplier_i[6:0] != 7'd0 ||
                                (narrow_i && value_i[63:32] !=
                                  {32{value_i[31]}});
  assign active_limb = high_limb_q ? magnitude_q[63:32]
                                   : magnitude_q[31:0];
  always @* begin
    case (byte_q)
      2'd0: multiplier_byte = multiplier_q[7:0];
      2'd1: multiplier_byte = multiplier_q[15:8];
      default: multiplier_byte = multiplier_q[23:16];
    endcase
  end
  assign byte_product = active_limb * multiplier_byte;
  assign shifted_product = {16'd0,byte_product} << ({byte_q,3'b000});
  assign next_accumulator = accumulator_q + shifted_product;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      busy_q <= 1'b0;
      narrow_q <= 1'b0;
      high_limb_q <= 1'b0;
      negative_q <= 1'b0;
      byte_q <= 2'd0;
      finalize_q <= 2'd0;
      magnitude_q <= 64'd0;
      multiplier_q <= 24'd0;
      accumulator_q <= 56'd0;
      low_product_q <= 56'd0;
      last_product_q <= 56'd0;
      magnitude_product_q <= 88'd0;
      result_valid_o <= 1'b0;
      result_o <= 95'sd0;
      overflow_o <= 1'b0;
    end else begin
      if (result_valid_o) result_valid_o <= 1'b0;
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
          byte_q <= 2'd0;
          finalize_q <= 2'd0;
          magnitude_q <= start_magnitude;
          multiplier_q <= multiplier_i[30:7];
          accumulator_q <= 56'd0;
          low_product_q <= 56'd0;
          overflow_o <= 1'b0;
        end
      end else if (busy_q && finalize_q == 0) begin
        if (byte_q == 2'd2) begin
          if (!narrow_q && !high_limb_q) begin
            high_limb_q <= 1'b1;
            byte_q <= 2'd0;
            low_product_q <= next_accumulator;
            accumulator_q <= 56'd0;
          end else begin
            last_product_q <= next_accumulator;
            finalize_q <= 2'd1;
          end
        end else begin
          byte_q <= byte_q + 1'b1;
          accumulator_q <= next_accumulator;
        end
      end else if (busy_q && finalize_q == 1) begin
        magnitude_product_q <= high_limb_q
          ? ({last_product_q,32'd0}+{32'd0,low_product_q})
          : {32'd0,last_product_q};
        finalize_q <= 2'd2;
      end else if (busy_q) begin
        busy_q <= 1'b0;
        result_valid_o <= 1'b1;
        result_o <= negative_q
          ? {-$signed(magnitude_product_q),7'd0}
          : {$signed(magnitude_product_q),7'd0};
      end
    end
  end
endmodule
