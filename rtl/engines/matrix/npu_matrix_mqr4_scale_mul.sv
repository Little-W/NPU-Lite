/*
 * One shared MQR4 fixed-point scale multiplier.
 *
 * The external state/profile ABI retains a positive normalized Q31 word, but
 * every MQR4 scale is first rounded to FP32.  Consequently bit 30 is one and
 * bits 6:0 are zero.  Only M24=Q31[30:7] carries information.  Its leading one
 * is implemented as a fixed shift-add, so the Booth loop stores only the
 * remaining 23-bit residue.  This core keeps the old Q31 product at its output
 * by shifting every residue partial left by seven.
 * The radix-4 loop therefore takes 12 rather than 16 cycles.  Inputs outside
 * that exact M24 contract are rejected through overflow_o instead of silently
 * truncating scale precision.
 */
module npu_matrix_mqr4_scale_mul (
  input  logic                clk_i,
  input  logic                reset_n,
  input  logic                start_i,
  input  logic signed [127:0] value_i,
  input  logic [30:0]         multiplier_i,
  output logic                ready_o,
  output logic                result_valid_o,
  output logic signed [127:0] result_o,
  output logic                overflow_o
);
  logic busy_q;
  logic sign_q;
  logic [127:0] magnitude_q;
  logic [22:0] multiplier_q;
  logic [3:0] digit_q;
  logic signed [159:0] accumulator_q;
  logic [24:0] multiplier_ext;
  logic [4:0] booth_bit_index;
  logic [2:0] booth_code;
  logic [159:0] booth_magnitude;
  logic booth_subtract;
  logic signed [159:0] completed_product;
  logic [159:0] positive_limit;
  logic [159:0] negative_limit;

  assign ready_o = !busy_q && !result_valid_o;
  assign multiplier_ext = {1'b0, multiplier_q, 1'b0};
  assign booth_bit_index = {digit_q,1'b0};
  assign booth_code = multiplier_ext[booth_bit_index +: 3];
  assign positive_limit = {33'd0, {127{1'b1}}};
  assign negative_limit = {32'd0, 1'b1, 127'd0};

  always @* begin
    booth_magnitude = 160'd0;
    booth_subtract = 1'b0;
    case (booth_code)
      3'b001, 3'b010:
        booth_magnitude = ({32'd0,magnitude_q} <<
                           ({digit_q,1'b0}+4'd7));
      3'b011:
        booth_magnitude = ({32'd0,magnitude_q} <<
                           ({digit_q,1'b0}+4'd8));
      3'b100: begin
        booth_magnitude = ({32'd0,magnitude_q} <<
                           ({digit_q,1'b0}+4'd8));
        booth_subtract = 1'b1;
      end
      3'b101, 3'b110: begin
        booth_magnitude = ({32'd0,magnitude_q} <<
                           ({digit_q,1'b0}+4'd7));
        booth_subtract = 1'b1;
      end
      default: begin
        booth_magnitude = 160'd0;
        booth_subtract = 1'b0;
      end
    endcase
  end

  assign completed_product = booth_subtract
    ? accumulator_q - $signed(booth_magnitude)
    : accumulator_q + $signed(booth_magnitude);

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      busy_q <= 1'b0;
      sign_q <= 1'b0;
      magnitude_q <= 128'd0;
      multiplier_q <= 23'd0;
      digit_q <= 4'd0;
      accumulator_q <= 160'sd0;
      result_valid_o <= 1'b0;
      result_o <= 128'sd0;
      overflow_o <= 1'b0;
    end else begin
      if (result_valid_o)
        result_valid_o <= 1'b0;
      if (start_i && ready_o) begin
        if (!multiplier_i[30] || |multiplier_i[6:0]) begin
          busy_q <= 1'b0;
          result_valid_o <= 1'b1;
          result_o <= 128'sd0;
          overflow_o <= 1'b1;
        end else begin
          busy_q <= 1'b1;
          sign_q <= value_i[127];
          magnitude_q <= value_i[127] ? (~value_i + 1'b1) : value_i;
          multiplier_q <= multiplier_i[29:7];
          digit_q <= 4'd0;
          accumulator_q <= $signed({32'd0,
              value_i[127] ? (~value_i + 1'b1) : value_i}) <<< 6'd30;
          overflow_o <= 1'b0;
        end
      end else if (busy_q) begin
        if (digit_q == 4'd11) begin
          busy_q <= 1'b0;
          result_valid_o <= 1'b1;
          overflow_o <= completed_product[159] || (sign_q
            ? $unsigned(completed_product) > negative_limit
            : $unsigned(completed_product) > positive_limit);
          if (sign_q)
            result_o <= -$signed(completed_product[127:0]);
          else
            result_o <= $signed(completed_product[127:0]);
        end else begin
          accumulator_q <= completed_product;
          digit_q <= digit_q + 1'b1;
        end
      end
    end
  end
endmodule
