/*
 * One shared MQR4 fixed-point scale multiplier.
 *
 * MQR4 uses a positive normalized Q31 multiplier for every static weight
 * scale and once more for the dynamic activation scale. A radix-4 modified
 * Booth loop consumes two multiplier bits per cycle while retaining one
 * shared 160-bit add/sub datapath. The numeric result is identical to the
 * previous 31-cycle radix-2 implementation; no DSP or parallel multiplier is
 * inferred.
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
  logic [30:0] multiplier_q;
  logic [3:0] digit_q;
  logic signed [159:0] accumulator_q;
  logic [32:0] multiplier_ext;
  logic [5:0] booth_bit_index;
  logic [2:0] booth_code;
  logic [159:0] booth_magnitude;
  logic booth_subtract;
  logic signed [159:0] completed_product;
  logic [159:0] positive_limit;
  logic [159:0] negative_limit;

  assign ready_o = !busy_q && !result_valid_o;
  assign multiplier_ext = {1'b0, multiplier_q, 1'b0};
  assign booth_bit_index = {1'b0,digit_q,1'b0};
  assign booth_code = multiplier_ext[booth_bit_index +: 3];
  assign positive_limit = {33'd0, {127{1'b1}}};
  assign negative_limit = {32'd0, 1'b1, 127'd0};

  always @* begin
    booth_magnitude = 160'd0;
    booth_subtract = 1'b0;
    case (booth_code)
      3'b001, 3'b010:
        booth_magnitude = ({32'd0,magnitude_q} << {digit_q,1'b0});
      3'b011:
        booth_magnitude = ({32'd0,magnitude_q} << ({digit_q,1'b0}+1'b1));
      3'b100: begin
        booth_magnitude = ({32'd0,magnitude_q} << ({digit_q,1'b0}+1'b1));
        booth_subtract = 1'b1;
      end
      3'b101, 3'b110: begin
        booth_magnitude = ({32'd0,magnitude_q} << {digit_q,1'b0});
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
      multiplier_q <= 31'd0;
      digit_q <= 4'd0;
      accumulator_q <= 160'sd0;
      result_valid_o <= 1'b0;
      result_o <= 128'sd0;
      overflow_o <= 1'b0;
    end else begin
      if (result_valid_o)
        result_valid_o <= 1'b0;
      if (start_i && ready_o) begin
        busy_q <= 1'b1;
        sign_q <= value_i[127];
        magnitude_q <= value_i[127] ? (~value_i + 1'b1) : value_i;
        multiplier_q <= multiplier_i;
        digit_q <= 4'd0;
        accumulator_q <= 160'sd0;
        overflow_o <= 1'b0;
      end else if (busy_q) begin
        if (digit_q == 4'd15) begin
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
