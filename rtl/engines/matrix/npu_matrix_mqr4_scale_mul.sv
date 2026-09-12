/*
 * One shared MQR4 fixed-point scale multiplier.
 *
 * MQR4 uses a positive normalized Q31 multiplier for every static weight
 * scale and once more for the dynamic activation scale.  A 31-cycle
 * shift/add implementation keeps that arithmetic in one reusable unit and
 * avoids inferring a parallel 128x31 multiplier beside the Direct PE array.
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
  logic [5:0] bit_q;
  logic [158:0] accumulator_q;
  logic [158:0] addend;
  logic [158:0] completed_product;
  logic [158:0] positive_limit;
  logic [158:0] negative_limit;

  assign ready_o = !busy_q && !result_valid_o;
  assign addend = multiplier_q[bit_q[4:0]]
    ? ({31'd0, magnitude_q} << bit_q) : 159'd0;
  assign completed_product = accumulator_q + addend;
  assign positive_limit = {32'd0, {127{1'b1}}};
  assign negative_limit = {31'd0, 1'b1, 127'd0};

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      busy_q <= 1'b0;
      sign_q <= 1'b0;
      magnitude_q <= 128'd0;
      multiplier_q <= 31'd0;
      bit_q <= 6'd0;
      accumulator_q <= 159'd0;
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
        bit_q <= 6'd0;
        accumulator_q <= 159'd0;
        overflow_o <= 1'b0;
      end else if (busy_q) begin
        if (bit_q == 6'd30) begin
          busy_q <= 1'b0;
          result_valid_o <= 1'b1;
          overflow_o <= sign_q
            ? completed_product > negative_limit
            : completed_product > positive_limit;
          if (sign_q)
            result_o <= -$signed(completed_product[127:0]);
          else
            result_o <= $signed(completed_product[127:0]);
        end else begin
          accumulator_q <= completed_product;
          bit_q <= bit_q + 1'b1;
        end
      end
    end
  end
endmodule
