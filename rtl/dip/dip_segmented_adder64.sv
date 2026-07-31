/* verilator lint_off UNUSEDSIGNAL */
module dip_segmented_adder64 #(
  parameter int unsigned ACCUM_BITS = 64,
  parameter int unsigned INT8_LANE_BITS =
    (ACCUM_BITS < 64) ? 24 : 32
) (
  input  logic [1:0]  mode_i,
  input  logic [63:0] a_i,
  input  logic [63:0] b_i,
  output logic [63:0] sum_o
);

  localparam logic [1:0] MODE_INT16 = 2'b00;
  localparam logic [1:0] MODE_INT8  = 2'b01;

  logic signed [ACCUM_BITS-1:0] int16_sum;
  logic signed [INT8_LANE_BITS-1:0] int8_sum0;
  logic signed [INT8_LANE_BITS-1:0] int8_sum1;

  always_comb begin
    int16_sum = $signed(a_i[ACCUM_BITS-1:0]) +
                $signed(b_i[ACCUM_BITS-1:0]);
    int8_sum0 = $signed(a_i[INT8_LANE_BITS-1:0]) +
                $signed(b_i[INT8_LANE_BITS-1:0]);
    int8_sum1 = $signed(a_i[32 +: INT8_LANE_BITS]) +
                $signed(b_i[32 +: INT8_LANE_BITS]);
    sum_o = 64'd0;
    case (mode_i)
      MODE_INT8: begin
        sum_o[31:0]  = {{(32-INT8_LANE_BITS){int8_sum0[INT8_LANE_BITS-1]}}, int8_sum0};
        sum_o[63:32] = {{(32-INT8_LANE_BITS){int8_sum1[INT8_LANE_BITS-1]}}, int8_sum1};
      end
      MODE_INT16: begin
        sum_o = {{(64-ACCUM_BITS){int16_sum[ACCUM_BITS-1]}}, int16_sum};
      end
      default: begin end
    endcase
  end

endmodule
/* verilator lint_on UNUSEDSIGNAL */
