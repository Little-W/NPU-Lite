// 无符号右移与 RNE 辅助位提取；流水寄存由调用方控制，组合网络无状态。
// shift > WIDTH 时输出清零，保持原调用方的超范围移位合同。
module npu_unsigned_round_shift #(
  parameter int WIDTH = 57,
  parameter int KEPT_BITS = 7
) (
  input wire [WIDTH-1:0] magnitude_i,
  input wire [7:0] shift_i,
  output wire [KEPT_BITS-1:0] quotient_o,
  output wire upper_nonzero_o,
  output wire guard_o,
  output wire sticky_o
);
  localparam int STAGES = $clog2(WIDTH + 1);
  wire [WIDTH:0] shifted [0:STAGES];
  wire discarded [0:STAGES];
  assign shifted[0] = {magnitude_i, 1'b0};
  assign discarded[0] = 1'b0;
  for (genvar stage = 0; stage < STAGES; stage++) begin : g_shift
    localparam int DISTANCE = 1 << stage;
    assign shifted[stage+1] = shift_i[stage]
        ? {{DISTANCE{1'b0}}, shifted[stage][WIDTH:DISTANCE]}
        : shifted[stage];
    assign discarded[stage+1] = discarded[stage] |
        (shift_i[stage] && (|shifted[stage][DISTANCE-1:0]));
  end
  wire valid_shift = shift_i <= 8'(WIDTH);
  assign quotient_o = valid_shift ? shifted[STAGES][KEPT_BITS:1] : '0;
  assign upper_nonzero_o = valid_shift && (|shifted[STAGES][WIDTH:KEPT_BITS+1]);
  assign guard_o = valid_shift && shifted[STAGES][0];
  assign sticky_o = valid_shift && discarded[STAGES];
  initial begin
    if (WIDTH < 2 || WIDTH > 255 || KEPT_BITS < 1 || KEPT_BITS >= WIDTH)
      $fatal(1, "round shift requires 2 <= WIDTH <= 255, 1 <= KEPT_BITS < WIDTH");
  end
endmodule
