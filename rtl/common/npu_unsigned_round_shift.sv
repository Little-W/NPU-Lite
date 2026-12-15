// 无符号右移与 RNE 辅助位提取；流水寄存由调用方控制，组合网络无状态。
// shift_i > WIDTH 时输出清零，保持原调用方的超范围移位合同。
// 使用按级命名的生成块局部线网串联各级移位，避免未打包数组在仿真器中触发 UNOPTFLAT 告警。
module npu_unsigned_round_shift #(
  parameter int WIDTH = 57,
  parameter int KEPT_BITS = 7
) (
  input  wire logic [WIDTH-1:0]     magnitude_i,     // 待右移的无符号尾数
  input  wire logic [7:0]           shift_i,         // 右移位数
  output wire logic [KEPT_BITS-1:0] quotient_o,      // 右移后保留的低位商
  output wire logic                 upper_nonzero_o, // 高于保留位区间是否非零
  output wire logic                 guard_o,         // 保护位（最高丢弃位）
  output wire logic                 sticky_o         // 粘滞位（其余丢弃位按位或）
);
  localparam int STAGES = $clog2(WIDTH + 1);

  wire logic [WIDTH:0] init_shifted = {magnitude_i, 1'b0};
  wire logic           init_discarded = 1'b0;

  // 桶形移位器按 2^stage 分级展开，每级仅引用上一生成块的局部结果线网。
  for (genvar stage = 0; stage < STAGES; stage++) begin : g_shift
    localparam int DISTANCE = 1 << stage;
    wire logic [WIDTH:0] stage_in_shifted;
    wire logic           stage_in_discarded;
    wire logic [WIDTH:0] stage_out_shifted;
    wire logic           stage_out_discarded;

    if (stage == 0) begin : g_first
      assign stage_in_shifted   = init_shifted;
      assign stage_in_discarded = init_discarded;
    end else begin : g_next
      assign stage_in_shifted   = g_shift[stage - 1].stage_out_shifted;
      assign stage_in_discarded = g_shift[stage - 1].stage_out_discarded;
    end

    assign stage_out_shifted = shift_i[stage]
      ? {{DISTANCE{1'b0}}, stage_in_shifted[WIDTH:DISTANCE]}
      : stage_in_shifted;
    assign stage_out_discarded = stage_in_discarded |
      (shift_i[stage] && (|stage_in_shifted[DISTANCE-1:0]));
  end

  wire logic [WIDTH:0] final_shifted   = g_shift[STAGES - 1].stage_out_shifted;
  wire logic           final_discarded = g_shift[STAGES - 1].stage_out_discarded;
  wire logic           valid_shift     = (shift_i <= 8'(WIDTH));

  assign quotient_o      = valid_shift ? final_shifted[KEPT_BITS:1] : '0;
  assign upper_nonzero_o = valid_shift && (|final_shifted[WIDTH:KEPT_BITS+1]);
  assign guard_o         = valid_shift && final_shifted[0];
  assign sticky_o        = valid_shift && final_discarded;

`ifndef SYNTHESIS
  initial begin
    if (WIDTH < 2 || WIDTH > 255 || KEPT_BITS < 1 || KEPT_BITS >= WIDTH)
      $fatal(1, "round shift requires 2 <= WIDTH <= 255, 1 <= KEPT_BITS < WIDTH");
  end
`endif
endmodule
