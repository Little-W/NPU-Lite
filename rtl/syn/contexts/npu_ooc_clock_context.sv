// 物理核验用真实MMCM反馈去偏斜。保持输入/核时钟同频，不用时序例外隐藏插入延迟。
// 200MHz输入，1GHz VCO，200MHz输出；仅用于VU13P物理核验，不进入生产源表。
module npu_ooc_clock_context(input wire clk_i,reset_n,
  output wire clk_o,locked_o);
  wire feedback_raw,feedback_buffered,clock_raw;
  MMCME4_BASE #(.BANDWIDTH("OPTIMIZED"),.CLKIN1_PERIOD(5.0),
    .CLKFBOUT_MULT_F(5.0),.DIVCLK_DIVIDE(1),.CLKOUT0_DIVIDE_F(5.0),
    .STARTUP_WAIT("FALSE")) u_mmcm (
    .CLKIN1(clk_i),.CLKFBIN(feedback_buffered),.RST(!reset_n),.PWRDWN(1'b0),
    .CLKFBOUT(feedback_raw),.CLKFBOUTB(),.CLKOUT0(clock_raw),.CLKOUT0B(),
    .CLKOUT1(),.CLKOUT1B(),.CLKOUT2(),.CLKOUT2B(),.CLKOUT3(),.CLKOUT3B(),
    .CLKOUT4(),.CLKOUT5(),.CLKOUT6(),.LOCKED(locked_o));
  BUFG u_feedback(.I(feedback_raw),.O(feedback_buffered));
  BUFG u_core_clock(.I(clock_raw),.O(clk_o));
endmodule
