module tb_npu_numeric_precision;
  import npu_rtl_pkg::*;
  logic clk=0;
  always #5 clk=~clk;
  logic reset_n=0, start=0, ready, valid, saturated, overflow;
  logic signed [94:0] raw;
  logic [7:0] shift;
  logic signed [15:0] code;
  npu_numeric_event_t event_data,secondary_event;
  logic [2:0] clear, status;
  logic [2:0][31:0] count;
  logic [2:0][15:0] first_command;

  npu_matrix_group_requant_final_rne u_round (
    .clk_i(clk), .reset_n, .start_i(start), .raw_i(raw),
    .output_shift_i(shift), .ready_o(ready), .result_valid_o(valid),
    .code_o(code), .saturated_o(saturated), .overflow_o(overflow)
  );
  npu_numeric_monitor u_monitor (
    .clk_i(clk), .reset_n, .event_i(event_data), .secondary_event_i(secondary_event), .clear_i(clear),
    .status_o(status), .count_o(count), .first_command_o(first_command)
  );

  // 独立算术参考：128-bit 除法/余数，不复用 RTL 分段移位实现。
  task automatic check_round(input logic signed [94:0] value,
                             input logic [7:0] amount);
    logic signed [127:0] wide_value, magnitude, divisor, quotient, remainder;
    logic signed [127:0] expected;
    logic expected_sat;
    wide_value = {{33{value[94]}},value};
    magnitude = wide_value < 0 ? -wide_value : wide_value;
    quotient = 0;
    if (amount <= 95) begin
      divisor = 128'sd1 << amount;
      quotient = magnitude / divisor;
      remainder = magnitude % divisor;
      if (remainder*2 > divisor ||
          (remainder*2 == divisor && quotient[0])) quotient++;
    end
    expected = wide_value < 0 ? -quotient : quotient;
    expected_sat = expected > 32767 || expected < -32768;
    if (expected > 32767) expected = 32767;
    if (expected < -32768) expected = -32768;
    @(negedge clk);
    wait(ready);
    raw=value; shift=amount; start=1;
    @(negedge clk); start=0;
    wait(valid); #1;
    if (code !== expected[15:0] || saturated !== expected_sat || overflow)
      $fatal(1,"RNE mismatch raw=%h shift=%0d code=%0d sat=%b expected=%0d/%b",
             value,amount,code,saturated,expected,expected_sat);
    @(negedge clk);
    @(negedge clk);
    if (valid || saturated) $fatal(1,"round result was counted more than once");
  endtask

  initial begin
    event_data='0; secondary_event='0; clear=0; raw=0; shift=0;
    repeat(3) @(negedge clk);
    reset_n=1;
    check_round(95'sd32767,0);
    check_round(95'sd32768,0);
    check_round(-95'sd32768,0);
    check_round(-95'sd32769,0);
    // half-way rounding, including a rounding-induced positive saturation.
    check_round(95'sd65533,1);
    check_round(95'sd65535,1);
    check_round(-95'sd65535,1);
    for (int s=0;s<256;s++) begin
      check_round(95'sd0,8'(s));
      check_round({1'b0,{94{1'b1}}},8'(s));
      check_round({1'b1,{94{1'b0}}},8'(s));
    end
    for (int n=0;n<2048;n++)
      check_round(95'({$urandom,$urandom,$urandom}),8'($urandom_range(0,110)));

    @(negedge clk);
    event_data.engine=2; event_data.command_id=12'h123;
    event_data.saturations=3;
    @(negedge clk); event_data='0;
    repeat(6) @(negedge clk);
    if (status!=1 || count[0]!=3 || first_command[0]!=16'h2123)
      $fatal(1,"diagnostics did not persist");
    event_data.engine=2; event_data.command_id=12'h456;
    event_data.saturations=2; event_data.overflow=1; event_data.invalid_scale=1;
    @(negedge clk); event_data='0;
    if (status!=7 || count[0]!=5 || count[1]!=1 || count[2]!=1 ||
        first_command[0]!=16'h2123 || first_command[1]!=16'h2456)
      $fatal(1,"diagnostic categories/first producer mixed");
    clear=1;
    event_data.engine=2; event_data.command_id=12'h789; event_data.saturations=4;
    @(negedge clk); clear=0; event_data='0;
    if (status!=7 || count[0]!=4 || first_command[0]!=16'h2789 || count[1]!=1)
      $fatal(1,"W1C lost simultaneous event");
    clear=7;
    @(negedge clk); clear=0;
    if (status!=0 || count!='0 || first_command!='0)
      $fatal(1,"diagnostics W1C failed");
    event_data.engine=2;event_data.command_id=12'h123;event_data.saturations=31;event_data.overflow=1;
    secondary_event.engine=4;secondary_event.command_id=12'h456;
    secondary_event.saturations=2;secondary_event.invalid_scale=1;
    @(negedge clk);event_data='0;secondary_event='0;
    if(count[0]!=33||count[1]!=1||count[2]!=1||first_command[0]!=16'h2123||
        first_command[1]!=16'h2123||first_command[2]!=16'h4456)
      $fatal(1,"coincident Matrix/Complex events lost or identities mixed");
    clear=7;secondary_event.engine=4;secondary_event.command_id=12'h789;
    secondary_event.saturations=2;secondary_event.overflow=1;
    @(negedge clk);clear=0;secondary_event='0;
    if(status!=3||count[0]!=2||count[1]!=1||first_command[0]!=16'h4789||first_command[1]!=16'h4789)
      $fatal(1,"secondary event lost on W1C");
    // Capture the carry-out from a near-full counter; force affects the test only.
    force u_monitor.count_o[0]=32'hffff_fffe;
    event_data.saturations=3;secondary_event.saturations=2;
    @(negedge clk);release u_monitor.count_o[0];
    @(negedge clk);event_data='0;secondary_event='0;
    if(count[0]!=32'hffff_ffff) $fatal(1,"dual-source saturation counter wrapped: %h",count[0]);
    clear=7;@(negedge clk);clear=0;
    $display("PASS numeric precision: 2823 RNE vectors, sticky categories, dual-source counts, set-dominant W1C");
    $finish;
  end
  initial begin
    #1000000;
    $fatal(1,"numeric precision test timeout");
  end
endmodule
