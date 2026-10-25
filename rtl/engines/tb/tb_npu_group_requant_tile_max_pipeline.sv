`timescale 1ns/1ps
module tb_npu_group_requant_tile_max_pipeline;
  logic clk=0;
  always #2.5 clk=~clk;
  logic reset_n=0,start=0;
  logic [4:0] columns;
  logic [7:0] tile_shift;
  logic [0:15][7:0] common_shifts;
  logic signed [63:0] wide [0:15];
  logic done,error_flag;
  logic [63:0] maximum;
  integer cases=0;
  npu_matrix_group_requant_tile_max_pipeline dut (
    .clk_i(clk),.reset_n,.start_i(start),.columns_i(columns),.tile_shift_i(tile_shift),
    .common_shift_i(common_shifts),.wide_i(wide),.done_o(done),.error_o(error_flag),.maximum_o(maximum));
  task automatic check_case;
    logic [127:0] expected,term;
    logic signed [127:0] signed_term;
    bit expected_error;
    integer shift,cycles;
    expected=0;expected_error=0;
    for(integer c=0;c<int'(columns);c++) begin
      signed_term=128'($signed(wide[c]));
      term=signed_term<0 ? -signed_term : signed_term;
      shift=tile_shift>common_shifts[c] ? int'(tile_shift)-int'(common_shifts[c]) : 0;
      term=term<<shift;
      expected_error |= shift>15 || |term[127:64];
      if(term>expected) expected=term;
    end
    @(negedge clk);start=1;
    @(negedge clk);start=0;cycles=0;
    while(!done && cycles<30) begin @(negedge clk);cycles++;end
    if(!done || error_flag!==expected_error || (!expected_error && maximum!==expected[63:0]))
      $fatal(1,"tile max columns=%0d done=%b err=%b expected_err=%b value=%h expected=%h",columns,done,error_flag,expected_error,maximum,expected);
    if(cycles!=int'(columns)+2) $fatal(1,"unexpected scan bubble cycles=%0d cols=%0d",cycles,columns);
    if(columns==16) $display("TILE_MAX_SCAN columns=16 cycles=%0d old_scan_cycles=48",cycles+1);
    cases++;
    repeat(3) @(negedge clk);
  endtask
  initial begin
    repeat(3) @(negedge clk);reset_n=1;
    for(integer count=1;count<=16;count++) begin
      columns=5'(count);tile_shift=44;
      for(integer c=0;c<16;c++) begin wide[c]=64'(c*197-1701);common_shifts[c]=8'(36+c%9);end
      check_case();
    end
    columns=16;tile_shift=40;
    for(integer c=0;c<16;c++) begin wide[c]=0;common_shifts[c]=40;end
    check_case();
    wide[15]=64'sh8000000000000000;check_case();
    common_shifts[15]=39;check_case();
    wide[15]=0;tile_shift=63;check_case();
    for(integer bad=0;bad<16;bad++) begin
      tile_shift=44;
      for(integer c=0;c<16;c++) begin wide[c]=64'(c*7-12);common_shifts[c]=44;end
      common_shifts[bad]=20;check_case();
    end
    columns=1;tile_shift=40;wide[0]=-17;common_shifts[0]=42;check_case();
    $display("PASS tile max streaming: %0d tails/zeros/INT64_MIN/range/overflow/recovery cases",cases);
    $finish;
  end
endmodule
