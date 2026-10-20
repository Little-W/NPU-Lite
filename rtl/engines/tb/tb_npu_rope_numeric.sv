// 独立除余 oracle 检查数据与饱和旁带；随机反压不能重复计数或改变被阻塞的结果。
module tb_npu_rope_numeric;
  logic clk=0,reset_n=0,clear=0,sv=0,sr,mv,mr=0;
  logic signed [15:0] x0,x1,c,s,y0,y1;
  logic [1:0] saturated;
  logic [19:0] address,out_address,unused_address;
  logic [15:0] expected0[0:4095],expected1[0:4095];
  logic [1:0] expected_sat[0:4095];
  integer issued=0,retired=0,total_saturated=0,streak=0,max_streak=0;
  logic holding=0;
  logic [53:0] held;
  always #5 clk=~clk;
  npu_complex_rope_pipeline dut (
    .clk_i(clk),.reset_n,.clear_i(clear),.s_valid_i(sv),.s_ready_o(sr),
    .s_x0_i(x0),.s_x1_i(x1),.s_cos_i(c),.s_sin_i(s),
    .s_dst0_addr_i(address),.s_dst1_addr_i(address),
    .m_valid_o(mv),.m_ready_i(mr),.m_y0_o(y0),.m_y1_o(y1),
    .m_saturated_o(saturated),.m_dst0_addr_o(out_address),.m_dst1_addr_o(unused_address)
  );
  function automatic logic [16:0] oracle(input logic signed [63:0] value);
    logic signed [63:0] magnitude,quotient,remainder,rounded;
    begin
      magnitude=value<0?-value:value;
      quotient=magnitude/32768;remainder=magnitude%32768;
      if(remainder>16384||(remainder==16384&&quotient%2!=0)) quotient++;
      rounded=value<0?-quotient:quotient;
      if(rounded>32767) oracle={1'b1,16'h7fff};
      else if(rounded< -32768) oracle={1'b1,16'h8000};
      else oracle={1'b0,rounded[15:0]};
    end
  endfunction
  always @(posedge clk) if(reset_n&&!clear) begin
    if(holding&&(!mv||{saturated,y0,y1,out_address}!==held))
      $fatal(1,"RoPE result/diagnostic changed under backpressure");
    holding<=mv&&!mr;held<={saturated,y0,y1,out_address};
    if(mv&&mr) begin
      if(retired>=issued||y0!==expected0[retired]||y1!==expected1[retired]||
          saturated!==expected_sat[retired]||out_address!==20'(retired))
        $fatal(1,"RoPE numeric mismatch index=%0d result=%0d/%0d sat=%b expected=%b",
               retired,y0,y1,saturated,expected_sat[retired]);
      streak++;if(streak>max_streak) max_streak=streak;
      total_saturated+=int'(saturated[0])+int'(saturated[1]);
      retired++;
    end else streak=0;
  end
  task automatic send(input logic signed[15:0] a,b,co,si,input logic randomized);
    logic [16:0] e0,e1;
    logic signed[63:0] aa,bb,cc,ss;
    begin
      aa=a;bb=b;cc=co;ss=si;
      e0=oracle(aa*cc-bb*ss);e1=oracle(bb*cc+aa*ss);
      @(negedge clk);
      sv=1;x0=a;x1=b;c=co;s=si;address=20'(issued);
      mr=!randomized||$urandom_range(0,3)!=0;
      expected0[issued]=e0[15:0];expected1[issued]=e1[15:0];expected_sat[issued]={e1[16],e0[16]};
      while(1) begin
        @(posedge clk);
        if(sr) break;
        @(negedge clk);mr=$urandom_range(0,3)!=0;
      end
      issued++;
    end
  endtask
  initial begin
    repeat(3) @(negedge clk);reset_n=1;
    send(32767,-32768,23170,23170,0);
    send(-32768,32767,23170,23170,0);
    send(32767,32767,32767,32767,0);
    send(-32768,-32768,-32768,-32768,0);
    send(-32768,1,-32768,16384,0); // +32767.5 -> +32768 -> saturation.
    send(-32768,1,-32767,16384,0); // +32766.5 -> +32766, no saturation.
    send(-32768,3,32767,16384,0);  // -32768.5 -> -32768, no saturation.
    for(int i=0;i<8;i++) send(32767,-32768,23170,23170,0);
    for(int i=0;i<2048;i++) send(16'($urandom),16'($urandom),16'($urandom),16'($urandom),1);
    // One spare bit proves safety even for arbitrary signed Q1.15 coefficients.
    for(int i=0;i<512;i++) begin
      send(16'(int'($urandom_range(0,32766))-16383),16'(int'($urandom_range(0,32766))-16383),
           16'($urandom),16'($urandom),1);
      if(expected_sat[issued-1]!=0) $fatal(1,"one-bit RoPE headroom proof violated");
    end
    @(negedge clk);sv=0;mr=1;
    while(retired!=issued) @(negedge clk);
    @(negedge clk);
    if(saturated!=0) $fatal(1,"invalid RoPE result exposes stale saturation flags");
    if(max_streak<8) $fatal(1,"RoPE saturation pipeline lost II=1");
    $display("ROPE_NUMERIC_PASS vectors=%0d saturated_elements=%0d max_output_streak=%0d",retired,total_saturated,max_streak);
    $finish;
  end
  initial begin #1000000;$fatal(1,"RoPE numeric timeout");end
endmodule
