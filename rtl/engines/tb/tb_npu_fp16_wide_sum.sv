module tb_npu_fp16_wide_sum;
  logic clk=0,reset_n=0,clear=0,start=0,valid=0,last=0;
  logic [63:0] data=0;
  logic [3:0] keep=0;
  logic signed [52:0] initial_sum=0,result_sum;
  logic [2:0] initial_special=0,result_special;
  logic result_valid;
  logic [31:0] result;
  integer checks=0;
  logic [31:0] random_q=32'h56192704;
  always #5 clk=~clk;
  npu_fp16_wide_sum_datapath dut (
    .clk_i(clk),.reset_n,.clear_i(clear),.row_start_i(start),
    .initial_sum_i(initial_sum),.initial_special_i(initial_special),
    .s_valid_i(valid),.s_last_i(last),.s_data_i(data),.s_keep_i(keep),
    .m_valid_o(result_valid),.m_sum_o(result_sum),.m_special_o(result_special),.m_fp32_o(result)
  );
  // 独立 oracle 使用 64-bit 乘法/除余，而 DUT 使用定长切片和舍入流水。
  function automatic longint signed oracle_decode(input logic[15:0] h);
    longint signed v;
    v=h[9:0];
    if(h[14:10]!=0) begin
      v=v+1024;
      for(int i=1;i<int'(h[14:10]);i++) v=v*2;
    end
    return h[15]?-v:v;
  endfunction
  function automatic logic[2:0] oracle_special(input logic[15:0] h);
    if(h[14:10]!=31) return 0;
    if(h[9:0]!=0) return 1;
    return h[15]?4:2;
  endfunction
  function automatic logic[31:0] oracle_fp32(input longint signed v,input logic[2:0] flags);
    longint unsigned magnitude,divisor,quotient,remainder;
    integer high,exponent;
    if(flags[0]||flags[2:1]==3) return 32'h7fc00000;
    if(flags[1]) return 32'h7f800000;
    if(flags[2]) return 32'hff800000;
    magnitude=v<0?-v:v;
    if(magnitude==0) return 0;
    high=0;divisor=1;
    while(magnitude/divisor>1) begin high++;divisor=divisor*2;end
    exponent=high+103;
    if(high<=23) quotient=magnitude*(64'd1<<(23-high));
    else begin
      divisor=64'd1<<(high-23);
      quotient=magnitude/divisor;remainder=magnitude%divisor;
      if(remainder>divisor/2||(remainder==divisor/2&&quotient%2==1)) quotient++;
      if(quotient==16777216) begin quotient=quotient/2;exponent++;end
    end
    return {v<0,8'(exponent),23'(quotient)};
  endfunction
  task automatic begin_row(input longint signed initial_value,input logic[2:0] flags);
    @(negedge clk);start=1;initial_sum=53'(initial_value);initial_special=flags;valid=0;
    @(negedge clk);start=0;
  endtask
  task automatic send(input logic[63:0] word,input logic[3:0] mask,input bit final_beat);
    data=word;keep=mask;valid=1;last=final_beat;
    @(negedge clk);
  endtask
  task automatic check(input longint signed expected_sum,input logic[2:0] flags);
    integer timeout;
    valid=0;last=0;timeout=0;
    while(!result_valid&&timeout<40) begin @(negedge clk);timeout++;end
    if(!result_valid||result_sum!==53'(expected_sum)||result_special!==flags||
       result!==oracle_fp32(expected_sum,flags))
      $fatal(1,"wide sum mismatch check=%0d sum=%h expected=%h result=%h expected_bits=%h special=%b expected_special=%b",
             checks,result_sum,expected_sum,result,oracle_fp32(expected_sum,flags),result_special,flags);
    checks++;
  endtask
  initial begin
    longint signed sum;
    logic[2:0] flags;
    logic[63:0] word;
    logic[15:0] half;
    repeat(3) @(negedge clk);reset_n=1;
    for(int bits=0;bits<65536;bits++) begin
      half=16'(bits);flags=oracle_special(half);
      begin_row(0,0);send({48'h7e007e007e00,half},1,1);
      check(flags==0?oracle_decode(half):64'sd0,flags);
    end
    for(int row=0;row<1024;row++) begin
      begin_row(0,0);sum=0;flags=0;
      for(int beat=0;beat<64;beat++) begin
        for(int lane=0;lane<4;lane++) begin
          random_q=random_q^(random_q<<13);random_q=random_q^(random_q>>17);random_q=random_q^(random_q<<5);
          half=random_q[15:0];
          // 随机长行以有限数为主，特殊值另由全编码和跨片测试覆盖。
          if(half[14:10]==31) half[14:10]=30;
          word[lane*16+:16]=half;sum+=oracle_decode(half);
        end
        send(word,15,beat==63);
      end
      check(sum,flags);
    end
    // 最长跨片等效归约，在低精度出口会溢出；宽结果应保留。
    sum=0;
    for(int slice=0;slice<16;slice++) begin
      begin_row(sum,0);
      for(int beat=0;beat<64;beat++) begin
        send(64'h7bff7bff7bff7bff,15,beat==63);sum+=4*oracle_decode(16'h7bff);
      end
      check(sum,0);
    end
    begin_row(1,2);send(64'h000000000000fc00,1,1);check(1,6);
    begin_row(0,0);send(64'h0000000000013c00,3,1);check((64'sd1<<24)+1,0);
    begin_row(0,0);send(64'h0000000000033c00,3,1);check((64'sd1<<24)+3,0);
    begin_row(0,0);send(64'h000000008003bc00,3,1);check(-((64'sd1<<24)+3),0);
    begin_row(0,0);send(64'h0000000000007bff,1,0);
    send(64'h0000000000003c00,1,0);send(64'h000000000000fbff,1,1);check(64'd1<<24,0);
    $display("FP16_WIDE_SUM_PASS checks=%0d all_encodings=65536 random_rows=1024",checks);
    $finish;
  end
  initial begin #100000000;$fatal(1,"wide sum watchdog");end
endmodule
