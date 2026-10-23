module tb_npu_dma_wide_decode #(parameter int DATA_W=256);
  logic clk=0,reset_n=0,start=0,valid,eligible,reference_eligible;
  logic [2047:0] desc;
  logic [7:0] opcode;
  integer accepted=0,rejected=0;
  always #2.5 clk=~clk;
  npu_dma_wide_decode #(.DATA_W(DATA_W)) dut(
    .clk_i(clk),.reset_n,.start_i(start),.desc_i(desc),.opcode_i(opcode),
    .result_valid_o(valid),.eligible_o(eligible));
  npu_dma_wide_decode_reference #(.DATA_W(DATA_W)) reference_decode(
    .desc_i(desc),.opcode_i(opcode),.eligible_o(reference_eligible));
  initial begin
    repeat(4) @(negedge clk);reset_n=1;
    for(int sample=0;sample<10000;sample++)begin
      @(negedge clk);
      desc='0;opcode=8'h21;
      desc[7:0]=1;desc[15:8]=1;desc[31:16]=256;
      desc[64+:64]=64'h100000+64'($urandom_range(0,4095))*64;
      desc[256+:64]=64'h1000+64'($urandom_range(0,4095))*64;
      desc[448+:32]=32'h41;
      desc[16'h40*8+:8]=2;desc[16'h41*8+:8]=1;desc[16'h42*8+:8]=0;
      desc[16'h44*8+:8]=$urandom_range(0,255);
      desc[16'h45*8+:8]=$urandom_range(1,16);
      desc[16'h48*8+:32]=$urandom_range(1,64);
      desc[16'h4c*8+:32]=64;
      desc[16'h60*8+:32]=128;desc[16'h78*8+:32]=128;
      desc[16'h64*8+:32]=1;desc[16'h7c*8+:32]=1;
      desc[16'h98*8+:64]=64'h10000000;
      desc[16'ha0*8+:64]=64'h200000-desc[256+:64];
      case(sample%16)
        0:begin opcode=8'h20;desc[16'h40*8+:8]=1;
          desc[16'h60*8+:32]=0;desc[16'h78*8+:32]=0;end
        1:begin desc[448+:32]=32'hc3;desc[16'h4c*8+:32]=32;
          desc[16'h64*8+:32]=2;desc[16'h7c*8+:32]=2;end
        2:begin desc[448+:32]=32'h82;desc[16'h4c*8+:32]=16;
          desc[16'h64*8+:32]=4;desc[16'h7c*8+:32]=4;end
        3:desc[16'h98*8+:64]=32;
        4:desc[16'h98*8+:64]=64'hffffffffffffffff;
        5:begin desc[16'h42*8+:8]=1;desc[256+:64]=desc[64+:64]+32;
          desc[16'ha0*8+:64]=64'h10000000;end
        6:begin desc[16'h48*8+:32]=65535;
          desc[16'h42*8+:8]=1;
          desc[64+:64]=64'h100000000000;desc[256+:64]=64'h400000000000;
          desc[16'h60*8+:32]=32'h20000000;desc[16'h78*8+:32]=32'h20000000;
          desc[16'h98*8+:64]=64'h300000000000;desc[16'ha0*8+:64]=64'h300000000000;end
        7:desc[16'h48*8+:32]=65536;
        8:desc[16'h48*8+:32]=0;
        9:desc[16'h60*8+:32]=32'hffffffff;
        10:desc[16'h60*8+:32]=129;
        11:begin desc[64+:64]=64'hffffffffffc0;
          desc[16'h98*8+:64]=64;end
        12:desc[$urandom_range(0,2047)]=~desc[$urandom_range(0,2047)];
        13:desc[16'h45*8+:8]=17;
        14:begin desc[16'h64*8+:32]=0;desc[16'h7c*8+:32]=0;end
        default:begin end
      endcase
      start=1;@(negedge clk);start=0;
      for(int wait_cycle=0;!valid && wait_cycle<8;wait_cycle++)@(negedge clk);
      if(!valid || eligible!==reference_eligible)
        $fatal(1,"decode contract mismatch width=%0d sample=%0d got=%b expected=%b",DATA_W,sample,eligible,reference_eligible);
      if(eligible)accepted++;else rejected++;
    end
    // 任务尚在选择流水中时复位，旧结果不能在复位解除后泄漏。
    @(negedge clk);start=1;
    @(negedge clk);start=0;reset_n=0;
    repeat(2) @(negedge clk);reset_n=1;
    repeat(8) begin
      @(negedge clk);
      if(valid)$fatal(1,"reset leaked a pending decode result");
    end
    if(accepted==0 || rejected==0)$fatal(1,"insufficient positive/negative coverage");
    $display("DMA_DECODE_PIPELINE_EQUIVALENCE_PASS bits=%0d samples=10000 accepted=%0d rejected=%0d",DATA_W,accepted,rejected);
    $finish;
  end
endmodule
