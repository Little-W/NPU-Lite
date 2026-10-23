`timescale 1ns/1ps
// 同址写读必须读到旧值；读空拍时输出保持，第二级输出不得改变连续吞吐。
module npu_sdp_ram_test_case #(
  parameter bit BLOCK_RAM=0, OUTPUT_REGISTER=0
)(output logic done_o);
  localparam int DEPTH=37, AW=$clog2(DEPTH);
  logic clk=0, write_valid=0, read_valid=0;
  logic [AW-1:0] write_addr=0, read_addr=0;
  logic [63:0] write_data=0, read_data;
  logic [63:0] model [DEPTH];
  logic prior_read_valid=0, have_output=0;
  logic [63:0] prior_read_data=0, expected_output=0;
  int reads=0, collisions=0;
  always #5 clk=~clk;
  npu_sync_sdp_ram #(.WIDTH(64),.DEPTH(DEPTH),.BLOCK_RAM(BLOCK_RAM),
    .OUTPUT_REGISTER(OUTPUT_REGISTER)) dut (
    .clk_i(clk),.write_valid_i(write_valid),.write_addr_i(write_addr),
    .write_data_i(write_data),.read_valid_i(read_valid),.read_addr_i(read_addr),
    .read_data_o(read_data)
  );
  task automatic step(input bit wr,rd,input int wa,ra,input logic [63:0] value);
    logic [63:0] old_word;
    @(negedge clk);
    write_valid=wr; read_valid=rd;write_addr=AW'(wa);read_addr=AW'(ra);write_data=value;
    old_word=model[ra];
    @(posedge clk);
    if(OUTPUT_REGISTER ? prior_read_valid : rd) begin
      expected_output=OUTPUT_REGISTER ? prior_read_data : old_word;
      have_output=1;
    end
    if(rd) reads++;
    if(rd && wr && wa==ra) collisions++;
    if(wr) model[wa]=value;
    prior_read_valid=rd; prior_read_data=old_word;
    #1;
    if(have_output && read_data!==expected_output)
      $fatal(1,"RAM read/hold mismatch block=%0b outreg=%0b got=%h expected=%h",BLOCK_RAM,OUTPUT_REGISTER,read_data,expected_output);
  endtask
  initial begin
    done_o=0;
    for(int i=0;i<DEPTH;i++) step(1,0,i,0,64'(i)*64'h1234567);
    for(int cycle=0;cycle<10000;cycle++) begin
      int wa,ra;
      wa=int'($urandom_range(0,DEPTH-1));
      ra=cycle%7==0 ? wa : int'($urandom_range(0,DEPTH-1));
      step(cycle%3!=0,cycle%5!=0,wa,ra,{$urandom,$urandom});
    end
    step(0,0,0,0,0);step(0,0,0,0,0);
    if(reads!=8000 || collisions<500) $fatal(1,"RAM coverage incomplete");
    $display("SYNC_SDP_RAM_PASS block=%0b output_register=%0b reads=%0d collisions=%0d",BLOCK_RAM,OUTPUT_REGISTER,reads,collisions);
    done_o=1;
  end
endmodule

module tb_npu_sync_sdp_ram;
  wire [3:0] done;
  npu_sdp_ram_test_case #(.BLOCK_RAM(0),.OUTPUT_REGISTER(0)) u_00(done[0]);
  npu_sdp_ram_test_case #(.BLOCK_RAM(0),.OUTPUT_REGISTER(1)) u_01(done[1]);
  npu_sdp_ram_test_case #(.BLOCK_RAM(1),.OUTPUT_REGISTER(0)) u_10(done[2]);
  npu_sdp_ram_test_case #(.BLOCK_RAM(1),.OUTPUT_REGISTER(1)) u_11(done[3]);
  initial begin wait(&done); $display("SYNC_SDP_RAM_ALL_PASS");$finish; end
  initial begin #200000; $fatal(1,"RAM test timeout");end
endmodule
