`timescale 1ns/1ps
module tb_npu_byte_lookup_table;
  logic clk = 0;
  always #5 clk = !clk;
  logic byte_write = 0, row_write = 0;
  logic [7:0] byte_addr = 0, byte_data = 0;
  logic [5:0] row_addr = 0;
  logic [31:0] row_data = 0;
  logic [71:0] read_addr = 0;
  wire [71:0] read_data;
  logic [7:0] oracle [0:255];
  logic [31:0] rng = 32'h782d83a1;
  integer comparisons = 0;
  npu_byte_lookup_table dut (
    .clk_i(clk), .read_enable_i(9'h1ff), .byte_write_i(byte_write), .byte_addr_i(byte_addr),
    .byte_data_i(byte_data), .row_write_i(row_write), .row_addr_i(row_addr),
    .row_data_i(row_data), .read_addr_i(read_addr), .read_data_o(read_data)
  );
  function automatic logic [31:0] next_random(input logic [31:0] value);
    logic [31:0] t;
    t=value^(value<<13); t=t^(t>>17); return t^(t<<5);
  endfunction
  task automatic check_reads;
    #1;
    for (integer port_index=0; port_index<9; port_index++) begin
      assert(read_data[8*port_index +: 8] === oracle[read_addr[8*port_index +: 8]])
        else $fatal(1, "lookup mismatch port=%0d address=%0d got=%0h expected=%0h",
          port_index,read_addr[8*port_index +: 8],read_data[8*port_index +: 8],
          oracle[read_addr[8*port_index +: 8]]);
      comparisons++;
    end
  endtask
  initial begin
    // Fill all rows; payload has deliberately no reset or clear path.
    for (integer row_index=0; row_index<64; row_index++) begin
      @(negedge clk);
      row_write=1; row_addr=6'(row_index); rng=next_random(rng); row_data=rng;
      @(posedge clk);
      for (integer bank=0;bank<4;bank++) oracle[4*row_index+bank]=row_data[8*bank +:8];
    end
    @(negedge clk); row_write=0;
    for(integer cycle_index=0;cycle_index<4000;cycle_index++) begin
      @(negedge clk);
      rng=next_random(rng); byte_write=rng[0]; row_write=rng[1];
      byte_addr=rng[15:8]; byte_data=rng[23:16]; row_addr=rng[7:2]; row_data=rng;
      for(integer port_index=0;port_index<9;port_index++) begin
        rng=next_random(rng); read_addr[8*port_index +:8]=rng[7:0];
      end
      // Include two banks on the same row and an exact write/read collision.
      read_addr[7:0]={row_addr,2'b00}; read_addr[15:8]={row_addr,2'b11};
      read_addr[23:16]=byte_addr;
      check_reads();
      @(posedge clk);
      // Original four-word preload assignments win over the single-byte store.
      if(byte_write && !row_write) oracle[byte_addr]=byte_data;
      if(row_write) for(integer bank=0;bank<4;bank++) oracle[4*int'(row_addr)+bank]=row_data[8*bank +:8];
      check_reads();
    end
    // Read every index through every port after the final write.
    @(negedge clk); byte_write=0; row_write=0;
    for(integer addr=0;addr<256;addr++) begin
      read_addr={9{8'(addr)}}; check_reads();
    end
    $display("BYTE_LOOKUP_PASS comparisons=%0d",comparisons);
    $finish;
  end
endmodule
