`timescale 1ns/1ps
module tb_npu_byte_lookup_table_sync;
  logic clk = 0;
  always #5 clk = ~clk;
  logic byte_write = 0, row_write = 0;
  logic [7:0] byte_addr = 0, byte_data = 0;
  logic [5:0] row_addr = 0;
  logic [31:0] row_data = 0;
  logic [71:0] read_addr = 0;
  logic [8:0] read_enable = 0, initialized = 0;
  wire [71:0] async_data, sync_data;
  logic [71:0] expected = 0;

  npu_byte_lookup_table #(.SYNC_READ(0)) u_reference (
    .clk_i(clk), .read_enable_i(read_enable),
    .byte_write_i(byte_write), .byte_addr_i(byte_addr), .byte_data_i(byte_data),
    .row_write_i(row_write), .row_addr_i(row_addr), .row_data_i(row_data),
    .read_addr_i(read_addr), .read_data_o(async_data)
  );
  npu_byte_lookup_table #(.SYNC_READ(1)) u_sync (
    .clk_i(clk), .read_enable_i(read_enable),
    .byte_write_i(byte_write), .byte_addr_i(byte_addr), .byte_data_i(byte_data),
    .row_write_i(row_write), .row_addr_i(row_addr), .row_data_i(row_data),
    .read_addr_i(read_addr), .read_data_o(sync_data)
  );

  // Sample the pre-write asynchronous value: synchronous reads are read-first.
  // Disabled ports must retain their previous value, including during writes.
  always @(posedge clk)
    for (int port_index = 0; port_index < 9; port_index++)
      if (read_enable[port_index]) begin
        expected[port_index*8 +: 8] <= async_data[port_index*8 +: 8];
        initialized[port_index] <= 1;
      end

  initial begin
    for (int row_index = 0; row_index < 64; row_index++) begin
      @(negedge clk);
      row_write = 1;
      row_addr = 6'(row_index);
      row_data = $urandom;
    end
    @(negedge clk);
    row_write = 0;
    for (int cycle_index = 0; cycle_index < 10000; cycle_index++) begin
      read_enable = 9'($urandom);
      read_addr = {$urandom, $urandom, 8'($urandom)};
      byte_write = $urandom_range(0, 1);
      row_write = $urandom_range(0, 3) == 0;
      byte_addr = 8'($urandom);
      byte_data = 8'($urandom);
      row_addr = 6'($urandom);
      row_data = $urandom;
      @(negedge clk);
      for (int port_index = 0; port_index < 9; port_index++)
        if (initialized[port_index])
          assert(sync_data[port_index*8 +: 8] === expected[port_index*8 +: 8])
            else $fatal(1, "sync lookup cycle=%0d port=%0d", cycle_index, port_index);
    end
    $display("BYTE_LOOKUP_SYNC_PASS cycles=10000 ports=9");
    $finish;
  end
endmodule
