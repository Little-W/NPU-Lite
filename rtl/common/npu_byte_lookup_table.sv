// Small byte lookup table with eight vector reads plus an optional scalar read.
// Four byte banks accept either one byte update or a 32-bit row preload.
// Every replica has one write port; payload is not reset. SYNC_READ uses
// ordinary 1R1W block RAM with read-first output held by read_enable_i.
// The default asynchronous interface is retained for small standalone tables.
module npu_byte_lookup_table #(
  parameter int unsigned READ_PORTS = 9,
  parameter bit SYNC_READ = 0
) (
  input logic clk_i,
  input logic [READ_PORTS-1:0] read_enable_i,
  input logic byte_write_i,
  input logic [7:0] byte_addr_i,
  input logic [7:0] byte_data_i,
  input logic row_write_i,
  input logic [5:0] row_addr_i,
  input logic [31:0] row_data_i,
  input logic [8*READ_PORTS-1:0] read_addr_i,
  output wire [8*READ_PORTS-1:0] read_data_o
);
  if (SYNC_READ) begin : g_sync
    // Each read replica is an ordinary one-read/one-write block RAM.
    // Byte write enables retain both byte-update and packed-row preload ABI.
    for (genvar port_index=0;port_index<READ_PORTS;port_index++) begin : g_port
      (* ram_style = "block" *) logic [31:0] payload_q [0:63];
      logic [31:0] read_word_q;
      logic [1:0] read_byte_q;
      wire [5:0] write_addr = row_write_i ? row_addr_i : byte_addr_i[7:2];
      always_ff @(posedge clk_i) begin
        for (int byte_lane=0;byte_lane<4;byte_lane++) begin
          if (row_write_i || (byte_write_i && byte_addr_i[1:0] == 2'(byte_lane)))
            payload_q[write_addr][byte_lane*8 +: 8] <= row_write_i
                ? row_data_i[byte_lane*8 +: 8] : byte_data_i;
        end
        if (read_enable_i[port_index]) begin
          read_word_q <= payload_q[read_addr_i[port_index*8+2 +: 6]];
          read_byte_q <= read_addr_i[port_index*8 +: 2];
        end
      end
      assign read_data_o[port_index*8 +: 8] = read_word_q[read_byte_q*8 +: 8];
    end
  end else begin : g_async
  wire unused_read_enable = ^read_enable_i;
  wire [7:0] bank_data [0:3][0:READ_PORTS-1];
  for (genvar bank=0; bank<4; bank++) begin : g_bank
    (* ram_style = "distributed" *) logic [7:0] payload_q [0:63];
    wire write_valid = row_write_i || (byte_write_i && byte_addr_i[1:0] == 2'(bank));
    wire [5:0] write_addr = row_write_i ? row_addr_i : byte_addr_i[7:2];
    wire [7:0] write_data = row_write_i ? row_data_i[8*bank +: 8] : byte_data_i;
    always_ff @(posedge clk_i)
      if (write_valid) payload_q[write_addr] <= write_data;
    for (genvar port_index=0; port_index<READ_PORTS; port_index++) begin : g_read
      assign bank_data[bank][port_index] = payload_q[read_addr_i[8*port_index+2 +: 6]];
    end
  end
  for (genvar port_index=0; port_index<READ_PORTS; port_index++) begin : g_select
    assign read_data_o[8*port_index +: 8] = bank_data[read_addr_i[8*port_index +: 2]][port_index];
  end
  end
  initial if (READ_PORTS < 1) $fatal(1, "lookup table requires a read port");
endmodule
