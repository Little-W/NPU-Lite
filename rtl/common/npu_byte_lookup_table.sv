// Small byte lookup table with eight vector reads plus an optional scalar read.
// Four byte banks accept either one byte update or a 32-bit row preload.
// Each physical bank has exactly one synchronous write port. Read replicas
// are small LUT memories; no reset, wide register table, or multiwrite RAM.
module npu_byte_lookup_table #(
  parameter int unsigned READ_PORTS = 9
) (
  input logic clk_i,
  input logic byte_write_i,
  input logic [7:0] byte_addr_i,
  input logic [7:0] byte_data_i,
  input logic row_write_i,
  input logic [5:0] row_addr_i,
  input logic [31:0] row_data_i,
  input logic [8*READ_PORTS-1:0] read_addr_i,
  output wire [8*READ_PORTS-1:0] read_data_o
);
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
  initial if (READ_PORTS < 1) $fatal(1, "lookup table requires a read port");
endmodule
